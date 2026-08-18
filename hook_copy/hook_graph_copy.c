// CUDA Graph memcpy protection for the PCIe threat boundary.
//
// A graph memcpy node executes inside cuGraphLaunch and therefore bypasses the
// ordinary cuMemcpy* wrappers. Supported root HtoD / leaf DtoH nodes use the
// existing protected transaction. Direct mapped-pinned kernel arguments use a
// separately instantiated Graph-native persistent shadow plan. Unsupported
// PCIe or direct-UVA shapes are rejected fail-closed.

#include "hook_graph_copy.h"
#include "hook_copy.h"
#include "hook_dispatch.h"
#include "hook_graph_native.h"
#include "hook_uva.h"
#include "hook_uva_observe.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#pragma weak hook_graph_native_prepare_mapped
#pragma weak hook_graph_native_attach_exec
#pragma weak hook_graph_native_destroy
#pragma weak hook_graph_native_before_launch
#pragma weak hook_graph_native_after_launch
#pragma weak hook_graph_native_complete_stream
#pragma weak hook_graph_native_complete_context
#pragma weak hook_graph_native_is_in_flight
#endif

#define LOG_MODULE     "GRAPH-COPY"
#define LOG_MODULE_BIT LOG_MODULE_COPY

enum {
    GC_MEMORYTYPE_HOST = 1,
    GC_MEMORYTYPE_DEVICE = 2,
    GC_MEMORYTYPE_ARRAY = 3,
    GC_MEMORYTYPE_UNIFIED = 4,
    GC_POINTER_ATTRIBUTE_MEMORY_TYPE = 2,
    GC_POINTER_ATTRIBUTE_IS_MANAGED = 8,
    GC_ERROR_INVALID_VALUE = 1,
    GC_ERROR_OUT_OF_MEMORY = 2,
    GC_ERROR_NOT_READY = 600,
    GC_ERROR_NOT_SUPPORTED = 801,
    GC_DEVICE_LAUNCH_FLAG = 4,
};

typedef struct {
    size_t srcXInBytes, srcY, srcZ, srcLOD;
    int srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    void* srcArray;
    void* reserved0;
    size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD;
    int dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    void* dstArray;
    void* reserved1;
    size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
} gc_memcpy3d_t;

typedef struct {
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    void** kernelParams;
    void** extra;
    CUkernel kern;
    CUcontext ctx;
} gc_kernel_params_t;

typedef CUresult (*gc_get_nodes_fn)(CUgraph, CUgraphNode*, size_t*);
typedef CUresult (*gc_get_edges_fn)(CUgraph, CUgraphNode*, CUgraphNode*,
                                    void*, size_t*);
typedef CUresult (*gc_node_type_fn)(CUgraphNode, CUgraphNodeType*);
typedef CUresult (*gc_memcpy_get_fn)(CUgraphNode, gc_memcpy3d_t*);
typedef CUresult (*gc_memcpy_set_fn)(CUgraphNode, const gc_memcpy3d_t*);
typedef CUresult (*gc_child_get_fn)(CUgraphNode, CUgraph*);
typedef CUresult (*gc_exec_memcpy_set_fn)(CUgraphExec, CUgraphNode,
                                          const gc_memcpy3d_t*, CUcontext);
typedef CUresult (*gc_exec_destroy_fn)(CUgraphExec);
typedef CUresult (*gc_exec_update_fn)(CUgraphExec, CUgraph, void*);
typedef CUresult (*gc_add_memcpy_fn)(CUgraphNode*, CUgraph,
                                     const CUgraphNode*, size_t,
                                     const gc_memcpy3d_t*, CUcontext);
typedef CUresult (*gc_mem_alloc_fn)(CUdeviceptr*, size_t);
typedef CUresult (*gc_mem_free_fn)(CUdeviceptr);
typedef CUresult (*gc_ctx_get_fn)(CUcontext*);
typedef CUresult (*gc_ctx_sync_fn)(void);
typedef CUresult (*gc_stream_sync_fn)(CUstream);
typedef void (*gc_host_fn)(void*);
typedef CUresult (*gc_launch_host_fn)(CUstream, gc_host_fn, void*);
typedef CUresult (*gc_pointer_attr_fn)(void*, int, CUdeviceptr);
typedef CUresult (*gc_kernel_get_fn)(CUgraphNode, gc_kernel_params_t*);
typedef CUresult (*gc_kernel_set_fn)(CUgraphNode, const gc_kernel_params_t*);
typedef CUresult (*gc_exec_kernel_set_fn)(CUgraphExec, CUgraphNode,
                                          const gc_kernel_params_t*);

static gc_get_nodes_fn real_get_nodes;
static gc_get_edges_fn real_get_edges;
static gc_node_type_fn real_node_type;
static gc_memcpy_get_fn real_memcpy_get;
static gc_memcpy_set_fn real_memcpy_set;
static gc_child_get_fn real_child_get;
static gc_exec_memcpy_set_fn real_exec_memcpy_set;
static gc_exec_destroy_fn real_exec_destroy;
static gc_exec_update_fn real_exec_update;
static gc_add_memcpy_fn real_add_memcpy;
static gc_mem_alloc_fn real_mem_alloc;
static gc_mem_free_fn real_mem_free;
static gc_ctx_get_fn real_ctx_get;
static gc_ctx_sync_fn real_ctx_sync;
static gc_stream_sync_fn real_stream_sync;
static gc_launch_host_fn real_launch_host;
static gc_pointer_attr_fn real_pointer_attr;
static gc_kernel_get_fn real_kernel_get;
static gc_kernel_set_fn real_kernel_set;
static gc_exec_kernel_set_fn real_exec_kernel_set;

typedef enum {
    GC_DIR_NONE = 0,
    GC_DIR_HTOD = 1,
    GC_DIR_DTOH = 2,
    GC_DIR_UNSUPPORTED_PCIE = 3,
} gc_direction_t;

typedef struct gc_entry_s {
    CUgraphNode node;
    gc_memcpy3d_t original;
    gc_memcpy3d_t internal;
    gc_direction_t direction;
    CUdeviceptr staging;
    size_t capacity;
    size_t bytes;
    unsigned incoming;
    unsigned outgoing;
    struct gc_entry_s* next;
} gc_entry_t;

typedef struct gc_uva_entry_s {
    CUgraph graph;
    CUgraphNode node;
    CUgraphNode parent_node;
    unsigned int child_depth;
    CUfunction function;
    char* kernel_name;
    int arg_index;
    uintptr_t candidate;
    uva_obs_match_t match;
    int has_match;
    char fallback_kind[24];
    int direct_pcie; /* 1=yes, 0=no, -1=migration/residency dependent */
    struct gc_uva_entry_s* next;
} gc_uva_entry_t;

struct hook_graph_copy_prepare_s {
    CUgraph graph;
    CUgraph instantiate_graph;
    CUcontext context;
    gc_entry_t* entries;
    size_t protected_count;
    gc_uva_entry_t* uva_entries;
    size_t uva_count;
    size_t uva_mapped_count;
    size_t uva_managed_count;
    size_t uva_host_vmm_count;
    size_t uva_unscannable_count;
    int protect_copy;
    int modified;
    void* native_plan;
};

typedef struct gc_exec_plan_s {
    CUgraphExec exec;
    CUcontext context;
    gc_entry_t* entries;
    size_t protected_count;
    CUgraph graph;
    gc_uva_entry_t* uva_entries;
    size_t uva_count;
    int first_replay_recorded;
    int in_flight;
    CUstream last_stream;
    int last_per_thread;
    void* native_plan;
    struct gc_exec_plan_s* next;
} gc_exec_plan_t;

typedef struct {
    gc_exec_plan_t* plan;
} gc_release_cookie_t;

static pthread_mutex_t g_gc_lock = PTHREAD_MUTEX_INITIALIZER;
static gc_exec_plan_t* g_gc_plans;
static int g_gc_registered;
#define g_gc_add_seen g_hook_stats.graph_copy_add_seen
#define g_gc_set_seen g_hook_stats.graph_copy_set_seen
#define g_gc_instantiated g_hook_stats.graph_copy_protected_exec
#define g_gc_launches g_hook_stats.graph_copy_launches
#define g_gc_htod g_hook_stats.graph_copy_htod
#define g_gc_dtoh g_hook_stats.graph_copy_dtoh
#define g_gc_rejected g_hook_stats.graph_copy_rejected
#define g_gc_exec_updates_rejected g_hook_stats.graph_copy_exec_updates_rejected
#define g_gc_uva_nodes_scanned g_hook_stats.graph_uva_nodes_scanned
#define g_gc_uva_args_examined g_hook_stats.graph_uva_args_examined
#define g_gc_uva_mapped_hits g_hook_stats.graph_uva_mapped_hits
#define g_gc_uva_managed_hits g_hook_stats.graph_uva_managed_hits
#define g_gc_uva_host_vmm_hits g_hook_stats.graph_uva_host_vmm_hits
#define g_gc_uva_attr_hits g_hook_stats.graph_uva_attr_hits
#define g_gc_uva_reservations g_hook_stats.graph_uva_reservations
#define g_gc_uva_unscannable g_hook_stats.graph_uva_unscannable
#define g_gc_uva_exec_plans g_hook_stats.graph_uva_exec_plans
#define g_gc_uva_first_replays g_hook_stats.graph_uva_first_replays
#define g_gc_uva_rejected g_hook_stats.graph_uva_rejected
#define g_gc_uva_node_sets g_hook_stats.graph_uva_node_sets
#define g_gc_uva_exec_sets g_hook_stats.graph_uva_exec_sets
#define g_gc_uva_exec_updates g_hook_stats.graph_uva_exec_updates

static size_t gc_height(const gc_memcpy3d_t* p) { return p->Height ? p->Height : 1; }
static size_t gc_depth(const gc_memcpy3d_t* p) { return p->Depth ? p->Depth : 1; }

static int gc_effective_type(int declared, CUdeviceptr pointer)
{
    if (declared != GC_MEMORYTYPE_UNIFIED) return declared;
    unsigned int type = 0;
    if (!pointer || !real_pointer_attr ||
        real_pointer_attr(&type, GC_POINTER_ATTRIBUTE_MEMORY_TYPE, pointer) != 0)
        return 0;
    return (int)type;
}

static gc_direction_t gc_direction(const gc_memcpy3d_t* p)
{
    CUdeviceptr sp = p->srcDevice;
    CUdeviceptr dp = p->dstDevice;
    int st = gc_effective_type(p->srcMemoryType, sp);
    int dt = gc_effective_type(p->dstMemoryType, dp);
    if ((st == GC_MEMORYTYPE_HOST && dt == GC_MEMORYTYPE_DEVICE)) return GC_DIR_HTOD;
    if ((st == GC_MEMORYTYPE_DEVICE && dt == GC_MEMORYTYPE_HOST)) return GC_DIR_DTOH;
    if ((st == GC_MEMORYTYPE_HOST && dt == GC_MEMORYTYPE_ARRAY) ||
        (st == GC_MEMORYTYPE_ARRAY && dt == GC_MEMORYTYPE_HOST))
        return GC_DIR_UNSUPPORTED_PCIE;
    if ((p->srcMemoryType == GC_MEMORYTYPE_UNIFIED && st == 0) ||
        (p->dstMemoryType == GC_MEMORYTYPE_UNIFIED && dt == 0))
        return GC_DIR_UNSUPPORTED_PCIE;
    return GC_DIR_NONE;
}

static int gc_is_supported_1d(const gc_memcpy3d_t* p, gc_direction_t d)
{
    if (!p || !p->WidthInBytes || gc_height(p) != 1 || gc_depth(p) != 1)
        return 0;
    if (p->srcXInBytes || p->srcY || p->srcZ || p->srcLOD ||
        p->dstXInBytes || p->dstY || p->dstZ || p->dstLOD)
        return 0;
    if (d == GC_DIR_HTOD)
        return p->srcHost && p->dstDevice;
    if (d == GC_DIR_DTOH)
        return p->srcDevice && p->dstHost;
    return 0;
}

static void gc_make_internal(gc_entry_t* e)
{
    memset(&e->internal, 0, sizeof(e->internal));
    e->internal.srcMemoryType = GC_MEMORYTYPE_DEVICE;
    e->internal.dstMemoryType = GC_MEMORYTYPE_DEVICE;
    e->internal.WidthInBytes = e->bytes;
    e->internal.Height = 1;
    e->internal.Depth = 1;
    if (e->direction == GC_DIR_HTOD) {
        e->internal.srcDevice = e->staging;
        e->internal.dstDevice = e->original.dstDevice;
    } else {
        e->internal.srcDevice = e->original.srcDevice;
        e->internal.dstDevice = e->staging;
    }
}

static void gc_free_entries(gc_entry_t* e)
{
    while (e) {
        gc_entry_t* next = e->next;
        if (e->staging && real_mem_free) real_mem_free(e->staging);
        free(e);
        e = next;
    }
}

static void gc_free_uva_entries(gc_uva_entry_t* e)
{
    while (e) {
        gc_uva_entry_t* next = e->next;
        free(e->kernel_name);
        free(e);
        e = next;
    }
}

static void gc_emit_uva_entries(gc_uva_entry_t* entries, CUgraphExec exec,
                                const char* phase, int replay_backtrace)
{
    for (gc_uva_entry_t* e = entries; e; e = e->next) {
        uva_obs_note_graph_arg(e->graph, exec, e->node, e->parent_node,
                               e->child_depth, e->function, e->kernel_name,
                               e->arg_index, e->candidate,
                               e->has_match ? &e->match : NULL,
                               e->fallback_kind, phase, e->direct_pcie,
                               replay_backtrace);
    }
}

static CUresult gc_add_uva_entry(hook_graph_copy_prepare_t* prep,
                                 CUgraph graph, CUgraphNode node,
                                 CUgraphNode parent_node,
                                 unsigned int child_depth,
                                 CUfunction function,
                                 const char* kernel_name, int arg_index,
                                 uintptr_t candidate,
                                 const uva_obs_match_t* match,
                                 const char* fallback_kind,
                                 int direct_pcie)
{
    gc_uva_entry_t* e = (gc_uva_entry_t*)calloc(1, sizeof(*e));
    if (!e) return GC_ERROR_OUT_OF_MEMORY;
    e->kernel_name = strdup(kernel_name ? kernel_name : "(unknown)");
    if (!e->kernel_name) { free(e); return GC_ERROR_OUT_OF_MEMORY; }
    e->graph = graph;
    e->node = node;
    e->parent_node = parent_node;
    e->child_depth = child_depth;
    e->function = function;
    e->arg_index = arg_index;
    e->candidate = candidate;
    e->direct_pcie = direct_pcie;
    if (match) { e->match = *match; e->has_match = 1; }
    snprintf(e->fallback_kind, sizeof(e->fallback_kind), "%s",
             fallback_kind ? fallback_kind : "unknown");
    e->next = prep->uva_entries;
    prep->uva_entries = e;
    prep->uva_count++;
    return 0;
}

static CUresult gc_scan_kernel_uva(hook_graph_copy_prepare_t* prep,
                                   CUgraph graph, CUgraphNode node,
                                   CUgraphNode parent_node,
                                   unsigned int child_depth,
                                   const gc_kernel_params_t* params)
{
    if (!hook_uva_graph_scan_enabled()) return 0;
    __atomic_fetch_add(&g_gc_uva_nodes_scanned, 1, __ATOMIC_RELAXED);
    CUfunction function = params && params->func
                        ? params->func
                        : (CUfunction)(params ? params->kern : NULL);
    if (!function) return 0;

    uint16_t pointer_indices[4096];
    int pointer_count = 0, param_count = 0, truncated = 0;
    if (hook_uva_pointer_param_layout(function, pointer_indices,
                                      &pointer_count, &param_count,
                                      &truncated) != 0) {
        prep->uva_unscannable_count++;
        __atomic_fetch_add(&g_gc_uva_unscannable, 1, __ATOMIC_RELAXED);
        LOG_E("cannot obtain Graph kernel parameter layout node=%p function=%p",
              node, function);
        return hook_uva_encrypt_enabled() ? GC_ERROR_NOT_SUPPORTED : 0;
    }
    (void)param_count;
    if (truncated) {
        prep->uva_unscannable_count++;
        __atomic_fetch_add(&g_gc_uva_unscannable, 1, __ATOMIC_RELAXED);
        LOG_E("Graph kernel parameter layout truncated node=%p function=%p",
              node, function);
        if (hook_uva_encrypt_enabled()) return GC_ERROR_NOT_SUPPORTED;
    }
    if (pointer_count > 0 && (!params || !params->kernelParams)) {
        prep->uva_unscannable_count++;
        __atomic_fetch_add(&g_gc_uva_unscannable, 1, __ATOMIC_RELAXED);
        LOG_E("Graph kernel node=%p uses unscannable parameter representation "
              "kernelParams=%p extra=%p", node,
              params ? (void*)params->kernelParams : NULL,
              params ? (void*)params->extra : NULL);
        return hook_uva_encrypt_enabled() ? GC_ERROR_NOT_SUPPORTED : 0;
    }

    const char* kernel_name = hook_uva_kernel_name(function);
    for (int pi = 0; pi < pointer_count; ++pi) {
        int arg_index = (int)pointer_indices[pi];
        if (!params->kernelParams[arg_index]) continue;
        uintptr_t candidate =
            (uintptr_t)*(void**)params->kernelParams[arg_index];
        if (!candidate) continue;
        __atomic_fetch_add(&g_gc_uva_args_examined, 1, __ATOMIC_RELAXED);

        uva_obs_match_t match;
        memset(&match, 0, sizeof(match));
        int relevant = 0;
        int direct_pcie = 0;
        const char* fallback = NULL;
        if (uva_obs_lookup(candidate, &match)) {
            if (match.kind == UVA_OBS_MANAGED) {
                relevant = 1; direct_pcie = -1;
                prep->uva_managed_count++;
                __atomic_fetch_add(&g_gc_uva_managed_hits, 1,
                                   __ATOMIC_RELAXED);
            } else if ((match.kind == UVA_OBS_PINNED ||
                        match.kind == UVA_OBS_PINNED_REGISTERED) &&
                       match.mapped) {
                relevant = 1; direct_pcie = 1;
                prep->uva_mapped_count++;
                __atomic_fetch_add(&g_gc_uva_mapped_hits, 1,
                                   __ATOMIC_RELAXED);
            } else if (match.kind == UVA_OBS_VMM_MAPPING &&
                       match.host_visible) {
                relevant = 1; direct_pcie = 1;
                prep->uva_host_vmm_count++;
                __atomic_fetch_add(&g_gc_uva_host_vmm_hits, 1,
                                   __ATOMIC_RELAXED);
            }
        } else if (uva_obs_lookup_reservation(candidate, &match)) {
            __atomic_fetch_add(&g_gc_uva_reservations, 1, __ATOMIC_RELAXED);
            uva_obs_note_graph_arg(graph, NULL, node, parent_node,
                                   child_depth, function, kernel_name,
                                   arg_index, candidate, &match, NULL,
                                   "reservation_only", 0, 0);
            continue;
        } else if (real_pointer_attr) {
            int is_managed = 0;
            CUresult managed_rc = real_pointer_attr(
                &is_managed, GC_POINTER_ATTRIBUTE_IS_MANAGED,
                (CUdeviceptr)candidate);
            if (managed_rc == 0 && is_managed) {
                relevant = 1; direct_pcie = -1;
                fallback = "attr_managed";
                prep->uva_managed_count++;
                __atomic_fetch_add(&g_gc_uva_managed_hits, 1,
                                   __ATOMIC_RELAXED);
                __atomic_fetch_add(&g_gc_uva_attr_hits, 1,
                                   __ATOMIC_RELAXED);
            } else {
                unsigned int memory_type = 0;
                CUresult type_rc = real_pointer_attr(
                    &memory_type, GC_POINTER_ATTRIBUTE_MEMORY_TYPE,
                    (CUdeviceptr)candidate);
                if (type_rc == 0 && memory_type == GC_MEMORYTYPE_HOST) {
                    relevant = 1; direct_pcie = 1;
                    fallback = "attr_host";
                    prep->uva_mapped_count++;
                    __atomic_fetch_add(&g_gc_uva_mapped_hits, 1,
                                       __ATOMIC_RELAXED);
                    __atomic_fetch_add(&g_gc_uva_attr_hits, 1,
                                       __ATOMIC_RELAXED);
                } else if (type_rc == 0 &&
                           memory_type == GC_MEMORYTYPE_UNIFIED) {
                    relevant = 1; direct_pcie = -1;
                    fallback = "attr_unified";
                    prep->uva_managed_count++;
                    __atomic_fetch_add(&g_gc_uva_managed_hits, 1,
                                       __ATOMIC_RELAXED);
                    __atomic_fetch_add(&g_gc_uva_attr_hits, 1,
                                       __ATOMIC_RELAXED);
                }
            }
        }
        if (!relevant) continue;
        CUresult add_rc = gc_add_uva_entry(
            prep, graph, node, parent_node, child_depth, function,
            kernel_name, arg_index, candidate,
            fallback ? NULL : &match, fallback, direct_pcie);
        if (add_rc != 0) return add_rc;
    }
    return 0;
}

static gc_entry_t* gc_find_entry(gc_exec_plan_t* plan, CUgraphNode node)
{
    for (gc_entry_t* e = plan ? plan->entries : NULL; e; e = e->next)
        if (e->node == node) return e;
    return NULL;
}

static gc_exec_plan_t* gc_find_plan_locked(CUgraphExec exec)
{
    for (gc_exec_plan_t* p = g_gc_plans; p; p = p->next)
        if (p->exec == exec) return p;
    return NULL;
}

static void gc_count_edges(CUgraph graph, CUgraphNode node,
                           unsigned* incoming, unsigned* outgoing)
{
    *incoming = *outgoing = 0;
    if (!real_get_edges) return;
    size_t count = 0;
    if (real_get_edges(graph, NULL, NULL, NULL, &count) != 0 || !count) return;
    CUgraphNode* from = (CUgraphNode*)calloc(count, sizeof(*from));
    CUgraphNode* to = (CUgraphNode*)calloc(count, sizeof(*to));
    if (!from || !to) { free(from); free(to); return; }
    if (real_get_edges(graph, from, to, NULL, &count) == 0) {
        for (size_t i = 0; i < count; ++i) {
            if (to[i] == node) ++*incoming;
            if (from[i] == node) ++*outgoing;
        }
    }
    free(from);
    free(to);
}

static CUresult gc_scan_graph_recursive(hook_graph_copy_prepare_t* prep,
                                        CUgraph graph,
                                        unsigned int child_depth,
                                        CUgraphNode parent_node,
                                        int allow_copy_transform)
{
    size_t count = 0;
    CUresult rc = real_get_nodes(graph, NULL, &count);
    if (rc != 0 || !count) return rc;
    CUgraphNode* nodes = (CUgraphNode*)calloc(count, sizeof(*nodes));
    if (!nodes) return GC_ERROR_OUT_OF_MEMORY;
    rc = real_get_nodes(graph, nodes, &count);
    if (rc != 0) { free(nodes); return rc; }

    for (size_t i = 0; i < count; ++i) {
        CUgraphNodeType type = -1;
        if (real_node_type(nodes[i], &type) != 0) continue;
        if (type == CU_GRAPH_NODE_TYPE_CHILD_GRAPH) {
            CUgraph child = NULL;
            if (real_child_get && real_child_get(nodes[i], &child) == 0 && child) {
                rc = gc_scan_graph_recursive(prep, child, child_depth + 1,
                                             nodes[i], 0);
                if (rc != 0) break;
            }
            continue;
        }
        if (type == CU_GRAPH_NODE_TYPE_KERNEL &&
            hook_uva_graph_scan_enabled()) {
            gc_kernel_params_t kp;
            memset(&kp, 0, sizeof(kp));
            if (!real_kernel_get || real_kernel_get(nodes[i], &kp) != 0) {
                prep->uva_unscannable_count++;
                __atomic_fetch_add(&g_gc_uva_unscannable, 1,
                                   __ATOMIC_RELAXED);
                LOG_E("cannot read Graph kernel parameters node=%p", nodes[i]);
                if (hook_uva_encrypt_enabled()) {
                    rc = GC_ERROR_NOT_SUPPORTED;
                    break;
                }
            } else {
                rc = gc_scan_kernel_uva(prep, graph, nodes[i], parent_node,
                                        child_depth, &kp);
                if (rc != 0) break;
            }
            continue;
        }
        if (type != CU_GRAPH_NODE_TYPE_MEMCPY) continue;
        if (!prep->protect_copy) continue;

        gc_memcpy3d_t params;
        memset(&params, 0, sizeof(params));
        rc = real_memcpy_get(nodes[i], &params);
        if (rc != 0) break;
        gc_direction_t dir = gc_direction(&params);
        if (dir == GC_DIR_NONE) continue;
        if (!allow_copy_transform) {
            LOG_E("PCIe memcpy inside child graph is unsupported; fail-closed");
            rc = GC_ERROR_NOT_SUPPORTED;
            break;
        }
        if (dir == GC_DIR_UNSUPPORTED_PCIE || !gc_is_supported_1d(&params, dir)) {
            LOG_E("unsupported Graph PCIe memcpy node=%p src_type=%d dst_type=%d "
                  "width=%zu height=%zu depth=%zu; fail-closed",
                  nodes[i], params.srcMemoryType, params.dstMemoryType,
                  params.WidthInBytes, gc_height(&params), gc_depth(&params));
            rc = GC_ERROR_NOT_SUPPORTED;
            break;
        }

        gc_entry_t* e = (gc_entry_t*)calloc(1, sizeof(*e));
        if (!e) { rc = GC_ERROR_OUT_OF_MEMORY; break; }
        e->node = nodes[i];
        e->original = params;
        e->direction = dir;
        e->bytes = params.WidthInBytes;
        e->capacity = e->bytes;
        gc_count_edges(graph, e->node, &e->incoming, &e->outgoing);
        if ((dir == GC_DIR_HTOD && e->incoming != 0) ||
            (dir == GC_DIR_DTOH && e->outgoing != 0)) {
            LOG_E("Graph PCIe dependency cannot be preserved by launch-boundary "
                  "protection node=%p direction=%s incoming=%u outgoing=%u; fail-closed",
                  e->node, dir == GC_DIR_HTOD ? "HtoD" : "DtoH",
                  e->incoming, e->outgoing);
            free(e);
            rc = GC_ERROR_NOT_SUPPORTED;
            break;
        }
        rc = real_mem_alloc(&e->staging, e->capacity);
        if (rc != 0 || !e->staging) { free(e); break; }
        gc_make_internal(e);
        e->next = prep->entries;
        prep->entries = e;
        ++prep->protected_count;
    }
    free(nodes);
    return rc;
}

static CUresult gc_scan_graph(hook_graph_copy_prepare_t* prep)
{
    return gc_scan_graph_recursive(prep, prep->graph, 0, NULL, 1);
}

static CUresult gc_prepare_native_uva(hook_graph_copy_prepare_t* prep)
{
    if (!prep || !prep->uva_count || !hook_uva_encrypt_enabled()) return 0;
    if (!hook_graph_native_prepare_mapped || !hook_graph_native_destroy) {
        LOG_E("Graph direct-UVA protection helper is unavailable; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }
    if (prep->protected_count) {
        LOG_E("Graph mixes protected memcpy nodes with direct UVA arguments; "
              "combined native plan is not supported yet; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }

    hook_graph_native_arg_t* args = (hook_graph_native_arg_t*)calloc(
        prep->uva_count, sizeof(*args));
    if (!args) return GC_ERROR_OUT_OF_MEMORY;
    size_t count = 0;
    CUresult rc = 0;
    for (gc_uva_entry_t* e = prep->uva_entries; e; e = e->next) {
        if (e->child_depth != 0 || !e->has_match ||
            (e->match.kind != UVA_OBS_PINNED &&
             e->match.kind != UVA_OBS_PINNED_REGISTERED) ||
            !e->match.mapped || !e->match.host_base || !e->match.size ||
            e->match.offset >= e->match.size) {
            LOG_E("Graph direct-UVA kind/depth is not safely shadowable "
                  "node=%p arg=%d kind=%d depth=%u; fail-closed",
                  e->node, e->arg_index,
                  e->has_match ? (int)e->match.kind : 0, e->child_depth);
            rc = GC_ERROR_NOT_SUPPORTED;
            break;
        }
        args[count].original_node = e->node;
        args[count].arg_index = e->arg_index;
        args[count].candidate = e->candidate;
        args[count].allocation_base = e->candidate - e->match.offset;
        args[count].host_base = e->match.host_base;
        args[count].allocation_size = e->match.size;
        count++;
    }
    if (rc == 0) {
        void* transformed = NULL;
        void* native = NULL;
        rc = (CUresult)hook_graph_native_prepare_mapped(
            prep->graph, prep->context, args, count, &transformed, &native);
        if (rc == 0 && transformed && native) {
            prep->instantiate_graph = (CUgraph)transformed;
            prep->native_plan = native;
        } else {
            if (native) hook_graph_native_destroy(native);
            if (rc == 0) rc = GC_ERROR_NOT_SUPPORTED;
            LOG_E("Graph native mapped shadow construction failed rc=%d; "
                  "fail-closed", rc);
        }
    }
    free(args);
    return rc;
}

CUgraph hook_graph_copy_instantiate_graph(hook_graph_copy_prepare_t* prep,
                                          CUgraph original)
{
    return prep && prep->instantiate_graph ? prep->instantiate_graph : original;
}

int hook_graph_copy_enabled(void)
{
    return g_gc_registered && !g_hook_cfg.passthrough &&
           g_hook_cfg.enable_copy && g_hook_cfg.encrypt_copy &&
           g_hook_cfg.copy_fail_closed;
}

int hook_graph_lifecycle_enabled(void)
{
    return g_gc_registered &&
           (hook_graph_copy_enabled() || hook_uva_graph_scan_enabled());
}

CUresult hook_graph_copy_prepare(CUgraph graph, uint64_t flags,
                                 hook_graph_copy_prepare_t** out)
{
    if (out) *out = NULL;
    if (!hook_graph_lifecycle_enabled() || !graph) return 0;
    int protect_copy = hook_graph_copy_enabled();
    if ((flags & GC_DEVICE_LAUNCH_FLAG) &&
        (protect_copy || hook_uva_encrypt_enabled())) {
        LOG_E("device-launch Graph may bypass host launch protection; fail-closed");
        __atomic_fetch_add(&g_gc_rejected, 1, __ATOMIC_RELAXED);
        return GC_ERROR_NOT_SUPPORTED;
    }
    hook_graph_copy_prepare_t* prep =
        (hook_graph_copy_prepare_t*)calloc(1, sizeof(*prep));
    if (!prep) return GC_ERROR_OUT_OF_MEMORY;
    prep->graph = graph;
    prep->protect_copy = protect_copy;
    if (!real_ctx_get || real_ctx_get(&prep->context) != 0 || !prep->context) {
        free(prep);
        return GC_ERROR_INVALID_VALUE;
    }
    CUresult rc = gc_scan_graph(prep);
    if (rc == 0) rc = gc_prepare_native_uva(prep);
    if (rc != 0) {
        if (prep->uva_entries)
            gc_emit_uva_entries(prep->uva_entries, NULL,
                                "instantiate_rejected", 0);
        if (prep->uva_count || prep->uva_unscannable_count) {
            __atomic_fetch_add(&g_gc_uva_rejected, 1, __ATOMIC_RELAXED);
        }
        __atomic_fetch_add(&g_gc_rejected, 1, __ATOMIC_RELAXED);
        gc_free_entries(prep->entries);
        gc_free_uva_entries(prep->uva_entries);
        if (prep->native_plan && hook_graph_native_destroy)
            hook_graph_native_destroy(prep->native_plan);
        free(prep);
        return rc;
    }
    for (gc_entry_t* e = prep->entries; e; e = e->next) {
        rc = real_memcpy_set(e->node, &e->internal);
        if (rc != 0) break;
        prep->modified = 1;
    }
    if (rc != 0) {
        for (gc_entry_t* e = prep->entries; e; e = e->next)
            (void)real_memcpy_set(e->node, &e->original);
        gc_free_entries(prep->entries);
        gc_free_uva_entries(prep->uva_entries);
        if (prep->native_plan && hook_graph_native_destroy)
            hook_graph_native_destroy(prep->native_plan);
        free(prep);
        return rc;
    }
    if (out) *out = prep;
    return 0;
}

CUresult hook_graph_copy_finish(hook_graph_copy_prepare_t* prep,
                                CUresult result, CUgraphExec exec)
{
    if (!prep) return result;
    if (prep->modified) {
        for (gc_entry_t* e = prep->entries; e; e = e->next)
            (void)real_memcpy_set(e->node, &e->original);
    }
    if (result == 0 && exec &&
        (prep->protected_count || prep->uva_count)) {
        if (prep->native_plan) {
            if (!hook_graph_native_attach_exec) {
                LOG_E("native Graph exec pool helper unavailable; fail-closed");
                if (real_exec_destroy) (void)real_exec_destroy(exec);
                result = GC_ERROR_NOT_SUPPORTED;
            } else {
                CUresult attach_rc = (CUresult)hook_graph_native_attach_exec(
                    prep->native_plan, exec);
                if (attach_rc != 0) {
                    LOG_E("cannot instantiate native Graph exec pool rc=%d; fail-closed",
                          attach_rc);
                    if (real_exec_destroy) (void)real_exec_destroy(exec);
                    result = attach_rc;
                }
            }
        }
    }
    if (result == 0 && exec &&
        (prep->protected_count || prep->uva_count)) {
        gc_exec_plan_t* plan = (gc_exec_plan_t*)calloc(1, sizeof(*plan));
        if (!plan) {
            LOG_E("cannot publish Graph copy plan after instantiate; destroying exec fail-closed");
            if (real_exec_destroy) (void)real_exec_destroy(exec);
            gc_free_entries(prep->entries);
            gc_free_uva_entries(prep->uva_entries);
            prep->entries = NULL;
            prep->uva_entries = NULL;
            if (prep->native_plan && hook_graph_native_destroy) {
                hook_graph_native_destroy(prep->native_plan);
                prep->native_plan = NULL;
            }
            result = GC_ERROR_OUT_OF_MEMORY;
        } else {
            plan->exec = exec;
            plan->context = prep->context;
            plan->graph = prep->graph;
            plan->entries = prep->entries;
            plan->protected_count = prep->protected_count;
            plan->uva_entries = prep->uva_entries;
            plan->uva_count = prep->uva_count;
            plan->native_plan = prep->native_plan;
            pthread_mutex_lock(&g_gc_lock);
            plan->next = g_gc_plans;
            g_gc_plans = plan;
            pthread_mutex_unlock(&g_gc_lock);
            prep->entries = NULL;
            prep->uva_entries = NULL;
            prep->native_plan = NULL;
            if (prep->protected_count)
                __atomic_fetch_add(&g_gc_instantiated, 1,
                                   __ATOMIC_RELAXED);
            if (prep->uva_count) {
                __atomic_fetch_add(&g_gc_uva_exec_plans, 1,
                                   __ATOMIC_RELAXED);
                gc_emit_uva_entries(plan->uva_entries, exec,
                                    "instantiate", 0);
            }
            LOG_I("Graph exec=%p protected_memcpy=%zu UVA_kernel_args=%zu",
                  exec, prep->protected_count, prep->uva_count);
        }
    }
    gc_free_entries(prep->entries);
    gc_free_uva_entries(prep->uva_entries);
    if (prep->native_plan && hook_graph_native_destroy)
        hook_graph_native_destroy(prep->native_plan);
    free(prep);
    return result;
}

static void gc_release_launch(void* opaque)
{
    gc_release_cookie_t* cookie = (gc_release_cookie_t*)opaque;
    pthread_mutex_lock(&g_gc_lock);
    if (cookie && cookie->plan) cookie->plan->in_flight = 0;
    pthread_mutex_unlock(&g_gc_lock);
    free(cookie);
}

static void gc_abort_launch(gc_exec_plan_t* plan, CUstream stream)
{
    if (real_stream_sync) (void)real_stream_sync(stream);
    pthread_mutex_lock(&g_gc_lock);
    if (plan) plan->in_flight = 0;
    pthread_mutex_unlock(&g_gc_lock);
}

CUresult hook_graph_copy_before_launch(CUgraphExec exec, CUstream stream,
                                       int per_thread,
                                       CUgraphExec* selected_exec)
{
    if (selected_exec) *selected_exec = exec;
    if (!hook_graph_lifecycle_enabled()) return 0;
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    if (!plan) { pthread_mutex_unlock(&g_gc_lock); return 0; }
    int emit_first_replay = plan->uva_count && !plan->first_replay_recorded;
    if (emit_first_replay) plan->first_replay_recorded = 1;
    if (plan->protected_count && plan->in_flight) {
        pthread_mutex_unlock(&g_gc_lock);
        LOG_E("concurrent launch of protected Graph exec=%p rejected", exec);
        return GC_ERROR_NOT_READY;
    }
    if (plan->protected_count) {
        plan->in_flight = 1;
        plan->last_stream = stream;
        plan->last_per_thread = per_thread;
    }
    if (plan->native_plan) {
        plan->last_stream = stream;
        plan->last_per_thread = per_thread;
    }
    pthread_mutex_unlock(&g_gc_lock);

    if (emit_first_replay) {
        __atomic_fetch_add(&g_gc_uva_first_replays, 1, __ATOMIC_RELAXED);
        gc_emit_uva_entries(plan->uva_entries, exec, "first_replay", 1);
    }
    if (plan->native_plan) {
        if (!hook_graph_native_before_launch) return GC_ERROR_NOT_SUPPORTED;
        void* actual_exec = NULL;
        CUresult native_rc = (CUresult)hook_graph_native_before_launch(
            plan->native_plan, stream, per_thread, &actual_exec);
        if (native_rc == 0 && selected_exec)
            *selected_exec = (CUgraphExec)actual_exec;
        if (native_rc == 0)
            __atomic_fetch_add(&g_gc_launches, 1, __ATOMIC_RELAXED);
        return native_rc;
    }
    if (!plan->protected_count) return 0;

    int submitted_htod = 0;
    for (gc_entry_t* e = plan->entries; e; e = e->next) {
        if (e->direction != GC_DIR_HTOD) continue;
        CUresult rc = hook_copy_graph_htod_async(
            e->staging, e->original.srcHost, e->bytes, stream, per_thread);
        if (rc != 0) { gc_abort_launch(plan, stream); return rc; }
        submitted_htod = 1;
        __atomic_fetch_add(&g_gc_htod, 1, __ATOMIC_RELAXED);
    }
    // Do not enqueue the graph until HtoD authentication has succeeded.
    // Native-like async copy alone can report at a later boundary, but a Graph
    // would otherwise consume ciphertext before that boundary.
    if (submitted_htod) {
        CUresult auth_rc = hook_copy_graph_synchronize(stream, per_thread);
        if (auth_rc != 0) {
            pthread_mutex_lock(&g_gc_lock);
            plan->in_flight = 0;
            pthread_mutex_unlock(&g_gc_lock);
            return auth_rc;
        }
    }
    __atomic_fetch_add(&g_gc_launches, 1, __ATOMIC_RELAXED);
    return 0;
}

CUresult hook_graph_copy_after_launch(CUgraphExec exec,
                                      CUgraphExec selected_exec,
                                      CUstream stream,
                                      int per_thread, CUresult graph_rc)
{
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    pthread_mutex_unlock(&g_gc_lock);
    if (!plan) return graph_rc;
    if (plan->native_plan) {
        if (hook_graph_native_after_launch)
            hook_graph_native_after_launch(plan->native_plan, selected_exec,
                                           graph_rc);
        return graph_rc;
    }
    if (!plan->protected_count) return graph_rc;
    if (graph_rc != 0) { gc_abort_launch(plan, stream); return graph_rc; }

    for (gc_entry_t* e = plan->entries; e; e = e->next) {
        if (e->direction != GC_DIR_DTOH) continue;
        CUresult rc = hook_copy_graph_dtoh_async(
            e->original.dstHost, e->staging, e->bytes, stream, per_thread);
        if (rc != 0) { gc_abort_launch(plan, stream); return rc; }
        __atomic_fetch_add(&g_gc_dtoh, 1, __ATOMIC_RELAXED);
    }

    gc_release_cookie_t* cookie =
        (gc_release_cookie_t*)calloc(1, sizeof(*cookie));
    if (!cookie) { gc_abort_launch(plan, stream); return GC_ERROR_OUT_OF_MEMORY; }
    cookie->plan = plan;
    CUresult rc = real_launch_host(stream, gc_release_launch, cookie);
    if (rc != 0) {
        free(cookie);
        gc_abort_launch(plan, stream);
        return rc;
    }
    return 0;
}

CUresult hook_graph_copy_complete_stream(CUcontext context, CUstream stream,
                                         int per_thread)
{
    if (!hook_graph_native_complete_stream) return 0;
    CUresult first = 0;
    pthread_mutex_lock(&g_gc_lock);
    for (gc_exec_plan_t* plan = g_gc_plans; plan; plan = plan->next) {
        if (!plan->native_plan || (context && plan->context != context))
            continue;
        CUresult rc = (CUresult)hook_graph_native_complete_stream(
            plan->native_plan, stream, per_thread);
        if (first == 0 && rc != 0) first = rc;
    }
    pthread_mutex_unlock(&g_gc_lock);
    return first;
}

CUresult hook_graph_copy_complete_context(CUcontext context)
{
    if (!context || !hook_graph_native_complete_context) return 0;
    CUresult first = 0;
    pthread_mutex_lock(&g_gc_lock);
    for (gc_exec_plan_t* plan = g_gc_plans; plan; plan = plan->next) {
        if (!plan->native_plan || plan->context != context) continue;
        CUresult rc = (CUresult)hook_graph_native_complete_context(
            plan->native_plan);
        if (first == 0 && rc != 0) first = rc;
    }
    pthread_mutex_unlock(&g_gc_lock);
    return first;
}

void hook_graph_copy_release_context(CUcontext context)
{
    if (!context) return;
    gc_exec_plan_t* detached = NULL;
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t** link = &g_gc_plans;
    while (*link) {
        gc_exec_plan_t* plan = *link;
        if (plan->context != context) {
            link = &plan->next;
            continue;
        }
        *link = plan->next;
        plan->next = detached;
        detached = plan;
    }
    pthread_mutex_unlock(&g_gc_lock);

    while (detached) {
        gc_exec_plan_t* next = detached->next;
        if (detached->exec && real_exec_destroy)
            (void)real_exec_destroy(detached->exec);
        if (detached->native_plan && hook_graph_native_destroy)
            hook_graph_native_destroy(detached->native_plan);
        gc_free_entries(detached->entries);
        gc_free_uva_entries(detached->uva_entries);
        free(detached);
        detached = next;
    }
}

static CUresult gc_scan_kernel_params_temp(CUgraphNode node,
                                           const gc_kernel_params_t* params,
                                           hook_graph_copy_prepare_t** out)
{
    if (out) *out = NULL;
    if (!hook_uva_graph_scan_enabled()) return 0;
    hook_graph_copy_prepare_t* prep =
        (hook_graph_copy_prepare_t*)calloc(1, sizeof(*prep));
    if (!prep) return GC_ERROR_OUT_OF_MEMORY;
    CUresult rc = gc_scan_kernel_uva(prep, NULL, node, NULL, 0, params);
    if (out) *out = prep;
    else {
        gc_free_uva_entries(prep->uva_entries);
        free(prep);
    }
    return rc;
}

static void gc_free_prepare_scan(hook_graph_copy_prepare_t* prep)
{
    if (!prep) return;
    gc_free_uva_entries(prep->uva_entries);
    free(prep);
}

static CUresult gc_install_exec_uva_entries(CUgraphExec exec,
                                             CUgraphNode node,
                                             gc_uva_entry_t** entries_io,
                                             size_t count)
{
    gc_uva_entry_t* entries = entries_io ? *entries_io : NULL;
    gc_exec_plan_t* allocated = NULL;
    if (entries) {
        allocated = (gc_exec_plan_t*)calloc(1, sizeof(*allocated));
        if (!allocated) return GC_ERROR_OUT_OF_MEMORY;
        allocated->exec = exec;
        if (real_ctx_get) (void)real_ctx_get(&allocated->context);
    }

    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    if (!plan && entries) {
        plan = allocated;
        allocated = NULL;
        plan->next = g_gc_plans;
        g_gc_plans = plan;
        __atomic_fetch_add(&g_gc_uva_exec_plans, 1, __ATOMIC_RELAXED);
    }
    if (plan) {
        gc_uva_entry_t** link = &plan->uva_entries;
        while (*link) {
            if ((*link)->node == node) {
                gc_uva_entry_t* old = *link;
                *link = old->next;
                old->next = NULL;
                gc_free_uva_entries(old);
                if (plan->uva_count) plan->uva_count--;
                continue;
            }
            link = &(*link)->next;
        }
        while (entries) {
            gc_uva_entry_t* next = entries->next;
            if (!entries->graph) entries->graph = plan->graph;
            entries->next = plan->uva_entries;
            plan->uva_entries = entries;
            entries = next;
        }
        plan->uva_count += count;
        plan->first_replay_recorded = 0;
    }
    pthread_mutex_unlock(&g_gc_lock);
    free(allocated);
    if (entries_io) *entries_io = entries;
    return 0;
}

static CUresult gc_replace_exec_uva_plan(CUgraphExec exec, CUgraph graph,
                                         gc_uva_entry_t** entries_io,
                                         size_t count)
{
    gc_uva_entry_t* entries = entries_io ? *entries_io : NULL;
    gc_exec_plan_t* allocated = NULL;
    if (entries) {
        allocated = (gc_exec_plan_t*)calloc(1, sizeof(*allocated));
        if (!allocated) return GC_ERROR_OUT_OF_MEMORY;
        allocated->exec = exec;
        allocated->graph = graph;
        if (real_ctx_get) (void)real_ctx_get(&allocated->context);
    }
    gc_uva_entry_t* old = NULL;
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    if (!plan && entries) {
        plan = allocated;
        allocated = NULL;
        plan->next = g_gc_plans;
        g_gc_plans = plan;
        __atomic_fetch_add(&g_gc_uva_exec_plans, 1, __ATOMIC_RELAXED);
    }
    if (plan) {
        old = plan->uva_entries;
        plan->graph = graph;
        plan->uva_entries = entries;
        plan->uva_count = count;
        plan->first_replay_recorded = 0;
        entries = NULL;
    }
    pthread_mutex_unlock(&g_gc_lock);
    gc_free_uva_entries(old);
    free(allocated);
    if (entries_io) *entries_io = entries;
    return 0;
}

static CUresult HOOK_cuGraphKernelNodeSetParams(
    CUgraphNode node, const gc_kernel_params_t* params)
{
    __atomic_fetch_add(&g_gc_uva_node_sets, 1, __ATOMIC_RELAXED);
    if (!params || !real_kernel_set) return GC_ERROR_INVALID_VALUE;
    hook_graph_copy_prepare_t* scan = NULL;
    CUresult scan_rc = gc_scan_kernel_params_temp(node, params, &scan);
    if (scan_rc != 0) {
        if (scan && scan->uva_entries)
            gc_emit_uva_entries(scan->uva_entries, NULL,
                                "node_set_rejected", 0);
        __atomic_fetch_add(&g_gc_uva_rejected, 1, __ATOMIC_RELAXED);
        gc_free_prepare_scan(scan);
        return scan_rc;
    }
    CUresult rc = real_kernel_set(node, params);
    if (rc == 0 && scan && scan->uva_entries)
        gc_emit_uva_entries(scan->uva_entries, NULL, "node_set", 0);
    gc_free_prepare_scan(scan);
    return rc;
}

static CUresult HOOK_cuGraphExecKernelNodeSetParams(
    CUgraphExec exec, CUgraphNode node, const gc_kernel_params_t* params)
{
    __atomic_fetch_add(&g_gc_uva_exec_sets, 1, __ATOMIC_RELAXED);
    if (!params || !real_exec_kernel_set) return GC_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* existing = gc_find_plan_locked(exec);
    int busy = existing && existing->protected_count && existing->in_flight;
    int native_protected = existing && existing->native_plan;
    pthread_mutex_unlock(&g_gc_lock);
    if (busy) return GC_ERROR_NOT_READY;
    if (native_protected) {
        LOG_E("cuGraphExecKernelNodeSetParams on native UVA shadow plan is "
              "not atomically rebuildable yet; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }

    hook_graph_copy_prepare_t* scan = NULL;
    CUresult scan_rc = gc_scan_kernel_params_temp(node, params, &scan);
    if (scan_rc != 0) {
        if (scan && scan->uva_entries)
            gc_emit_uva_entries(scan->uva_entries, exec,
                                "exec_set_rejected", 0);
        __atomic_fetch_add(&g_gc_uva_rejected, 1, __ATOMIC_RELAXED);
        gc_free_prepare_scan(scan);
        return scan_rc;
    }
    if (hook_uva_encrypt_enabled() && scan && scan->uva_count) {
        if (scan->uva_entries)
            gc_emit_uva_entries(scan->uva_entries, exec,
                                "exec_set_rejected", 0);
        __atomic_fetch_add(&g_gc_uva_rejected, 1, __ATOMIC_RELAXED);
        gc_free_prepare_scan(scan);
        LOG_E("cuGraphExecKernelNodeSetParams introduces direct UVA without "
              "atomic native-plan rebuild; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }
    CUresult rc = real_exec_kernel_set(exec, node, params);
    if (rc == 0 && scan) {
        gc_uva_entry_t* to_install = scan->uva_entries;
        size_t count = scan->uva_count;
        scan->uva_entries = NULL;
        if (to_install)
            gc_emit_uva_entries(to_install, exec, "exec_set", 0);
        CUresult install_rc = gc_install_exec_uva_entries(
            exec, node, &to_install, count);
        if (install_rc != 0) {
            gc_free_uva_entries(to_install);
            gc_free_prepare_scan(scan);
            LOG_E("Graph exec kernel params changed but UVA plan publish failed; "
                  "poisoning update path fail-closed");
            return install_rc;
        }
    }
    gc_free_prepare_scan(scan);
    return rc;
}

static CUresult HOOK_cuGraphAddMemcpyNode(CUgraphNode* node, CUgraph graph,
                                          const CUgraphNode* deps, size_t ndeps,
                                          const gc_memcpy3d_t* params,
                                          CUcontext context)
{
    __atomic_fetch_add(&g_gc_add_seen, 1, __ATOMIC_RELAXED);
    if (params) {
        gc_direction_t d = gc_direction(params);
        LOG_D("cuGraphAddMemcpyNode direction=%d bytes=%zu", d,
              params->WidthInBytes);
    }
    return real_add_memcpy(node, graph, deps, ndeps, params, context);
}

static CUresult HOOK_cuGraphMemcpyNodeSetParams(CUgraphNode node,
                                                const gc_memcpy3d_t* params)
{
    __atomic_fetch_add(&g_gc_set_seen, 1, __ATOMIC_RELAXED);
    return real_memcpy_set(node, params);
}

static CUresult HOOK_cuGraphExecMemcpyNodeSetParams(
    CUgraphExec exec, CUgraphNode node, const gc_memcpy3d_t* params,
    CUcontext context)
{
    if (!params) return GC_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    if (plan && plan->native_plan) {
        pthread_mutex_unlock(&g_gc_lock);
        LOG_E("cuGraphExecMemcpyNodeSetParams on native UVA shadow plan is "
              "not supported; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }
    gc_entry_t* e = gc_find_entry(plan, node);
    if (!e) {
        pthread_mutex_unlock(&g_gc_lock);
        return real_exec_memcpy_set(exec, node, params, context);
    }
    if (plan->in_flight) {
        pthread_mutex_unlock(&g_gc_lock);
        return GC_ERROR_NOT_READY;
    }
    gc_direction_t d = gc_direction(params);
    if (d != e->direction || !gc_is_supported_1d(params, d)) {
        pthread_mutex_unlock(&g_gc_lock);
        LOG_E("protected Graph memcpy parameter update changes unsupported shape/direction");
        return GC_ERROR_NOT_SUPPORTED;
    }
    CUdeviceptr new_stage = e->staging;
    size_t new_cap = e->capacity;
    if (params->WidthInBytes > e->capacity) {
        CUresult alloc_rc = real_mem_alloc(&new_stage, params->WidthInBytes);
        if (alloc_rc != 0) { pthread_mutex_unlock(&g_gc_lock); return alloc_rc; }
        new_cap = params->WidthInBytes;
    }
    gc_memcpy3d_t saved_original = e->original;
    gc_memcpy3d_t saved_internal = e->internal;
    CUdeviceptr saved_stage = e->staging;
    size_t saved_cap = e->capacity;
    e->original = *params;
    e->bytes = params->WidthInBytes;
    e->staging = new_stage;
    e->capacity = new_cap;
    gc_make_internal(e);
    CUresult rc = real_exec_memcpy_set(exec, node, &e->internal, context);
    if (rc != 0) {
        e->original = saved_original;
        e->internal = saved_internal;
        e->staging = saved_stage;
        e->capacity = saved_cap;
        e->bytes = saved_original.WidthInBytes;
        if (new_stage != saved_stage) real_mem_free(new_stage);
    } else if (new_stage != saved_stage) {
        real_mem_free(saved_stage);
    }
    pthread_mutex_unlock(&g_gc_lock);
    return rc;
}

static CUresult HOOK_cuGraphExecUpdate(CUgraphExec exec, CUgraph graph,
                                       void* result_info)
{
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    int protected_copy = plan && (plan->protected_count || plan->native_plan);
    int busy = protected_copy && plan->in_flight;
    pthread_mutex_unlock(&g_gc_lock);
    if (busy) return GC_ERROR_NOT_READY;
    if (protected_copy) {
        __atomic_fetch_add(&g_gc_exec_updates_rejected, 1, __ATOMIC_RELAXED);
        LOG_E("cuGraphExecUpdate on protected PCIe graph is not yet topology-safe; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }

    if (!hook_uva_graph_scan_enabled() && !hook_graph_copy_enabled())
        return real_exec_update(exec, graph, result_info);

    hook_graph_copy_prepare_t* scan =
        (hook_graph_copy_prepare_t*)calloc(1, sizeof(*scan));
    if (!scan) return GC_ERROR_OUT_OF_MEMORY;
    scan->graph = graph;
    scan->protect_copy = hook_graph_copy_enabled();
    CUresult scan_rc = gc_scan_graph(scan);
    if (scan_rc == 0 && scan->protected_count) {
        LOG_E("cuGraphExecUpdate introduces PCIe memcpy nodes that cannot be "
              "atomically transformed yet; fail-closed");
        scan_rc = GC_ERROR_NOT_SUPPORTED;
    }
    if (scan_rc == 0 && hook_uva_encrypt_enabled() && scan->uva_count) {
        LOG_E("cuGraphExecUpdate introduces direct UVA without atomic "
              "native-plan replacement; fail-closed");
        scan_rc = GC_ERROR_NOT_SUPPORTED;
    }
    if (scan_rc != 0) {
        if (scan->uva_entries)
            gc_emit_uva_entries(scan->uva_entries, exec,
                                "exec_update_rejected", 0);
        __atomic_fetch_add(&g_gc_uva_rejected, 1, __ATOMIC_RELAXED);
        gc_free_entries(scan->entries);
        gc_free_prepare_scan(scan);
        return scan_rc;
    }

    CUresult rc = real_exec_update(exec, graph, result_info);
    if (rc == 0) {
        __atomic_fetch_add(&g_gc_uva_exec_updates, 1, __ATOMIC_RELAXED);
        if (scan->uva_entries)
            gc_emit_uva_entries(scan->uva_entries, exec,
                                "exec_update", 0);
        gc_uva_entry_t* entries = scan->uva_entries;
        size_t count = scan->uva_count;
        scan->uva_entries = NULL;
        CUresult install_rc = gc_replace_exec_uva_plan(
            exec, graph, &entries, count);
        if (install_rc != 0) {
            gc_free_uva_entries(entries);
            LOG_E("cuGraphExecUpdate succeeded but observation-plan publish "
                  "failed rc=%d; execution result remains Driver success",
                  install_rc);
        }
    }
    gc_free_entries(scan->entries);
    gc_free_prepare_scan(scan);
    return rc;
}

static CUresult HOOK_cuGraphExecDestroy(CUgraphExec exec)
{
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t** link = &g_gc_plans;
    gc_exec_plan_t* plan = NULL;
    while (*link) {
        if ((*link)->exec == exec) {
            plan = *link;
            *link = plan->next;
            break;
        }
        link = &(*link)->next;
    }
    pthread_mutex_unlock(&g_gc_lock);
    int native_busy = plan && plan->native_plan &&
        hook_graph_native_is_in_flight &&
        hook_graph_native_is_in_flight(plan->native_plan);
    int native_safe_to_free = !native_busy;
    if (native_busy && real_ctx_sync) {
        CUresult sync_rc = real_ctx_sync();
        native_safe_to_free = sync_rc == 0;
        if (!native_safe_to_free)
            LOG_E("native Graph exec destroy could not prove context "
                  "completion rc=%d; persistent shadow quarantined", sync_rc);
    }
    if (plan && plan->in_flight && plan->last_stream && real_stream_sync)
        (void)real_stream_sync(plan->last_stream);
    CUresult rc = real_exec_destroy(exec);
    if (plan) {
        gc_free_entries(plan->entries);
        gc_free_uva_entries(plan->uva_entries);
        if (plan->native_plan && native_safe_to_free &&
            hook_graph_native_destroy)
            hook_graph_native_destroy(plan->native_plan);
        free(plan);
    }
    return rc;
}

static void gc_summary(void)
{
    fprintf(stderr,
            "[GRAPH-COPY-SUMMARY] add=%llu set=%llu protected_exec=%llu "
            "launch=%llu htod=%llu dtoh=%llu rejected=%llu exec_update_rejected=%llu\n",
            (unsigned long long)g_gc_add_seen,
            (unsigned long long)g_gc_set_seen,
            (unsigned long long)g_gc_instantiated,
            (unsigned long long)g_gc_launches,
            (unsigned long long)g_gc_htod,
            (unsigned long long)g_gc_dtoh,
            (unsigned long long)g_gc_rejected,
            (unsigned long long)g_gc_exec_updates_rejected);
    fprintf(stderr,
            "[GRAPH-UVA-SUMMARY] nodes_scanned=%llu args_examined=%llu "
            "mapped=%llu managed=%llu host_vmm=%llu attr_fallback=%llu "
            "reservations=%llu unscannable=%llu exec_plans=%llu "
            "first_replays=%llu rejected=%llu node_sets=%llu exec_sets=%llu "
            "exec_updates=%llu\n",
            (unsigned long long)g_gc_uva_nodes_scanned,
            (unsigned long long)g_gc_uva_args_examined,
            (unsigned long long)g_gc_uva_mapped_hits,
            (unsigned long long)g_gc_uva_managed_hits,
            (unsigned long long)g_gc_uva_host_vmm_hits,
            (unsigned long long)g_gc_uva_attr_hits,
            (unsigned long long)g_gc_uva_reservations,
            (unsigned long long)g_gc_uva_unscannable,
            (unsigned long long)g_gc_uva_exec_plans,
            (unsigned long long)g_gc_uva_first_replays,
            (unsigned long long)g_gc_uva_rejected,
            (unsigned long long)g_gc_uva_node_sets,
            (unsigned long long)g_gc_uva_exec_sets,
            (unsigned long long)g_gc_uva_exec_updates);
}

void hook_graph_copy_register(void)
{
    if (g_gc_registered) return;
    real_get_nodes = (gc_get_nodes_fn)hook_resolve_cuda_symbol("cuGraphGetNodes");
    real_get_edges = (gc_get_edges_fn)hook_resolve_cuda_symbol("cuGraphGetEdges_v2");
    if (!real_get_edges)
        real_get_edges = (gc_get_edges_fn)hook_resolve_cuda_symbol("cuGraphGetEdges");
    real_node_type = (gc_node_type_fn)hook_resolve_cuda_symbol("cuGraphNodeGetType");
    real_memcpy_get = (gc_memcpy_get_fn)hook_resolve_cuda_symbol("cuGraphMemcpyNodeGetParams");
    real_memcpy_set = (gc_memcpy_set_fn)hook_resolve_cuda_symbol("cuGraphMemcpyNodeSetParams");
    real_child_get = (gc_child_get_fn)hook_resolve_cuda_symbol("cuGraphChildGraphNodeGetGraph");
    real_exec_memcpy_set = (gc_exec_memcpy_set_fn)
        hook_resolve_cuda_symbol("cuGraphExecMemcpyNodeSetParams");
    real_exec_destroy = (gc_exec_destroy_fn)hook_resolve_cuda_symbol("cuGraphExecDestroy");
    real_exec_update = (gc_exec_update_fn)hook_resolve_cuda_symbol("cuGraphExecUpdate_v2");
    if (!real_exec_update)
        real_exec_update = (gc_exec_update_fn)hook_resolve_cuda_symbol("cuGraphExecUpdate");
    real_add_memcpy = (gc_add_memcpy_fn)hook_resolve_cuda_symbol("cuGraphAddMemcpyNode");
    real_mem_alloc = (gc_mem_alloc_fn)hook_resolve_cuda_symbol("cuMemAlloc_v2");
    if (!real_mem_alloc) real_mem_alloc = (gc_mem_alloc_fn)hook_resolve_cuda_symbol("cuMemAlloc");
    real_mem_free = (gc_mem_free_fn)hook_resolve_cuda_symbol("cuMemFree_v2");
    if (!real_mem_free) real_mem_free = (gc_mem_free_fn)hook_resolve_cuda_symbol("cuMemFree");
    real_ctx_get = (gc_ctx_get_fn)hook_resolve_cuda_symbol("cuCtxGetCurrent");
    real_ctx_sync = (gc_ctx_sync_fn)hook_resolve_cuda_symbol("cuCtxSynchronize");
    real_stream_sync = (gc_stream_sync_fn)hook_resolve_cuda_symbol("cuStreamSynchronize");
    real_launch_host = (gc_launch_host_fn)hook_resolve_cuda_symbol("cuLaunchHostFunc");
    real_pointer_attr = (gc_pointer_attr_fn)hook_resolve_cuda_symbol("cuPointerGetAttribute_v2");
    if (!real_pointer_attr)
        real_pointer_attr = (gc_pointer_attr_fn)hook_resolve_cuda_symbol("cuPointerGetAttribute");
    real_kernel_get = (gc_kernel_get_fn)
        hook_resolve_cuda_symbol("cuGraphKernelNodeGetParams_v2");
    if (!real_kernel_get)
        real_kernel_get = (gc_kernel_get_fn)
            hook_resolve_cuda_symbol("cuGraphKernelNodeGetParams");
    real_kernel_set = (gc_kernel_set_fn)
        hook_resolve_cuda_symbol("cuGraphKernelNodeSetParams_v2");
    if (!real_kernel_set)
        real_kernel_set = (gc_kernel_set_fn)
            hook_resolve_cuda_symbol("cuGraphKernelNodeSetParams");
    real_exec_kernel_set = (gc_exec_kernel_set_fn)
        hook_resolve_cuda_symbol("cuGraphExecKernelNodeSetParams_v2");
    if (!real_exec_kernel_set)
        real_exec_kernel_set = (gc_exec_kernel_set_fn)
            hook_resolve_cuda_symbol("cuGraphExecKernelNodeSetParams");

    if (!real_get_nodes || !real_get_edges || !real_node_type ||
        !real_memcpy_get || !real_memcpy_set || !real_exec_memcpy_set ||
        !real_exec_destroy || !real_exec_update || !real_mem_alloc ||
        !real_mem_free || !real_ctx_get || !real_stream_sync ||
        !real_launch_host) {
        LOG_E("Graph memcpy prerequisites missing; PCIe graph nodes will not be protected");
        return;
    }

    if (real_add_memcpy)
        hook_register_symbol("cuGraphAddMemcpyNode", (void**)&real_add_memcpy,
                             (void*)HOOK_cuGraphAddMemcpyNode);
    hook_register_symbol("cuGraphMemcpyNodeSetParams", (void**)&real_memcpy_set,
                         (void*)HOOK_cuGraphMemcpyNodeSetParams);
    hook_register_symbol("cuGraphExecMemcpyNodeSetParams",
                         (void**)&real_exec_memcpy_set,
                         (void*)HOOK_cuGraphExecMemcpyNodeSetParams);
    if (real_kernel_set)
        hook_register_symbol("cuGraphKernelNodeSetParams",
                             (void**)&real_kernel_set,
                             (void*)HOOK_cuGraphKernelNodeSetParams);
    if (real_kernel_set)
        hook_register_symbol("cuGraphKernelNodeSetParams_v2",
                             (void**)&real_kernel_set,
                             (void*)HOOK_cuGraphKernelNodeSetParams);
    if (real_exec_kernel_set)
        hook_register_symbol("cuGraphExecKernelNodeSetParams",
                             (void**)&real_exec_kernel_set,
                             (void*)HOOK_cuGraphExecKernelNodeSetParams);
    if (real_exec_kernel_set)
        hook_register_symbol("cuGraphExecKernelNodeSetParams_v2",
                             (void**)&real_exec_kernel_set,
                             (void*)HOOK_cuGraphExecKernelNodeSetParams);
    hook_register_symbol("cuGraphExecDestroy", (void**)&real_exec_destroy,
                         (void*)HOOK_cuGraphExecDestroy);
    hook_register_symbol("cuGraphExecUpdate", (void**)&real_exec_update,
                         (void*)HOOK_cuGraphExecUpdate);
    hook_register_symbol("cuGraphExecUpdate_v2", (void**)&real_exec_update,
                         (void*)HOOK_cuGraphExecUpdate);
    g_gc_registered = 1;
    (void)atexit(gc_summary);
    LOG_I("Graph lifecycle registered (memcpy protect + kernel UVA scan/fail-closed)");
}

CUresult cuGraphAddMemcpyNode(CUgraphNode* n, CUgraph g,
                              const CUgraphNode* d, size_t nd,
                              const void* p, CUcontext c)
{
    return HOOK_cuGraphAddMemcpyNode(n, g, d, nd,
                                     (const gc_memcpy3d_t*)p, c);
}

CUresult cuGraphMemcpyNodeSetParams(CUgraphNode n, const void* p)
{
    return HOOK_cuGraphMemcpyNodeSetParams(n, (const gc_memcpy3d_t*)p);
}

CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec e, CUgraphNode n,
                                        const void* p, CUcontext c)
{
    return HOOK_cuGraphExecMemcpyNodeSetParams(
        e, n, (const gc_memcpy3d_t*)p, c);
}

CUresult cuGraphKernelNodeSetParams(CUgraphNode n, const void* p)
{
    return HOOK_cuGraphKernelNodeSetParams(
        n, (const gc_kernel_params_t*)p);
}

CUresult cuGraphKernelNodeSetParams_v2(CUgraphNode n, const void* p)
{
    return HOOK_cuGraphKernelNodeSetParams(
        n, (const gc_kernel_params_t*)p);
}

CUresult cuGraphExecKernelNodeSetParams(CUgraphExec e, CUgraphNode n,
                                        const void* p)
{
    return HOOK_cuGraphExecKernelNodeSetParams(
        e, n, (const gc_kernel_params_t*)p);
}

CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec e, CUgraphNode n,
                                           const void* p)
{
    return HOOK_cuGraphExecKernelNodeSetParams(
        e, n, (const gc_kernel_params_t*)p);
}

CUresult cuGraphExecDestroy(CUgraphExec e) { return HOOK_cuGraphExecDestroy(e); }
CUresult cuGraphExecUpdate(CUgraphExec e, CUgraph g, void* r)
{
    return HOOK_cuGraphExecUpdate(e, g, r);
}
CUresult cuGraphExecUpdate_v2(CUgraphExec e, CUgraph g, void* r)
{
    return HOOK_cuGraphExecUpdate(e, g, r);
}
