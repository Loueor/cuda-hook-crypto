// CUDA Graph memcpy protection for the PCIe threat boundary.
//
// A graph memcpy node executes inside cuGraphLaunch and therefore bypasses the
// ordinary cuMemcpy* wrappers.  At instantiation we replace supported root HtoD
// and leaf DtoH nodes with DtoD copies through private device staging.  Each
// host graph launch then submits the existing protected async transaction
// before/after the graph.  Unsupported PCIe shapes are rejected fail-closed.

#include "hook_graph_copy.h"
#include "hook_copy.h"
#include "hook_dispatch.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOG_MODULE     "GRAPH-COPY"
#define LOG_MODULE_BIT LOG_MODULE_COPY

enum {
    GC_MEMORYTYPE_HOST = 1,
    GC_MEMORYTYPE_DEVICE = 2,
    GC_MEMORYTYPE_ARRAY = 3,
    GC_MEMORYTYPE_UNIFIED = 4,
    GC_POINTER_ATTRIBUTE_MEMORY_TYPE = 2,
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
typedef CUresult (*gc_stream_sync_fn)(CUstream);
typedef void (*gc_host_fn)(void*);
typedef CUresult (*gc_launch_host_fn)(CUstream, gc_host_fn, void*);
typedef CUresult (*gc_pointer_attr_fn)(void*, int, CUdeviceptr);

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
static gc_stream_sync_fn real_stream_sync;
static gc_launch_host_fn real_launch_host;
static gc_pointer_attr_fn real_pointer_attr;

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

struct hook_graph_copy_prepare_s {
    CUgraph graph;
    CUcontext context;
    gc_entry_t* entries;
    size_t protected_count;
    int modified;
};

typedef struct gc_exec_plan_s {
    CUgraphExec exec;
    CUcontext context;
    gc_entry_t* entries;
    size_t protected_count;
    int in_flight;
    CUstream last_stream;
    int last_per_thread;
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

static CUresult gc_scan_graph(hook_graph_copy_prepare_t* prep)
{
    size_t count = 0;
    CUresult rc = real_get_nodes(prep->graph, NULL, &count);
    if (rc != 0 || !count) return rc;
    CUgraphNode* nodes = (CUgraphNode*)calloc(count, sizeof(*nodes));
    if (!nodes) return GC_ERROR_OUT_OF_MEMORY;
    rc = real_get_nodes(prep->graph, nodes, &count);
    if (rc != 0) { free(nodes); return rc; }

    for (size_t i = 0; i < count; ++i) {
        CUgraphNodeType type = -1;
        if (real_node_type(nodes[i], &type) != 0) continue;
        if (type == CU_GRAPH_NODE_TYPE_CHILD_GRAPH) {
            CUgraph child = NULL;
            if (real_child_get && real_child_get(nodes[i], &child) == 0 && child) {
                size_t child_count = 0;
                if (real_get_nodes(child, NULL, &child_count) == 0 && child_count) {
                    // A child graph's root/leaf nodes are not necessarily root/leaf
                    // in the parent. Reject any hidden PCIe memcpy fail-closed.
                    CUgraphNode* cn = (CUgraphNode*)calloc(child_count, sizeof(*cn));
                    if (!cn) { rc = GC_ERROR_OUT_OF_MEMORY; break; }
                    if (real_get_nodes(child, cn, &child_count) == 0) {
                        for (size_t j = 0; j < child_count; ++j) {
                            CUgraphNodeType ct = -1;
                            gc_memcpy3d_t cp;
                            memset(&cp, 0, sizeof(cp));
                            if (real_node_type(cn[j], &ct) == 0 &&
                                ct == CU_GRAPH_NODE_TYPE_MEMCPY &&
                                real_memcpy_get(cn[j], &cp) == 0 &&
                                gc_direction(&cp) != GC_DIR_NONE) {
                                LOG_E("PCIe memcpy inside child graph is unsupported; fail-closed");
                                rc = GC_ERROR_NOT_SUPPORTED;
                                break;
                            }
                        }
                    }
                    free(cn);
                    if (rc != 0) break;
                }
            }
            continue;
        }
        if (type != CU_GRAPH_NODE_TYPE_MEMCPY) continue;

        gc_memcpy3d_t params;
        memset(&params, 0, sizeof(params));
        rc = real_memcpy_get(nodes[i], &params);
        if (rc != 0) break;
        gc_direction_t dir = gc_direction(&params);
        if (dir == GC_DIR_NONE) continue;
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
        gc_count_edges(prep->graph, e->node, &e->incoming, &e->outgoing);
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

int hook_graph_copy_enabled(void)
{
    return g_gc_registered && !g_hook_cfg.passthrough &&
           g_hook_cfg.enable_copy && g_hook_cfg.encrypt_copy &&
           g_hook_cfg.copy_fail_closed;
}

CUresult hook_graph_copy_prepare(CUgraph graph, uint64_t flags,
                                 hook_graph_copy_prepare_t** out)
{
    if (out) *out = NULL;
    if (!hook_graph_copy_enabled() || !graph) return 0;
    if (flags & GC_DEVICE_LAUNCH_FLAG) {
        LOG_E("device-launch Graph may bypass host launch protection; fail-closed");
        __atomic_fetch_add(&g_gc_rejected, 1, __ATOMIC_RELAXED);
        return GC_ERROR_NOT_SUPPORTED;
    }
    hook_graph_copy_prepare_t* prep =
        (hook_graph_copy_prepare_t*)calloc(1, sizeof(*prep));
    if (!prep) return GC_ERROR_OUT_OF_MEMORY;
    prep->graph = graph;
    if (!real_ctx_get || real_ctx_get(&prep->context) != 0 || !prep->context) {
        free(prep);
        return GC_ERROR_INVALID_VALUE;
    }
    CUresult rc = gc_scan_graph(prep);
    if (rc != 0) {
        __atomic_fetch_add(&g_gc_rejected, 1, __ATOMIC_RELAXED);
        gc_free_entries(prep->entries);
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
    if (result == 0 && exec && prep->protected_count) {
        gc_exec_plan_t* plan = (gc_exec_plan_t*)calloc(1, sizeof(*plan));
        if (!plan) {
            LOG_E("cannot publish Graph copy plan after instantiate; destroying exec fail-closed");
            if (real_exec_destroy) (void)real_exec_destroy(exec);
            gc_free_entries(prep->entries);
            prep->entries = NULL;
            result = GC_ERROR_OUT_OF_MEMORY;
        } else {
            plan->exec = exec;
            plan->context = prep->context;
            plan->entries = prep->entries;
            plan->protected_count = prep->protected_count;
            pthread_mutex_lock(&g_gc_lock);
            plan->next = g_gc_plans;
            g_gc_plans = plan;
            pthread_mutex_unlock(&g_gc_lock);
            prep->entries = NULL;
            __atomic_fetch_add(&g_gc_instantiated, 1, __ATOMIC_RELAXED);
            LOG_I("protected Graph exec=%p PCIe nodes=%zu", exec,
                  prep->protected_count);
        }
    }
    gc_free_entries(prep->entries);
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
                                       int per_thread)
{
    if (!hook_graph_copy_enabled()) return 0;
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    if (!plan) { pthread_mutex_unlock(&g_gc_lock); return 0; }
    if (plan->in_flight) {
        pthread_mutex_unlock(&g_gc_lock);
        LOG_E("concurrent launch of protected Graph exec=%p rejected", exec);
        return GC_ERROR_NOT_READY;
    }
    plan->in_flight = 1;
    plan->last_stream = stream;
    plan->last_per_thread = per_thread;
    pthread_mutex_unlock(&g_gc_lock);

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

CUresult hook_graph_copy_after_launch(CUgraphExec exec, CUstream stream,
                                      int per_thread, CUresult graph_rc)
{
    pthread_mutex_lock(&g_gc_lock);
    gc_exec_plan_t* plan = gc_find_plan_locked(exec);
    pthread_mutex_unlock(&g_gc_lock);
    if (!plan) return graph_rc;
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
    pthread_mutex_unlock(&g_gc_lock);
    if (plan) {
        __atomic_fetch_add(&g_gc_exec_updates_rejected, 1, __ATOMIC_RELAXED);
        LOG_E("cuGraphExecUpdate on protected PCIe graph is not yet topology-safe; fail-closed");
        return GC_ERROR_NOT_SUPPORTED;
    }
    return real_exec_update(exec, graph, result_info);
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
    if (plan && plan->in_flight && real_stream_sync)
        (void)real_stream_sync(plan->last_stream);
    CUresult rc = real_exec_destroy(exec);
    if (plan) { gc_free_entries(plan->entries); free(plan); }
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
    real_stream_sync = (gc_stream_sync_fn)hook_resolve_cuda_symbol("cuStreamSynchronize");
    real_launch_host = (gc_launch_host_fn)hook_resolve_cuda_symbol("cuLaunchHostFunc");
    real_pointer_attr = (gc_pointer_attr_fn)hook_resolve_cuda_symbol("cuPointerGetAttribute_v2");
    if (!real_pointer_attr)
        real_pointer_attr = (gc_pointer_attr_fn)hook_resolve_cuda_symbol("cuPointerGetAttribute");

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
    hook_register_symbol("cuGraphExecDestroy", (void**)&real_exec_destroy,
                         (void*)HOOK_cuGraphExecDestroy);
    hook_register_symbol("cuGraphExecUpdate", (void**)&real_exec_update,
                         (void*)HOOK_cuGraphExecUpdate);
    hook_register_symbol("cuGraphExecUpdate_v2", (void**)&real_exec_update,
                         (void*)HOOK_cuGraphExecUpdate);
    g_gc_registered = 1;
    (void)atexit(gc_summary);
    LOG_I("Graph memcpy protector registered (root HtoD / leaf DtoH, fail-closed)");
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

CUresult cuGraphExecDestroy(CUgraphExec e) { return HOOK_cuGraphExecDestroy(e); }
CUresult cuGraphExecUpdate(CUgraphExec e, CUgraph g, void* r)
{
    return HOOK_cuGraphExecUpdate(e, g, r);
}
CUresult cuGraphExecUpdate_v2(CUgraphExec e, CUgraph g, void* r)
{
    return HOOK_cuGraphExecUpdate(e, g, r);
}
