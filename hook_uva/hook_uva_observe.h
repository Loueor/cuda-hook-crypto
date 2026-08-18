#ifndef HOOK_UVA_OBSERVE_H
#define HOOK_UVA_OBSERVE_H

#include "hook_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    UVA_OBS_PINNED = 1,
    UVA_OBS_PINNED_REGISTERED,
    UVA_OBS_MANAGED,
    UVA_OBS_VMM_RESERVATION,
    UVA_OBS_VMM_MAPPING,
    UVA_OBS_DEVICE,
} uva_obs_kind_t;

typedef struct {
    uint64_t       id;
    uva_obs_kind_t kind;
    uintptr_t      base;
    size_t         size;
    uintptr_t      host_base;
    uintptr_t      device_alias;
    size_t         offset;
    unsigned int   flags;
    unsigned long long handle;
    int            location_type;
    int            location_id;
    int            mapped;
    int            host_visible;
} uva_obs_match_t;

typedef CUresult (*uva_obs_snapshot_fn)(void* dst, CUdeviceptr src, size_t size);
typedef CUresult (*uva_obs_pointer_attr_fn)(void* data, int attribute, CUdeviceptr ptr);

/* ABI-compatible subset of cuda.h.  This project intentionally supplies its
 * own minimal Driver API types instead of including cuda.h in hook_common.h. */
typedef struct {
    int type;
    int id;
} uva_obs_mem_location_t;

typedef struct {
    int type;
    int requested_handle_types;
    uva_obs_mem_location_t location;
    void* win32_handle_metadata;
    struct {
        unsigned char compression_type;
        unsigned char gpu_direct_rdma_capable;
        unsigned short usage;
        unsigned char reserved[4];
    } alloc_flags;
} uva_obs_mem_allocation_prop_t;

typedef struct {
    uva_obs_mem_location_t location;
    int flags;
} uva_obs_mem_access_desc_t;

#define UVA_OBS_MEM_LOCATION_TYPE_HOST 2
#define UVA_OBS_MEM_LOCATION_TYPE_HOST_NUMA 3
#define UVA_OBS_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT 4

void uva_obs_init(void);
void uva_obs_set_snapshot_fn(uva_obs_snapshot_fn snapshot_fn);
void uva_obs_set_pointer_attr_fn(uva_obs_pointer_attr_fn pointer_attr_fn);

uint64_t uva_obs_add_host(void* base, size_t size, unsigned int flags,
                          uva_obs_kind_t kind);
uint64_t uva_obs_add_managed(CUdeviceptr base, size_t size, unsigned int flags);
void     uva_obs_link_device_alias(void* host_ptr, CUdeviceptr device_ptr);
void     uva_obs_remove_host(void* base);
void     uva_obs_remove_managed(CUdeviceptr base);
uint64_t uva_obs_add_device(CUdeviceptr base, size_t size,
                            const char* creation_api, void* stream);
void     uva_obs_free_device(CUdeviceptr base, const char* free_api,
                             void* stream, int pending);

void uva_obs_vmm_reserve(CUdeviceptr base, size_t size, size_t alignment,
                         CUdeviceptr requested, unsigned long long flags);
void uva_obs_vmm_address_free(CUdeviceptr base, size_t size);
void uva_obs_vmm_create(unsigned long long handle, size_t size,
                        const void* prop,
                        unsigned long long flags);
void uva_obs_vmm_map(CUdeviceptr base, size_t size, size_t offset,
                     unsigned long long handle, unsigned long long flags);
void uva_obs_vmm_set_access(CUdeviceptr base, size_t size,
                            const void* desc, size_t count);
void uva_obs_vmm_unmap(CUdeviceptr base, size_t size);
void uva_obs_vmm_release(unsigned long long handle);

int  uva_obs_lookup(uintptr_t candidate, uva_obs_match_t* out);
int  uva_obs_lookup_reservation(uintptr_t candidate, uva_obs_match_t* out);
void uva_obs_note_launch(void* function, const char* kernel_name,
                         int arg_index, uintptr_t candidate,
                         void* stream, const uva_obs_match_t* match);
void uva_obs_note_graph_arg(void* graph, void* exec, void* node,
                            void* parent_node, unsigned int child_depth,
                            void* function, const char* kernel_name,
                            int arg_index, uintptr_t candidate,
                            const uva_obs_match_t* match,
                            const char* fallback_kind,
                            const char* phase, int direct_pcie,
                            int capture_replay_backtrace);
void uva_obs_note_copy(const char* api, const char* direction,
                       uintptr_t src, uintptr_t dst, size_t size,
                       void* stream, CUresult result);
void uva_obs_note_copy_ex(const char* api, const char* direction,
                          uintptr_t src, uintptr_t dst, size_t size,
                          void* stream, CUresult result,
                          int protected_copy, const char* protection_result);
void uva_obs_dump_summary(FILE* out);

#ifdef __cplusplus
}
#endif

#endif
