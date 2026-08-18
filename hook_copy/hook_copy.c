// =============================================================================
// hook_copy.c — 拦截 cuMemcpy* 系列做 AES-GCM 加解密
//
// 改动 (Phase 3.1): 支持 _ptds / _ptsz 变体
//
// CUDA 11+ 把每个 cuMemcpy 拆成两套符号:
//   - 无后缀:  传统行为 (NULL stream = 全局 stream 0)
//   - _ptds:   per-thread default stream (Runtime API 内部走这个)
//   - _ptsz:   per-thread stream zero (async 版的 ptds)
//
// libcudart (cudart) 调 cudaMemcpy 时, 内部用的是 _ptds/_ptsz 变体。如果我们
// 只 hook 无后缀的版本, 它会绕过我们直接调 libcuda 真函数。
//
// 解决: 每个 hook 实际写两份入口 (一份 _v2, 一份 _v2_ptds), 共享同一个
// impl 函数, impl 接受一个 real_fn 参数。
//
// 仅 sync HtoD/DtoH/cuMemcpy 和 async HtoD/DtoH/cuMemcpyAsync 这 6 类需要
// 加密; DtoD/Peer/2D/3D 暂不处理 (后续按需扩展)。
// =============================================================================

#include "hook_common.h"
#include "hook_dispatch.h"
#include "hook_copy.h"
#include "hook_graph_copy.h"
#include "hook_uva_observe.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include <execinfo.h>
#include <sys/syscall.h>

#define LOG_MODULE     "COPY"
#define LOG_MODULE_BIT LOG_MODULE_COPY


// =============================================================================
// 外部声明 (hook_kernels.cu)
// =============================================================================
extern const uint8_t* hook_get_key(void);
// CUKEX 接入: 用 key 前先确保原语已跑 (key 在 hook_cuda_init 里派生).
//   hook_cuda_init 内部 if(g_initialized)return 幂等, 无条件调只跑一次.
extern void hook_cuda_init(void);

extern int  hook_gpu_gcm_encrypt_stream(void* d_ptr, uint64_t n,
                                         const uint8_t* nonce,
                                         uint8_t* host_tag_out,
                                         void* stream);
extern int  hook_gpu_gcm_decrypt_stream(void* d_ptr, uint64_t n,
                                         const uint8_t* nonce,
                                         const uint8_t* h_tag_expected,
                                         uint8_t* host_ok_out,
                                         void* stream,
                                         const uint32_t* h_patched_offsets,
                                         uint32_t num_patched);
extern void* hook_gpu_staging_dup(const void* d_src, uint64_t n, void* stream);
extern void  hook_gpu_staging_free(void* d_staging);
extern void  hook_gpu_staging_quarantine(void* d_staging);
extern int   hook_gpu_staging_describe(void* d_staging, uint64_t* generation,
                                        size_t* capacity);
extern CUresult hook_gpu_staging_last_error(void);
extern void hook_crypto_context_release(void* context);


// =============================================================================
// CUDA driver function pointer 类型
// =============================================================================
typedef CUresult (*cuMemcpyHtoD_v2_func)(CUdeviceptr, const void*, size_t);
typedef CUresult (*cuMemcpyDtoH_v2_func)(void*, CUdeviceptr, size_t);
typedef CUresult (*cuMemcpyHtoDAsync_v2_func)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*cuMemcpyDtoHAsync_v2_func)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuMemcpy_func)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*cuMemcpyAsync_func)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuStreamSynchronize_func)(CUstream);
typedef CUresult (*cuStreamQuery_func)(CUstream);
typedef CUresult (*cuPointerGetAttribute_func)(void*, int, CUdeviceptr);
typedef CUresult (*cuMemHostAlloc_func)(void**, size_t, unsigned int);
typedef CUresult (*cuMemFreeHost_func)(void*);
typedef CUresult (*cuEventCreate_func)(CUevent*, unsigned int);
typedef CUresult (*cuEventDestroy_func)(CUevent);
typedef CUresult (*cuEventRecord_func)(CUevent, CUstream);
typedef CUresult (*cuEventRecordWithFlags_func)(CUevent, CUstream, unsigned int);
typedef CUresult (*cuEventSynchronize_func)(CUevent);
typedef CUresult (*cuEventQuery_func)(CUevent);
typedef CUresult (*cuCtxGetCurrent_func)(CUcontext*);
typedef CUresult (*cuCtxSetCurrent_func)(CUcontext);
typedef CUresult (*cuCtxSynchronize_func)(void);
typedef CUresult (*cuCtxDestroy_func)(CUcontext);
typedef CUresult (*cuStreamDestroy_func)(CUstream);
typedef void (*copy_host_fn)(void*);
typedef CUresult (*cuLaunchHostFunc_func)(CUstream, copy_host_fn, void*);
typedef CUresult (*cuMemcpy2D_func)(const void*);
typedef CUresult (*cuMemcpy2DAsync_func)(const void*, CUstream);
typedef CUresult (*cuMemcpy3D_func)(const void*);
typedef CUresult (*cuMemcpy3DAsync_func)(const void*, CUstream);
typedef CUresult (*cuStreamIsCapturing_func)(CUstream, CUstreamCaptureStatus*);

// Local ABI-compatible copies of CUDA_MEMCPY2D_v2/CUDA_MEMCPY3D_v2.  This C
// translation unit intentionally does not include cuda.h because hook_common.h
// provides the project's minimal Driver typedefs.
typedef struct {
    size_t srcXInBytes, srcY;
    int srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    void* srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    void* dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} copy_memcpy2d_t;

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
} copy_memcpy3d_t;

enum {
    COPY_MEMORYTYPE_HOST = 1,
    COPY_MEMORYTYPE_DEVICE = 2,
    COPY_MEMORYTYPE_ARRAY = 3,
    COPY_MEMORYTYPE_UNIFIED = 4,
};

#define COPY_CUDA_ERROR_INVALID_VALUE 1
#define COPY_CUDA_ERROR_OUT_OF_MEMORY 2
#define COPY_CUDA_ERROR_UNKNOWN 999
#define COPY_CUDA_ERROR_NOT_SUPPORTED 801
#define COPY_CUDA_ERROR_NOT_READY 600
#define COPY_CUDA_EVENT_DISABLE_TIMING 2u

static int g_copy_timing = 0;
static int g_copy_timing_verbose = 0;
static int g_htod_pipeline = 0;
static size_t g_htod_pipeline_chunk = 8u * 1024u * 1024u;
static size_t g_htod_pipeline_threshold = 16u * 1024u * 1024u;
static int g_copy_test_inject_auth_fail_once = 0;
static int g_copy_test_auth_fail_injected = 0;
static int g_copy_test_inject_dtoh_auth_fail_once = 0;
static int g_copy_test_dtoh_auth_fail_injected = 0;

static void copy_test_maybe_corrupt_tag(uint8_t tag[16])
{
    if (g_copy_test_inject_auth_fail_once &&
        __atomic_exchange_n(&g_copy_test_auth_fail_injected, 1,
                            __ATOMIC_ACQ_REL) == 0) {
        tag[0] ^= 0x80u;
        LOG_W("TEST ONLY: injected one HtoD authentication failure");
    }
}

static uint64_t copy_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t copy_timing_add(uint64_t* counter, uint64_t start_ns)
{
    if (g_copy_timing && start_ns) {
        uint64_t elapsed = copy_now_ns() - start_ns;
        __atomic_fetch_add(counter, elapsed, __ATOMIC_RELAXED);
        return elapsed;
    }
    return 0;
}

static int copy_size_bucket(size_t n)
{
    if (n <= 4u * 1024u) return 0;
    if (n <= 1024u * 1024u) return 1;
    if (n <= 16u * 1024u * 1024u) return 2;
    return 3;
}

static void copy_bucket_add(uint64_t* counters, int bucket, uint64_t elapsed)
{
    if (g_copy_timing && bucket >= 0 && bucket < 4 && elapsed)
        __atomic_fetch_add(&counters[bucket], elapsed, __ATOMIC_RELAXED);
}


// =============================================================================
// 模块内真函数指针 — 每个 cuMemcpy 类有 sync/async 两个分组,
// 每组又有 (无后缀, _ptds/_ptsz) 两个变体
// =============================================================================
// HtoD sync
static cuMemcpyHtoD_v2_func       real_cuMemcpyHtoD_v2          = NULL;
static cuMemcpyHtoD_v2_func       real_cuMemcpyHtoD_v2_ptds     = NULL;
// DtoH sync
static cuMemcpyDtoH_v2_func       real_cuMemcpyDtoH_v2          = NULL;
static cuMemcpyDtoH_v2_func       real_cuMemcpyDtoH_v2_ptds     = NULL;
// HtoD async
static cuMemcpyHtoDAsync_v2_func  real_cuMemcpyHtoDAsync_v2     = NULL;
static cuMemcpyHtoDAsync_v2_func  real_cuMemcpyHtoDAsync_v2_ptsz= NULL;
// DtoH async
static cuMemcpyDtoHAsync_v2_func  real_cuMemcpyDtoHAsync_v2     = NULL;
static cuMemcpyDtoHAsync_v2_func  real_cuMemcpyDtoHAsync_v2_ptsz= NULL;
// 通用 cuMemcpy
static cuMemcpy_func              real_cuMemcpy                 = NULL;
static cuMemcpy_func              real_cuMemcpy_ptds            = NULL;
// 通用 cuMemcpyAsync
static cuMemcpyAsync_func         real_cuMemcpyAsync            = NULL;
static cuMemcpyAsync_func         real_cuMemcpyAsync_ptsz       = NULL;

// Helpers (无 _ptds 区分)
static cuStreamSynchronize_func   real_cuStreamSynchronize   = NULL;
static cuStreamSynchronize_func   raw_cuStreamSynchronize    = NULL;
static cuStreamSynchronize_func   real_cuStreamSynchronize_ptsz = NULL;
static cuStreamQuery_func         real_cuStreamQuery         = NULL;
static cuStreamQuery_func         raw_cuStreamQuery          = NULL;
static cuStreamQuery_func         real_cuStreamQuery_ptsz    = NULL;
static cuPointerGetAttribute_func real_cuPointerGetAttribute = NULL;
static cuMemHostAlloc_func        real_cuMemHostAlloc        = NULL;
static cuMemFreeHost_func         real_cuMemFreeHost         = NULL;
static cuEventCreate_func         real_cuEventCreate         = NULL;
static cuEventDestroy_func        real_cuEventDestroy        = NULL;
static cuEventDestroy_func        raw_cuEventDestroy         = NULL;
static cuEventRecord_func         real_cuEventRecord         = NULL;
static cuEventRecord_func         raw_cuEventRecord          = NULL;
static cuEventRecord_func         real_cuEventRecord_ptsz    = NULL;
static cuEventRecordWithFlags_func real_cuEventRecordWithFlags = NULL;
static cuEventRecordWithFlags_func raw_cuEventRecordWithFlags = NULL;
static cuEventRecordWithFlags_func real_cuEventRecordWithFlags_ptsz = NULL;
static cuEventSynchronize_func    real_cuEventSynchronize    = NULL;
static cuEventSynchronize_func    raw_cuEventSynchronize     = NULL;
static cuEventQuery_func          real_cuEventQuery          = NULL;
static cuEventQuery_func          raw_cuEventQuery           = NULL;
static cuCtxGetCurrent_func       real_cuCtxGetCurrent       = NULL;
static cuCtxSetCurrent_func       real_cuCtxSetCurrent       = NULL;
static cuCtxSynchronize_func      real_cuCtxSynchronize      = NULL;
static cuCtxSynchronize_func      raw_cuCtxSynchronize       = NULL;
static cuCtxDestroy_func          real_cuCtxDestroy          = NULL;
static cuCtxDestroy_func          raw_cuCtxDestroy           = NULL;
static cuStreamDestroy_func       real_cuStreamDestroy       = NULL;
static cuStreamDestroy_func       raw_cuStreamDestroy        = NULL;
static cuLaunchHostFunc_func      real_cuLaunchHostFunc      = NULL;
static cuMemcpy2D_func            real_cuMemcpy2D            = NULL;
static cuMemcpy2D_func            real_cuMemcpy2D_ptds       = NULL;
static cuMemcpy2DAsync_func       real_cuMemcpy2DAsync       = NULL;
static cuMemcpy2DAsync_func       real_cuMemcpy2DAsync_ptsz  = NULL;
static cuMemcpy3D_func            real_cuMemcpy3D            = NULL;
static cuMemcpy3D_func            real_cuMemcpy3D_ptds       = NULL;
static cuMemcpy3DAsync_func       real_cuMemcpy3DAsync       = NULL;
static cuMemcpy3DAsync_func       real_cuMemcpy3DAsync_ptsz  = NULL;
static cuStreamIsCapturing_func  real_cuStreamIsCapturing   = NULL;
static cuStreamIsCapturing_func  real_cuStreamIsCapturing_ptsz = NULL;

static int copy_stream_is_capturing(CUstream stream, int per_thread)
{
    CUstreamCaptureStatus status = 0;
    cuStreamIsCapturing_func fn = per_thread && real_cuStreamIsCapturing_ptsz
                                ? real_cuStreamIsCapturing_ptsz
                                : real_cuStreamIsCapturing;
    return fn && fn(stream, &status) == 0 && status != 0;
}


// =============================================================================
// Context-owned multi-slot pinned staging pool.
//
// Slots are borrowed by one copy operation, never permanently owned by a
// thread or stream.  The mutex protects metadata only; CPU crypto, CUDA work
// and synchronization always run without it.  FREE slots are trimmed only
// when cached capacity exceeds the soft budget--there is no timer thread.
// =============================================================================
typedef enum {
    POOL_EXHAUST_GROW = 0,
    POOL_EXHAUST_FAIL = 1,
} pool_exhaust_policy_t;

typedef struct pin_pool_ctx_s pin_pool_ctx_t;
typedef struct pin_slot_s {
    void* buf;
    size_t cap;
    size_t alloc_bytes;
    uint64_t id;
    uint64_t generation;
    uint64_t last_used_sequence;
    int in_use;
    int transient;
    int contains_plaintext;
    pin_pool_ctx_t* owner;
    struct pin_slot_s* next;
    uint8_t tag[16];
    uint8_t nonce[12];
} pin_slot_t;

#define PIN_SLOT_META_BYTES 64u
#define PIN_SLOT_TAG_OFFSET 0u
#define PIN_SLOT_NONCE_OFFSET 16u
#define PIN_SLOT_STATUS_OFFSET 32u

static uint8_t* pin_slot_tag(pin_slot_t* slot)
{
    return slot ? (uint8_t*)slot->buf + slot->cap + PIN_SLOT_TAG_OFFSET : NULL;
}

static uint8_t* pin_slot_nonce(pin_slot_t* slot)
{
    return slot ? (uint8_t*)slot->buf + slot->cap + PIN_SLOT_NONCE_OFFSET : NULL;
}

static uint8_t* pin_slot_status(pin_slot_t* slot)
{
    return slot ? (uint8_t*)slot->buf + slot->cap + PIN_SLOT_STATUS_OFFSET : NULL;
}

struct pin_pool_ctx_s {
    CUcontext context;
    pin_slot_t* slots;
    size_t allocated_bytes;
    size_t reserved_bytes;
    size_t slot_count;
    uint64_t sequence;
    int poisoned;
    int fail_fast_logged;
    CUresult first_error;
    uint64_t first_failure_id;
    CUstream first_stream;
    size_t first_bytes;
    uint64_t first_host_slot_id;
    uint64_t first_host_generation;
    uintptr_t first_device_slot;
    uint64_t first_device_generation;
    long first_tid;
    char first_api[48];
    char first_stage[80];
    struct pin_pool_ctx_s* next;
};

static pthread_mutex_t g_pin_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pin_pool_ctx_t* g_pin_pools = NULL;
static size_t g_pool_soft_budget = 512u * 1024u * 1024u;
static size_t g_pool_hard_budget = 2048ull * 1024ull * 1024ull;
static size_t g_pool_max_cached_single = 128u * 1024u * 1024u;
static pool_exhaust_policy_t g_pool_exhaust_policy = POOL_EXHAUST_GROW;
static int g_pin_pool_shutdown = 0;
static uint64_t g_pin_slot_next_id = 1;
static uint64_t g_copy_failure_next_id = 1;

static size_t pool_round_capacity(size_t n)
{
    const size_t small_granularity = 4u * 1024u;
    const size_t large_granularity = 2u * 1024u * 1024u;
    size_t granularity = n <= large_granularity
                       ? small_granularity : large_granularity;
    if (n > SIZE_MAX - (granularity - 1)) return 0;
    return ((n + granularity - 1) / granularity) * granularity;
}

static pin_pool_ctx_t* pool_get_context_locked(CUcontext context, int create)
{
    for (pin_pool_ctx_t* p = g_pin_pools; p; p = p->next)
        if (p->context == context) return p;
    if (!create) return NULL;
    pin_pool_ctx_t* p = (pin_pool_ctx_t*)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->context = context;
    p->next = g_pin_pools;
    g_pin_pools = p;
    return p;
}

CUresult hook_copy_context_first_error(void* context_value)
{
    CUresult result = 0;
    pthread_mutex_lock(&g_pin_pool_lock);
    pin_pool_ctx_t* pool = pool_get_context_locked((CUcontext)context_value, 0);
    if (pool && pool->poisoned) result = pool->first_error;
    pthread_mutex_unlock(&g_pin_pool_lock);
    return result;
}

static CUresult copy_context_fail_fast(const char* api)
{
    CUcontext context = NULL;
    if (!real_cuCtxGetCurrent ||
        real_cuCtxGetCurrent(&context) != 0 || !context)
        return 0;

    CUresult result = 0;
    int emit = 0;
    uint64_t failure_id = 0;
    char first_api[48] = {0};
    char first_stage[80] = {0};
    pthread_mutex_lock(&g_pin_pool_lock);
    pin_pool_ctx_t* pool = pool_get_context_locked(context, 0);
    if (pool && pool->poisoned) {
        result = pool->first_error;
        failure_id = pool->first_failure_id;
        snprintf(first_api, sizeof(first_api), "%s", pool->first_api);
        snprintf(first_stage, sizeof(first_stage), "%s", pool->first_stage);
        if (!pool->fail_fast_logged) {
            pool->fail_fast_logged = 1;
            emit = 1;
        }
    }
    pthread_mutex_unlock(&g_pin_pool_lock);
    if (result) {
        __atomic_fetch_add(&g_hook_stats.copy_context_fail_fast, 1,
                           __ATOMIC_RELAXED);
        if (emit)
            LOG_E("[COPY-FAIL-FAST] context=%p api=%s first_failure_id=%lu first_api=%s first_stage=%s first_cuda_error=%d",
                  context, api, (unsigned long)failure_id, first_api,
                  first_stage, result);
    }
    return result;
}

static CUresult copy_normalize_error(CUresult error)
{
    return error > 0 ? error : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
}

static void copy_context_poison_known(CUcontext context,
                                      const char* api, const char* stage,
                                      CUresult error, CUstream stream,
                                      size_t bytes, pin_slot_t* host_slot,
                                      void* device_slot, long submit_tid)
{
    if (!context) return;

    uint64_t device_generation = 0;
    size_t device_capacity = 0;
    if (device_slot)
        (void)hook_gpu_staging_describe(device_slot, &device_generation,
                                         &device_capacity);
    void* frames[20];
    int frame_count = backtrace(frames, 20);
    CUresult normalized = copy_normalize_error(error);
    uint64_t failure_id = 0;
    uint64_t host_id = host_slot ? host_slot->id : 0;
    uint64_t host_generation = host_slot ? host_slot->generation : 0;
    int first = 0;

    pthread_mutex_lock(&g_pin_pool_lock);
    pin_pool_ctx_t* pool = pool_get_context_locked(context, 1);
    if (pool && !pool->poisoned) {
        pool->poisoned = 1;
        pool->first_error = normalized;
        pool->first_failure_id = g_copy_failure_next_id++;
        pool->first_stream = stream;
        pool->first_bytes = bytes;
        pool->first_host_slot_id = host_id;
        pool->first_host_generation = host_generation;
        pool->first_device_slot = (uintptr_t)device_slot;
        pool->first_device_generation = device_generation;
        pool->first_tid = submit_tid ? submit_tid : (long)syscall(SYS_gettid);
        snprintf(pool->first_api, sizeof(pool->first_api), "%s", api);
        snprintf(pool->first_stage, sizeof(pool->first_stage), "%s", stage);
        failure_id = pool->first_failure_id;
        first = 1;
    } else if (pool) {
        failure_id = pool->first_failure_id;
    }
    pthread_mutex_unlock(&g_pin_pool_lock);
    if (!first) return;

    __atomic_fetch_add(&g_hook_stats.copy_context_poisoned, 1,
                       __ATOMIC_RELAXED);
    LOG_E("[COPY-CONTEXT-POISON] failure_id=%lu context=%p stream=%p tid=%ld api=%s stage=%s cuda_error=%d bytes=%zu host_slot_id=%lu host_generation=%lu device_slot=%p device_generation=%lu device_capacity=%zu",
          (unsigned long)failure_id, context, stream,
          submit_tid ? submit_tid : (long)syscall(SYS_gettid),
          api, stage, normalized, bytes,
          (unsigned long)host_id, (unsigned long)host_generation,
          device_slot, (unsigned long)device_generation, device_capacity);
    char** symbols = backtrace_symbols(frames, frame_count);
    if (symbols) {
        for (int i = 2; i < frame_count; ++i)
            LOG_E("[COPY-CONTEXT-POISON-BT] failure_id=%lu frame=%d symbol=%s",
                  (unsigned long)failure_id, i - 2, symbols[i]);
        free(symbols);
    }
}

static void copy_context_poison(const char* api, const char* stage,
                                CUresult error, CUstream stream, size_t bytes,
                                pin_slot_t* host_slot, void* device_slot)
{
    CUcontext context = NULL;
    if (!real_cuCtxGetCurrent ||
        real_cuCtxGetCurrent(&context) != 0 || !context)
        return;
    copy_context_poison_known(context, api, stage, error, stream, bytes,
                              host_slot, device_slot,
                              (long)syscall(SYS_gettid));
}

static void pool_note_peak(size_t bytes, size_t slots)
{
    uint64_t old = __atomic_load_n(&g_hook_stats.copy_pinned_pool_peak_bytes,
                                   __ATOMIC_RELAXED);
    while (bytes > old &&
           !__atomic_compare_exchange_n(
               &g_hook_stats.copy_pinned_pool_peak_bytes, &old, bytes, 0,
               __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    old = __atomic_load_n(&g_hook_stats.copy_pinned_pool_peak_slots,
                          __ATOMIC_RELAXED);
    while (slots > old &&
           !__atomic_compare_exchange_n(
               &g_hook_stats.copy_pinned_pool_peak_slots, &old, slots, 0,
               __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

// Called by the Driver-only GPU staging implementation.  Keeping statistics
// here avoids sharing CUDA's native typedefs with hook_common.h.
void hook_copy_device_pool_stat(int event, uint64_t bytes, uint64_t slots)
{
    uint64_t* counter = NULL;
    switch (event) {
        case 1: counter = &g_hook_stats.copy_device_pool_acquires; break;
        case 2: counter = &g_hook_stats.copy_device_pool_reuses; break;
        case 3: counter = &g_hook_stats.copy_device_pool_grows; break;
        case 4: counter = &g_hook_stats.copy_device_pool_releases; break;
        case 5: counter = &g_hook_stats.copy_device_pool_trims; break;
        case 6: counter = &g_hook_stats.copy_device_pool_exhausted; break;
        case 7: counter = &g_hook_stats.copy_device_pool_quarantined; break;
        default: break;
    }
    if (counter) __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
    if (event == 3) {
        uint64_t old = __atomic_load_n(&g_hook_stats.copy_device_pool_peak_bytes,
                                       __ATOMIC_RELAXED);
        while (bytes > old &&
               !__atomic_compare_exchange_n(
                   &g_hook_stats.copy_device_pool_peak_bytes, &old, bytes, 0,
                   __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        old = __atomic_load_n(&g_hook_stats.copy_device_pool_peak_slots,
                              __ATOMIC_RELAXED);
        while (slots > old &&
               !__atomic_compare_exchange_n(
                   &g_hook_stats.copy_device_pool_peak_slots, &old, slots, 0,
                   __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    }
}

static pin_slot_t* acquire_slot(size_t n)
{
    CUcontext current = NULL;
    size_t cap = pool_round_capacity(n);
    size_t alloc_bytes = cap && cap <= SIZE_MAX - PIN_SLOT_META_BYTES
                       ? cap + PIN_SLOT_META_BYTES : 0;
    __atomic_fetch_add(&g_hook_stats.copy_pinned_pool_acquires, 1,
                       __ATOMIC_RELAXED);
    if (!cap || !alloc_bytes || !real_cuCtxGetCurrent ||
        real_cuCtxGetCurrent(&current) != 0 || !current ||
        !real_cuMemHostAlloc || !real_cuMemFreeHost)
        return NULL;

    pthread_mutex_lock(&g_pin_pool_lock);
    if (g_pin_pool_shutdown) {
        pthread_mutex_unlock(&g_pin_pool_lock);
        return NULL;
    }
    pin_pool_ctx_t* pool = pool_get_context_locked(current, 1);
    if (!pool) {
        pthread_mutex_unlock(&g_pin_pool_lock);
        return NULL;
    }
    if (pool->poisoned) {
        pthread_mutex_unlock(&g_pin_pool_lock);
        return NULL;
    }

    pin_slot_t* best = NULL;
    for (pin_slot_t* s = pool->slots; s; s = s->next) {
        if (!s->in_use && s->cap >= n && (!best || s->cap < best->cap))
            best = s;
    }
    if (best) {
        best->in_use = 1;
        ++best->generation;
        pthread_mutex_unlock(&g_pin_pool_lock);
        __atomic_fetch_add(&g_hook_stats.copy_pinned_pool_reuses, 1,
                           __ATOMIC_RELAXED);
        return best;
    }

    // FAIL mode lazily permits the first slot so a cold context can start, but
    // never grows it while that slot is busy or too small.
    if ((g_pool_exhaust_policy == POOL_EXHAUST_FAIL && pool->slot_count != 0) ||
        alloc_bytes > g_pool_hard_budget ||
        pool->allocated_bytes + pool->reserved_bytes >
            g_pool_hard_budget - alloc_bytes) {
        size_t allocated = pool->allocated_bytes;
        size_t reserved = pool->reserved_bytes;
        pthread_mutex_unlock(&g_pin_pool_lock);
        __atomic_fetch_add(&g_hook_stats.copy_pinned_pool_exhausted, 1,
                           __ATOMIC_RELAXED);
        LOG_E("pinned pool exhausted context=%p request=%zu rounded_alloc=%zu allocated=%zu reserved=%zu hard=%zu policy=%s",
              current, n, alloc_bytes, allocated, reserved,
              g_pool_hard_budget,
              g_pool_exhaust_policy == POOL_EXHAUST_GROW ? "grow" : "fail");
        return NULL;
    }
    pool->reserved_bytes += alloc_bytes;
    pthread_mutex_unlock(&g_pin_pool_lock);

    void* buf = NULL;
    CUresult alloc_rc = real_cuMemHostAlloc(&buf, alloc_bytes, 0);
    pin_slot_t* created = alloc_rc == 0 && buf
                        ? (pin_slot_t*)calloc(1, sizeof(*created)) : NULL;
    if (!created && buf) real_cuMemFreeHost(buf);

    pthread_mutex_lock(&g_pin_pool_lock);
    pool->reserved_bytes -= alloc_bytes;
    if (!created || g_pin_pool_shutdown) {
        pthread_mutex_unlock(&g_pin_pool_lock);
        if (created) {
            real_cuMemFreeHost(buf);
            free(created);
        }
        if (alloc_rc != 0)
            LOG_E("pinned pool cuMemHostAlloc failed rc=%d size=%zu",
                  alloc_rc, cap);
        return NULL;
    }
    created->buf = buf;
    created->cap = cap;
    created->alloc_bytes = alloc_bytes;
    created->id = g_pin_slot_next_id++;
    created->generation = 1;
    created->in_use = 1;
    created->transient = cap > g_pool_max_cached_single;
    created->owner = pool;
    created->next = pool->slots;
    pool->slots = created;
    pool->allocated_bytes += alloc_bytes;
    ++pool->slot_count;
    size_t allocated = pool->allocated_bytes;
    size_t slots = pool->slot_count;
    pthread_mutex_unlock(&g_pin_pool_lock);

    __atomic_fetch_add(&g_hook_stats.copy_pinned_pool_grows, 1,
                       __ATOMIC_RELAXED);
    pool_note_peak(allocated, slots);
    return created;
}

static pin_slot_t* pool_detach_trim_victim_locked(pin_pool_ctx_t* pool,
                                                   pin_slot_t* released)
{
    pin_slot_t* victim = NULL;
    if (released && released->transient) {
        victim = released;
    } else if (pool->allocated_bytes > g_pool_soft_budget) {
        for (pin_slot_t* s = pool->slots; s; s = s->next) {
            if (!s->in_use &&
                (!victim || s->last_used_sequence < victim->last_used_sequence))
                victim = s;
        }
    }
    if (!victim) return NULL;
    pin_slot_t** link = &pool->slots;
    while (*link && *link != victim) link = &(*link)->next;
    if (!*link) return NULL;
    *link = victim->next;
    victim->next = NULL;
    pool->allocated_bytes -= victim->alloc_bytes;
    --pool->slot_count;
    return victim;
}

static void release_slot(pin_slot_t* slot)
{
    if (!slot) return;
    pin_pool_ctx_t* pool = slot->owner;
    pin_slot_t* released = slot;
    for (;;) {
        pthread_mutex_lock(&g_pin_pool_lock);
        if (released) {
            released->in_use = 0;
            released->last_used_sequence = ++pool->sequence;
        }
        pin_slot_t* victim = pool_detach_trim_victim_locked(pool, released);
        released = NULL;
        pthread_mutex_unlock(&g_pin_pool_lock);
        if (!victim) break;
        if (victim->contains_plaintext && victim->buf)
            memset(victim->buf, 0, victim->cap);
        CUresult rc = real_cuMemFreeHost(victim->buf);
        if (rc != 0)
            LOG_E("pinned pool trim cuMemFreeHost failed rc=%d cap=%zu",
                  rc, victim->cap);
        free(victim);
        __atomic_fetch_add(&g_hook_stats.copy_pinned_pool_trims, 1,
                           __ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&g_hook_stats.copy_pinned_pool_releases, 1,
                       __ATOMIC_RELAXED);
}

static void quarantine_host_slot(pin_slot_t* slot)
{
    if (!slot) return;
    // The slot remains IN_USE.  The poisoned context prevents future growth
    // from hiding the first error behind a later pool OOM.
    __atomic_fetch_add(&g_hook_stats.copy_host_pool_quarantined, 1,
                       __ATOMIC_RELAXED);
}

static void destroy_all_pin_pools(void)
{
    pthread_mutex_lock(&g_pin_pool_lock);
    g_pin_pool_shutdown = 1;
    pin_pool_ctx_t* pools = g_pin_pools;
    g_pin_pools = NULL;
    pthread_mutex_unlock(&g_pin_pool_lock);

    while (pools) {
        pin_pool_ctx_t* next_pool = pools->next;
        pin_slot_t* slot = pools->slots;
        while (slot) {
            pin_slot_t* next_slot = slot->next;
            if (slot->in_use) {
                LOG_E("pinned pool shutdown found active slot context=%p generation=%lu; leaking safely",
                      pools->context, (unsigned long)slot->generation);
            } else {
                if (slot->contains_plaintext && slot->buf)
                    memset(slot->buf, 0, slot->cap);
                if (slot->buf && real_cuMemFreeHost)
                    real_cuMemFreeHost(slot->buf);
                free(slot);
            }
            slot = next_slot;
        }
        free(pools);
        pools = next_pool;
    }
}

static void destroy_pin_pool_context(CUcontext context)
{
    pin_pool_ctx_t* pool = NULL;
    pthread_mutex_lock(&g_pin_pool_lock);
    pin_pool_ctx_t** link = &g_pin_pools;
    while (*link) {
        if ((*link)->context == context) {
            pool = *link;
            *link = pool->next;
            pool->next = NULL;
            break;
        }
        link = &(*link)->next;
    }
    pthread_mutex_unlock(&g_pin_pool_lock);
    if (!pool) return;
    pin_slot_t* slot = pool->slots;
    while (slot) {
        pin_slot_t* next = slot->next;
        if (slot->contains_plaintext && slot->buf)
            memset(slot->buf, 0, slot->cap);
        if (slot->buf && real_cuMemFreeHost)
            (void)real_cuMemFreeHost(slot->buf);
        free(slot);
        slot = next;
    }
    free(pool);
}

static size_t pool_env_mb(const char* name, size_t default_bytes)
{
    const char* value = getenv(name);
    if (!value || !*value) return default_bytes;
    char* end = NULL;
    unsigned long long mb = strtoull(value, &end, 10);
    if (end == value || *end != '\0' || mb == 0 ||
        mb > (unsigned long long)(SIZE_MAX / (1024u * 1024u))) {
        LOG_W("invalid %s='%s'; keeping %zu MiB", name, value,
              default_bytes / (1024u * 1024u));
        return default_bytes;
    }
    return (size_t)mb * 1024u * 1024u;
}

static void configure_pin_pool(void)
{
    g_pool_soft_budget = pool_env_mb("HOOK_POOL_SOFT_BUDGET_MB",
                                     g_pool_soft_budget);
    g_pool_hard_budget = pool_env_mb("HOOK_POOL_HARD_BUDGET_MB",
                                     g_pool_hard_budget);
    g_pool_max_cached_single = pool_env_mb(
        "HOOK_POOL_MAX_CACHED_SINGLE_MB", g_pool_max_cached_single);
    if (g_pool_soft_budget > g_pool_hard_budget) {
        LOG_W("pool soft budget exceeds hard budget; clamping soft to hard");
        g_pool_soft_budget = g_pool_hard_budget;
    }
    if (g_pool_max_cached_single > g_pool_hard_budget)
        g_pool_max_cached_single = g_pool_hard_budget;

    const char* policy = getenv("HOOK_POOL_EXHAUST_POLICY");
    if (!policy || !*policy || !strcasecmp(policy, "grow")) {
        g_pool_exhaust_policy = POOL_EXHAUST_GROW;
    } else if (!strcasecmp(policy, "fail")) {
        g_pool_exhaust_policy = POOL_EXHAUST_FAIL;
    } else {
        LOG_W("invalid HOOK_POOL_EXHAUST_POLICY='%s'; using grow", policy);
        g_pool_exhaust_policy = POOL_EXHAUST_GROW;
    }
    LOG_I("context pinned pool: policy=%s soft=%zuMiB hard=%zuMiB max_cached_single=%zuMiB",
          g_pool_exhaust_policy == POOL_EXHAUST_GROW ? "grow" : "fail",
          g_pool_soft_budget / (1024u * 1024u),
          g_pool_hard_budget / (1024u * 1024u),
          g_pool_max_cached_single / (1024u * 1024u));
}


// =============================================================================
// Native-like async transaction registry.
//
// The CUDA Async entry points submit work and return without synchronizing.
// A host function, ordered in the application stream, performs the CPU-side
// authentication/commit step.  An internal event recorded after that callback
// proves that the callback and every preceding DMA/kernel operation are done.
// Slots remain IN_USE until a later stream/event/context synchronize/query
// boundary (or an opportunistic reap at the next protected copy) finalizes the
// transaction and returns resources to their context-owned pools.
// =============================================================================
typedef enum {
    COPY_PENDING_HTOD = 1,
    COPY_PENDING_DTOH = 2,
} copy_pending_direction_t;

typedef struct copy_pending_op_s {
    uint64_t id;
    copy_pending_direction_t direction;
    CUcontext context;
    CUstream stream_key;
    CUstream api_stream;
    long submit_tid;
    CUevent done_event;
    pin_slot_t* host_slot;
    uint64_t host_generation;
    void* device_slot;
    uint64_t device_generation;
    void* app_dst;
    uintptr_t app_src_value;
    uintptr_t app_dst_value;
    size_t bytes;
    uint8_t key[16];
    char api[64];
    int callback_done;
    int auth_ok;
    int finalizing;
    struct copy_pending_op_s* next;
} copy_pending_op_t;

typedef struct copy_event_fence_s {
    CUevent event;
    CUcontext context;
    CUstream stream_key;
    CUstream api_stream;
    int per_thread;
    long submit_tid;
    uint64_t max_pending_id;
    struct copy_event_fence_s* next;
} copy_event_fence_t;

static pthread_mutex_t g_pending_lock = PTHREAD_MUTEX_INITIALIZER;
static copy_pending_op_t* g_pending_ops = NULL;
static copy_event_fence_t* g_event_fences = NULL;
static uint64_t g_pending_next_id = 1;
static size_t g_pending_count = 0;
static size_t g_pending_peak = 0;

static CUstream copy_stream_key(CUstream stream, int per_thread)
{
    return per_thread && stream == NULL ? (CUstream)(uintptr_t)2 : stream;
}

static int copy_stream_key_equal(const copy_pending_op_t* op,
                                 CUstream stream_key, long tid)
{
    if (!op || op->stream_key != stream_key) return 0;
    return stream_key != (CUstream)(uintptr_t)2 || op->submit_tid == tid;
}

static void copy_pending_host_callback(void* opaque)
{
    copy_pending_op_t* op = (copy_pending_op_t*)opaque;
    if (!op || !op->host_slot) return;

    int ok = 0;
    if (op->direction == COPY_PENDING_HTOD) {
        uint8_t* status = pin_slot_status(op->host_slot);
        ok = status && status[0] == 1u;
    } else {
        uint8_t* cipher = (uint8_t*)op->host_slot->buf;
        uint8_t* nonce = pin_slot_nonce(op->host_slot);
        uint8_t* tag = pin_slot_tag(op->host_slot);
        if (g_copy_test_inject_dtoh_auth_fail_once && tag &&
            __atomic_exchange_n(&g_copy_test_dtoh_auth_fail_injected, 1,
                                __ATOMIC_ACQ_REL) == 0) {
            tag[0] ^= 0x40u;
        }
        op->host_slot->contains_plaintext = 1;
        ok = cipher && nonce && tag &&
             hook_cpu_aes_gcm_decrypt(cipher, (uint64_t)op->bytes,
                                       op->key, nonce, tag) == 1;
        if (ok && op->app_dst) memcpy(op->app_dst, cipher, op->bytes);
        if (!ok && cipher) memset(cipher, 0, op->bytes);
    }
    __atomic_store_n(&op->auth_ok, ok ? 1 : 0, __ATOMIC_RELEASE);
    __atomic_store_n(&op->callback_done, 1, __ATOMIC_RELEASE);
}

static copy_pending_op_t* copy_pending_alloc(
    copy_pending_direction_t direction, CUcontext context,
    CUstream api_stream, CUstream stream_key, pin_slot_t* host_slot,
    void* device_slot, void* app_dst, uintptr_t app_src_value,
    uintptr_t app_dst_value, size_t bytes, const uint8_t key[16],
    const char* api)
{
    copy_pending_op_t* op = (copy_pending_op_t*)calloc(1, sizeof(*op));
    if (!op) return NULL;
    op->direction = direction;
    op->context = context;
    op->api_stream = api_stream;
    op->stream_key = stream_key;
    op->submit_tid = (long)syscall(SYS_gettid);
    op->host_slot = host_slot;
    op->host_generation = host_slot ? host_slot->generation : 0;
    op->device_slot = device_slot;
    if (device_slot)
        (void)hook_gpu_staging_describe(device_slot,
                                         &op->device_generation, NULL);
    op->app_dst = app_dst;
    op->app_src_value = app_src_value;
    op->app_dst_value = app_dst_value;
    op->bytes = bytes;
    if (key) memcpy(op->key, key, sizeof(op->key));
    snprintf(op->api, sizeof(op->api), "%s", api ? api : "copy-async");
    return op;
}

static void copy_pending_publish(copy_pending_op_t* op)
{
    pthread_mutex_lock(&g_pending_lock);
    op->id = g_pending_next_id++;
    op->next = g_pending_ops;
    g_pending_ops = op;
    ++g_pending_count;
    if (g_pending_count > g_pending_peak) g_pending_peak = g_pending_count;
    pthread_mutex_unlock(&g_pending_lock);
    __atomic_fetch_add(&g_hook_stats.copy_async_submitted, 1,
                       __ATOMIC_RELAXED);
    uint64_t old = __atomic_load_n(&g_hook_stats.copy_async_inflight_peak,
                                   __ATOMIC_RELAXED);
    while (g_pending_peak > old &&
           !__atomic_compare_exchange_n(
               &g_hook_stats.copy_async_inflight_peak, &old, g_pending_peak,
               0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static void copy_pending_unlink_locked(copy_pending_op_t* op)
{
    copy_pending_op_t** link = &g_pending_ops;
    while (*link && *link != op) link = &(*link)->next;
    if (*link) {
        *link = op->next;
        op->next = NULL;
        if (g_pending_count) --g_pending_count;
    }
}

static CUresult copy_pending_finalize_one(copy_pending_op_t* op)
{
    if (!op) return 0;
    CUcontext saved = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&saved);
    if (real_cuCtxSetCurrent && saved != op->context)
        (void)real_cuCtxSetCurrent(op->context);

    int callback_done = __atomic_load_n(&op->callback_done,
                                         __ATOMIC_ACQUIRE);
    int auth_ok = __atomic_load_n(&op->auth_ok, __ATOMIC_ACQUIRE);
    CUresult result = 0;
    if (!callback_done || !auth_ok) {
        result = (CUresult)COPY_CUDA_ERROR_UNKNOWN;
        __atomic_fetch_add(&g_hook_stats.copy_auth_failed, 1,
                           __ATOMIC_RELAXED);
        copy_context_poison_known(
            op->context, op->api,
            callback_done ? "async_gcm_authentication"
                          : "async_completion_callback_missing",
            result, op->api_stream, op->bytes, op->host_slot,
            op->device_slot, op->submit_tid);
    }

    if (op->done_event && raw_cuEventDestroy)
        (void)raw_cuEventDestroy(op->done_event);
    if (op->host_slot) release_slot(op->host_slot);
    if (op->device_slot) hook_gpu_staging_free(op->device_slot);

    uva_obs_note_copy_ex(op->api,
                         op->direction == COPY_PENDING_HTOD ? "HtoD" : "DtoH",
                         op->app_src_value, op->app_dst_value, op->bytes,
                         op->api_stream, result, 1,
                         result == 0 ? "authenticated_async"
                                     : "authentication_failed_async");
    __atomic_fetch_add(&g_hook_stats.copy_async_completed, 1,
                       __ATOMIC_RELAXED);
    if (result)
        __atomic_fetch_add(&g_hook_stats.copy_async_failed, 1,
                           __ATOMIC_RELAXED);

    if (real_cuCtxSetCurrent && saved != op->context)
        (void)real_cuCtxSetCurrent(saved);
    free(op);
    return result;
}

static copy_pending_op_t* copy_pending_take(
    CUcontext context, int all_streams, CUstream stream_key, long tid,
    uint64_t max_id, int require_event_complete)
{
    copy_pending_op_t* candidate = NULL;
    pthread_mutex_lock(&g_pending_lock);
    for (copy_pending_op_t* op = g_pending_ops; op; op = op->next) {
        if (op->finalizing || op->context != context || op->id > max_id)
            continue;
        if (!all_streams && !copy_stream_key_equal(op, stream_key, tid))
            continue;
        if (require_event_complete) {
            CUresult q = op->done_event && raw_cuEventQuery
                       ? raw_cuEventQuery(op->done_event)
                       : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
            if (q != 0) continue;
        }
        if (!candidate || op->id < candidate->id) candidate = op;
    }
    if (candidate) {
        candidate->finalizing = 1;
        copy_pending_unlink_locked(candidate);
    }
    pthread_mutex_unlock(&g_pending_lock);
    return candidate;
}

static CUresult copy_pending_finalize_scope(
    CUcontext context, int all_streams, CUstream stream_key, long tid,
    uint64_t max_id, int require_event_complete)
{
    CUresult first_error = 0;
    for (;;) {
        copy_pending_op_t* op = copy_pending_take(
            context, all_streams, stream_key, tid, max_id,
            require_event_complete);
        if (!op) break;
        CUresult rc = copy_pending_finalize_one(op);
        if (!first_error && rc) first_error = rc;
    }
    return first_error;
}

static CUresult copy_pending_reap_current_context(void)
{
    CUcontext context = NULL;
    if (!real_cuCtxGetCurrent ||
        real_cuCtxGetCurrent(&context) != 0 || !context)
        return 0;
    return copy_pending_finalize_scope(context, 1, NULL, 0, UINT64_MAX, 1);
}

static uint64_t copy_pending_stream_max_id(CUcontext context,
                                            CUstream stream_key, long tid)
{
    uint64_t max_id = 0;
    pthread_mutex_lock(&g_pending_lock);
    for (copy_pending_op_t* op = g_pending_ops; op; op = op->next)
        if (op->context == context &&
            copy_stream_key_equal(op, stream_key, tid) && op->id > max_id)
            max_id = op->id;
    pthread_mutex_unlock(&g_pending_lock);
    return max_id;
}

static void copy_event_fence_record(CUevent event, CUcontext context,
                                    CUstream stream_key, CUstream api_stream,
                                    int per_thread, long tid)
{
    uint64_t max_id = copy_pending_stream_max_id(context, stream_key, tid);
    pthread_mutex_lock(&g_pending_lock);
    copy_event_fence_t* fence = g_event_fences;
    while (fence && fence->event != event) fence = fence->next;
    if (!fence) {
        fence = (copy_event_fence_t*)calloc(1, sizeof(*fence));
        if (fence) {
            fence->event = event;
            fence->next = g_event_fences;
            g_event_fences = fence;
        }
    }
    if (fence) {
        fence->context = context;
        fence->stream_key = stream_key;
        fence->api_stream = api_stream;
        fence->per_thread = per_thread;
        fence->submit_tid = tid;
        fence->max_pending_id = max_id;
    }
    pthread_mutex_unlock(&g_pending_lock);
}

static int copy_event_fence_lookup(CUevent event, CUcontext* context,
                                   CUstream* stream_key, CUstream* api_stream,
                                   int* per_thread, long* tid,
                                   uint64_t* max_id)
{
    int found = 0;
    pthread_mutex_lock(&g_pending_lock);
    for (copy_event_fence_t* fence = g_event_fences; fence;
         fence = fence->next) {
        if (fence->event == event) {
            if (context) *context = fence->context;
            if (stream_key) *stream_key = fence->stream_key;
            if (api_stream) *api_stream = fence->api_stream;
            if (per_thread) *per_thread = fence->per_thread;
            if (tid) *tid = fence->submit_tid;
            if (max_id) *max_id = fence->max_pending_id;
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_pending_lock);
    return found;
}

static void copy_event_fence_remove(CUevent event)
{
    pthread_mutex_lock(&g_pending_lock);
    copy_event_fence_t** link = &g_event_fences;
    while (*link && (*link)->event != event) link = &(*link)->next;
    if (*link) {
        copy_event_fence_t* victim = *link;
        *link = victim->next;
        free(victim);
    }
    pthread_mutex_unlock(&g_pending_lock);
}

static void copy_event_fence_remove_context(CUcontext context)
{
    pthread_mutex_lock(&g_pending_lock);
    copy_event_fence_t** link = &g_event_fences;
    while (*link) {
        if ((*link)->context == context) {
            copy_event_fence_t* victim = *link;
            *link = victim->next;
            free(victim);
            continue;
        }
        link = &(*link)->next;
    }
    pthread_mutex_unlock(&g_pending_lock);
}


// =============================================================================
// Nonce 前缀 (COPY 模块专用)
// =============================================================================
static const uint8_t NONCE_PREFIX[8] = {
    'C','O','P','Y','N','O','N','C'
};

static CUresult copy_fail(const char* stage, uint64_t* counter, CUresult rc)
{
    if (counter) __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
    CUresult cuda_rc = rc > 0 ? rc : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
    LOG_E("fail-closed at %s internal_rc=%d returned_cuda_rc=%d",
          stage, rc, cuda_rc);
    return cuda_rc;
}

/* Two-slot synchronous HtoD pipeline.  Each chunk is an independent AEAD
 * record with a fresh nonce.  While CUDA copies/authenticates chunk N, the
 * calling CPU encrypts chunk N+1 into the other pinned slot.  A slot is not
 * reused until its completion event proves that DMA, authentication and the
 * status copy have all completed. */
static CUresult copy_htod_pipeline(CUdeviceptr dst, const uint8_t* src,
                                   size_t n, CUstream stream,
                                   const uint8_t* key, const char* api)
{
    enum { PIPE_SLOTS = 2 };
    pin_slot_t* slots[PIPE_SLOTS] = {0};
    CUevent events[PIPE_SLOTS] = {0};
    int submitted[PIPE_SLOTS] = {0};
    int stream_drained = 1;
    CUresult rc = 0;
    uint64_t pipeline_start = g_copy_timing ? copy_now_ns() : 0;
    uint64_t cpu_encrypt_ns = 0;
    uint64_t wait_ns = 0;

    __atomic_fetch_add(&g_hook_stats.copy_htod_pipeline_calls, 1,
                       __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_htod_pipeline_bytes, (uint64_t)n,
                       __ATOMIC_RELAXED);

    if (!real_cuMemcpyHtoDAsync_v2 || !real_cuEventCreate ||
        !raw_cuEventRecord || !raw_cuEventSynchronize ||
        !raw_cuEventDestroy || !raw_cuStreamSynchronize)
        return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;

    size_t chunk_cap = n < g_htod_pipeline_chunk ? n : g_htod_pipeline_chunk;
    for (int i = 0; i < PIPE_SLOTS; ++i) {
        slots[i] = acquire_slot(chunk_cap);
        if (!slots[i]) {
            rc = (CUresult)COPY_CUDA_ERROR_OUT_OF_MEMORY;
            goto cleanup;
        }
        rc = real_cuEventCreate(&events[i], COPY_CUDA_EVENT_DISABLE_TIMING);
        if (rc != 0) goto cleanup;
    }

    for (size_t off = 0, record = 0; off < n; ++record) {
        int idx = (int)(record % PIPE_SLOTS);
        if (submitted[idx]) {
            uint64_t wait_start = g_copy_timing ? copy_now_ns() : 0;
            rc = raw_cuEventSynchronize(events[idx]);
            if (wait_start) wait_ns += copy_now_ns() - wait_start;
            if (rc != 0) {
                stream_drained = 0;
                goto cleanup;
            }
            if (*pin_slot_status(slots[idx]) != 1u) {
                rc = (CUresult)COPY_CUDA_ERROR_UNKNOWN;
                __atomic_fetch_add(&g_hook_stats.copy_auth_failed, 1,
                                   __ATOMIC_RELAXED);
                copy_context_poison(api, "pipeline_gcm_authentication", rc,
                                    stream, n, slots[idx], NULL);
                goto cleanup;
            }
            submitted[idx] = 0;
        }

        size_t bytes = n - off;
        if (bytes > chunk_cap) bytes = chunk_cap;
        uint8_t* nonce = pin_slot_nonce(slots[idx]);
        uint8_t* tag = pin_slot_tag(slots[idx]);
        uint8_t* status = pin_slot_status(slots[idx]);
        hook_derive_nonce(nonce, NONCE_PREFIX);
        memset(status, 0, 16);
        uint64_t cpu_start = g_copy_timing ? copy_now_ns() : 0;
        if (!hook_cpu_aes_gcm_encrypt_to(src + off,
                                          (uint8_t*)slots[idx]->buf,
                                          (uint64_t)bytes, key, nonce, tag)) {
            rc = (CUresult)COPY_CUDA_ERROR_UNKNOWN;
            __atomic_fetch_add(&g_hook_stats.copy_encrypt_failed, 1,
                               __ATOMIC_RELAXED);
            goto cleanup;
        }
        if (cpu_start) cpu_encrypt_ns += copy_now_ns() - cpu_start;
        copy_test_maybe_corrupt_tag(tag);

        stream_drained = 0;
        rc = real_cuMemcpyHtoDAsync_v2(
            (CUdeviceptr)((uintptr_t)dst + off), slots[idx]->buf, bytes,
            stream);
        if (rc != 0) goto cleanup;
        int dec_rc = hook_gpu_gcm_decrypt_stream(
            (void*)((uintptr_t)dst + off), (uint64_t)bytes, nonce, tag,
            status, stream, NULL, 0);
        if (dec_rc != 0) {
            rc = copy_normalize_error((CUresult)dec_rc);
            __atomic_fetch_add(&g_hook_stats.copy_decrypt_failed, 1,
                               __ATOMIC_RELAXED);
            goto cleanup;
        }
        rc = raw_cuEventRecord(events[idx], stream);
        if (rc != 0) goto cleanup;
        submitted[idx] = 1;
        off += bytes;
    }

    uint64_t wait_start = g_copy_timing ? copy_now_ns() : 0;
    rc = raw_cuStreamSynchronize(stream);
    if (wait_start) wait_ns += copy_now_ns() - wait_start;
    if (rc != 0) goto cleanup;
    stream_drained = 1;
    for (int i = 0; i < PIPE_SLOTS; ++i) {
        if (submitted[i] && *pin_slot_status(slots[i]) != 1u) {
            rc = (CUresult)COPY_CUDA_ERROR_UNKNOWN;
            __atomic_fetch_add(&g_hook_stats.copy_auth_failed, 1,
                               __ATOMIC_RELAXED);
            copy_context_poison(api, "pipeline_gcm_authentication", rc,
                                stream, n, slots[i], NULL);
            break;
        }
    }

cleanup:
    if (!stream_drained) {
        CUresult drain_rc = raw_cuStreamSynchronize(stream);
        stream_drained = drain_rc == 0;
        if (rc == 0) rc = drain_rc;
    }
    for (int i = 0; i < PIPE_SLOTS; ++i) {
        if (events[i] && stream_drained) (void)raw_cuEventDestroy(events[i]);
        if (!slots[i]) continue;
        if (rc != 0) memset(slots[i]->buf, 0, slots[i]->cap);
        if (stream_drained) release_slot(slots[i]);
        else quarantine_host_slot(slots[i]);
    }
    if (rc != 0 && !stream_drained)
        copy_context_poison(api, "pipeline_stream_drain", rc, stream, n,
                            NULL, NULL);
    if (pipeline_start) {
        __atomic_fetch_add(&g_hook_stats.copy_htod_pipeline_total_ns,
                           copy_now_ns() - pipeline_start, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_hook_stats.copy_htod_pipeline_cpu_encrypt_ns,
                           cpu_encrypt_ns, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_hook_stats.copy_htod_pipeline_wait_ns,
                           wait_ns, __ATOMIC_RELAXED);
    }
    return rc;
}


// =============================================================================
// 方向检测 (1=HtoD, 2=DtoH, 3=DtoD, 4=HtoH, 0=未知)
// =============================================================================
static int detect_direction(CUdeviceptr dst, CUdeviceptr src,
                             unsigned int* p_dt, unsigned int* p_st)
{
    unsigned int dt = 0, st = 0;
    CUresult dr = COPY_CUDA_ERROR_INVALID_VALUE;
    CUresult sr = COPY_CUDA_ERROR_INVALID_VALUE;
    if (real_cuPointerGetAttribute) {
        dr = real_cuPointerGetAttribute(&dt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, dst);
        sr = real_cuPointerGetAttribute(&st, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, src);
    }
    if (p_dt) *p_dt = dt;
    if (p_st) *p_st = st;

    const int d_device = dr == 0 &&
        (dt == CU_MEMORYTYPE_DEVICE || dt == COPY_MEMORYTYPE_UNIFIED);
    const int s_device = sr == 0 &&
        (st == CU_MEMORYTYPE_DEVICE || st == COPY_MEMORYTYPE_UNIFIED);
    const int d_host = dr == 0 && dt == CU_MEMORYTYPE_HOST;
    const int s_host = sr == 0 && st == CU_MEMORYTYPE_HOST;

    /* Pageable host pointers are intentionally not CUDA allocations, so
     * cuPointerGetAttribute commonly rejects them.  If the opposite endpoint
     * is positively identified as device/unified memory, that rejection is
     * sufficient to classify the missing endpoint as ordinary host memory.
     * We still refuse to guess when neither endpoint has a positive CUDA
     * classification. */
    if (d_device && (s_host || sr != 0)) return 1;
    if (s_device && (d_host || dr != 0)) return 2;
    if (s_device && d_device) return 3;
    if (s_host && d_host) return 4;
    return 0;
}


// =============================================================================
// Hook 入口前向声明
// =============================================================================
CUresult HOOK_cuMemcpyHtoD_v2          (CUdeviceptr, const void*, size_t);
CUresult HOOK_cuMemcpyHtoD_v2_ptds     (CUdeviceptr, const void*, size_t);
CUresult HOOK_cuMemcpyDtoH_v2          (void*, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpyDtoH_v2_ptds     (void*, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpyHtoDAsync_v2     (CUdeviceptr, const void*, size_t, CUstream);
CUresult HOOK_cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr, const void*, size_t, CUstream);
CUresult HOOK_cuMemcpyDtoHAsync_v2     (void*, CUdeviceptr, size_t, CUstream);
CUresult HOOK_cuMemcpyDtoHAsync_v2_ptsz(void*, CUdeviceptr, size_t, CUstream);
static CUresult HOOK_cuStreamSynchronize(CUstream);
static CUresult HOOK_cuStreamSynchronize_ptsz(CUstream);
CUresult HOOK_cuMemcpy                 (CUdeviceptr, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpy_ptds            (CUdeviceptr, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpyAsync            (CUdeviceptr, CUdeviceptr, size_t, CUstream);
CUresult HOOK_cuMemcpyAsync_ptsz       (CUdeviceptr, CUdeviceptr, size_t, CUstream);


// =============================================================================
// IMPL: HtoD 同步 (共享 body, 通过 real_fn 参数化)
// =============================================================================
static CUresult impl_HtoD_v2(CUdeviceptr dst, const void* src, size_t n,
                              cuMemcpyHtoD_v2_func real_fn, const char* api,
                              CUstream crypto_stream)
{
    if (!real_fn) return (CUresult)-1;
    if (n == 0) return real_fn(dst, src, 0);

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n);

    __atomic_fetch_add(&g_hook_stats.copy_htod_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_htod_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        CUresult r = real_fn(dst, src, n);
        uva_obs_note_copy(api, "HtoD", (uintptr_t)src,
                          (uintptr_t)dst, n, crypto_stream, r);
        return r;
    }

    CUresult poisoned_rc = copy_context_fail_fast(api);
    if (poisoned_rc) return poisoned_rc;
    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("HtoD_v2 FIRST CALL n=%zu real=%p", n, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    uint64_t timing_start = 0;
    int timing_bucket = copy_size_bucket(n);
    int use_pipeline = g_htod_pipeline &&
                       n >= g_htod_pipeline_threshold &&
                       g_htod_pipeline_chunk > 0;
    if (g_copy_timing && !use_pipeline) {
        __atomic_fetch_add(&g_hook_stats.copy_timing_samples, 1,
                           __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_hook_stats.copy_htod_bucket_samples[timing_bucket],
                           1, __ATOMIC_RELAXED);
        timing_start = copy_now_ns();
    }
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    uint64_t timing_init = copy_timing_add(
        &g_hook_stats.copy_timing_init_ns, timing_start);
    const uint8_t* key = hook_get_key();

    if (use_pipeline) {
        CUresult pipeline_rc = copy_htod_pipeline(
            dst, (const uint8_t*)src, n, crypto_stream, key, api);
        if (pipeline_rc == 0) {
            uva_obs_note_copy_ex(api, "HtoD", (uintptr_t)src,
                                 (uintptr_t)dst, n, crypto_stream, 0, 1,
                                 "authenticated_chunk_pipeline");
        }
        g_in_hook = 0;
        return pipeline_rc;
    }

    timing_start = g_copy_timing ? copy_now_ns() : 0;
    pin_slot_t* host_slot = acquire_slot(n);
    void* tmp = host_slot ? host_slot->buf : NULL;
    if (!tmp) {
        g_in_hook = 0;
        return copy_fail("HtoD pinned staging pool acquire",
                         &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_OUT_OF_MEMORY);
    }

    uint64_t timing_stage = copy_timing_add(
        &g_hook_stats.copy_timing_host_stage_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_htod_bucket_host_stage_ns,
                    timing_bucket, timing_stage);
    uint8_t tag[16];
    timing_start = g_copy_timing ? copy_now_ns() : 0;
    if (!hook_cpu_aes_gcm_encrypt_to((const uint8_t*)src, (uint8_t*)tmp,
                                      (uint64_t)n, key, nonce, tag)) {
        memset(tmp, 0, n);
        release_slot(host_slot);
        g_in_hook = 0;
        return copy_fail("HtoD CPU encrypt", &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_UNKNOWN);
    }
    uint64_t timing_cpu = copy_timing_add(
        &g_hook_stats.copy_timing_cpu_encrypt_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_htod_bucket_cpu_encrypt_ns,
                    timing_bucket, timing_cpu);
    copy_test_maybe_corrupt_tag(tag);

    timing_start = g_copy_timing ? copy_now_ns() : 0;
    CUresult r = real_fn(dst, tmp, n);
    uint64_t timing_htod = copy_timing_add(
        &g_hook_stats.copy_timing_htod_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_htod_bucket_pcie_ns,
                    timing_bucket, timing_htod);
    if (log_this) LOG_D("HtoD memcpy rc=%d", r);
    if (r != 0) {
        memset(tmp, 0, n);
        release_slot(host_slot);
        g_in_hook = 0;
        return r;
    }

    uint8_t ok = 0;
    timing_start = g_copy_timing ? copy_now_ns() : 0;
    int dec_rc = hook_gpu_gcm_decrypt_stream((void*)dst, (uint64_t)n,
                                              nonce, tag, &ok, crypto_stream,
                                              NULL, 0);
    if (dec_rc != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize
                          ? raw_cuStreamSynchronize(crypto_stream)
                          : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
        copy_context_poison(api, "gpu_decrypt_launch",
                            (CUresult)dec_rc, crypto_stream, n,
                            host_slot, NULL);
        if (drain_rc == 0) {
            memset(tmp, 0, n);
            release_slot(host_slot);
        } else quarantine_host_slot(host_slot);
        g_in_hook = 0;
        return copy_fail("HtoD GPU decrypt launch",
                         &g_hook_stats.copy_decrypt_failed,
                         (CUresult)dec_rc);
    }
    CUresult sync_rc = raw_cuStreamSynchronize
                     ? raw_cuStreamSynchronize(crypto_stream)
                     : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
    if (sync_rc != 0) {
        copy_context_poison(api, "decrypt_stream_synchronize",
                            sync_rc, crypto_stream, n, host_slot, NULL);
        quarantine_host_slot(host_slot);
        g_in_hook = 0;
        return copy_fail("HtoD decrypt stream synchronize",
                         &g_hook_stats.copy_decrypt_failed, sync_rc);
    }
    if (log_this) LOG_D("HtoD gcm_decrypt rc=%d tag_ok=%u", dec_rc, ok);
    if (dec_rc == 0 && ok != 1u) {
        copy_context_poison(api, "gcm_authentication",
                            COPY_CUDA_ERROR_UNKNOWN, crypto_stream, n,
                            host_slot, NULL);
        memset(tmp, 0, n);
        release_slot(host_slot);
        g_in_hook = 0;
        return copy_fail("HtoD GCM authentication",
                         &g_hook_stats.copy_auth_failed,
                         COPY_CUDA_ERROR_UNKNOWN);
    }
    uint64_t timing_gpu = copy_timing_add(
        &g_hook_stats.copy_timing_gpu_decrypt_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_htod_bucket_gpu_decrypt_ns,
                    timing_bucket, timing_gpu);
    if (g_copy_timing_verbose) {
        dprintf(STDERR_FILENO,
                "[COPY-TIMING] direction=HtoD bytes=%zu init_ms=%.6f "
                "host_stage_ms=%.6f cpu_encrypt_ms=%.6f pcie_copy_ms=%.6f "
                "gpu_decrypt_auth_ms=%.6f\n",
                n, (double)timing_init / 1.0e6,
                (double)timing_stage / 1.0e6, (double)timing_cpu / 1.0e6,
                (double)timing_htod / 1.0e6, (double)timing_gpu / 1.0e6);
    }
    // Successful out-of-place encryption leaves ciphertext only in the hidden
    // slot.  Reuse overwrites the requested range; avoid an extra full-buffer
    // zero pass on every HtoD.  Failure paths above still scrub conservatively.
    release_slot(host_slot);

    uva_obs_note_copy_ex(api, "HtoD",
                         (uintptr_t)src, (uintptr_t)dst, n, crypto_stream, 0,
                         1, "authenticated");

    g_in_hook = 0;
    return 0;
}

CUresult HOOK_cuMemcpyHtoD_v2     (CUdeviceptr d, const void* s, size_t n) { return impl_HtoD_v2(d, s, n, real_cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2", NULL); }
CUresult HOOK_cuMemcpyHtoD_v2_ptds(CUdeviceptr d, const void* s, size_t n) {
    __atomic_fetch_add(&g_hook_stats.copy_ptds_observed, 1, __ATOMIC_RELAXED);
    return impl_HtoD_v2(d, s, n,
                        real_cuMemcpyHtoD_v2_ptds ? real_cuMemcpyHtoD_v2_ptds
                                                  : real_cuMemcpyHtoD_v2,
                        "cuMemcpyHtoD_v2_ptds", (CUstream)(uintptr_t)2);
}


// =============================================================================
// IMPL: HtoD 异步 (context-owned pinned pool)
// =============================================================================
static CUresult impl_HtoDAsync_v2(CUdeviceptr dst, const void* src, size_t n,
                                   CUstream stream,
                                   cuMemcpyHtoDAsync_v2_func real_fn,
                                   const char* api, int per_thread)
{
    if (!real_fn) return (CUresult)-1;
    if (n == 0) return real_fn(dst, src, 0, stream);

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n, stream);

    // Capture the application's original memcpy node.  Encrypting during
    // capture would freeze ciphertext and nonce across every graph replay.
    if (copy_stream_is_capturing(stream, per_thread)) {
        LOG_D("%s capture passthrough; protection deferred to instantiate", api);
        return real_fn(dst, src, n, stream);
    }

    __atomic_fetch_add(&g_hook_stats.copy_htod_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_htod_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        CUresult r = real_fn(dst, src, n, stream);
        uva_obs_note_copy(api, "HtoD", (uintptr_t)src,
                          (uintptr_t)dst, n, stream, r);
        return r;
    }

    CUresult reap_rc = copy_pending_reap_current_context();
    if (reap_rc) return reap_rc;
    CUresult poisoned_rc = copy_context_fail_fast(api);
    if (poisoned_rc) return poisoned_rc;
    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("HtoDAsync FIRST n=%zu stream=%p real=%p",
                       n, stream, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    const uint8_t* key = hook_get_key();

    CUcontext context = NULL;
    if (!real_cuCtxGetCurrent || real_cuCtxGetCurrent(&context) != 0 ||
        !context || !real_cuEventCreate || !raw_cuEventRecord ||
        !real_cuLaunchHostFunc) {
        g_in_hook = 0;
        return copy_fail("HtoDAsync async runtime prerequisites",
                         &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_NOT_SUPPORTED);
    }
    CUstream work_stream = copy_stream_key(stream, per_thread);

    pin_slot_t* slot = acquire_slot(n);
    if (!slot) {
        g_in_hook = 0;
        return copy_fail("HtoDAsync pinned staging pool acquire",
                         &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_OUT_OF_MEMORY);
    }

    uint8_t* pinned_nonce = pin_slot_nonce(slot);
    uint8_t* pinned_tag = pin_slot_tag(slot);
    uint8_t* pinned_status = pin_slot_status(slot);
    memcpy(pinned_nonce, nonce, 12);
    memset(pinned_status, 0, 16);
    if (!hook_cpu_aes_gcm_encrypt_to((const uint8_t*)src,
                                      (uint8_t*)slot->buf, (uint64_t)n,
                                      key, pinned_nonce, pinned_tag)) {
        memset(slot->buf, 0, n);
        release_slot(slot);
        g_in_hook = 0;
        return copy_fail("HtoDAsync pool CPU encrypt",
                         &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_UNKNOWN);
    }
    copy_test_maybe_corrupt_tag(pinned_tag);

    copy_pending_op_t* op = copy_pending_alloc(
        COPY_PENDING_HTOD, context, stream, work_stream, slot, NULL, NULL,
        (uintptr_t)src, (uintptr_t)dst, n, key, api);
    if (!op) {
        memset(slot->buf, 0, n);
        release_slot(slot);
        g_in_hook = 0;
        return copy_fail("HtoDAsync pending allocation",
                         &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_OUT_OF_MEMORY);
    }
    CUresult event_rc = real_cuEventCreate(
        &op->done_event, COPY_CUDA_EVENT_DISABLE_TIMING);
    if (event_rc != 0) {
        free(op);
        memset(slot->buf, 0, n);
        release_slot(slot);
        g_in_hook = 0;
        return event_rc;
    }

    CUresult r = real_fn(dst, slot->buf, n, stream);
    if (log_this) LOG_D("HtoDAsync(pinned) memcpy rc=%d", r);
    if (r != 0) {
        (void)raw_cuEventDestroy(op->done_event);
        free(op);
        memset(slot->buf, 0, n);
        release_slot(slot);
        g_in_hook = 0;
        return r;
    }

    int dec_rc = hook_gpu_gcm_decrypt_stream((void*)dst, (uint64_t)n,
                                              pinned_nonce, pinned_tag,
                                              pinned_status, work_stream,
                                              NULL, 0);
    if (log_this) LOG_D("HtoDAsync(pinned) gcm_decrypt launch rc=%d", dec_rc);
    if (dec_rc != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize(work_stream);
        copy_context_poison(api, "gpu_decrypt_launch",
                            (CUresult)dec_rc, stream, n, slot, NULL);
        if (drain_rc == 0) {
            (void)raw_cuEventDestroy(op->done_event);
            free(op);
            memset(slot->buf, 0, n);
            release_slot(slot);
        } else {
            quarantine_host_slot(slot);
            free(op);
        }
        g_in_hook = 0;
        return copy_fail("HtoDAsync pool GPU decrypt launch",
                         &g_hook_stats.copy_decrypt_failed,
                         (CUresult)dec_rc);
    }

    CUresult callback_rc = real_cuLaunchHostFunc(
        work_stream, copy_pending_host_callback, op);
    CUresult record_rc = callback_rc == 0
                       ? raw_cuEventRecord(op->done_event, work_stream)
                       : callback_rc;
    if (record_rc != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize(work_stream);
        if (drain_rc == 0) {
            if (callback_rc == 0) {
                (void)copy_pending_finalize_one(op);
            } else {
                (void)raw_cuEventDestroy(op->done_event);
                memset(slot->buf, 0, n);
                release_slot(slot);
                free(op);
            }
        } else {
            copy_context_poison(api, "async_completion_submit",
                                drain_rc, stream, n, slot, NULL);
            quarantine_host_slot(slot);
            /* op may still be referenced by the queued callback. */
        }
        g_in_hook = 0;
        return copy_fail("HtoDAsync completion submission",
                         &g_hook_stats.copy_decrypt_failed, record_rc);
    }

    copy_pending_publish(op);

    g_in_hook = 0;
    return r;
}

CUresult HOOK_cuMemcpyHtoDAsync_v2     (CUdeviceptr d, const void* s, size_t n, CUstream st) { return impl_HtoDAsync_v2(d, s, n, st, real_cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2", 0); }
CUresult HOOK_cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr d, const void* s, size_t n, CUstream st) {
    __atomic_fetch_add(&g_hook_stats.copy_ptsz_observed, 1, __ATOMIC_RELAXED);
    return impl_HtoDAsync_v2(d, s, n, st,
                             real_cuMemcpyHtoDAsync_v2_ptsz
                                 ? real_cuMemcpyHtoDAsync_v2_ptsz
                                 : real_cuMemcpyHtoDAsync_v2,
                             "cuMemcpyHtoDAsync_v2_ptsz", 1);
}

CUresult hook_copy_graph_htod_async(CUdeviceptr d, const void* s, size_t n,
                                    CUstream st, int per_thread)
{
    return impl_HtoDAsync_v2(d, s, n, st,
                             per_thread && real_cuMemcpyHtoDAsync_v2_ptsz
                                 ? real_cuMemcpyHtoDAsync_v2_ptsz
                                 : real_cuMemcpyHtoDAsync_v2,
                             "cuGraphLaunch:HtoD", per_thread);
}


// =============================================================================
// IMPL: DtoH 同步
// =============================================================================
static CUresult impl_DtoH_v2(void* dst, CUdeviceptr src, size_t n,
                              cuMemcpyDtoH_v2_func real_fn, const char* api,
                              CUstream crypto_stream)
{
    if (!real_fn) return (CUresult)-1;
    if (n == 0) return real_fn(dst, src, 0);

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n);

    __atomic_fetch_add(&g_hook_stats.copy_dtoh_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_dtoh_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        CUresult r = real_fn(dst, src, n);
        uva_obs_note_copy(api, "DtoH", (uintptr_t)src,
                          (uintptr_t)dst, n, crypto_stream, r);
        return r;
    }

    CUresult poisoned_rc = copy_context_fail_fast(api);
    if (poisoned_rc) return poisoned_rc;
    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("DtoH_v2 FIRST CALL n=%zu real=%p", n, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    uint64_t timing_start = 0;
    int timing_bucket = copy_size_bucket(n);
    if (g_copy_timing) {
        __atomic_fetch_add(&g_hook_stats.copy_dtoh_timing_samples, 1,
                           __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_hook_stats.copy_dtoh_bucket_samples[timing_bucket],
                           1, __ATOMIC_RELAXED);
        timing_start = copy_now_ns();
    }
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    uint64_t timing_init = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_init_ns, timing_start);
    const uint8_t* key = hook_get_key();

    timing_start = g_copy_timing ? copy_now_ns() : 0;
    void* d_staging = hook_gpu_staging_dup((const void*)src, (uint64_t)n,
                                            crypto_stream);
    uint64_t timing_gpu_stage = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_gpu_stage_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_gpu_stage_ns,
                    timing_bucket, timing_gpu_stage);
    if (!d_staging) {
        CUresult staging_rc = hook_gpu_staging_last_error();
        if (staging_rc == 0) staging_rc = COPY_CUDA_ERROR_OUT_OF_MEMORY;
        if (staging_rc != COPY_CUDA_ERROR_OUT_OF_MEMORY)
            copy_context_poison(api, "gpu_staging_duplicate",
                                staging_rc, crypto_stream, n, NULL, NULL);
        g_in_hook = 0;
        return copy_fail("DtoH GPU staging allocation",
                         &g_hook_stats.copy_encrypt_failed,
                         staging_rc);
    }

    uint8_t tag[16] = {0};
    timing_start = g_copy_timing ? copy_now_ns() : 0;
    int enc_rc = hook_gpu_gcm_encrypt_stream(d_staging, (uint64_t)n,
                                              nonce, tag, crypto_stream);
    if (log_this) LOG_D("DtoH gcm_encrypt rc=%d", enc_rc);
    if (enc_rc != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize
                          ? raw_cuStreamSynchronize(crypto_stream)
                          : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
        copy_context_poison(api, "gpu_encrypt_launch",
                            (CUresult)enc_rc, crypto_stream, n,
                            NULL, d_staging);
        if (drain_rc == 0) hook_gpu_staging_free(d_staging);
        else hook_gpu_staging_quarantine(d_staging);
        g_in_hook = 0;
        return copy_fail("DtoH GPU encrypt",
                         &g_hook_stats.copy_encrypt_failed,
                         (CUresult)enc_rc);
    }
    CUresult enc_sync_rc = raw_cuStreamSynchronize
                         ? raw_cuStreamSynchronize(crypto_stream)
                         : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
    if (enc_sync_rc != 0) {
        hook_gpu_staging_quarantine(d_staging);
        copy_context_poison(api,
                            "encrypt_stream_synchronize", enc_sync_rc,
                            crypto_stream, n, NULL, d_staging);
        g_in_hook = 0;
        return copy_fail("DtoH GPU encrypt synchronize",
                         &g_hook_stats.copy_encrypt_failed, enc_sync_rc);
    }
    uint64_t timing_gpu_encrypt = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_gpu_encrypt_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_gpu_encrypt_ns,
                    timing_bucket, timing_gpu_encrypt);

    timing_start = g_copy_timing ? copy_now_ns() : 0;
    pin_slot_t* host_slot = acquire_slot(n);
    void* cipher_tmp = host_slot ? host_slot->buf : NULL;
    uint64_t timing_host_pool = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_host_pool_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_host_pool_ns,
                    timing_bucket, timing_host_pool);
    if (!cipher_tmp) {
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return copy_fail("DtoH pinned authentication pool acquire",
                         &g_hook_stats.copy_decrypt_failed,
                         COPY_CUDA_ERROR_OUT_OF_MEMORY);
    }
    timing_start = g_copy_timing ? copy_now_ns() : 0;
    CUresult r = real_fn(cipher_tmp, (CUdeviceptr)d_staging, n);
    uint64_t timing_pcie = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_pcie_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_pcie_ns,
                    timing_bucket, timing_pcie);
    if (r != 0) {
        release_slot(host_slot);
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return r;
    }

    timing_start = g_copy_timing ? copy_now_ns() : 0;
    host_slot->contains_plaintext = 1;
    int ok = hook_cpu_aes_gcm_decrypt((uint8_t*)cipher_tmp, (uint64_t)n,
                                      key, nonce, tag);
    if (ok != 1) {
        copy_context_poison(api, "gcm_authentication",
                            COPY_CUDA_ERROR_UNKNOWN, crypto_stream, n,
                            host_slot, d_staging);
        memset(cipher_tmp, 0, n);
        release_slot(host_slot);
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return copy_fail("DtoH GCM authentication",
                         &g_hook_stats.copy_auth_failed,
                         COPY_CUDA_ERROR_UNKNOWN);
    }
    uint64_t timing_cpu_decrypt = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_cpu_decrypt_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_cpu_decrypt_ns,
                    timing_bucket, timing_cpu_decrypt);
    timing_start = g_copy_timing ? copy_now_ns() : 0;
    memcpy(dst, cipher_tmp, n);
    uint64_t timing_host_copy = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_host_copy_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_host_copy_ns,
                    timing_bucket, timing_host_copy);
    timing_start = g_copy_timing ? copy_now_ns() : 0;
    /* The hidden slot remains private to the pool.  Defer its full scrub until
     * eviction/context teardown; the next decrypt overwrites the used range. */
    uint64_t timing_host_scrub = copy_timing_add(
        &g_hook_stats.copy_dtoh_timing_host_scrub_ns, timing_start);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_host_scrub_ns,
                    timing_bucket, timing_host_scrub);
    uint64_t timing_host_commit = timing_host_copy + timing_host_scrub;
    __atomic_fetch_add(&g_hook_stats.copy_dtoh_timing_host_commit_ns,
                       timing_host_commit, __ATOMIC_RELAXED);
    copy_bucket_add(g_hook_stats.copy_dtoh_bucket_host_commit_ns,
                    timing_bucket, timing_host_commit);
    if (g_copy_timing_verbose) {
        dprintf(STDERR_FILENO,
                "[COPY-TIMING] direction=DtoH bytes=%zu init_ms=%.6f "
                "gpu_stage_ms=%.6f gpu_encrypt_auth_ms=%.6f "
                "host_pool_ms=%.6f pcie_copy_ms=%.6f "
                "cpu_decrypt_auth_ms=%.6f host_copy_ms=%.6f "
                "host_scrub_ms=%.6f host_commit_ms=%.6f\n",
                n, (double)timing_init / 1.0e6,
                (double)timing_gpu_stage / 1.0e6,
                (double)timing_gpu_encrypt / 1.0e6,
                (double)timing_host_pool / 1.0e6,
                (double)timing_pcie / 1.0e6,
                (double)timing_cpu_decrypt / 1.0e6,
                (double)timing_host_copy / 1.0e6,
                (double)timing_host_scrub / 1.0e6,
                (double)timing_host_commit / 1.0e6);
    }
    release_slot(host_slot);
    hook_gpu_staging_free(d_staging);

    uva_obs_note_copy_ex(api, "DtoH",
                         (uintptr_t)src, (uintptr_t)dst, n, crypto_stream, 0,
                         1, "authenticated");

    g_in_hook = 0;
    return 0;
}

CUresult HOOK_cuMemcpyDtoH_v2     (void* d, CUdeviceptr s, size_t n) { return impl_DtoH_v2(d, s, n, real_cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2", NULL); }
CUresult HOOK_cuMemcpyDtoH_v2_ptds(void* d, CUdeviceptr s, size_t n) {
    __atomic_fetch_add(&g_hook_stats.copy_ptds_observed, 1, __ATOMIC_RELAXED);
    return impl_DtoH_v2(d, s, n,
                        real_cuMemcpyDtoH_v2_ptds ? real_cuMemcpyDtoH_v2_ptds
                                                  : real_cuMemcpyDtoH_v2,
                        "cuMemcpyDtoH_v2_ptds", (CUstream)(uintptr_t)2);
}


// =============================================================================
// IMPL: DtoH 异步
// =============================================================================
static CUresult impl_DtoHAsync_v2(void* dst, CUdeviceptr src, size_t n,
                                   CUstream stream,
                                   cuMemcpyDtoHAsync_v2_func real_fn,
                                   const char* api, int per_thread)
{
    if (!real_fn) return (CUresult)-1;
    if (n == 0) return real_fn(dst, src, 0, stream);

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n, stream);

    if (copy_stream_is_capturing(stream, per_thread)) {
        LOG_D("%s capture passthrough; protection deferred to instantiate", api);
        return real_fn(dst, src, n, stream);
    }

    __atomic_fetch_add(&g_hook_stats.copy_dtoh_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_dtoh_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        CUresult r = real_fn(dst, src, n, stream);
        uva_obs_note_copy(api, "DtoH", (uintptr_t)src,
                          (uintptr_t)dst, n, stream, r);
        return r;
    }

    CUresult reap_rc = copy_pending_reap_current_context();
    if (reap_rc) return reap_rc;
    CUresult poisoned_rc = copy_context_fail_fast(api);
    if (poisoned_rc) return poisoned_rc;
    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("DtoHAsync FIRST n=%zu stream=%p real=%p",
                       n, stream, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    const uint8_t* key = hook_get_key();

    CUcontext context = NULL;
    if (!real_cuCtxGetCurrent || real_cuCtxGetCurrent(&context) != 0 ||
        !context || !real_cuEventCreate || !raw_cuEventRecord ||
        !real_cuLaunchHostFunc) {
        g_in_hook = 0;
        return copy_fail("DtoHAsync async runtime prerequisites",
                         &g_hook_stats.copy_encrypt_failed,
                         COPY_CUDA_ERROR_NOT_SUPPORTED);
    }
    CUstream work_stream = copy_stream_key(stream, per_thread);

    pin_slot_t* host_slot = acquire_slot(n);
    void* cipher_tmp = host_slot ? host_slot->buf : NULL;
    if (!cipher_tmp) {
        g_in_hook = 0;
        return copy_fail("DtoHAsync pinned authentication pool acquire",
                         &g_hook_stats.copy_decrypt_failed,
                         COPY_CUDA_ERROR_OUT_OF_MEMORY);
    }
    uint8_t* pinned_nonce = pin_slot_nonce(host_slot);
    uint8_t* pinned_tag = pin_slot_tag(host_slot);
    memcpy(pinned_nonce, nonce, 12);
    memset(pinned_tag, 0, 16);

    void* d_staging = hook_gpu_staging_dup((const void*)src, (uint64_t)n,
                                            work_stream);
    if (!d_staging) {
        CUresult staging_rc = hook_gpu_staging_last_error();
        if (staging_rc == 0) staging_rc = COPY_CUDA_ERROR_OUT_OF_MEMORY;
        if (staging_rc != COPY_CUDA_ERROR_OUT_OF_MEMORY)
            copy_context_poison(api,
                                "gpu_staging_duplicate", staging_rc,
                                stream, n, host_slot, NULL);
        release_slot(host_slot);
        g_in_hook = 0;
        return copy_fail("DtoHAsync GPU staging allocation",
                         &g_hook_stats.copy_encrypt_failed,
                         staging_rc);
    }

    int enc_rc = hook_gpu_gcm_encrypt_stream(d_staging, (uint64_t)n,
                                              pinned_nonce, pinned_tag,
                                              work_stream);
    if (log_this) LOG_D("DtoHAsync gcm_encrypt rc=%d", enc_rc);
    if (enc_rc != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize
                          ? raw_cuStreamSynchronize(work_stream)
                          : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
        copy_context_poison(api, "gpu_encrypt_launch",
                            (CUresult)enc_rc, stream, n, host_slot, d_staging);
        if (drain_rc == 0) {
            hook_gpu_staging_free(d_staging);
            release_slot(host_slot);
        } else {
            hook_gpu_staging_quarantine(d_staging);
            quarantine_host_slot(host_slot);
        }
        g_in_hook = 0;
        return copy_fail("DtoHAsync GPU encrypt",
                         &g_hook_stats.copy_encrypt_failed,
                         (CUresult)enc_rc);
    }

    copy_pending_op_t* op = copy_pending_alloc(
        COPY_PENDING_DTOH, context, stream, work_stream, host_slot,
        d_staging, dst, (uintptr_t)src, (uintptr_t)dst, n, key, api);
    if (!op) {
        CUresult drain_rc = raw_cuStreamSynchronize(work_stream);
        if (drain_rc == 0) {
            hook_gpu_staging_free(d_staging);
            release_slot(host_slot);
        } else {
            hook_gpu_staging_quarantine(d_staging);
            quarantine_host_slot(host_slot);
        }
        g_in_hook = 0;
        return copy_fail("DtoHAsync pending allocation",
                         &g_hook_stats.copy_decrypt_failed,
                         COPY_CUDA_ERROR_OUT_OF_MEMORY);
    }
    CUresult event_rc = real_cuEventCreate(
        &op->done_event, COPY_CUDA_EVENT_DISABLE_TIMING);
    if (event_rc != 0) {
        free(op);
        CUresult drain_rc = raw_cuStreamSynchronize(work_stream);
        if (drain_rc == 0) {
            hook_gpu_staging_free(d_staging);
            release_slot(host_slot);
        } else {
            hook_gpu_staging_quarantine(d_staging);
            quarantine_host_slot(host_slot);
        }
        g_in_hook = 0;
        return event_rc;
    }
    CUresult r = real_fn(cipher_tmp, (CUdeviceptr)d_staging, n, stream);
    if (r != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize
                          ? raw_cuStreamSynchronize(work_stream)
                          : (CUresult)COPY_CUDA_ERROR_UNKNOWN;
        if (drain_rc == 0) {
            (void)raw_cuEventDestroy(op->done_event);
            free(op);
            release_slot(host_slot);
            hook_gpu_staging_free(d_staging);
        } else {
            hook_gpu_staging_quarantine(d_staging);
            quarantine_host_slot(host_slot);
            copy_context_poison(api,
                                "copy_submit_drain_synchronize", drain_rc,
                                stream, n, host_slot, d_staging);
        }
        g_in_hook = 0;
        return r;
    }

    CUresult callback_rc = real_cuLaunchHostFunc(
        work_stream, copy_pending_host_callback, op);
    CUresult record_rc = callback_rc == 0
                       ? raw_cuEventRecord(op->done_event, work_stream)
                       : callback_rc;
    if (record_rc != 0) {
        CUresult drain_rc = raw_cuStreamSynchronize(work_stream);
        if (drain_rc == 0) {
            if (callback_rc == 0) {
                (void)copy_pending_finalize_one(op);
            } else {
                (void)raw_cuEventDestroy(op->done_event);
                hook_gpu_staging_free(d_staging);
                release_slot(host_slot);
                free(op);
            }
        } else {
            copy_context_poison(api, "async_completion_submit",
                                drain_rc, stream, n, host_slot, d_staging);
            hook_gpu_staging_quarantine(d_staging);
            quarantine_host_slot(host_slot);
            /* op may still be referenced by the queued callback. */
        }
        g_in_hook = 0;
        return copy_fail("DtoHAsync completion submission",
                         &g_hook_stats.copy_decrypt_failed, record_rc);
    }

    copy_pending_publish(op);

    g_in_hook = 0;
    return r;
}

CUresult HOOK_cuMemcpyDtoHAsync_v2     (void* d, CUdeviceptr s, size_t n, CUstream st) { return impl_DtoHAsync_v2(d, s, n, st, real_cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2", 0); }
CUresult HOOK_cuMemcpyDtoHAsync_v2_ptsz(void* d, CUdeviceptr s, size_t n, CUstream st) {
    __atomic_fetch_add(&g_hook_stats.copy_ptsz_observed, 1, __ATOMIC_RELAXED);
    return impl_DtoHAsync_v2(d, s, n, st,
                             real_cuMemcpyDtoHAsync_v2_ptsz
                                 ? real_cuMemcpyDtoHAsync_v2_ptsz
                                 : real_cuMemcpyDtoHAsync_v2,
                             "cuMemcpyDtoHAsync_v2_ptsz", 1);
}

CUresult hook_copy_graph_dtoh_async(void* d, CUdeviceptr s, size_t n,
                                    CUstream st, int per_thread)
{
    return impl_DtoHAsync_v2(d, s, n, st,
                             per_thread && real_cuMemcpyDtoHAsync_v2_ptsz
                                 ? real_cuMemcpyDtoHAsync_v2_ptsz
                                 : real_cuMemcpyDtoHAsync_v2,
                             "cuGraphLaunch:DtoH", per_thread);
}

CUresult hook_copy_graph_synchronize(CUstream stream, int per_thread)
{
    return per_thread ? HOOK_cuStreamSynchronize_ptsz(stream)
                      : HOOK_cuStreamSynchronize(stream);
}


// =============================================================================
// IMPL: 通用 cuMemcpy / cuMemcpyAsync (动态检测方向再分发)
//
// 注意: 这里转发到对应方向的 _v2 hook 时, 我们用的是 *非 _ptds* 版本。
// 因为 cuMemcpy / cuMemcpyAsync 自己的 _ptds/_ptsz 区分意义不大 (这俩很少
// 被 cudart 直接用; cudart 用的是 cuMemcpyHtoD_v2_ptds 那种具体方向版本)。
// 如果未来发现 cudart 真的会调 cuMemcpy_ptds + NULL stream, 再做精细化路由。
// =============================================================================
static CUresult impl_Memcpy_dispatch(CUdeviceptr dst, CUdeviceptr src, size_t n,
                                      cuMemcpy_func real_fn, int per_thread,
                                      const char* api)
{
    if (!real_fn) return (CUresult)-1;

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n);

    g_in_hook = 1;
    unsigned int dt = 0, st = 0;
    int dir = detect_direction(dst, src, &dt, &st);
    g_in_hook = 0;

    static int first_h2d = 1, first_d2h = 1, first_d2d = 1, first_other = 1;
    if (dir == 1 && first_h2d) { LOG_I("cuMemcpy HtoD FIRST n=%zu", n); first_h2d = 0; }
    else if (dir == 2 && first_d2h) { LOG_I("cuMemcpy DtoH FIRST n=%zu", n); first_d2h = 0; }
    else if (dir == 3 && first_d2d) { LOG_I("cuMemcpy DtoD FIRST n=%zu", n); first_d2d = 0; }
    else if ((dir == 0 || dir == 4) && first_other) {
        LOG_I("cuMemcpy OTHER(dir=%d) FIRST n=%zu", dir, n); first_other = 0;
    }

    if (dir == 1)
        return impl_HtoD_v2(dst, (const void*)src, n,
                            per_thread && real_cuMemcpyHtoD_v2_ptds
                                ? real_cuMemcpyHtoD_v2_ptds
                                : real_cuMemcpyHtoD_v2,
                            api, per_thread ? (CUstream)(uintptr_t)2 : NULL);
    if (dir == 2)
        return impl_DtoH_v2((void*)dst, src, n,
                            per_thread && real_cuMemcpyDtoH_v2_ptds
                                ? real_cuMemcpyDtoH_v2_ptds
                                : real_cuMemcpyDtoH_v2,
                            api, per_thread ? (CUstream)(uintptr_t)2 : NULL);
    if (dir == 0) {
        __atomic_fetch_add(&g_hook_stats.copy_direction_unknown, 1, __ATOMIC_RELAXED);
        if (g_hook_cfg.encrypt_copy && g_hook_cfg.copy_fail_closed)
            return copy_fail("cuMemcpy direction classification",
                             NULL,
                             COPY_CUDA_ERROR_INVALID_VALUE);
    }
    CUresult r = real_fn(dst, src, n);
    uva_obs_note_copy(api, dir == 3 ? "DtoD" : "other",
                      (uintptr_t)src, (uintptr_t)dst, n, NULL, r);
    return r;
}

static CUresult impl_MemcpyAsync_dispatch(CUdeviceptr dst, CUdeviceptr src,
                                           size_t n, CUstream stream,
                                           cuMemcpyAsync_func real_fn,
                                           int per_thread, const char* api)
{
    if (!real_fn) return (CUresult)-1;

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n, stream);

    g_in_hook = 1;
    unsigned int dt = 0, st = 0;
    int dir = detect_direction(dst, src, &dt, &st);
    g_in_hook = 0;

    static int first_h2d = 1, first_d2h = 1, first_d2d = 1, first_other = 1;
    if (dir == 1 && first_h2d) { LOG_I("cuMemcpyAsync HtoD FIRST n=%zu stream=%p", n, stream); first_h2d = 0; }
    else if (dir == 2 && first_d2h) { LOG_I("cuMemcpyAsync DtoH FIRST n=%zu stream=%p", n, stream); first_d2h = 0; }
    else if (dir == 3 && first_d2d) { LOG_I("cuMemcpyAsync DtoD FIRST n=%zu stream=%p", n, stream); first_d2d = 0; }
    else if ((dir == 0 || dir == 4) && first_other) {
        LOG_I("cuMemcpyAsync OTHER(dir=%d) FIRST n=%zu", dir, n); first_other = 0;
    }

    if (dir == 1)
        return impl_HtoDAsync_v2(dst, (const void*)src, n, stream,
                                 per_thread && real_cuMemcpyHtoDAsync_v2_ptsz
                                     ? real_cuMemcpyHtoDAsync_v2_ptsz
                                     : real_cuMemcpyHtoDAsync_v2,
                                 api, per_thread);
    if (dir == 2)
        return impl_DtoHAsync_v2((void*)dst, src, n, stream,
                                 per_thread && real_cuMemcpyDtoHAsync_v2_ptsz
                                     ? real_cuMemcpyDtoHAsync_v2_ptsz
                                     : real_cuMemcpyDtoHAsync_v2,
                                 api, per_thread);
    if (dir == 0) {
        __atomic_fetch_add(&g_hook_stats.copy_direction_unknown, 1, __ATOMIC_RELAXED);
        if (g_hook_cfg.encrypt_copy && g_hook_cfg.copy_fail_closed)
            return copy_fail("cuMemcpyAsync direction classification",
                             NULL,
                             COPY_CUDA_ERROR_INVALID_VALUE);
    }
    CUresult r = real_fn(dst, src, n, stream);
    uva_obs_note_copy(api, dir == 3 ? "DtoD" : "other",
                      (uintptr_t)src, (uintptr_t)dst, n, stream, r);
    return r;
}

CUresult HOOK_cuMemcpy         (CUdeviceptr d, CUdeviceptr s, size_t n)             { return impl_Memcpy_dispatch(d, s, n, real_cuMemcpy, 0, "cuMemcpy"); }
CUresult HOOK_cuMemcpy_ptds    (CUdeviceptr d, CUdeviceptr s, size_t n) {
    __atomic_fetch_add(&g_hook_stats.copy_ptds_observed, 1, __ATOMIC_RELAXED);
    return impl_Memcpy_dispatch(d, s, n,
                                real_cuMemcpy_ptds ? real_cuMemcpy_ptds
                                                   : real_cuMemcpy,
                                1, "cuMemcpy_ptds");
}
CUresult HOOK_cuMemcpyAsync    (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st){ return impl_MemcpyAsync_dispatch(d, s, n, st, real_cuMemcpyAsync, 0, "cuMemcpyAsync"); }
CUresult HOOK_cuMemcpyAsync_ptsz(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) {
    __atomic_fetch_add(&g_hook_stats.copy_ptsz_observed, 1, __ATOMIC_RELAXED);
    return impl_MemcpyAsync_dispatch(
        d, s, n, st,
        real_cuMemcpyAsync_ptsz ? real_cuMemcpyAsync_ptsz : real_cuMemcpyAsync,
        1, "cuMemcpyAsync_ptsz");
}

static int copy_is_device_linear(int memory_type)
{
    return memory_type == COPY_MEMORYTYPE_DEVICE ||
           memory_type == COPY_MEMORYTYPE_UNIFIED;
}

static int copy_offset_2d(size_t x, size_t y, size_t pitch, size_t width,
                          size_t* out)
{
    if (!out || x > SIZE_MAX - width || pitch < x + width ||
        (y && pitch > (SIZE_MAX - x) / y))
        return 0;
    *out = y * pitch + x;
    return 1;
}

static int copy_offset_3d(size_t x, size_t y, size_t z, size_t pitch,
                          size_t slice_height, size_t width, size_t* out)
{
    size_t row = 0, slice = 0;
    if (!copy_offset_2d(x, y, pitch, width, &row) ||
        (slice_height && pitch > SIZE_MAX / slice_height))
        return 0;
    slice = pitch * slice_height;
    if (z && slice > (SIZE_MAX - row) / z) return 0;
    *out = z * slice + row;
    return 1;
}

static int copy_size_mul(size_t a, size_t b, size_t* out)
{
    if (!out || (a && b > SIZE_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static CUresult impl_Memcpy2D(const copy_memcpy2d_t* p, CUstream stream,
                              int async, int per_thread,
                              cuMemcpy2D_func real_sync,
                              cuMemcpy2DAsync_func real_async,
                              const char* api)
{
    if (!p || (async ? !real_async : !real_sync))
        return (CUresult)COPY_CUDA_ERROR_INVALID_VALUE;
    __atomic_fetch_add(&g_hook_stats.copy_2d_observed, 1, __ATOMIC_RELAXED);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook ||
        !g_hook_cfg.encrypt_copy)
        return async ? real_async(p, stream) : real_sync(p);

    int h2d = p->srcMemoryType == COPY_MEMORYTYPE_HOST &&
              copy_is_device_linear(p->dstMemoryType);
    int d2h = copy_is_device_linear(p->srcMemoryType) &&
              p->dstMemoryType == COPY_MEMORYTYPE_HOST;
    int host_crosses_array =
        (p->srcMemoryType == COPY_MEMORYTYPE_HOST &&
         p->dstMemoryType == COPY_MEMORYTYPE_ARRAY) ||
        (p->srcMemoryType == COPY_MEMORYTYPE_ARRAY &&
         p->dstMemoryType == COPY_MEMORYTYPE_HOST);
    if (!h2d && !d2h) {
        if (host_crosses_array && g_hook_cfg.copy_fail_closed)
            return copy_fail("cuMemcpy2D host/array protection unsupported",
                             NULL, COPY_CUDA_ERROR_NOT_SUPPORTED);
        return async ? real_async(p, stream) : real_sync(p);
    }
    if (!p->WidthInBytes || !p->Height)
        return async ? real_async(p, stream) : real_sync(p);

    CUstream crypto_stream = per_thread ? (CUstream)(uintptr_t)2 : NULL;
    if (p->srcPitch == p->WidthInBytes &&
        p->dstPitch == p->WidthInBytes) {
        size_t src_off = 0, dst_off = 0, total = 0;
        if (!copy_offset_2d(p->srcXInBytes, p->srcY, p->srcPitch,
                            p->WidthInBytes, &src_off) ||
            !copy_offset_2d(p->dstXInBytes, p->dstY, p->dstPitch,
                            p->WidthInBytes, &dst_off) ||
            !copy_size_mul(p->WidthInBytes, p->Height, &total))
            return copy_fail("cuMemcpy2D contiguous range validation", NULL,
                             COPY_CUDA_ERROR_INVALID_VALUE);
        if (h2d) {
            const uint8_t* src = (const uint8_t*)p->srcHost + src_off;
            CUdeviceptr dst = (CUdeviceptr)((uintptr_t)p->dstDevice + dst_off);
            return async
                ? impl_HtoDAsync_v2(dst, src, total, stream,
                                    per_thread && real_cuMemcpyHtoDAsync_v2_ptsz
                                        ? real_cuMemcpyHtoDAsync_v2_ptsz
                                        : real_cuMemcpyHtoDAsync_v2,
                                    api, per_thread)
                : impl_HtoD_v2(dst, src, total,
                               per_thread && real_cuMemcpyHtoD_v2_ptds
                                   ? real_cuMemcpyHtoD_v2_ptds
                                   : real_cuMemcpyHtoD_v2,
                               api, crypto_stream);
        }
        CUdeviceptr src = (CUdeviceptr)((uintptr_t)p->srcDevice + src_off);
        uint8_t* dst = (uint8_t*)p->dstHost + dst_off;
        return async
            ? impl_DtoHAsync_v2(dst, src, total, stream,
                                per_thread && real_cuMemcpyDtoHAsync_v2_ptsz
                                    ? real_cuMemcpyDtoHAsync_v2_ptsz
                                    : real_cuMemcpyDtoHAsync_v2,
                                api, per_thread)
            : impl_DtoH_v2(dst, src, total,
                           per_thread && real_cuMemcpyDtoH_v2_ptds
                               ? real_cuMemcpyDtoH_v2_ptds
                               : real_cuMemcpyDtoH_v2,
                           api, crypto_stream);
    }
    for (size_t row = 0; row < p->Height; ++row) {
        size_t src_off = 0, dst_off = 0;
        if (!copy_offset_2d(p->srcXInBytes, p->srcY + row, p->srcPitch,
                            p->WidthInBytes, &src_off) ||
            !copy_offset_2d(p->dstXInBytes, p->dstY + row, p->dstPitch,
                            p->WidthInBytes, &dst_off))
            return copy_fail("cuMemcpy2D pitch/offset validation", NULL,
                             COPY_CUDA_ERROR_INVALID_VALUE);
        CUresult rc;
        if (h2d) {
            const uint8_t* src = (const uint8_t*)p->srcHost + src_off;
            CUdeviceptr dst = (CUdeviceptr)((uintptr_t)p->dstDevice + dst_off);
            rc = async
                ? impl_HtoDAsync_v2(dst, src, p->WidthInBytes, stream,
                                    per_thread && real_cuMemcpyHtoDAsync_v2_ptsz
                                        ? real_cuMemcpyHtoDAsync_v2_ptsz
                                        : real_cuMemcpyHtoDAsync_v2,
                                    api, per_thread)
                : impl_HtoD_v2(dst, src, p->WidthInBytes,
                               per_thread && real_cuMemcpyHtoD_v2_ptds
                                   ? real_cuMemcpyHtoD_v2_ptds
                                   : real_cuMemcpyHtoD_v2,
                               api, crypto_stream);
        } else {
            CUdeviceptr src = (CUdeviceptr)((uintptr_t)p->srcDevice + src_off);
            uint8_t* dst = (uint8_t*)p->dstHost + dst_off;
            rc = async
                ? impl_DtoHAsync_v2(dst, src, p->WidthInBytes, stream,
                                    per_thread && real_cuMemcpyDtoHAsync_v2_ptsz
                                        ? real_cuMemcpyDtoHAsync_v2_ptsz
                                        : real_cuMemcpyDtoHAsync_v2,
                                    api, per_thread)
                : impl_DtoH_v2(dst, src, p->WidthInBytes,
                               per_thread && real_cuMemcpyDtoH_v2_ptds
                                   ? real_cuMemcpyDtoH_v2_ptds
                                   : real_cuMemcpyDtoH_v2,
                               api, crypto_stream);
        }
        if (rc != 0) return rc;
    }
    return 0;
}

static CUresult impl_Memcpy3D(const copy_memcpy3d_t* p, CUstream stream,
                              int async, int per_thread,
                              cuMemcpy3D_func real_sync,
                              cuMemcpy3DAsync_func real_async,
                              const char* api)
{
    if (!p || (async ? !real_async : !real_sync))
        return (CUresult)COPY_CUDA_ERROR_INVALID_VALUE;
    __atomic_fetch_add(&g_hook_stats.copy_3d_observed, 1, __ATOMIC_RELAXED);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook ||
        !g_hook_cfg.encrypt_copy)
        return async ? real_async(p, stream) : real_sync(p);

    int h2d = p->srcMemoryType == COPY_MEMORYTYPE_HOST &&
              copy_is_device_linear(p->dstMemoryType);
    int d2h = copy_is_device_linear(p->srcMemoryType) &&
              p->dstMemoryType == COPY_MEMORYTYPE_HOST;
    int host_crosses_array =
        (p->srcMemoryType == COPY_MEMORYTYPE_HOST &&
         p->dstMemoryType == COPY_MEMORYTYPE_ARRAY) ||
        (p->srcMemoryType == COPY_MEMORYTYPE_ARRAY &&
         p->dstMemoryType == COPY_MEMORYTYPE_HOST);
    if (!h2d && !d2h) {
        if (host_crosses_array && g_hook_cfg.copy_fail_closed)
            return copy_fail("cuMemcpy3D host/array protection unsupported",
                             NULL, COPY_CUDA_ERROR_NOT_SUPPORTED);
        return async ? real_async(p, stream) : real_sync(p);
    }
    if (!p->WidthInBytes || !p->Height || !p->Depth)
        return async ? real_async(p, stream) : real_sync(p);
    if (p->srcLOD || p->dstLOD || p->reserved0 || p->reserved1)
        return copy_fail("cuMemcpy3D unsupported LOD/reserved field", NULL,
                         COPY_CUDA_ERROR_INVALID_VALUE);

    size_t src_slice_h = p->srcHeight ? p->srcHeight : p->Height;
    size_t dst_slice_h = p->dstHeight ? p->dstHeight : p->Height;
    CUstream crypto_stream = per_thread ? (CUstream)(uintptr_t)2 : NULL;
    if (p->srcXInBytes == 0 && p->srcY == 0 &&
        p->dstXInBytes == 0 && p->dstY == 0 &&
        p->srcPitch == p->WidthInBytes &&
        p->dstPitch == p->WidthInBytes &&
        src_slice_h == p->Height && dst_slice_h == p->Height) {
        size_t plane = 0, total = 0, src_off = 0, dst_off = 0;
        if (!copy_size_mul(p->WidthInBytes, p->Height, &plane) ||
            !copy_size_mul(plane, p->Depth, &total) ||
            !copy_offset_3d(0, 0, p->srcZ, p->srcPitch, src_slice_h,
                            p->WidthInBytes, &src_off) ||
            !copy_offset_3d(0, 0, p->dstZ, p->dstPitch, dst_slice_h,
                            p->WidthInBytes, &dst_off))
            return copy_fail("cuMemcpy3D contiguous range validation", NULL,
                             COPY_CUDA_ERROR_INVALID_VALUE);
        if (h2d) {
            const uint8_t* src = (const uint8_t*)p->srcHost + src_off;
            CUdeviceptr dst = (CUdeviceptr)((uintptr_t)p->dstDevice + dst_off);
            return async
                ? impl_HtoDAsync_v2(dst, src, total, stream,
                                    per_thread && real_cuMemcpyHtoDAsync_v2_ptsz
                                        ? real_cuMemcpyHtoDAsync_v2_ptsz
                                        : real_cuMemcpyHtoDAsync_v2,
                                    api, per_thread)
                : impl_HtoD_v2(dst, src, total,
                               per_thread && real_cuMemcpyHtoD_v2_ptds
                                   ? real_cuMemcpyHtoD_v2_ptds
                                   : real_cuMemcpyHtoD_v2,
                               api, crypto_stream);
        }
        CUdeviceptr src = (CUdeviceptr)((uintptr_t)p->srcDevice + src_off);
        uint8_t* dst = (uint8_t*)p->dstHost + dst_off;
        return async
            ? impl_DtoHAsync_v2(dst, src, total, stream,
                                per_thread && real_cuMemcpyDtoHAsync_v2_ptsz
                                    ? real_cuMemcpyDtoHAsync_v2_ptsz
                                    : real_cuMemcpyDtoHAsync_v2,
                                api, per_thread)
            : impl_DtoH_v2(dst, src, total,
                           per_thread && real_cuMemcpyDtoH_v2_ptds
                               ? real_cuMemcpyDtoH_v2_ptds
                               : real_cuMemcpyDtoH_v2,
                           api, crypto_stream);
    }
    for (size_t z = 0; z < p->Depth; ++z) {
        for (size_t y = 0; y < p->Height; ++y) {
            size_t src_off = 0, dst_off = 0;
            if (!copy_offset_3d(p->srcXInBytes, p->srcY + y, p->srcZ + z,
                                p->srcPitch, src_slice_h, p->WidthInBytes,
                                &src_off) ||
                !copy_offset_3d(p->dstXInBytes, p->dstY + y, p->dstZ + z,
                                p->dstPitch, dst_slice_h, p->WidthInBytes,
                                &dst_off))
                return copy_fail("cuMemcpy3D pitch/offset validation", NULL,
                                 COPY_CUDA_ERROR_INVALID_VALUE);
            CUresult rc;
            if (h2d) {
                const uint8_t* src = (const uint8_t*)p->srcHost + src_off;
                CUdeviceptr dst = (CUdeviceptr)((uintptr_t)p->dstDevice + dst_off);
                rc = async
                    ? impl_HtoDAsync_v2(dst, src, p->WidthInBytes, stream,
                                        per_thread && real_cuMemcpyHtoDAsync_v2_ptsz
                                            ? real_cuMemcpyHtoDAsync_v2_ptsz
                                            : real_cuMemcpyHtoDAsync_v2,
                                        api, per_thread)
                    : impl_HtoD_v2(dst, src, p->WidthInBytes,
                                   per_thread && real_cuMemcpyHtoD_v2_ptds
                                       ? real_cuMemcpyHtoD_v2_ptds
                                       : real_cuMemcpyHtoD_v2,
                                   api, crypto_stream);
            } else {
                CUdeviceptr src = (CUdeviceptr)((uintptr_t)p->srcDevice + src_off);
                uint8_t* dst = (uint8_t*)p->dstHost + dst_off;
                rc = async
                    ? impl_DtoHAsync_v2(dst, src, p->WidthInBytes, stream,
                                        per_thread && real_cuMemcpyDtoHAsync_v2_ptsz
                                            ? real_cuMemcpyDtoHAsync_v2_ptsz
                                            : real_cuMemcpyDtoHAsync_v2,
                                        api, per_thread)
                    : impl_DtoH_v2(dst, src, p->WidthInBytes,
                                   per_thread && real_cuMemcpyDtoH_v2_ptds
                                       ? real_cuMemcpyDtoH_v2_ptds
                                       : real_cuMemcpyDtoH_v2,
                                   api, crypto_stream);
            }
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static CUresult HOOK_cuMemcpy2D(const void* p) {
    return impl_Memcpy2D((const copy_memcpy2d_t*)p, NULL, 0, 0,
                         real_cuMemcpy2D, NULL, "cuMemcpy2D_v2");
}
static CUresult HOOK_cuMemcpy2D_ptds(const void* p) {
    __atomic_fetch_add(&g_hook_stats.copy_ptds_observed, 1, __ATOMIC_RELAXED);
    return impl_Memcpy2D((const copy_memcpy2d_t*)p, NULL, 0, 1,
                         real_cuMemcpy2D_ptds ? real_cuMemcpy2D_ptds
                                              : real_cuMemcpy2D,
                         NULL, "cuMemcpy2D_v2_ptds");
}
static CUresult HOOK_cuMemcpy2DAsync(const void* p, CUstream st) {
    return impl_Memcpy2D((const copy_memcpy2d_t*)p, st, 1, 0, NULL,
                         real_cuMemcpy2DAsync, "cuMemcpy2DAsync_v2");
}
static CUresult HOOK_cuMemcpy2DAsync_ptsz(const void* p, CUstream st) {
    __atomic_fetch_add(&g_hook_stats.copy_ptsz_observed, 1, __ATOMIC_RELAXED);
    return impl_Memcpy2D((const copy_memcpy2d_t*)p, st, 1, 1, NULL,
                         real_cuMemcpy2DAsync_ptsz ? real_cuMemcpy2DAsync_ptsz
                                                   : real_cuMemcpy2DAsync,
                         "cuMemcpy2DAsync_v2_ptsz");
}
static CUresult HOOK_cuMemcpy3D(const void* p) {
    return impl_Memcpy3D((const copy_memcpy3d_t*)p, NULL, 0, 0,
                         real_cuMemcpy3D, NULL, "cuMemcpy3D_v2");
}
static CUresult HOOK_cuMemcpy3D_ptds(const void* p) {
    __atomic_fetch_add(&g_hook_stats.copy_ptds_observed, 1, __ATOMIC_RELAXED);
    return impl_Memcpy3D((const copy_memcpy3d_t*)p, NULL, 0, 1,
                         real_cuMemcpy3D_ptds ? real_cuMemcpy3D_ptds
                                              : real_cuMemcpy3D,
                         NULL, "cuMemcpy3D_v2_ptds");
}
static CUresult HOOK_cuMemcpy3DAsync(const void* p, CUstream st) {
    return impl_Memcpy3D((const copy_memcpy3d_t*)p, st, 1, 0, NULL,
                         real_cuMemcpy3DAsync, "cuMemcpy3DAsync_v2");
}
static CUresult HOOK_cuMemcpy3DAsync_ptsz(const void* p, CUstream st) {
    __atomic_fetch_add(&g_hook_stats.copy_ptsz_observed, 1, __ATOMIC_RELAXED);
    return impl_Memcpy3D((const copy_memcpy3d_t*)p, st, 1, 1, NULL,
                         real_cuMemcpy3DAsync_ptsz ? real_cuMemcpy3DAsync_ptsz
                                                   : real_cuMemcpy3DAsync,
                         "cuMemcpy3DAsync_v2_ptsz");
}


// =============================================================================
// Async completion observation boundaries.
// =============================================================================
static CUresult impl_cuStreamSynchronize(CUstream stream,
                                          cuStreamSynchronize_func real_fn,
                                          int per_thread)
{
    if (!real_fn) return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return real_fn(stream);
    CUcontext context = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&context);
    g_in_hook = 1;
    CUresult rc = real_fn(stream);
    if (rc == 0 && context) {
        CUstream key = copy_stream_key(stream, per_thread);
        CUresult async_rc = copy_pending_finalize_scope(
            context, 0, key, (long)syscall(SYS_gettid), UINT64_MAX, 0);
        if (async_rc) rc = async_rc;
        CUresult graph_rc = hook_graph_copy_complete_stream(
            context, stream, per_thread);
        if (rc == 0 && graph_rc != 0) rc = graph_rc;
    }
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuStreamSynchronize(CUstream stream)
{
    return impl_cuStreamSynchronize(stream, raw_cuStreamSynchronize, 0);
}

static CUresult HOOK_cuStreamSynchronize_ptsz(CUstream stream)
{
    return impl_cuStreamSynchronize(
        stream, real_cuStreamSynchronize_ptsz
                  ? real_cuStreamSynchronize_ptsz : raw_cuStreamSynchronize,
        1);
}

static CUresult impl_cuStreamQuery(CUstream stream,
                                    cuStreamQuery_func real_fn,
                                    int per_thread)
{
    if (!real_fn) return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return real_fn(stream);
    CUcontext context = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&context);
    g_in_hook = 1;
    CUresult rc = real_fn(stream);
    if (rc == 0 && context) {
        CUstream key = copy_stream_key(stream, per_thread);
        CUresult async_rc = copy_pending_finalize_scope(
            context, 0, key, (long)syscall(SYS_gettid), UINT64_MAX, 0);
        if (async_rc) rc = async_rc;
        CUresult graph_rc = hook_graph_copy_complete_stream(
            context, stream, per_thread);
        if (rc == 0 && graph_rc != 0) rc = graph_rc;
    }
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuStreamQuery(CUstream stream)
{
    return impl_cuStreamQuery(stream, raw_cuStreamQuery, 0);
}

static CUresult HOOK_cuStreamQuery_ptsz(CUstream stream)
{
    return impl_cuStreamQuery(
        stream, real_cuStreamQuery_ptsz
                  ? real_cuStreamQuery_ptsz : raw_cuStreamQuery,
        1);
}

static CUresult HOOK_cuCtxSynchronize(void)
{
    if (!raw_cuCtxSynchronize)
        return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return raw_cuCtxSynchronize();
    CUcontext context = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&context);
    g_in_hook = 1;
    CUresult rc = raw_cuCtxSynchronize();
    if (rc == 0 && context) {
        CUresult async_rc = copy_pending_finalize_scope(
            context, 1, NULL, 0, UINT64_MAX, 0);
        if (async_rc) rc = async_rc;
        CUresult graph_rc = hook_graph_copy_complete_context(context);
        if (rc == 0 && graph_rc != 0) rc = graph_rc;
    }
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuStreamDestroy(CUstream stream)
{
    if (!raw_cuStreamDestroy)
        return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return raw_cuStreamDestroy(stream);
    CUresult completion = impl_cuStreamSynchronize(
        stream, raw_cuStreamSynchronize, 0);
    g_in_hook = 1;
    CUresult destroy_rc = raw_cuStreamDestroy(stream);
    g_in_hook = 0;
    return completion != 0 ? completion : destroy_rc;
}

static CUresult HOOK_cuCtxDestroy(CUcontext context)
{
    if (!raw_cuCtxDestroy || !context)
        return (CUresult)COPY_CUDA_ERROR_INVALID_VALUE;
    if (g_in_hook) return raw_cuCtxDestroy(context);

    CUcontext saved = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&saved);
    if (saved != context &&
        (!real_cuCtxSetCurrent || real_cuCtxSetCurrent(context) != 0))
        return (CUresult)COPY_CUDA_ERROR_INVALID_VALUE;

    g_in_hook = 1;
    CUresult sync_rc = raw_cuCtxSynchronize
                     ? raw_cuCtxSynchronize()
                     : (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    CUresult completion = sync_rc;
    if (sync_rc == 0) {
        CUresult async_rc = copy_pending_finalize_scope(
            context, 1, NULL, 0, UINT64_MAX, 0);
        CUresult graph_rc = hook_graph_copy_complete_context(context);
        if (async_rc != 0) completion = async_rc;
        else if (graph_rc != 0) completion = graph_rc;

        // All context work is now proven complete.  Release plans before the
        // crypto module and its per-context key/staging resources.
        hook_graph_copy_release_context(context);
        destroy_pin_pool_context(context);
        copy_event_fence_remove_context(context);
        hook_crypto_context_release(context);
    }
    if (saved != context && real_cuCtxSetCurrent)
        (void)real_cuCtxSetCurrent(saved);
    CUresult destroy_rc = raw_cuCtxDestroy(context);
    g_in_hook = 0;
    return completion != 0 ? completion : destroy_rc;
}

static CUresult impl_cuEventRecord(CUevent event, CUstream stream,
                                    cuEventRecord_func real_fn,
                                    int per_thread)
{
    if (!real_fn) return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return real_fn(event, stream);
    CUcontext context = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&context);
    g_in_hook = 1;
    CUresult rc = real_fn(event, stream);
    if (rc == 0 && context)
        copy_event_fence_record(event, context,
                                copy_stream_key(stream, per_thread),
                                stream, per_thread,
                                (long)syscall(SYS_gettid));
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuEventRecord(CUevent event, CUstream stream)
{
    return impl_cuEventRecord(event, stream, raw_cuEventRecord, 0);
}

static CUresult HOOK_cuEventRecord_ptsz(CUevent event, CUstream stream)
{
    return impl_cuEventRecord(
        event, stream,
        real_cuEventRecord_ptsz ? real_cuEventRecord_ptsz
                                : raw_cuEventRecord,
        1);
}

static CUresult impl_cuEventRecordWithFlags(
    CUevent event, CUstream stream, unsigned int flags,
    cuEventRecordWithFlags_func real_fn, int per_thread)
{
    if (!real_fn) return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return real_fn(event, stream, flags);
    CUcontext context = NULL;
    if (real_cuCtxGetCurrent) (void)real_cuCtxGetCurrent(&context);
    g_in_hook = 1;
    CUresult rc = real_fn(event, stream, flags);
    if (rc == 0 && context)
        copy_event_fence_record(event, context,
                                copy_stream_key(stream, per_thread),
                                stream, per_thread,
                                (long)syscall(SYS_gettid));
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuEventRecordWithFlags(
    CUevent event, CUstream stream, unsigned int flags)
{
    return impl_cuEventRecordWithFlags(
        event, stream, flags, raw_cuEventRecordWithFlags, 0);
}

static CUresult HOOK_cuEventRecordWithFlags_ptsz(
    CUevent event, CUstream stream, unsigned int flags)
{
    return impl_cuEventRecordWithFlags(
        event, stream, flags,
        real_cuEventRecordWithFlags_ptsz
            ? real_cuEventRecordWithFlags_ptsz : raw_cuEventRecordWithFlags,
        1);
}

static CUresult HOOK_cuEventSynchronize(CUevent event)
{
    if (!raw_cuEventSynchronize)
        return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return raw_cuEventSynchronize(event);
    g_in_hook = 1;
    CUresult rc = raw_cuEventSynchronize(event);
    if (rc == 0) {
        CUcontext context = NULL;
        CUstream stream_key = NULL;
        CUstream api_stream = NULL;
        int per_thread = 0;
        long tid = 0;
        uint64_t max_id = 0;
        CUresult async_rc = 0;
        if (copy_event_fence_lookup(event, &context, &stream_key,
                                    &api_stream, &per_thread,
                                    &tid, &max_id) && context) {
            async_rc = copy_pending_finalize_scope(
                context, 0, stream_key, tid, max_id, 0);
            CUresult graph_rc = hook_graph_copy_complete_stream(
                context, api_stream, per_thread);
            if (async_rc == 0 && graph_rc != 0) async_rc = graph_rc;
        } else {
            async_rc = copy_pending_reap_current_context();
        }
        if (async_rc) rc = async_rc;
    }
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuEventQuery(CUevent event)
{
    if (!raw_cuEventQuery)
        return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return raw_cuEventQuery(event);
    g_in_hook = 1;
    CUresult rc = raw_cuEventQuery(event);
    if (rc == 0) {
        CUcontext context = NULL;
        CUstream stream_key = NULL;
        CUstream api_stream = NULL;
        int per_thread = 0;
        long tid = 0;
        uint64_t max_id = 0;
        CUresult async_rc = 0;
        if (copy_event_fence_lookup(event, &context, &stream_key,
                                    &api_stream, &per_thread,
                                    &tid, &max_id) && context) {
            async_rc = copy_pending_finalize_scope(
                context, 0, stream_key, tid, max_id, 0);
            CUresult graph_rc = hook_graph_copy_complete_stream(
                context, api_stream, per_thread);
            if (async_rc == 0 && graph_rc != 0) async_rc = graph_rc;
        } else {
            async_rc = copy_pending_reap_current_context();
        }
        if (async_rc) rc = async_rc;
    }
    g_in_hook = 0;
    return rc;
}

static CUresult HOOK_cuEventDestroy(CUevent event)
{
    if (!raw_cuEventDestroy)
        return (CUresult)COPY_CUDA_ERROR_NOT_SUPPORTED;
    if (g_in_hook) return raw_cuEventDestroy(event);
    g_in_hook = 1;
    CUresult rc = raw_cuEventDestroy(event);
    if (rc == 0) copy_event_fence_remove(event);
    g_in_hook = 0;
    return rc;
}


// =============================================================================
// 公开符号导出 — LD_PRELOAD 让 libcuda 的同名函数被 override
//
// !! 实验性: 暂时注释掉 _ptds / _ptsz 变体的公开导出
// 假设是 libcudart 看到这些符号在全局可见时, 会走 cuGetExportTable 快速路径
// (绕过 cuGetProcAddress, 也绕过我们 hook). 如果不导出, 它可能回退到老路径.
// dispatch 注册表里仍保留 _ptds/_ptsz, 所以一旦 cuGetProcAddress 被调到, 仍能拦.
// =============================================================================
CUresult cuMemcpyHtoD_v2     (CUdeviceptr d, const void* s, size_t n) { return HOOK_cuMemcpyHtoD_v2     (d, s, n); }
// CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr d, const void* s, size_t n) { return HOOK_cuMemcpyHtoD_v2_ptds(d, s, n); }   // EXPERIMENTAL: disabled
CUresult cuMemcpyHtoD        (CUdeviceptr d, const void* s, size_t n) { return HOOK_cuMemcpyHtoD_v2     (d, s, n); }

CUresult cuMemcpyDtoH_v2     (void* d, CUdeviceptr s, size_t n)       { return HOOK_cuMemcpyDtoH_v2     (d, s, n); }
// CUresult cuMemcpyDtoH_v2_ptds(void* d, CUdeviceptr s, size_t n)       { return HOOK_cuMemcpyDtoH_v2_ptds(d, s, n); }   // EXPERIMENTAL: disabled
CUresult cuMemcpyDtoH        (void* d, CUdeviceptr s, size_t n)       { return HOOK_cuMemcpyDtoH_v2     (d, s, n); }

CUresult cuMemcpyHtoDAsync_v2     (CUdeviceptr d, const void* s, size_t n, CUstream st) { return HOOK_cuMemcpyHtoDAsync_v2     (d, s, n, st); }
// CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr d, const void* s, size_t n, CUstream st) { return HOOK_cuMemcpyHtoDAsync_v2_ptsz(d, s, n, st); }   // EXPERIMENTAL: disabled
CUresult cuMemcpyHtoDAsync        (CUdeviceptr d, const void* s, size_t n, CUstream st) { return HOOK_cuMemcpyHtoDAsync_v2     (d, s, n, st); }

CUresult cuMemcpyDtoHAsync_v2     (void* d, CUdeviceptr s, size_t n, CUstream st) { return HOOK_cuMemcpyDtoHAsync_v2     (d, s, n, st); }
// CUresult cuMemcpyDtoHAsync_v2_ptsz(void* d, CUdeviceptr s, size_t n, CUstream st) { return HOOK_cuMemcpyDtoHAsync_v2_ptsz(d, s, n, st); }   // EXPERIMENTAL: disabled
CUresult cuMemcpyDtoHAsync        (void* d, CUdeviceptr s, size_t n, CUstream st) { return HOOK_cuMemcpyDtoHAsync_v2     (d, s, n, st); }

CUresult cuMemcpy        (CUdeviceptr d, CUdeviceptr s, size_t n) { return HOOK_cuMemcpy     (d, s, n); }
// CUresult cuMemcpy_ptds   (CUdeviceptr d, CUdeviceptr s, size_t n) { return HOOK_cuMemcpy_ptds(d, s, n); }   // EXPERIMENTAL: disabled
CUresult cuMemcpyAsync   (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) { return HOOK_cuMemcpyAsync     (d, s, n, st); }
// CUresult cuMemcpyAsync_ptsz(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st){ return HOOK_cuMemcpyAsync_ptsz(d, s, n, st); }   // EXPERIMENTAL: disabled

// Observe-only multidimensional copy exports.  They intentionally preserve the
// real operation unchanged and only increment usage counters.
CUresult cuMemcpy2D_v2(const void* p) { return HOOK_cuMemcpy2D(p); }
CUresult cuMemcpy2DAsync_v2(const void* p, CUstream st) { return HOOK_cuMemcpy2DAsync(p, st); }
CUresult cuMemcpy3D_v2(const void* p) { return HOOK_cuMemcpy3D(p); }
CUresult cuMemcpy3DAsync_v2(const void* p, CUstream st) { return HOOK_cuMemcpy3DAsync(p, st); }

CUresult cuStreamSynchronize(CUstream st) { return HOOK_cuStreamSynchronize(st); }
CUresult cuStreamQuery(CUstream st) { return HOOK_cuStreamQuery(st); }
CUresult cuStreamDestroy(CUstream st) { return HOOK_cuStreamDestroy(st); }
CUresult cuStreamDestroy_v2(CUstream st) { return HOOK_cuStreamDestroy(st); }
CUresult cuCtxSynchronize(void) { return HOOK_cuCtxSynchronize(); }
CUresult cuCtxDestroy(CUcontext ctx) { return HOOK_cuCtxDestroy(ctx); }
CUresult cuCtxDestroy_v2(CUcontext ctx) { return HOOK_cuCtxDestroy(ctx); }
CUresult cuEventRecord(CUevent ev, CUstream st) { return HOOK_cuEventRecord(ev, st); }
CUresult cuEventRecordWithFlags(CUevent ev, CUstream st, unsigned int flags) { return HOOK_cuEventRecordWithFlags(ev, st, flags); }
CUresult cuEventSynchronize(CUevent ev) { return HOOK_cuEventSynchronize(ev); }
CUresult cuEventQuery(CUevent ev) { return HOOK_cuEventQuery(ev); }
CUresult cuEventDestroy(CUevent ev) { return HOOK_cuEventDestroy(ev); }
CUresult cuEventDestroy_v2(CUevent ev) { return HOOK_cuEventDestroy(ev); }


// =============================================================================
// 模块注册入口
// =============================================================================
void hook_copy_register(void)
{
    static int pool_configured = 0;
    if (!pool_configured) {
        configure_pin_pool();
        (void)atexit(destroy_all_pin_pools);
        pool_configured = 1;
    }
    const char *timing_env = getenv("HOOK_COPY_TIMING");
    g_copy_timing = timing_env && timing_env[0] == '1';
    const char *timing_verbose_env = getenv("HOOK_COPY_TIMING_VERBOSE");
    g_copy_timing_verbose = timing_verbose_env && timing_verbose_env[0] == '1';
    if (g_copy_timing)
        LOG_I("copy stage timing enabled (HOOK_COPY_TIMING=1)");
    const char* pipeline_env = getenv("HOOK_HTOD_PIPELINE");
    g_htod_pipeline = pipeline_env && pipeline_env[0] == '1';
    const char* pipeline_chunk_env = getenv("HOOK_HTOD_PIPELINE_CHUNK_MIB");
    if (pipeline_chunk_env && pipeline_chunk_env[0]) {
        unsigned long long mib = strtoull(pipeline_chunk_env, NULL, 10);
        if (mib && mib <= SIZE_MAX / (1024u * 1024u))
            g_htod_pipeline_chunk = (size_t)mib * 1024u * 1024u;
    }
    const char* pipeline_threshold_env =
        getenv("HOOK_HTOD_PIPELINE_THRESHOLD_MIB");
    if (pipeline_threshold_env && pipeline_threshold_env[0]) {
        unsigned long long mib = strtoull(pipeline_threshold_env, NULL, 10);
        if (mib && mib <= SIZE_MAX / (1024u * 1024u))
            g_htod_pipeline_threshold = (size_t)mib * 1024u * 1024u;
    }
    LOG_I("HtoD two-slot pipeline=%d chunk=%zu threshold=%zu",
          g_htod_pipeline, g_htod_pipeline_chunk,
          g_htod_pipeline_threshold);
    const char* inject_auth = getenv("HOOK_COPY_TEST_INJECT_AUTH_FAIL_ONCE");
    g_copy_test_inject_auth_fail_once = inject_auth && inject_auth[0] == '1';
    if (g_copy_test_inject_auth_fail_once)
        LOG_W("TEST ONLY authentication-failure injection enabled");
    const char* inject_dtoh_auth = getenv(
        "HOOK_COPY_TEST_INJECT_DTOH_AUTH_FAIL_ONCE");
    g_copy_test_inject_dtoh_auth_fail_once =
        inject_dtoh_auth && inject_dtoh_auth[0] == '1';
    if (g_copy_test_inject_dtoh_auth_fail_once)
        LOG_W("TEST ONLY deferred DtoH authentication-failure injection enabled");

    // ── 1. 解析真函数 (只解析非 _ptds 变体, 匹配 OLD 行为) ──
    //
    // !! 重要: dlsym _ptds 变体会让 libcuda 提前初始化完整函数表,
    //         导致 cudart 走 cuGetExportTable 而绕过我们的 cuGetProcAddress hook.
    //         所以这里只 dlsym OLD 代码也 dlsym 的那些非 _ptds 名字.
    //         (real_*_ptds 函数指针留空, 当 cudart 走 cuGetProcAddress 查 _ptds
    //         时, 我们的 dispatch 拦截到再填它们.)
    real_cuMemcpyHtoD_v2      = (cuMemcpyHtoD_v2_func)      hook_resolve_cuda_symbol("cuMemcpyHtoD_v2");
    // real_cuMemcpyHtoD_v2_ptds = (cuMemcpyHtoD_v2_func)      hook_resolve_cuda_symbol("cuMemcpyHtoD_v2_ptds");   // EXPERIMENTAL: disabled
    if (!real_cuMemcpyHtoD_v2)
        real_cuMemcpyHtoD_v2  = (cuMemcpyHtoD_v2_func)      hook_resolve_cuda_symbol("cuMemcpyHtoD");

    real_cuMemcpyDtoH_v2      = (cuMemcpyDtoH_v2_func)      hook_resolve_cuda_symbol("cuMemcpyDtoH_v2");
    // real_cuMemcpyDtoH_v2_ptds = (cuMemcpyDtoH_v2_func)      hook_resolve_cuda_symbol("cuMemcpyDtoH_v2_ptds");   // EXPERIMENTAL: disabled
    if (!real_cuMemcpyDtoH_v2)
        real_cuMemcpyDtoH_v2  = (cuMemcpyDtoH_v2_func)      hook_resolve_cuda_symbol("cuMemcpyDtoH");

    real_cuMemcpyHtoDAsync_v2      = (cuMemcpyHtoDAsync_v2_func) hook_resolve_cuda_symbol("cuMemcpyHtoDAsync_v2");
    // real_cuMemcpyHtoDAsync_v2_ptsz = (cuMemcpyHtoDAsync_v2_func) hook_resolve_cuda_symbol("cuMemcpyHtoDAsync_v2_ptsz");   // EXPERIMENTAL: disabled
    if (!real_cuMemcpyHtoDAsync_v2)
        real_cuMemcpyHtoDAsync_v2  = (cuMemcpyHtoDAsync_v2_func) hook_resolve_cuda_symbol("cuMemcpyHtoDAsync");

    real_cuMemcpyDtoHAsync_v2      = (cuMemcpyDtoHAsync_v2_func) hook_resolve_cuda_symbol("cuMemcpyDtoHAsync_v2");
    // real_cuMemcpyDtoHAsync_v2_ptsz = (cuMemcpyDtoHAsync_v2_func) hook_resolve_cuda_symbol("cuMemcpyDtoHAsync_v2_ptsz");   // EXPERIMENTAL: disabled
    if (!real_cuMemcpyDtoHAsync_v2)
        real_cuMemcpyDtoHAsync_v2  = (cuMemcpyDtoHAsync_v2_func) hook_resolve_cuda_symbol("cuMemcpyDtoHAsync");

    real_cuMemcpy            = (cuMemcpy_func)            hook_resolve_cuda_symbol("cuMemcpy");
    // real_cuMemcpy_ptds       = (cuMemcpy_func)            hook_resolve_cuda_symbol("cuMemcpy_ptds");           // EXPERIMENTAL: disabled
    real_cuMemcpyAsync       = (cuMemcpyAsync_func)       hook_resolve_cuda_symbol("cuMemcpyAsync");
    // real_cuMemcpyAsync_ptsz  = (cuMemcpyAsync_func)       hook_resolve_cuda_symbol("cuMemcpyAsync_ptsz");      // EXPERIMENTAL: disabled

    raw_cuStreamSynchronize  = (cuStreamSynchronize_func) hook_resolve_cuda_symbol("cuStreamSynchronize");
    real_cuStreamSynchronize = raw_cuStreamSynchronize;
    raw_cuStreamQuery        = (cuStreamQuery_func)       hook_resolve_cuda_symbol("cuStreamQuery");
    real_cuStreamQuery       = raw_cuStreamQuery;

    real_cuPointerGetAttribute = (cuPointerGetAttribute_func)
        hook_resolve_cuda_symbol("cuPointerGetAttribute_v2");
    if (!real_cuPointerGetAttribute)
        real_cuPointerGetAttribute = (cuPointerGetAttribute_func)
            hook_resolve_cuda_symbol("cuPointerGetAttribute");

    real_cuMemHostAlloc     = (cuMemHostAlloc_func)     hook_resolve_cuda_symbol("cuMemHostAlloc");
    real_cuMemFreeHost      = (cuMemFreeHost_func)      hook_resolve_cuda_symbol("cuMemFreeHost");
    real_cuEventCreate      = (cuEventCreate_func)      hook_resolve_cuda_symbol("cuEventCreate");
    raw_cuEventDestroy      = (cuEventDestroy_func)     hook_resolve_cuda_symbol("cuEventDestroy");
    real_cuEventDestroy     = raw_cuEventDestroy;
    raw_cuEventRecord       = (cuEventRecord_func)      hook_resolve_cuda_symbol("cuEventRecord");
    real_cuEventRecord      = raw_cuEventRecord;
    raw_cuEventRecordWithFlags = (cuEventRecordWithFlags_func)
        hook_resolve_cuda_symbol("cuEventRecordWithFlags");
    real_cuEventRecordWithFlags = raw_cuEventRecordWithFlags;
    raw_cuEventSynchronize  = (cuEventSynchronize_func) hook_resolve_cuda_symbol("cuEventSynchronize");
    real_cuEventSynchronize = raw_cuEventSynchronize;
    raw_cuEventQuery        = (cuEventQuery_func)       hook_resolve_cuda_symbol("cuEventQuery");
    real_cuEventQuery       = raw_cuEventQuery;
    real_cuCtxGetCurrent    = (cuCtxGetCurrent_func)    hook_resolve_cuda_symbol("cuCtxGetCurrent");
    real_cuCtxSetCurrent    = (cuCtxSetCurrent_func)    hook_resolve_cuda_symbol("cuCtxSetCurrent");
    raw_cuCtxSynchronize    = (cuCtxSynchronize_func)   hook_resolve_cuda_symbol("cuCtxSynchronize");
    real_cuCtxSynchronize   = raw_cuCtxSynchronize;
    raw_cuCtxDestroy        = (cuCtxDestroy_func) hook_resolve_cuda_symbol("cuCtxDestroy_v2");
    if (!raw_cuCtxDestroy)
        raw_cuCtxDestroy    = (cuCtxDestroy_func) hook_resolve_cuda_symbol("cuCtxDestroy");
    real_cuCtxDestroy       = raw_cuCtxDestroy;
    raw_cuStreamDestroy     = (cuStreamDestroy_func) hook_resolve_cuda_symbol("cuStreamDestroy_v2");
    if (!raw_cuStreamDestroy)
        raw_cuStreamDestroy = (cuStreamDestroy_func) hook_resolve_cuda_symbol("cuStreamDestroy");
    real_cuStreamDestroy    = raw_cuStreamDestroy;
    real_cuLaunchHostFunc   = (cuLaunchHostFunc_func)   hook_resolve_cuda_symbol("cuLaunchHostFunc");
    real_cuMemcpy2D         = (cuMemcpy2D_func)         hook_resolve_cuda_symbol("cuMemcpy2D_v2");
    real_cuMemcpy2DAsync    = (cuMemcpy2DAsync_func)    hook_resolve_cuda_symbol("cuMemcpy2DAsync_v2");
    real_cuMemcpy3D         = (cuMemcpy3D_func)         hook_resolve_cuda_symbol("cuMemcpy3D_v2");
    real_cuMemcpy3DAsync    = (cuMemcpy3DAsync_func)    hook_resolve_cuda_symbol("cuMemcpy3DAsync_v2");
    real_cuStreamIsCapturing = (cuStreamIsCapturing_func)
        hook_resolve_cuda_symbol("cuStreamIsCapturing");

    // ── 2. 必要符号检查 ──────────────────────────────────────
    int has_sync  = (real_cuMemcpyHtoD_v2 || real_cuMemcpyHtoD_v2_ptds) &&
                    (real_cuMemcpyDtoH_v2 || real_cuMemcpyDtoH_v2_ptds);
    int has_async = (real_cuMemcpyHtoDAsync_v2 || real_cuMemcpyHtoDAsync_v2_ptsz) &&
                    (real_cuMemcpyDtoHAsync_v2 || real_cuMemcpyDtoHAsync_v2_ptsz);
    if (!has_sync || !has_async || !real_cuStreamSynchronize ||
        !real_cuStreamQuery || !real_cuLaunchHostFunc ||
        !real_cuEventCreate || !real_cuEventRecord ||
        !real_cuEventSynchronize || !real_cuEventQuery) {
        LOG_E("missing critical CUDA symbols - copy hook disabled");
        return;
    }
    if (!real_cuMemHostAlloc || !real_cuMemFreeHost || !real_cuCtxGetCurrent) {
        LOG_E("pinned pool APIs missing - protected copies will fail closed");
    }

    LOG_D("real funcs resolved:");
    LOG_D("  HtoD_v2=%p  HtoD_v2_ptds=%p",
          (void*)real_cuMemcpyHtoD_v2, (void*)real_cuMemcpyHtoD_v2_ptds);
    LOG_D("  DtoH_v2=%p  DtoH_v2_ptds=%p",
          (void*)real_cuMemcpyDtoH_v2, (void*)real_cuMemcpyDtoH_v2_ptds);
    LOG_D("  HtoDAsync_v2=%p  HtoDAsync_v2_ptsz=%p",
          (void*)real_cuMemcpyHtoDAsync_v2, (void*)real_cuMemcpyHtoDAsync_v2_ptsz);
    LOG_D("  DtoHAsync_v2=%p  DtoHAsync_v2_ptsz=%p",
          (void*)real_cuMemcpyDtoHAsync_v2, (void*)real_cuMemcpyDtoHAsync_v2_ptsz);
    LOG_D("  cuMemcpy=%p  cuMemcpy_ptds=%p",
          (void*)real_cuMemcpy, (void*)real_cuMemcpy_ptds);
    LOG_D("  cuMemcpyAsync=%p  cuMemcpyAsync_ptsz=%p",
          (void*)real_cuMemcpyAsync, (void*)real_cuMemcpyAsync_ptsz);

    // ── 3. 注册到 dispatch ───────────────────────────────────
    // Resolve and register direct/captured CUDA Graph memcpy coverage before
    // the ordinary dispatch early return.
    hook_graph_copy_register();

    // Graph direct-UVA authentication completes asynchronously in host nodes.
    // Its error therefore has to cross the same stream/event/context
    // observation boundaries even when ordinary copy encryption is disabled.
    #define REG_IF(name, real_var, hook_fn) \
        do { if (real_var) hook_register_symbol(name, (void**)&(real_var), (void*)(hook_fn)); } while (0)
    if (hook_graph_lifecycle_enabled()) {
        hook_register_symbol_ptsz(
            "cuStreamSynchronize", "cuStreamSynchronize_ptsz",
            (void**)&real_cuStreamSynchronize,
            (void*)HOOK_cuStreamSynchronize,
            (void**)&real_cuStreamSynchronize_ptsz,
            (void*)HOOK_cuStreamSynchronize_ptsz);
        hook_register_symbol_ptsz(
            "cuStreamQuery", "cuStreamQuery_ptsz",
            (void**)&real_cuStreamQuery, (void*)HOOK_cuStreamQuery,
            (void**)&real_cuStreamQuery_ptsz, (void*)HOOK_cuStreamQuery_ptsz);
        REG_IF("cuCtxSynchronize", real_cuCtxSynchronize,
               HOOK_cuCtxSynchronize);
        hook_register_symbol_ptsz(
            "cuEventRecord", "cuEventRecord_ptsz",
            (void**)&real_cuEventRecord, (void*)HOOK_cuEventRecord,
            (void**)&real_cuEventRecord_ptsz,
            (void*)HOOK_cuEventRecord_ptsz);
        if (real_cuEventRecordWithFlags)
            hook_register_symbol_ptsz(
                "cuEventRecordWithFlags", "cuEventRecordWithFlags_ptsz",
                (void**)&real_cuEventRecordWithFlags,
                (void*)HOOK_cuEventRecordWithFlags,
                (void**)&real_cuEventRecordWithFlags_ptsz,
                (void*)HOOK_cuEventRecordWithFlags_ptsz);
        REG_IF("cuEventSynchronize", real_cuEventSynchronize,
               HOOK_cuEventSynchronize);
        REG_IF("cuEventQuery", real_cuEventQuery, HOOK_cuEventQuery);
        REG_IF("cuEventDestroy", real_cuEventDestroy, HOOK_cuEventDestroy);
        REG_IF("cuEventDestroy_v2", real_cuEventDestroy, HOOK_cuEventDestroy);
        REG_IF("cuStreamDestroy", real_cuStreamDestroy, HOOK_cuStreamDestroy);
        REG_IF("cuStreamDestroy_v2", real_cuStreamDestroy, HOOK_cuStreamDestroy);
        REG_IF("cuCtxDestroy", real_cuCtxDestroy, HOOK_cuCtxDestroy);
        REG_IF("cuCtxDestroy_v2", real_cuCtxDestroy, HOOK_cuCtxDestroy);
    }

    if (!g_hook_cfg.enable_copy) {
        LOG_I("HOOK_ENABLE_COPY=0 — dispatch registry not populated");
        return;
    }

    // PTDS/PTSZ 当前只观察后透传，不做加解密；用于确认真实框架是否使用这些入口。
    hook_register_symbol_ptsz("cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2_ptds",
                              (void**)&real_cuMemcpyHtoD_v2, (void*)HOOK_cuMemcpyHtoD_v2,
                              (void**)&real_cuMemcpyHtoD_v2_ptds, (void*)HOOK_cuMemcpyHtoD_v2_ptds);
    hook_register_symbol_ptsz("cuMemcpyHtoD", "cuMemcpyHtoD_ptds",
                              (void**)&real_cuMemcpyHtoD_v2, (void*)HOOK_cuMemcpyHtoD_v2,
                              (void**)&real_cuMemcpyHtoD_v2_ptds, (void*)HOOK_cuMemcpyHtoD_v2_ptds);

    // DtoH sync
    hook_register_symbol_ptsz("cuMemcpyDtoH_v2", "cuMemcpyDtoH_v2_ptds",
                              (void**)&real_cuMemcpyDtoH_v2, (void*)HOOK_cuMemcpyDtoH_v2,
                              (void**)&real_cuMemcpyDtoH_v2_ptds, (void*)HOOK_cuMemcpyDtoH_v2_ptds);
    hook_register_symbol_ptsz("cuMemcpyDtoH", "cuMemcpyDtoH_ptds",
                              (void**)&real_cuMemcpyDtoH_v2, (void*)HOOK_cuMemcpyDtoH_v2,
                              (void**)&real_cuMemcpyDtoH_v2_ptds, (void*)HOOK_cuMemcpyDtoH_v2_ptds);

    // HtoD async
    hook_register_symbol_ptsz("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync_v2_ptsz",
                              (void**)&real_cuMemcpyHtoDAsync_v2, (void*)HOOK_cuMemcpyHtoDAsync_v2,
                              (void**)&real_cuMemcpyHtoDAsync_v2_ptsz, (void*)HOOK_cuMemcpyHtoDAsync_v2_ptsz);
    hook_register_symbol_ptsz("cuMemcpyHtoDAsync", "cuMemcpyHtoDAsync_ptsz",
                              (void**)&real_cuMemcpyHtoDAsync_v2, (void*)HOOK_cuMemcpyHtoDAsync_v2,
                              (void**)&real_cuMemcpyHtoDAsync_v2_ptsz, (void*)HOOK_cuMemcpyHtoDAsync_v2_ptsz);

    // DtoH async
    hook_register_symbol_ptsz("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync_v2_ptsz",
                              (void**)&real_cuMemcpyDtoHAsync_v2, (void*)HOOK_cuMemcpyDtoHAsync_v2,
                              (void**)&real_cuMemcpyDtoHAsync_v2_ptsz, (void*)HOOK_cuMemcpyDtoHAsync_v2_ptsz);
    hook_register_symbol_ptsz("cuMemcpyDtoHAsync", "cuMemcpyDtoHAsync_ptsz",
                              (void**)&real_cuMemcpyDtoHAsync_v2, (void*)HOOK_cuMemcpyDtoHAsync_v2,
                              (void**)&real_cuMemcpyDtoHAsync_v2_ptsz, (void*)HOOK_cuMemcpyDtoHAsync_v2_ptsz);

    // 通用
    if (real_cuMemcpy)
        hook_register_symbol_ptsz("cuMemcpy", "cuMemcpy_ptds",
                                  (void**)&real_cuMemcpy, (void*)HOOK_cuMemcpy,
                                  (void**)&real_cuMemcpy_ptds, (void*)HOOK_cuMemcpy_ptds);
    if (real_cuMemcpyAsync)
        hook_register_symbol_ptsz("cuMemcpyAsync", "cuMemcpyAsync_ptsz",
                                  (void**)&real_cuMemcpyAsync, (void*)HOOK_cuMemcpyAsync,
                                  (void**)&real_cuMemcpyAsync_ptsz, (void*)HOOK_cuMemcpyAsync_ptsz);

    hook_register_symbol_ptsz("cuMemcpy2D_v2", "cuMemcpy2D_v2_ptds",
                              (void**)&real_cuMemcpy2D, (void*)HOOK_cuMemcpy2D,
                              (void**)&real_cuMemcpy2D_ptds,
                              (void*)HOOK_cuMemcpy2D_ptds);
    hook_register_symbol_ptsz("cuMemcpy2DUnaligned",
                              "cuMemcpy2DUnaligned_ptds",
                              (void**)&real_cuMemcpy2D,
                              (void*)HOOK_cuMemcpy2D,
                              (void**)&real_cuMemcpy2D_ptds,
                              (void*)HOOK_cuMemcpy2D_ptds);
    hook_register_symbol_ptsz("cuMemcpy2DAsync_v2", "cuMemcpy2DAsync_v2_ptsz",
                              (void**)&real_cuMemcpy2DAsync,
                              (void*)HOOK_cuMemcpy2DAsync,
                              (void**)&real_cuMemcpy2DAsync_ptsz,
                              (void*)HOOK_cuMemcpy2DAsync_ptsz);
    hook_register_symbol_ptsz("cuMemcpy2DAsync", "cuMemcpy2DAsync_ptsz",
                              (void**)&real_cuMemcpy2DAsync,
                              (void*)HOOK_cuMemcpy2DAsync,
                              (void**)&real_cuMemcpy2DAsync_ptsz,
                              (void*)HOOK_cuMemcpy2DAsync_ptsz);
    hook_register_symbol_ptsz("cuMemcpy3D_v2", "cuMemcpy3D_v2_ptds",
                              (void**)&real_cuMemcpy3D, (void*)HOOK_cuMemcpy3D,
                              (void**)&real_cuMemcpy3D_ptds,
                              (void*)HOOK_cuMemcpy3D_ptds);
    hook_register_symbol_ptsz("cuMemcpy3D", "cuMemcpy3D_ptds",
                              (void**)&real_cuMemcpy3D,
                              (void*)HOOK_cuMemcpy3D,
                              (void**)&real_cuMemcpy3D_ptds,
                              (void*)HOOK_cuMemcpy3D_ptds);
    hook_register_symbol_ptsz("cuMemcpy3DAsync_v2", "cuMemcpy3DAsync_v2_ptsz",
                              (void**)&real_cuMemcpy3DAsync,
                              (void*)HOOK_cuMemcpy3DAsync,
                              (void**)&real_cuMemcpy3DAsync_ptsz,
                              (void*)HOOK_cuMemcpy3DAsync_ptsz);
    hook_register_symbol_ptsz("cuMemcpy3DAsync", "cuMemcpy3DAsync_ptsz",
                              (void**)&real_cuMemcpy3DAsync,
                              (void*)HOOK_cuMemcpy3DAsync,
                              (void**)&real_cuMemcpy3DAsync_ptsz,
                              (void*)HOOK_cuMemcpy3DAsync_ptsz);

    #undef REG_IF

    int protected_now = !g_hook_cfg.passthrough && g_hook_cfg.enable_copy &&
                        g_hook_cfg.encrypt_copy && g_hook_cfg.copy_fail_closed &&
                        has_sync && has_async && real_cuStreamSynchronize &&
                        real_cuStreamQuery && real_cuLaunchHostFunc &&
                        real_cuEventRecord && real_cuEventQuery;
    LOG_W("[COPY-PROTECTION-STATUS] linear HtoD/DtoH base+PTDS/PTSZ=%s "
          "2D/3D host<->linear-device=contiguous-coalesced/row-fallback "
          "host<->array=fail-closed "
          "fail_closed=%d",
          protected_now ? "PROTECTED" : "NOT-PROTECTED",
          g_hook_cfg.copy_fail_closed);
    LOG_I("copy hook registered");
}
