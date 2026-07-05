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

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
typedef CUresult (*cuPointerGetAttribute_func)(void*, int, CUdeviceptr);
typedef CUresult (*cuMemHostAlloc_func)(void**, size_t, unsigned int);
typedef CUresult (*cuMemFreeHost_func)(void*);
typedef CUresult (*cuEventCreate_func)(CUevent*, unsigned int);
typedef CUresult (*cuEventDestroy_func)(CUevent);
typedef CUresult (*cuEventRecord_func)(CUevent, CUstream);
typedef CUresult (*cuEventSynchronize_func)(CUevent);
typedef CUresult (*cuEventQuery_func)(CUevent);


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
static cuPointerGetAttribute_func real_cuPointerGetAttribute = NULL;
static cuMemHostAlloc_func        real_cuMemHostAlloc        = NULL;
static cuMemFreeHost_func         real_cuMemFreeHost         = NULL;
static cuEventCreate_func         real_cuEventCreate         = NULL;
static cuEventDestroy_func        real_cuEventDestroy        = NULL;
static cuEventRecord_func         real_cuEventRecord         = NULL;
static cuEventSynchronize_func    real_cuEventSynchronize    = NULL;
static cuEventQuery_func          real_cuEventQuery          = NULL;


// =============================================================================
// Pinned ring buffer (TLS, 每线程 4 个 slot)
// =============================================================================
#define PIN_RING_SIZE 4

typedef struct {
    void*    buf;
    size_t   cap;
    CUevent  done;
    int      in_use;
    uint8_t  tag[16];
    uint8_t  nonce[12];
} pin_slot_t;

static __thread pin_slot_t tl_ring[PIN_RING_SIZE];
static __thread int        tl_ring_idx    = 0;
static __thread int        tl_ring_inited = 0;

static void init_ring(void)
{
    if (tl_ring_inited) return;
    for (int i = 0; i < PIN_RING_SIZE; ++i) {
        tl_ring[i].buf    = NULL;
        tl_ring[i].cap    = 0;
        tl_ring[i].done   = NULL;
        tl_ring[i].in_use = 0;
        if (real_cuEventCreate) {
            real_cuEventCreate(&tl_ring[i].done, 0);
        }
    }
    tl_ring_inited = 1;
    LOG_I("pinned ring inited (%d slots)", PIN_RING_SIZE);
}

static pin_slot_t* acquire_slot(size_t n)
{
    init_ring();
    pin_slot_t* s = &tl_ring[tl_ring_idx];
    tl_ring_idx = (tl_ring_idx + 1) % PIN_RING_SIZE;

    if (s->in_use && s->done && real_cuEventSynchronize) {
        real_cuEventSynchronize(s->done);
    }

    if (s->cap < n) {
        if (s->buf) {
            real_cuMemFreeHost(s->buf);
            s->buf = NULL;
            s->cap = 0;
        }
        size_t alloc_size = ((n + (2u<<20) - 1) / (2u<<20)) * (2u<<20);
        CUresult r = real_cuMemHostAlloc(&s->buf, alloc_size, 0);
        if (r != 0) {
            LOG_E("cuMemHostAlloc failed rc=%d size=%zu", r, alloc_size);
            s->buf = NULL;
            s->cap = 0;
            return NULL;
        }
        s->cap = alloc_size;
    }
    return s;
}


// =============================================================================
// Nonce 前缀 (COPY 模块专用)
// =============================================================================
static const uint8_t NONCE_PREFIX[8] = {
    'C','O','P','Y','N','O','N','C'
};


// =============================================================================
// 方向检测 (1=HtoD, 2=DtoH, 3=DtoD, 4=HtoH, 0=未知)
// =============================================================================
static int detect_direction(CUdeviceptr dst, CUdeviceptr src,
                             unsigned int* p_dt, unsigned int* p_st)
{
    unsigned int dt = 0, st = 0;
    if (real_cuPointerGetAttribute) {
        real_cuPointerGetAttribute(&dt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, dst);
        real_cuPointerGetAttribute(&st, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, src);
    }
    if (p_dt) *p_dt = dt;
    if (p_st) *p_st = st;
    if (st == CU_MEMORYTYPE_HOST   && dt == CU_MEMORYTYPE_DEVICE) return 1;
    if (st == CU_MEMORYTYPE_DEVICE && dt == CU_MEMORYTYPE_HOST)   return 2;
    if (st == CU_MEMORYTYPE_DEVICE && dt == CU_MEMORYTYPE_DEVICE) return 3;
    if (st == CU_MEMORYTYPE_HOST   && dt == CU_MEMORYTYPE_HOST)   return 4;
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
CUresult HOOK_cuMemcpy                 (CUdeviceptr, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpy_ptds            (CUdeviceptr, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpyAsync            (CUdeviceptr, CUdeviceptr, size_t, CUstream);
CUresult HOOK_cuMemcpyAsync_ptsz       (CUdeviceptr, CUdeviceptr, size_t, CUstream);


// =============================================================================
// IMPL: HtoD 同步 (共享 body, 通过 real_fn 参数化)
// =============================================================================
static CUresult impl_HtoD_v2(CUdeviceptr dst, const void* src, size_t n,
                              cuMemcpyHtoD_v2_func real_fn)
{
    if (!real_fn) return (CUresult)-1;

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n);

    __atomic_fetch_add(&g_hook_stats.copy_htod_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_htod_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        return real_fn(dst, src, n);
    }

    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("HtoD_v2 FIRST CALL n=%zu real=%p", n, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    const uint8_t* key = hook_get_key();

    void* tmp = malloc(n);
    if (!tmp) {
        LOG_W("HtoD malloc failed n=%zu - fallback to direct copy", n);
        CUresult r = real_fn(dst, src, n);
        g_in_hook = 0;
        return r;
    }

    memcpy(tmp, src, n);
    uint8_t tag[16];
    hook_cpu_aes_gcm_encrypt((uint8_t*)tmp, (uint64_t)n, key, nonce, tag);

    CUresult r = real_fn(dst, tmp, n);
    if (log_this) LOG_D("HtoD memcpy rc=%d", r);
    if (r != 0) { free(tmp); g_in_hook = 0; return r; }

    uint8_t ok = 0;
    int dec_rc = hook_gpu_gcm_decrypt_stream((void*)dst, (uint64_t)n,
                                              nonce, tag, &ok, NULL, NULL, 0);
    if (dec_rc == 0 && real_cuStreamSynchronize) {
        real_cuStreamSynchronize(NULL);
    }
    if (log_this) LOG_D("HtoD gcm_decrypt rc=%d tag_ok=%u", dec_rc, ok);
    if (dec_rc == 0 && ok != 1u) {
        LOG_W("HtoD GCM tag mismatch n=%zu", n);
    }
    free(tmp);

    g_in_hook = 0;
    return 0;
}

CUresult HOOK_cuMemcpyHtoD_v2     (CUdeviceptr d, const void* s, size_t n) { return impl_HtoD_v2(d, s, n, real_cuMemcpyHtoD_v2); }
CUresult HOOK_cuMemcpyHtoD_v2_ptds(CUdeviceptr d, const void* s, size_t n) { return impl_HtoD_v2(d, s, n, real_cuMemcpyHtoD_v2_ptds); }


// =============================================================================
// IMPL: HtoD 异步 (pinned ring buffer 优化)
// =============================================================================
static CUresult impl_HtoDAsync_v2(CUdeviceptr dst, const void* src, size_t n,
                                   CUstream stream,
                                   cuMemcpyHtoDAsync_v2_func real_fn)
{
    if (!real_fn) return (CUresult)-1;

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n, stream);

    __atomic_fetch_add(&g_hook_stats.copy_htod_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_htod_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        return real_fn(dst, src, n, stream);
    }

    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("HtoDAsync FIRST n=%zu stream=%p real=%p",
                       n, stream, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    const uint8_t* key = hook_get_key();

    pin_slot_t* slot = NULL;
    if (real_cuMemHostAlloc && real_cuEventCreate) {
        slot = acquire_slot(n);
    }

    if (!slot) {
        if (log_this) LOG_D("HtoDAsync FALLBACK to malloc");
        void* tmp = malloc(n);
        if (!tmp) {
            CUresult r = real_fn(dst, src, n, stream);
            g_in_hook = 0;
            return r;
        }
        memcpy(tmp, src, n);
        uint8_t fb_tag[16];
        hook_cpu_aes_gcm_encrypt((uint8_t*)tmp, (uint64_t)n, key, nonce, fb_tag);
        CUresult r = real_fn(dst, tmp, n, stream);
        if (r == 0) real_cuStreamSynchronize(stream);
        free(tmp);
        if (r == 0) {
            uint8_t ok = 0;
            hook_gpu_gcm_decrypt_stream((void*)dst, (uint64_t)n,
                                         nonce, fb_tag, &ok, stream, NULL, 0);
            real_cuStreamSynchronize(stream);
            if (ok != 1u) LOG_W("HtoDAsync(fallback) GCM tag mismatch n=%zu", n);
        }
        g_in_hook = 0;
        return r;
    }

    memcpy(slot->buf, src, n);
    memcpy(slot->nonce, nonce, 12);
    hook_cpu_aes_gcm_encrypt((uint8_t*)slot->buf, (uint64_t)n,
                              key, slot->nonce, slot->tag);

    CUresult r = real_fn(dst, slot->buf, n, stream);
    if (log_this) LOG_D("HtoDAsync(pinned) memcpy rc=%d", r);
    if (r != 0) { g_in_hook = 0; return r; }

    int dec_rc = hook_gpu_gcm_decrypt_stream((void*)dst, (uint64_t)n,
                                              slot->nonce, slot->tag, NULL, stream, NULL, 0);
    if (log_this) LOG_D("HtoDAsync(pinned) gcm_decrypt launch rc=%d", dec_rc);

    if (slot->done && real_cuEventRecord) {
        real_cuEventRecord(slot->done, stream);
        slot->in_use = 1;
    }

    g_in_hook = 0;
    return r;
}

CUresult HOOK_cuMemcpyHtoDAsync_v2     (CUdeviceptr d, const void* s, size_t n, CUstream st) { return impl_HtoDAsync_v2(d, s, n, st, real_cuMemcpyHtoDAsync_v2); }
CUresult HOOK_cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr d, const void* s, size_t n, CUstream st) { return impl_HtoDAsync_v2(d, s, n, st, real_cuMemcpyHtoDAsync_v2_ptsz); }


// =============================================================================
// IMPL: DtoH 同步
// =============================================================================
static CUresult impl_DtoH_v2(void* dst, CUdeviceptr src, size_t n,
                              cuMemcpyDtoH_v2_func real_fn)
{
    if (!real_fn) return (CUresult)-1;

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n);

    __atomic_fetch_add(&g_hook_stats.copy_dtoh_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_dtoh_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        return real_fn(dst, src, n);
    }

    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("DtoH_v2 FIRST CALL n=%zu real=%p", n, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    const uint8_t* key = hook_get_key();

    void* d_staging = hook_gpu_staging_dup((const void*)src, (uint64_t)n, NULL);
    if (!d_staging) {
        LOG_W("DtoH staging_dup failed - fallback");
        CUresult r = real_fn(dst, src, n);
        g_in_hook = 0;
        return r;
    }

    uint8_t tag[16] = {0};
    int enc_rc = hook_gpu_gcm_encrypt_stream(d_staging, (uint64_t)n,
                                              nonce, tag, NULL);
    if (log_this) LOG_D("DtoH gcm_encrypt rc=%d", enc_rc);
    if (enc_rc != 0) {
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return (CUresult)-1;
    }

    CUresult r = real_fn(dst, (CUdeviceptr)d_staging, n);
    if (r != 0) {
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return r;
    }

    int ok = hook_cpu_aes_gcm_decrypt((uint8_t*)dst, (uint64_t)n, key, nonce, tag);
    if (ok != 1) {
        LOG_W("DtoH GCM tag mismatch n=%zu", n);
    }
    hook_gpu_staging_free(d_staging);

    g_in_hook = 0;
    return 0;
}

CUresult HOOK_cuMemcpyDtoH_v2     (void* d, CUdeviceptr s, size_t n) { return impl_DtoH_v2(d, s, n, real_cuMemcpyDtoH_v2); }
CUresult HOOK_cuMemcpyDtoH_v2_ptds(void* d, CUdeviceptr s, size_t n) { return impl_DtoH_v2(d, s, n, real_cuMemcpyDtoH_v2_ptds); }


// =============================================================================
// IMPL: DtoH 异步
// =============================================================================
static CUresult impl_DtoHAsync_v2(void* dst, CUdeviceptr src, size_t n,
                                   CUstream stream,
                                   cuMemcpyDtoHAsync_v2_func real_fn)
{
    if (!real_fn) return (CUresult)-1;

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_copy || g_in_hook)
        return real_fn(dst, src, n, stream);

    __atomic_fetch_add(&g_hook_stats.copy_dtoh_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_hook_stats.copy_dtoh_bytes, (uint64_t)n, __ATOMIC_RELAXED);

    if (!g_hook_cfg.encrypt_copy) {
        __atomic_fetch_add(&g_hook_stats.copy_passthrough_count, 1, __ATOMIC_RELAXED);
        return real_fn(dst, src, n, stream);
    }

    g_in_hook = 1;
    static int first = 1;
    int log_this = first;
    if (first) { LOG_I("DtoHAsync FIRST n=%zu stream=%p real=%p",
                       n, stream, (void*)real_fn); first = 0; }

    uint8_t nonce[12];
    hook_derive_nonce(nonce, NONCE_PREFIX);
    hook_cuda_init();   /* CUKEX: 确保原语已跑, key 就位 (幂等, 只跑一次) */
    const uint8_t* key = hook_get_key();

    void* d_staging = hook_gpu_staging_dup((const void*)src, (uint64_t)n, stream);
    if (!d_staging) {
        CUresult r = real_fn(dst, src, n, stream);
        if (r == 0) real_cuStreamSynchronize(stream);
        g_in_hook = 0;
        return r;
    }

    uint8_t tag[16] = {0};
    int enc_rc = hook_gpu_gcm_encrypt_stream(d_staging, (uint64_t)n,
                                              nonce, tag, stream);
    if (log_this) LOG_D("DtoHAsync gcm_encrypt rc=%d", enc_rc);
    if (enc_rc != 0) {
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return (CUresult)-1;
    }

    CUresult r = real_fn(dst, (CUdeviceptr)d_staging, n, stream);
    if (r != 0) {
        hook_gpu_staging_free(d_staging);
        g_in_hook = 0;
        return r;
    }

    real_cuStreamSynchronize(stream);

    int ok = hook_cpu_aes_gcm_decrypt((uint8_t*)dst, (uint64_t)n, key, nonce, tag);
    if (ok != 1) {
        LOG_W("DtoHAsync GCM tag mismatch n=%zu", n);
    }
    hook_gpu_staging_free(d_staging);

    g_in_hook = 0;
    return r;
}

CUresult HOOK_cuMemcpyDtoHAsync_v2     (void* d, CUdeviceptr s, size_t n, CUstream st) { return impl_DtoHAsync_v2(d, s, n, st, real_cuMemcpyDtoHAsync_v2); }
CUresult HOOK_cuMemcpyDtoHAsync_v2_ptsz(void* d, CUdeviceptr s, size_t n, CUstream st) { return impl_DtoHAsync_v2(d, s, n, st, real_cuMemcpyDtoHAsync_v2_ptsz); }


// =============================================================================
// IMPL: 通用 cuMemcpy / cuMemcpyAsync (动态检测方向再分发)
//
// 注意: 这里转发到对应方向的 _v2 hook 时, 我们用的是 *非 _ptds* 版本。
// 因为 cuMemcpy / cuMemcpyAsync 自己的 _ptds/_ptsz 区分意义不大 (这俩很少
// 被 cudart 直接用; cudart 用的是 cuMemcpyHtoD_v2_ptds 那种具体方向版本)。
// 如果未来发现 cudart 真的会调 cuMemcpy_ptds + NULL stream, 再做精细化路由。
// =============================================================================
static CUresult impl_Memcpy_dispatch(CUdeviceptr dst, CUdeviceptr src, size_t n,
                                      cuMemcpy_func real_fn)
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

    if (dir == 1) return HOOK_cuMemcpyHtoD_v2(dst, (const void*)src, n);
    if (dir == 2) return HOOK_cuMemcpyDtoH_v2((void*)dst, src, n);
    return real_fn(dst, src, n);
}

static CUresult impl_MemcpyAsync_dispatch(CUdeviceptr dst, CUdeviceptr src,
                                           size_t n, CUstream stream,
                                           cuMemcpyAsync_func real_fn)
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

    if (dir == 1) return HOOK_cuMemcpyHtoDAsync_v2(dst, (const void*)src, n, stream);
    if (dir == 2) return HOOK_cuMemcpyDtoHAsync_v2((void*)dst, src, n, stream);
    return real_fn(dst, src, n, stream);
}

CUresult HOOK_cuMemcpy         (CUdeviceptr d, CUdeviceptr s, size_t n)             { return impl_Memcpy_dispatch     (d, s, n, real_cuMemcpy); }
CUresult HOOK_cuMemcpy_ptds    (CUdeviceptr d, CUdeviceptr s, size_t n)             { return impl_Memcpy_dispatch     (d, s, n, real_cuMemcpy_ptds); }
CUresult HOOK_cuMemcpyAsync    (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st){ return impl_MemcpyAsync_dispatch(d, s, n, st, real_cuMemcpyAsync); }
CUresult HOOK_cuMemcpyAsync_ptsz(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st){ return impl_MemcpyAsync_dispatch(d, s, n, st, real_cuMemcpyAsync_ptsz); }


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


// =============================================================================
// 模块注册入口
// =============================================================================
void hook_copy_register(void)
{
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

    real_cuStreamSynchronize = (cuStreamSynchronize_func) hook_resolve_cuda_symbol("cuStreamSynchronize");

    real_cuPointerGetAttribute = (cuPointerGetAttribute_func)
        hook_resolve_cuda_symbol("cuPointerGetAttribute_v2");
    if (!real_cuPointerGetAttribute)
        real_cuPointerGetAttribute = (cuPointerGetAttribute_func)
            hook_resolve_cuda_symbol("cuPointerGetAttribute");

    real_cuMemHostAlloc     = (cuMemHostAlloc_func)     hook_resolve_cuda_symbol("cuMemHostAlloc");
    real_cuMemFreeHost      = (cuMemFreeHost_func)      hook_resolve_cuda_symbol("cuMemFreeHost");
    real_cuEventCreate      = (cuEventCreate_func)      hook_resolve_cuda_symbol("cuEventCreate");
    real_cuEventDestroy     = (cuEventDestroy_func)     hook_resolve_cuda_symbol("cuEventDestroy");
    real_cuEventRecord      = (cuEventRecord_func)      hook_resolve_cuda_symbol("cuEventRecord");
    real_cuEventSynchronize = (cuEventSynchronize_func) hook_resolve_cuda_symbol("cuEventSynchronize");
    real_cuEventQuery       = (cuEventQuery_func)       hook_resolve_cuda_symbol("cuEventQuery");

    // ── 2. 必要符号检查 ──────────────────────────────────────
    int has_sync  = (real_cuMemcpyHtoD_v2 || real_cuMemcpyHtoD_v2_ptds) &&
                    (real_cuMemcpyDtoH_v2 || real_cuMemcpyDtoH_v2_ptds);
    int has_async = (real_cuMemcpyHtoDAsync_v2 || real_cuMemcpyHtoDAsync_v2_ptsz) &&
                    (real_cuMemcpyDtoHAsync_v2 || real_cuMemcpyDtoHAsync_v2_ptsz);
    if (!has_sync || !has_async || !real_cuStreamSynchronize) {
        LOG_E("missing critical CUDA symbols - copy hook disabled");
        return;
    }
    if (!real_cuMemHostAlloc || !real_cuMemFreeHost || !real_cuEventCreate ||
        !real_cuEventRecord || !real_cuEventSynchronize) {
        LOG_W("pinned pool / event APIs missing - will fallback to malloc");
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
    if (!g_hook_cfg.enable_copy) {
        LOG_I("HOOK_ENABLE_COPY=0 — dispatch registry not populated");
        return;
    }

    // 工具宏: 只在 real 解析到时才注册 (有些老驱动没有 _ptds 变体)
    #define REG_IF(name, real_var, hook_fn) \
        do { if (real_var) hook_register_symbol(name, (void**)&(real_var), (void*)(hook_fn)); } while (0)

    // HtoD sync (匹配 OLD: 只注册 _v2 和无后缀, _ptds 不显式注册)
    REG_IF("cuMemcpyHtoD_v2",      real_cuMemcpyHtoD_v2,      HOOK_cuMemcpyHtoD_v2);
    // REG_IF("cuMemcpyHtoD_v2_ptds", real_cuMemcpyHtoD_v2_ptds, HOOK_cuMemcpyHtoD_v2_ptds);   // EXPERIMENTAL: disabled
    REG_IF("cuMemcpyHtoD",         real_cuMemcpyHtoD_v2,      HOOK_cuMemcpyHtoD_v2);

    // DtoH sync
    REG_IF("cuMemcpyDtoH_v2",      real_cuMemcpyDtoH_v2,      HOOK_cuMemcpyDtoH_v2);
    // REG_IF("cuMemcpyDtoH_v2_ptds", real_cuMemcpyDtoH_v2_ptds, HOOK_cuMemcpyDtoH_v2_ptds);   // EXPERIMENTAL: disabled
    REG_IF("cuMemcpyDtoH",         real_cuMemcpyDtoH_v2,      HOOK_cuMemcpyDtoH_v2);

    // HtoD async
    REG_IF("cuMemcpyHtoDAsync_v2",      real_cuMemcpyHtoDAsync_v2,      HOOK_cuMemcpyHtoDAsync_v2);
    // REG_IF("cuMemcpyHtoDAsync_v2_ptsz", real_cuMemcpyHtoDAsync_v2_ptsz, HOOK_cuMemcpyHtoDAsync_v2_ptsz);   // EXPERIMENTAL: disabled
    REG_IF("cuMemcpyHtoDAsync",         real_cuMemcpyHtoDAsync_v2,      HOOK_cuMemcpyHtoDAsync_v2);

    // DtoH async
    REG_IF("cuMemcpyDtoHAsync_v2",      real_cuMemcpyDtoHAsync_v2,      HOOK_cuMemcpyDtoHAsync_v2);
    // REG_IF("cuMemcpyDtoHAsync_v2_ptsz", real_cuMemcpyDtoHAsync_v2_ptsz, HOOK_cuMemcpyDtoHAsync_v2_ptsz);   // EXPERIMENTAL: disabled
    REG_IF("cuMemcpyDtoHAsync",         real_cuMemcpyDtoHAsync_v2,      HOOK_cuMemcpyDtoHAsync_v2);

    // 通用
    REG_IF("cuMemcpy",          real_cuMemcpy,           HOOK_cuMemcpy);
    // REG_IF("cuMemcpy_ptds",     real_cuMemcpy_ptds,      HOOK_cuMemcpy_ptds);                              // EXPERIMENTAL: disabled
    REG_IF("cuMemcpyAsync",     real_cuMemcpyAsync,      HOOK_cuMemcpyAsync);
    // REG_IF("cuMemcpyAsync_ptsz", real_cuMemcpyAsync_ptsz, HOOK_cuMemcpyAsync_ptsz);                        // EXPERIMENTAL: disabled

    #undef REG_IF

    LOG_I("copy hook registered");
}