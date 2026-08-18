// =============================================================================
// hook_uva.c — UVA / UM / VMM / Peer 路径观测 (dry-run)
//
// 拦截应用层可能绕开 cuMemcpy* 的 CPU↔GPU 数据传输 API. 只 passthrough +
// 计数 + 首次 LOG_W, 不加密不改行为. 用于量出漏洞面.
//
// 与 hook_copy 的关系:
//   hook_copy 内部也 dlsym 了 cuMemHostAlloc 做 pinned ring buffer, 但它是
//   通过自己私有的 real_cuMemHostAlloc 函数指针直接调 real 函数, 不经过 shim
//   (shim 只被 LD_PRELOAD 命中的外部调用触发). 所以本模块**不会**把 hook_copy
//   内部的 cuMemHostAlloc 记为一次 leak — 语义正确, 只量应用层调用.
// =============================================================================

#include "hook_common.h"
#include "hook_dispatch.h"
#include "hook_uva.h"
#include "hook_uva_observe.h"
#include "hook_uva_page.h"

#include <dlfcn.h>
#include <execinfo.h>       // backtrace / backtrace_symbols_fd
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>          // STDERR_FILENO

#define LOG_MODULE     "UVA"
#define LOG_MODULE_BIT LOG_MODULE_COMMON   // 第一版复用 COMMON bit, 想细化再加 enum

#ifndef CU_POINTER_ATTRIBUTE_DEVICE_POINTER
#define CU_POINTER_ATTRIBUTE_DEVICE_POINTER 3
#endif


// =============================================================================
// C2.2: 外部 helper 声明 (来自 hook_kernels.cu / hook_common)
//   - hook_get_key         → AES-128 主密钥 (CUKEX 派生)
//   - hook_derive_nonce    → 生成 12B unique nonce
//   - hook_cpu_aes_gcm_*   → CPU AES-GCM in-place (来自 hook_common.h, 已 include)
//   - hook_gpu_gcm_*_stream → GPU 端 in-place encrypt/decrypt (在 stream 上排队)
// =============================================================================
extern void hook_cuda_init(void);   // 幂等触发 CUKEX 握手 + 派生密钥
extern const uint8_t* hook_get_key(void);
extern int  hook_gpu_gcm_encrypt_stream(void* d_ptr, uint64_t data_len,
                                         const uint8_t* h_nonce,
                                         uint8_t* host_tag_out, void* stream);
extern int  hook_gpu_gcm_decrypt_stream(void* d_ptr, uint64_t data_len,
                                         const uint8_t* h_nonce,
                                         const uint8_t* h_tag_expected,
                                         uint8_t* host_ok_out, void* stream,
                                         const uint32_t* h_patched_offsets,
                                         uint32_t num_patched);


// =============================================================================
// CUDA driver function pointer 类型
// =============================================================================
typedef CUresult (*cuMemAllocManaged_func)             (CUdeviceptr*, size_t, unsigned int);
typedef CUresult (*cuMemHostAlloc_func)                (void**, size_t, unsigned int);
typedef CUresult (*cuMemHostRegister_v2_func)          (void*, size_t, unsigned int);
typedef CUresult (*cuMemHostUnregister_func)           (void*);
typedef CUresult (*cuMemHostGetDevicePointer_v2_func)  (CUdeviceptr*, void*, unsigned int);
typedef CUresult (*cuMemPrefetchAsync_func)            (CUdeviceptr, size_t, int, CUstream);
typedef CUresult (*cuMemAdvise_func)                   (CUdeviceptr, size_t, unsigned int, int);
typedef CUresult (*cuMemAddressReserve_func)           (CUdeviceptr*, size_t, size_t,
                                                        CUdeviceptr, unsigned long long);
typedef CUresult (*cuMemAddressFree_func)              (CUdeviceptr, size_t);
typedef CUresult (*cuMemCreate_func)                   (unsigned long long*, size_t,
                                                        const void*, unsigned long long);
typedef CUresult (*cuMemMap_func)                      (CUdeviceptr, size_t, size_t,
                                                        unsigned long long, unsigned long long);
typedef CUresult (*cuMemSetAccess_func)                (CUdeviceptr, size_t, const void*, size_t);
typedef CUresult (*cuMemUnmap_func)                    (CUdeviceptr, size_t);
typedef CUresult (*cuMemRelease_func)                  (unsigned long long);
typedef CUresult (*cuMemcpyPeer_func)                  (CUdeviceptr, CUcontext,
                                                        CUdeviceptr, CUcontext, size_t);
typedef CUresult (*cuMemcpyPeerAsync_func)             (CUdeviceptr, CUcontext,
                                                        CUdeviceptr, CUcontext,
                                                        size_t, CUstream);
// ── C2.1: launch scanner 用 ──
typedef CUresult (*cuFuncGetParamInfo_func)            (void* /*CUfunction*/, size_t,
                                                        size_t*, size_t*);
typedef CUresult (*cuKernelGetParamInfo_func)          (void* /*CUkernel*/, size_t,
                                                        size_t*, size_t*);
typedef CUresult (*cuFuncGetName_func)                 (const char**, void* /*CUfunction*/);
typedef CUresult (*cuKernelGetName_func)               (const char**, void* /*CUkernel*/);
typedef CUresult (*cuPointerGetAttribute_func)         (void*, int, CUdeviceptr);
typedef CUresult (*cuPointerGetAttributes_func)        (unsigned int, int*, void**, CUdeviceptr);
// ── C2.2: Managed 加密流水线 ──
typedef CUresult (*cuMemFree_func)                     (CUdeviceptr);
typedef CUresult (*cuMemAlloc_func)                    (CUdeviceptr*, size_t);
typedef CUresult (*cuMemAllocAsync_func)               (CUdeviceptr*, size_t, CUstream);
typedef CUresult (*cuMemAllocFromPoolAsync_func)       (CUdeviceptr*, size_t, void*, CUstream);
typedef CUresult (*cuMemFreeAsync_func)                (CUdeviceptr, CUstream);
typedef CUresult (*cuStreamSynchronize_func)           (CUstream);
typedef CUresult (*cuMemcpyDtoDAsync_func)             (CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuMemcpyDtoH_func)                  (void*, CUdeviceptr, size_t);
typedef CUresult (*cuMemFreeHost_func)                 (void*);


// =============================================================================
// real_* 指针存储 (hook_uva 私有; 跟 hook_copy 的同名指针互不干扰)
// =============================================================================
static cuMemAllocManaged_func              real_cuMemAllocManaged              = NULL;
static cuMemHostAlloc_func                 real_cuMemHostAlloc                 = NULL;
static cuMemHostRegister_v2_func           real_cuMemHostRegister_v2           = NULL;
static cuMemHostUnregister_func            real_cuMemHostUnregister            = NULL;
static cuMemHostGetDevicePointer_v2_func   real_cuMemHostGetDevicePointer_v2   = NULL;
static cuMemPrefetchAsync_func             real_cuMemPrefetchAsync             = NULL;
static cuMemAdvise_func                    real_cuMemAdvise                    = NULL;
static cuMemAddressReserve_func            real_cuMemAddressReserve            = NULL;
static cuMemAddressFree_func               real_cuMemAddressFree               = NULL;
static cuMemCreate_func                    real_cuMemCreate                    = NULL;
static cuMemMap_func                       real_cuMemMap                       = NULL;
static cuMemSetAccess_func                 real_cuMemSetAccess                 = NULL;
static cuMemUnmap_func                     real_cuMemUnmap                     = NULL;
static cuMemRelease_func                   real_cuMemRelease                   = NULL;
static cuMemcpyPeer_func                   real_cuMemcpyPeer                   = NULL;
static cuMemcpyPeerAsync_func              real_cuMemcpyPeerAsync              = NULL;
// ── C2.1: launch scanner 私有 real_* (跟 hook_copy 的同名指针互不干扰) ──
static cuFuncGetParamInfo_func             real_cuFuncGetParamInfo_uva         = NULL;
static cuKernelGetParamInfo_func           real_cuKernelGetParamInfo_uva       = NULL;
static cuFuncGetName_func                  real_cuFuncGetName_uva              = NULL;
static cuKernelGetName_func                real_cuKernelGetName_uva            = NULL;
static cuPointerGetAttribute_func          real_cuPointerGetAttribute_uva      = NULL;
static cuPointerGetAttributes_func         real_cuPointerGetAttributes_uva     = NULL;
// ── C2.2: 加密流水线用 ──
static cuMemFree_func                      real_cuMemFree_uva                  = NULL;
static cuMemAlloc_func                     real_cuMemAlloc_uva                 = NULL;
static cuMemAllocAsync_func                real_cuMemAllocAsync_uva            = NULL;
static cuMemAllocFromPoolAsync_func        real_cuMemAllocFromPoolAsync_uva    = NULL;
static cuMemFreeAsync_func                 real_cuMemFreeAsync_uva             = NULL;
static cuStreamSynchronize_func            real_cuStreamSync_uva               = NULL;
static cuMemcpyDtoDAsync_func              real_cuMemcpyDtoDAsync_uva          = NULL;
static cuMemcpyDtoH_func                   real_cuMemcpyDtoH_uva               = NULL;
static cuMemFreeHost_func                  real_cuMemFreeHost_uva              = NULL;   // C2.3


// =============================================================================
// Stats 表
// =============================================================================
enum {
    UVA_ALLOC_MANAGED = 0,
    UVA_HOST_ALLOC,
    UVA_HOST_REGISTER,
    UVA_HOST_UNREGISTER,
    UVA_HOST_GET_DEVICE_PTR,
    UVA_PREFETCH_ASYNC,
    UVA_ADVISE,
    UVA_MEM_ADDRESS_RESERVE,
    UVA_MEM_ADDRESS_FREE,
    UVA_MEM_CREATE,
    UVA_MEM_MAP,
    UVA_MEM_SET_ACCESS,
    UVA_MEM_UNMAP,
    UVA_MEM_RELEASE,
    UVA_MEMCPY_PEER,
    UVA_MEMCPY_PEER_ASYNC,
    UVA_NUM_APIS
};

static const char* const g_uva_names[UVA_NUM_APIS] = {
    "cuMemAllocManaged",
    "cuMemHostAlloc",
    "cuMemHostRegister{,_v2}",
    "cuMemHostUnregister",
    "cuMemHostGetDevicePointer{,_v2}",
    "cuMemPrefetchAsync",
    "cuMemAdvise",
    "cuMemAddressReserve (VMM)",
    "cuMemAddressFree (VMM)",
    "cuMemCreate (VMM)",
    "cuMemMap (VMM)",
    "cuMemSetAccess (VMM)",
    "cuMemUnmap (VMM)",
    "cuMemRelease (VMM)",
    "cuMemcpyPeer",
    "cuMemcpyPeerAsync",
};

static uint64_t g_uva_count[UVA_NUM_APIS] = {0};
static uint64_t g_uva_bytes[UVA_NUM_APIS] = {0};
static int      g_uva_first[UVA_NUM_APIS] = {0};   // CAS 0→1 保首次 LOG_W 只一次

// ── Caller backtrace 开关 (HOOK_UVA_BACKTRACE=1, register 时读一次) ──
//   开: 每个 API 前 g_uva_bt_max 次命中打 backtrace 到 stderr (Makefile 需 -rdynamic
//       才能拿到 hook 库自己的符号名; app 侧栈总是能看到, 因为 libtorch/sglang
//       等外部 .so 已 export 符号).
//   目的: 定位 sglang/vLLM 里到底是谁 (torch_pinned_allocator / sglang runtime /
//         sgl_kernel / cudnn ...) 在调 cuMemHostAlloc 等 UVA API. 决定加密方案
//         应该在 driver layer 拦还是可以在上层拦.
static int g_uva_backtrace_on          = 0;
static int g_uva_bt_max                = 5;
static int g_uva_bt_shown[UVA_NUM_APIS] = {0};

// ── Strict mode (HOOK_UVA_STRICT=1): 主动拒绝 zero-copy / UM 分配 API ──
//   目的: 从"观测"升级到"拒绝". 命中被拦的 API 时直接返回 CUDA_ERROR_NOT_SUPPORTED
//         (值 100), 让 app 崩或降级. 用途:
//         L1: cuMemHostGetDevicePointer → kernel 拿不到 zero-copy device ptr
//         L2: cuMemAllocManaged → app 拿不到 UM 指针
//   不拦 cuMemHostAlloc / cuMemHostRegister 本身 (它们有合法 async H2D 用法, hook_copy 已覆盖).
//   不拦 VMM (cuMemCreate/Map/SetAccess) —— 这些用于 device-side memory pool,
//         数据通过 cuMemcpyHtoD 写入 (走 hook_copy), 不构成 host-side leak.
//   分别拦: HOOK_UVA_STRICT_GETDEVPTR / HOOK_UVA_STRICT_MANAGED 可单独开.
static int g_uva_strict_getdevptr = 0;
static int g_uva_strict_managed   = 0;
static uint64_t g_uva_blocked[UVA_NUM_APIS] = {0};   // strict 命中的拒绝次数

// ── C2.1: launch scanner 全局状态 ──
//   HOOK_UVA_LAUNCH_SCAN=1  开扫描, 只计数
//   HOOK_UVA_LAUNCH_STRICT=1 命中就 refuse launch (implies SCAN=1)
static int g_uva_launch_scan_on         = 0;
static int g_uva_launch_strict          = 0;
static int g_uva_launch_trace_args      = 0;
static int g_uva_scan_device            = 0;
static int g_uva_max_params              = 256; // safety cap; normal stop is Driver end-of-list
static uint64_t g_uva_launches_scanned  = 0;   // 有 UVA scanner 跑过的 launch 数
static uint64_t g_uva_launches_hit      = 0;   // 命中至少一个 UVA arg 的 launch 数
static uint64_t g_uva_launches_blocked  = 0;   // STRICT 拒绝的 launch 数
static uint64_t g_uva_args_hit_managed  = 0;   // 命中 UNIFIED (managed) 的 arg 数
static uint64_t g_uva_args_hit_mapped   = 0;   // 命中 mapped HOST 的 arg 数
static uint64_t g_uva_param_cache_hits  = 0;
static uint64_t g_uva_param_cache_misses = 0;
static uint64_t g_uva_param_cache_invalidations = 0;

typedef struct uva_param_layout_s {
    void* function;
    char* kernel_name;
    uint16_t* pointer_indices;
    int pointer_count;
    int param_count;
    int truncated;
    struct uva_param_layout_s* next;
} uva_param_layout_t;

static pthread_mutex_t g_uva_param_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static uva_param_layout_t* g_uva_param_cache = NULL;

void hook_uva_param_cache_invalidate_all(void)
{
    pthread_mutex_lock(&g_uva_param_cache_lock);
    uva_param_layout_t* item = g_uva_param_cache;
    g_uva_param_cache = NULL;
    while (item) {
        uva_param_layout_t* next = item->next;
        free(item->kernel_name);
        free(item->pointer_indices);
        free(item);
        item = next;
    }
    __atomic_fetch_add(&g_uva_param_cache_invalidations, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&g_uva_param_cache_lock);
}

typedef enum {
    UVA_POLICY_OFF = 0,
    UVA_POLICY_AUDIT,
    UVA_POLICY_ENFORCE
} uva_policy_mode_t;

typedef enum {
    UVA_ACCESS_UNKNOWN = 0,
    UVA_ACCESS_READ,
    UVA_ACCESS_WRITE,
    UVA_ACCESS_READ_WRITE
} uva_access_t;

static uva_policy_mode_t g_uva_policy_mode = UVA_POLICY_OFF;
static uint64_t g_uva_policy_unknown = 0;
static uint64_t g_uva_policy_read = 0;
static uint64_t g_uva_policy_writeback_skipped = 0;
static uint64_t g_uva_pointer_alias_rewrites = 0;

/* Policy skeleton only.  Future rules must key on an exact module/cubin hash,
 * kernel name and argument index.  No name-only rules are accepted here, so
 * every current lookup is deliberately UNKNOWN => conservative write-back. */
static uva_access_t uva_policy_lookup(const char* kernel_name, int arg_index)
{
    (void)kernel_name;
    (void)arg_index;
    return UVA_ACCESS_UNKNOWN;
}

static int uva_policy_requires_writeback(const char* kernel_name, int arg_index)
{
    uva_access_t access = uva_policy_lookup(kernel_name, arg_index);
    if (access == UVA_ACCESS_READ)
        __atomic_fetch_add(&g_uva_policy_read, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_uva_policy_unknown, 1, __ATOMIC_RELAXED);

    if (g_uva_policy_mode == UVA_POLICY_AUDIT) {
        LOG_D("[UVA-POLICY] audit kernel=%s arg=%d access=%d; execution remains RW",
              kernel_name ? kernel_name : "(unknown)", arg_index, access);
    }
    if (g_uva_policy_mode == UVA_POLICY_ENFORCE && access == UVA_ACCESS_READ) {
        __atomic_fetch_add(&g_uva_policy_writeback_skipped, 1, __ATOMIC_RELAXED);
        return 0;
    }
    return 1; /* OFF, UNKNOWN, WRITE and RW all keep conservative write-back. */
}

// ─────────────────────────────────────────────────────────────────
// C2.2: shadow-page 加密 for Managed
// ─────────────────────────────────────────────────────────────────
//
// 设计:
//   HOOK_UVA_ENCRYPT=1 开启: HOOK_cuMemAllocManaged 分配 shadow (malloc) + real
//     (real Managed, 尺寸 N+16 存 AES-GCM tag). 返回 shadow 给 app.
//   app 写 shadow (明文, 位置随机, 攻击者需先知道地址).
//   kernel launch scanner 检测 arg 命中 shadow_map → 走加密路径:
//     CPU encrypt shadow → real (密文+tag)
//     cuMalloc tmp_dev (等大 device buffer 明文)
//     GPU decrypt kernel real → tmp_dev
//     swap arg: shadow_ptr → tmp_dev
//     原 kernel 执行 (读 tmp_dev)
//     post-launch: cuFree(tmp_dev)  [第一版不支持 write-back]
//
// 局限 (第一版):
//   - 只覆盖 "CPU 读写 + kernel 用" 模式; 不支持 app 对 shadow 做 cuMemcpy /
//     cuMemsetD8 等 CUDA API (shadow 不是 CUDA registered pointer, 会 fail)
//   - 不支持 kernel 写回 (kernel 写 tmp_dev 后不 encrypt back → 数据丢弃)
//   - shadow 是普通 malloc, host attacker 若能扫描进程内存仍可读; 保护是
//     "attacker 需先知道 shadow 地址" (malloc 出来的是随机的)
// ─────────────────────────────────────────────────────────────────

static int g_uva_encrypt_on = 0;         // HOOK_UVA_ENCRYPT=1 开启

// AES-GCM 每次加密产生的 tag 大小
#define UVA_TAG_SIZE 16
// Nonce 前缀 (跟 hook_copy / cubin 的区分)
static const uint8_t UVA_NONCE_PREFIX[8] = {'U','V','A','E','N','C','N','C'};

typedef struct uva_shadow_entry_s {
    void*  shadow;        // app 拿到的 host pointer (Managed 场景是 malloc; pinned 场景是 malloc)
    void*  real;          // 真的 host-accessible buffer (Managed 或 pinned; 大小 = size + 16)
    void*  real_dev_ptr;  // ★ C2.3: pinned mapped 场景, 拿到的 device pointer (从 GetDevPtr)
                          //   Managed 场景 = NULL (Managed shadow_ptr 本身当 dev ptr 用)
    size_t size;          // app 请求 size (real 实际 size+16 存 tag)
    int    kind;          // 0=Managed, 1=owned mmap shadow, 2=HostRegister, 3=owned/borrowed pinned shadow
    size_t shadow_map_size;
    uva_page_range_t* page_range;
    uint8_t backing_nonce[12];
    uint8_t backing_tag[16];
    int backing_valid;
    pthread_mutex_t launch_lock; // serialize one allocation across streams/threads
    struct uva_shadow_entry_s* next;
    struct uva_shadow_entry_s* dev_next;   // 独立链表 by real_dev_ptr
    struct uva_shadow_entry_s* all_next;   // range lookup / interior pointers
} uva_shadow_entry_t;

#define UVA_SHADOW_BUCKETS 8192   // 2^13, 覆盖场景足够 (真用 UVA 的 app 也就几十个 alloc)
static uva_shadow_entry_t* g_uva_shadow[UVA_SHADOW_BUCKETS]     = {0};   // by shadow (host)
static uva_shadow_entry_t* g_uva_shadow_dev[UVA_SHADOW_BUCKETS] = {0};   // by real_dev_ptr (C2.3)
static uva_shadow_entry_t* g_uva_shadow_all = NULL;
static pthread_mutex_t     g_uva_shadow_lock = PTHREAD_MUTEX_INITIALIZER;

static uint64_t g_uva_encrypt_allocs   = 0;
static uint64_t g_uva_encrypt_frees    = 0;
static uint64_t g_uva_encrypt_launches = 0;   // 触发加密流水线的 launch 数
static uint64_t g_uva_writebacks_ok     = 0;
static uint64_t g_uva_writebacks_failed = 0;
static uint64_t g_uva_page_clean_reuses = 0;

// ─────────────────────────────────────────────────────────────────
// C2.2/C2.3 tmp_dev pool 优化
//   每次 launch 一次 cuMemAlloc+cuMemFree 是 ms 级瓶颈 (driver 慢).
//   Pool: power-of-2 size buckets, 每 bucket 缓存少量 buffer, 复用后
//   acquire/release ≈ ns 级 (仅 hash bucket lookup + list ops).
// 设计:
//   - 12 buckets: 1KB, 2KB, 4KB, ..., 4MB (2^10 ~ 2^21)
//   - 每 bucket 最多缓存 UVA_POOL_MAX_PER_BUCKET 个 buffer
//   - > 4MB 或 bucket 满 → fallback 到直接 cuMemAlloc/cuFree
//   - 一把 pool lock (足够: encrypt launch 不高频)
// ─────────────────────────────────────────────────────────────────
#define UVA_POOL_MIN_SHIFT       10           // 2^10 = 1024
#define UVA_POOL_MAX_BUCKETS     12           // 2^21 = 2 MiB 峰 (=UVA_POOL_MIN_SHIFT+11)
#define UVA_POOL_MAX_PER_BUCKET  8

static void*            g_uva_pool[UVA_POOL_MAX_BUCKETS][UVA_POOL_MAX_PER_BUCKET];
static int              g_uva_pool_count[UVA_POOL_MAX_BUCKETS] = {0};
static pthread_mutex_t  g_uva_pool_lock = PTHREAD_MUTEX_INITIALIZER;

// pool stats
static uint64_t g_uva_pool_acquired   = 0;   // 总 acquire 次数
static uint64_t g_uva_pool_hits       = 0;   // 从 pool 复用命中
static uint64_t g_uva_pool_misses     = 0;   // pool 空 → 真 alloc
static uint64_t g_uva_pool_released   = 0;   // 总 release 次数
static uint64_t g_uva_pool_freed_real = 0;   // pool 满 → 真 free
static uint64_t g_uva_pool_oversize   = 0;   // > max bucket, 走 raw alloc

// 返回 bucket idx, size 上取到 2^(MIN_SHIFT+idx). -1 表示超出.
static int uva_pool_bucket_idx(size_t size, size_t* out_bucket_size)
{
    if (size == 0) return -1;
    size_t bs = 1UL << UVA_POOL_MIN_SHIFT;
    for (int idx = 0; idx < UVA_POOL_MAX_BUCKETS; ++idx) {
        if (bs >= size) { if (out_bucket_size) *out_bucket_size = bs; return idx; }
        bs <<= 1;
    }
    return -1;
}

// 拿 buffer. actual_size_out = 实际分配 size (bucket size, ≥ req).
static void* uva_pool_acquire(size_t requested, size_t* actual_size_out)
{
    __atomic_fetch_add(&g_uva_pool_acquired, 1, __ATOMIC_RELAXED);
    size_t bs = 0;
    int idx = uva_pool_bucket_idx(requested, &bs);
    if (idx < 0) {
        // Oversize: 直接 alloc, 无 pool
        __atomic_fetch_add(&g_uva_pool_oversize, 1, __ATOMIC_RELAXED);
        CUdeviceptr d = 0;
        g_in_hook = 1;
        CUresult r = real_cuMemAlloc_uva(&d, requested);
        g_in_hook = 0;
        if (r != 0 || !d) return NULL;
        if (actual_size_out) *actual_size_out = requested;
        return (void*)d;
    }
    // 试 pool
    pthread_mutex_lock(&g_uva_pool_lock);
    if (g_uva_pool_count[idx] > 0) {
        --g_uva_pool_count[idx];
        void* p = g_uva_pool[idx][g_uva_pool_count[idx]];
        pthread_mutex_unlock(&g_uva_pool_lock);
        __atomic_fetch_add(&g_uva_pool_hits, 1, __ATOMIC_RELAXED);
        if (actual_size_out) *actual_size_out = bs;
        return p;
    }
    pthread_mutex_unlock(&g_uva_pool_lock);
    // Miss: cuMemAlloc bucket size
    __atomic_fetch_add(&g_uva_pool_misses, 1, __ATOMIC_RELAXED);
    CUdeviceptr d = 0;
    g_in_hook = 1;
    CUresult r = real_cuMemAlloc_uva(&d, bs);
    g_in_hook = 0;
    if (r != 0 || !d) return NULL;
    if (actual_size_out) *actual_size_out = bs;
    return (void*)d;
}

// 归还 buffer. actual_size 必须是 acquire 时返回的.
static void uva_pool_release(void* p, size_t actual_size)
{
    if (!p) return;
    __atomic_fetch_add(&g_uva_pool_released, 1, __ATOMIC_RELAXED);
    size_t bs = 0;
    int idx = uva_pool_bucket_idx(actual_size, &bs);
    if (idx < 0 || bs != actual_size) {
        // Oversize 或 size 不匹配 bucket → 真 free
        g_in_hook = 1;
        if (real_cuMemFree_uva) real_cuMemFree_uva((CUdeviceptr)p);
        g_in_hook = 0;
        __atomic_fetch_add(&g_uva_pool_freed_real, 1, __ATOMIC_RELAXED);
        return;
    }
    pthread_mutex_lock(&g_uva_pool_lock);
    if (g_uva_pool_count[idx] < UVA_POOL_MAX_PER_BUCKET) {
        g_uva_pool[idx][g_uva_pool_count[idx]++] = p;
        pthread_mutex_unlock(&g_uva_pool_lock);
        return;
    }
    pthread_mutex_unlock(&g_uva_pool_lock);
    // Bucket full → 真 free
    g_in_hook = 1;
    if (real_cuMemFree_uva) real_cuMemFree_uva((CUdeviceptr)p);
    g_in_hook = 0;
    __atomic_fetch_add(&g_uva_pool_freed_real, 1, __ATOMIC_RELAXED);
}

static inline unsigned int uva_hash(void* p) {
    // 简单 hash: 用 ptr 中位比特 (堆地址后几位是 alignment, 头几位是 chunk)
    uintptr_t u = (uintptr_t)p;
    return (unsigned int)((u >> 4) ^ (u >> 20)) & (UVA_SHADOW_BUCKETS - 1);
}

static int uva_shadow_insert(void* shadow, void* real, void* real_dev_ptr,
                             size_t size, int kind, size_t shadow_map_size)
{
    uva_shadow_entry_t* e = (uva_shadow_entry_t*)calloc(1, sizeof(*e));
    if (!e) return 0;
    e->shadow       = shadow;
    e->real         = real;
    e->real_dev_ptr = real_dev_ptr;
    e->size         = size;
    e->kind         = kind;
    e->shadow_map_size = shadow_map_size;
    e->page_range = uva_page_register(shadow, shadow_map_size);
    if (pthread_mutex_init(&e->launch_lock, NULL) != 0) {
        free(e);
        return 0;
    }
    unsigned int h_shadow = uva_hash(shadow);
    pthread_mutex_lock(&g_uva_shadow_lock);
    e->next = g_uva_shadow[h_shadow];
    g_uva_shadow[h_shadow] = e;
    if (real_dev_ptr) {
        unsigned int h_dev = uva_hash(real_dev_ptr);
        e->dev_next = g_uva_shadow_dev[h_dev];
        g_uva_shadow_dev[h_dev] = e;
    } else {
        e->dev_next = NULL;
    }
    e->all_next = g_uva_shadow_all;
    g_uva_shadow_all = e;
    pthread_mutex_unlock(&g_uva_shadow_lock);
    return 1;
}

// 返回 entry (调用者不能 free 它, 只读). 若无, 返回 NULL.
static uva_shadow_entry_t* uva_shadow_lookup(void* shadow)
{
    unsigned int h = uva_hash(shadow);
    pthread_mutex_lock(&g_uva_shadow_lock);
    uva_shadow_entry_t* e = g_uva_shadow[h];
    while (e && e->shadow != shadow) e = e->next;
    // 注意: 返回 pointer 后立即 unlock. entry 生命期在 free 时删除, 所以只要
    // 调用者不并发 free 就安全. Managed alloc/free 通常不并发 (per-thread).
    pthread_mutex_unlock(&g_uva_shadow_lock);
    return e;
}

static uva_shadow_entry_t* uva_shadow_lookup_range(void* pointer,
                                                   int by_device,
                                                   size_t* offset_out)
{
    if (!pointer) return NULL;
    uintptr_t candidate = (uintptr_t)pointer;
    pthread_mutex_lock(&g_uva_shadow_lock);
    uva_shadow_entry_t* found = NULL;
    size_t offset = 0;
    for (uva_shadow_entry_t* e = g_uva_shadow_all; e; e = e->all_next) {
        uintptr_t base = (uintptr_t)(by_device ? e->real_dev_ptr : e->shadow);
        if (!base || candidate < base) continue;
        uintptr_t delta = candidate - base;
        if (delta < e->size) {
            found = e;
            offset = (size_t)delta;
            break;
        }
    }
    pthread_mutex_unlock(&g_uva_shadow_lock);
    if (found && offset_out) *offset_out = offset;
    return found;
}

/* Acquire an allocation for one launch while the registry lock still keeps it
 * alive.  A repeated argument in the same launch reuses the already-held lock. */
static uva_shadow_entry_t* uva_shadow_acquire_launch(void* pointer, int by_device,
                                                     hook_uva_launch_ctx_t* ctx,
                                                     size_t* offset_out,
                                                     int* newly_locked)
{
    if (newly_locked) *newly_locked = 0;
    if (!pointer) return NULL;
    uintptr_t candidate = (uintptr_t)pointer;
    pthread_mutex_lock(&g_uva_shadow_lock);
    uva_shadow_entry_t* found = NULL;
    size_t offset = 0;
    for (uva_shadow_entry_t* e = g_uva_shadow_all; e; e = e->all_next) {
        uintptr_t base = (uintptr_t)(by_device ? e->real_dev_ptr : e->shadow);
        if (!base || candidate < base) continue;
        uintptr_t delta = candidate - base;
        if (delta < e->size) { found = e; offset = (size_t)delta; break; }
    }
    int already_held = 0;
    if (found && ctx) {
        for (int j = 0; j < ctx->n_swaps; ++j)
            if (ctx->swaps[j].shadow_entry == found) { already_held = 1; break; }
    }
    if (found && !already_held) {
        pthread_mutex_lock(&found->launch_lock);
        if (newly_locked) *newly_locked = 1;
    }
    pthread_mutex_unlock(&g_uva_shadow_lock);
    if (found && offset_out) *offset_out = offset;
    return found;
}

// 返回 removed entry (需要调用者 free). 若无, 返回 NULL.
// 同时从 shadow bucket 和 dev_ptr bucket 里 unlink.
static uva_shadow_entry_t* uva_shadow_remove(void* shadow)
{
    unsigned int h = uva_hash(shadow);
    pthread_mutex_lock(&g_uva_shadow_lock);
    uva_shadow_entry_t** pp = &g_uva_shadow[h];
    while (*pp && (*pp)->shadow != shadow) pp = &(*pp)->next;
    uva_shadow_entry_t* e = *pp;
    if (e) {
        *pp = e->next;
        // 也从 dev bucket 移除
        if (e->real_dev_ptr) {
            unsigned int h_dev = uva_hash(e->real_dev_ptr);
            uva_shadow_entry_t** dpp = &g_uva_shadow_dev[h_dev];
            while (*dpp && *dpp != e) dpp = &(*dpp)->dev_next;
            if (*dpp) *dpp = e->dev_next;
        }
        uva_shadow_entry_t** app = &g_uva_shadow_all;
        while (*app && *app != e) app = &(*app)->all_next;
        if (*app) *app = e->all_next;
    }
    pthread_mutex_unlock(&g_uva_shadow_lock);
    if (e) {
        /* No new launch can acquire it after unlink. Wait for the current one. */
        pthread_mutex_lock(&e->launch_lock);
        pthread_mutex_unlock(&e->launch_lock);
    }
    return e;
}

static void uva_maybe_backtrace(int id)
{
    if (!g_uva_backtrace_on) return;
    int shown = __atomic_fetch_add(&g_uva_bt_shown[id], 1, __ATOMIC_RELAXED);
    if (shown >= g_uva_bt_max) return;

    void* frames[24];
    int n = backtrace(frames, 24);
    if (n <= 0) return;
    // 跳过顶部 3 帧: backtrace 本身 / uva_maybe_backtrace / uva_hit
    // (若栈异常浅则不 skip 免越界)
    int skip = (n > 3) ? 3 : 0;

    // dprintf 是 async-signal-safe 且不会跟 fprintf 抢锁, 适合这里
    dprintf(STDERR_FILENO,
            "\n[UVA-TRACE] %s call #%d/%d, app-side stack (skipping %d hook frames):\n",
            g_uva_names[id], shown + 1, g_uva_bt_max, skip);
    backtrace_symbols_fd(frames + skip, n - skip, STDERR_FILENO);
    dprintf(STDERR_FILENO, "[UVA-TRACE] ─── end stack ───\n");
}


// =============================================================================
// helper: 计数 + 首次命中打 warning + 前 N 次打 backtrace
// =============================================================================
static void uva_hit(int id, uint64_t bytes)
{
    __atomic_fetch_add(&g_uva_count[id], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_uva_bytes[id], bytes, __ATOMIC_RELAXED);

    int expected = 0;
    if (__atomic_compare_exchange_n(&g_uva_first[id], &expected, 1,
                                     0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        LOG_W("[UVA-LEAK] first hit: %s (bytes=%lu) — passthrough, not encrypted",
              g_uva_names[id], (unsigned long)bytes);
    }
    uva_maybe_backtrace(id);
}


// =============================================================================
// C2.2: encrypt-swap 核心
//   处理一个 shadow arg: CPU encrypt shadow→real, cuMalloc tmp_dev,
//   DtoD real→tmp_dev, GPU decrypt tmp_dev in-place, swap arg → tmp_dev.
//   成功返回 0, 失败非 0 (调用者应回退到 SCAN passthrough).
// =============================================================================
static int uva_do_encrypt_swap(uva_shadow_entry_t* e, size_t arg_offset,
                               void** params, int i, void* stream,
                               hook_uva_swap_t* swap_out)
{
    if (!real_cuMemAlloc_uva || !real_cuMemFree_uva || !real_cuMemcpyDtoDAsync_uva) {
        LOG_E("[UVA-ENCRYPT] missing real_cuMem* (alloc=%p free=%p dtod=%p)",
              (void*)real_cuMemAlloc_uva, (void*)real_cuMemFree_uva,
              (void*)real_cuMemcpyDtoDAsync_uva);
        return -1;
    }

    // ★ 不调 hook_cuda_init: CUKEX 内部 cudaMallocManaged 会 recurse 回我们
    //   的 shadow-map 路径, 死锁 / hang. 要求用户显式开 HOOK_ENCRYPT_COPY=1 或
    //   HOOK_ENCRYPT_CUBIN=1 以便这些路径首次触发时自然初始化 CUKEX + 派生 key.
    //   若 key 全零 (未 init) → 跳过 encrypt, 让 launch 用 shadow_ptr 直接跑
    //   (等价 CUDA UVA fallback, 已确认可 work; 只是没加密).
    const uint8_t* key = hook_get_key();
    if (!key) { LOG_E("[UVA-ENCRYPT] hook_get_key() returned NULL"); return -1; }
    // Check key not all-zero (uninitialized state).
    int all_zero = 1;
    for (int j = 0; j < 16; ++j) if (key[j] != 0) { all_zero = 0; break; }
    if (all_zero) {
        LOG_E("[UVA-ENCRYPT] AES key uninitialized (CUKEX not yet run); "
              "enable HOOK_ENCRYPT_COPY=1 or HOOK_ENCRYPT_CUBIN=1 to trigger CUKEX first. "
              "SKIP encrypt for this arg → shadow_ptr used raw.");
        return -1;
    }

    uint8_t nonce[12];
    uint8_t tag[UVA_TAG_SIZE];
    int reuse_clean_backing = e->page_range && e->backing_valid &&
                              !uva_page_is_dirty(e->page_range);
    if (reuse_clean_backing) {
        __atomic_fetch_add(&g_uva_page_clean_reuses, 1, __ATOMIC_RELAXED);
        memcpy(nonce, e->backing_nonce, sizeof(nonce));
        memcpy(tag, e->backing_tag, sizeof(tag));
        LOG_D("[UVA-PAGE] clean shadow=%p; reuse encrypted backing", e->shadow);
    } else {
        LOG_W("[UVA-ENCRYPT] step 2: memcpy shadow=%p → real=%p size=%zu",
              e->shadow, e->real, e->size);
        memcpy(e->real, e->shadow, e->size);
        hook_derive_nonce(nonce, UVA_NONCE_PREFIX);
        if (!hook_cpu_aes_gcm_encrypt((uint8_t*)e->real, e->size,
                                      key, nonce, tag)) {
            LOG_E("[UVA-ENCRYPT] CPU encrypt failed");
            return -1;
        }
        memcpy((uint8_t*)e->real + e->size, tag, UVA_TAG_SIZE);
        memcpy(e->backing_nonce, nonce, sizeof(nonce));
        memcpy(e->backing_tag, tag, sizeof(tag));
        e->backing_valid = 1;
        uva_page_protect_clean(e->page_range);
    }

    LOG_D("[UVA-ENCRYPT] step 5: pool_acquire tmp_dev");
    size_t actual = 0;
    void* tmp_dev_v = uva_pool_acquire(e->size, &actual);
    CUdeviceptr tmp_dev = (CUdeviceptr)tmp_dev_v;
    CUresult r = 0;
    if (!tmp_dev) { LOG_E("[UVA-ENCRYPT] pool_acquire failed"); return -1; }
    LOG_D("[UVA-ENCRYPT] step 5b: tmp_dev=%p actual=%zu", (void*)tmp_dev, actual);

    // C2.3: 对 pinned kind, DtoD src 必须用 real_dev_ptr (device 端); Managed 直接用 e->real
    CUdeviceptr src_dev = (e->kind != 0 && e->real_dev_ptr)
                           ? (CUdeviceptr)e->real_dev_ptr
                           : (CUdeviceptr)e->real;
    LOG_W("[UVA-ENCRYPT] step 6: DtoD src_dev=%p → tmp_dev on stream=%p (kind=%d)",
          (void*)src_dev, stream, e->kind);
    g_in_hook = 1;
    r = real_cuMemcpyDtoDAsync_uva(tmp_dev, src_dev, e->size, (CUstream)stream);
    g_in_hook = 0;
    if (r != 0) {
        LOG_E("[UVA-ENCRYPT] DtoD rc=%d", r);
        uva_pool_release((void*)tmp_dev, actual);
        return -1;
    }

    LOG_W("[UVA-ENCRYPT] step 7: GPU decrypt tmp_dev in-place");
    g_in_hook = 1;
    int gr = hook_gpu_gcm_decrypt_stream((void*)tmp_dev, e->size, nonce, tag,
                                          NULL, stream, NULL, 0);
    g_in_hook = 0;
    if (gr != 0) {
        LOG_E("[UVA-ENCRYPT] GPU decrypt rc=%d", gr);
        /* The ciphertext DtoD was already submitted.  Do not return tmp_dev to
         * the pool until the stream is known complete. */
        CUresult drain_rc = real_cuStreamSync_uva
                          ? real_cuStreamSync_uva((CUstream)stream)
                          : (CUresult)999;
        if (drain_rc == 0)
            uva_pool_release((void*)tmp_dev, actual);
        else
            LOG_E("[UVA-ENCRYPT] decrypt launch failed and stream drain rc=%d; quarantining tmp_dev=%p",
                  drain_rc, (void*)tmp_dev);
        return -1;
    }

    LOG_D("[UVA-ENCRYPT] step 8: swap *params[%d] = tmp_dev", i);
    *(void**)params[i] = (void*)((uintptr_t)tmp_dev + arg_offset);
    swap_out->tmp_dev     = (void*)tmp_dev;
    swap_out->size        = e->size;
    swap_out->actual_size = actual;
    swap_out->shadow_entry = e;
    swap_out->writeback_queued = 0;
    swap_out->writeback_required = 1;
    return 0;
}

const char* hook_uva_kernel_name(void* function)
{
    const char* name = NULL;
    if (real_cuFuncGetName_uva &&
        real_cuFuncGetName_uva(&name, function) == 0 && name && *name)
        return name;
    name = NULL;
    if (real_cuKernelGetName_uva &&
        real_cuKernelGetName_uva(&name, function) == 0 && name && *name)
        return name;
    return "(unknown)";
}

static CUresult uva_param_info(void* f, size_t index, size_t* off, size_t* size)
{
    CUresult r = real_cuFuncGetParamInfo_uva
               ? real_cuFuncGetParamInfo_uva(f, index, off, size)
               : (CUresult)400;
    if (r != 0 && real_cuKernelGetParamInfo_uva) {
        *off = 0;
        *size = 0;
        r = real_cuKernelGetParamInfo_uva(f, index, off, size);
    }
    return r;
}

/* Copy the cached layout into caller-owned storage, so a concurrent module
 * load may invalidate/free the cache without leaving the launch scanner with
 * a dangling entry. */
static int uva_get_param_layout(void* f, const char* kernel_name,
                                uint16_t* pointer_indices,
                                int* pointer_count, int* param_count,
                                int* truncated)
{
    const char* name = kernel_name ? kernel_name : "(unknown)";
    pthread_mutex_lock(&g_uva_param_cache_lock);
    for (uva_param_layout_t* item = g_uva_param_cache; item; item = item->next) {
        if (item->function == f && item->kernel_name &&
            strcmp(item->kernel_name, name) == 0) {
            if (item->pointer_count > 0)
                memcpy(pointer_indices, item->pointer_indices,
                       (size_t)item->pointer_count * sizeof(*pointer_indices));
            *pointer_count = item->pointer_count;
            *param_count = item->param_count;
            *truncated = item->truncated;
            __atomic_fetch_add(&g_uva_param_cache_hits, 1, __ATOMIC_RELAXED);
            pthread_mutex_unlock(&g_uva_param_cache_lock);
            return 0;
        }
    }
    pthread_mutex_unlock(&g_uva_param_cache_lock);
    __atomic_fetch_add(&g_uva_param_cache_misses, 1, __ATOMIC_RELAXED);

    int n_ptr = 0;
    int n_param = 0;
    int was_truncated = 0;
    for (int i = 0; i < g_uva_max_params; ++i) {
        size_t off = 0, sz = 0;
        CUresult r = uva_param_info(f, (size_t)i, &off, &sz);
        if (g_uva_launch_trace_args)
            dprintf(STDERR_FILENO,
                    "[UVA-ARG-LAYOUT] function=%p arg=%d rc=%d offset=%zu size=%zu\n",
                    f, i, (int)r, off, sz);
        if (r != 0) break;
        n_param = i + 1;
        if (sz == sizeof(void*)) pointer_indices[n_ptr++] = (uint16_t)i;
    }
    if (n_param == g_uva_max_params) {
        size_t off = 0, sz = 0;
        was_truncated = uva_param_info(f, (size_t)g_uva_max_params,
                                       &off, &sz) == 0;
    }
    *pointer_count = n_ptr;
    *param_count = n_param;
    *truncated = was_truncated;

    uva_param_layout_t* added = (uva_param_layout_t*)calloc(1, sizeof(*added));
    uint16_t* saved = n_ptr > 0
                    ? (uint16_t*)malloc((size_t)n_ptr * sizeof(*saved)) : NULL;
    char* saved_name = strdup(name);
    if (added && saved_name && (n_ptr == 0 || saved)) {
        if (n_ptr > 0) memcpy(saved, pointer_indices,
                              (size_t)n_ptr * sizeof(*saved));
        added->function = f;
        added->kernel_name = saved_name;
        added->pointer_indices = saved;
        added->pointer_count = n_ptr;
        added->param_count = n_param;
        added->truncated = was_truncated;
        pthread_mutex_lock(&g_uva_param_cache_lock);
        added->next = g_uva_param_cache;
        g_uva_param_cache = added;
        pthread_mutex_unlock(&g_uva_param_cache_lock);
    } else {
        free(saved_name);
        free(saved);
        free(added);
    }
    return 0;
}

int hook_uva_graph_scan_enabled(void)
{
    return g_uva_launch_scan_on != 0;
}

int hook_uva_encrypt_enabled(void)
{
    return g_uva_encrypt_on != 0;
}

static int uva_record_param_restore(hook_uva_launch_ctx_t* ctx,
                                    void** slot, void* original)
{
    if (!ctx || !slot) return -1;
    if (ctx->n_restores == ctx->restore_capacity) {
        int next = ctx->restore_capacity ? ctx->restore_capacity * 2 : 8;
        if (next < ctx->restore_capacity || next > g_uva_max_params)
            next = g_uva_max_params;
        if (next <= ctx->restore_capacity) return -1;
        hook_uva_param_restore_t* grown =
            (hook_uva_param_restore_t*)realloc(
                ctx->restores, (size_t)next * sizeof(*grown));
        if (!grown) return -1;
        ctx->restores = grown;
        ctx->restore_capacity = next;
    }
    ctx->restores[ctx->n_restores].slot = slot;
    ctx->restores[ctx->n_restores].original = original;
    ctx->n_restores++;
    return 0;
}

static void uva_restore_launch_params(hook_uva_launch_ctx_t* ctx)
{
    if (!ctx) return;
    /* Restore in reverse order so repeated storage locations still recover
     * the value that existed before the first substitution. */
    for (int i = ctx->n_restores - 1; i >= 0; --i) {
        hook_uva_param_restore_t* r = &ctx->restores[i];
        if (r->slot) *r->slot = r->original;
    }
    free(ctx->restores);
    ctx->restores = NULL;
    ctx->n_restores = 0;
    ctx->restore_capacity = 0;
}

int hook_uva_pointer_param_layout(void* function,
                                  uint16_t* pointer_indices,
                                  int* pointer_count,
                                  int* param_count,
                                  int* truncated)
{
    if (!function || !pointer_indices || !pointer_count || !param_count ||
        !truncated ||
        (!real_cuFuncGetParamInfo_uva && !real_cuKernelGetParamInfo_uva))
        return -1;
    return uva_get_param_layout(function, hook_uva_kernel_name(function),
                                pointer_indices, pointer_count, param_count,
                                truncated);
}


// =============================================================================
// C2.1 + C2.2: launch-time UVA pointer scanner (+ encrypt-swap for shadow)
// =============================================================================
int hook_uva_pre_launch_scan(void* f, void** kernel_params,
                              void* stream, hook_uva_launch_ctx_t* ctx)
{
    // Fast path: 环境未开 → 零开销 return.
    if (!g_uva_launch_scan_on) return 0;
    if (g_in_hook) return 0;
    if (!f || !kernel_params) return 0;
    if ((!real_cuFuncGetParamInfo_uva && !real_cuKernelGetParamInfo_uva) ||
        !real_cuPointerGetAttribute_uva) return 0;

    if (ctx) {
        ctx->n_swaps = 0;
        ctx->stream = stream;
        ctx->restores = NULL;
        ctx->n_restores = 0;
        ctx->restore_capacity = 0;
    }

    __atomic_fetch_add(&g_uva_launches_scanned, 1, __ATOMIC_RELAXED);

    int hit_any = 0;
    int encrypt_hits = 0;
    int protection_failed = 0;
    const char* kernel_name = hook_uva_kernel_name(f);

    uint16_t pointer_indices[4096];
    int pointer_count = 0;
    int param_count = 0;
    int layout_truncated = 0;
    if (uva_get_param_layout(f, kernel_name, pointer_indices,
                             &pointer_count, &param_count,
                             &layout_truncated) != 0) {
        LOG_E("[UVA-ARG-SCAN] cannot obtain parameter layout for kernel=%s",
              kernel_name ? kernel_name : "(unknown)");
        return g_uva_encrypt_on ? 1 : 0;
    }
    (void)param_count;

    for (int pi = 0; pi < pointer_count; ++pi) {
        int i = (int)pointer_indices[pi];
        CUresult r;
        if (g_uva_launch_trace_args)
            dprintf(STDERR_FILENO,
                    "[UVA-ARG-TRACE] function=%p arg=%d cached_pointer_slot=%p\n",
                    f, i, kernel_params[i]);
        if (!kernel_params[i]) continue;

        void* candidate = *(void**)kernel_params[i];
        if (g_uva_launch_trace_args)
            dprintf(STDERR_FILENO,
                    "[UVA-ARG-TRACE] function=%p arg=%d candidate=%p\n",
                    f, i, candidate);
        if (!candidate) continue;

        // The observation registry is independent from HOOK_UVA_ENCRYPT.
        int observed_relevant = 0;
        uva_obs_match_t observed;
        if (uva_obs_lookup((uintptr_t)candidate, &observed)) {
            if (observed.kind != UVA_OBS_DEVICE || g_uva_scan_device)
                uva_obs_note_launch(f, kernel_name, i, (uintptr_t)candidate,
                                    stream, &observed);
            if (observed.kind == UVA_OBS_MANAGED) {
                observed_relevant = 1;
                hit_any = 1;
                __atomic_fetch_add(&g_uva_args_hit_managed, 1, __ATOMIC_RELAXED);
            } else if ((observed.kind == UVA_OBS_PINNED ||
                        observed.kind == UVA_OBS_PINNED_REGISTERED) &&
                       observed.mapped) {
                observed_relevant = 1;
                hit_any = 1;
                __atomic_fetch_add(&g_uva_args_hit_mapped, 1, __ATOMIC_RELAXED);
            } else if (observed.kind == UVA_OBS_VMM_MAPPING &&
                       observed.host_visible) {
                observed_relevant = 1;
                hit_any = 1;
                __atomic_fetch_add(&g_uva_args_hit_mapped, 1, __ATOMIC_RELAXED);
            }
        } else if (uva_obs_lookup_reservation((uintptr_t)candidate, &observed)) {
            /* Reserved-only VA is not usable storage.  Keep it out of
             * launch_use provenance and UVA hit/strict/protection accounting,
             * but make the suspicious argument visible for diagnostics. */
            dprintf(STDERR_FILENO,
                    "[UVA-LAUNCH-RESERVATION] function=%p kernel=%s arg=%d "
                    "ptr=%p reservation_id=%llu base=0x%llx offset=%zu "
                    "size=%zu mapped=0\n",
                    f, kernel_name ? kernel_name : "(unknown)", i, candidate,
                    (unsigned long long)observed.id,
                    (unsigned long long)observed.base, observed.offset,
                    observed.size);
        }

        // ── C2.2/C2.3: 先查 shadow_map (ENCRYPT 命中优先) ──
        //   candidate 可能是: shadow (host, from Managed) 或 real_dev_ptr (device, from pinned mapped)
        if (g_uva_encrypt_on && ctx) {
            size_t arg_offset = 0;
            int newly_locked = 0;
            uva_shadow_entry_t* e = uva_shadow_acquire_launch(
                candidate, 0, ctx, &arg_offset, &newly_locked);
            if (!e) e = uva_shadow_acquire_launch(
                candidate, 1, ctx, &arg_offset, &newly_locked);
            if (e) {
                int writeback_required =
                    uva_policy_requires_writeback(kernel_name, i);
                // Preserve pointer aliasing when the same allocation appears in
                // more than one kernel argument.
                int reused = 0;
                for (int j = 0; j < ctx->n_swaps; ++j) {
                    if (ctx->swaps[j].shadow_entry == e) {
                        if (writeback_required)
                            ctx->swaps[j].writeback_required = 1;
                        if (uva_record_param_restore(
                                ctx, (void**)kernel_params[i], candidate) != 0) {
                            LOG_E("[UVA-ENCRYPT] cannot record arg #%d restoration", i);
                            protection_failed = 1;
                            reused = 1;
                            break;
                        }
                        *(void**)kernel_params[i] = (void*)((uintptr_t)
                            ctx->swaps[j].tmp_dev + arg_offset);
                        reused = 1;
                        encrypt_hits++;
                        break;
                    }
                }
                if (reused) continue;
                if (ctx->n_swaps >= HOOK_UVA_MAX_SWAPS) {
                    LOG_E("[UVA-ENCRYPT] too many unique UVA allocations in one launch");
                    if (newly_locked) pthread_mutex_unlock(&e->launch_lock);
                    protection_failed = 1;
                } else if (uva_record_param_restore(
                               ctx, (void**)kernel_params[i], candidate) != 0) {
                    LOG_E("[UVA-ENCRYPT] cannot record arg #%d restoration", i);
                    if (newly_locked) pthread_mutex_unlock(&e->launch_lock);
                    protection_failed = 1;
                } else if (uva_do_encrypt_swap(e, arg_offset, kernel_params, i,
                                               stream,
                                               &ctx->swaps[ctx->n_swaps]) == 0) {
                    ctx->swaps[ctx->n_swaps].writeback_required =
                        writeback_required;
                    LOG_W("[UVA-ENCRYPT] arg #%d swap shadow=%p → tmp_dev=%p (size=%zu)",
                          i, candidate, ctx->swaps[ctx->n_swaps].tmp_dev, e->size);
                    ctx->n_swaps++;
                    encrypt_hits++;
                    continue;   // skip normal SCAN for this arg
                } else {
                    if (newly_locked) pthread_mutex_unlock(&e->launch_lock);
                    protection_failed = 1;
                }
                // fail-closed: never launch using the original mapped address.
            }
        }

        // ── C2.1 SCAN: IS_MANAGED / MEMORY_TYPE ──
        // Avoid a duplicate attribute query/log after the interval table has
        // already classified a host-visible UVA path.
        if (observed_relevant) continue;

        int is_managed = 0;
        r = real_cuPointerGetAttribute_uva(&is_managed, 8, (CUdeviceptr)candidate);
        if (r == 0 && is_managed) {
            hit_any = 1;
            __atomic_fetch_add(&g_uva_args_hit_managed, 1, __ATOMIC_RELAXED);
            LOG_W("[UVA-LAUNCH-SCAN] arg #%d = MANAGED ptr %p", i, candidate);
            continue;
        }
        unsigned int mtype = 0;
        r = real_cuPointerGetAttribute_uva(&mtype, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                            (CUdeviceptr)candidate);
        if (r != 0) continue;
        if (mtype == CU_MEMORYTYPE_HOST) {
            hit_any = 1;
            __atomic_fetch_add(&g_uva_args_hit_mapped, 1, __ATOMIC_RELAXED);
            LOG_W("[UVA-LAUNCH-SCAN] arg #%d = MAPPED HOST ptr %p (zero-copy)", i, candidate);
        } else if (mtype == CU_MEMORYTYPE_UNIFIED) {
            hit_any = 1;
            __atomic_fetch_add(&g_uva_args_hit_managed, 1, __ATOMIC_RELAXED);
            LOG_W("[UVA-LAUNCH-SCAN] arg #%d = UNIFIED ptr %p", i, candidate);
        }
    }

    /* The Driver error is the normal end-of-parameter-list sentinel.  The cap
     * is only defensive; if another parameter exists at the cap, encryption
     * mode must refuse rather than silently miss a pointer. */
    if (layout_truncated) {
        LOG_E("[UVA-ARG-SCAN] kernel=%s has more than safety cap=%d parameters",
              kernel_name ? kernel_name : "(unknown)", g_uva_max_params);
        if (g_uva_encrypt_on) protection_failed = 1;
    }

    if (encrypt_hits > 0)
        __atomic_fetch_add(&g_uva_encrypt_launches, 1, __ATOMIC_RELAXED);

    if (protection_failed) {
        LOG_E("[UVA-ENCRYPT] protection setup failed; refusing kernel launch");
        if (ctx && (ctx->n_swaps > 0 || ctx->n_restores > 0))
            (void)hook_uva_post_launch_cleanup(ctx, 0);
        return 1;
    }

    if (hit_any) {
        __atomic_fetch_add(&g_uva_launches_hit, 1, __ATOMIC_RELAXED);
        if (g_uva_launch_strict) {
            __atomic_fetch_add(&g_uva_launches_blocked, 1, __ATOMIC_RELAXED);
            LOG_W("[UVA-LAUNCH-STRICT] REFUSING launch — kernel arg points to UVA memory");
            // 撤销已做的 encrypt swap (释放 tmp_dev)
            if (ctx && (ctx->n_swaps > 0 || ctx->n_restores > 0))
                (void)hook_uva_post_launch_cleanup(ctx, 0);
            return 1;
        }
    }
    return 0;
}


// =============================================================================
// C2.2: post-launch cleanup — 释放 tmp_dev
//   注意: cuMemFree 会 sync (wait 到 stream 完成). 第一版接受这个开销.
//   优化空间: cuMemFreeAsync (CUDA 11+) 可在 stream 上排队 free.
// =============================================================================
CUresult hook_uva_post_launch_cleanup(hook_uva_launch_ctx_t* ctx,
                                      int kernel_submitted)
{
    if (!ctx) return (CUresult)0;

    /* cuLaunchKernel* consumes the parameter values during the real launch
     * call.  Restore application-owned storage before any blocking write-back
     * work, on success and every abort/error path. */
    uva_restore_launch_params(ctx);
    if (ctx->n_swaps <= 0) return (CUresult)0;

    CUresult final_rc = (CUresult)0;
    if (kernel_submitted) {
        for (int k = 0; k < ctx->n_swaps; ++k) {
            hook_uva_swap_t* swap = &ctx->swaps[k];
            uva_shadow_entry_t* e = (uva_shadow_entry_t*)swap->shadow_entry;
            if (!swap->tmp_dev || !e || !swap->writeback_required) continue;

            hook_derive_nonce(swap->writeback_nonce, UVA_NONCE_PREFIX);
            g_in_hook = 1;
            int enc_rc = hook_gpu_gcm_encrypt_stream(
                swap->tmp_dev, swap->size, swap->writeback_nonce,
                swap->writeback_tag, ctx->stream);
            g_in_hook = 0;
            if (enc_rc != 0) {
                LOG_E("[UVA-WRITEBACK] GPU encrypt failed rc=%d", enc_rc);
                __atomic_fetch_add(&g_uva_writebacks_failed, 1, __ATOMIC_RELAXED);
                if (final_rc == 0)
                    final_rc = enc_rc > 0 ? (CUresult)enc_rc : (CUresult)999;
                continue;
            }

            CUdeviceptr backing = (e->kind != 0 && e->real_dev_ptr)
                                ? (CUdeviceptr)e->real_dev_ptr
                                : (CUdeviceptr)e->real;
            g_in_hook = 1;
            CUresult copy_rc = real_cuMemcpyDtoDAsync_uva
                             ? real_cuMemcpyDtoDAsync_uva(
                                   backing, (CUdeviceptr)swap->tmp_dev, swap->size,
                                   (CUstream)ctx->stream)
                             : (CUresult)801;
            g_in_hook = 0;
            if (copy_rc != 0) {
                LOG_E("[UVA-WRITEBACK] ciphertext DtoD failed rc=%d", copy_rc);
                __atomic_fetch_add(&g_uva_writebacks_failed, 1, __ATOMIC_RELAXED);
                if (final_rc == 0) final_rc = copy_rc;
                continue;
            }
            swap->writeback_queued = 1;
        }
    }

    /* Pre-launch DtoD/decrypt, the application kernel, and write-back all use
     * this stream.  Always establish completion before recycling tmp_dev. */
    int sync_ok = 1;
    if (!real_cuStreamSync_uva) {
        LOG_E("[UVA-WRITEBACK] missing cuStreamSynchronize");
        sync_ok = 0;
        if (final_rc == 0) final_rc = (CUresult)801;
    } else {
        g_in_hook = 1;
        CUresult sync_rc = real_cuStreamSync_uva((CUstream)ctx->stream);
        g_in_hook = 0;
        if (sync_rc != 0) {
            LOG_E("[UVA-WRITEBACK] stream sync failed rc=%d", sync_rc);
            sync_ok = 0;
            if (final_rc == 0) final_rc = sync_rc;
        }
    }

    const uint8_t* key = hook_get_key();
    for (int k = 0; k < ctx->n_swaps; ++k) {
        hook_uva_swap_t* swap = &ctx->swaps[k];
        uva_shadow_entry_t* e = (uva_shadow_entry_t*)swap->shadow_entry;
        if (kernel_submitted && swap->writeback_required &&
            sync_ok && swap->writeback_queued && e && key) {
            int decrypt_ok = hook_cpu_aes_gcm_decrypt(
                (uint8_t*)e->real, e->size, key,
                swap->writeback_nonce, swap->writeback_tag);
            if (decrypt_ok == 1) {
                uva_page_unprotect(e->page_range);
                memcpy(e->shadow, e->real, e->size);
                uint8_t verify_tag[UVA_TAG_SIZE];
                if (hook_cpu_aes_gcm_encrypt(
                        (uint8_t*)e->real, e->size, key,
                        swap->writeback_nonce, verify_tag)) {
                    memcpy((uint8_t*)e->real + e->size,
                           verify_tag, UVA_TAG_SIZE);
                    memcpy(e->backing_nonce, swap->writeback_nonce,
                           sizeof(e->backing_nonce));
                    memcpy(e->backing_tag, verify_tag,
                           sizeof(e->backing_tag));
                    e->backing_valid = 1;
                    uva_page_protect_clean(e->page_range);
                    __atomic_fetch_add(&g_uva_writebacks_ok, 1,
                                       __ATOMIC_RELAXED);
                    LOG_D("[UVA-WRITEBACK] shadow=%p size=%zu updated; backing remains ciphertext",
                          e->shadow, e->size);
                } else {
                    memset(e->real, 0, e->size);
                    e->backing_valid = 0;
                    uva_page_mark_dirty(e->page_range);
                    __atomic_fetch_add(&g_uva_writebacks_failed, 1,
                                       __ATOMIC_RELAXED);
                    LOG_E("[UVA-WRITEBACK] CPU re-encrypt failed");
                    if (final_rc == 0) final_rc = (CUresult)999;
                }
            } else {
                memset(e->real, 0, e->size);
                e->backing_valid = 0;
                uva_page_unprotect(e->page_range);
                uva_page_mark_dirty(e->page_range);
                __atomic_fetch_add(&g_uva_writebacks_failed, 1,
                                   __ATOMIC_RELAXED);
                LOG_E("[UVA-WRITEBACK] CPU decrypt/tag verify failed rc=%d",
                      decrypt_ok);
                if (final_rc == 0) final_rc = (CUresult)999;
            }
        } else if (kernel_submitted && swap->writeback_required) {
            if (e) {
                e->backing_valid = 0;
                uva_page_unprotect(e->page_range);
                uva_page_mark_dirty(e->page_range);
            }
            __atomic_fetch_add(&g_uva_writebacks_failed, 1, __ATOMIC_RELAXED);
            if (final_rc == 0) final_rc = (CUresult)999;
        }

        if (swap->tmp_dev && sync_ok) {
            uva_pool_release(swap->tmp_dev, swap->actual_size);
        } else if (swap->tmp_dev) {
            LOG_E("[UVA-WRITEBACK] stream completion unknown; quarantining tmp_dev=%p",
                  swap->tmp_dev);
        }
        if (e) pthread_mutex_unlock(&e->launch_lock);
        swap->tmp_dev = NULL;
        swap->shadow_entry = NULL;
    }
    ctx->n_swaps = 0;
    return final_rc;
}


// =============================================================================
// Hook 入口 (13 个)
//   每个都是: 检查 real → 检查 g_in_hook (hook 内部自调, passthrough) →
//             计数 → 真调
//   无加密, 无副作用.
// =============================================================================

static CUresult HOOK_cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags)
{
    if (!real_cuMemAllocManaged) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAllocManaged(dptr, bytesize, flags);
    uva_hit(UVA_ALLOC_MANAGED, (uint64_t)bytesize);

    // 优先级: STRICT > ENCRYPT > passthrough (STRICT 更保守, 直接拒)
    if (g_uva_strict_managed) {
        __atomic_fetch_add(&g_uva_blocked[UVA_ALLOC_MANAGED], 1, __ATOMIC_RELAXED);
        LOG_W("[UVA-STRICT] BLOCK cuMemAllocManaged (bytes=%lu) → return CUDA_ERROR_NOT_SUPPORTED",
              (unsigned long)bytesize);
        if (dptr) *dptr = 0;
        return (CUresult)801;
    }

    // C2.2: ENCRYPT 模式 — 分配 shadow (host malloc) + real (Managed + 16B tag)
    if (g_uva_encrypt_on && bytesize > 0) {
        // NOTE: 不在此触发 hook_cuda_init — CUKEX 内部会 cudaMallocManaged,
        //   会 recurse 回 HOOK_cuMemAllocManaged. 虽然 g_in_hook 保护, 但实测
        //   会 hang (CUKEX 有 flock 或其它 blocking op). CUKEX init 挪到
        //   uva_do_encrypt_swap 里, 让首次真正 launch 时才触发 (常规路径).

        size_t shadow_map_size = 0;
        void* shadow = uva_page_alloc_shadow(bytesize, &shadow_map_size);
        if (!shadow) {
            CUresult fallback = real_cuMemAllocManaged(dptr, bytesize, flags);
            if (fallback == 0 && dptr)
                uva_obs_add_managed(*dptr, bytesize, flags);
            return fallback;
        }

        CUdeviceptr real = 0;
        // Real 多分 16B 用于 tag; +32 冗余对齐
        g_in_hook = 1;
        CUresult r = real_cuMemAllocManaged(&real, bytesize + UVA_TAG_SIZE + 16, flags);
        g_in_hook = 0;
        if (r != 0 || !real) {
            LOG_E("[UVA-ENCRYPT] cuMemAllocManaged(real) failed rc=%d, fallback passthrough", r);
            uva_page_free_shadow(shadow, shadow_map_size);
            CUresult fallback = real_cuMemAllocManaged(dptr, bytesize, flags);
            if (fallback == 0 && dptr)
                uva_obs_add_managed(*dptr, bytesize, flags);
            return fallback;
        }

        if (!uva_shadow_insert(shadow, (void*)real, NULL, bytesize,
                               /*kind*/0, shadow_map_size)) {
            g_in_hook = 1;
            if (real_cuMemFree_uva) real_cuMemFree_uva(real);
            g_in_hook = 0;
            uva_page_free_shadow(shadow, shadow_map_size);
            CUresult fallback = real_cuMemAllocManaged(dptr, bytesize, flags);
            if (fallback == 0 && dptr)
                uva_obs_add_managed(*dptr, bytesize, flags);
            return fallback;
        }
        __atomic_fetch_add(&g_uva_encrypt_allocs, 1, __ATOMIC_RELAXED);
        LOG_W("[UVA-ENCRYPT] alloc shadow=%p real=%p size=%lu (Managed encrypted)",
              shadow, (void*)real, (unsigned long)bytesize);
        // 返回 shadow (强转成 CUdeviceptr; 值是 host malloc 的地址)
        if (dptr) *dptr = (CUdeviceptr)shadow;
        uva_obs_add_managed((CUdeviceptr)shadow, bytesize, flags);
        return (CUresult)0;
    }

    CUresult result = real_cuMemAllocManaged(dptr, bytesize, flags);
    if (result == 0 && dptr)
        uva_obs_add_managed(*dptr, bytesize, flags);
    return result;
}

// C2.3: cuMemFreeHost 拦截 — 若指针命中 shadow_map (pinned kind), 就双 free.
static CUresult HOOK_cuMemFreeHost(void* p)
{
    if (!real_cuMemFreeHost_uva) return (CUresult)-1;
    if (g_in_hook || !p) return real_cuMemFreeHost_uva(p);

    uva_shadow_entry_t* existing = uva_shadow_lookup(p);
    if (existing && existing->kind == 2)
        return real_cuMemFreeHost_uva(p);

    uva_shadow_entry_t* e = uva_shadow_remove(p);
    if (e) {
        uva_page_remove(e->page_range);
        // 是 pinned shadow (kind=1), 双 free
        g_in_hook = 1;
        if (e->real) real_cuMemFreeHost_uva(e->real);
        if (e->kind == 3) real_cuMemFreeHost_uva(e->shadow);
        g_in_hook = 0;
        if (e->kind == 1)
            uva_page_free_shadow(e->shadow, e->shadow_map_size);
        pthread_mutex_destroy(&e->launch_lock);
        free(e);
        __atomic_fetch_add(&g_uva_encrypt_frees, 1, __ATOMIC_RELAXED);
        LOG_D("[UVA-ENCRYPT-PIN] freeHost shadow=%p (matched, dual-freed)", p);
        uva_obs_remove_host(p);
        return (CUresult)0;
    }
    CUresult result = real_cuMemFreeHost_uva(p);
    if (result == 0) uva_obs_remove_host(p);
    return result;
}

// C2.2: cuMemFree 拦截 — 若指针命中 shadow_map, 就双 free.
static CUresult HOOK_cuMemFree(CUdeviceptr dptr)
{
    if (!real_cuMemFree_uva) return (CUresult)-1;
    if (g_in_hook || dptr == 0) return real_cuMemFree_uva(dptr);

    uva_shadow_entry_t* e = uva_shadow_remove((void*)dptr);
    if (e) {
        uva_page_remove(e->page_range);
        // 是我们分配的 shadow, 双 free
        g_in_hook = 1;
        real_cuMemFree_uva((CUdeviceptr)e->real);
        g_in_hook = 0;
        uva_page_free_shadow(e->shadow, e->shadow_map_size);
        pthread_mutex_destroy(&e->launch_lock);
        free(e);
        __atomic_fetch_add(&g_uva_encrypt_frees, 1, __ATOMIC_RELAXED);
        LOG_D("[UVA-ENCRYPT] free shadow=%p (matched, dual-freed)", (void*)dptr);
        uva_obs_remove_managed(dptr);
        return (CUresult)0;
    }

    // 普通指针, passthrough
    CUresult result = real_cuMemFree_uva(dptr);
    if (result == 0) {
        uva_obs_remove_managed(dptr);
        uva_obs_free_device(dptr, "cuMemFree_v2", NULL, 0);
    }
    return result;
}

static CUresult HOOK_cuMemAlloc(CUdeviceptr* dptr, size_t bytesize)
{
    if (!real_cuMemAlloc_uva) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAlloc_uva(dptr, bytesize);
    CUresult r = real_cuMemAlloc_uva(dptr, bytesize);
    if (r == 0 && dptr && *dptr)
        uva_obs_add_device(*dptr, bytesize, "cuMemAlloc_v2", NULL);
    return r;
}

static CUresult HOOK_cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize,
                                      CUstream stream)
{
    if (!real_cuMemAllocAsync_uva) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAllocAsync_uva(dptr, bytesize, stream);
    CUresult r = real_cuMemAllocAsync_uva(dptr, bytesize, stream);
    if (r == 0 && dptr && *dptr)
        uva_obs_add_device(*dptr, bytesize, "cuMemAllocAsync", stream);
    return r;
}

static CUresult HOOK_cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t bytesize,
                                              void* pool, CUstream stream)
{
    if (!real_cuMemAllocFromPoolAsync_uva) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAllocFromPoolAsync_uva(dptr, bytesize, pool, stream);
    CUresult r = real_cuMemAllocFromPoolAsync_uva(dptr, bytesize, pool, stream);
    if (r == 0 && dptr && *dptr)
        uva_obs_add_device(*dptr, bytesize, "cuMemAllocFromPoolAsync", stream);
    return r;
}

static CUresult HOOK_cuMemFreeAsync(CUdeviceptr dptr, CUstream stream)
{
    if (!real_cuMemFreeAsync_uva) return (CUresult)-1;
    if (g_in_hook || !dptr) return real_cuMemFreeAsync_uva(dptr, stream);
    CUresult r = real_cuMemFreeAsync_uva(dptr, stream);
    if (r == 0) uva_obs_free_device(dptr, "cuMemFreeAsync", stream, 1);
    return r;
}

// CU_MEMHOSTALLOC_DEVICEMAP = 0x02 — mapped pinned (zero-copy)
#define UVA_CU_MEMHOSTALLOC_DEVICEMAP 0x02u

static CUresult HOOK_cuMemHostAlloc(void** pp, size_t bytesize, unsigned int flags)
{
    if (!real_cuMemHostAlloc) return (CUresult)-1;
    if (g_in_hook) return real_cuMemHostAlloc(pp, bytesize, flags);
    if (!pp) return (CUresult)1;
    uva_hit(UVA_HOST_ALLOC, (uint64_t)bytesize);

    if (g_uva_encrypt_on && (flags & UVA_CU_MEMHOSTALLOC_DEVICEMAP) &&
        (!real_cuMemHostGetDevicePointer_v2 || !real_cuMemFreeHost_uva)) {
        if (pp) *pp = NULL;
        LOG_E("[UVA-ENCRYPT-PIN] fail-closed: required mapped helpers unavailable");
        return (CUresult)801;
    }

    // C2.3: ENCRYPT + MAPPED 分支 — pinned zero-copy 场景, 双 pinned 分配
    //   app 得到不暴露 GPU alias 的真实 pinned shadow；隐藏 backing 保持 mapped。
    //   若 flags 无 DEVICEMAP → 走普通 pinned (app 不做 zero-copy), passthrough
    if (g_uva_encrypt_on && bytesize > 0 && (flags & UVA_CU_MEMHOSTALLOC_DEVICEMAP)
        && real_cuMemHostGetDevicePointer_v2) {

        void* shadow = NULL;
        // Preserve the API-visible pinned allocation flags.  The allocation may
        // have a driver alias, but our GetDevicePointer hook never returns it;
        // it returns the ciphertext backing alias instead.
        unsigned int shadow_flags = flags;
        g_in_hook = 1;
        CUresult shadow_rc = real_cuMemHostAlloc(&shadow, bytesize, shadow_flags);
        g_in_hook = 0;
        if (shadow_rc != 0 || !shadow) {
            if (pp) *pp = NULL;
            LOG_E("[UVA-ENCRYPT-PIN] fail-closed: pinned shadow allocation failed rc=%d",
                  shadow_rc);
            return shadow_rc ? shadow_rc : (CUresult)2;
        }

        void* real_pinned = NULL;
        g_in_hook = 1;
        CUresult r = real_cuMemHostAlloc(&real_pinned, bytesize + UVA_TAG_SIZE + 16, flags);
        g_in_hook = 0;
        if (r != 0 || !real_pinned) {
            g_in_hook = 1;
            real_cuMemFreeHost_uva(shadow);
            g_in_hook = 0;
            if (pp) *pp = NULL;
            LOG_E("[UVA-ENCRYPT-PIN] fail-closed: backing allocation failed rc=%d", r);
            return r ? r : (CUresult)2;
        }

        // 拿 real_pinned 的 device pointer
        CUdeviceptr real_dev = 0;
        g_in_hook = 1;
        r = real_cuMemHostGetDevicePointer_v2(&real_dev, real_pinned, 0);
        g_in_hook = 0;
        if (r != 0 || !real_dev) {
            g_in_hook = 1;
            if (real_cuMemFreeHost_uva) real_cuMemFreeHost_uva(real_pinned);
            real_cuMemFreeHost_uva(shadow);
            g_in_hook = 0;
            if (pp) *pp = NULL;
            LOG_E("[UVA-ENCRYPT-PIN] fail-closed: GetDevicePointer failed rc=%d", r);
            return r ? r : (CUresult)999;
        }

        if (!uva_shadow_insert(shadow, real_pinned, (void*)real_dev,
                               bytesize, /*kind*/3, /*shadow_map_size*/0)) {
            g_in_hook = 1;
            if (real_cuMemFreeHost_uva) real_cuMemFreeHost_uva(real_pinned);
            real_cuMemFreeHost_uva(shadow);
            g_in_hook = 0;
            if (pp) *pp = NULL;
            LOG_E("[UVA-ENCRYPT-PIN] fail-closed: registry insertion failed");
            return (CUresult)2;
        }
        __atomic_fetch_add(&g_uva_encrypt_allocs, 1, __ATOMIC_RELAXED);
        LOG_W("[UVA-ENCRYPT-PIN] alloc pinned_shadow=%p real_pinned=%p real_dev=%p size=%lu (MAPPED)",
              shadow, real_pinned, (void*)real_dev, (unsigned long)bytesize);
        if (pp) *pp = shadow;
        uva_obs_add_host(shadow, bytesize, flags, UVA_OBS_PINNED);
        uva_obs_link_device_alias(shadow, real_dev);
        return (CUresult)0;
    }

    CUresult result = real_cuMemHostAlloc(pp, bytesize, flags);
    if (result == 0 && pp)
        uva_obs_add_host(*pp, bytesize, flags, UVA_OBS_PINNED);
    return result;
}

static CUresult HOOK_cuMemHostRegister_v2(void* p, size_t bytesize, unsigned int flags)
{
    if (!real_cuMemHostRegister_v2) return (CUresult)-1;
    if (g_in_hook) return real_cuMemHostRegister_v2(p, bytesize, flags);
    uva_hit(UVA_HOST_REGISTER, (uint64_t)bytesize);
    if (g_uva_encrypt_on && (flags & UVA_CU_MEMHOSTALLOC_DEVICEMAP) &&
        (!real_cuMemHostAlloc || !real_cuMemHostGetDevicePointer_v2 ||
         !real_cuMemHostUnregister || !real_cuMemFreeHost_uva)) {
        LOG_E("[UVA-ENCRYPT-REGISTER] fail-closed: required helpers unavailable");
        return (CUresult)801;
    }
    CUresult result = real_cuMemHostRegister_v2(p, bytesize, flags);
    if (result == 0) {
        uva_obs_add_host(p, bytesize, flags, UVA_OBS_PINNED_REGISTERED);
        if (g_uva_encrypt_on && p && bytesize > 0 &&
            (flags & UVA_CU_MEMHOSTALLOC_DEVICEMAP) &&
            real_cuMemHostAlloc && real_cuMemHostGetDevicePointer_v2) {
            void* real_pinned = NULL;
            CUresult protect_rc = 0;
            g_in_hook = 1;
            CUresult alloc_rc = real_cuMemHostAlloc(
                &real_pinned, bytesize + UVA_TAG_SIZE + 16,
                UVA_CU_MEMHOSTALLOC_DEVICEMAP);
            g_in_hook = 0;
            if (alloc_rc == 0 && real_pinned) {
                CUdeviceptr real_dev = 0;
                g_in_hook = 1;
                CUresult alias_rc = real_cuMemHostGetDevicePointer_v2(
                    &real_dev, real_pinned, 0);
                g_in_hook = 0;
                if (alias_rc == 0 && real_dev &&
                    uva_shadow_insert(p, real_pinned, (void*)real_dev,
                                      bytesize, /*kind*/2, 0)) {
                    __atomic_fetch_add(&g_uva_encrypt_allocs, 1,
                                       __ATOMIC_RELAXED);
                    uva_obs_link_device_alias(p, real_dev);
                    LOG_W("[UVA-ENCRYPT-REGISTER] shadow=%p real_pinned=%p real_dev=%p size=%zu",
                          p, real_pinned, (void*)real_dev, bytesize);
                } else {
                    g_in_hook = 1;
                    if (real_cuMemFreeHost_uva)
                        real_cuMemFreeHost_uva(real_pinned);
                    g_in_hook = 0;
                    protect_rc = alias_rc ? alias_rc : (CUresult)2;
                }
            } else {
                protect_rc = alloc_rc ? alloc_rc : (CUresult)2;
            }
            if (protect_rc != 0) {
                g_in_hook = 1;
                CUresult rollback_rc = real_cuMemHostUnregister
                                     ? real_cuMemHostUnregister(p)
                                     : (CUresult)999;
                g_in_hook = 0;
                uva_obs_remove_host(p);
                LOG_E("[UVA-ENCRYPT-REGISTER] fail-closed rc=%d rollback=%d",
                      protect_rc, rollback_rc);
                return protect_rc;
            }
        }
    }
    return result;
}

static CUresult HOOK_cuMemHostUnregister(void* p)
{
    if (!real_cuMemHostUnregister) return (CUresult)-1;
    if (g_in_hook) return real_cuMemHostUnregister(p);
    uva_hit(UVA_HOST_UNREGISTER, 0);
    uva_shadow_entry_t* registered = g_uva_encrypt_on
                                   ? uva_shadow_lookup(p) : NULL;
    CUresult result = real_cuMemHostUnregister(p);
    if (result == 0) {
        if (registered && registered->kind == 2) {
            uva_shadow_entry_t* removed = uva_shadow_remove(p);
            if (removed) {
                uva_page_remove(removed->page_range);
                g_in_hook = 1;
                if (removed->real && real_cuMemFreeHost_uva)
                    real_cuMemFreeHost_uva(removed->real);
                g_in_hook = 0;
                pthread_mutex_destroy(&removed->launch_lock);
                free(removed);
                __atomic_fetch_add(&g_uva_encrypt_frees, 1,
                                   __ATOMIC_RELAXED);
            }
        }
        uva_obs_remove_host(p);
    }
    return result;
}

static CUresult HOOK_cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int flags)
{
    if (!real_cuMemHostGetDevicePointer_v2) return (CUresult)-1;
    if (g_in_hook) return real_cuMemHostGetDevicePointer_v2(pdptr, p, flags);
    uva_hit(UVA_HOST_GET_DEVICE_PTR, 0);

    // C2.3: 如果 p 是我们分配的 shadow (from HOOK_cuMemHostAlloc), 返回 real_dev_ptr
    if (g_uva_encrypt_on) {
        int protect_attempted = 0;
        CUresult protect_rc = (CUresult)999;
        size_t alias_offset = 0;
        uva_shadow_entry_t* e = uva_shadow_lookup_range(p, 0, &alias_offset);
        if (!e) {
            if (!real_cuMemHostAlloc || !real_cuMemFreeHost_uva) {
                if (pdptr) *pdptr = 0;
                LOG_E("[UVA-ENCRYPT-LAZY-MAP] fail-closed: required helpers unavailable");
                return (CUresult)801;
            }
            // UVA may map a flags=0 pinned allocation lazily. vLLM 0.26 uses
            // this path, so allocation-time DEVICEMAP alone is insufficient.
            uva_obs_match_t observed;
            if (uva_obs_lookup((uintptr_t)p, &observed) &&
                (observed.kind == UVA_OBS_PINNED ||
                 observed.kind == UVA_OBS_PINNED_REGISTERED) &&
                observed.size > 0 && real_cuMemHostAlloc) {
                protect_attempted = 1;
                void* real_pinned = NULL;
                g_in_hook = 1;
                CUresult alloc_rc = real_cuMemHostAlloc(
                    &real_pinned, observed.size + UVA_TAG_SIZE + 16,
                    UVA_CU_MEMHOSTALLOC_DEVICEMAP);
                g_in_hook = 0;
                if (alloc_rc == 0 && real_pinned) {
                    CUdeviceptr real_dev = 0;
                    g_in_hook = 1;
                    CUresult alias_rc = real_cuMemHostGetDevicePointer_v2(
                        &real_dev, real_pinned, 0);
                    g_in_hook = 0;
                    int kind = observed.kind == UVA_OBS_PINNED_REGISTERED ? 2 : 3;
                    if (alias_rc == 0 && real_dev &&
                        uva_shadow_insert((void*)observed.host_base, real_pinned,
                                          (void*)real_dev, observed.size, kind, 0)) {
                        __atomic_fetch_add(&g_uva_encrypt_allocs, 1,
                                           __ATOMIC_RELAXED);
                        uva_obs_link_device_alias((void*)observed.host_base,
                                                  real_dev);
                        e = uva_shadow_lookup_range(p, 0, &alias_offset);
                        LOG_W("[UVA-ENCRYPT-LAZY-MAP] shadow=%p real_pinned=%p real_dev=%p size=%zu kind=%d",
                              (void*)observed.host_base, real_pinned,
                              (void*)real_dev, observed.size, kind);
                        protect_rc = 0;
                    } else {
                        g_in_hook = 1;
                        if (real_cuMemFreeHost_uva)
                            real_cuMemFreeHost_uva(real_pinned);
                        g_in_hook = 0;
                        protect_rc = alias_rc ? alias_rc : (CUresult)2;
                    }
                } else {
                    protect_rc = alloc_rc ? alloc_rc : (CUresult)2;
                }
            }
        }
        if (e && e->kind != 0 && e->real_dev_ptr) {
            CUdeviceptr alias = (CUdeviceptr)((uintptr_t)e->real_dev_ptr +
                                             alias_offset);
            LOG_D("[UVA-ENCRYPT-PIN] GetDevPtr shadow=%p → real_dev=%p (from shadow_map)",
                  p, (void*)alias);
            if (pdptr) *pdptr = alias;
            uva_obs_link_device_alias(p, alias);
            return (CUresult)0;
        }
        if (protect_attempted) {
            if (pdptr) *pdptr = 0;
            LOG_E("[UVA-ENCRYPT-LAZY-MAP] fail-closed rc=%d", protect_rc);
            return protect_rc ? protect_rc : (CUresult)999;
        }
    }

    if (g_uva_strict_getdevptr) {
        __atomic_fetch_add(&g_uva_blocked[UVA_HOST_GET_DEVICE_PTR], 1, __ATOMIC_RELAXED);
        LOG_W("[UVA-STRICT] BLOCK cuMemHostGetDevicePointer (host_ptr=%p) → CUDA_ERROR_NOT_SUPPORTED", p);
        if (pdptr) *pdptr = 0;
        return (CUresult)801;
    }
    CUresult result = real_cuMemHostGetDevicePointer_v2(pdptr, p, flags);
    if (result == 0 && pdptr)
        uva_obs_link_device_alias(p, *pdptr);
    return result;
}

static CUresult HOOK_cuPointerGetAttribute(void* data, int attribute,
                                            CUdeviceptr ptr)
{
    if (!real_cuPointerGetAttribute_uva) return (CUresult)-1;
    if (g_in_hook)
        return real_cuPointerGetAttribute_uva(data, attribute, ptr);

    if (g_uva_encrypt_on && data &&
        attribute == CU_POINTER_ATTRIBUTE_DEVICE_POINTER) {
        size_t offset = 0;
        uva_shadow_entry_t* e =
            uva_shadow_lookup_range((void*)(uintptr_t)ptr, 0, &offset);
        if (e && e->kind != 0 && e->real_dev_ptr) {
            *(CUdeviceptr*)data =
                (CUdeviceptr)((uintptr_t)e->real_dev_ptr + offset);
            __atomic_fetch_add(&g_uva_pointer_alias_rewrites, 1,
                               __ATOMIC_RELAXED);
            LOG_D("[UVA-POINTER-ATTR] shadow=%p offset=%zu -> protected alias=%p",
                  (void*)(uintptr_t)ptr, offset, (void*)*(CUdeviceptr*)data);
            return (CUresult)0;
        }
    }
    return real_cuPointerGetAttribute_uva(data, attribute, ptr);
}

static CUresult HOOK_cuPointerGetAttributes(unsigned int count,
                                             int* attributes, void** data,
                                             CUdeviceptr ptr)
{
    if (!real_cuPointerGetAttributes_uva) return (CUresult)-1;
    if (g_in_hook)
        return real_cuPointerGetAttributes_uva(count, attributes, data, ptr);

    CUresult rc = real_cuPointerGetAttributes_uva(count, attributes, data, ptr);
    if (rc != 0 || !g_uva_encrypt_on || !attributes || !data) return rc;

    size_t offset = 0;
    uva_shadow_entry_t* e =
        uva_shadow_lookup_range((void*)(uintptr_t)ptr, 0, &offset);
    if (!e || e->kind == 0 || !e->real_dev_ptr) return rc;

    for (unsigned int i = 0; i < count; ++i) {
        if (attributes[i] == CU_POINTER_ATTRIBUTE_DEVICE_POINTER && data[i]) {
            *(CUdeviceptr*)data[i] =
                (CUdeviceptr)((uintptr_t)e->real_dev_ptr + offset);
            __atomic_fetch_add(&g_uva_pointer_alias_rewrites, 1,
                               __ATOMIC_RELAXED);
        }
    }
    return rc;
}

static CUresult HOOK_cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count,
                                        int dstDevice, CUstream hStream)
{
    if (!real_cuMemPrefetchAsync) return (CUresult)-1;
    if (g_in_hook) return real_cuMemPrefetchAsync(devPtr, count, dstDevice, hStream);
    uva_hit(UVA_PREFETCH_ASYNC, (uint64_t)count);
    return real_cuMemPrefetchAsync(devPtr, count, dstDevice, hStream);
}

static CUresult HOOK_cuMemAdvise(CUdeviceptr devPtr, size_t count,
                                 unsigned int advice, int device)
{
    if (!real_cuMemAdvise) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAdvise(devPtr, count, advice, device);
    uva_hit(UVA_ADVISE, (uint64_t)count);
    return real_cuMemAdvise(devPtr, count, advice, device);
}

static CUresult HOOK_cuMemAddressReserve(CUdeviceptr* ptr, size_t size,
                                         size_t alignment, CUdeviceptr addr,
                                         unsigned long long flags)
{
    if (!real_cuMemAddressReserve) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAddressReserve(ptr, size, alignment, addr, flags);
    uva_hit(UVA_MEM_ADDRESS_RESERVE, (uint64_t)size);
    CUresult result = real_cuMemAddressReserve(ptr, size, alignment, addr, flags);
    if (result == 0 && ptr)
        uva_obs_vmm_reserve(*ptr, size, alignment, addr, flags);
    return result;
}

static CUresult HOOK_cuMemAddressFree(CUdeviceptr ptr, size_t size)
{
    if (!real_cuMemAddressFree) return (CUresult)-1;
    if (g_in_hook) return real_cuMemAddressFree(ptr, size);
    uva_hit(UVA_MEM_ADDRESS_FREE, (uint64_t)size);
    CUresult result = real_cuMemAddressFree(ptr, size);
    if (result == 0) uva_obs_vmm_address_free(ptr, size);
    return result;
}

static CUresult HOOK_cuMemCreate(unsigned long long* handle, size_t size,
                                 const void* prop,
                                 unsigned long long flags)
{
    if (!real_cuMemCreate) return (CUresult)-1;
    if (g_in_hook) return real_cuMemCreate(handle, size, prop, flags);
    uva_hit(UVA_MEM_CREATE, (uint64_t)size);
    CUresult result = real_cuMemCreate(handle, size, prop, flags);
    if (result == 0 && handle)
        uva_obs_vmm_create((unsigned long long)*handle, size, prop, flags);
    return result;
}

static CUresult HOOK_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                              unsigned long long handle,
                              unsigned long long flags)
{
    if (!real_cuMemMap) return (CUresult)-1;
    if (g_in_hook) return real_cuMemMap(ptr, size, offset, handle, flags);
    uva_hit(UVA_MEM_MAP, (uint64_t)size);
    CUresult result = real_cuMemMap(ptr, size, offset, handle, flags);
    if (result == 0)
        uva_obs_vmm_map(ptr, size, offset, (unsigned long long)handle, flags);
    return result;
}

static CUresult HOOK_cuMemSetAccess(CUdeviceptr ptr, size_t size,
                                    const void* desc, size_t count)
{
    if (!real_cuMemSetAccess) return (CUresult)-1;
    if (g_in_hook) return real_cuMemSetAccess(ptr, size, desc, count);
    uva_hit(UVA_MEM_SET_ACCESS, (uint64_t)size);
    CUresult result = real_cuMemSetAccess(ptr, size, desc, count);
    if (result == 0) uva_obs_vmm_set_access(ptr, size, desc, count);
    return result;
}

static CUresult HOOK_cuMemUnmap(CUdeviceptr ptr, size_t size)
{
    if (!real_cuMemUnmap) return (CUresult)-1;
    if (g_in_hook) return real_cuMemUnmap(ptr, size);
    uva_hit(UVA_MEM_UNMAP, (uint64_t)size);
    CUresult result = real_cuMemUnmap(ptr, size);
    if (result == 0) uva_obs_vmm_unmap(ptr, size);
    return result;
}

static CUresult HOOK_cuMemRelease(unsigned long long handle)
{
    if (!real_cuMemRelease) return (CUresult)-1;
    if (g_in_hook) return real_cuMemRelease(handle);
    uva_hit(UVA_MEM_RELEASE, 0);
    CUresult result = real_cuMemRelease(handle);
    if (result == 0)
        uva_obs_vmm_release((unsigned long long)handle);
    return result;
}

static CUresult HOOK_cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                                  CUdeviceptr srcDevice, CUcontext srcContext,
                                  size_t ByteCount)
{
    if (!real_cuMemcpyPeer) return (CUresult)-1;
    if (g_in_hook) return real_cuMemcpyPeer(dstDevice, dstContext, srcDevice, srcContext, ByteCount);
    uva_hit(UVA_MEMCPY_PEER, (uint64_t)ByteCount);
    return real_cuMemcpyPeer(dstDevice, dstContext, srcDevice, srcContext, ByteCount);
}

static CUresult HOOK_cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                                       CUdeviceptr srcDevice, CUcontext srcContext,
                                       size_t ByteCount, CUstream hStream)
{
    if (!real_cuMemcpyPeerAsync) return (CUresult)-1;
    if (g_in_hook) return real_cuMemcpyPeerAsync(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream);
    uva_hit(UVA_MEMCPY_PEER_ASYNC, (uint64_t)ByteCount);
    return real_cuMemcpyPeerAsync(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream);
}


// =============================================================================
// LD_PRELOAD 直接导出的 shim (hook.ld 的 cu* 通配自动 export)
// =============================================================================
CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags)
{ return HOOK_cuMemAllocManaged(dptr, bytesize, flags); }

// C2.2: cuMemFree 拦截 (LD_PRELOAD shim + dispatch 注册)
CUresult cuMemFree(CUdeviceptr dptr)
{ return HOOK_cuMemFree(dptr); }
CUresult cuMemFree_v2(CUdeviceptr dptr)
{ return HOOK_cuMemFree(dptr); }
CUresult cuMemAlloc(CUdeviceptr* dptr, size_t bytesize)
{ return HOOK_cuMemAlloc(dptr, bytesize); }
CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize)
{ return HOOK_cuMemAlloc(dptr, bytesize); }
CUresult cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream stream)
{ return HOOK_cuMemAllocAsync(dptr, bytesize, stream); }
CUresult cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t bytesize, void* pool, CUstream stream)
{ return HOOK_cuMemAllocFromPoolAsync(dptr, bytesize, pool, stream); }
CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream stream)
{ return HOOK_cuMemFreeAsync(dptr, stream); }

// C2.3: cuMemFreeHost 拦截
CUresult cuMemFreeHost(void* p)
{ return HOOK_cuMemFreeHost(p); }

CUresult cuMemHostAlloc(void** pp, size_t bytesize, unsigned int flags)
{ return HOOK_cuMemHostAlloc(pp, bytesize, flags); }

CUresult cuMemHostRegister_v2(void* p, size_t bytesize, unsigned int flags)
{ return HOOK_cuMemHostRegister_v2(p, bytesize, flags); }
CUresult cuMemHostRegister(void* p, size_t bytesize, unsigned int flags)
{ return HOOK_cuMemHostRegister_v2(p, bytesize, flags); }

CUresult cuMemHostUnregister(void* p)
{ return HOOK_cuMemHostUnregister(p); }

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int flags)
{ return HOOK_cuMemHostGetDevicePointer_v2(pdptr, p, flags); }
CUresult cuMemHostGetDevicePointer(CUdeviceptr* pdptr, void* p, unsigned int flags)
{ return HOOK_cuMemHostGetDevicePointer_v2(pdptr, p, flags); }

CUresult cuPointerGetAttribute(void* data, int attribute,
                               CUdeviceptr ptr)
{ return HOOK_cuPointerGetAttribute(data, attribute, ptr); }

CUresult cuPointerGetAttributes(unsigned int count,
                                int* attributes,
                                void** data, CUdeviceptr ptr)
{ return HOOK_cuPointerGetAttributes(count, attributes, data, ptr); }

CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count, int dstDevice, CUstream hStream)
{ return HOOK_cuMemPrefetchAsync(devPtr, count, dstDevice, hStream); }

CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, unsigned int advice, int device)
{ return HOOK_cuMemAdvise(devPtr, count, advice, device); }

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment,
                             CUdeviceptr addr, unsigned long long flags)
{ return HOOK_cuMemAddressReserve(ptr, size, alignment, addr, flags); }

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size)
{ return HOOK_cuMemAddressFree(ptr, size); }

CUresult cuMemCreate(unsigned long long* handle, size_t size,
                     const void* prop, unsigned long long flags)
{ return HOOK_cuMemCreate(handle, size, prop, flags); }

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  unsigned long long handle, unsigned long long flags)
{ return HOOK_cuMemMap(ptr, size, offset, handle, flags); }

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size,
                        const void* desc, size_t count)
{ return HOOK_cuMemSetAccess(ptr, size, desc, count); }

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size)
{ return HOOK_cuMemUnmap(ptr, size); }

CUresult cuMemRelease(unsigned long long handle)
{ return HOOK_cuMemRelease(handle); }

CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                      CUdeviceptr srcDevice, CUcontext srcContext, size_t ByteCount)
{ return HOOK_cuMemcpyPeer(dstDevice, dstContext, srcDevice, srcContext, ByteCount); }

CUresult cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                           CUdeviceptr srcDevice, CUcontext srcContext,
                           size_t ByteCount, CUstream hStream)
{ return HOOK_cuMemcpyPeerAsync(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream); }


// =============================================================================
// register
// =============================================================================
void hook_uva_register(void)
{
    uva_obs_init();
    uva_page_init();

    // ── 0. env: HOOK_UVA_BACKTRACE=1 打开 caller 栈追踪 ──
    const char* bt_env = getenv("HOOK_UVA_BACKTRACE");
    g_uva_backtrace_on = (bt_env && bt_env[0] == '1') ? 1 : 0;
    const char* bt_max = getenv("HOOK_UVA_BACKTRACE_MAX");
    if (bt_max && bt_max[0]) {
        int v = atoi(bt_max);
        if (v > 0 && v < 100) g_uva_bt_max = v;
    }
    if (g_uva_backtrace_on) {
        LOG_I("uva backtrace ON (每 API 最多打 %d 次栈到 stderr)", g_uva_bt_max);
    }

    // ── env: HOOK_UVA_STRICT / _GETDEVPTR / _MANAGED ──
    //   HOOK_UVA_STRICT=1 是总开关, 打开则 GetDevPtr + Managed 都拦.
    //   HOOK_UVA_STRICT_GETDEVPTR=1 / _MANAGED=1 可单独细粒度控制.
    const char* strict     = getenv("HOOK_UVA_STRICT");
    const char* strict_gdp = getenv("HOOK_UVA_STRICT_GETDEVPTR");
    const char* strict_mgd = getenv("HOOK_UVA_STRICT_MANAGED");
    int master_on = (strict && strict[0] == '1') ? 1 : 0;
    g_uva_strict_getdevptr = master_on || (strict_gdp && strict_gdp[0] == '1');
    g_uva_strict_managed   = master_on || (strict_mgd && strict_mgd[0] == '1');
    if (g_uva_strict_getdevptr || g_uva_strict_managed) {
        LOG_W("uva STRICT MODE: getdevptr=%d managed=%d — 命中的 API 将返回 CUDA_ERROR_NOT_SUPPORTED (100)",
              g_uva_strict_getdevptr, g_uva_strict_managed);
    }

    // ── C2.1 env: HOOK_UVA_LAUNCH_SCAN / _STRICT ──
    //   SCAN=1: 每次 kernel launch 扫 args, 只计数
    //   STRICT=1: 命中 UVA arg 时 refuse launch (implies SCAN)
    const char* lsc = getenv("HOOK_UVA_LAUNCH_SCAN");
    const char* lst = getenv("HOOK_UVA_LAUNCH_STRICT");
    const char* lta = getenv("HOOK_UVA_TRACE_ARGS");
    const char* lsd = getenv("HOOK_UVA_SCAN_DEVICE");
    const char* dump_dir = getenv("HOOK_UVA_DUMP_DIR");
    const char* provenance_dir = getenv("HOOK_UVA_PROVENANCE_DIR");
    int launch_strict = (lst && lst[0] == '1') ? 1 : 0;
    int launch_scan   = launch_strict || ((lsc && lsc[0] == '1') ? 1 : 0) ||
                        (dump_dir && dump_dir[0]) ||
                        (provenance_dir && provenance_dir[0]);
    g_uva_launch_scan_on = launch_scan;
    g_uva_launch_strict  = launch_strict;
    g_uva_launch_trace_args = (lta && lta[0] == '1') ? 1 : 0;
    g_uva_scan_device = (lsd && lsd[0] == '1') ? 1 : 0;
    const char* max_params = getenv("HOOK_UVA_MAX_PARAMS");
    if (max_params && max_params[0]) {
        long v = strtol(max_params, NULL, 10);
        if (v >= 1 && v <= 4096) g_uva_max_params = (int)v;
        else LOG_W("HOOK_UVA_MAX_PARAMS='%s' invalid; using %d",
                   max_params, g_uva_max_params);
    }
    const char* policy = getenv("HOOK_UVA_ACCESS_POLICY");
    if (policy && !strcasecmp(policy, "audit"))
        g_uva_policy_mode = UVA_POLICY_AUDIT;
    else if (policy && !strcasecmp(policy, "enforce"))
        g_uva_policy_mode = UVA_POLICY_ENFORCE;
    else if (policy && policy[0] && strcasecmp(policy, "off"))
        LOG_W("HOOK_UVA_ACCESS_POLICY='%s' invalid; using off", policy);
    if (launch_scan) {
        LOG_W("uva LAUNCH SCAN ON (strict=%d max_params=%d) — 每次 kernel launch 扫 UVA arg%s",
              launch_strict, g_uva_max_params,
              launch_strict ? "; 命中 refuse" : "");
    }
    LOG_I("uva access policy=%s (skeleton has no trusted rules; UNKNOWN remains RW)",
          g_uva_policy_mode == UVA_POLICY_ENFORCE ? "enforce" :
          g_uva_policy_mode == UVA_POLICY_AUDIT ? "audit" : "off");

    // ── C2.2 env: HOOK_UVA_ENCRYPT=1 开启 Managed 加密流水线 ──
    const char* enc = getenv("HOOK_UVA_ENCRYPT");
    g_uva_encrypt_on = (enc && enc[0] == '1') ? 1 : 0;
    if (g_uva_encrypt_on) {
        LOG_W("uva ENCRYPT MODE ON — HOOK_cuMemAllocManaged 将返回 shadow, launch 时透明加密");
        // ENCRYPT 隐式开启 launch scanner (需要在 launch 前 detect shadow 并 swap)
        if (!g_uva_launch_scan_on) {
            g_uva_launch_scan_on = 1;
            LOG_W("uva ENCRYPT 隐式启用 LAUNCH_SCAN=1 (以便 launch 时识别 shadow → swap)");
        }
    }

    // ── 1. dlsym real_* (若不存在则该 API 不注册, 但 shim 会 return -1) ──
    real_cuMemAllocManaged            = (cuMemAllocManaged_func)            hook_resolve_cuda_symbol("cuMemAllocManaged");
    real_cuMemHostAlloc               = (cuMemHostAlloc_func)               hook_resolve_cuda_symbol("cuMemHostAlloc");

    real_cuMemHostRegister_v2         = (cuMemHostRegister_v2_func)         hook_resolve_cuda_symbol("cuMemHostRegister_v2");
    if (!real_cuMemHostRegister_v2)
        real_cuMemHostRegister_v2     = (cuMemHostRegister_v2_func)         hook_resolve_cuda_symbol("cuMemHostRegister");

    real_cuMemHostUnregister          = (cuMemHostUnregister_func)          hook_resolve_cuda_symbol("cuMemHostUnregister");

    real_cuMemHostGetDevicePointer_v2 = (cuMemHostGetDevicePointer_v2_func) hook_resolve_cuda_symbol("cuMemHostGetDevicePointer_v2");
    if (!real_cuMemHostGetDevicePointer_v2)
        real_cuMemHostGetDevicePointer_v2 = (cuMemHostGetDevicePointer_v2_func) hook_resolve_cuda_symbol("cuMemHostGetDevicePointer");

    real_cuMemPrefetchAsync           = (cuMemPrefetchAsync_func)           hook_resolve_cuda_symbol("cuMemPrefetchAsync");
    real_cuMemAdvise                  = (cuMemAdvise_func)                  hook_resolve_cuda_symbol("cuMemAdvise");
    real_cuMemAddressReserve          = (cuMemAddressReserve_func)          hook_resolve_cuda_symbol("cuMemAddressReserve");
    real_cuMemAddressFree             = (cuMemAddressFree_func)             hook_resolve_cuda_symbol("cuMemAddressFree");
    real_cuMemCreate                  = (cuMemCreate_func)                  hook_resolve_cuda_symbol("cuMemCreate");
    real_cuMemMap                     = (cuMemMap_func)                     hook_resolve_cuda_symbol("cuMemMap");
    real_cuMemSetAccess               = (cuMemSetAccess_func)               hook_resolve_cuda_symbol("cuMemSetAccess");
    real_cuMemUnmap                   = (cuMemUnmap_func)                   hook_resolve_cuda_symbol("cuMemUnmap");
    real_cuMemRelease                 = (cuMemRelease_func)                 hook_resolve_cuda_symbol("cuMemRelease");
    real_cuMemcpyPeer                 = (cuMemcpyPeer_func)                 hook_resolve_cuda_symbol("cuMemcpyPeer");
    real_cuMemcpyPeerAsync            = (cuMemcpyPeerAsync_func)            hook_resolve_cuda_symbol("cuMemcpyPeerAsync");

    // ── C2.1: launch scanner 用的 helper 函数 ──
    real_cuFuncGetParamInfo_uva       = (cuFuncGetParamInfo_func)           hook_resolve_cuda_symbol("cuFuncGetParamInfo");
    real_cuKernelGetParamInfo_uva     = (cuKernelGetParamInfo_func)         hook_resolve_cuda_symbol("cuKernelGetParamInfo");
    real_cuFuncGetName_uva            = (cuFuncGetName_func)                hook_resolve_cuda_symbol("cuFuncGetName");
    real_cuKernelGetName_uva          = (cuKernelGetName_func)              hook_resolve_cuda_symbol("cuKernelGetName");
    real_cuPointerGetAttribute_uva    = (cuPointerGetAttribute_func)        hook_resolve_cuda_symbol("cuPointerGetAttribute_v2");
    if (!real_cuPointerGetAttribute_uva)
        real_cuPointerGetAttribute_uva = (cuPointerGetAttribute_func)       hook_resolve_cuda_symbol("cuPointerGetAttribute");
    real_cuPointerGetAttributes_uva   = (cuPointerGetAttributes_func)       hook_resolve_cuda_symbol("cuPointerGetAttributes");
    uva_obs_set_pointer_attr_fn(real_cuPointerGetAttribute_uva);

    // ── C2.2: 加密流水线用 ──
    real_cuMemFree_uva                = (cuMemFree_func)                    hook_resolve_cuda_symbol("cuMemFree_v2");
    if (!real_cuMemFree_uva)
        real_cuMemFree_uva            = (cuMemFree_func)                    hook_resolve_cuda_symbol("cuMemFree");
    real_cuMemAlloc_uva               = (cuMemAlloc_func)                   hook_resolve_cuda_symbol("cuMemAlloc_v2");
    if (!real_cuMemAlloc_uva)
        real_cuMemAlloc_uva           = (cuMemAlloc_func)                   hook_resolve_cuda_symbol("cuMemAlloc");
    real_cuMemAllocAsync_uva          = (cuMemAllocAsync_func)              hook_resolve_cuda_symbol("cuMemAllocAsync");
    real_cuMemAllocFromPoolAsync_uva  = (cuMemAllocFromPoolAsync_func)      hook_resolve_cuda_symbol("cuMemAllocFromPoolAsync");
    real_cuMemFreeAsync_uva           = (cuMemFreeAsync_func)               hook_resolve_cuda_symbol("cuMemFreeAsync");
    real_cuStreamSync_uva             = (cuStreamSynchronize_func)          hook_resolve_cuda_symbol("cuStreamSynchronize");
    real_cuMemcpyDtoDAsync_uva        = (cuMemcpyDtoDAsync_func)            hook_resolve_cuda_symbol("cuMemcpyDtoDAsync_v2");
    if (!real_cuMemcpyDtoDAsync_uva)
        real_cuMemcpyDtoDAsync_uva    = (cuMemcpyDtoDAsync_func)            hook_resolve_cuda_symbol("cuMemcpyDtoDAsync");
    real_cuMemcpyDtoH_uva             = (cuMemcpyDtoH_func)                 hook_resolve_cuda_symbol("cuMemcpyDtoH_v2");
    if (!real_cuMemcpyDtoH_uva)
        real_cuMemcpyDtoH_uva         = (cuMemcpyDtoH_func)                 hook_resolve_cuda_symbol("cuMemcpyDtoH");
    uva_obs_set_snapshot_fn(real_cuMemcpyDtoH_uva);
    // C2.3: cuMemFreeHost 用于清 pinned shadow
    real_cuMemFreeHost_uva            = (cuMemFreeHost_func)                hook_resolve_cuda_symbol("cuMemFreeHost");

    LOG_D("uva real funcs resolved:");
    LOG_D("  AllocManaged=%p HostAlloc=%p HostReg=%p HostGetDevPtr=%p",
          (void*)real_cuMemAllocManaged, (void*)real_cuMemHostAlloc,
          (void*)real_cuMemHostRegister_v2, (void*)real_cuMemHostGetDevicePointer_v2);
    LOG_D("  Prefetch=%p Advise=%p",
          (void*)real_cuMemPrefetchAsync, (void*)real_cuMemAdvise);
    LOG_D("  MemCreate=%p MemMap=%p MemSetAccess=%p",
          (void*)real_cuMemCreate, (void*)real_cuMemMap, (void*)real_cuMemSetAccess);
    LOG_D("  Peer=%p PeerAsync=%p",
          (void*)real_cuMemcpyPeer, (void*)real_cuMemcpyPeerAsync);

    // ── 2. 注册到 dispatch (libcuda 内部 cuGetProcAddress 也命中) ──
    #define REG_IF(name, real_var, hook_fn) \
        do { if (real_var) hook_register_symbol(name, (void**)&(real_var), (void*)(hook_fn)); } while (0)

    REG_IF("cuMemAllocManaged",              real_cuMemAllocManaged,              HOOK_cuMemAllocManaged);
    REG_IF("cuMemHostAlloc",                 real_cuMemHostAlloc,                 HOOK_cuMemHostAlloc);
    REG_IF("cuMemHostRegister_v2",           real_cuMemHostRegister_v2,           HOOK_cuMemHostRegister_v2);
    REG_IF("cuMemHostRegister",              real_cuMemHostRegister_v2,           HOOK_cuMemHostRegister_v2);
    REG_IF("cuMemHostUnregister",            real_cuMemHostUnregister,            HOOK_cuMemHostUnregister);
    REG_IF("cuMemHostGetDevicePointer_v2",   real_cuMemHostGetDevicePointer_v2,   HOOK_cuMemHostGetDevicePointer_v2);
    REG_IF("cuMemHostGetDevicePointer",      real_cuMemHostGetDevicePointer_v2,   HOOK_cuMemHostGetDevicePointer_v2);
    REG_IF("cuPointerGetAttribute",          real_cuPointerGetAttribute_uva,      HOOK_cuPointerGetAttribute);
    REG_IF("cuPointerGetAttribute_v2",       real_cuPointerGetAttribute_uva,      HOOK_cuPointerGetAttribute);
    REG_IF("cuPointerGetAttributes",         real_cuPointerGetAttributes_uva,     HOOK_cuPointerGetAttributes);
    REG_IF("cuMemPrefetchAsync",             real_cuMemPrefetchAsync,             HOOK_cuMemPrefetchAsync);
    REG_IF("cuMemAdvise",                    real_cuMemAdvise,                    HOOK_cuMemAdvise);
    REG_IF("cuMemAddressReserve",            real_cuMemAddressReserve,            HOOK_cuMemAddressReserve);
    REG_IF("cuMemAddressFree",               real_cuMemAddressFree,               HOOK_cuMemAddressFree);
    REG_IF("cuMemCreate",                    real_cuMemCreate,                    HOOK_cuMemCreate);
    REG_IF("cuMemMap",                       real_cuMemMap,                       HOOK_cuMemMap);
    REG_IF("cuMemSetAccess",                 real_cuMemSetAccess,                 HOOK_cuMemSetAccess);
    REG_IF("cuMemUnmap",                     real_cuMemUnmap,                     HOOK_cuMemUnmap);
    REG_IF("cuMemRelease",                   real_cuMemRelease,                   HOOK_cuMemRelease);
    REG_IF("cuMemcpyPeer",                   real_cuMemcpyPeer,                   HOOK_cuMemcpyPeer);
    REG_IF("cuMemcpyPeerAsync",              real_cuMemcpyPeerAsync,              HOOK_cuMemcpyPeerAsync);

    // C2.2: cuMemFree 注册 (用于清 shadow_map)
    REG_IF("cuMemFree",                      real_cuMemFree_uva,                  HOOK_cuMemFree);
    REG_IF("cuMemFree_v2",                   real_cuMemFree_uva,                  HOOK_cuMemFree);
    REG_IF("cuMemAlloc",                     real_cuMemAlloc_uva,                 HOOK_cuMemAlloc);
    REG_IF("cuMemAlloc_v2",                  real_cuMemAlloc_uva,                 HOOK_cuMemAlloc);
    REG_IF("cuMemAllocAsync",                real_cuMemAllocAsync_uva,            HOOK_cuMemAllocAsync);
    REG_IF("cuMemAllocFromPoolAsync",        real_cuMemAllocFromPoolAsync_uva,    HOOK_cuMemAllocFromPoolAsync);
    REG_IF("cuMemFreeAsync",                 real_cuMemFreeAsync_uva,             HOOK_cuMemFreeAsync);
    // C2.3: cuMemFreeHost 注册
    REG_IF("cuMemFreeHost",                  real_cuMemFreeHost_uva,              HOOK_cuMemFreeHost);

    #undef REG_IF

    LOG_I("uva hook registered (dry-run: passthrough + count + first-hit WARN)");
}

void hook_uva_page_install_after_signals(void)
{
    uva_page_install_handler();
}


// =============================================================================
// dump SUMMARY
// =============================================================================
void hook_uva_dump(FILE* out)
{
    if (!out) out = stderr;
    fprintf(out, "\n════════════ UVA / UM / VMM LEAK STATS ════════════\n");
    fprintf(out, "  (dry-run: 拦截但不加密, 仅计数. 非零项 = 潜在 leak 路径)\n\n");

    uint64_t total_count = 0, total_bytes = 0, total_blocked = 0;
    int shown = 0;
    for (int i = 0; i < UVA_NUM_APIS; ++i) {
        uint64_t c = __atomic_load_n(&g_uva_count[i], __ATOMIC_RELAXED);
        uint64_t b = __atomic_load_n(&g_uva_bytes[i], __ATOMIC_RELAXED);
        uint64_t bl = __atomic_load_n(&g_uva_blocked[i], __ATOMIC_RELAXED);
        if (c == 0) continue;
        if (bl > 0) {
            fprintf(out, "  %-34s  calls=%-8lu  bytes=%-12lu  blocked=%lu (STRICT)\n",
                    g_uva_names[i], (unsigned long)c, (unsigned long)b, (unsigned long)bl);
        } else {
            fprintf(out, "  %-34s  calls=%-8lu  bytes=%lu\n",
                    g_uva_names[i], (unsigned long)c, (unsigned long)b);
        }
        total_count += c;
        total_bytes += b;
        total_blocked += bl;
        shown++;
    }
    // C2.1 launch scanner stats
    uint64_t ls  = __atomic_load_n(&g_uva_launches_scanned, __ATOMIC_RELAXED);
    uint64_t lh  = __atomic_load_n(&g_uva_launches_hit,     __ATOMIC_RELAXED);
    uint64_t lb  = __atomic_load_n(&g_uva_launches_blocked, __ATOMIC_RELAXED);
    uint64_t am  = __atomic_load_n(&g_uva_args_hit_managed, __ATOMIC_RELAXED);
    uint64_t ap  = __atomic_load_n(&g_uva_args_hit_mapped,  __ATOMIC_RELAXED);
    if (ls > 0 || lh > 0 || lb > 0) {
        fprintf(out, "\n  [LAUNCH SCAN]  scanned=%lu  hit=%lu  blocked=%lu  (args: managed=%lu mapped=%lu)\n",
                (unsigned long)ls, (unsigned long)lh, (unsigned long)lb,
                (unsigned long)am, (unsigned long)ap);
        shown++;
    }

    // C2.2 encrypt stats
    uint64_t ea = __atomic_load_n(&g_uva_encrypt_allocs,   __ATOMIC_RELAXED);
    uint64_t ef = __atomic_load_n(&g_uva_encrypt_frees,    __ATOMIC_RELAXED);
    uint64_t el = __atomic_load_n(&g_uva_encrypt_launches, __ATOMIC_RELAXED);
    uint64_t wo = __atomic_load_n(&g_uva_writebacks_ok,     __ATOMIC_RELAXED);
    uint64_t wf = __atomic_load_n(&g_uva_writebacks_failed, __ATOMIC_RELAXED);
    if (ea > 0 || ef > 0 || el > 0 || wo > 0 || wf > 0) {
        fprintf(out, "  [ENCRYPT]      allocs=%lu  frees=%lu  encrypted_launches=%lu  writeback_ok=%lu  writeback_failed=%lu\n",
                (unsigned long)ea, (unsigned long)ef, (unsigned long)el,
                (unsigned long)wo, (unsigned long)wf);
        shown++;
    }

    uint64_t policy_unknown = __atomic_load_n(&g_uva_policy_unknown,
                                               __ATOMIC_RELAXED);
    uint64_t policy_read = __atomic_load_n(&g_uva_policy_read,
                                            __ATOMIC_RELAXED);
    uint64_t policy_skipped = __atomic_load_n(&g_uva_policy_writeback_skipped,
                                               __ATOMIC_RELAXED);
    uint64_t alias_rewrites = __atomic_load_n(&g_uva_pointer_alias_rewrites,
                                               __ATOMIC_RELAXED);
    uint64_t cache_hits = __atomic_load_n(&g_uva_param_cache_hits,
                                          __ATOMIC_RELAXED);
    uint64_t cache_misses = __atomic_load_n(&g_uva_param_cache_misses,
                                            __ATOMIC_RELAXED);
    uint64_t cache_invalidations = __atomic_load_n(
        &g_uva_param_cache_invalidations, __ATOMIC_RELAXED);
    fprintf(out,
            "  [POLICY]       mode=%s max_params=%d unknown=%lu read=%lu writeback_skipped=%lu alias_rewrites=%lu\n"
            "  [PARAM CACHE]  hits=%lu misses=%lu invalidations=%lu\n",
            g_uva_policy_mode == UVA_POLICY_ENFORCE ? "enforce" :
            g_uva_policy_mode == UVA_POLICY_AUDIT ? "audit" : "off",
            g_uva_max_params, (unsigned long)policy_unknown,
            (unsigned long)policy_read, (unsigned long)policy_skipped,
            (unsigned long)alias_rewrites, (unsigned long)cache_hits,
            (unsigned long)cache_misses, (unsigned long)cache_invalidations);

    uint64_t page_reuses = __atomic_load_n(&g_uva_page_clean_reuses,
                                            __ATOMIC_RELAXED);
    unsigned long long page_faults = uva_page_fault_count();
    if (page_reuses > 0 || page_faults > 0) {
        fprintf(out, "  [PAGE TRACK]   write_faults=%llu  clean_backing_reuses=%lu\n",
                page_faults, (unsigned long)page_reuses);
        shown++;
    }

    // C2.2/C2.3 tmp_dev pool stats
    uint64_t pa = __atomic_load_n(&g_uva_pool_acquired,   __ATOMIC_RELAXED);
    uint64_t ph = __atomic_load_n(&g_uva_pool_hits,       __ATOMIC_RELAXED);
    uint64_t pm = __atomic_load_n(&g_uva_pool_misses,     __ATOMIC_RELAXED);
    uint64_t pr = __atomic_load_n(&g_uva_pool_released,   __ATOMIC_RELAXED);
    uint64_t pf = __atomic_load_n(&g_uva_pool_freed_real, __ATOMIC_RELAXED);
    uint64_t po = __atomic_load_n(&g_uva_pool_oversize,   __ATOMIC_RELAXED);
    if (pa > 0 || pr > 0) {
        double hit_rate = pa > 0 ? 100.0 * (double)ph / (double)pa : 0.0;
        fprintf(out, "  [POOL]         acquired=%lu  hits=%lu (%.1f%%)  misses=%lu  oversize=%lu  released=%lu  freed_real=%lu\n",
                (unsigned long)pa, (unsigned long)ph, hit_rate,
                (unsigned long)pm, (unsigned long)po,
                (unsigned long)pr, (unsigned long)pf);
        shown++;
    }

    if (shown == 0) {
        fprintf(out, "  (无 UVA/UM/VMM 相关 API 被调用 — 应用可能不走这些路径)\n");
    } else {
        fprintf(out, "  ─────────────────────────────────────────────────\n");
        if (total_blocked > 0) {
            fprintf(out, "  %-34s  calls=%-8lu  bytes=%-12lu  blocked=%lu\n",
                    "TOTAL", (unsigned long)total_count, (unsigned long)total_bytes,
                    (unsigned long)total_blocked);
        } else {
            fprintf(out, "  %-34s  calls=%-8lu  bytes=%lu\n",
                    "TOTAL", (unsigned long)total_count, (unsigned long)total_bytes);
        }
    }
    fprintf(out, "════════════════════════════════════════════════════\n");
    uva_obs_dump_summary(out);
    fflush(out);
}
