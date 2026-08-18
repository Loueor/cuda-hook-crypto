// hook/hook_kernels.cu — AES-GCM 多 block 树形归约版
//
// ★ Step 1 修改:支持 uint64_t data_len(可处理 > 4GB 的 buffer)
//   - 公共 API 的 data_len: uint32_t → uint64_t
//   - kernel 内部字节偏移升 64-bit (base / chunk_byte_start 等)
//   - 计数类 (num_chunks/K_full/gid) 仍用 uint32_t (64GB 内不溢出)
//   - GCM 协议 CTR 计数器仍是 32-bit (上限 ~64GB / key,符合 NIST SP 800-38D)
//
// 数据流 (encrypt):
//   1. kernel_ctr_xor                  <<<num_data_blocks/256, 256>>>   in-place CTR
//   2. kernel_ghash_phase1_chunk       <<<num_chunks, 32>>>             每 chunk → 1 partial
//   3. kernel_ghash_combine_layer      <<<ceil(K_L/32), 32>>>           每层归约
//   4. kernel_gcm_finalize_tag         <<<1, 1>>>                       length block + EK(J0)
//
// 数据流 (decrypt):
//   1-3. 同上但作用在 ciphertext 上 → computed_tag
//   4. kernel_gcm_finalize_verify      <<<1, 1>>>                       与 expected 比对
//   5. kernel_ctr_xor                                                    in-place 解密
//
// 所有 kernel launch 到同一 user stream,靠 stream 顺序保证 ordering。
// 数据 < 16 KB 时走单 warp 快速路径,省 launch 开销。

#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <aes/aes_gcm_128/device_aes_gcm.cuh>

// ── CUKEX 原语接口 (实现在 hook_cukex_primitive.cpp) ──
//   校验 + 派生, 产出两份同值 AES-128 主密钥:
//     out_key[16]      : host 侧那份 (给 CPU 链路 / hook_get_key 返回)
//     *out_aes_key_d   : GPU 显存里 device 派生那份的指针 (留给 GPU 展开轮密钥,
//                        调用方用完 cudaFree). 失败时为 NULL.
//   返回 0 成功; 非 0 失败 (校验不过 / 握手失败).
extern "C" int cukex_derive_key(uint8_t out_key[16], void** out_aes_key_d);

// 原语产出的 host 侧密钥缓存 (hook_get_key 返回它; init 时填充一次).
static uint8_t g_cukex_host_key[16];

// 进程内 init 互斥锁: 保证多线程并发首次调用时, 原语只跑一次.
//   (flock 管进程间; 这把锁管进程内. 见 hook_cuda_init.)
static pthread_mutex_t g_init_mutex = PTHREAD_MUTEX_INITIALIZER;

#define CHUNK_SIZE_BLOCKS      64                                // 64 * 16B = 1 KB / chunk
#define CHUNK_SIZE_BYTES       (CHUNK_SIZE_BLOCKS * 16)
#define MAX_COMBINE_LAYERS     6                                 // 覆盖到 ~1 GB
#define SINGLE_WARP_THRESHOLD  (16 * 1024)                       // 数据 < 16 KB 走单 warp
#define POOL_SLOTS             64
#define SLOT_BYTES             16
// 反插桩: 每个解密调用的"被变形块偏移列表"上 GPU 用的 slot 大小.
//   ★ 必须 >= hook_cubin_meta.h 的 MAX_PATCHED_BLOCKS_PER_SEG(=32) * 4.
//   这里不 include meta.h (避免 CUDA 类型冲突), 硬编码 32 并加静态校验注释:
//   若改了 meta.h 的上限, 这里也要同步改.
#define MAX_PATCHED_BLOCKS_PER_SEG_KCU  32
#define PATCHED_SLOT_BYTES     (MAX_PATCHED_BLOCKS_PER_SEG_KCU * 4)

static uint32_t* g_d_rk_ptr             = nullptr;
static uint32_t  g_h_rk[AES128_RK_WORDS];
static int       g_initialized          = 0;
static CUcontext g_init_ctx             = nullptr;

// Embedded standalone cubin for the Driver-only decrypt hot path.
extern "C" unsigned char g_decrypt_cubin[];
extern "C" unsigned int  g_decrypt_cubin_len;
extern "C" __thread int  g_in_hook;

static CUmodule   g_drv_dec_module          = nullptr;
static CUfunction g_drv_deinstrument        = nullptr;
static CUfunction g_drv_ctr                 = nullptr;
static CUfunction g_drv_ghash_phase1        = nullptr;
static CUfunction g_drv_ghash_combine       = nullptr;
static CUfunction g_drv_finalize_verify     = nullptr;
static CUfunction g_drv_singlewarp_verify   = nullptr;

static void drv_guard_enter(int* previous)
{
    *previous = g_in_hook;
    g_in_hook = 1;
}

static void drv_guard_leave(int previous)
{
    g_in_hook = previous;
}

static CUresult drv_launch(CUfunction f,
                           unsigned int gx, unsigned int gy, unsigned int gz,
                           unsigned int bx, unsigned int by, unsigned int bz,
                           unsigned int shmem, CUstream stream, void** params)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuLaunchKernel(f, gx, gy, gz, bx, by, bz,
                                 shmem, stream, params, nullptr);
    drv_guard_leave(previous);
    return rc;
}

static CUresult drv_mem_alloc(void** out, size_t bytes)
{
    CUdeviceptr p = 0;
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuMemAlloc(&p, bytes);
    drv_guard_leave(previous);
    *out = (void*)(uintptr_t)p;
    return rc;
}

static CUresult drv_mem_alloc_async(void** out, size_t bytes, CUstream stream)
{
    CUdeviceptr p = 0;
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuMemAllocAsync(&p, bytes, stream);
    drv_guard_leave(previous);
    *out = (void*)(uintptr_t)p;
    return rc;
}

static CUresult drv_memcpy_htod_async(void* dst, const void* src, size_t bytes,
                                      CUstream stream)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuMemcpyHtoDAsync((CUdeviceptr)(uintptr_t)dst, src, bytes, stream);
    drv_guard_leave(previous);
    return rc;
}

static CUresult drv_memcpy_dtoh_async(void* dst, const void* src, size_t bytes,
                                      CUstream stream)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuMemcpyDtoHAsync(dst, (CUdeviceptr)(uintptr_t)src, bytes, stream);
    drv_guard_leave(previous);
    return rc;
}

static CUresult drv_event_create(CUevent* event)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuEventCreate(event, CU_EVENT_DISABLE_TIMING);
    drv_guard_leave(previous);
    return rc;
}

static CUresult drv_stream_wait_event(CUstream stream, CUevent event)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuStreamWaitEvent(stream, event, 0);
    drv_guard_leave(previous);
    return rc;
}

static CUresult drv_event_record(CUevent event, CUstream stream)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuEventRecord(event, stream);
    drv_guard_leave(previous);
    return rc;
}

static CUresult drv_mem_free_async(void* ptr, CUstream stream)
{
    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuMemFreeAsync((CUdeviceptr)(uintptr_t)ptr, stream);
    drv_guard_leave(previous);
    return rc;
}

// Opt-in diagnostics for the cubin decrypt path. Keep these independent of
// the normal log level so a stalled CUDA call can be identified precisely.
static int g_cubin_decrypt_trace = -1;
static int cubin_decrypt_trace_enabled(void)
{
    if (g_cubin_decrypt_trace < 0) {
        const char* v = getenv("HOOK_CUBIN_DECRYPT_TRACE");
        g_cubin_decrypt_trace = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return g_cubin_decrypt_trace;
}
#define KDEC_TRACE(fmt, ...) do {                                      \
    if (cubin_decrypt_trace_enabled()) {                               \
        fprintf(stderr, "[DEC-TRACE/KERNELS] " fmt "\n", ##__VA_ARGS__); \
        fflush(stderr);                                                \
    }                                                                  \
} while (0)

// ── ★ 专用解密流 (异步解密排序的基石) ──
//   所有 GPU 解密都排在这一条流上, 而不是 app 的 launch 流。好处:
//     1) 单流 in-order → 段/ nonce-tag slot 复用天然被前序解密序化, 不会 lap ring。
//     2) 在这条【自己拥有】的流上 cuEventRecord, event 语义干净 = "解密完成",
//        不被 app 排在其它流上的无关 work 拖累。
//   用 runtime API 创建, 绑定 primary ctx (与解密 kernel 同 ctx), 跨线程可见。
//   cudaStreamNonBlocking: 不与默认流隐式同步。
static cudaStream_t g_decrypt_stream    = nullptr;

// ── Force-single-warp toggle ───────────────────────────────────────────────
static int       g_force_singlewarp     = 0;

extern "C" void hook_gcm_set_force_singlewarp(int v) {
    g_force_singlewarp = v ? 1 : 0;
    fprintf(stderr, "[GHASH] force_singlewarp = %d\n", g_force_singlewarp);
    fflush(stderr);
}
// ── ★ 多线程安全: slot 池改为 thread-local (每线程私有一套 64 槽) ──
//   原设计: 三个全局池 g_d_*_pool + __thread slot_idx 轮转。多线程下每个线程
//   的 slot_idx 都从 0 起、步调一致, 会一起撞同一个全局槽 → nonce/tag 互相覆盖。
//   改为每线程私有池: 线程间零共享, 从根上消除撞车。懒分配(首次解密时), 线程
//   退出不 free (cudaFree 是重操作且会隐式同步; 进程退出由 OS 回收, 每线程仅
//   ~10KB)。runtime API cudaMalloc 绑定 primary ctx, 与解密 kernel 同 ctx,
//   故跨线程可见, 无 context 问题。详见 acquire_slot 前的 ensure_thread_pool。
typedef struct {
    uint8_t*  nonce_pool;     // 本线程 nonce 池 (POOL_SLOTS × SLOT_BYTES)
    uint8_t*  tag_pool;       // 本线程 tag 池   (POOL_SLOTS × SLOT_BYTES)
    uint32_t* patched_pool;   // 本线程 patched 池 (POOL_SLOTS × PATCHED_SLOT_BYTES)
    // ★ 每个 slot 一个 event (per-thread): 保护 slot 环形复用不被提前覆盖。
    //   背景: 解密不再排到"全局单条专用流"(那样 stream A/B 被迫串行), 而是直接排到
    //   调用方的应用流。少了单流 in-order 这个天然序化, slot 环形复用 (第 65 次解密
    //   绕回 slot 0 覆盖 nonce) 就可能早于上次占用者的 GHASH/CTR 读取 → nonce 被覆盖
    //   → TAG MISMATCH。故给每个 slot 挂一个 event: acquire 到 slot idx 时先在本次
    //   解密所用流上 cuStreamWaitEvent(slot_evt[idx]) 等上次占用者读完, 本次解密的
    //   CTR (最后一个读 nonce 的 kernel) 之后再 cuEventRecord(slot_evt[idx])。
    //   正常 64 深度下绕一圈回来早已完成, wait 立即放行 (空过, 不阻塞)。
    //   懒创建 (随池一起), per-thread → 无跨线程假依赖; 进程退出由 OS 回收。
    CUevent     slot_evt[POOL_SLOTS];
    uint32_t  slot_idx;       // 本线程私有轮转计数器
    int       inited;         // 本线程池是否已分配
} thread_slot_pool_t;
static __thread thread_slot_pool_t t_pool = {};   // 全字段零初始化 (C++ 值初始化)

static uint8_t*  g_d_H_data_powers      = nullptr;
static uint8_t*  g_d_H_combine_layers   = nullptr;
static uint8_t   g_h_H[16];

static const uint8_t FIXED_KEY[16] = {
    0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78,
    0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78
};
static const uint8_t FIXED_NONCE[12] = {
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x00, 0x00, 0x00, 0x00
};


// =============================================================================
// Kernel 0: 反插桩还原 (de-instrument revert)
//
// 加密端对触发 driver 插桩的 16B 块做了 bit6 清 0 (byte[9] &= ~0x40, 110→010).
// 解密前 (GHASH 之前) 照偏移列表把 bit6 置回 1 (byte[9] |= 0x40, 010→110),
// 还原成真密文, GHASH 才能算出与加密时一致的 tag.
//
//   d_data        : 本段密文在 GPU 上的起点 (= seg_addr)
//   d_offsets     : 被变形块在【段内】的字节偏移列表 (16 的倍数)
//   num_patched   : 列表长度 (调用方保证 > 0 才 launch 本 kernel)
//   data_len      : 段字节数 (越界防御)
//
// 每个 thread 处理一个偏移. 数量极小 (≪32), 一个 block 足够.
// =============================================================================
__global__ void kernel_deinstrument_revert(
    uint8_t*        d_data,
    const uint32_t* d_offsets,
    uint32_t        num_patched,
    uint64_t        data_len)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_patched) return;

    uint32_t off = d_offsets[gid];
    // 越界防御: 要改的是 off+9 这个字节, 必须落在段内.
    if ((uint64_t)off + 9u >= data_len) return;

     d_data[off + 9] &= (uint8_t)~0x40;   // bit6 清 0: 0x70→0x30, 还原真密文 (与加密端 |= 0x40 互逆)
}

// The Driver path resolves this entry by name from decrypt_kernels.cubin.
// Keep a host-side symbol reference so nvlink does not dead-strip the entry
// after the Runtime launch site was intentionally removed.
static const void* __attribute__((used)) g_keep_deinstrument_entry =
    (const void*)kernel_deinstrument_revert;


// =============================================================================
// Kernel 1: 多 block 并行 CTR
// =============================================================================
__global__ void kernel_ctr_xor(
    uint8_t*        d_inout,
    uint64_t        data_len,    // ★ uint32_t → uint64_t
    const uint32_t* d_rk,
    const uint8_t*  d_nonce,
    uint32_t        ctr_start)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t num_blocks = (data_len + 15ull) >> 4;       // ★ 64-bit
    if ((uint64_t)gid >= num_blocks) return;

    uint8_t ctr_block[16];
    d_make_ctr_block(ctr_block, d_nonce, gid + ctr_start);

    uint8_t ks[16];
    d_aes128_ecb_encrypt(d_rk, ctr_block, ks);

    uint64_t base = (uint64_t)gid << 4;                  // ★ 64-bit (避免 >4GB 溢出)
    uint64_t remaining = data_len - base;
    uint32_t blen = remaining < 16ull ? (uint32_t)remaining : 16u;
    #pragma unroll 1
    for (uint32_t i = 0; i < blen; ++i)
        d_inout[base + i] ^= ks[i];
}

// Decrypt-only variant used by the native-like async copy path.  GHASH
// verification writes d_ok[0] earlier in the same stream.  Authentication
// failure therefore leaves the destination ciphertext untouched instead of
// exposing unauthenticated plaintext to kernels subsequently queued on the
// stream.
__global__ void kernel_ctr_xor_if_ok(
    uint8_t*        d_inout,
    uint64_t        data_len,
    const uint32_t* d_rk,
    const uint8_t*  d_nonce,
    uint32_t        ctr_start,
    const uint8_t*  d_ok)
{
    if (d_ok == nullptr || d_ok[0] != 1u) return;

    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t num_blocks = (data_len + 15ull) >> 4;
    if ((uint64_t)gid >= num_blocks) return;

    uint8_t ctr_block[16];
    d_make_ctr_block(ctr_block, d_nonce, gid + ctr_start);

    uint8_t ks[16];
    d_aes128_ecb_encrypt(d_rk, ctr_block, ks);

    uint64_t base = (uint64_t)gid << 4;
    uint64_t remaining = data_len - base;
    uint32_t blen = remaining < 16ull ? (uint32_t)remaining : 16u;
    #pragma unroll 1
    for (uint32_t i = 0; i < blen; ++i)
        d_inout[base + i] ^= ks[i];
}

static const void* __attribute__((used)) g_keep_ctr_if_ok_entry =
    (const void*)kernel_ctr_xor_if_ok;

// CUDA Graph-native UVA protection gate.  Authentication kernels write one
// byte per protected allocation.  This kernel is the only writer of the
// conditional handle and therefore avoids the undefined multi-writer case.
extern "C" __global__ void hook_graph_condition_all_ok(
    const uint8_t* d_ok, uint32_t count,
    cudaGraphConditionalHandle conditional_handle)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned int all_ok = 1u;
    for (uint32_t i = 0; i < count; ++i)
        all_ok &= (d_ok[i] == 1u) ? 1u : 0u;
    cudaGraphSetConditional(conditional_handle, all_ok);
}

static const void* __attribute__((used)) g_keep_graph_condition_entry =
    (const void*)hook_graph_condition_all_ok;


// =============================================================================
// Kernel 2: Phase 1 — per-chunk aggregate
// =============================================================================
__global__ void kernel_ghash_phase1_chunk(
    const uint8_t*  d_data,
    uint64_t        data_len,            // ★ uint32_t → uint64_t
    const uint8_t*  d_H_data_powers,
    uint8_t*        d_partials_out)
{
    __shared__ uint8_t smem_acc[16];
    __shared__ uint8_t smem_H[32 * 16];
    __shared__ uint8_t smem_partials[32 * 16];

    int tid = threadIdx.x;
    if (tid >= 32) return;

    uint32_t chunk_id = blockIdx.x;
    uint64_t chunk_byte_start = (uint64_t)chunk_id * (uint64_t)CHUNK_SIZE_BYTES;  // ★ 64-bit
    if (chunk_byte_start >= data_len) return;

    uint64_t remaining = data_len - chunk_byte_start;
    uint32_t chunk_byte_len = remaining < (uint64_t)CHUNK_SIZE_BYTES
                              ? (uint32_t)remaining
                              : (uint32_t)CHUNK_SIZE_BYTES;

    {
        const uint8_t* src = d_H_data_powers + tid * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) smem_H[tid * 16 + k] = src[k];
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) smem_acc[k] = 0;
    }
    __syncwarp();

    d_ghash_data_parallel(smem_acc, d_data + chunk_byte_start, chunk_byte_len,
                          smem_H, smem_partials, tid);

    if (tid == 0) {
        uint8_t* dst = d_partials_out + chunk_id * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst[k] = smem_acc[k];
    }
}


// =============================================================================
// Kernel 3: Phase 2 — Layer combine (操作对象是 16B partials, 无需改动)
// =============================================================================
__global__ void kernel_ghash_combine_layer(
    const uint8_t*  d_in_partials,
    uint32_t        num_in,
    uint32_t        pad_count,
    const uint8_t*  d_H_combine_layer,
    uint8_t*        d_out_partials)
{
    __shared__ uint8_t smem_H[32 * 16];
    __shared__ uint8_t smem_partials[32 * 16];

    int tid = threadIdx.x;
    if (tid >= 32) return;

    uint32_t group_id = blockIdx.x;

    {
        const uint8_t* src = d_H_combine_layer + tid * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) smem_H[tid * 16 + k] = src[k];
    }
    __syncwarp();

    uint8_t input[16];
    uint32_t logical_pos = group_id * 32u + (uint32_t)tid;
    if (logical_pos < pad_count) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) input[k] = 0;
    } else {
        uint32_t real_idx = logical_pos - pad_count;
        if (real_idx < num_in) {
            const uint8_t* src = d_in_partials + real_idx * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) input[k] = src[k];
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) input[k] = 0;
        }
    }

    uint8_t partial[16];
    const uint8_t* H_pow = smem_H + (31 - tid) * 16;
    d_gf128_mul(partial, input, H_pow);

    #pragma unroll
    for (int k = 0; k < 16; ++k) smem_partials[tid * 16 + k] = partial[k];
    __syncwarp();

    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 16; ++k)
                smem_partials[tid * 16 + k] ^= smem_partials[(tid + s) * 16 + k];
        }
        __syncwarp();
    }

    if (tid == 0) {
        uint8_t* dst = d_out_partials + group_id * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) dst[k] = smem_partials[k];
    }
}


// =============================================================================
// Kernel 4: 最终 tag 合成
// =============================================================================
__global__ void kernel_gcm_finalize_tag(
    const uint8_t*  d_ghash_acc,
    const uint8_t*  d_P_partial,        // 可为 NULL
    const uint8_t*  d_H_pow_Clast,      // 可为 NULL
    uint64_t        data_len,           // ★ uint32_t → uint64_t
    const uint32_t* d_rk,
    const uint8_t*  d_nonce,
    uint8_t*        d_tag_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    uint8_t Y[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) Y[k] = d_ghash_acc[k];

    uint8_t H[16];
    {
        const uint8_t zeros[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        d_aes128_ecb_encrypt(d_rk, zeros, H);
    }

    if (d_H_pow_Clast != nullptr) {
        uint8_t Y_scaled[16];
        d_gf128_mul(Y_scaled, Y, d_H_pow_Clast);
        #pragma unroll
        for (int k = 0; k < 16; ++k) Y[k] = Y_scaled[k];
    }
    if (d_P_partial != nullptr) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) Y[k] ^= d_P_partial[k];
    }

    uint8_t len_block[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    uint64_t cb = (uint64_t)data_len * 8u;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        len_block[8 + i] = (uint8_t)(cb >> (56 - 8 * i));

    uint8_t tmp[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) tmp[k] = Y[k] ^ len_block[k];
    d_gf128_mul(Y, tmp, H);

    uint8_t J0[16];
    d_make_ctr_block(J0, d_nonce, 1u);
    uint8_t EKJ0[16];
    d_aes128_ecb_encrypt(d_rk, J0, EKJ0);

    #pragma unroll
    for (int k = 0; k < 16; ++k) d_tag_out[k] = Y[k] ^ EKJ0[k];
}


// =============================================================================
// Kernel 5: 最终 tag 合成 + 验证
// =============================================================================
__global__ void kernel_gcm_finalize_verify(
    const uint8_t*  d_ghash_acc,
    const uint8_t*  d_P_partial,
    const uint8_t*  d_H_pow_Clast,
    uint64_t        data_len,           // ★ uint32_t → uint64_t
    const uint32_t* d_rk,
    const uint8_t*  d_nonce,
    const uint8_t*  d_tag_expected,
    uint8_t*        d_ok_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    uint8_t Y[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) Y[k] = d_ghash_acc[k];

    uint8_t H[16];
    {
        const uint8_t zeros[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        d_aes128_ecb_encrypt(d_rk, zeros, H);
    }

    if (d_H_pow_Clast != nullptr) {
        uint8_t Y_scaled[16];
        d_gf128_mul(Y_scaled, Y, d_H_pow_Clast);
        #pragma unroll
        for (int k = 0; k < 16; ++k) Y[k] = Y_scaled[k];
    }
    if (d_P_partial != nullptr) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) Y[k] ^= d_P_partial[k];
    }

    uint8_t len_block[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    uint64_t cb = (uint64_t)data_len * 8u;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        len_block[8 + i] = (uint8_t)(cb >> (56 - 8 * i));

    uint8_t tmp[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) tmp[k] = Y[k] ^ len_block[k];
    d_gf128_mul(Y, tmp, H);

    uint8_t J0[16];
    d_make_ctr_block(J0, d_nonce, 1u);
    uint8_t EKJ0[16];
    d_aes128_ecb_encrypt(d_rk, J0, EKJ0);

    uint8_t tag_computed[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) tag_computed[k] = Y[k] ^ EKJ0[k];

    uint8_t expected_local[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) expected_local[k] = d_tag_expected[k];

    uint8_t diff = 0;
    #pragma unroll
    for (int k = 0; k < 16; ++k) diff |= (tag_computed[k] ^ expected_local[k]);

    d_ok_out[0] = (diff == 0) ? 1u : 0u;

    if (diff != 0) {
        printf("[GPU GCM MB] TAG MISMATCH! len=%llu  computed=",
               (unsigned long long)data_len);
        for (int i = 0; i < 16; ++i) printf("%02x", tag_computed[i]);
        printf("  expected=");
        for (int i = 0; i < 16; ++i) printf("%02x", expected_local[i]);
        printf("\n");
    }
}


// =============================================================================
// Kernel 6, 7: 单 warp 快速路径(小数据 < 16 KB)
// =============================================================================
__global__ void kernel_gcm_singlewarp_tag(
    const uint8_t*  d_ciphertext,
    uint64_t        data_len,           // ★ uint32_t → uint64_t (但内部 cast 回 uint32 安全)
    const uint32_t* d_rk,
    const uint8_t*  d_nonce,
    uint8_t*        d_tag_out)
{
    __shared__ uint8_t gcm_smem[AES_GCM_SMEM_BYTES];
    __shared__ uint8_t gcm_tag[16];

    int tid = threadIdx.x;
    if (tid >= AES_GCM_NUM_THREADS) return;

    // ★ 注意: single-warp 路径只在 data_len < 16KB 时调用, cast 到 uint32 绝对安全
    device_aes_gcm_compute_tag_only(
        d_ciphertext, (uint32_t)data_len, nullptr, 0,
        d_rk, d_nonce, tid, gcm_smem, gcm_tag);

    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) d_tag_out[k] = gcm_tag[k];
    }
}

__global__ void kernel_gcm_singlewarp_verify(
    const uint8_t*  d_ciphertext,
    uint64_t        data_len,           // ★ uint32_t → uint64_t
    const uint32_t* d_rk,
    const uint8_t*  d_nonce,
    const uint8_t*  d_tag_expected,
    uint8_t*        d_ok_out)
{
    __shared__ uint8_t gcm_smem[AES_GCM_SMEM_BYTES];
    __shared__ uint8_t gcm_tag[16];

    int tid = threadIdx.x;
    if (tid >= AES_GCM_NUM_THREADS) return;

    device_aes_gcm_compute_tag_only(
        d_ciphertext, (uint32_t)data_len, nullptr, 0,
        d_rk, d_nonce, tid, gcm_smem, gcm_tag);

    if (tid == 0) {
        uint8_t diff = 0;
        #pragma unroll
        for (int k = 0; k < 16; ++k) diff |= (gcm_tag[k] ^ d_tag_expected[k]);
        d_ok_out[0] = (diff == 0) ? 1u : 0u;
        if (diff != 0) {
            printf("[GPU GCM SW] TAG MISMATCH! len=%llu\n",
                   (unsigned long long)data_len);
        }
    }
}


// =============================================================================
// CPU init helpers (无需改动)
// =============================================================================

static void compute_H_powers_data(const uint8_t H[16], uint8_t powers[CHUNK_SIZE_BLOCKS * 16])
{
    memcpy(powers, H, 16);
    for (int k = 1; k < CHUNK_SIZE_BLOCKS; ++k) {
        gf128_mul_cpu(powers + k * 16, powers + (k - 1) * 16, H);
    }
}

static void compute_H_powers_combine(const uint8_t H_step[16], uint8_t powers[32 * 16])
{
    memset(powers, 0, 16);
    powers[0] = 0x80;
    memcpy(powers + 16, H_step, 16);
    for (int k = 2; k < 32; ++k) {
        gf128_mul_cpu(powers + k * 16, powers + (k - 1) * 16, H_step);
    }
}

static void gf128_pow_cpu(uint8_t out[16], const uint8_t base[16], uint32_t e)
{
    if (e == 0) {
        memset(out, 0, 16);
        out[0] = 0x80;
        return;
    }
    uint8_t cur[16];
    memcpy(cur, base, 16);
    for (uint32_t i = 1; i < e; ++i) {
        uint8_t tmp[16];
        gf128_mul_cpu(tmp, cur, base);
        memcpy(cur, tmp, 16);
    }
    memcpy(out, cur, 16);
}


// =============================================================================
// gpu_init_keymat — 路线乙: 在 GPU 上用 CUKEX 派生的 aes_key_d 算出所有 GPU 侧
//   加解密要用的密钥材料, 全程显存内, 不回 CPU.
//
//   单线程 kernel (<<<1,1>>>). H powers 计算严格串行 (每幂依赖前一幂), 无法
//   并行; 只在 init 跑一次, 性能无所谓, 正确即可.
//
//   产出 (全部写进调用方预分配的 GPU 显存):
//     d_rk[44]            : aes_key_d 展开的轮密钥        (= 原 g_d_rk_ptr)
//     d_H_data[64*16]     : H^1..H^64                     (= 原 g_d_H_data_powers)
//     d_H_combine[6*32*16]: 6 层 combine 幂               (= 原 g_d_H_combine_layers)
//
//   数学与原 CPU 版 (compute_H_powers_data / gf128_pow_cpu / combine) 一一对应,
//   CPU 用 gf128_mul_cpu, 这里用 d_gf128_mul (注释已说二者数学等价).
// =============================================================================
__global__ void gpu_init_keymat(const uint8_t* __restrict__ aes_key_d,
                                uint32_t*      __restrict__ d_rk,
                                uint8_t*       __restrict__ d_H_data,
                                uint8_t*       __restrict__ d_H_combine)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    // ── 1. 轮密钥: aes_key_d(16B) → d_rk[44] (GPU 上展开) ──
    uint8_t key[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) key[i] = aes_key_d[i];
    d_aes128_expand_key(key, d_rk);

    // ── 2. H = AES(key, zeros) ──
    uint8_t H[16];
    {
        uint8_t zeros[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) zeros[i] = 0;
        d_aes128_ecb_encrypt(d_rk, zeros, H);
    }

    // ── 3. H_data = H^1..H^CHUNK_SIZE_BLOCKS (对应 compute_H_powers_data) ──
    //   powers[0] = H; powers[k] = powers[k-1] * H
    #pragma unroll
    for (int i = 0; i < 16; ++i) d_H_data[i] = H[i];
    for (int k = 1; k < CHUNK_SIZE_BLOCKS; ++k) {
        d_gf128_mul(d_H_data + k * 16, d_H_data + (k - 1) * 16, H);
    }

    // ── 4. combine layers (对应 init 里 H^64 起步 + 6 层) ──
    //   H_step 初值 = H^CHUNK_SIZE_BLOCKS (= gf128_pow_cpu(H, CHUNK_SIZE_BLOCKS))
    //   gf128_pow 串行幂: e>=1 时 cur=base; 重复 (e-1) 次 cur*=base
    uint8_t H_step[16];
    {
        // H^CHUNK_SIZE_BLOCKS: 从 base=H 起, 乘 (CHUNK_SIZE_BLOCKS-1) 次
        #pragma unroll
        for (int i = 0; i < 16; ++i) H_step[i] = H[i];
        for (uint32_t i = 1; i < (uint32_t)CHUNK_SIZE_BLOCKS; ++i) {
            uint8_t tmp[16];
            d_gf128_mul(tmp, H_step, H);
            #pragma unroll
            for (int j = 0; j < 16; ++j) H_step[j] = tmp[j];
        }
    }

    for (int L = 0; L < MAX_COMBINE_LAYERS; ++L) {
        uint8_t* layer = d_H_combine + (size_t)L * 32 * 16;
        // compute_H_powers_combine(H_step, layer):
        //   layer[0] = {0x80,0,...}; layer[1] = H_step; layer[k] = layer[k-1]*H_step
        #pragma unroll
        for (int i = 0; i < 16; ++i) layer[i] = 0;
        layer[0] = 0x80;
        #pragma unroll
        for (int i = 0; i < 16; ++i) layer[16 + i] = H_step[i];
        for (int k = 2; k < 32; ++k) {
            d_gf128_mul(layer + k * 16, layer + (k - 1) * 16, H_step);
        }
        // H_step = H_step^32 (gf128_pow_cpu(H_step, 32)): 乘 31 次
        {
            uint8_t base[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) base[i] = H_step[i];
            for (uint32_t i = 1; i < 32u; ++i) {
                uint8_t tmp[16];
                d_gf128_mul(tmp, H_step, base);
                #pragma unroll
                for (int j = 0; j < 16; ++j) H_step[j] = tmp[j];
            }
        }
    }
}

// =============================================================================
// hook_cuda_init
// =============================================================================
static int init_driver_decrypt_module(void)
{
    if (g_drv_dec_module) return 0;

    int previous;
    drv_guard_enter(&previous);
    CUresult rc = cuModuleLoadData(&g_drv_dec_module, g_decrypt_cubin);
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleGetFunction(&g_drv_deinstrument, g_drv_dec_module,
            "_Z26kernel_deinstrument_revertPhPKjjm");
    }
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleGetFunction(&g_drv_ctr, g_drv_dec_module,
            "_Z14kernel_ctr_xorPhmPKjPKhj");
    }
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleGetFunction(&g_drv_ghash_phase1, g_drv_dec_module,
            "_Z25kernel_ghash_phase1_chunkPKhmS0_Ph");
    }
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleGetFunction(&g_drv_ghash_combine, g_drv_dec_module,
            "_Z26kernel_ghash_combine_layerPKhjjS0_Ph");
    }
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleGetFunction(&g_drv_finalize_verify, g_drv_dec_module,
            "_Z26kernel_gcm_finalize_verifyPKhS0_S0_mPKjS0_S0_Ph");
    }
    if (rc == CUDA_SUCCESS) {
        rc = cuModuleGetFunction(&g_drv_singlewarp_verify, g_drv_dec_module,
            "_Z28kernel_gcm_singlewarp_verifyPKhmPKjS0_S0_Ph");
    }
    drv_guard_leave(previous);

    if (rc != CUDA_SUCCESS) {
        const char* err_name = nullptr;
        cuGetErrorName(rc, &err_name);
        fprintf(stderr,
                "[DRV-DEC] decrypt cubin load/resolve failed rc=%d (%s), bytes=%u\n",
                (int)rc, err_name ? err_name : "unknown", g_decrypt_cubin_len);
        fflush(stderr);
        return -1;
    }

    fprintf(stderr,
            "[DRV-DEC] ready module=%p singlewarp=%p phase1=%p combine=%p "
            "finalize=%p ctr=%p revert=%p bytes=%u\n",
            (void*)g_drv_dec_module, (void*)g_drv_singlewarp_verify,
            (void*)g_drv_ghash_phase1, (void*)g_drv_ghash_combine,
            (void*)g_drv_finalize_verify, (void*)g_drv_ctr,
            (void*)g_drv_deinstrument, g_decrypt_cubin_len);
    fflush(stderr);
    return 0;
}

#ifdef __cplusplus
extern "C" {
#endif

void hook_cuda_init(void)
{
    // 快速路径: 已初始化直接返回 (无锁开销, 之后每次调用都走这).
    if (g_initialized) return;

    // 慢速路径: 加进程内锁, 保证并发首次调用只有一个线程跑原语.
    pthread_mutex_lock(&g_init_mutex);
    if (g_initialized) {                 // double-check: 持锁后再查一次
        pthread_mutex_unlock(&g_init_mutex);
        return;                          // 别的线程已跑完, 直接用缓存
    }

    // ── ★ Context 统一 (做法甲): 切到 runtime 的 primary context ──
    //   原语用 driver API (cuModuleGetFunction/cuLaunchKernel, 走 current ctx),
    //   cukex channel 和 hook 自己用 runtime API (cudaMalloc/cudaStreamCreate,
    //   永远走 primary ctx). 若 app 当前 ctx 非 primary, 二者跨 context →
    //   invalid resource handle (400). 故进来先存 app ctx、切 primary, 让原语的
    //   driver 操作 + 后面 gpu_init_keymat/cudaMalloc 全在 primary, 统一; 退出
    //   前恢复 app ctx, app 不受影响. (app 若本就用 primary, 切/恢复均为 no-op.)
    CUcontext saved_app_ctx = nullptr;
    CUcontext primary_ctx   = nullptr;
    CUdevice  init_dev      = 0;
    cuCtxGetCurrent(&saved_app_ctx);
    if (cuCtxGetDevice(&init_dev) != CUDA_SUCCESS) {
        fprintf(stderr, "[INIT] cuCtxGetDevice failed — aborting\n");
        fflush(stderr); abort();
    }
    if (cuDevicePrimaryCtxRetain(&primary_ctx, init_dev) != CUDA_SUCCESS) {
        fprintf(stderr, "[INIT] cuDevicePrimaryCtxRetain failed — aborting\n");
        fflush(stderr); abort();
    }
    cuCtxSetCurrent(primary_ctx);

    // ── ★ CUKEX 原语: 校验 + 派生 (替代原 FIXED_KEY 路线) ──
    //   产出 host_key (给 hook_get_key / CPU 链路) + aes_key_d (GPU 显存, 下面展开).
    //   校验失败 / 握手失败 → 严重安全事件 → 直接终止进程 (不给继续运行机会).
    void* aes_key_d = nullptr;
    if (cukex_derive_key(g_cukex_host_key, &aes_key_d) != 0 || !aes_key_d) {
        fprintf(stderr, "[INIT] CUKEX primitive FAILED (integrity/KEX) — aborting\n");
        fflush(stderr);
        abort();
    }

    // ── GPU 侧密钥材料: 分配三块显存, 由 gpu_init_keymat 在 GPU 上算 ──
    //   e1/ke 在第一个 goto 之前声明 (C++ 不允许 goto 跨过带初始化的声明).
    cudaError_t e1, ke;
    e1 = cudaMalloc(&g_d_rk_ptr, AES128_RK_WORDS * sizeof(uint32_t));
    if (e1 != cudaSuccess) { fprintf(stderr, "[INIT] rk malloc err=%d\n", e1); cudaFree(aes_key_d); goto init_fail; }
    if (cudaMalloc(&g_d_H_data_powers, CHUNK_SIZE_BLOCKS * 16) != cudaSuccess) {
        fprintf(stderr, "[INIT] H_data malloc failed\n"); cudaFree(aes_key_d); goto init_fail;
    }
    if (cudaMalloc(&g_d_H_combine_layers, MAX_COMBINE_LAYERS * 32 * 16) != cudaSuccess) {
        fprintf(stderr, "[INIT] H_combine malloc failed\n"); cudaFree(aes_key_d); goto init_fail;
    }

    // ── GPU 上算: 轮密钥 + H + H powers (路线乙, 全显存内, aes_key_d 不回 CPU) ──
    gpu_init_keymat<<<1, 1>>>((const uint8_t*)aes_key_d,
                              g_d_rk_ptr, g_d_H_data_powers, g_d_H_combine_layers);
    ke = cudaGetLastError();
    if (ke != cudaSuccess) {
        fprintf(stderr, "[INIT] gpu_init_keymat launch err=%d\n", ke);
        cudaFree(aes_key_d); goto init_fail;
    }
    cudaDeviceSynchronize();

    // aes_key_d 已在 GPU 上展开进 d_rk, 使命完成, 释放 (清零 16B 显存后 free).
    cudaMemset(aes_key_d, 0, 16);
    cudaFree(aes_key_d);

    // Resolve the decrypt kernels while initialization owns a valid primary
    // context.  Later cubin launches use only Driver API calls and these
    // CUfunction handles, avoiding libcudart re-entry from a Driver hook.
    if (init_driver_decrypt_module() != 0) {
        goto init_fail;
    }

    // ── slot 池 (nonce/tag/patched) 不再在此分配 ──
    //   已改为 thread-local 懒分配: 每个线程首次解密时, 由 ensure_thread_pool()
    //   cudaMalloc 自己私有的一套, 避免多线程共享全局池导致的撞槽。详见 acquire_slot。

    // 原 CPU 算 H + cudaMemcpy 灌 GPU 的整段已删除 — 路线乙改由上面
    // gpu_init_keymat 在 GPU 显存内用 aes_key_d 直接算出 g_d_rk_ptr /
    // g_d_H_data_powers / g_d_H_combine_layers, 密钥与 H 全程不回 CPU.

    // ★ 创建专用解密流 (失败不致命: 回退到 NULL 流, 但会丢掉单流序化好处).
    if (cudaStreamCreateWithFlags(&g_decrypt_stream, cudaStreamNonBlocking)
            != cudaSuccess) {
        fprintf(stderr, "[INIT] WARN: dedicated decrypt stream create failed — "
                        "falling back to default stream (async ordering degraded)\n");
        g_decrypt_stream = nullptr;
    }

    cudaDeviceSynchronize();
    cuCtxGetCurrent(&g_init_ctx);
    fprintf(stderr,
            "[INIT] OK ctx=%p rk=%p (slot pools: thread-local, lazy) decrypt_stream=%p\n"
            "       H_data=%p H_combine=%p chunk=%d max_layers=%d\n",
            (void*)g_init_ctx, (void*)g_d_rk_ptr, (void*)g_decrypt_stream,
            (void*)g_d_H_data_powers, (void*)g_d_H_combine_layers,
            CHUNK_SIZE_BLOCKS, MAX_COMBINE_LAYERS);
    fflush(stderr);
    g_initialized = 1;

    // ── ★ 恢复 app context (做法甲) ──
    //   原语 + gpu_init_keymat 已在 primary 跑完. 后续 hook 加解密全用 runtime
    //   API (<<<>>> / cudaMemcpyAsync), 永远走 primary, 不看 current ctx — 所以
    //   这里把 current 还原成 app 原来的 ctx, app 不受影响.
    cuCtxSetCurrent(saved_app_ctx);
    cuDevicePrimaryCtxRelease(init_dev);

    pthread_mutex_unlock(&g_init_mutex);   // 成功: 置位后解锁
    return;

init_fail:
    // 失败路径: 恢复 app context + 解锁后返回 (g_initialized 保持 0). 不 abort —
    // 区别于校验失败, 这些是 cudaMalloc / kernel launch 资源错误, 让调用方拿到
    // !g_initialized 自行处理 (GPU 加解密入口会 return 错误码).
    cuCtxSetCurrent(saved_app_ctx);
    cuDevicePrimaryCtxRelease(init_dev);
    pthread_mutex_unlock(&g_init_mutex);
}

const uint8_t* hook_get_nonce(void) { return FIXED_NONCE; }
// hook_get_key: 返回 CUKEX 原语派生的 host 侧密钥 (init 时填充).
//   给 CPU 链路 (copy 的 OpenSSL AES-GCM) 用. 原 FIXED_KEY 已废弃.
//   注意: 必须在 hook_cuda_init 跑过之后调用才有有效值.
const uint8_t* hook_get_key(void)   { return g_cukex_host_key; }

// ★ 专用解密流访问器 (供 hook_cubin_launch.c 的 decrypt_one_meta_locked 用).
//   返回 NULL 表示创建失败, 调用方回退到 NULL 流。返回 void* 以免 launch.c 依赖
//   cuda_runtime 类型 (cudaStream_t 与 CUstream ABI 相同, 都是指针)。
void* hook_get_decrypt_stream(void) { return (void*)g_decrypt_stream; }
void* hook_get_init_context(void)   { return (void*)g_init_ctx; }


// =============================================================================
// 内部辅助
// =============================================================================
// ── ★ thread-local slot 池懒初始化 ──
//   每个线程首次调用时, cudaMalloc 自己私有的三块池。runtime API cudaMalloc 绑定
//   设备 primary ctx (不看 current ctx), 与解密 kernel <<<>>> 同 ctx, 故本线程
//   分配的显存在解密时一定可见。失败=显存不足=致命, 直接 abort (不用野指针续跑)。
static void ensure_thread_pool(void)
{
    if (t_pool.inited) {
        KDEC_TRACE("ensure_thread_pool already initialized");
        return;
    }
    CUcontext cur = nullptr;
    cuCtxGetCurrent(&cur);
    KDEC_TRACE("ensure_thread_pool enter current_ctx=%p init_ctx=%p", (void*)cur, (void*)g_init_ctx);

    KDEC_TRACE("cudaMalloc nonce begin bytes=%zu", (size_t)(POOL_SLOTS * SLOT_BYTES));
    CUresult pool_rc = drv_mem_alloc((void**)&t_pool.nonce_pool, POOL_SLOTS * SLOT_BYTES);
    KDEC_TRACE("cudaMalloc nonce end rc=%d ptr=%p", (int)pool_rc, (void*)t_pool.nonce_pool);
    if (pool_rc == CUDA_SUCCESS) {
        KDEC_TRACE("cudaMalloc tag begin bytes=%zu", (size_t)(POOL_SLOTS * SLOT_BYTES));
        pool_rc = drv_mem_alloc((void**)&t_pool.tag_pool, POOL_SLOTS * SLOT_BYTES);
        KDEC_TRACE("cudaMalloc tag end rc=%d ptr=%p", (int)pool_rc, (void*)t_pool.tag_pool);
    }
    if (pool_rc == CUDA_SUCCESS) {
        KDEC_TRACE("cudaMalloc patched begin bytes=%zu", (size_t)(POOL_SLOTS * PATCHED_SLOT_BYTES));
        pool_rc = drv_mem_alloc((void**)&t_pool.patched_pool,
                                POOL_SLOTS * PATCHED_SLOT_BYTES);
        KDEC_TRACE("cudaMalloc patched end rc=%d ptr=%p", (int)pool_rc, (void*)t_pool.patched_pool);
    }
    if (pool_rc != CUDA_SUCCESS) {
        fprintf(stderr, "[SLOT] thread-local pool cudaMalloc failed (OOM) — aborting\n");
        fflush(stderr);
        abort();
    }
    // ★ 每个 slot 一个 disable-timing event (省去 timing 开销)。
    //   创建失败 → 该 slot_evt 置 NULL, acquire 时 NULL 就跳过 wait/record
    //   (退化为不保护该 slot, 但不崩)。
    KDEC_TRACE("slot event creation begin count=%d", POOL_SLOTS);
    int event_failures = 0;
    for (int i = 0; i < POOL_SLOTS; ++i) {
        CUresult event_rc = drv_event_create(&t_pool.slot_evt[i]);
        if (event_rc != CUDA_SUCCESS) {
            t_pool.slot_evt[i] = nullptr;
            ++event_failures;
        }
    }
    KDEC_TRACE("slot event creation end failures=%d event0=%p", event_failures,
               (void*)t_pool.slot_evt[0]);
    t_pool.slot_idx = 0;
    t_pool.inited   = 1;
    KDEC_TRACE("ensure_thread_pool exit");
}

static void acquire_slot(uint8_t** d_nonce_out, uint8_t** d_tag_out)
{
    ensure_thread_pool();
    uint32_t idx = t_pool.slot_idx;
    t_pool.slot_idx = (t_pool.slot_idx + 1) % POOL_SLOTS;
    *d_nonce_out = t_pool.nonce_pool + idx * SLOT_BYTES;
    *d_tag_out   = t_pool.tag_pool   + idx * SLOT_BYTES;
}

// 反插桩: 与 acquire_slot 同款轮转, 但额外返回 patched 偏移 slot.
// 三个池共用本线程的同一套 POOL_SLOTS 轮转空间 (t_pool.slot_idx).
// ★ 额外返回本次占用的 slot idx (out_idx, 可 NULL): 供调用方在 CTR 之后
//   cuEventRecord(slot_evt[idx]), 以及覆盖前 cuStreamWaitEvent(slot_evt[idx])。
static void acquire_slot3(uint8_t** d_nonce_out, uint8_t** d_tag_out,
                          uint32_t** d_patched_out, uint32_t* out_idx)
{
    KDEC_TRACE("acquire_slot3 begin");
    ensure_thread_pool();
    uint32_t idx = t_pool.slot_idx;
    t_pool.slot_idx = (t_pool.slot_idx + 1) % POOL_SLOTS;
    *d_nonce_out   = t_pool.nonce_pool   + idx * SLOT_BYTES;
    *d_tag_out     = t_pool.tag_pool     + idx * SLOT_BYTES;
    *d_patched_out = (uint32_t*)((uint8_t*)t_pool.patched_pool + idx * PATCHED_SLOT_BYTES);
    if (out_idx) *out_idx = idx;
    KDEC_TRACE("acquire_slot3 end idx=%u nonce=%p tag=%p patched=%p event=%p", idx,
               (void*)*d_nonce_out, (void*)*d_tag_out, (void*)*d_patched_out,
               (void*)t_pool.slot_evt[idx]);
}

struct LayerInfo {
    uint32_t num_in;
    uint32_t pad_count;
    uint32_t num_groups;
};

static int plan_combine_layers(uint32_t K0, LayerInfo layers[MAX_COMBINE_LAYERS])
{
    uint32_t cur = K0;
    int n_layers = 0;
    while (cur > 1 && n_layers < MAX_COMBINE_LAYERS) {
        uint32_t num_groups = (cur + 31u) / 32u;
        uint32_t pad = num_groups * 32u - cur;
        layers[n_layers].num_in     = cur;
        layers[n_layers].pad_count  = pad;
        layers[n_layers].num_groups = num_groups;
        cur = num_groups;
        n_layers++;
    }
    return n_layers;
}


// =============================================================================
// GHASH 流水: data → final tag (在 device 上)
//   ★ data_len: uint32_t → uint64_t
// =============================================================================
static int run_ghash_pipeline(
    const uint8_t* d_ciphertext,
    uint64_t       data_len,            // ★ 64-bit
    uint8_t*       d_nonce,
    uint8_t*       d_tag_out,
    uint8_t*       d_ok_out,
    const uint8_t* d_tag_expected,
    cudaStream_t   stream)
{
    KDEC_TRACE("ghash enter data=%p len=%llu stream=%p expected=%p ok=%p", d_ciphertext,
               (unsigned long long)data_len, (void*)stream,
               (const void*)d_tag_expected, (void*)d_ok_out);
    if (data_len == 0) {
        uint8_t* d_zero = nullptr;
        if (cudaMalloc(&d_zero, 16) != cudaSuccess) return -6;
        cudaMemsetAsync(d_zero, 0, 16, stream);
        if (d_ok_out && d_tag_expected) {
            kernel_gcm_finalize_verify<<<1, 1, 0, stream>>>(
                d_zero, nullptr, nullptr,
                0ull, g_d_rk_ptr, d_nonce, d_tag_expected, d_ok_out);
        } else {
            kernel_gcm_finalize_tag<<<1, 1, 0, stream>>>(
                d_zero, nullptr, nullptr,
                0ull, g_d_rk_ptr, d_nonce, d_tag_out);
        }
        cudaFreeAsync(d_zero, stream);
        KDEC_TRACE("ghash zero-length exit rc=0");
        return 0;
    }

    // 小数据走单 warp 快速路径
    if (g_force_singlewarp || data_len < (uint64_t)SINGLE_WARP_THRESHOLD) {
        KDEC_TRACE("ghash single-warp launch begin");
        if (cubin_decrypt_trace_enabled()) {
            cudaFuncAttributes attrs;
            KDEC_TRACE("ghash single-warp func-attributes begin kernel=%p",
                       (const void*)kernel_gcm_singlewarp_verify);
            cudaError_t attr_rc = cudaFuncGetAttributes(
                &attrs, (const void*)kernel_gcm_singlewarp_verify);
            KDEC_TRACE("ghash single-warp func-attributes end rc=%d binary=%d ptx=%d regs=%d",
                       (int)attr_rc, attrs.binaryVersion, attrs.ptxVersion, attrs.numRegs);
        }
        if (d_ok_out && d_tag_expected) {
            kernel_gcm_singlewarp_verify<<<1, 32, 0, stream>>>(
                d_ciphertext, data_len, g_d_rk_ptr, d_nonce, d_tag_expected, d_ok_out);
        } else {
            kernel_gcm_singlewarp_tag<<<1, 32, 0, stream>>>(
                d_ciphertext, data_len, g_d_rk_ptr, d_nonce, d_tag_out);
        }
        cudaError_t le = cudaGetLastError();
        KDEC_TRACE("ghash single-warp launch end rc=%d", (int)le);
        if (le != cudaSuccess) {
            fprintf(stderr, "[GHASH SW] launch err=%d %s\n", le, cudaGetErrorString(le));
            return -1;
        }
        KDEC_TRACE("ghash exit rc=0 path=single-warp");
        return 0;
    }

    // 多 block 路径
    // ★ 用 64-bit 算除法,然后 cast 回 32-bit (64GB 范围内绝对不会溢出)
    uint64_t num_chunks_64 = (data_len + (uint64_t)CHUNK_SIZE_BYTES - 1ULL)
                             / (uint64_t)CHUNK_SIZE_BYTES;
    uint64_t K_full_64     = data_len / (uint64_t)CHUNK_SIZE_BYTES;
    uint32_t r             = (uint32_t)(data_len % (uint64_t)CHUNK_SIZE_BYTES);

    // sanity: GCM spec 上限 64GB,num_chunks 应 < 64M,远小于 uint32_t 上限
    if (num_chunks_64 > 0xFFFFFFFFull) {
        fprintf(stderr, "[GHASH MB] data_len=%llu exceeds 64GB GCM safety limit\n",
                (unsigned long long)data_len);
        return -7;
    }
    uint32_t num_chunks    = (uint32_t)num_chunks_64;
    uint32_t K_full        = (uint32_t)K_full_64;
    uint32_t C_last_blocks = (r > 0) ? ((r + 15u) / 16u) : 0u;

    uint32_t K_combine = (r > 0) ? K_full : num_chunks;

    LayerInfo layers[MAX_COMBINE_LAYERS];
    int n_layers = plan_combine_layers(K_combine, layers);
    if (K_combine > 1 && n_layers == 0) {
        fprintf(stderr, "[GHASH MB] data too large (K_combine=%u) — increase MAX_COMBINE_LAYERS\n",
                K_combine);
        return -5;
    }

    uint32_t max_partials = num_chunks;
    for (int L = 0; L < n_layers; ++L)
        if (layers[L].num_groups > max_partials) max_partials = layers[L].num_groups;
    size_t buf_bytes = (size_t)max_partials * 16u;

    uint8_t *d_buf_a = nullptr, *d_buf_b = nullptr;
    if (cudaMalloc(&d_buf_a, buf_bytes) != cudaSuccess ||
        cudaMalloc(&d_buf_b, buf_bytes) != cudaSuccess) {
        fprintf(stderr, "[GHASH MB] partials malloc failed (%zu B)\n", buf_bytes);
        if (d_buf_a) cudaFree(d_buf_a);
        if (d_buf_b) cudaFree(d_buf_b);
        return -6;
    }

    kernel_ghash_phase1_chunk<<<num_chunks, 32, 0, stream>>>(
        d_ciphertext, data_len, g_d_H_data_powers, d_buf_a);
    cudaError_t le1 = cudaGetLastError();
    if (le1 != cudaSuccess) {
        fprintf(stderr, "[GHASH MB] phase1 launch err=%d %s\n", le1, cudaGetErrorString(le1));
        cudaFree(d_buf_a); cudaFree(d_buf_b);
        return -1;
    }

    uint8_t* in_buf  = d_buf_a;
    uint8_t* out_buf = d_buf_b;
    for (int L = 0; L < n_layers; ++L) {
        const uint8_t* H_layer = g_d_H_combine_layers + L * 32 * 16;
        kernel_ghash_combine_layer<<<layers[L].num_groups, 32, 0, stream>>>(
            in_buf, layers[L].num_in, layers[L].pad_count, H_layer, out_buf);
        cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            fprintf(stderr, "[GHASH MB] combine L%d launch err=%d %s\n", L, le, cudaGetErrorString(le));
            cudaFree(d_buf_a); cudaFree(d_buf_b);
            return -1;
        }
        uint8_t* tmp = in_buf; in_buf = out_buf; out_buf = tmp;
    }

    const uint8_t* d_P_partial   = nullptr;
    const uint8_t* d_H_pow_Clast = nullptr;
    if (r > 0) {
        d_P_partial   = d_buf_a + (size_t)K_full * 16;
        d_H_pow_Clast = g_d_H_data_powers + (size_t)(C_last_blocks - 1) * 16;
    }

    if (d_ok_out && d_tag_expected) {
        kernel_gcm_finalize_verify<<<1, 1, 0, stream>>>(
            in_buf, d_P_partial, d_H_pow_Clast,
            data_len, g_d_rk_ptr, d_nonce, d_tag_expected, d_ok_out);
    } else {
        kernel_gcm_finalize_tag<<<1, 1, 0, stream>>>(
            in_buf, d_P_partial, d_H_pow_Clast,
            data_len, g_d_rk_ptr, d_nonce, d_tag_out);
    }
    cudaError_t lef = cudaGetLastError();
    if (lef != cudaSuccess) {
        fprintf(stderr, "[GHASH MB] finalize launch err=%d %s\n", lef, cudaGetErrorString(lef));
        cudaFree(d_buf_a); cudaFree(d_buf_b);
        return -1;
    }

    cudaError_t fa = cudaFreeAsync(d_buf_a, stream);
    cudaError_t fb = cudaFreeAsync(d_buf_b, stream);
    if (fa != cudaSuccess || fb != cudaSuccess) {
        cudaStreamSynchronize(stream);
        if (fa != cudaSuccess) cudaFree(d_buf_a);
        if (fb != cudaSuccess) cudaFree(d_buf_b);
    }
    return 0;
}

// Driver-only verification pipeline used from the cubin launch hook.  This
// function must not call any CUDA Runtime API: the caller may itself be inside
// libcudart's call into the Driver API.
static int run_ghash_pipeline_driver_decrypt(
    const uint8_t* d_ciphertext,
    uint64_t       data_len,
    uint8_t*       d_nonce,
    const uint8_t* d_tag_expected,
    uint8_t*       d_ok_out,
    CUstream       stream)
{
    KDEC_TRACE("driver ghash enter data=%p len=%llu stream=%p", d_ciphertext,
               (unsigned long long)data_len, (void*)stream);

    if (data_len == 0) return -7;

    CUdeviceptr data_arg  = (CUdeviceptr)(uintptr_t)d_ciphertext;
    CUdeviceptr rk_arg    = (CUdeviceptr)(uintptr_t)g_d_rk_ptr;
    CUdeviceptr nonce_arg = (CUdeviceptr)(uintptr_t)d_nonce;
    CUdeviceptr tag_arg   = (CUdeviceptr)(uintptr_t)d_tag_expected;
    CUdeviceptr ok_arg    = (CUdeviceptr)(uintptr_t)d_ok_out;

    if (g_force_singlewarp || data_len < (uint64_t)SINGLE_WARP_THRESHOLD) {
        void* params[] = {
            &data_arg, &data_len, &rk_arg, &nonce_arg, &tag_arg, &ok_arg
        };
        KDEC_TRACE("driver single-warp launch begin f=%p", (void*)g_drv_singlewarp_verify);
        CUresult rc = drv_launch(g_drv_singlewarp_verify,
                                 1, 1, 1, 32, 1, 1, 0, stream, params);
        KDEC_TRACE("driver single-warp launch end rc=%d", (int)rc);
        return rc == CUDA_SUCCESS ? 0 : -1;
    }

    uint64_t num_chunks_64 =
        (data_len + (uint64_t)CHUNK_SIZE_BYTES - 1ULL) /
        (uint64_t)CHUNK_SIZE_BYTES;
    uint64_t K_full_64 = data_len / (uint64_t)CHUNK_SIZE_BYTES;
    uint32_t r = (uint32_t)(data_len % (uint64_t)CHUNK_SIZE_BYTES);
    if (num_chunks_64 > 0xFFFFFFFFull) return -7;

    uint32_t num_chunks    = (uint32_t)num_chunks_64;
    uint32_t K_full        = (uint32_t)K_full_64;
    uint32_t C_last_blocks = (r > 0) ? ((r + 15u) / 16u) : 0u;
    uint32_t K_combine     = (r > 0) ? K_full : num_chunks;

    LayerInfo layers[MAX_COMBINE_LAYERS];
    int n_layers = plan_combine_layers(K_combine, layers);
    if (K_combine > 1 && n_layers == 0) return -5;

    uint32_t max_partials = num_chunks;
    for (int L = 0; L < n_layers; ++L) {
        if (layers[L].num_groups > max_partials)
            max_partials = layers[L].num_groups;
    }
    size_t buf_bytes = (size_t)max_partials * 16u;
    void *buf_a_ptr = nullptr, *buf_b_ptr = nullptr;
    CUresult rc = drv_mem_alloc_async(&buf_a_ptr, buf_bytes, stream);
    if (rc == CUDA_SUCCESS)
        rc = drv_mem_alloc_async(&buf_b_ptr, buf_bytes, stream);
    if (rc != CUDA_SUCCESS) {
        if (buf_a_ptr) drv_mem_free_async(buf_a_ptr, stream);
        return -6;
    }

    CUdeviceptr buf_a = (CUdeviceptr)(uintptr_t)buf_a_ptr;
    CUdeviceptr buf_b = (CUdeviceptr)(uintptr_t)buf_b_ptr;
    CUdeviceptr h_data = (CUdeviceptr)(uintptr_t)g_d_H_data_powers;
    void* phase1_params[] = { &data_arg, &data_len, &h_data, &buf_a };
    rc = drv_launch(g_drv_ghash_phase1, num_chunks, 1, 1, 32, 1, 1,
                    0, stream, phase1_params);

    CUdeviceptr in_buf = buf_a;
    CUdeviceptr out_buf = buf_b;
    for (int L = 0; rc == CUDA_SUCCESS && L < n_layers; ++L) {
        CUdeviceptr h_layer = (CUdeviceptr)(uintptr_t)
            (g_d_H_combine_layers + (size_t)L * 32 * 16);
        uint32_t num_in = layers[L].num_in;
        uint32_t pad_count = layers[L].pad_count;
        void* combine_params[] = {
            &in_buf, &num_in, &pad_count, &h_layer, &out_buf
        };
        rc = drv_launch(g_drv_ghash_combine, layers[L].num_groups, 1, 1,
                        32, 1, 1, 0, stream, combine_params);
        CUdeviceptr tmp = in_buf;
        in_buf = out_buf;
        out_buf = tmp;
    }

    if (rc == CUDA_SUCCESS) {
        CUdeviceptr partial = 0;
        CUdeviceptr h_last = 0;
        if (r > 0) {
            partial = buf_a + (size_t)K_full * 16;
            h_last = (CUdeviceptr)(uintptr_t)
                (g_d_H_data_powers + (size_t)(C_last_blocks - 1) * 16);
        }
        void* finalize_params[] = {
            &in_buf, &partial, &h_last, &data_len, &rk_arg,
            &nonce_arg, &tag_arg, &ok_arg
        };
        rc = drv_launch(g_drv_finalize_verify, 1, 1, 1, 1, 1, 1,
                        0, stream, finalize_params);
    }

    CUresult free_a = drv_mem_free_async(buf_a_ptr, stream);
    CUresult free_b = drv_mem_free_async(buf_b_ptr, stream);
    if (rc == CUDA_SUCCESS && (free_a != CUDA_SUCCESS || free_b != CUDA_SUCCESS))
        rc = free_a != CUDA_SUCCESS ? free_a : free_b;

    KDEC_TRACE("driver ghash exit rc=%d path=multi-block", (int)rc);
    return rc == CUDA_SUCCESS ? 0 : -1;
}


// =============================================================================
// 公共 API: GCM encrypt / decrypt (stream 版)
// ★ data_len: uint32_t → uint64_t
// =============================================================================

int hook_gpu_gcm_encrypt_stream(void*          d_ptr,
                                uint64_t       data_len,        // ★
                                const uint8_t* h_nonce,
                                uint8_t*       host_tag_out,
                                void*          stream)
{
    if (data_len == 0) {
        if (host_tag_out) memset(host_tag_out, 0, 16);
        return 0;
    }
    if (!g_initialized) {
        hook_cuda_init();
        if (!g_initialized) return -10;
    }
    cudaGetLastError();
    cudaStream_t s = (cudaStream_t)stream;

    uint8_t *d_nonce = nullptr, *d_tag = nullptr;
    acquire_slot(&d_nonce, &d_tag);

    cudaError_t e1 = cudaMemcpyAsync(d_nonce, h_nonce, 12,
                                      cudaMemcpyHostToDevice, s);
    if (e1 != cudaSuccess) {
        fprintf(stderr, "[GCM_ENC] nonce upload err=%d\n", e1); return -3;
    }

    // ★ CTR 加密: 用 64-bit 算 num_blocks
    {
        uint64_t num_blocks = (data_len + 15ull) >> 4;
        int threads = 256;
        int blocks  = (int)((num_blocks + (uint64_t)threads - 1ULL) / (uint64_t)threads);
        KDEC_TRACE("ctr launch begin blocks=%d threads=%d", blocks, threads);
        kernel_ctr_xor<<<blocks, threads, 0, s>>>(
            (uint8_t*)d_ptr, data_len, g_d_rk_ptr, d_nonce, 2u);
        cudaError_t le = cudaGetLastError();
        KDEC_TRACE("ctr launch end rc=%d", (int)le);
        if (le != cudaSuccess) {
            fprintf(stderr, "[GCM_ENC] ctr launch err=%d %s\n", le, cudaGetErrorString(le));
            return -1;
        }
    }

    int rc = run_ghash_pipeline((const uint8_t*)d_ptr, data_len,
                                d_nonce, d_tag,
                                nullptr, nullptr, s);
    if (rc != 0) return rc;

    if (host_tag_out) {
        cudaError_t e4 = cudaMemcpyAsync(host_tag_out, d_tag, 16,
                                          cudaMemcpyDeviceToHost, s);
        if (e4 != cudaSuccess) {
            fprintf(stderr, "[GCM_ENC] tag DtoH err=%d\n", e4); return -4;
        }
    }
    return 0;
}


int hook_gpu_gcm_decrypt_stream(void*          d_ptr,
                                uint64_t       data_len,        // ★
                                const uint8_t* h_nonce,
                                const uint8_t* h_tag_expected,
                                uint8_t*       host_ok_out,
                                void*          stream,
                                const uint32_t* h_patched_offsets, // 反插桩: 偏移列表(可NULL)
                                uint32_t        num_patched)       // 反插桩: 列表长度(可0)
{
    CUcontext entry_ctx = nullptr;
    cuCtxGetCurrent(&entry_ctx);
    KDEC_TRACE("decrypt enter ptr=%p len=%llu stream=%p patched=%u current_ctx=%p init_ctx=%p",
               d_ptr, (unsigned long long)data_len, stream, num_patched,
               (void*)entry_ctx, (void*)g_init_ctx);
    if (data_len == 0) {
        if (host_ok_out) host_ok_out[0] = 1u;
        return 0;
    }
    if (!g_initialized) {
        hook_cuda_init();
        if (!g_initialized) return -10;
    }
    CUstream s = (CUstream)stream;

    uint8_t *d_nonce = nullptr, *d_tag = nullptr;
    uint32_t *d_patched = nullptr;
    uint32_t slot_idx = 0;
    KDEC_TRACE("decrypt acquire slot begin");
    acquire_slot3(&d_nonce, &d_tag, &d_patched, &slot_idx);
    KDEC_TRACE("decrypt acquire slot end idx=%u", slot_idx);

    // ★ slot 复用保护: 覆盖 nonce/tag 前, 在【本次解密所用的流 s】上等这个 slot 上次
    //   占用者的 event (它的 GHASH+CTR 已读完 nonce)。解密现在排在应用流上, 少了旧的
    //   "全局单流 in-order" 序化, 必须靠此 event 防止 nonce 被提前覆盖。正常 64 深度绕
    //   一圈回来早已完成, wait 立即放行 (空过, 不阻塞 host/GPU)。首轮该 slot 尚未 record
    //   过, event 处于初始"已完成"态, wait 直接过。NULL (创建失败) 则跳过, 退化不崩。
    if (t_pool.slot_evt[slot_idx]) {
        KDEC_TRACE("slot wait begin stream=%p event=%p", (void*)s,
                   (void*)t_pool.slot_evt[slot_idx]);
        CUresult wait_rc = drv_stream_wait_event(s, t_pool.slot_evt[slot_idx]);
        KDEC_TRACE("slot wait end rc=%d", (int)wait_rc);
        if (wait_rc != CUDA_SUCCESS) return -2;
    }

    KDEC_TRACE("nonce upload begin dst=%p", (void*)d_nonce);
    CUresult nonce_rc = drv_memcpy_htod_async(d_nonce, h_nonce, 12, s);
    KDEC_TRACE("nonce upload end rc=%d", (int)nonce_rc);
    if (nonce_rc != CUDA_SUCCESS) return -3;
    KDEC_TRACE("tag upload begin dst=%p", (void*)d_tag);
    CUresult tag_rc = drv_memcpy_htod_async(d_tag, h_tag_expected, 16, s);
    KDEC_TRACE("tag upload end rc=%d", (int)tag_rc);
    if (tag_rc != CUDA_SUCCESS) return -3;

    // ── 反插桩还原: 必须在 GHASH 之前 (GHASH 要看到加密时的真密文) ──
    //   num_patched==0 (绝大多数段): 整块跳过, 零开销.
    if (num_patched > 0 && h_patched_offsets) {
        KDEC_TRACE("patched upload/revert begin count=%u", num_patched);
        if (num_patched > (uint32_t)MAX_PATCHED_BLOCKS_PER_SEG_KCU) {
            // 不该发生 (加密端已按同一上限拦截); 防御性拒绝, 不越界写池.
            fprintf(stderr, "[GCM_DEC] num_patched=%u > slot cap %d — abort\n",
                    num_patched, MAX_PATCHED_BLOCKS_PER_SEG_KCU);
            return -5;
        }
        CUresult patched_rc = drv_memcpy_htod_async(
            d_patched, h_patched_offsets,
            num_patched * sizeof(uint32_t), s);
        KDEC_TRACE("patched upload end rc=%d", (int)patched_rc);
        if (patched_rc != CUDA_SUCCESS) return -3;
        int threads = 64;
        int blocks  = (int)((num_patched + threads - 1) / threads);
        CUdeviceptr data_arg = (CUdeviceptr)(uintptr_t)d_ptr;
        CUdeviceptr patched_arg = (CUdeviceptr)(uintptr_t)d_patched;
        void* revert_params[] = {
            &data_arg, &patched_arg, &num_patched, &data_len
        };
        CUresult le = drv_launch(g_drv_deinstrument,
                                 (unsigned int)blocks, 1, 1,
                                 (unsigned int)threads, 1, 1,
                                 0, s, revert_params);
        KDEC_TRACE("driver revert launch end rc=%d", (int)le);
        if (le != CUDA_SUCCESS) {
            fprintf(stderr, "[GCM_DEC] driver revert launch err=%d\n", (int)le);
            return -1;
        }
        KDEC_TRACE("patched upload/revert end");
    }

    KDEC_TRACE("ghash call begin");
    int rc = run_ghash_pipeline_driver_decrypt(
        (const uint8_t*)d_ptr, data_len, d_nonce, d_tag, d_tag, s);
    KDEC_TRACE("ghash call end rc=%d", rc);
    if (rc != 0) return rc;

    // ★ CTR 解密
    {
        uint64_t num_blocks = (data_len + 15ull) >> 4;
        int threads = 256;
        int blocks  = (int)((num_blocks + (uint64_t)threads - 1ULL) / (uint64_t)threads);
        KDEC_TRACE("decrypt ctr launch begin blocks=%d threads=%d", blocks, threads);
        CUdeviceptr data_arg = (CUdeviceptr)(uintptr_t)d_ptr;
        CUdeviceptr rk_arg = (CUdeviceptr)(uintptr_t)g_d_rk_ptr;
        CUdeviceptr nonce_arg = (CUdeviceptr)(uintptr_t)d_nonce;
        uint32_t ctr_start = 2u;
        void* ctr_params[] = {
            &data_arg, &data_len, &rk_arg, &nonce_arg, &ctr_start
        };
        CUresult le = drv_launch(g_drv_ctr,
                                 (unsigned int)blocks, 1, 1,
                                 (unsigned int)threads, 1, 1,
                                 0, s, ctr_params);
        KDEC_TRACE("decrypt ctr launch end rc=%d", (int)le);
        if (le != CUDA_SUCCESS) {
            fprintf(stderr, "[GCM_DEC] driver ctr launch err=%d\n", (int)le);
            return -1;
        }
    }

    // ★ CTR 是最后一个读 d_nonce 的 kernel (GHASH 和它都读 nonce)。在它之后 record
    //   本 slot 的 event: 触发即代表 GHASH 与 CTR 都已读完 nonce → 此 slot 可被下次
    //   acquire 安全覆盖。record 在同一条流 s 上, 保证排在上面 CTR 之后。
    if (t_pool.slot_evt[slot_idx]) {
        KDEC_TRACE("slot event record begin event=%p stream=%p",
                   (void*)t_pool.slot_evt[slot_idx], (void*)s);
        CUresult record_rc = drv_event_record(t_pool.slot_evt[slot_idx], s);
        KDEC_TRACE("slot event record end rc=%d", (int)record_rc);
        if (record_rc != CUDA_SUCCESS) return -2;
    }

    if (host_ok_out) {
        CUresult e4 = drv_memcpy_dtoh_async(host_ok_out, d_tag, 1, s);
        if (e4 != CUDA_SUCCESS) {
            fprintf(stderr, "[GCM_DEC] driver ok DtoH err=%d\n", (int)e4); return -4;
        }
    }
    KDEC_TRACE("decrypt exit rc=0");
    return 0;
}


// =============================================================================
// 老接口(CTR-only,保留兼容) ★ data_len: uint32_t → uint64_t
// =============================================================================
static int launch_ctr_kernel_v2(const char*    tag,
                                 void*          d_ptr,
                                 uint64_t       data_len,       // ★
                                 const uint8_t* h_nonce,
                                 cudaStream_t   stream)
{
    if (!g_initialized) { hook_cuda_init(); if (!g_initialized) return -10; }
    cudaGetLastError();

    uint8_t *d_nonce = nullptr, *d_tag_unused = nullptr;
    acquire_slot(&d_nonce, &d_tag_unused);

    if (cudaMemcpyAsync(d_nonce, h_nonce, 12, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        fprintf(stderr, "[%s] nonce err\n", tag); return -3;
    }

    uint64_t num_blocks = (data_len + 15ull) >> 4;
    int threads = 256;
    int blocks  = (int)((num_blocks + (uint64_t)threads - 1ULL) / (uint64_t)threads);
    kernel_ctr_xor<<<blocks, threads, 0, stream>>>(
        (uint8_t*)d_ptr, data_len, g_d_rk_ptr, d_nonce, 2u);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) { fprintf(stderr, "[%s] launch err=%d\n", tag, le); return -1; }
    return 0;
}

int hook_gpu_decrypt_stream(void* d_ptr, uint64_t data_len,     // ★
                             const uint8_t* nonce, const uint8_t* tag,
                             void* stream)
{
    if (data_len == 0) return 0;
    (void)tag;
    return launch_ctr_kernel_v2("GPU_DEC", d_ptr, data_len, nonce, (cudaStream_t)stream);
}

int hook_gpu_encrypt_stream(void* d_ptr, uint64_t data_len,     // ★
                             const uint8_t* nonce, uint8_t* tag_out,
                             void* stream)
{
    if (data_len == 0) {
        if (tag_out) memset(tag_out, 0, 16);
        return 0;
    }
    int rc = launch_ctr_kernel_v2("GPU_ENC", d_ptr, data_len, nonce, (cudaStream_t)stream);
    if (tag_out) memset(tag_out, 0, 16);
    return rc;
}

int hook_gpu_decrypt(void* d_ptr, uint64_t data_len,            // ★
                     const uint8_t* nonce, const uint8_t* tag)
{
    int rc = hook_gpu_decrypt_stream(d_ptr, data_len, nonce, tag, NULL);
    if (rc == 0) cudaStreamSynchronize(0);
    return rc;
}

int hook_gpu_encrypt(void* d_ptr, uint64_t data_len,            // ★
                     const uint8_t* nonce, uint8_t* tag_out)
{
    int rc = hook_gpu_encrypt_stream(d_ptr, data_len, nonce, tag_out, NULL);
    if (rc == 0) cudaStreamSynchronize(0);
    return rc;
}


// =============================================================================
// staging buffer 辅助 ★ data_len: uint32_t → uint64_t
// =============================================================================
void* hook_gpu_staging_dup(const void* d_src, uint64_t data_len, void* stream)  // ★
{
    void* d_staging = NULL;
    cudaError_t ce = cudaMalloc(&d_staging, (size_t)data_len);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[STAGING] malloc err=%d len=%llu\n",
                ce, (unsigned long long)data_len);
        return NULL;
    }
    if (stream) {
        ce = cudaMemcpyAsync(d_staging, d_src, (size_t)data_len,
                             cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
    } else {
        ce = cudaMemcpy(d_staging, d_src, (size_t)data_len, cudaMemcpyDeviceToDevice);
    }
    if (ce != cudaSuccess) {
        fprintf(stderr, "[STAGING] D2D err=%d len=%llu\n",
                ce, (unsigned long long)data_len);
        cudaFree(d_staging);
        return NULL;
    }
    return d_staging;
}

void hook_gpu_staging_free(void* d_staging)
{
    if (d_staging) cudaFree(d_staging);
}

__global__ void hook_dump_text_kernel(const uint8_t* __restrict__ src,
                                      uint8_t* __restrict__ dst,
                                      uint32_t n)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        dst[tid] = src[tid];
    }
}

// host wrapper. 返回 0 = 成功, 负数 = 失败.
// gpu_src 可以是 .text 段内任意地址 (kernel 内访问不受 host-DMA 限制).
extern "C" int hook_gpu_dump_text(const void* gpu_src,
                                   uint8_t*    h_dst,
                                   uint32_t    n)
{
    if (!gpu_src || !h_dst || n == 0) return -1;

    void* d_tmp = nullptr;
    cudaError_t err = cudaMalloc(&d_tmp, n);
    if (err != cudaSuccess) return -2;

    uint32_t threads = 256;
    uint32_t blocks  = (n + threads - 1) / threads;
    hook_dump_text_kernel<<<blocks, threads>>>(
        (const uint8_t*)gpu_src, (uint8_t*)d_tmp, n);

    cudaError_t lrc = cudaGetLastError();
    cudaError_t src_rc = cudaDeviceSynchronize();
    if (lrc != cudaSuccess || src_rc != cudaSuccess) {
        cudaFree(d_tmp);
        return -3;
    }

    err = cudaMemcpy(h_dst, d_tmp, n, cudaMemcpyDeviceToHost);
    cudaFree(d_tmp);
    return (err == cudaSuccess) ? 0 : -4;
}


// =============================================================================
// hook_gpu_poke_text — hook_gpu_dump_text 的【反向版】.
//   把 host 字节写进 GPU 的 .text(代码)内存. 用于 HOOK_FIX_GPU_TEXT:
//   load 后把被 driver 改写的指令, 用我们的密文原样写回 GPU.
//
//   结构与 hook_gpu_dump_text 完全一致, 只是数据方向反过来:
//     dump:  malloc d_tmp → kernel 读 .text 写 d_tmp → sync → DtoH 到 host
//     poke:  malloc d_tmp → HtoD host 到 d_tmp → kernel 读 d_tmp 写 .text → sync
//   同样走默认 stream + cudaDeviceSynchronize (返回时保证已写完).
//   调用方(load hook)已 g_in_hook=1, 故这里的 cuMemcpy/launch 会被自身
//   hook 直接放行, 不会递归.
//   写 .text 的可行性: kernel_ctr_xor 解密时本就在原地写 .text, 同一能力.
// =============================================================================
__global__ void hook_poke_text_kernel(uint8_t* __restrict__       dst,
                                      const uint8_t* __restrict__ src,
                                      uint32_t                    n)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        dst[tid] = src[tid];
    }
}

// host wrapper. 返回 0 = 成功, 负数 = 失败.
// gpu_dst 可以是 .text 段内任意地址 (kernel 内写不受 host-DMA 限制).
extern "C" int hook_gpu_poke_text(void*          gpu_dst,
                                   const uint8_t* h_src,
                                   uint32_t       n)
{
    if (!gpu_dst || !h_src || n == 0) return -1;

    void* d_tmp = nullptr;
    cudaError_t err = cudaMalloc(&d_tmp, n);
    if (err != cudaSuccess) return -2;

    err = cudaMemcpy(d_tmp, h_src, n, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { cudaFree(d_tmp); return -3; }

    uint32_t threads = 256;
    uint32_t blocks  = (n + threads - 1) / threads;
    hook_poke_text_kernel<<<blocks, threads>>>(
        (uint8_t*)gpu_dst, (const uint8_t*)d_tmp, n);

    cudaError_t lrc    = cudaGetLastError();
    cudaError_t syncrc = cudaDeviceSynchronize();
    cudaFree(d_tmp);
    return (lrc == cudaSuccess && syncrc == cudaSuccess) ? 0 : -4;
}
#ifdef __cplusplus
}
#endif
