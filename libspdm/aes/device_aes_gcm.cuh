// =============================================================================
// device_aes_gcm.cuh   — 并行 GHASH 优化版
//
// Self-contained device-side AES-128-GCM API.
// Operates directly on GPU device memory, entirely in-place.
// Authentication tag is stored in caller-provided shared memory.
//
// 与上一版的差异（并行 GHASH 修订）：
//   * GHASH 现在由全部 AES_GCM_NUM_THREADS 线程协同完成（"Aggregated GHASH"）。
//   * 共享内存布局新增 H_powers[N] 区，预存 H^1..H^N，setup 时一次性算好。
//   * 对外 API 完全不变，调用方无需改动。
//   * AES_GCM_SMEM_BYTES 从 64+N*16 增长为 64+2*N*16（N=32 时 576 → 1088 字节）。
//
// KEY FORMAT NOTE:
//   This API uses STANDARD FIPS-197 AES-128 round keys (44 × uint32_t,
//   big-endian words).  Call aes128_expand_key_std() to generate.
//
// THREAD MODEL:
//   AES_GCM_NUM_THREADS cooperative threads (default: 32 = one warp).
//   All participating threads must be in the SAME hardware warp.
//   Synchronisation is done via __syncwarp().
// =============================================================================

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
#ifndef AES_GCM_NUM_THREADS
#  define AES_GCM_NUM_THREADS 32
#endif

// 共享内存布局（每段 16 字节对齐）：
//   [0  ..  15]                       H = AES_K(0^128)
//   [16 ..  31]                       J0 = nonce || 0x00000001
//   [32 ..  47]                       ghash_acc
//   [48 ..  63]                       tmp (EK(J0) / scratch)
//   [64 .. 64+N*16-1]                 partials[N]   warp 内归约 scratch
//   [64+N*16 .. 64+2*N*16-1]          H_powers[N]   预计算 H^1..H^N
//
// N=32 时总计 64 + 2*32*16 = 1088 字节
#define AES_GCM_SMEM_BYTES  (64 + 2 * (AES_GCM_NUM_THREADS) * 16)

// Number of uint32_t round-key words for standard AES-128 (11 round keys × 4 words)
#define AES128_RK_WORDS  44


// ---------------------------------------------------------------------------
// CPU-side helper: Standard FIPS-197 AES-128 key expansion
// ---------------------------------------------------------------------------
#ifdef __cplusplus
extern "C" {
#endif

void aes128_expand_key_std(const uint8_t key[16], uint32_t rk[AES128_RK_WORDS]);

/**
 * @brief CPU 侧 GF(2^128) 乘法 (NIST 位反射形式)
 *
 * 与设备端 d_gf128_mul 数学等价，用于 host 上预算 H 的各种幂次。
 */
void gf128_mul_cpu(uint8_t res[16], const uint8_t a[16], const uint8_t b[16]);

#ifdef __cplusplus
}
#endif


// ---------------------------------------------------------------------------
// Device-side GCM functions (only compiled when NVCC is the compiler)
// ---------------------------------------------------------------------------
#ifdef __CUDACC__

/**
 * @brief Cooperative AES-128-GCM encrypt (in-place) on GPU device memory.
 *
 * 全部 AES_GCM_NUM_THREADS 线程必须无分歧地同时调用。
 * 返回时 smem_tag[0..15] 由 thread 0 写入 16 字节认证标签。
 */
__device__ void device_aes_gcm_encrypt(
    uint8_t*        d_inout,
    uint32_t        data_len,
    const uint8_t*  d_aad,
    uint32_t        aad_len,
    const uint32_t* d_rk,
    const uint8_t*  nonce,       // 12 bytes
    int             tid,
    uint8_t*        smem,        // AES_GCM_SMEM_BYTES bytes
    uint8_t*        smem_tag     // 16-byte output
);

/**
 * @brief Cooperative AES-128-GCM decrypt + tag verify (in-place) on GPU device memory.
 *
 * 不论 tag 是否匹配都会执行解密。先看 *smem_ok 再决定是否信任明文。
 */
__device__ void device_aes_gcm_decrypt(
    uint8_t*        d_inout,
    uint32_t        data_len,
    const uint8_t*  d_aad,
    uint32_t        aad_len,
    const uint32_t* d_rk,
    const uint8_t*  nonce,
    const uint8_t*  d_tag_expected, // 16 bytes
    int             tid,
    uint8_t*        smem,
    bool*           smem_ok
);

/**
 * @brief 只算 GCM tag，不做 CTR。用于和外部多 block CTR kernel 配合的 pipeline 流水：
 *
 *   encrypt 路径:  kernel_ctr_xor (in-place 加密)  →  本函数算 tag
 *   decrypt 路径:  本函数算 tag (在 ciphertext 上)  →  kernel_ctr_xor (in-place 解密)
 *
 * @param d_ciphertext  设备指针，密文（只读，函数不修改它）
 * @param data_len      密文长度（字节）
 * @param d_aad         AAD 指针，可为 NULL
 * @param aad_len       AAD 长度
 * @param d_rk          AES round keys
 * @param nonce         12 字节 nonce（device/shared/constant 任意）
 * @param tid           本线程在 cooperative group 内的索引（0..AES_GCM_NUM_THREADS-1）
 * @param smem          AES_GCM_SMEM_BYTES 字节 shared memory
 * @param smem_tag      输出：16 字节 tag（由 thread 0 写入）
 */
__device__ void device_aes_gcm_compute_tag_only(
    const uint8_t*  d_ciphertext,
    uint32_t        data_len,
    const uint8_t*  d_aad,
    uint32_t        aad_len,
    const uint32_t* d_rk,
    const uint8_t*  nonce,
    int             tid,
    uint8_t*        smem,
    uint8_t*        smem_tag
);

#endif // __CUDACC__

__device__  void d_aes128_expand_key(const uint8_t key[16], uint32_t rk[44]);


// ↓↓↓ 导出供外部 kernel 复用 ↓↓↓
#ifdef __CUDACC__
__device__ void d_aes128_ecb_encrypt(
    const uint32_t* rk,
    const uint8_t   in[16],
    uint8_t         out[16]);

__device__ void d_make_ctr_block(
    uint8_t       ctr[16],
    const uint8_t nonce[12],
    uint32_t      val);

// 单次 GF(2^128) 乘法（NIST 位反射形式）
__device__ void d_gf128_mul(
    uint8_t       res[16],
    const uint8_t a[16],
    const uint8_t b[16]);

// 协同并行 GHASH（一个 warp，aggregated GHASH）
//   acc:        [16] 累加器（in/out，shared memory）
//   data:       device memory 输入字节
//   len:        字节数
//   H_powers:   [N*16] H^1..H^N（N = AES_GCM_NUM_THREADS = 32）
//   partials:   [N*16] warp 归约 scratch
//   tid:        线程编号 0..N-1
__device__ void d_ghash_data_parallel(
    uint8_t*        acc,
    const uint8_t*  data,
    uint32_t        len,
    const uint8_t*  H_powers,
    uint8_t*        partials,
    int             tid);
#endif

// CPU 侧 GF(2^128) 乘法（NIST 位反射），用于 host 端预计算 H 幂次
#ifdef __cplusplus
extern "C" {
#endif
void gf128_mul_cpu(uint8_t res[16], const uint8_t a[16], const uint8_t b[16]);
void aes128_encrypt_block_cpu(const uint32_t rk[AES128_RK_WORDS],
                              const uint8_t in[16], uint8_t out[16]);
#ifdef __cplusplus
}
#endif
