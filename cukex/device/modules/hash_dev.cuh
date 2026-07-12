// =============================================================
//  hash_dev.cuh
//  SHA256 / HMAC-SHA256 device 端薄封装
//
//  底层实现来自 third_party/sha256/ (Mochimo CUDA-Hashing-Algos,
//  Public Domain),原样不动。本文件给出 cukex 风格的友好 API
//  (uint8_t 类型签名 + cukex_ 前缀)。
//
//  采用单 TU 编译策略:直接 #include 实现的 .cu 文件,
//  避免拉起 -rdc=true / device link 复杂度。
// =============================================================
#pragma once
#include "modules/dev_common.cuh"

// 三方实现 (声明 + 实现都拉进当前 TU)
#include "sha256/sha256.cuh"      // -I third_party
#include "sha256/sha256.cu"

// ── 一次性 SHA256 ──
__device__ __forceinline__
void cukex_sha256(const uint8_t* data, uint32_t len,
                  uint8_t out[SHA256_OUTPUT_LEN_BYTES])
{
    sha256_hash((unsigned char*)data,
                (unsigned int)len,
                (unsigned char*)out);
}

// ── HMAC-SHA256 ──
__device__ __forceinline__
void cukex_hmac_sha256(const uint8_t* key,  uint32_t key_len,
                       const uint8_t* data, uint32_t data_len,
                       uint8_t        out[HMAC_OUTPUT_LEN_BYTES])
{
    hmac_sha256((const unsigned char*)key,  key_len,
                (const unsigned char*)data, data_len,
                (unsigned char*)out);
}

// ── 增量 SHA256 (拼接哈希,如 DH_STEP_1 的 SHA256(checksum||nonce)) ──
__device__ __forceinline__
void cukex_sha256_init(CUDA_SHA256_CTX* ctx) {
    cuda_sha256_init(ctx);
}

__device__ __forceinline__
void cukex_sha256_update(CUDA_SHA256_CTX* ctx,
                         const uint8_t* data, size_t len) {
    cuda_sha256_update(ctx, (const unsigned char*)data, len);
}

__device__ __forceinline__
void cukex_sha256_final(CUDA_SHA256_CTX* ctx,
                        uint8_t hash[SHA256_OUTPUT_LEN_BYTES]) {
    cuda_sha256_final(ctx, (unsigned char*)hash);
}
