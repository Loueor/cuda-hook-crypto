// =============================================================
//  kdf_dev.cuh
//  Key Derivation Function: DH shared secret → AES-128 主密钥
//
//  算法: SHA256(shared_key) 截前 16 字节
//
//  本工程只产出 16 字节主密钥,不做 AES round key 扩展。
//  使用方拿到主密钥后自行 AES key schedule。
//
//  ⚠ Bug 修正:
//    原工程 derive_aes_128_key 中输入长度写成
//      PRIME_BITS * sizeof(uint32_t)
//    对 PRIME_BITS=2048 来说会算成 8192 字节,但
//    shared_key 实际只有 PRIME_BYTES (256 字节),
//    SHA256 因此读了 32 倍的越界数据。
//    本实现修正为 PRIME_BYTES。
// =============================================================
#pragma once
#include "modules/dev_common.cuh"
#include "modules/hash_dev.cuh"

// shared_key:   PRIME_BYTES 字节的 DH 共享密钥 (uint32 word array 也可,字节布局一致)
// out_key:      16 字节 AES-128 主密钥
__device__ __forceinline__
void cukex_derive_aes128_key(const uint8_t* shared_key,
                             uint8_t        out_key[AES_128_KEY_LENGTH_BYTES])
{
    uint8_t hash_out[SHA256_OUTPUT_LEN_BYTES];
    cukex_sha256(shared_key, PRIME_BYTES, hash_out);
    memcpy(out_key, hash_out, AES_128_KEY_LENGTH_BYTES);
}

// ── 派生独立确认子密钥 K_confirm = SHA256(shared || 0x01) ──
//   用于密钥一致性确认 (方案 α): 主 AES 密钥不变, 这里额外派生一个 32 字节
//   确认密钥, 只用于对 checksum 做 HMAC。绝不拿主 AES 密钥去做确认 MAC,
//   遵循密钥分离原则。0x01 是 domain-separation label, host 侧必须一致。
__device__ __forceinline__
void cukex_derive_confirm_key(const uint8_t* shared_key,
                              uint8_t        out_kc[SHA256_OUTPUT_LEN_BYTES])
{
    CUDA_SHA256_CTX ctx;
    cukex_sha256_init(&ctx);
    cukex_sha256_update(&ctx, shared_key, PRIME_BYTES);
    const uint8_t label = 0x01;
    cukex_sha256_update(&ctx, &label, 1);
    cukex_sha256_final(&ctx, out_kc);
}
