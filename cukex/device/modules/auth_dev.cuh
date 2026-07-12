// =============================================================
//  auth_dev.cuh
//  CUKEX 认证层 - 哈希链派生、哈希校验、HMAC 计算
//
//  这些是协议级原语,封装了 SHA256 / HMAC 的应用模式,
//  上层 (cukex_kernel.cu 的 step handler) 直接调用即可。
//
//  设备端协议中的"哈希链 Dn1/Dn2/Dn3":
//      Dn1 = SHA256(checksum || nonce)
//      Dn2 = SHA256(Dn1)
//      Dn3 = SHA256(Dn2)
//
//  Host 侧也有对应的 Hn1/Hn2/Hn3,由 host 端 OpenSSL 计算,
//  两条链通过 4 步握手相互校验,组成双向"前向链 + 反向链"
//  反 replay 机制。
// =============================================================
#pragma once
#include "modules/dev_common.cuh"
#include "modules/hash_dev.cuh"

// ── 校验:SHA256(input) == expected ? ──
// 用于:
//   DH_STEP_1 收到 H(Dn0) → 校验对方确实在续之前的对话
//   DH_STEP_2 收到 Hn2    → 校验 SHA256(Hn2) == 之前存的 Hn3
//   DH_STEP_3 收到 Hn1    → 校验 SHA256(Hn1) == 之前存的 Hn2
__device__
bool cukex_verify_sha256(const uint8_t* input,
                         uint32_t       input_len,
                         const uint8_t* expected)
{
    uint8_t computed[SHA256_OUTPUT_LEN_BYTES];
    cukex_sha256(input, input_len, computed);
    for (int i = 0; i < SHA256_OUTPUT_LEN_BYTES; ++i) {
        if (computed[i] != expected[i]) return false;
    }
    return true;
}

// ── 生成哈希链 Dn1 → Dn2 → Dn3 ──
// 用于 DH_STEP_1 (链起始) 和 DH_STEP_2 (链轮换)。
// caller 通常会在生成完之后把 Dn3 通过 HASH_FOR_NEXT_DIALOG TLV 发回 host。
__device__
void cukex_derive_hash_chain(uint32_t       checksum,
                             const uint8_t* nonce,    uint32_t nonce_len,
                             uint8_t        Dn1[SHA256_OUTPUT_LEN_BYTES],
                             uint8_t        Dn2[SHA256_OUTPUT_LEN_BYTES],
                             uint8_t        Dn3[SHA256_OUTPUT_LEN_BYTES])
{
    // Dn1 = SHA256(checksum || nonce)
    CUDA_SHA256_CTX ctx;
    cukex_sha256_init(&ctx);
    cukex_sha256_update(&ctx, (const uint8_t*)&checksum, sizeof(checksum));
    cukex_sha256_update(&ctx, nonce, nonce_len);
    cukex_sha256_final(&ctx, Dn1);

    // Dn2 = SHA256(Dn1)
    cukex_sha256(Dn1, SHA256_OUTPUT_LEN_BYTES, Dn2);

    // Dn3 = SHA256(Dn2)
    cukex_sha256(Dn2, SHA256_OUTPUT_LEN_BYTES, Dn3);
}

// ── HMAC-SHA256 (key = 4 字节 checksum, data = 任意) ──
// 用于 DH_STEP_1 / DH_STEP_2 的 mac 计算。
__device__ __forceinline__
void cukex_hmac_with_checksum(uint32_t       checksum,
                              const uint8_t* data, uint32_t data_len,
                              uint8_t        out[HMAC_OUTPUT_LEN_BYTES])
{
    cukex_hmac_sha256((const uint8_t*)&checksum, sizeof(checksum),
                      data, data_len, out);
}

// ── HMAC-SHA256 (key = 任意 32 字节, data = 任意) ──
// 用于 DH_STEP_2 中 mac_new = HMAC(Dn1_new, pub_key) 这类调用。
__device__ __forceinline__
void cukex_hmac_with_key32(const uint8_t  key[SHA256_OUTPUT_LEN_BYTES],
                           const uint8_t* data, uint32_t data_len,
                           uint8_t        out[HMAC_OUTPUT_LEN_BYTES])
{
    cukex_hmac_sha256(key, SHA256_OUTPUT_LEN_BYTES,
                      data, data_len, out);
}
