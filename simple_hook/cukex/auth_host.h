// =============================================================
//  auth_host.h
//  CUKEX host 端认证层 - 哈希链生成、SHA256 校验、HMAC 计算
//
//  与 device 端 auth_dev.cuh 对应,但语义略有差异:
//
//  Host 端哈希链:
//      Hn1 = host_pub  (DH 公钥本身,不单独存储)
//      Hn2 = SHA256(Hn1) = SHA256(host_pub)
//      Hn3 = SHA256(Hn2)
//
//  在 4 步握手中按以下顺序揭露:
//      DH_STEP_1 揭露 Hn3        (host 的最深承诺)
//      DH_STEP_2 揭露 Hn2        (device 验 SHA256(Hn2) == Hn3)
//      DH_STEP_3 揭露 Hn1 = pub  (device 验 SHA256(Hn1) == Hn2,
//                                 同时把 Hn1 当作 host_pub 计算共享密钥)
// =============================================================
#pragma once
#include "host_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ── 校验 SHA256(input) == expected ──
bool host_verify_sha256(const uint8_t* input, uint32_t input_len,
                        const uint8_t* expected);

// ── 派生 host 哈希链:从 host_pub 计算 Hn2 和 Hn3 ──
// Hn1 = host_pub 本身,不在此函数中存储
void host_derive_hash_chain(const uint8_t* host_pub, uint32_t host_pub_len,
                            uint8_t        Hn2[SHA256_OUTPUT_LEN_BYTES],
                            uint8_t        Hn3[SHA256_OUTPUT_LEN_BYTES]);

// ── HMAC 计算 (key = 4 字节 checksum) ──
// 与 device 端 cukex_hmac_with_checksum 对称,
// 用于校验 DH_STEP_1 中 device 发来的 mac = HMAC(checksum, Dn3)。
void host_hmac_with_checksum(uint32_t checksum,
                             const uint8_t* data, uint32_t data_len,
                             uint8_t        out[HMAC_OUTPUT_LEN_BYTES]);

// ── HMAC 计算 (key = 32 字节) ──
// 与 device 端 cukex_hmac_with_key32 对称,
// 用于校验 DH_STEP_2 中 device 发来的 mac = HMAC(Dn1, device_pub)。
void host_hmac_with_key32(const uint8_t  key[SHA256_OUTPUT_LEN_BYTES],
                          const uint8_t* data, uint32_t data_len,
                          uint8_t        out[HMAC_OUTPUT_LEN_BYTES]);

#ifdef __cplusplus
}
#endif
