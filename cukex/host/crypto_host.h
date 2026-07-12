// =============================================================
//  crypto_host.h
//  CUKEX host 端密码学原语 (基于 OpenSSL)
//
//  ⚠ 关于字节序
//    本工程统一使用 **CGBN wire format = 小端字节流** (LE byte stream)
//    传输大整数,即 byte[0] 为最低有效字节。
//
//    设备端 CGBN 原生就是这个格式,memcpy 即可。
//    主机端 OpenSSL BIGNUM 默认是大端,本头文件中所有
//    "DH 操作" API 的输入/输出都已转换为 LE wire format,
//    上层使用方不必关心 BIGNUM 字节序。
//
//    若起始素数 (如 RFC3526) 是 BE 格式,先用
//    host_be_to_le_padded() 转换一次再使用。
// =============================================================
#pragma once
#include "host_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// ── 真随机字节 (基于 OpenSSL RAND_bytes) ──
bool host_random_bytes(uint8_t* out, uint32_t len);

// ── SHA-256 (一次性) ──
void host_sha256(const uint8_t* data, uint32_t len,
                 uint8_t out[SHA256_OUTPUT_LEN_BYTES]);

// ── HMAC-SHA256 ──
void host_hmac_sha256(const uint8_t* key,  uint32_t key_len,
                      const uint8_t* data, uint32_t data_len,
                      uint8_t        out[HMAC_OUTPUT_LEN_BYTES]);

// ── 字节序转换:big-endian → CGBN wire format (LE) ──
//   be_in   : BE 字节流 (例如 RFC3526 prime 常量)
//   be_len  : BE 流长度
//   le_out  : 输出 LE 字节流缓冲
//   le_buf_len: 输出缓冲长度 (一般 = PRIME_BYTES,会高位补 0)
bool host_be_to_le_padded(const uint8_t* be_in, uint32_t be_len,
                          uint8_t*       le_out, uint32_t le_buf_len);

// ── DH 操作:输入输出均为 LE wire format,长度 = PRIME_BYTES ──

// 生成随机私钥 + 对应公钥: pub = g^priv mod p
bool host_dh_generate_keypair(const uint8_t* prime_le, uint32_t prime_len,
                              const uint8_t* gen_le,   uint32_t gen_len,
                              uint8_t        priv_out_le[PRIME_BYTES],
                              uint8_t        pub_out_le [PRIME_BYTES]);

// 计算共享密钥: shared = device_pub^host_priv mod p
bool host_dh_compute_shared(const uint8_t* prime_le,      uint32_t prime_len,
                            const uint8_t* device_pub_le, uint32_t dpub_len,
                            const uint8_t* host_priv_le,  uint32_t hpriv_len,
                            uint8_t        shared_out_le[PRIME_BYTES]);

// ── KDF: SHA256(shared) 截前 16 字节,与 device 端 cukex_derive_aes128_key 对应 ──
void host_derive_aes128_key(const uint8_t* shared_le, uint32_t shared_len,
                            uint8_t        out_key[AES_128_KEY_LENGTH_BYTES]);

// ── 确认子密钥: K_confirm = SHA256(shared || 0x01),与 device 端
//    cukex_derive_confirm_key 对称。用于密钥一致性确认 (方案 α)。──
void host_derive_confirm_key(const uint8_t* shared_le, uint32_t shared_len,
                             uint8_t        out_kc[SHA256_OUTPUT_LEN_BYTES]);

#ifdef __cplusplus
}
#endif
