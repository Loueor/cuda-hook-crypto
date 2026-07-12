// =============================================================
//  handshake.h
//  CUKEX host 端 4 步握手状态机
//
//  设计原则:
//      handshake.cpp 只负责让 KEX 协议本身跑通——执行 4 步,验证
//      协议内部的 SHA256 / HMAC / 哈希链。所有"GPU buffer 内容对照"
//      属于调用方的职责 (测试、调试、生产侧的可选 hardening)。
//
//  典型用法 (测试场景):
//      uint8_t host_aes[16];
//      uint8_t host_pub[PRIME_BYTES];
//      cukex_establish_session(ch, ..., host_aes, host_pub);
//      // 拿 host_aes 对照 cudaMemcpy(aes_key_d) 的结果
//      // 拿 host_pub 对照 cudaMemcpy(device_pub_d) 的结果
//
//  典型用法 (生产场景 / hook 框架):
//      cukex_establish_session(ch, ..., nullptr, nullptr);
//      // 直接用 GPU 上的 aes_key_d 给下游加解密
// =============================================================
#pragma once
#include "host_common.h"
#include "channel.h"

struct CukexHostSession {
    uint8_t  prime[PRIME_BYTES];
    uint32_t prime_len;
    uint8_t  prime_hash[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  generator[GEN_BYTES];
    uint32_t gen_len;

    uint8_t  host_priv[PRIME_BYTES];
    uint8_t  host_pub[PRIME_BYTES];
    uint8_t  device_pub[PRIME_BYTES];
    uint8_t  shared_key[PRIME_BYTES];
    uint8_t  aes128_key[AES_128_KEY_LENGTH_BYTES];

    uint8_t  Hn2[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  Hn3[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  device_nonce[NONCE_GEN_BY_DEVICE_BYTES];
    uint8_t  expected_device_hash[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  saved_device_hmac[HMAC_OUTPUT_LEN_BYTES];

    // 密钥一致性确认 (do_dh4): dh3 的 ACK 里收到的 confirm MAC, 存下供 dh4 验。
    uint8_t  recv_confirm_mac[HMAC_OUTPUT_LEN_BYTES];
    bool     have_confirm_mac;

    uint8_t  commID;
    uint32_t pseq;
    uint32_t checksum;
};

#ifdef __cplusplus
extern "C" {
#endif

// ── 单步 API ──
bool cukex_host_do_init(CukexChannel& ch, CukexHostSession& s);
bool cukex_host_do_dh1 (CukexChannel& ch, CukexHostSession& s);
bool cukex_host_do_dh2 (CukexChannel& ch, CukexHostSession& s);
bool cukex_host_do_dh3 (CukexChannel& ch, CukexHostSession& s);

// ── 第 5 步: 密钥一致性确认 (路 A: 不发新请求, 验 dh3 ACK 里的 confirm MAC) ──
//   K_confirm   = SHA256(shared || 0x01)   (host 用自己算的 shared)
//   expected    = HMAC(K_confirm, checksum)
//   与 dh3 收到的 device confirm MAC 比对, 一致 → 双方 AES 派生确认一致。
//   不产生新的 host↔device 往返 (kernel dh3 后已退出)。
bool cukex_host_do_dh4 (CukexChannel& ch, CukexHostSession& s);

// ── 一站式 API ──
//
//   checksum               : host 端独立算出的 32-bit 校验值 (用于协议内 HMAC)
//   checksum_d             : GPU 上 32-bit 完整性校验和 (input)
//   device_priv_d          : 调用方分配的 GPU buffer (PRIME_BYTES, output)
//   device_pub_d           : 调用方分配的 GPU buffer (PRIME_BYTES, output)
//   aes_key_d              : 调用方分配的 GPU buffer (16 B, output)
//   out_host_aes_key       : (可选, 传 nullptr 跳过) 函数内部 host 独立算出的
//                            16 字节 AES 主密钥透传给调用方,便于测试做对照
//   out_host_device_pub    : (可选, 传 nullptr 跳过) host 从 wire 收到的
//                            PRIME_BYTES device 公钥,便于测试做对照
//
//   返回 true 时:
//     - 协议层全部验证通过 (SHA256 / HMAC / 哈希链)
//     - GPU 上的 3 块 output buffer 已写入完毕、可安全读取
//     - out_host_* 已填充 (如果传入了非空指针)
//
//   关于 cross-validation:
//     本函数 *不* 做 cudaMemcpy + memcmp 验证 GPU 上 AES key / device_pub
//     是否等于 host 的版本。需要这种对照的调用方应自行实现 (见 main.cpp)。
bool cukex_establish_session(CukexChannel&    ch,
                             uint32_t         checksum,
                             const uint32_t*  checksum_d,
                             uint8_t*         device_priv_d,
                             uint8_t*         device_pub_d,
                             uint8_t*         aes_key_d,
                             const uint8_t*   prime_le,  uint32_t prime_len,
                             const uint8_t*   gen_le,    uint32_t gen_len,
                             uint8_t*         out_host_aes_key      = nullptr,
                             uint8_t*         out_host_device_pub   = nullptr);

#ifdef __cplusplus
}
#endif