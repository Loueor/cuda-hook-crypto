// =============================================================
//  cukex_config.h
//  CUKEX (CUDA Key EXchange) - 编译期常量配置
//
//  Host 和 Device 共享。本文件只包含纯标量常量,
//  不依赖任何外部库 (OpenSSL / CUDA / CGBN 都不引入)。
// =============================================================
#pragma once

// ── DH 素数位数 ──
// 通过 Makefile 的 -DPRIME_2048 / 3072 / 4096 选择,默认 2048。
#ifdef PRIME_2048
  #define PRIME_BITS 2048
#elif defined(PRIME_3072)
  #define PRIME_BITS 3072
#elif defined(PRIME_4096)
  #define PRIME_BITS 4096
#else
  #define PRIME_BITS 2048
#endif

#define PRIME_WORDS  ((PRIME_BITS + 31) / 32)
#define PRIME_BYTES  (PRIME_WORDS * 4)

// ── DH 生成元 ──
// 实际只用一个字节 (g=2),为了对齐到 32-bit word 仍按 4 字节处理。
#define GEN_BITS   8
#define GEN_WORDS  ((GEN_BITS + 31) / 32)
#define GEN_BYTES  (GEN_WORDS * 4)

// ── 哈希 / HMAC 输出长度 ──
#define SHA256_OUTPUT_LEN_BYTES   32
#define HMAC_OUTPUT_LEN_BYTES     32   // HMAC-SHA256 同 SHA256

// ── Device 端生成的随机 nonce (128 字节) ──
#define NONCE_GEN_BY_DEVICE_WORDS   32
#define NONCE_GEN_BY_DEVICE_BYTES   (NONCE_GEN_BY_DEVICE_WORDS * 4)

// ── 最终协商产物:16 字节 AES-128 主密钥 ──
// 注意:本工程只产出主密钥,不做 round key 扩展。
//      使用方拿到 16 字节后自行 AES key schedule。
#define AES_128_KEY_LENGTH_BYTES  16

// ── Pinned-memory 通信缓冲 ──
#define BUFFER_SIZE        1024
#define CUKEX_QUEUE_SIZE   1        // 一次性 KEX,单 slot 足够
