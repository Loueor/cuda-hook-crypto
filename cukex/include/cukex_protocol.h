// =============================================================
//  cukex_protocol.h
//  CUKEX - 协议层枚举与常量
//
//  Host ↔ Device 4 步握手:
//    INIT_HOST_REQ_1       → INIT_DEVICE_ACK_1     (交换 prime/generator,获取 Dn0)
//    DH_STEP_1_HOST_REQ    → DH_STEP_1_DEVICE_ACK  (挑战哈希链 Hn3,获取 mac + Dn3)
//    DH_STEP_2_HOST_REQ    → DH_STEP_2_DEVICE_ACK  (揭示 Hn2,获取 device pub key)
//    DH_STEP_3_HOST_REQ    → DH_STEP_3_DEVICE_ACK  (揭示 Hn1,完成共享密钥)
// =============================================================
#pragma once
#include <stdint.h>

// ── Slot 状态机 ──
// Host  写 SLOT_HOST_REQ → Device 读到后处理 → Device 写 SLOT_DEVICE_RSP
enum SlotStatus : uint8_t {
    SLOT_EMPTY      = 0,
    SLOT_HOST_REQ   = 2,
    SLOT_DEVICE_RSP = 3,
    SLOT_ERROR      = 4
};

// ── 消息 tag (仅 KEX 8 个) ──
typedef enum : uint8_t {
    INIT_HOST_REQ_1       = 0,
    INIT_DEVICE_ACK_1     = 1,
    DH_STEP_1_HOST_REQ    = 2,
    DH_STEP_1_DEVICE_ACK  = 3,
    DH_STEP_2_HOST_REQ    = 4,
    DH_STEP_2_DEVICE_ACK  = 5,
    DH_STEP_3_HOST_REQ    = 6,
    DH_STEP_3_DEVICE_ACK  = 7,
    TAG_NONE              = 0xFF    // 哨兵:消息未解析或已消费
} CommTag;

// ── UnpackedCommMessage::valid 状态 ──
enum UnpackedValidity : uint8_t {
    UnpackedInvalid  = 0,
    UnpackedRight    = 1,
    WAITING_FOR_NEXT = 2             // device 端:本 msg 已消费,等待下一条
};

// ── TLV type 编号 (仅 KEX 用到的 10 种) ──
// 原工程定义了 15 种,以下 5 种本工程不再使用:
//   3  SESSION_ID     —— 定义但未使用
//   11 HOST_KEY       —— 定义但未使用 (host pub key 借道 HASH_FOR_NEXT_DIALOG)
//   13 ADDRESS        —— 加密相关
//   14 LENGTH_OF_DATA —— 加密相关
//   15 TAG            —— GCM tag,加密相关
#define TLV_TYPE_PRIME                 1
#define TLV_TYPE_GENERATOR             2
#define TLV_TYPE_PRIME_HASH            4
#define TLV_TYPE_GENERATOR_HASH        5
#define TLV_TYPE_NONCE                 6
#define TLV_TYPE_HASH_FOR_LAST_DIALOG  7
#define TLV_TYPE_HASH_FOR_THIS_DIALOG  8
#define TLV_TYPE_HMAC                  9
#define TLV_TYPE_HASH_FOR_NEXT_DIALOG 10
#define TLV_TYPE_DEVICE_KEY           12

// ── 密钥一致性确认 (第二件事新增) ──
//   DH_STEP_3_DEVICE_ACK 里附带的确认 MAC:
//     confirm_mac = HMAC(K_confirm, checksum)
//     K_confirm   = SHA256(shared || 0x01)   (独立确认子密钥, 不是主 AES 密钥)
//   host 用自己算的 shared 复算并比对, 确认双方 AES 派生一致。
//   (原号 13 在原工程注释为 ADDRESS, 本工程未用, 此处复用为确认 MAC。)
#define TLV_TYPE_KEY_CONFIRM          13
