// =============================================================
//  cukex_wire.h
//  CUKEX - 通信缓冲结构 (Host ↔ Device 共享内存布局)
//
//  本头文件中所有 struct 的字段顺序、对齐方式必须 host 和
//  device 两侧严格一致 —— 改动需同步修改 host 和 device 端代码。
// =============================================================
#pragma once
#include <stdint.h>
#include "cukex_config.h"
#include "cukex_protocol.h"

// ── CommMessage 头字段长度 (BASE_HEADER_SIZE = 15 字节) ──
//
//  Wire 布局:
//    [0..3]   totalLen   (LE uint32)  整包总长度
//    [4]      CommID                  通信通道 ID
//    [5..8]   pseq       (LE uint32)  packet sequence number
//    [9]      IFMAC                   尾部是否带 macNum (KEX 全程为 0)
//    [10]     tag                     CommTag
//    [11..14] messLen    (LE uint32)  payload 长度
//    [15..]   payload (TLV 序列)
//    [尾部]   macNum     (LE uint32)  仅 IFMAC=1 时存在
enum {
    FIELD_totalLen_len = 4,
    FIELD_CommID_len   = 1,
    FIELD_Pesq_len     = 4,
    FIELD_IFMAC_len    = 1,
    FIELD_tag_len      = 1,
    FIELD_messLen_len  = 4,
    FIELD_macNum_len   = 4,
};

#define BASE_HEADER_SIZE  (FIELD_totalLen_len + FIELD_CommID_len + \
                           FIELD_Pesq_len + FIELD_IFMAC_len +      \
                           FIELD_tag_len + FIELD_messLen_len)

#define MAX_MESSLEN  (BUFFER_SIZE - BASE_HEADER_SIZE - FIELD_macNum_len)

enum {
    OFFSET_totalLen = 0,
    OFFSET_CommID   = OFFSET_totalLen + FIELD_totalLen_len,
    OFFSET_Pesq     = OFFSET_CommID   + FIELD_CommID_len,
    OFFSET_IFMAC    = OFFSET_Pesq     + FIELD_Pesq_len,
    OFFSET_tag      = OFFSET_IFMAC    + FIELD_IFMAC_len,
    OFFSET_messLen  = OFFSET_tag      + FIELD_tag_len,
    OFFSET_message  = OFFSET_messLen  + FIELD_messLen_len,
};

// ── 单个通信 slot (host ↔ device 双向缓冲) ──
struct alignas(8) CukexCommSlot {
    uint8_t status;                    // SlotStatus,host/device 通过它握手
    uint8_t HostData[BUFFER_SIZE];     // Device → Host 方向数据
    uint8_t DeviceData[BUFFER_SIZE];   // Host → Device 方向数据
};

// ── 通信队列 ──
// 原工程有 shutdownFlag / IFSYN / slots[8],本工程都不需要:
//   - 一次性 KEX kernel 跑完 4 步即退出,无须 shutdownFlag
//   - 4 步严格同步往返,无须 IFSYN
//   - 单 slot 即可,无须数组
struct alignas(8) CukexCommQueue {
    CukexCommSlot slot;
};

// ── CommMessage 解包结果 (头字段 + payload 指针,不拷贝) ──
struct UnpackedCommMessage {
    const uint8_t* HostMessage = nullptr;
    uint32_t       TotalLen    = 0;
    uint8_t        commID      = 0;
    uint32_t       pseq        = 0;
    uint8_t        ifmac       = 0;
    CommTag        tag         = TAG_NONE;
    const uint8_t* messageData = nullptr;
    uint32_t       messLen     = 0;
    uint32_t       macNum      = 0;
    uint8_t        valid       = UnpackedInvalid;   // 值取自 UnpackedValidity
};

// ── TLV 解包结果 (host 和 device 共用,仅 KEX 字段) ──
//
// 原工程 host 端叫 HostParsedInitMessage、device 端叫 ParsedInitMessage,
// 字段几乎一样但定义两遍,且名字里的 "Init" 误导人 —— 这个 struct
// 在 4 个 step 中都会用。统一改名 ParsedTlvSet。
struct ParsedTlvSet {
    const uint8_t* prime              = nullptr;   uint32_t prime_len              = 0;
    const uint8_t* generator          = nullptr;   uint32_t gen_len                = 0;
    const uint8_t* prime_hash         = nullptr;   uint32_t prime_hash_len         = 0;
    const uint8_t* generator_hash     = nullptr;   uint32_t generator_hash_len     = 0;
    const uint8_t* nonce              = nullptr;   uint32_t nonce_len              = 0;
    const uint8_t* hmac_num           = nullptr;   uint32_t hmac_num_len           = 0;
    const uint8_t* hashForLastDialog  = nullptr;   uint32_t hashForLastDialog_len  = 0;
    const uint8_t* hashForThisDialog  = nullptr;   uint32_t hashForThisDialog_len  = 0;
    const uint8_t* hashForNextDialog  = nullptr;   uint32_t hashForNextDialog_len  = 0;
    const uint8_t* device_key         = nullptr;   uint32_t device_key_len         = 0;
    const uint8_t* key_confirm        = nullptr;   uint32_t key_confirm_len        = 0;
    bool           valid = false;
};
