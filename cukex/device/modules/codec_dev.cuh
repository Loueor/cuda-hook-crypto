// =============================================================
//  codec_dev.cuh
//  通信消息编解码 (device 端)
//
//  分三层:
//    Layer 1: TLV 原语        append_tlv / parse_tlv_set
//    Layer 2: CommMessage     pack_comm_message / unpack_comm_message
//    Layer 3: Step 专用       build_init_ack / build_dh_step{1,2,3}_ack
//
//  Wire 布局参考 cukex_wire.h。
// =============================================================
#pragma once
#include "modules/dev_common.cuh"

// =============================================================
//  Layer 1: TLV 原语
// =============================================================

// ── 写入一条 TLV (type, len-LE16, val) 到 buf[offset...] ──
__device__ __forceinline__
bool append_tlv(uint8_t* buf, uint32_t& offset, uint32_t max_len,
                uint8_t type, const uint8_t* val, uint32_t vlen)
{
    if (vlen > 0xFFFFU) return false;
    if (offset + 3u + vlen > max_len) return false;
    buf[offset++] = type;
    buf[offset++] = (uint8_t)( vlen        & 0xFF);    // LE low byte
    buf[offset++] = (uint8_t)((vlen >> 8 ) & 0xFF);    // LE high byte
    memcpy(buf + offset, val, vlen);
    offset += vlen;
    return true;
}

// ── 扫描 TLV 流,填充 ParsedTlvSet (只关注 KEX 用到的字段) ──
__device__
ParsedTlvSet parse_tlv_set(const uint8_t* message, uint32_t bufLen)
{
    ParsedTlvSet r;
    uint32_t offset = 0;

    while (offset + 3 <= bufLen) {
        uint8_t  type = message[offset];
        uint16_t len  = (uint16_t)message[offset + 1]
                      | ((uint16_t)message[offset + 2] << 8);
        offset += 3;
        if (offset + len > bufLen) { r.valid = false; return r; }

        switch (type) {
            case TLV_TYPE_PRIME:
                r.prime              = message + offset; r.prime_len              = len; break;
            case TLV_TYPE_GENERATOR:
                r.generator          = message + offset; r.gen_len                = len; break;
            case TLV_TYPE_PRIME_HASH:
                r.prime_hash         = message + offset; r.prime_hash_len         = len; break;
            case TLV_TYPE_GENERATOR_HASH:
                r.generator_hash     = message + offset; r.generator_hash_len     = len; break;
            case TLV_TYPE_NONCE:
                r.nonce              = message + offset; r.nonce_len              = len; break;
            case TLV_TYPE_HMAC:
                r.hmac_num           = message + offset; r.hmac_num_len           = len; break;
            case TLV_TYPE_HASH_FOR_LAST_DIALOG:
                r.hashForLastDialog  = message + offset; r.hashForLastDialog_len  = len; break;
            case TLV_TYPE_HASH_FOR_THIS_DIALOG:
                r.hashForThisDialog  = message + offset; r.hashForThisDialog_len  = len; break;
            case TLV_TYPE_HASH_FOR_NEXT_DIALOG:
                r.hashForNextDialog  = message + offset; r.hashForNextDialog_len  = len; break;
            case TLV_TYPE_DEVICE_KEY:
                r.device_key         = message + offset; r.device_key_len         = len; break;
            case TLV_TYPE_KEY_CONFIRM:
                r.key_confirm        = message + offset; r.key_confirm_len        = len; break;
            // 未知 type 静默忽略
        }
        offset += len;
    }

    r.valid = true;
    return r;
}

// =============================================================
//  Layer 2: CommMessage 头部
// =============================================================

// ── 写入 CommMessage 头部到 buffer 起始处 ──
// 注意:payload 应该已经写在 buffer[BASE_HEADER_SIZE ...] 处,本函数只填头部。
__device__
bool pack_comm_message(uint8_t* buffer,
                       uint8_t  commID, uint32_t pseq, uint8_t ifmac,
                       CommTag  tag,    uint32_t messLen, uint32_t macNum)
{
    uint32_t totalLen = BASE_HEADER_SIZE + messLen;
    if (ifmac == 1) totalLen += FIELD_macNum_len;
    if (totalLen > BUFFER_SIZE) return false;
    if (messLen  > MAX_MESSLEN) return false;

    uint32_t off = 0;
    memcpy(buffer + off, &totalLen, FIELD_totalLen_len); off += FIELD_totalLen_len;
    memcpy(buffer + off, &commID,   FIELD_CommID_len);   off += FIELD_CommID_len;
    memcpy(buffer + off, &pseq,     FIELD_Pesq_len);     off += FIELD_Pesq_len;
    memcpy(buffer + off, &ifmac,    FIELD_IFMAC_len);    off += FIELD_IFMAC_len;
    memcpy(buffer + off, &tag,      FIELD_tag_len);      off += FIELD_tag_len;
    memcpy(buffer + off, &messLen,  FIELD_messLen_len);  off += FIELD_messLen_len;
    // payload 已在外面预先写好,跳过
    if (messLen > 0) off += messLen;
    if (ifmac == 1) memcpy(buffer + off, &macNum, FIELD_macNum_len);
    return true;
}

// ── 解 CommMessage 头部,返回 payload 指针 + 字段拷贝 ──
__device__
UnpackedCommMessage unpack_comm_message(const volatile uint8_t* buffer)
{
    UnpackedCommMessage r;
    // volatile 用于防止编译器缓存 pinned memory 读取,memcpy 需要去 volatile
    const uint8_t* buf = const_cast<const uint8_t*>(buffer);
    uint32_t off = 0;

    memcpy(&r.TotalLen, buf + off, FIELD_totalLen_len); off += FIELD_totalLen_len;
    memcpy(&r.commID,   buf + off, FIELD_CommID_len);   off += FIELD_CommID_len;
    memcpy(&r.pseq,     buf + off, FIELD_Pesq_len);     off += FIELD_Pesq_len;
    memcpy(&r.ifmac,    buf + off, FIELD_IFMAC_len);    off += FIELD_IFMAC_len;
    memcpy(&r.tag,      buf + off, FIELD_tag_len);      off += FIELD_tag_len;
    memcpy(&r.messLen,  buf + off, FIELD_messLen_len);  off += FIELD_messLen_len;

    r.messageData = buf + off;
    if (r.ifmac == 1) {
        memcpy(&r.macNum, buf + off + r.messLen, FIELD_macNum_len);
    } else {
        r.macNum = 0;
    }
    r.valid = UnpackedRight;
    return r;
}

// ── 取 slot->HostData 中 payload 写入起始指针 (即 BASE_HEADER_SIZE 之后) ──
__device__ __forceinline__
void get_host_payload_ptr(uint8_t*& out_ptr, volatile CukexCommSlot* slot)
{
    out_ptr = const_cast<uint8_t*>(slot->HostData + BASE_HEADER_SIZE);
}

// =============================================================
//  Layer 3: Step 专用 ACK 消息构造 (device → host)
// =============================================================

// ── INIT_DEVICE_ACK_1: generator_hash + nonce(Dn0) ──
__device__
uint32_t build_init_ack(uint8_t* payload_buf,
                        const uint8_t* generator_hash, uint32_t gh_len,
                        const uint8_t* nonce_bytes,    uint32_t nonce_len)
{
    uint32_t off = 0;
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_GENERATOR_HASH, generator_hash, gh_len);
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_NONCE,          nonce_bytes,    nonce_len);
    return off;
}

// ── DH_STEP_1_DEVICE_ACK: hmac + Dn3 ──
__device__
uint32_t build_dh_step1_ack(uint8_t* payload_buf,
                            const uint8_t* hmac, uint32_t hmac_len,
                            const uint8_t* Dn3,  uint32_t Dn3_len)
{
    uint32_t off = 0;
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_HMAC,                  hmac, hmac_len);
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_HASH_FOR_NEXT_DIALOG,  Dn3,  Dn3_len);
    return off;
}

// ── DH_STEP_2_DEVICE_ACK: hmac + Dn2_new + device_pub_key ──
__device__
uint32_t build_dh_step2_ack(uint8_t* payload_buf,
                            const uint8_t* hmac,    uint32_t hmac_len,
                            const uint8_t* Dn2,     uint32_t Dn2_len,
                            const uint8_t* pub_key, uint32_t pub_key_len)
{
    uint32_t off = 0;
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_HMAC,                  hmac,    hmac_len);
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_HASH_FOR_NEXT_DIALOG,  Dn2,     Dn2_len);
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_DEVICE_KEY,            pub_key, pub_key_len);
    return off;
}

// ── DH_STEP_3_DEVICE_ACK: nonce (final device nonce) + key-confirm MAC ──
//   confirm_mac = HMAC(K_confirm, checksum), 供 host 确认双方 AES 派生一致。
//   confirm_mac 传 nullptr / confirm_len=0 时退化为只发 nonce (向后兼容)。
__device__
uint32_t build_dh_step3_ack(uint8_t* payload_buf,
                            const uint8_t* nonce_bytes, uint32_t nonce_len,
                            const uint8_t* confirm_mac, uint32_t confirm_len)
{
    uint32_t off = 0;
    append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_NONCE, nonce_bytes, nonce_len);
    if (confirm_mac && confirm_len > 0) {
        append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_KEY_CONFIRM,
                   confirm_mac, confirm_len);
    }
    return off;
}
