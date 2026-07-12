// =============================================================
//  codec_host.cpp
//  Host 端通信消息编解码实现
// =============================================================
#include "codec_host.h"

// =============================================================
//  Layer 1: TLV
// =============================================================

bool host_append_tlv(uint8_t* buf, uint32_t& offset, uint32_t max_len,
                     uint8_t type, const uint8_t* val, uint32_t vlen)
{
    if (vlen > 0xFFFFU) return false;
    if (offset + 3u + vlen > max_len) {
        fprintf(stderr, "[CUKEX] TLV overflow: type=%u vlen=%u\n", type, vlen);
        return false;
    }
    buf[offset++] = type;
    buf[offset++] = (uint8_t)( vlen        & 0xFF);   // LE low byte
    buf[offset++] = (uint8_t)((vlen >>  8) & 0xFF);   // LE high byte
    memcpy(buf + offset, val, vlen);
    offset += vlen;
    return true;
}

ParsedTlvSet host_parse_tlv_set(const uint8_t* message, uint32_t bufLen)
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
//  Layer 2: CommMessage
// =============================================================

bool host_pack_comm_message(uint8_t* buffer,
                            uint8_t  commID, uint32_t pseq, uint8_t ifmac,
                            CommTag  tag,    uint32_t messLen, uint32_t macNum)
{
    uint32_t totalLen = BASE_HEADER_SIZE + messLen;
    if (ifmac == 1) totalLen += FIELD_macNum_len;
    if (totalLen > BUFFER_SIZE) {
        fprintf(stderr, "[CUKEX] CommMessage overflow: %u > %u\n", totalLen, BUFFER_SIZE);
        return false;
    }
    if (messLen > MAX_MESSLEN) {
        fprintf(stderr, "[CUKEX] payload too long: %u > %u\n", messLen, MAX_MESSLEN);
        return false;
    }

    uint32_t off = 0;
    memcpy(buffer + off, &totalLen, FIELD_totalLen_len); off += FIELD_totalLen_len;
    memcpy(buffer + off, &commID,   FIELD_CommID_len);   off += FIELD_CommID_len;
    memcpy(buffer + off, &pseq,     FIELD_Pesq_len);     off += FIELD_Pesq_len;
    memcpy(buffer + off, &ifmac,    FIELD_IFMAC_len);    off += FIELD_IFMAC_len;
    memcpy(buffer + off, &tag,      FIELD_tag_len);      off += FIELD_tag_len;
    memcpy(buffer + off, &messLen,  FIELD_messLen_len);  off += FIELD_messLen_len;
    if (messLen > 0) off += messLen;
    if (ifmac == 1) memcpy(buffer + off, &macNum, FIELD_macNum_len);
    return true;
}

UnpackedCommMessage host_unpack_comm_message(const volatile uint8_t* buffer)
{
    UnpackedCommMessage r;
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

void host_get_device_payload_ptr(uint8_t*& out_ptr, volatile CukexCommSlot* slot)
{
    out_ptr = const_cast<uint8_t*>(slot->DeviceData + BASE_HEADER_SIZE);
}

// =============================================================
//  Layer 3: Step 请求构造 (host → device)
// =============================================================

uint32_t host_build_init_req(uint8_t* payload_buf,
                             const uint8_t* prime,      uint32_t prime_len,
                             const uint8_t* prime_hash, uint32_t prime_hash_len,
                             const uint8_t* generator,  uint32_t gen_len)
{
    uint32_t off = 0;
    host_append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_PRIME,      prime,      prime_len);
    host_append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_PRIME_HASH, prime_hash, prime_hash_len);
    host_append_tlv(payload_buf, off, MAX_MESSLEN, TLV_TYPE_GENERATOR,  generator,  gen_len);
    return off;
}

uint32_t host_build_dh_step1_req(uint8_t* payload_buf,
                                 const uint8_t* hash_of_Dn0, uint32_t hash_of_Dn0_len,
                                 const uint8_t* Hn3,         uint32_t Hn3_len)
{
    uint32_t off = 0;
    host_append_tlv(payload_buf, off, MAX_MESSLEN,
                    TLV_TYPE_HASH_FOR_LAST_DIALOG, hash_of_Dn0, hash_of_Dn0_len);
    host_append_tlv(payload_buf, off, MAX_MESSLEN,
                    TLV_TYPE_NONCE,                Hn3,         Hn3_len);
    return off;
}

uint32_t host_build_dh_step2_req(uint8_t* payload_buf,
                                 const uint8_t* Hn2, uint32_t Hn2_len)
{
    uint32_t off = 0;
    host_append_tlv(payload_buf, off, MAX_MESSLEN,
                    TLV_TYPE_HASH_FOR_NEXT_DIALOG, Hn2, Hn2_len);
    return off;
}

uint32_t host_build_dh_step3_req(uint8_t* payload_buf,
                                 const uint8_t* Hn1, uint32_t Hn1_len)
{
    uint32_t off = 0;
    host_append_tlv(payload_buf, off, MAX_MESSLEN,
                    TLV_TYPE_HASH_FOR_NEXT_DIALOG, Hn1, Hn1_len);
    return off;
}
