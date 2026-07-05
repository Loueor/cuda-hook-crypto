// =============================================================
//  handshake.cpp
//  CUKEX host 端 4 步握手实现
//
//  本次重构:
//    - do_dh3 不再做 GPU buffer 内容对照验证 (5a/5b 移除)
//    - do_dh3 仍然 wait_for_kernel_done(),保证 GPU buffer 写完
//    - establish_session 通过可选输出参数把 host 算的 AES/pub 给调用方
// =============================================================
#include "handshake.h"
#include "codec_host.h"
#include "crypto_host.h"
#include "auth_host.h"

static inline void reset_slot_for_next(volatile CukexCommSlot* slot)
{
    __sync_synchronize();
    slot->status = SLOT_EMPTY;
    __sync_synchronize();
}

// =============================================================
//  Step 1: INIT
// =============================================================
bool cukex_host_do_init(CukexChannel& ch, CukexHostSession& s)
{
    volatile CukexCommSlot* slot = &ch.queue()->slot;

    host_sha256(s.prime, s.prime_len, s.prime_hash);

    if (!host_dh_generate_keypair(s.prime, s.prime_len,
                                  s.generator, s.gen_len,
                                  s.host_priv, s.host_pub)) {
        fprintf(stderr, "[CUKEX] init: keypair generation failed\n");
        return false;
    }

    host_derive_hash_chain(s.host_pub, PRIME_BYTES, s.Hn2, s.Hn3);

    uint8_t* payload;
    host_get_device_payload_ptr(payload, slot);
    uint32_t mlen = host_build_init_req(
        payload,
        s.prime,      s.prime_len,
        s.prime_hash, SHA256_OUTPUT_LEN_BYTES,
        s.generator,  s.gen_len);

    host_pack_comm_message(const_cast<uint8_t*>(slot->DeviceData),
                           s.commID, s.pseq, 0,
                           INIT_HOST_REQ_1, mlen, 0);

    ch.submit_request();
    if (!ch.wait_for_response()) return false;

    auto msg = host_unpack_comm_message(slot->HostData);
    if (msg.tag != INIT_DEVICE_ACK_1) {
        fprintf(stderr, "[CUKEX] init: bad ack tag %u\n", (unsigned)msg.tag);
        return false;
    }
    auto pim = host_parse_tlv_set(msg.messageData, msg.messLen);
    if (!pim.valid || !pim.generator_hash || !pim.nonce) {
        fprintf(stderr, "[CUKEX] init: missing TLVs in ack\n");
        return false;
    }

    if (!host_verify_sha256(s.generator, s.gen_len, pim.generator_hash)) {
        fprintf(stderr, "[CUKEX] init: generator_hash mismatch\n");
        return false;
    }

    if (pim.nonce_len != NONCE_GEN_BY_DEVICE_BYTES) {
        fprintf(stderr, "[CUKEX] init: Dn0 length %u != expected %u\n",
                pim.nonce_len, (unsigned)NONCE_GEN_BY_DEVICE_BYTES);
        return false;
    }
    memcpy(s.device_nonce, pim.nonce, NONCE_GEN_BY_DEVICE_BYTES);

    reset_slot_for_next(slot);
    s.pseq++;
    return true;
}

// =============================================================
//  Step 2: DH_STEP_1
//    验 HMAC(checksum, Dn3): 第一道完整性校验
// =============================================================
bool cukex_host_do_dh1(CukexChannel& ch, CukexHostSession& s)
{
    volatile CukexCommSlot* slot = &ch.queue()->slot;

    uint8_t hash_of_Dn0[SHA256_OUTPUT_LEN_BYTES];
    host_sha256(s.device_nonce, NONCE_GEN_BY_DEVICE_BYTES, hash_of_Dn0);

    uint8_t* payload;
    host_get_device_payload_ptr(payload, slot);
    uint32_t mlen = host_build_dh_step1_req(
        payload,
        hash_of_Dn0, SHA256_OUTPUT_LEN_BYTES,
        s.Hn3,       SHA256_OUTPUT_LEN_BYTES);

    host_pack_comm_message(const_cast<uint8_t*>(slot->DeviceData),
                           s.commID, s.pseq, 0,
                           DH_STEP_1_HOST_REQ, mlen, 0);

    ch.submit_request();
    if (!ch.wait_for_response()) return false;

    auto msg = host_unpack_comm_message(slot->HostData);
    if (msg.tag != DH_STEP_1_DEVICE_ACK) {
        fprintf(stderr, "[CUKEX] dh1: bad ack tag %u\n", (unsigned)msg.tag);
        return false;
    }
    auto pim = host_parse_tlv_set(msg.messageData, msg.messLen);
    if (!pim.valid || !pim.hmac_num || !pim.hashForNextDialog) {
        fprintf(stderr, "[CUKEX] dh1: missing TLVs\n");
        return false;
    }

    uint8_t expected_hmac[HMAC_OUTPUT_LEN_BYTES];
    host_hmac_with_checksum(s.checksum,
                            pim.hashForNextDialog, pim.hashForNextDialog_len,
                            expected_hmac);
    if (memcmp(expected_hmac, pim.hmac_num, HMAC_OUTPUT_LEN_BYTES) != 0) {
        fprintf(stderr, "[CUKEX] dh1: HMAC mismatch "
                        "(host/device checksum disagreement?)\n");
        return false;
    }

    memcpy(s.expected_device_hash, pim.hashForNextDialog, SHA256_OUTPUT_LEN_BYTES);

    reset_slot_for_next(slot);
    s.pseq++;
    return true;
}

// =============================================================
//  Step 3: DH_STEP_2
//    验 SHA256(Dn2) == Dn3: device 哈希链反向揭露的连贯性
// =============================================================
bool cukex_host_do_dh2(CukexChannel& ch, CukexHostSession& s)
{
    volatile CukexCommSlot* slot = &ch.queue()->slot;

    uint8_t* payload;
    host_get_device_payload_ptr(payload, slot);
    uint32_t mlen = host_build_dh_step2_req(
        payload, s.Hn2, SHA256_OUTPUT_LEN_BYTES);

    host_pack_comm_message(const_cast<uint8_t*>(slot->DeviceData),
                           s.commID, s.pseq, 0,
                           DH_STEP_2_HOST_REQ, mlen, 0);

    ch.submit_request();
    if (!ch.wait_for_response()) return false;

    auto msg = host_unpack_comm_message(slot->HostData);
    if (msg.tag != DH_STEP_2_DEVICE_ACK) {
        fprintf(stderr, "[CUKEX] dh2: bad ack tag %u\n", (unsigned)msg.tag);
        return false;
    }
    auto pim = host_parse_tlv_set(msg.messageData, msg.messLen);
    if (!pim.valid || !pim.hmac_num || !pim.hashForNextDialog || !pim.device_key) {
        fprintf(stderr, "[CUKEX] dh2: missing TLVs\n");
        return false;
    }

    if (!host_verify_sha256(pim.hashForNextDialog, pim.hashForNextDialog_len,
                            s.expected_device_hash)) {
        fprintf(stderr, "[CUKEX] dh2: SHA256(Dn2) != Dn3 (device chain broken)\n");
        return false;
    }

    if (pim.device_key_len != PRIME_BYTES) {
        fprintf(stderr, "[CUKEX] dh2: device_pub length %u != %u\n",
                pim.device_key_len, (unsigned)PRIME_BYTES);
        return false;
    }
    memcpy(s.device_pub,           pim.device_key,         PRIME_BYTES);
    memcpy(s.saved_device_hmac,    pim.hmac_num,           HMAC_OUTPUT_LEN_BYTES);
    memcpy(s.expected_device_hash, pim.hashForNextDialog,  SHA256_OUTPUT_LEN_BYTES);

    reset_slot_for_next(slot);
    s.pseq++;
    return true;
}

// =============================================================
//  Step 4: DH_STEP_3
//
//  做的事情 (按顺序):
//    1. 重建 Dn1/Dn2,验 device 哈希链最深层
//    2. 用 Dn1 验 Step 3 留下的 HMAC
//    3. 算 shared_key + AES key
//    4. wait_for_kernel_done() 等 kernel 完全退出 (保证 GPU buffer 已写完)
//
//  本步 *不再* 做 GPU/host cross-validation。
//  调用方拿到 host 算的 aes128_key 和 device_pub 后,自行决定是否做对照。
// =============================================================
bool cukex_host_do_dh3(CukexChannel& ch, CukexHostSession& s)
{
    volatile CukexCommSlot* slot = &ch.queue()->slot;

    uint8_t* payload;
    host_get_device_payload_ptr(payload, slot);
    uint32_t mlen = host_build_dh_step3_req(payload, s.host_pub, PRIME_BYTES);

    host_pack_comm_message(const_cast<uint8_t*>(slot->DeviceData),
                           s.commID, s.pseq, 0,
                           DH_STEP_3_HOST_REQ, mlen, 0);

    ch.submit_request();
    if (!ch.wait_for_response()) return false;

    auto msg = host_unpack_comm_message(slot->HostData);
    if (msg.tag != DH_STEP_3_DEVICE_ACK) {
        fprintf(stderr, "[CUKEX] dh3: bad ack tag %u\n", (unsigned)msg.tag);
        return false;
    }
    auto pim = host_parse_tlv_set(msg.messageData, msg.messLen);
    if (!pim.valid || !pim.nonce) {
        fprintf(stderr, "[CUKEX] dh3: missing nonce TLV\n");
        return false;
    }
    if (pim.nonce_len != NONCE_GEN_BY_DEVICE_BYTES) {
        fprintf(stderr, "[CUKEX] dh3: nonce length %u != %u\n",
                pim.nonce_len, (unsigned)NONCE_GEN_BY_DEVICE_BYTES);
        return false;
    }
    memcpy(s.device_nonce, pim.nonce, NONCE_GEN_BY_DEVICE_BYTES);

    // ── 1. 重建 device 哈希链 Dn1 / Dn2,验 Dn2 ──
    uint8_t Dn1_re[SHA256_OUTPUT_LEN_BYTES];
    uint8_t Dn2_re[SHA256_OUTPUT_LEN_BYTES];
    {
        uint8_t buf[sizeof(s.checksum) + NONCE_GEN_BY_DEVICE_BYTES];
        memcpy(buf,                       &s.checksum,    sizeof(s.checksum));
        memcpy(buf + sizeof(s.checksum),  s.device_nonce, NONCE_GEN_BY_DEVICE_BYTES);
        host_sha256(buf, sizeof(buf), Dn1_re);
    }
    host_sha256(Dn1_re, SHA256_OUTPUT_LEN_BYTES, Dn2_re);

    if (memcmp(Dn2_re, s.expected_device_hash, SHA256_OUTPUT_LEN_BYTES) != 0) {
        fprintf(stderr, "[CUKEX] dh3: device hash chain mismatch\n");
        return false;
    }

    // ── 2. 验 Step 3 留下的 HMAC = HMAC(Dn1, device_pub) ──
    uint8_t expected_hmac[HMAC_OUTPUT_LEN_BYTES];
    host_hmac_with_key32(Dn1_re, s.device_pub, PRIME_BYTES, expected_hmac);
    if (memcmp(expected_hmac, s.saved_device_hmac, HMAC_OUTPUT_LEN_BYTES) != 0) {
        fprintf(stderr, "[CUKEX] dh3: HMAC(Dn1, device_pub) verification failed\n");
        return false;
    }

    // ── 3. 算 shared_key + 派生 AES-128 主密钥 ──
    if (!host_dh_compute_shared(s.prime, s.prime_len,
                                s.device_pub, PRIME_BYTES,
                                s.host_priv, PRIME_BYTES,
                                s.shared_key)) {
        fprintf(stderr, "[CUKEX] dh3: shared key computation failed\n");
        return false;
    }
    host_derive_aes128_key(s.shared_key, PRIME_BYTES, s.aes128_key);

    reset_slot_for_next(slot);

    // ── 4. 等 kernel 完全退出 (保证 GPU buffer 已写完,调用方可安全读取) ──
    if (!ch.wait_for_kernel_done()) return false;

    return true;
}

// =============================================================
//  cukex_establish_session: 一站式 API
// =============================================================
bool cukex_establish_session(CukexChannel&    ch,
                             uint32_t         checksum,
                             const uint32_t*  checksum_d,
                             uint8_t*         device_priv_d,
                             uint8_t*         device_pub_d,
                             uint8_t*         aes_key_d,
                             const uint8_t*   prime_le,  uint32_t prime_len,
                             const uint8_t*   gen_le,    uint32_t gen_len,
                             uint8_t*         out_host_aes_key,
                             uint8_t*         out_host_device_pub)
{
    if (prime_len > PRIME_BYTES || gen_len > GEN_BYTES) {
        fprintf(stderr, "[CUKEX] establish: invalid prime/gen length\n");
        return false;
    }
    if (!checksum_d || !device_priv_d || !device_pub_d || !aes_key_d) {
        fprintf(stderr, "[CUKEX] establish: null GPU buffer pointer\n");
        return false;
    }

    uint64_t rng_seed;
    if (!host_random_bytes((uint8_t*)&rng_seed, sizeof(rng_seed))) {
        fprintf(stderr, "[CUKEX] establish: RNG failed\n");
        return false;
    }

    if (!ch.launch_kernel(checksum_d, device_priv_d, device_pub_d,
                          aes_key_d, rng_seed)) {
        return false;
    }

    CukexHostSession s = {};
    s.commID   = 1;
    s.pseq     = 0;
    s.checksum = checksum;
    memcpy(s.prime,     prime_le, prime_len);
    s.prime_len = prime_len;
    memcpy(s.generator, gen_le,   gen_len);
    s.gen_len   = gen_len;

    if (!cukex_host_do_init(ch, s)) return false;
    if (!cukex_host_do_dh1 (ch, s)) return false;
    if (!cukex_host_do_dh2 (ch, s)) return false;
    if (!cukex_host_do_dh3 (ch, s)) return false;

    // 协议层全部通过。把 host 算的版本透给调用方 (如果它想要的话)。
    if (out_host_aes_key) {
        memcpy(out_host_aes_key, s.aes128_key, AES_128_KEY_LENGTH_BYTES);
    }
    if (out_host_device_pub) {
        memcpy(out_host_device_pub, s.device_pub, PRIME_BYTES);
    }

    return true;
}