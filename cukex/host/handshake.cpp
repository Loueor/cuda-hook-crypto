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
#include <stdarg.h>

// =============================================================
//  分步日志 (两栖): hook 场景走 hook_log, demo 场景 fallback stderr。
//
//  用 weak 声明 hook_log —— hook 工程链接时用 hook 那份 (受 HOOK_LOG_LEVEL
//  控制); 独立 demo 不链接 hook 库时, weak 符号为 null, 走 stderr。
//
//  开关: 环境变量 CUKEX_HS_LOG=1 打开分步日志 (默认关, 不影响生产/性能)。
//  ★ 只打印指纹 (前 4 字节 hex), 绝不打印完整私钥 / shared / aes 明文。
// =============================================================
extern "C" {
    // hook_log 若存在则用之; 不存在 (demo) 时此弱符号为 nullptr。
    __attribute__((weak))
    void hook_log(int level, unsigned int module_bit, const char* module_name,
                  const char* file, int line, const char* fmt, ...);
}

static bool hs_log_enabled()
{
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("CUKEX_HS_LOG");
        cached = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return cached == 1;
}

static void hs_log(const char* fmt, ...)
{
    if (!hs_log_enabled()) return;
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);

    if (&hook_log) {   // hook 场景: 走统一日志后端 (INFO, module COMMON=0x01)
        hook_log(2, 0x01, "CUKEX-HS", __FILE__, __LINE__, "%s", line);
    } else {           // demo 场景: 直接 stderr
        fprintf(stderr, "[CUKEX-HS] %s\n", line);
    }
}

// 取前 4 字节做指纹 hex (8 hex chars)。安全: 4 字节不足以泄漏密钥。
static void hs_fp(const uint8_t* p, char out[9])
{
    static const char* h = "0123456789abcdef";
    for (int i = 0; i < 4; ++i) {
        out[i*2]   = h[(p[i] >> 4) & 0xF];
        out[i*2+1] = h[p[i] & 0xF];
    }
    out[8] = '\0';
}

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

    {
        char fp_pub[9], fp_non[9];
        hs_fp(s.host_pub, fp_pub);
        hs_fp(s.device_nonce, fp_non);
        hs_log("dh-init : OK  host_pub=%s..  device_nonce(Dn0)=%s..",
               fp_pub, fp_non);
    }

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

    hs_log("dh-1    : OK  HMAC(checksum,Dn3) verified  checksum=0x%08x", s.checksum);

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

    {
        char fp_dpub[9];
        hs_fp(s.device_pub, fp_dpub);
        hs_log("dh-2    : OK  SHA256(Dn2)==Dn3  device_pub=%s..", fp_dpub);
    }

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

    // 存下 device 的 confirm MAC (若 device 发了), 供 do_dh4 验。
    s.have_confirm_mac = false;
    if (pim.key_confirm && pim.key_confirm_len == HMAC_OUTPUT_LEN_BYTES) {
        memcpy(s.recv_confirm_mac, pim.key_confirm, HMAC_OUTPUT_LEN_BYTES);
        s.have_confirm_mac = true;
    }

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

    {
        char fp_aes[9];
        hs_fp(s.aes128_key, fp_aes);
        hs_log("dh-3    : OK  hashchain+HMAC(Dn1,pub) ok  host_aes=%s..", fp_aes);
    }

    reset_slot_for_next(slot);

    // ── 4. 等 kernel 完全退出 (保证 GPU buffer 已写完,调用方可安全读取) ──
    if (!ch.wait_for_kernel_done()) return false;

    return true;
}

// =============================================================
//  Step 5: DH_STEP_4 — 密钥一致性确认 (路 A: 无新往返)
//
//  验 dh3 ACK 里 device 发来的 confirm MAC = HMAC(K_confirm, checksum),
//  其中 K_confirm = SHA256(shared || 0x01)。host 用自己算的 shared 复算并
//  比对。一致 → 双方从各自独立算的 shared 派生出的密钥一致 (AES 确认成功),
//  且因 checksum 进了 HMAC, 同时再次确认完整性。
//
//  注意: 不发请求、不等响应 (kernel 在 dh3 后已退出)。纯 host 侧比对。
//  失败语义: 返回 false。上层 (establish_session) 视同握手失败。
// =============================================================
bool cukex_host_do_dh4(CukexChannel& /*ch*/, CukexHostSession& s)
{
    if (!s.have_confirm_mac) {
        // device 没发 confirm MAC (旧 cubin?)。按 fail-closed 处理: 报错。
        // 若想向后兼容旧 cubin, 可改成 return true + 告警; 这里选严格。
        fprintf(stderr, "[CUKEX] dh4: device did not send key-confirm MAC\n");
        hs_log("dh-4    : FAIL  no confirm MAC from device");
        return false;
    }

    // K_confirm = SHA256(shared || 0x01), expected = HMAC(K_confirm, checksum)
    uint8_t k_confirm[SHA256_OUTPUT_LEN_BYTES];
    host_derive_confirm_key(s.shared_key, PRIME_BYTES, k_confirm);

    uint8_t expected[HMAC_OUTPUT_LEN_BYTES];
    host_hmac_sha256(k_confirm, SHA256_OUTPUT_LEN_BYTES,
                     (const uint8_t*)&s.checksum, sizeof(s.checksum),
                     expected);

    int mism = memcmp(expected, s.recv_confirm_mac, HMAC_OUTPUT_LEN_BYTES);

    // 清零确认子密钥 (用完即焚)
    { volatile uint8_t* v = (volatile uint8_t*)k_confirm;
      for (uint32_t i = 0; i < SHA256_OUTPUT_LEN_BYTES; ++i) v[i] = 0; }

    if (mism != 0) {
        fprintf(stderr, "[CUKEX] dh4: KEY CONFIRM MISMATCH "
                        "(host/GPU AES 派生不一致!)\n");
        hs_log("dh-4    : FAIL  key-confirm HMAC MISMATCH");
        return false;
    }

    hs_log("dh-4    : OK  key-confirm HMAC(K_confirm,checksum) MATCH");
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

    // ── TRNG 熵池: 内部分配, 用完清零释放, 对上层完全透明 ──
    //   布局 (必须与 cukex_kernel.cu 的 ENTROPY_OFF_* 宏一致):
    //     [0..255]   私钥候选料 (PRIME_BYTES)
    //     [256..383] nonce Dn0  (NONCE_GEN_BY_DEVICE_BYTES)
    //     [384..511] nonce dh1  (NONCE_GEN_BY_DEVICE_BYTES)
    const uint32_t ENTROPY_POOL_BYTES =
        (uint32_t)PRIME_BYTES + 2u * (uint32_t)NONCE_GEN_BY_DEVICE_BYTES;

    uint8_t* entropy_pool_d = nullptr;
    if (cudaMalloc((void**)&entropy_pool_d, ENTROPY_POOL_BYTES) != cudaSuccess) {
        fprintf(stderr, "[CUKEX] establish: entropy pool cudaMalloc failed\n");
        return false;
    }

    // grid 级 race-condition TRNG 产真随机熵池 (私钥/nonce 全程不出 GPU)
    if (!ch.generate_entropy_pool(entropy_pool_d, ENTROPY_POOL_BYTES)) {
        fprintf(stderr, "[CUKEX] establish: entropy pool generation failed\n");
        cudaMemset(entropy_pool_d, 0, ENTROPY_POOL_BYTES);
        cudaFree(entropy_pool_d);
        return false;
    }

    if (!ch.launch_kernel(checksum_d, device_priv_d, device_pub_d,
                          aes_key_d, entropy_pool_d)) {
        cudaMemset(entropy_pool_d, 0, ENTROPY_POOL_BYTES);
        cudaFree(entropy_pool_d);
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

    // 握手失败也要清零释放熵池 (含私钥候选料, 不留显存残迹)。
    // 用一个小 lambda 统一收尾, 避免每个 return 点重复。
    auto cleanup_entropy = [&]() {
        if (entropy_pool_d) {
            cudaMemset(entropy_pool_d, 0, ENTROPY_POOL_BYTES);
            cudaFree(entropy_pool_d);
            entropy_pool_d = nullptr;
        }
    };

    if (!cukex_host_do_init(ch, s)) { cleanup_entropy(); return false; }
    if (!cukex_host_do_dh1 (ch, s)) { cleanup_entropy(); return false; }
    if (!cukex_host_do_dh2 (ch, s)) { cleanup_entropy(); return false; }
    if (!cukex_host_do_dh3 (ch, s)) { cleanup_entropy(); return false; }
    if (!cukex_host_do_dh4 (ch, s)) { cleanup_entropy(); return false; }

    // 协议层全部通过。把 host 算的版本透给调用方 (如果它想要的话)。
    if (out_host_aes_key) {
        memcpy(out_host_aes_key, s.aes128_key, AES_128_KEY_LENGTH_BYTES);
    }
    if (out_host_device_pub) {
        memcpy(out_host_device_pub, s.device_pub, PRIME_BYTES);
    }

    // 熵池已被 device 消费完毕, 清零释放 (私钥候选料不留显存残迹)。
    cleanup_entropy();

    return true;
}