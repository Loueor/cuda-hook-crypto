// =============================================================
//  cukex_kernel.cu
//
//  CUKEX device kernel - 一次性 4 步密钥协商
//
//  入口函数 cukex_kernel(...) 完成 4 步握手后退出。
//  握手的所有计算产物 (device 私钥 / device 公钥 / AES-128 主密钥)
//  写入 caller 提前在 GPU 上分配好的 3 块 buffer:
//      out_device_priv_d  : PRIME_BYTES 字节,device DH 私钥 (LE wire format)
//      out_device_pub_d   : PRIME_BYTES 字节,device DH 公钥 (LE wire format)
//      out_aes128_key     : 16 字节 AES-128 主密钥
//
//  ⚠ 安全注意:
//    - 把 device 私钥写到 GPU 显存意味着下游 GPU 代码能读到它。
//      调用方应在用完 priv buffer 之后立刻 cudaMemset 清零再 cudaFree。
//    - 普通密钥协商一般只输出 AES key,private key 用完即弃。本设计保留
//      priv 是为了 hook 场景下后续可能的非对称操作。
//
//  Launch 配置:
//      <<<1, max(DH_TPI=32, PRIME_WORDS), 0, stream>>>
// =============================================================

#include "modules/dev_common.cuh"
#include "modules/codec_dev.cuh"
#include "modules/hash_dev.cuh"
#include "modules/rng_dev.cuh"
#include "modules/dh_dev.cuh"
#include "modules/kdf_dev.cuh"
#include "modules/auth_dev.cuh"

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr unsigned int DH_TPI = 32;

// =============================================================
//  熵池布局 (TRNG 预产, host 侧按 512 字节分配并分 4 轮填满)
//    [0   .. 255]  私钥候选料      (PRIME_BYTES = 256, 用于 keypair)
//    [256 .. 383]  nonce Dn0       (NONCE_GEN_BY_DEVICE_BYTES = 128, handle_init)
//    [384 .. 511]  nonce (dh1)     (128, handle_dh1)
//  三段偏移在此定义, host / device 必须一致。
// =============================================================
#define ENTROPY_OFF_PRIV       0
#define ENTROPY_OFF_NONCE0     (PRIME_BYTES)
#define ENTROPY_OFF_NONCE1     (PRIME_BYTES + NONCE_GEN_BY_DEVICE_BYTES)
#define ENTROPY_TOTAL_BYTES    (PRIME_BYTES + 2 * NONCE_GEN_BY_DEVICE_BYTES)

// =============================================================
//  race-condition TRNG kernel (grid 级)
//
//  熵来源: 多个 block 中 threadId 相同的线程并发抢写同一块 X[threadId],
//  GPU 调度顺序的物理不确定性 → 真随机位。cg::this_grid().sync() 让尽可能
//  多的 block 在同一时刻抢同一批地址, 放大竞争强度。
//
//  ★ 必须用 cudaLaunchCooperativeKernel / cuLaunchCooperativeKernel 启动
//    (grid sync 要求所有 block 同时驻留)。普通 launch 会死锁。
//
//  一次 launch 产 (blockDim.x / 8) 字节写入 R (只 block 0 输出, 与原版一致,
//  经 TestU01/FIPS/ENT 验证)。host 侧多轮拼够 ENTROPY_TOTAL_BYTES。
//
//  与原 race_conditions_gpu_trng.cu 的 myGeneratorKernel 逻辑一致, 仅命名/
//  注释接入本工程。X/R 由 host 分配, 每轮 host 负责 memset(X,0) reset。
// =============================================================
extern "C" __global__
void cukex_trng_kernel(uint8_t* X, uint8_t* R)
{
    constexpr int BITS_PER_BYTE = 8;
    constexpr int WARP = 32;

    const int threadId        = threadIdx.x;
    const int threadsPerBlock = blockDim.x;
    const int blockId         = blockIdx.x;
    const int iterations      = 128;

    for (int wi = 0; wi < WARP; ++wi) {
        cg::this_grid().sync();
        if (threadId % WARP == wi) {
            for (int i = 0; i < iterations; ++i) {
                ((volatile uint8_t*)X)[threadId] =
                    (uint8_t)(1 - ((volatile uint8_t*)X)[threadId]);
            }
        }
    }
    cg::this_grid().sync();

    // 只 block 0 输出: 每个输出字节由 X 的 8 个竞态位打包而成
    if (blockId == 0) {
        if (threadId < threadsPerBlock / BITS_PER_BYTE) {
            uint8_t v = 0;
            for (int i = 0; i < BITS_PER_BYTE; ++i) {
                v = (uint8_t)(v * 2);
                v = (uint8_t)(v + ((volatile uint8_t*)X)[BITS_PER_BYTE * threadId + i]);
            }
            R[threadId] = v;
        }
    }
}

// =============================================================
//  共享状态 (单实例,放在 block 0 的 __shared__ 内存)
// =============================================================
struct KexShared {
    // ── 1. DH 域参数 (Step INIT 写入) ──
    uint32_t prime_words[PRIME_WORDS];
    uint8_t  gen_bytes[GEN_BYTES];

    // ── 2. DH 密钥对 ──
    uint32_t priv[PRIME_WORDS];        // device 私钥
    uint32_t pub[PRIME_WORDS];         // device 公钥 = g^priv mod p
    uint32_t host_pub[PRIME_WORDS];    // host 公钥 (Step DH3 通过 Hn1 字段接收)
    uint32_t shared_key[PRIME_WORDS];  // 共享密钥 = host_pub^priv mod p

    // ── 3. Device 端 nonce 与哈希链 ──
    uint32_t nonce_device[NONCE_GEN_BY_DEVICE_WORDS];
    uint8_t  Dn1[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  Dn2[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  Dn3[SHA256_OUTPUT_LEN_BYTES];
    uint8_t  macnum[HMAC_OUTPUT_LEN_BYTES];

    // ── 4. Host 哈希链见证 (滚动) ──
    uint8_t  expected_host_hash[SHA256_OUTPUT_LEN_BYTES];

    // ── 5. 协商终产物 ──
    uint8_t  aes128_key[AES_128_KEY_LENGTH_BYTES];
    uint8_t  confirm_mac[HMAC_OUTPUT_LEN_BYTES];   // HMAC(K_confirm, checksum)

    // ── 6. 每步临时 ──
    UnpackedCommMessage msg;
    ParsedTlvSet        pim;
    uint8_t*            payload_ptr;
    bool                ok;
};

// =============================================================
//  辅助函数
// =============================================================

__device__ __forceinline__
void wait_for_host_request(volatile CukexCommSlot* slot)
{
    if (threadIdx.x == 0) {
        while (slot->status != SLOT_HOST_REQ) { /* spin */ }
    }
    __syncthreads();
    __threadfence_system();
}

__device__ __forceinline__
void abort_kernel(volatile CukexCommSlot* slot, const char* msg)
{
    if (threadIdx.x == 0) {
        printf("[CUKEX] FATAL: %s\n", msg);
        slot->status = SLOT_ERROR;
        __threadfence_system();
    }
    __syncthreads();
    asm("trap;");
}

// =============================================================
//  Step 1: INIT
//    Host → prime + prime_hash + generator
//    Device → generator_hash + Dn0 (随机 nonce)
// =============================================================
__device__ static
void handle_init(KexShared& sh,
                 volatile CukexCommSlot* slot,
                 const uint8_t* entropy_pool)
{
    wait_for_host_request(slot);

    if (threadIdx.x == 0) {
        sh.msg = unpack_comm_message(slot->DeviceData);
        sh.ok  = (sh.msg.tag == INIT_HOST_REQ_1);
        if (sh.ok) {
            sh.pim = parse_tlv_set(sh.msg.messageData, sh.msg.messLen);
            sh.ok  = sh.pim.valid && sh.pim.prime && sh.pim.prime_hash && sh.pim.generator;
        }
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "INIT: bad message");

    if (threadIdx.x == 0) {
        sh.ok = cukex_verify_sha256(sh.pim.prime, sh.pim.prime_len, sh.pim.prime_hash);
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "INIT: prime hash mismatch");

    // ── prime 字节流 → uint32 word 数组 (LE, 给 CGBN 用) ──
    if (threadIdx.x < (uint32_t)PRIME_WORDS) {
        uint32_t w = 0;
        const uint32_t base = threadIdx.x * 4;
        for (uint32_t b = 0; b < 4 && (base + b) < sh.pim.prime_len; ++b) {
            w |= ((uint32_t)sh.pim.prime[base + b]) << (b * 8);
        }
        sh.prime_words[threadIdx.x] = w;
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < GEN_BYTES; ++i) {
            sh.gen_bytes[i] = (i < (int)sh.pim.gen_len) ? sh.pim.generator[i] : 0;
        }
    }
    __syncthreads();

    // ── CGBN 算 keypair: priv = TRNG熵 mod p, pub = g^priv mod p ──
    //   私钥候选料取自熵池 [ENTROPY_OFF_PRIV .. +PRIME_BYTES)
    if (threadIdx.x < DH_TPI) {
        cukex_compute_keypair<PRIME_BITS, DH_TPI>(
            sh.prime_words, (const uint32_t*)sh.gen_bytes,
            sh.priv, sh.pub,
            (const uint32_t*)(entropy_pool + ENTROPY_OFF_PRIV));
    }
    __syncthreads();

    // nonce Dn0 取自熵池 [ENTROPY_OFF_NONCE0 .. +NONCE_GEN_BY_DEVICE_BYTES)
    cukex_take_random_u32<DH_TPI>(
        sh.nonce_device,
        (const uint32_t*)(entropy_pool + ENTROPY_OFF_NONCE0),
        NONCE_GEN_BY_DEVICE_WORDS);
    __syncthreads();

    if (threadIdx.x == 0) {
        uint8_t gen_hash[SHA256_OUTPUT_LEN_BYTES];
        cukex_sha256(sh.pim.generator, sh.pim.gen_len, gen_hash);

        get_host_payload_ptr(sh.payload_ptr, slot);
        uint32_t mlen = build_init_ack(
            sh.payload_ptr,
            gen_hash, SHA256_OUTPUT_LEN_BYTES,
            (const uint8_t*)sh.nonce_device, NONCE_GEN_BY_DEVICE_BYTES);

        pack_comm_message(const_cast<uint8_t*>(slot->HostData),
                          sh.msg.commID, sh.msg.pseq, 0,
                          INIT_DEVICE_ACK_1, mlen, 0);
        __threadfence_system();
        slot->status = SLOT_DEVICE_RSP;
    }
    __syncthreads();
}

// =============================================================
//  Step 2: DH_STEP_1
// =============================================================
__device__ static
void handle_dh1(KexShared& sh,
                volatile CukexCommSlot* slot,
                uint32_t       checksum,
                const uint8_t* entropy_pool)
{
    wait_for_host_request(slot);

    if (threadIdx.x == 0) {
        sh.msg = unpack_comm_message(slot->DeviceData);
        sh.ok  = (sh.msg.tag == DH_STEP_1_HOST_REQ);
        if (sh.ok) {
            sh.pim = parse_tlv_set(sh.msg.messageData, sh.msg.messLen);
            sh.ok  = sh.pim.valid && sh.pim.hashForLastDialog && sh.pim.nonce;
        }
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "DH_STEP_1: bad message");

    if (threadIdx.x == 0) {
        sh.ok = cukex_verify_sha256(
            (const uint8_t*)sh.nonce_device, NONCE_GEN_BY_DEVICE_BYTES,
            sh.pim.hashForLastDialog);
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "DH_STEP_1: H(Dn0) mismatch");

    if (threadIdx.x == 0) {
        memcpy(sh.expected_host_hash, sh.pim.nonce, SHA256_OUTPUT_LEN_BYTES);
    }
    __syncthreads();

    // nonce (dh1) 取自熵池 [ENTROPY_OFF_NONCE1 .. +NONCE_GEN_BY_DEVICE_BYTES)
    cukex_take_random_u32<DH_TPI>(
        sh.nonce_device,
        (const uint32_t*)(entropy_pool + ENTROPY_OFF_NONCE1),
        NONCE_GEN_BY_DEVICE_WORDS);
    __syncthreads();

    if (threadIdx.x == 0) {
        cukex_derive_hash_chain(
            checksum,
            (const uint8_t*)sh.nonce_device, NONCE_GEN_BY_DEVICE_BYTES,
            sh.Dn1, sh.Dn2, sh.Dn3);

        cukex_hmac_with_checksum(checksum,
                                 sh.Dn3, SHA256_OUTPUT_LEN_BYTES,
                                 sh.macnum);

        get_host_payload_ptr(sh.payload_ptr, slot);
        uint32_t mlen = build_dh_step1_ack(
            sh.payload_ptr,
            sh.macnum, HMAC_OUTPUT_LEN_BYTES,
            sh.Dn3,    SHA256_OUTPUT_LEN_BYTES);

        pack_comm_message(const_cast<uint8_t*>(slot->HostData),
                          sh.msg.commID, sh.msg.pseq, 0,
                          DH_STEP_1_DEVICE_ACK, mlen, 0);
        __threadfence_system();
        slot->status = SLOT_DEVICE_RSP;
    }
    __syncthreads();
}

// =============================================================
//  Step 3: DH_STEP_2
// =============================================================
__device__ static
void handle_dh2(KexShared& sh, volatile CukexCommSlot* slot)
{
    wait_for_host_request(slot);

    if (threadIdx.x == 0) {
        sh.msg = unpack_comm_message(slot->DeviceData);
        sh.ok  = (sh.msg.tag == DH_STEP_2_HOST_REQ);
        if (sh.ok) {
            sh.pim = parse_tlv_set(sh.msg.messageData, sh.msg.messLen);
            sh.ok  = sh.pim.valid && sh.pim.hashForNextDialog
                  && sh.pim.hashForNextDialog_len == SHA256_OUTPUT_LEN_BYTES;
        }
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "DH_STEP_2: bad message");

    if (threadIdx.x == 0) {
        sh.ok = cukex_verify_sha256(
            sh.pim.hashForNextDialog, sh.pim.hashForNextDialog_len,
            sh.expected_host_hash);
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "DH_STEP_2: H(Hn2) != Hn3");

    if (threadIdx.x == 0) {
        memcpy(sh.expected_host_hash, sh.pim.hashForNextDialog, SHA256_OUTPUT_LEN_BYTES);

        cukex_hmac_with_key32(sh.Dn1,
                              (const uint8_t*)sh.pub, PRIME_BYTES,
                              sh.macnum);

        get_host_payload_ptr(sh.payload_ptr, slot);
        uint32_t mlen = build_dh_step2_ack(
            sh.payload_ptr,
            sh.macnum, HMAC_OUTPUT_LEN_BYTES,
            sh.Dn2,    SHA256_OUTPUT_LEN_BYTES,
            (const uint8_t*)sh.pub, PRIME_BYTES);

        pack_comm_message(const_cast<uint8_t*>(slot->HostData),
                          sh.msg.commID, sh.msg.pseq, 0,
                          DH_STEP_2_DEVICE_ACK, mlen, 0);
        __threadfence_system();
        slot->status = SLOT_DEVICE_RSP;
    }
    __syncthreads();
}

// =============================================================
//  Step 4: DH_STEP_3
//    Host → Hn1 (= host_pub)
//    Device → device_nonce
//
//  本步完成:
//    - 校验 host 哈希链最后一跳
//    - 算 shared_key = host_pub^priv mod p
//    - 派生 AES-128 主密钥
//    - 把 priv / pub / aes_key 写到 caller 提供的 3 块 GPU buffer
//    - 回复 device nonce,kernel 退出
//
//  3 块 buffer 都在 SLOT_DEVICE_RSP 之前写入,host 看到响应时数据已稳定。
// =============================================================
__device__ static
void handle_dh3(KexShared& sh,
                volatile CukexCommSlot* slot,
                uint32_t checksum,             // ← NEW: 用于确认 MAC
                uint8_t* out_device_priv_d,
                uint8_t* out_device_pub_d,
                uint8_t* out_aes128_key)
{
    wait_for_host_request(slot);

    if (threadIdx.x == 0) {
        sh.msg = unpack_comm_message(slot->DeviceData);
        sh.ok  = (sh.msg.tag == DH_STEP_3_HOST_REQ);
        if (sh.ok) {
            sh.pim = parse_tlv_set(sh.msg.messageData, sh.msg.messLen);
            sh.ok  = sh.pim.valid && sh.pim.hashForNextDialog
                  && sh.pim.hashForNextDialog_len >= PRIME_BYTES;
        }
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "DH_STEP_3: bad message");

    if (threadIdx.x == 0) {
        sh.ok = cukex_verify_sha256(
            sh.pim.hashForNextDialog, sh.pim.hashForNextDialog_len,
            sh.expected_host_hash);
    }
    __syncthreads();
    if (!sh.ok) abort_kernel(slot, "DH_STEP_3: H(Hn1) != Hn2");

    // ── host_pub 字节流 → uint32 word 数组 (LE) ──
    if (threadIdx.x < (uint32_t)PRIME_WORDS) {
        uint32_t w = 0;
        const uint32_t base = threadIdx.x * 4;
        if (base + 3 < sh.pim.hashForNextDialog_len) {
            w  =  (uint32_t)sh.pim.hashForNextDialog[base + 0]
               | ((uint32_t)sh.pim.hashForNextDialog[base + 1] <<  8)
               | ((uint32_t)sh.pim.hashForNextDialog[base + 2] << 16)
               | ((uint32_t)sh.pim.hashForNextDialog[base + 3] << 24);
        }
        sh.host_pub[threadIdx.x] = w;
    }
    __syncthreads();

    // ── DH 共享密钥: shared = host_pub^priv mod p ──
    if (threadIdx.x < DH_TPI) {
        cukex_compute_shared<PRIME_BITS, DH_TPI>(
            sh.shared_key, sh.host_pub, sh.priv, sh.prime_words);
    }
    __syncthreads();

    // ── 派生 AES key (单线程) ──
    if (threadIdx.x == 0) {
        cukex_derive_aes128_key((const uint8_t*)sh.shared_key, sh.aes128_key);

        // ── 密钥一致性确认 (方案 α): 独立确认子密钥, 不动主 AES 密钥 ──
        //   K_confirm   = SHA256(shared || 0x01)
        //   confirm_mac = HMAC(K_confirm, checksum)
        //   host 用自己算的 shared 复算比对 → 确认双方 AES 派生一致。
        uint8_t k_confirm[SHA256_OUTPUT_LEN_BYTES];
        cukex_derive_confirm_key((const uint8_t*)sh.shared_key, k_confirm);
        cukex_hmac_sha256(k_confirm, SHA256_OUTPUT_LEN_BYTES,
                          (const uint8_t*)&checksum, sizeof(checksum),
                          sh.confirm_mac);
    }
    __syncthreads();

    // ── 把 priv / pub / aes_key 写到 caller 提供的 GPU buffer ──
    //
    // priv 和 pub 是 uint32_t[PRIME_WORDS],PRIME_WORDS 个线程每个并行写 1 word。
    // out_device_*_d 是 uint8_t* 但 cudaMalloc 保证 ≥256 字节对齐,
    // 转成 uint32_t* 安全。
    // aes_key 只有 16 字节,单线程写即可。
    if (threadIdx.x < (uint32_t)PRIME_WORDS) {
        ((uint32_t*)out_device_priv_d)[threadIdx.x] = sh.priv[threadIdx.x];
        ((uint32_t*)out_device_pub_d) [threadIdx.x] = sh.pub [threadIdx.x];
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < AES_128_KEY_LENGTH_BYTES; ++i) {
            out_aes128_key[i] = sh.aes128_key[i];
        }
    }

    // 等所有线程的输出 write 完成,再 fence + 通知 host
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();   // 保证 3 块 buffer 的写入对 host 可见

        get_host_payload_ptr(sh.payload_ptr, slot);
        uint32_t mlen = build_dh_step3_ack(
            sh.payload_ptr,
            (const uint8_t*)sh.nonce_device, NONCE_GEN_BY_DEVICE_BYTES,
            sh.confirm_mac, HMAC_OUTPUT_LEN_BYTES);

        pack_comm_message(const_cast<uint8_t*>(slot->HostData),
                          sh.msg.commID, sh.msg.pseq, 0,
                          DH_STEP_3_DEVICE_ACK, mlen, 0);
        __threadfence_system();
        slot->status = SLOT_DEVICE_RSP;
    }
    __syncthreads();
    // kernel return → CUDA stream 变 idle → host 端可探测
}

// =============================================================
//  Kernel 入口
// =============================================================
//
//  参数:
//    queue              : Pinned-memory / managed-mem 通信队列
//    checksum_ptr       : 指向 GPU 上 32-bit 完整性校验和 (input)
//    out_device_priv_d  : GPU 上 PRIME_BYTES buffer (output, device 私钥)
//    out_device_pub_d   : GPU 上 PRIME_BYTES buffer (output, device 公钥)
//    out_aes128_key     : GPU 上 16 字节 buffer (output, AES-128 主密钥)
//    entropy_pool       : GPU 上 ENTROPY_TOTAL_BYTES 字节真随机熵池
//                         (由 cukex_trng_kernel 预产, 布局见文件顶部宏)
//
extern "C" __global__
void cukex_kernel(volatile CukexCommQueue* queue,
                  const uint32_t*          checksum_ptr,
                  uint8_t*                 out_device_priv_d,
                  uint8_t*                 out_device_pub_d,
                  uint8_t*                 out_aes128_key,
                  const uint8_t*           entropy_pool)
{
    if (blockIdx.x != 0) return;

    __shared__ KexShared sh;

    if (threadIdx.x == 0) sh.ok = true;
    __syncthreads();

    volatile CukexCommSlot* slot = &queue->slot;

    // 从 GPU 显存读完整性校验和。
    //   由 KEX kernel 之前运行的完整性验证 kernel 写入。
    //   严格依赖 stream ordering 保证 (host 侧负责)。
    const uint32_t checksum = *checksum_ptr;

    // 4 步顺序执行;任一步失败会 abort_kernel + trap
    handle_init(sh, slot, entropy_pool);
    handle_dh1 (sh, slot, checksum, entropy_pool);
    handle_dh2 (sh, slot);
    handle_dh3 (sh, slot, checksum, out_device_priv_d, out_device_pub_d, out_aes128_key);

    // kernel return
}
