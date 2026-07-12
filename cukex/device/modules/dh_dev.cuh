// =============================================================
//  dh_dev.cuh
//  Diffie-Hellman device 端原语 (基于 CGBN 大整数库)
//
//  提供两个模板函数:
//    1. cukex_compute_keypair  ——  生成 (priv, pub),pub = g^priv mod p
//    2. cukex_compute_shared   ——  计算 shared = pub_other^priv mod p
//
//  约定:
//    - 所有大整数以 uint32 word 数组形式存储,小端 (CGBN 原生格式)
//    - BITS = PRIME_BITS (编译期常量),WORDS = (BITS+31)/32
//    - TPI  = Threads Per Instance (CGBN 协作组宽度,通常 32)
//    - caller 负责通过 if (threadIdx.x < TPI) 限定参与线程
// =============================================================
#pragma once
#include "modules/dev_common.cuh"

// ── 生成 DH 公私钥对 ──
//
//   1. 从 TRNG 熵池取 WORDS 个真随机 uint32 作为候选 priv
//   2. priv ← priv mod p (确保 priv ∈ [1, p-1],若为 0 置 1)
//   3. pub  ← g^priv mod p (CGBN modular_power)
//
//   ★ 改造 (TRNG 熵池版):
//     原实现在此用 curand_init(seed_base,...) 生成 priv 候选, 整条随机链
//     真实熵只有 seed_base 那 64 bit。现改为从调用方传入的 entropy 指针
//     (grid 级 race-condition TRNG 预产的物理真随机, GPU 显存) 取 WORDS 个
//     uint32 当私钥候选。priv 仍 GPU 上算、不出 GPU; 熵为完整物理真随机。
//
// 参数:
//   prime     :   素数 p,uint32[WORDS],小端
//   generator :   生成元 g,uint32* 但只取 *generator (一个 uint32)
//                 (g 通常是 2 或 5 等小整数)
//   priv_out  :   输出私钥,uint32[WORDS],小端
//   pub_out   :   输出公钥,uint32[WORDS],小端
//   entropy   :   TRNG 熵池, 至少 WORDS 个 uint32 (= PRIME_BYTES 字节) 可读
template <unsigned int BITS, unsigned int TPI>
__device__ __forceinline__
void cukex_compute_keypair(const uint32_t* prime,
                           const uint32_t* generator,
                           uint32_t*       priv_out,
                           uint32_t*       pub_out,
                           const uint32_t* entropy)
{
    constexpr unsigned int WORDS = (BITS + 31) / 32;

    using context_t = cgbn_context_t<TPI>;
    using env_t     = cgbn_env_t<context_t, BITS>;
    context_t context(cgbn_no_checks);
    env_t     env(context);

    typename env_t::cgbn_t p, g, priv_bn, pub_bn, tmp;

    // 加载素数 p
    cgbn_load(env, p, (cgbn_mem_t<BITS>*)prime);

    // g 用第 0 个 word (g 通常很小,例如 2)
    cgbn_set_ui32(env, g, *generator);

    // ── 多实例的共享 priv 池 (避免多 instance 写同一块 shared) ──
    constexpr unsigned int MAX_INSTANCES = 1024 / TPI;
    __shared__ uint32_t shared_priv_pool[MAX_INSTANCES][WORDS];

    const unsigned int instance_id = threadIdx.x / TPI;
    const unsigned int lane        = threadIdx.x % TPI;
    uint32_t* shared_priv = shared_priv_pool[instance_id];

    // 从 TRNG 熵池取 WORDS 个真随机 uint32 → shared_priv[]
    //   (替代原 curand: 熵不再受 64-bit seed 限制, 是物理真随机)
    for (int i = lane; i < (int)WORDS; i += TPI) {
        shared_priv[i] = entropy[i];
    }
    __syncthreads();

    // priv_bn = shared_priv mod p
    cgbn_load(env, tmp, (cgbn_mem_t<BITS>*)shared_priv);
    cgbn_rem(env, priv_bn, tmp, p);
    if (cgbn_equals_ui32(env, priv_bn, 0)) {
        cgbn_set_ui32(env, priv_bn, 1);
    }

    // pub_bn = g^priv_bn mod p
    cgbn_modular_power(env, pub_bn, g, priv_bn, p);

    // 输出
    cgbn_store(env, (cgbn_mem_t<BITS>*)priv_out, priv_bn);
    cgbn_store(env, (cgbn_mem_t<BITS>*)pub_out,  pub_bn);
}

// ── 计算 DH 共享密钥 ──
//   shared = pub_other^priv mod p
//
// 参数:
//   shared_out:   输出共享密钥,uint32[WORDS],小端
//   pub_other :   对方公钥,uint32[WORDS],小端
//   priv      :   己方私钥,uint32[WORDS],小端
//   prime     :   素数 p,uint32[WORDS],小端
template <unsigned int BITS, unsigned int TPI>
__device__ __forceinline__
void cukex_compute_shared(uint32_t*       shared_out,
                          const uint32_t* pub_other,
                          const uint32_t* priv,
                          const uint32_t* prime)
{
    using context_t = cgbn_context_t<TPI>;
    using env_t     = cgbn_env_t<context_t, BITS>;
    context_t context(cgbn_no_checks);
    env_t     env(context);

    typename env_t::cgbn_t base, exp, mod, result;

    cgbn_load(env, base, (cgbn_mem_t<BITS>*)pub_other);
    cgbn_load(env, exp,  (cgbn_mem_t<BITS>*)priv);
    cgbn_load(env, mod,  (cgbn_mem_t<BITS>*)prime);

    cgbn_modular_power(env, result, base, exp, mod);

    cgbn_store(env, (cgbn_mem_t<BITS>*)shared_out, result);
}
