// =============================================================
//  rng_dev.cuh
//  Device 端随机数取用
//
//  ★ 改造 (TRNG 熵池版):
//    原实现用 cuRAND (确定性 PRNG) + 一个 64-bit host seed 拉伸,
//    整条随机链的真实熵只有 64 bit —— 2^64 暴力可破, 令 2048-bit
//    DH 形同虚设。现改为: 由 grid 级 race-condition TRNG (myGeneratorKernel)
//    预先在 GPU 显存产好一块真随机"熵池", KEX kernel 内部各处随机需求
//    直接从熵池按偏移取用。私钥/nonce 全程不出 GPU, 熵为物理真随机。
//
//    本文件因此不再依赖 cuRAND, 只提供"从熵池拷 N 个 uint32"的原语。
// =============================================================
#pragma once
#include "modules/dev_common.cuh"

// ── 从熵池拷 words 个 uint32 到 out ──
//   entropy   : TRNG 预产的真随机字节 (GPU 显存), 调用方保证 >= words*4 字节可读
//   out       : 输出缓冲 (至少 words 个 uint32)
//   words     : 要取用的 uint32 个数
//
//   TPI 个线程并行按 stride 拷贝; caller 负责 if (threadIdx.x < TPI) 限流。
template <unsigned int TPI = 32>
__device__ __forceinline__
void cukex_take_random_u32(uint32_t*       out,
                           const uint32_t* entropy,
                           uint32_t        words)
{
    const unsigned int lane = threadIdx.x;
    if (lane >= TPI) return;

    for (uint32_t i = lane; i < words; i += TPI) {
        out[i] = entropy[i];
    }
}
