// =============================================================================
// test_h_powers.cu — 独立验证: GPU 版 H powers 计算 == CPU 版
//
// 目的:
//   接入 CUKEX 前, 先独立确认 hook_kernels.cu 里新写的 gpu_init_keymat kernel
//   (路线乙: GPU 上算轮密钥 + H + H powers) 与原 CPU 参考逐字节一致.
//   若全等, 则证明 d_gf128_mul / d_aes128_* 与 CPU 版数学等价, 接 CUKEX 后
//   (只换 key 输入) TAG 必然能对上.
//
// 方法:
//   用固定 key (与 hook 原 FIXED_KEY 相同, 仅为可复现, 与 CUKEX 无关):
//     CPU 侧: aes128_expand_key_std + aes128_encrypt_block_cpu + 抄来的
//             compute_H_powers_data / compute_H_powers_combine / gf128_pow_cpu
//     GPU 侧: 抄来的 gpu_init_keymat kernel
//   两边各算 H_data(64*16) 和 H_combine(6*32*16), cudaMemcpy 回 host, memcmp.
//
// 编译 (真机, 路径按实际调整):
//   nvcc -arch=sm_89 test_h_powers.cu \
//        ./libspdm/aes/device_aes_gcm.cu \
//        -I. -I<libspdm 上级目录> -o test_h_powers
//   (-I 要能让 #include <libspdm/aes/device_aes_gcm.cuh> 找到)
//
// 运行:
//   ./test_h_powers
//   期望: "ALL MATCH" → GPU 版与 CPU 版 H powers 逐字节一致, 等价性确认.
//   若 MISMATCH → 打印第一处 diff (哪组/哪偏移), 用于定位.
// =============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#include <libspdm/aes/device_aes_gcm.cuh>

// ── 与 hook_kernels.cu 保持一致的常量 ──
#define CHUNK_SIZE_BLOCKS   64
#define MAX_COMBINE_LAYERS  6

#define CUDA_CHECK(call) do {                                               \
    cudaError_t _e = (call);                                                \
    if (_e != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__,         \
                cudaGetErrorString(_e));                                    \
        return 1;                                                           \
    }                                                                       \
} while (0)

// 固定 key (= hook 原 FIXED_KEY, 仅为可复现)
static const uint8_t TEST_KEY[16] = {
    0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78,
    0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78
};

// =============================================================================
//  CPU 参考实现 (从 hook_kernels.cu 原样抄过来, 这是"已验证能跑"的基准)
// =============================================================================
static void cpu_compute_H_powers_data(const uint8_t H[16],
                                       uint8_t powers[CHUNK_SIZE_BLOCKS * 16])
{
    memcpy(powers, H, 16);
    for (int k = 1; k < CHUNK_SIZE_BLOCKS; ++k) {
        gf128_mul_cpu(powers + k * 16, powers + (k - 1) * 16, H);
    }
}

static void cpu_compute_H_powers_combine(const uint8_t H_step[16],
                                         uint8_t powers[32 * 16])
{
    memset(powers, 0, 16);
    powers[0] = 0x80;
    memcpy(powers + 16, H_step, 16);
    for (int k = 2; k < 32; ++k) {
        gf128_mul_cpu(powers + k * 16, powers + (k - 1) * 16, H_step);
    }
}

static void cpu_gf128_pow(uint8_t out[16], const uint8_t base[16], uint32_t e)
{
    if (e == 0) { memset(out, 0, 16); out[0] = 0x80; return; }
    uint8_t cur[16];
    memcpy(cur, base, 16);
    for (uint32_t i = 1; i < e; ++i) {
        uint8_t tmp[16];
        gf128_mul_cpu(tmp, cur, base);
        memcpy(cur, tmp, 16);
    }
    memcpy(out, cur, 16);
}

// 完整复刻原 hook_cuda_init 的 CPU H powers 计算
static void cpu_reference(const uint8_t key[16],
                          uint8_t h_data[CHUNK_SIZE_BLOCKS * 16],
                          uint8_t h_combine[MAX_COMBINE_LAYERS * 32 * 16])
{
    uint32_t rk[AES128_RK_WORDS];
    aes128_expand_key_std(key, rk);

    uint8_t H[16];
    const uint8_t zeros[16] = {0};
    aes128_encrypt_block_cpu(rk, zeros, H);

    cpu_compute_H_powers_data(H, h_data);

    uint8_t H_step[16];
    cpu_gf128_pow(H_step, H, (uint32_t)CHUNK_SIZE_BLOCKS);
    for (int L = 0; L < MAX_COMBINE_LAYERS; ++L) {
        cpu_compute_H_powers_combine(H_step, h_combine + L * 32 * 16);
        uint8_t H_step_new[16];
        cpu_gf128_pow(H_step_new, H_step, 32u);
        memcpy(H_step, H_step_new, 16);
    }
}

// =============================================================================
//  GPU 版 (从 hook_kernels.cu 的 gpu_init_keymat 原样抄过来)
//  这里也写出 d_rk, 但测试只对比 H_data / H_combine.
// =============================================================================
__global__ void gpu_init_keymat(const uint8_t* __restrict__ aes_key_d,
                                uint32_t*      __restrict__ d_rk,
                                uint8_t*       __restrict__ d_H_data,
                                uint8_t*       __restrict__ d_H_combine)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    uint8_t key[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) key[i] = aes_key_d[i];
    d_aes128_expand_key(key, d_rk);

    uint8_t H[16];
    {
        uint8_t zeros[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) zeros[i] = 0;
        d_aes128_ecb_encrypt(d_rk, zeros, H);
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) d_H_data[i] = H[i];
    for (int k = 1; k < CHUNK_SIZE_BLOCKS; ++k) {
        d_gf128_mul(d_H_data + k * 16, d_H_data + (k - 1) * 16, H);
    }

    uint8_t H_step[16];
    {
        #pragma unroll
        for (int i = 0; i < 16; ++i) H_step[i] = H[i];
        for (uint32_t i = 1; i < (uint32_t)CHUNK_SIZE_BLOCKS; ++i) {
            uint8_t tmp[16];
            d_gf128_mul(tmp, H_step, H);
            #pragma unroll
            for (int j = 0; j < 16; ++j) H_step[j] = tmp[j];
        }
    }

    for (int L = 0; L < MAX_COMBINE_LAYERS; ++L) {
        uint8_t* layer = d_H_combine + (size_t)L * 32 * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) layer[i] = 0;
        layer[0] = 0x80;
        #pragma unroll
        for (int i = 0; i < 16; ++i) layer[16 + i] = H_step[i];
        for (int k = 2; k < 32; ++k) {
            d_gf128_mul(layer + k * 16, layer + (k - 1) * 16, H_step);
        }
        {
            uint8_t base[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) base[i] = H_step[i];
            for (uint32_t i = 1; i < 32u; ++i) {
                uint8_t tmp[16];
                d_gf128_mul(tmp, H_step, base);
                #pragma unroll
                for (int j = 0; j < 16; ++j) H_step[j] = tmp[j];
            }
        }
    }
}

// =============================================================================
//  对比 + 报告
// =============================================================================
static int compare_block(const char* name, const uint8_t* cpu, const uint8_t* gpu,
                         size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        if (cpu[i] != gpu[i]) {
            printf("  [%s] MISMATCH at byte %zu: cpu=0x%02x gpu=0x%02x\n",
                   name, i, cpu[i], gpu[i]);
            // 打印该 16B 块上下文
            size_t blk = (i / 16) * 16;
            printf("    block @%zu (idx %zu):\n", blk, blk / 16);
            printf("      cpu:");
            for (size_t j = 0; j < 16 && blk + j < n; ++j) printf(" %02x", cpu[blk + j]);
            printf("\n      gpu:");
            for (size_t j = 0; j < 16 && blk + j < n; ++j) printf(" %02x", gpu[blk + j]);
            printf("\n");
            return 1;
        }
    }
    printf("  [%s] MATCH (%zu bytes)\n", name, n);
    return 0;
}

int main(void)
{
    const size_t DATA_SZ    = CHUNK_SIZE_BLOCKS * 16;          // 64*16
    const size_t COMBINE_SZ = MAX_COMBINE_LAYERS * 32 * 16;    // 6*32*16

    printf("=== H powers equivalence test (CPU ref vs GPU gpu_init_keymat) ===\n");
    printf("key: ");
    for (int i = 0; i < 16; ++i) printf("%02x", TEST_KEY[i]);
    printf("\n\n");

    // ── CPU 参考 ──
    uint8_t* cpu_data    = (uint8_t*)malloc(DATA_SZ);
    uint8_t* cpu_combine = (uint8_t*)malloc(COMBINE_SZ);
    cpu_reference(TEST_KEY, cpu_data, cpu_combine);
    printf("CPU reference computed.\n");

    // ── GPU ──
    uint8_t*  d_key      = nullptr;
    uint32_t* d_rk       = nullptr;
    uint8_t*  d_data     = nullptr;
    uint8_t*  d_combine  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_key,     16));
    CUDA_CHECK(cudaMalloc(&d_rk,      AES128_RK_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_data,    DATA_SZ));
    CUDA_CHECK(cudaMalloc(&d_combine, COMBINE_SZ));
    CUDA_CHECK(cudaMemcpy(d_key, TEST_KEY, 16, cudaMemcpyHostToDevice));

    gpu_init_keymat<<<1, 1>>>(d_key, d_rk, d_data, d_combine);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    uint8_t* gpu_data    = (uint8_t*)malloc(DATA_SZ);
    uint8_t* gpu_combine = (uint8_t*)malloc(COMBINE_SZ);
    CUDA_CHECK(cudaMemcpy(gpu_data,    d_data,    DATA_SZ,    cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_combine, d_combine, COMBINE_SZ, cudaMemcpyDeviceToHost));
    printf("GPU gpu_init_keymat computed.\n\n");

    // ── 对比 ──
    int bad = 0;
    bad |= compare_block("H_data    (64*16)",   cpu_data,    gpu_data,    DATA_SZ);
    bad |= compare_block("H_combine (6*32*16)", cpu_combine, gpu_combine, COMBINE_SZ);

    printf("\n=== %s ===\n", bad ? "MISMATCH — GPU 版与 CPU 版不一致, 需排查"
                                 : "ALL MATCH — GPU 版 H powers 与 CPU 完全一致");

    free(cpu_data); free(cpu_combine); free(gpu_data); free(gpu_combine);
    cudaFree(d_key); cudaFree(d_rk); cudaFree(d_data); cudaFree(d_combine);
    return bad ? 1 : 0;
}
