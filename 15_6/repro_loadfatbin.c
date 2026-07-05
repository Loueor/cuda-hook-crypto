// repro_loadfatbin.c
// A2 路线: 不走 torch, 直接用 CUDA driver API 把 hook dump 出来的那份 fatbin
//   (dump_pid*..._Float8_e4m3fn..._T0_T1_.fatbin) 加载并 launch 起来,
//   走完整执行链: cuModuleLoadData -> cuModuleGetFunction -> cuLaunchKernel.
//
// 配合 LD_PRELOAD=libhook_sm_89.so 跑 (见 repro_loadfatbin.sh), 让 hook 的
// FIX/DIFF 加载期逻辑在这条 standalone fatbin 路径上触发, 跟 torch 路径
// (repro_fill.sh 模式1~4) 报的 fixed/changed 对比 —— 验证 reloc 是 driver
// 加载期行为, 与 torch / vLLM / 加密无关.
//
// 参数布局来自该 kernel 的 SASS (零猜测):
//   c[0x0][0x160] : int   N        (4B)
//   c[0x0][0x164] : functor 值     (1B 有效, Float8_e4m3fn; 后接 3B padding)
//   c[0x0][0x168] : char* data     (8B, 输出 buffer 指针)
// 即参数区: [int N][1B val + 3B pad][8B ptr].
//
// kernel: vec_size=4, 每 CTA 处理 0x800=2048 元素, blockDim 暗示 128.
//   我们 N=16, grid=1, block=128 —— 远在合法范围内, 不越界.
//
// 编译: nvcc 不需要; 用 gcc + libcuda 即可:
//   gcc repro_loadfatbin.c -o repro_loadfatbin -lcuda
// 用法: ./repro_loadfatbin <path-to.fatbin> [kernel_mangled_name]
//   不给 kernel 名则用下面写死的 float8_e4m3fn vec4 全名.

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

// 默认目标 entry: 已用 cuobjdump --dump-elf-symbols 逐字符核对过, STT_FUNC/STO_ENTRY.
static const char *DEFAULT_KERNEL =
  "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIN3c1013Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_";

#define CHECK(call) do {                                          \
    CUresult _e = (call);                                         \
    if (_e != CUDA_SUCCESS) {                                     \
        const char *_s = NULL; cuGetErrorString(_e, &_s);         \
        fprintf(stderr, "✗ %s:%d  %s -> %d (%s)\n",               \
                __FILE__, __LINE__, #call, _e, _s ? _s : "?");    \
        exit(1);                                                  \
    }                                                             \
} while (0)

// 读整个文件到内存
static unsigned char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "✗ 打不开 fatbin: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n <= 0) { fprintf(stderr, "✗ fatbin 大小异常: %ld\n", n); exit(1); }
    unsigned char *buf = (unsigned char *)malloc((size_t)n);
    if (!buf) { fprintf(stderr, "✗ malloc 失败\n"); exit(1); }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "✗ 读文件不完整\n"); exit(1);
    }
    fclose(f);
    *out_len = (size_t)n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <path-to.fatbin> [kernel_mangled_name]\n", argv[0]);
        return 2;
    }
    const char *fatbin_path = argv[1];
    const char *kname = (argc >= 3) ? argv[2] : DEFAULT_KERNEL;

    size_t fb_len = 0;
    unsigned char *fb = read_file(fatbin_path, &fb_len);
    printf("✓ 读入 fatbin: %s (%zu 字节)\n", fatbin_path, fb_len);
    printf("  目标 kernel: %s\n", kname);

    // ---- driver 初始化 ----
    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char devname[256] = {0};
    CHECK(cuDeviceGetName(devname, sizeof(devname), dev));
    printf("✓ device 0: %s\n", devname);

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));

    // ---- 关键: 加载 fatbin (driver 在这一刻做加载期 reloc; hook 在此介入) ----
    CUmodule mod;
    printf(">> cuModuleLoadData ... (driver 加载期 reloc / hook FIX-DIFF 在此触发)\n");
    CHECK(cuModuleLoadData(&mod, fb));
    printf("✓ cuModuleLoadData 成功\n");

    // ---- 取 kernel handle (逐字节精确匹配 entry 名) ----
    CUfunction func;
    CUresult ge = cuModuleGetFunction(&func, mod, kname);
    if (ge != CUDA_SUCCESS) {
        const char *s = NULL; cuGetErrorString(ge, &s);
        fprintf(stderr, "✗ cuModuleGetFunction 失败: %d (%s)\n"
                        "  —— entry 名跟 cubin 符号表不符? 用 cuobjdump --dump-elf-symbols 核对.\n",
                ge, s ? s : "?");
        return 1;
    }
    printf("✓ cuModuleGetFunction 拿到 handle\n");

    // ---- 输出 buffer: float8 = 1 字节/元素, N=16 -> 16 字节, 给足 64 防越界写 ----
    const int N = 16;
    CUdeviceptr d_out;
    CHECK(cuMemAlloc(&d_out, 64));
    CHECK(cuMemsetD8(d_out, 0, 64));

    // ---- 按 SASS 参数布局打包 ----
    // functor 只有 1 字节有效值; 填一个好认的 0x3c (Float8_e4m3fn 里约等于 1.0 附近, 值对错不重要).
    // 用 cuLaunchKernel 的 void* args[] 形式: 每个槽指向一个 host 变量, driver 按 kernel
    // 签名顺序+各自 size 自动排进常量参数区 (与 0x160/0x164/0x168 对齐一致).
    int      arg_N    = N;
    uint8_t  arg_fval = 0x3c;          // FillFunctor<Float8_e4m3fn>: 1 字节
    CUdeviceptr arg_ptr = d_out;       // array<char*,1>: 一个指针
    void *args[] = { &arg_N, &arg_fval, &arg_ptr };

    // grid=1, block=128 (SASS 里 0x80 步长暗示 blockDim=128); 0 smem.
    printf(">> cuLaunchKernel grid=1 block=128 N=%d ...\n", N);
    CHECK(cuLaunchKernel(func,
                         1, 1, 1,        // grid
                         128, 1, 1,      // block
                         0, NULL,        // smem, stream
                         args, NULL));
    CHECK(cuCtxSynchronize());
    printf("✓ launch + sync 完成 (完整执行链跑通)\n");

    // ---- 读回前几字节, 确认 kernel 真的写进去了 (值对错不重要, 只看有没有执行) ----
    unsigned char host[16] = {0};
    CHECK(cuMemcpyDtoH(host, d_out, sizeof(host)));
    printf("  输出前16字节:");
    for (int i = 0; i < 16; i++) printf(" %02x", host[i]);
    printf("\n");

    CHECK(cuMemFree(d_out));
    CHECK(cuModuleUnload(mod));
    CHECK(cuCtxDestroy(ctx));
    free(fb);
    printf("done\n");
    return 0;
}