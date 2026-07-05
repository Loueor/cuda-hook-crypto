// repro_loadonly.c
// "只 load, 不 launch" 版本 —— 用来隔离测试: fixed 现象到底是 load 触发的,
// 还是要 launch 才出现?
//
// 跟 repro_loadfatbin.c 的唯一区别: cuModuleLoadData 之后【什么都不做】,
// 不 GetFunction / 不 MemAlloc / 不 LaunchKernel / 不 Sync, 直接收尾.
// 只剩: cuInit -> cuDeviceGet -> cuCtxCreate -> cuModuleLoadData -> unload -> 退出.
//
// 预期: 按现有证据 (FIX 标在 [LOAD] 阶段, 且命中了没被 launch 的 kernel),
//   只 load 仍应出现 fixed. 若如此 -> fixed 纯 load 触发, 与 launch 无关.
//
// 编译: gcc repro_loadonly.c -o repro_loadonly -lcuda
// 用法: ./repro_loadonly <path-to.fatbin>

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call) do {                                          \
    CUresult _e = (call);                                         \
    if (_e != CUDA_SUCCESS) {                                     \
        const char *_s = NULL; cuGetErrorString(_e, &_s);         \
        fprintf(stderr, "✗ %s:%d  %s -> %d (%s)\n",               \
                __FILE__, __LINE__, #call, _e, _s ? _s : "?");    \
        exit(1);                                                  \
    }                                                             \
} while (0)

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
        fprintf(stderr, "用法: %s <path-to.fatbin>\n", argv[0]);
        return 2;
    }
    const char *fatbin_path = argv[1];

    size_t fb_len = 0;
    unsigned char *fb = read_file(fatbin_path, &fb_len);
    printf("✓ 读入 fatbin: %s (%zu 字节)\n", fatbin_path, fb_len);

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char devname[256] = {0};
    CHECK(cuDeviceGetName(devname, sizeof(devname), dev));
    printf("✓ device 0: %s\n", devname);

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));

    // ---- 唯一动作: 加载. 之后什么都不做. ----
    CUmodule mod;
    printf(">> cuModuleLoadData ... (只 load, 不 launch; 看 fixed 是否仍出现)\n");
    CHECK(cuModuleLoadData(&mod, fb));
    printf("✓ cuModuleLoadData 成功 —— 不做 GetFunction / launch, 直接收尾\n");

    CHECK(cuModuleUnload(mod));
    CHECK(cuCtxDestroy(ctx));
    free(fb);
    printf("done (load-only)\n");
    return 0;
}