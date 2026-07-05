// load_only_lib.c
// ─────────────────────────────────────────────────────────────────
// 跟 load_only.c 完全一样, 只把加载 API 从 cuModuleLoadData 换成
// cuLibraryLoadData (CUDA 12+ 的新加载入口). 目的: 看走新 API 这条路,
// driver 的指令替换/插桩行为跟 cuModuleLoadData 一不一样.
//
// 所有 JIT options / library options 都传空 (最简版, 与 module 版对等).
//
// 编译: gcc load_only_lib.c -o load_only_lib -I/usr/local/cuda/include -lcuda
//   (链接不到 -lcuda 时加 -L/usr/local/cuda/lib64/stubs)
//   需要 CUDA 12.0+ (cuLibraryLoadData 在此版本引入).
//
// 跑: LD_PRELOAD=./libhook_sm_89.so HOOK_ENABLE_CUBIN=1 ... ./load_only_lib xxx.cubin
// ─────────────────────────────────────────────────────────────────

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

static const char* estr(CUresult r) {
    const char* s = NULL;
    cuGetErrorString(r, &s);
    return s ? s : "?";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <file.cubin|file.fatbin>\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];

    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "打不开 %s\n", path); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* buf = malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != (size_t)sz) {
        fprintf(stderr, "读取 %s 失败\n", path);
        return 2;
    }
    fclose(f);
    printf("[load_only_lib] 读入 %s (%ld 字节)\n", path, sz);

    CUresult r;
    if ((r = cuInit(0)) != CUDA_SUCCESS) {
        fprintf(stderr, "cuInit: %s\n", estr(r)); return 1; }

    CUdevice dev;
    if ((r = cuDeviceGet(&dev, 0)) != CUDA_SUCCESS) {
        fprintf(stderr, "cuDeviceGet: %s\n", estr(r)); return 1; }

    char name[128] = {0};
    cuDeviceGetName(name, (int)sizeof(name) - 1, dev);
    printf("[load_only_lib] device 0 = %s\n", name);

    CUcontext ctx;
    if ((r = cuCtxCreate(&ctx, 0, dev)) != CUDA_SUCCESS) {
        fprintf(stderr, "cuCtxCreate: %s\n", estr(r)); return 1; }

    // ★ 只加载 — 用 cuLibraryLoadData, 所有 option 传空.
    //   签名: cuLibraryLoadData(CUlibrary*, const void* code,
    //          CUjit_option* jitOpts, void** jitOptVals, unsigned numJitOpts,
    //          CUlibraryOption* libOpts, void** libOptVals, unsigned numLibOpts)
    CUlibrary lib;
    r = cuLibraryLoadData(&lib, buf,
                          NULL, NULL, 0,   // JIT options: 无
                          NULL, NULL, 0);  // library options: 无
    printf("[load_only_lib] cuLibraryLoadData rc=%d (%s)\n", (int)r, estr(r));
    if (r != CUDA_SUCCESS) { cuCtxDestroy(ctx); return 1; }

    printf("[load_only_lib] 加载完成, 未启动任何 kernel. 退出.\n");

    cuCtxDestroy(ctx);
    free(buf);
    return 0;
}