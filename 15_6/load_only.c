// load_only.c
// ─────────────────────────────────────────────────────────────────
// 最小的"只加载、不运算"程序: 读一个 cubin/fatbin 文件 → cuModuleLoadData
// → 立即退出. 不启动任何 kernel.
//
// driver 的 relocation 就发生在 cuModuleLoadData 这一步, 所以这已经足够
// 触发 hook 的 load 期 DIFF / FIX. 在 hook 下跑就能看到现象.
//
// 编译: gcc load_only.c -o load_only -I/usr/local/cuda/include -lcuda
//   (若 -lcuda 链接不到: 加 -L/usr/lib/x86_64-linux-gnu 或
//    -L/usr/local/cuda/lib64/stubs)
//
// 跑 (DIFF 模式, 不加密, 看 driver 改了哪些 + KNOWN/MISSED):
//   LD_PRELOAD=./libhook_sm_89.so HOOK_ENABLE_CUBIN=1 HOOK_DIFF_RELOC=1 \
//       HOOK_LOG_LEVEL=info HOOK_LOG_FILE=probe.log ./load_only reloc_probe.cubin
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

    // 读文件到内存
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
    printf("[load_only] 读入 %s (%ld 字节)\n", path, sz);

    CUresult r;
    if ((r = cuInit(0)) != CUDA_SUCCESS) {
        fprintf(stderr, "cuInit: %s\n", estr(r)); return 1; }

    CUdevice dev;
    if ((r = cuDeviceGet(&dev, 0)) != CUDA_SUCCESS) {
        fprintf(stderr, "cuDeviceGet: %s\n", estr(r)); return 1; }

    char name[128] = {0};
    cuDeviceGetName(name, (int)sizeof(name) - 1, dev);
    printf("[load_only] device 0 = %s\n", name);

    CUcontext ctx;
    if ((r = cuCtxCreate(&ctx, 0, dev)) != CUDA_SUCCESS) {
        fprintf(stderr, "cuCtxCreate: %s\n", estr(r)); return 1; }

    // ★ 只加载. driver 在这一步做 relocation; hook 的 DIFF/FIX 也在这里跑.
    CUmodule mod;
    r = cuModuleLoadData(&mod, buf);
    printf("[load_only] cuModuleLoadData rc=%d (%s)\n", (int)r, estr(r));
    if (r != CUDA_SUCCESS) { cuCtxDestroy(ctx); return 1; }

    printf("[load_only] 加载完成, 未启动任何 kernel. 退出.\n");

    // 不 unload (DIFF/FIX 已在 LoadData 内同步跑完); 销毁 context 退出.
    cuCtxDestroy(ctx);
    free(buf);
    return 0;
}