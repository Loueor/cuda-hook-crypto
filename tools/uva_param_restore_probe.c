#define _GNU_SOURCE
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char ptx[] =
    ".version 8.0\n.target sm_80\n.address_size 64\n"
    ".visible .entry add_one(.param .u64 p,.param .u64 count){"
    ".reg .pred %q;.reg .b32 %r<6>;.reg .b64 %rd<5>;"
    "ld.param.u64 %rd1,[p];ld.param.u64 %rd2,[count];"
    "mov.u32 %r1,%ctaid.x;mov.u32 %r2,%ntid.x;mov.u32 %r3,%tid.x;"
    "mad.lo.u32 %r4,%r1,%r2,%r3;cvt.u64.u32 %rd3,%r4;"
    "setp.ge.u64 %q,%rd3,%rd2;@%q bra done;"
    "add.u64 %rd4,%rd1,%rd3;ld.global.u8 %r5,[%rd4];"
    "add.u32 %r5,%r5,1;st.global.u8 [%rd4],%r5;done:ret;}\n";

static void check(CUresult rc, const char* what)
{
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "%s failed rc=%d\n", what, (int)rc);
        exit(2);
    }
}

int main(void)
{
    enum { bytes = 4096, iterations = 50 };
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction function;
    CUstream stream;
    CUdeviceptr warm = 0, alias = 0, argument = 0;
    void* host = NULL;
    uint64_t count = bytes;

    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "primary retain");
    check(cuCtxSetCurrent(context), "set context");
    check(cuModuleLoadData(&module, ptx), "module load");
    check(cuModuleGetFunction(&function, module, "add_one"), "function");
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "stream");

    unsigned char seed[64] = {0};
    check(cuMemAlloc(&warm, sizeof(seed)), "warm alloc");
    check(cuMemcpyHtoD(warm, seed, sizeof(seed)), "crypto warmup");
    check(cuMemFree(warm), "warm free");

    check(cuMemHostAlloc(&host, bytes, CU_MEMHOSTALLOC_DEVICEMAP), "host alloc");
    check(cuMemHostGetDevicePointer(&alias, host, 0), "device alias");
    memset(host, 0, bytes);
    argument = alias;
    void* params[] = {&argument, &count};

    for (int i = 0; i < iterations; ++i) {
        check(cuLaunchKernel(function, 16, 1, 1, 256, 1, 1, 0,
                             stream, params, NULL), "launch");
        if (argument != alias) {
            fprintf(stderr,
                    "PARAM_RESTORE failed iteration=%d alias=%p argument=%p\n",
                    i, (void*)alias, (void*)argument);
            return 3;
        }
    }
    check(cuStreamSynchronize(stream), "stream sync");
    for (size_t i = 0; i < bytes; ++i) {
        if (((unsigned char*)host)[i] != iterations) {
            fprintf(stderr, "data mismatch offset=%zu got=%u expected=%d\n",
                    i, (unsigned)((unsigned char*)host)[i], iterations);
            return 4;
        }
    }

    printf("PARAM_RESTORE verified=1 iterations=%d alias_stable=1\n", iterations);
    check(cuMemFreeHost(host), "host free");
    check(cuStreamDestroy(stream), "stream destroy");
    check(cuModuleUnload(module), "module unload");
    check(cuDevicePrimaryCtxRelease(device), "primary release");
    return 0;
}
