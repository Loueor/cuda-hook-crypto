#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { CUresult r_ = (call); if (r_ != CUDA_SUCCESS) { \
    const char *n_ = NULL; cuGetErrorName(r_, &n_); \
    fprintf(stderr, "%s failed: %d (%s) line=%d\n", #call, (int)r_, \
            n_ ? n_ : "?", __LINE__); return 1; } } while (0)

static const char kPtx[] =
    ".version 8.0\n.target sm_80\n.address_size 64\n"
    ".visible .entry add_pair(.param .u64 a,.param .u64 b) {\n"
    " .reg .b64 %rd<3>; .reg .u32 %r<3>;\n"
    " ld.param.u64 %rd1,[a]; ld.param.u64 %rd2,[b];\n"
    " ld.global.u32 %r1,[%rd1]; add.u32 %r1,%r1,1; st.global.u32 [%rd1],%r1;\n"
    " ld.global.u32 %r2,[%rd2]; add.u32 %r2,%r2,2; st.global.u32 [%rd2],%r2; ret; }\n";

int main(int argc, char **argv)
{
    int use_custom = argc > 1 && !strcmp(argv[1], "custom");
    int destroy_inflight = argc > 2 && !strcmp(argv[2], "destroy_inflight");
    int pool_slots = argc > 3 ? atoi(argv[3]) : 4;
    if (pool_slots < 2 || pool_slots > 4) return 4;
    CHECK(cuInit(0));
    CUdevice dev; CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx = NULL;
    if (use_custom) CHECK(cuCtxCreate(&ctx, 0, dev));
    else { CHECK(cuDevicePrimaryCtxRetain(&ctx, dev)); CHECK(cuCtxSetCurrent(ctx)); }

    CUmodule module; CUfunction fn;
    CHECK(cuModuleLoadData(&module, kPtx));
    CHECK(cuModuleGetFunction(&fn, module, "add_pair"));

    void *h1 = NULL, *h2 = NULL; CUdeviceptr d1 = 0, d2 = 0;
    CHECK(cuMemHostAlloc(&h1, 4096, CU_MEMHOSTALLOC_DEVICEMAP));
    CHECK(cuMemHostAlloc(&h2, 4096, CU_MEMHOSTALLOC_DEVICEMAP));
    CHECK(cuMemHostGetDevicePointer(&d1, h1, 0));
    CHECK(cuMemHostGetDevicePointer(&d2, h2, 0));
    const size_t off1 = 16, off2 = 128;
    CUdeviceptr p1 = d1 + off1, p2 = d2 + off2;
    *(uint32_t *)((char *)h1 + off1) = 10;
    *(uint32_t *)((char *)h2 + off2) = 20;
    void *args[] = { &p1, &p2 };
    CUDA_KERNEL_NODE_PARAMS kp; memset(&kp, 0, sizeof(kp));
    kp.func = fn; kp.gridDimX = kp.gridDimY = kp.gridDimZ = 1;
    kp.blockDimX = kp.blockDimY = kp.blockDimZ = 1; kp.kernelParams = args;
    CUgraph graph; CUgraphNode node; CUgraphExec exec;
    CHECK(cuGraphCreate(&graph, 0));
    CHECK(cuGraphAddKernelNode(&node, graph, NULL, 0, &kp));
    CHECK(cuGraphInstantiateWithFlags(&exec, graph, 0));

    CUstream streams[5] = {0};
    for (int i = 0; i < 5; ++i)
        CHECK(cuStreamCreate(&streams[i], CU_STREAM_NON_BLOCKING));
    for (int i = 0; i < pool_slots; ++i)
        CHECK(cuGraphLaunch(exec, streams[i]));
    CUresult fifth = cuGraphLaunch(exec, streams[pool_slots]);
    if (fifth != CUDA_ERROR_NOT_READY) {
        fprintf(stderr, "overflow launch expected 600, got %d\n", (int)fifth);
        return 2;
    }
    if (destroy_inflight) {
        CHECK(cuStreamDestroy(streams[0])); streams[0] = NULL;
    }
    for (int i = 0; i < pool_slots; ++i)
        if (streams[i]) CHECK(cuStreamSynchronize(streams[i]));
    uint32_t v1 = *(uint32_t *)((char *)h1 + off1);
    uint32_t v2 = *(uint32_t *)((char *)h2 + off2);
    int verified = v1 >= 11 && v1 <= (uint32_t)(10 + pool_slots) &&
                   v2 == 20 + 2 * (v1 - 10);
    printf("context=%s multi_alloc=1 offsets=%zu,%zu slots=%d overflow=%d values=%u,%u destroy_inflight=%d verified=%d\n",
           use_custom ? "custom" : "primary", off1, off2, pool_slots,
           (int)fifth, v1, v2, destroy_inflight, verified);
    if (!verified) return 3;

    for (int i = 0; i < 5; ++i) if (streams[i]) CHECK(cuStreamDestroy(streams[i]));
    CHECK(cuGraphExecDestroy(exec)); CHECK(cuGraphDestroy(graph));
    CHECK(cuMemFreeHost(h2)); CHECK(cuMemFreeHost(h1)); CHECK(cuModuleUnload(module));
    if (use_custom) CHECK(cuCtxDestroy(ctx));
    else CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
