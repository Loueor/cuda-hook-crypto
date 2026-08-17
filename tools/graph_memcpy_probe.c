#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do {                                                   \
    CUresult _r = (call);                                                  \
    if (_r != CUDA_SUCCESS) {                                              \
        const char* _name = NULL;                                          \
        cuGetErrorName(_r, &_name);                                        \
        fprintf(stderr, "%s failed: %d (%s) at %s:%d\n", #call,          \
                (int)_r, _name ? _name : "?", __FILE__, __LINE__);        \
        return 1;                                                          \
    }                                                                      \
} while (0)

static void fill(uint8_t* p, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; ++i)
        p[i] = (uint8_t)((i * 131u + seed * 17u) & 0xffu);
}

static CUDA_MEMCPY3D htod_params(void* host, CUdeviceptr device, size_t n)
{
    CUDA_MEMCPY3D p;
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = CU_MEMORYTYPE_HOST;
    p.srcHost = host;
    p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    p.dstDevice = device;
    p.WidthInBytes = n;
    p.Height = 1;
    p.Depth = 1;
    return p;
}

static CUDA_MEMCPY3D dtoh_params(CUdeviceptr device, void* host, size_t n)
{
    CUDA_MEMCPY3D p;
    memset(&p, 0, sizeof(p));
    p.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    p.srcDevice = device;
    p.dstMemoryType = CU_MEMORYTYPE_HOST;
    p.dstHost = host;
    p.WidthInBytes = n;
    p.Height = 1;
    p.Depth = 1;
    return p;
}

int main(int argc, char** argv)
{
    size_t n = argc > 1 ? strtoull(argv[1], NULL, 0) : (1u << 20);
    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK(cuCtxSetCurrent(ctx));

    uint8_t *src1 = NULL, *src2 = NULL, *dst1 = NULL, *dst2 = NULL;
    CHECK(cuMemHostAlloc((void**)&src1, n, 0));
    CHECK(cuMemHostAlloc((void**)&src2, n, 0));
    CHECK(cuMemHostAlloc((void**)&dst1, n, 0));
    CHECK(cuMemHostAlloc((void**)&dst2, n, 0));
    CUdeviceptr device = 0;
    CHECK(cuMemAlloc(&device, n));

    CUgraph graph;
    CUgraphNode h2d, d2h;
    CHECK(cuGraphCreate(&graph, 0));
    CUDA_MEMCPY3D hp = htod_params(src1, device, n);
    CHECK(cuGraphAddMemcpyNode(&h2d, graph, NULL, 0, &hp, ctx));
    CUDA_MEMCPY3D dp = dtoh_params(device, dst1, n);
    CHECK(cuGraphAddMemcpyNode(&d2h, graph, &h2d, 1, &dp, ctx));

    CUgraphExec exec;
    CHECK(cuGraphInstantiateWithFlags(&exec, graph, 0));
    CUstream stream;
    CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    for (unsigned replay = 1; replay <= 3; ++replay) {
        fill(src1, n, replay);
        memset(dst1, 0xa5, n);
        CHECK(cuGraphLaunch(exec, stream));
        CHECK(cuStreamSynchronize(stream));
        if (memcmp(src1, dst1, n) != 0) {
            fprintf(stderr, "replay %u mismatch\n", replay);
            return 2;
        }
        printf("replay=%u bytes=%zu ok\n", replay, n);
    }

    fill(src2, n, 99);
    memset(dst2, 0x5a, n);
    hp = htod_params(src2, device, n);
    dp = dtoh_params(device, dst2, n);
    CHECK(cuGraphExecMemcpyNodeSetParams(exec, h2d, &hp, ctx));
    CHECK(cuGraphExecMemcpyNodeSetParams(exec, d2h, &dp, ctx));
    CHECK(cuGraphLaunch(exec, stream));
    CHECK(cuStreamSynchronize(stream));
    if (memcmp(src2, dst2, n) != 0) {
        fprintf(stderr, "updated-params mismatch\n");
        return 3;
    }
    printf("updated_params bytes=%zu ok\n", n);

    CHECK(cuGraphExecDestroy(exec));
    CHECK(cuGraphDestroy(graph));
    CHECK(cuStreamDestroy(stream));
    CHECK(cuMemFree(device));
    CHECK(cuMemFreeHost(src1));
    CHECK(cuMemFreeHost(src2));
    CHECK(cuMemFreeHost(dst1));
    CHECK(cuMemFreeHost(dst2));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
