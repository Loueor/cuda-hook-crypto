#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { CUresult r_=(x); if(r_!=CUDA_SUCCESS){const char*n_=0;cuGetErrorName(r_,&n_);fprintf(stderr,"%s: %d %s\n",#x,(int)r_,n_?n_:"?");return 1;}}while(0)

static void fill(uint8_t* p, size_t n, unsigned seed)
{
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)(i * 29u + seed * 7u);
}

int main(int argc, char** argv)
{
    size_t n = argc > 1 ? strtoull(argv[1], NULL, 0) : (1u << 20);
    CHECK(cuInit(0));
    CUdevice dev; CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx; CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK(cuCtxSetCurrent(ctx));
    uint8_t *src = NULL, *dst = NULL;
    CHECK(cuMemHostAlloc((void**)&src, n, 0));
    CHECK(cuMemHostAlloc((void**)&dst, n, 0));
    CUdeviceptr d = 0; CHECK(cuMemAlloc(&d, n));
    CUstream stream; CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    CHECK(cuMemcpyHtoDAsync(d, src, n, stream));
    CHECK(cuMemcpyDtoHAsync(dst, d, n, stream));
    CUgraph graph; CHECK(cuStreamEndCapture(stream, &graph));
    CUgraphExec exec; CHECK(cuGraphInstantiateWithFlags(&exec, graph, 0));

    for (unsigned replay = 1; replay <= 3; ++replay) {
        fill(src, n, replay + 20);
        memset(dst, 0xcc, n);
        CHECK(cuGraphLaunch(exec, stream));
        CHECK(cuStreamSynchronize(stream));
        if (memcmp(src, dst, n) != 0) {
            fprintf(stderr, "capture replay %u mismatch\n", replay);
            return 2;
        }
        printf("capture_replay=%u bytes=%zu ok\n", replay, n);
    }
    CHECK(cuGraphExecDestroy(exec));
    CHECK(cuGraphDestroy(graph));
    CHECK(cuStreamDestroy(stream));
    CHECK(cuMemFree(d));
    CHECK(cuMemFreeHost(src)); CHECK(cuMemFreeHost(dst));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
