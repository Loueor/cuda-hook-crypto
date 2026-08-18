#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(CUresult rc, const char* where)
{
    if (!rc) return;
    const char* name = NULL;
    cuGetErrorName(rc, &name);
    fprintf(stderr, "%s: %d (%s)\n", where, (int)rc,
            name ? name : "unknown");
    exit(2);
}

int main(void)
{
    const size_t bytes = 16u * 1024u * 1024u;
    CUdevice device;
    CUcontext context;
    CUdeviceptr dst;
    unsigned char* src = malloc(bytes);
    if (!src) return 2;
    memset(src, 0x5a, bytes);
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "retain");
    check(cuCtxSetCurrent(context), "set current");
    check(cuMemAlloc(&dst, bytes), "cuMemAlloc");
    CUresult rc = cuMemcpyHtoD(dst, src, bytes);
    printf("PIPELINE_FAULT fail_closed=%d rc=%d\n", rc != CUDA_SUCCESS,
           (int)rc);
    cuMemFree(dst);
    cuDevicePrimaryCtxRelease(device);
    free(src);
    return rc == CUDA_SUCCESS ? 3 : 0;
}
