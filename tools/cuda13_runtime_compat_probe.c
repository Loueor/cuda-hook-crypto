#define _GNU_SOURCE
#include <dlfcn.h>
#include <cuda_runtime_api.h>

/* Probe-only compatibility for the CUDA 13 header/runtime symbol mismatch.
 * This file is not linked into the production Hook artifact. */
cudaError_t cudaGetDeviceProperties_v2(struct cudaDeviceProp* prop, int device)
{
    typedef cudaError_t (*legacy_fn)(struct cudaDeviceProp*, int);
    legacy_fn fn = (legacy_fn)dlsym(RTLD_NEXT, "cudaGetDeviceProperties");
    return fn ? fn(prop, device) : cudaErrorUnknown;
}
