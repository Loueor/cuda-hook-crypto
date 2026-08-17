#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define N 4096

#define CHECK_CU(call) do { \
    CUresult rc_ = (call); \
    if (rc_ != CUDA_SUCCESS) { \
        const char* text_ = nullptr; \
        cuGetErrorString(rc_, &text_); \
        std::fprintf(stderr, "%s failed rc=%d (%s)\n", #call, (int)rc_, \
                     text_ ? text_ : "unknown"); \
        return false; \
    } \
} while (0)

__global__ void add_one(unsigned char* data, int count)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) data[index] = (unsigned char)(data[index] + 1);
}

static bool verify_value(const unsigned char* data, unsigned char expected)
{
    for (int i = 0; i < N; ++i)
        if (data[i] != expected) return false;
    return true;
}

static bool run_managed()
{
    CUdeviceptr pointer = 0;
    CHECK_CU(cuMemAllocManaged(&pointer, N, CU_MEM_ATTACH_GLOBAL));
    std::memset((void*)pointer, 10, N);
    add_one<<<16, 256>>>((unsigned char*)pointer, N);
    CHECK_CU(cuCtxSynchronize());
    bool ok = verify_value((unsigned char*)pointer, 11);

    // The first CPU write after write-back should fault once, mark the owned
    // mmap shadow dirty, and transparently make that page writable.
    std::memset((void*)pointer, 12, N);
    add_one<<<16, 256>>>((unsigned char*)pointer, N);
    CHECK_CU(cuCtxSynchronize());
    ok = verify_value((unsigned char*)pointer, 13) && ok;

    // No CPU write here: pre-launch may reuse the already encrypted backing.
    add_one<<<16, 256>>>((unsigned char*)pointer, N);
    CHECK_CU(cuCtxSynchronize());
    ok = verify_value((unsigned char*)pointer, 14) && ok;
    CHECK_CU(cuMemFree(pointer));
    std::fprintf(stderr, "WRITEBACK managed=%s\n", ok ? "ok" : "failed");
    return ok;
}

static bool run_host_alloc(unsigned int flags, const char* label)
{
    void* host = nullptr;
    CHECK_CU(cuMemHostAlloc(&host, N, flags));
    std::memset(host, 20, N);
    CUdeviceptr device = 0;
    CHECK_CU(cuMemHostGetDevicePointer(&device, host, 0));
    add_one<<<16, 256>>>((unsigned char*)device, N);
    CHECK_CU(cuCtxSynchronize());
    bool ok = verify_value((unsigned char*)host, 21);
    CHECK_CU(cuMemFreeHost(host));
    std::fprintf(stderr, "WRITEBACK %s=%s\n", label, ok ? "ok" : "failed");
    return ok;
}

static bool run_host_register()
{
    unsigned char* host = (unsigned char*)std::malloc(N);
    if (!host) return false;
    std::memset(host, 30, N);
    CHECK_CU(cuMemHostRegister(host, N, 0));
    CUdeviceptr device = 0;
    CHECK_CU(cuMemHostGetDevicePointer(&device, host, 0));
    add_one<<<16, 256>>>((unsigned char*)device, N);
    CHECK_CU(cuCtxSynchronize());
    bool ok = verify_value(host, 31);
    CHECK_CU(cuMemHostUnregister(host));
    std::free(host);
    std::fprintf(stderr, "WRITEBACK host_register_lazy=%s\n",
                 ok ? "ok" : "failed");
    return ok;
}

int main()
{
    if (cuInit(0) != CUDA_SUCCESS) return 2;
    CUdevice device = 0;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) return 2;
    CUcontext context = nullptr;
    CUctxCreateParams params = {};
    if (cuCtxCreate(&context, &params, 0, device) != CUDA_SUCCESS) return 2;

    // Trigger the existing copy-protection initialization before the UVA
    // shadow paths allocate managed/pinned backing storage.
    unsigned char seed[64] = {};
    CUdeviceptr seed_device = 0;
    if (cuMemAlloc(&seed_device, sizeof(seed)) != CUDA_SUCCESS) return 2;
    if (cuMemcpyHtoD(seed_device, seed, sizeof(seed)) != CUDA_SUCCESS) return 2;
    if (cuMemFree(seed_device) != CUDA_SUCCESS) return 2;

    bool ok = run_managed();
    ok = run_host_alloc(0, "host_alloc_lazy") && ok;
    ok = run_host_alloc(CU_MEMHOSTALLOC_DEVICEMAP,
                        "host_alloc_devicemap") && ok;
    ok = run_host_register() && ok;

    cuCtxDestroy(context);
    std::fprintf(stderr, "WRITEBACK overall=%s\n", ok ? "ok" : "failed");
    return ok ? 0 : 3;
}
