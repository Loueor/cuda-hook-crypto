#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#define CHECK_CU(call) do { \
    CUresult rc_ = (call); \
    if (rc_ != CUDA_SUCCESS) { \
        const char* message_ = nullptr; \
        cuGetErrorString(rc_, &message_); \
        std::fprintf(stderr, "%s failed: rc=%d (%s)\n", #call, (int)rc_, \
                     message_ ? message_ : "unknown"); \
        return 2; \
    } \
} while (0)

__global__ void read_host_vmm(const unsigned char* source,
                              unsigned char* destination)
{
    destination[threadIdx.x] = source[threadIdx.x];
}

int main()
{
    CHECK_CU(cuInit(0));
    CUdevice device = 0;
    CHECK_CU(cuDeviceGet(&device, 0));
    CUcontext context = nullptr;
    CUctxCreateParams context_params = {};
    CHECK_CU(cuCtxCreate(&context, &context_params, 0, device));

    CUmemAllocationProp property = {};
    property.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    property.location.type = CU_MEM_LOCATION_TYPE_HOST;
    property.location.id = 0;

    size_t granularity = 0;
    CUresult granularity_rc = cuMemGetAllocationGranularity(
        &granularity, &property, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (granularity_rc != CUDA_SUCCESS) {
        std::fprintf(stderr, "HOST_VMM_UNSUPPORTED stage=granularity rc=%d\n",
                     (int)granularity_rc);
        cuCtxDestroy(context);
        return 77;
    }

    CUmemGenericAllocationHandle handle = 0;
    CUresult create_rc = cuMemCreate(&handle, granularity, &property, 0);
    if (create_rc != CUDA_SUCCESS) {
        std::fprintf(stderr, "HOST_VMM_UNSUPPORTED stage=create rc=%d\n",
                     (int)create_rc);
        cuCtxDestroy(context);
        return 77;
    }

    CUdeviceptr address = 0;
    CHECK_CU(cuMemAddressReserve(&address, granularity, 0, 0, 0));
    CHECK_CU(cuMemMap(address, granularity, 0, handle, 0));

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = 0;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU(cuMemSetAccess(address, granularity, &access, 1));

    unsigned char input[64] = {};
    const char marker[] = "HOST_VMM_RAW_DUMP_MARKER";
    std::memcpy(input, marker, sizeof(marker));
    CHECK_CU(cuMemcpyHtoD(address, input, sizeof(input)));

    CUdeviceptr output = 0;
    CHECK_CU(cuMemAlloc(&output, sizeof(input)));
    read_host_vmm<<<1, 64>>>((const unsigned char*)address,
                             (unsigned char*)output);
    CHECK_CU(cuCtxSynchronize());

    unsigned char check[64] = {};
    CHECK_CU(cuMemcpyDtoH(check, output, sizeof(check)));
    int valid = std::memcmp(input, check, sizeof(input)) == 0;

    CHECK_CU(cuMemFree(output));
    CHECK_CU(cuMemUnmap(address, granularity));
    CHECK_CU(cuMemAddressFree(address, granularity));
    CHECK_CU(cuMemRelease(handle));
    CHECK_CU(cuCtxDestroy(context));

    std::fprintf(stderr, "HOST_VMM_SUPPORTED verify=%s\n", valid ? "ok" : "failed");
    return valid ? 0 : 3;
}
