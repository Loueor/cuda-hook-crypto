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

static const char kPtx[] =
    ".version 8.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    ".visible .entry add_one(.param .u64 ptr)\n"
    "{\n"
    "  .reg .b64 %rd<2>;\n"
    "  .reg .u32 %r<2>;\n"
    "  ld.param.u64 %rd1, [ptr];\n"
    "  ld.global.u32 %r1, [%rd1];\n"
    "  add.u32 %r1, %r1, 1;\n"
    "  st.global.u32 [%rd1], %r1;\n"
    "  ret;\n"
    "}\n";

typedef enum { MODE_PINNED, MODE_MANAGED, MODE_HOST_VMM } probe_mode_t;

int main(int argc, char** argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s pinned|managed|hostvmm [expect_reject] "
                        "[expect_auth_fail] [replays] [test_overlap]\n",
                argv[0]);
        return 2;
    }
    probe_mode_t mode;
    if (!strcmp(argv[1], "pinned")) mode = MODE_PINNED;
    else if (!strcmp(argv[1], "managed")) mode = MODE_MANAGED;
    else if (!strcmp(argv[1], "hostvmm")) mode = MODE_HOST_VMM;
    else return 2;
    int expect_reject = argc > 2 && atoi(argv[2]) != 0;
    int expect_auth_fail = argc > 3 && atoi(argv[3]) != 0;
    int replays = argc > 4 ? atoi(argv[4]) : 1;
    int test_overlap = argc > 5 && atoi(argv[5]) != 0;
    if (replays < 1) replays = 1;

    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK(cuCtxSetCurrent(ctx));

    CUmodule module;
    CHECK(cuModuleLoadData(&module, kPtx));
    CUfunction function;
    CHECK(cuModuleGetFunction(&function, module, "add_one"));

    void* host = NULL;
    CUdeviceptr candidate = 0;
    CUmemGenericAllocationHandle handle = 0;
    size_t vmm_size = 0;
    if (mode == MODE_PINNED) {
        CHECK(cuMemHostAlloc(&host, 4096, CU_MEMHOSTALLOC_DEVICEMAP));
        *(uint32_t*)host = 41;
        CHECK(cuMemHostGetDevicePointer(&candidate, host, 0));
    } else if (mode == MODE_MANAGED) {
        CHECK(cuMemAllocManaged(&candidate, 4096, CU_MEM_ATTACH_GLOBAL));
        host = (void*)(uintptr_t)candidate;
        *(uint32_t*)host = 41;
    } else {
        CUmemAllocationProp prop;
        memset(&prop, 0, sizeof(prop));
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id = 0;
        CHECK(cuMemGetAllocationGranularity(
            &vmm_size, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        CHECK(cuMemAddressReserve(&candidate, vmm_size, vmm_size, 0, 0));
        CHECK(cuMemCreate(&handle, vmm_size, &prop, 0));
        CHECK(cuMemMap(candidate, vmm_size, 0, handle, 0));
        CUmemAccessDesc access;
        memset(&access, 0, sizeof(access));
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = dev;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK(cuMemSetAccess(candidate, vmm_size, &access, 1));
        CHECK(cuMemsetD32(candidate, 41, 1));
        CHECK(cuCtxSynchronize());
    }

    void* kernel_args[] = { &candidate };
    CUDA_KERNEL_NODE_PARAMS kp;
    memset(&kp, 0, sizeof(kp));
    kp.func = function;
    kp.gridDimX = kp.gridDimY = kp.gridDimZ = 1;
    kp.blockDimX = kp.blockDimY = kp.blockDimZ = 1;
    kp.kernelParams = kernel_args;

    CUgraph graph;
    CUgraphNode node;
    CHECK(cuGraphCreate(&graph, 0));
    CHECK(cuGraphAddKernelNode(&node, graph, NULL, 0, &kp));
    CUgraphExec exec = NULL;
    CUresult instantiate_rc = cuGraphInstantiateWithFlags(&exec, graph, 0);
    printf("mode=%s instantiate_rc=%d expect_reject=%d\n",
           argv[1], (int)instantiate_rc, expect_reject);
    if (expect_reject) {
        if (instantiate_rc != CUDA_ERROR_NOT_SUPPORTED) {
            fprintf(stderr, "expected CUDA_ERROR_NOT_SUPPORTED (801)\n");
            return 3;
        }
    } else {
        if (instantiate_rc != CUDA_SUCCESS) return 4;
        CUstream stream;
        CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        for (int replay = 0; replay < replays; ++replay) {
            uint32_t before = 41u + (uint32_t)replay * 10u;
            if (mode != MODE_HOST_VMM) *(uint32_t*)host = before;
            CHECK(cuGraphLaunch(exec, stream));
            if (test_overlap) {
                CUresult overlap_rc = cuGraphLaunch(exec, stream);
                printf("mode=%s overlap_rc=%d verified=%d\n", argv[1],
                       (int)overlap_rc,
                       overlap_rc == CUDA_ERROR_NOT_READY);
                if (overlap_rc != CUDA_ERROR_NOT_READY) return 6;
            }
            CUresult sync_rc = cuStreamSynchronize(stream);
            uint32_t value = 0;
            if (mode == MODE_HOST_VMM)
                CHECK(cuMemcpyDtoH(&value, candidate, sizeof(value)));
            else
                value = *(uint32_t*)host;
            int verified = expect_auth_fail
                         ? (sync_rc == CUDA_ERROR_UNKNOWN && value == before)
                         : (sync_rc == CUDA_SUCCESS && value == before + 1u);
            printf("mode=%s replay=%d sync_rc=%d value=%u verified=%d\n",
                   argv[1], replay, (int)sync_rc, value, verified);
            if (!verified) return 5;
            if (expect_auth_fail) break;
        }
        CHECK(cuStreamDestroy(stream));
        CHECK(cuGraphExecDestroy(exec));
    }

    CHECK(cuGraphDestroy(graph));
    if (mode == MODE_PINNED) CHECK(cuMemFreeHost(host));
    else if (mode == MODE_MANAGED) CHECK(cuMemFree(candidate));
    else {
        CHECK(cuMemUnmap(candidate, vmm_size));
        CHECK(cuMemRelease(handle));
        CHECK(cuMemAddressFree(candidate, vmm_size));
    }
    CHECK(cuModuleUnload(module));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
