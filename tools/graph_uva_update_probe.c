#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(call) do { CUresult _r = (call); if (_r != CUDA_SUCCESS) {    \
    const char* _n = NULL; cuGetErrorName(_r, &_n);                         \
    fprintf(stderr, "%s rc=%d (%s) line=%d\n", #call, (int)_r,            \
            _n ? _n : "?", __LINE__); return 1; } } while (0)

static const char kPtx[] =
    ".version 8.0\n.target sm_80\n.address_size 64\n"
    ".visible .entry add_one(.param .u64 ptr) {\n"
    ".reg .b64 %rd<2>; .reg .u32 %r<2>;\n"
    "ld.param.u64 %rd1,[ptr]; ld.global.u32 %r1,[%rd1];\n"
    "add.u32 %r1,%r1,1; st.global.u32 [%rd1],%r1; ret; }\n";

static CUDA_KERNEL_NODE_PARAMS params(CUfunction f, CUdeviceptr* pointer)
{
    static void* args[1];
    CUDA_KERNEL_NODE_PARAMS p;
    memset(&p, 0, sizeof(p));
    args[0] = pointer;
    p.func = f;
    p.gridDimX = p.gridDimY = p.gridDimZ = 1;
    p.blockDimX = p.blockDimY = p.blockDimZ = 1;
    p.kernelParams = args;
    return p;
}

int main(int argc, char** argv)
{
    if (argc < 2) return 2;
    int expect_reject = argc > 2 && atoi(argv[2]) != 0;
    CHECK(cuInit(0));
    CUdevice dev; CHECK(cuDeviceGet(&dev, 0));
    CUcontext ctx; CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CHECK(cuCtxSetCurrent(ctx));
    CUmodule mod; CHECK(cuModuleLoadData(&mod, kPtx));
    CUfunction f; CHECK(cuModuleGetFunction(&f, mod, "add_one"));

    uint32_t* host = NULL;
    CHECK(cuMemHostAlloc((void**)&host, 4096, CU_MEMHOSTALLOC_DEVICEMAP));
    *host = 41;
    CUdeviceptr host_alias; CHECK(cuMemHostGetDevicePointer(&host_alias, host, 0));
    CUdeviceptr device; CHECK(cuMemAlloc(&device, 4096));
    CHECK(cuMemsetD32(device, 10, 1));

    CUgraph graph1; CUgraphNode node1;
    CHECK(cuGraphCreate(&graph1, 0));
    CUDA_KERNEL_NODE_PARAMS pdev = params(f, &device);
    CHECK(cuGraphAddKernelNode(&node1, graph1, NULL, 0, &pdev));

    CUgraphExec exec = NULL;
    CUresult update_rc = CUDA_SUCCESS;
    CUgraph graph2 = NULL;
    if (!strcmp(argv[1], "node_set")) {
        CUDA_KERNEL_NODE_PARAMS phost = params(f, &host_alias);
        update_rc = cuGraphKernelNodeSetParams(node1, &phost);
        if (update_rc == CUDA_SUCCESS)
            CHECK(cuGraphInstantiateWithFlags(&exec, graph1, 0));
    } else {
        CHECK(cuGraphInstantiateWithFlags(&exec, graph1, 0));
        if (!strcmp(argv[1], "exec_set")) {
            CUDA_KERNEL_NODE_PARAMS phost = params(f, &host_alias);
            update_rc = cuGraphExecKernelNodeSetParams(exec, node1, &phost);
        } else if (!strcmp(argv[1], "exec_update")) {
            CUgraphNode node2;
            CHECK(cuGraphCreate(&graph2, 0));
            CUDA_KERNEL_NODE_PARAMS phost = params(f, &host_alias);
            CHECK(cuGraphAddKernelNode(&node2, graph2, NULL, 0, &phost));
            CUgraphExecUpdateResultInfo info;
            memset(&info, 0, sizeof(info));
            update_rc = cuGraphExecUpdate(exec, graph2, &info);
        } else return 2;
    }

    printf("action=%s update_rc=%d expect_reject=%d\n", argv[1],
           (int)update_rc, expect_reject);
    if (expect_reject) {
        if (update_rc != CUDA_ERROR_NOT_SUPPORTED) return 3;
    } else {
        if (update_rc != CUDA_SUCCESS || !exec) return 4;
        CUstream stream; CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        CHECK(cuGraphLaunch(exec, stream));
        CHECK(cuStreamSynchronize(stream));
        printf("action=%s host_value=%u verified=%d\n", argv[1], *host,
               *host == 42);
        if (*host != 42) return 5;
        CHECK(cuStreamDestroy(stream));
    }

    if (exec) CHECK(cuGraphExecDestroy(exec));
    if (graph2) CHECK(cuGraphDestroy(graph2));
    CHECK(cuGraphDestroy(graph1));
    CHECK(cuMemFree(device));
    CHECK(cuMemFreeHost(host));
    CHECK(cuModuleUnload(mod));
    CHECK(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
