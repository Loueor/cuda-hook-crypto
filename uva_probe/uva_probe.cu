// =============================================================================
// uva_probe.cu — 主动触发 L1/L2/L3 UVA/UM/VMM/Peer 场景
//
// 每个 case 内嵌 "漏洞证明"逻辑:
//   1. 分配 (cuMemHostAlloc / cuMemAllocManaged / cuMemCreate+Map / cuMemHostRegister)
//   2. 写敏感数据 (SECRET_STRING)
//   3. GPU kernel 读该数据 → 拷到 device_out
//   4. 拿 device_out 回 host 验证 kernel 真读到了敏感数据 (证明 zero-copy 路径 work)
//   5. "attacker" 侧: 直接 memcpy(attacker_buf, host_ptr) 看是否明文可读
//      (证明漏洞真实存在: host memory 上是明文, 攻击者能读)
//
// 目的:
//   - 让 hook_uva 观测: 各 API 是否被拦到 (预期都能拦到)
//   - 证明"L1/L2 zero-copy 场景下 host memory 上是明文, 加密漏洞真实存在"
//   - 后续做 C1 防御 (拦 GetDevPtr 返回 error) 时用 probe 验证防御生效
//
// 编译: nvcc -arch=sm_89 -o uva_probe uva_probe.cu -lcuda -lcudart
// =============================================================================

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#define SECRET_A "SECRET_L1_zero_copy_HostAlloc_XYZ"
#define SECRET_B "SECRET_L2_ManagedMem_ABC"
#define SECRET_C "SECRET_L2_VMM_DEF"
#define SECRET_D "SECRET_L1b_HostRegister_GHI"

#define N 4096  // 每个 buffer 4 KB

#define CHECK_CU(call) do {                                                     \
    CUresult _r = (call);                                                       \
    if (_r != CUDA_SUCCESS) {                                                   \
        const char* _e = NULL;                                                  \
        cuGetErrorString(_r, &_e);                                              \
        fprintf(stderr, "  ✗ CU error at %s:%d: %s = %d (%s)\n",               \
                __FILE__, __LINE__, #call, _r, _e ? _e : "?");                 \
        return -1;                                                              \
    }                                                                           \
} while (0)

#define CHECK_CU_SOFT(call, tag) do {                                           \
    CUresult _r = (call);                                                       \
    const char* _e = NULL;                                                      \
    cuGetErrorString(_r, &_e);                                                  \
    printf("  [%s] ret=%d (%s)\n", tag, _r, _e ? _e : "?");                   \
} while (0)

// Kernel: 从 src 读 N 字节, 拷到 dst. src 可以是 pinned/managed/VMM 上的 device ptr.
__global__ void read_and_copy(const char* src, char* dst, int n)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) dst[i] = src[i];
}

// 把 device buffer 拷回 host, 打印前 K 字节 ASCII
static void dump_gpu(const char* label, CUdeviceptr d, int n, int max_print)
{
    char host[N + 1] = {0};
    cuMemcpyDtoH(host, d, n);
    host[n] = 0;
    int k = (n < max_print) ? n : max_print;
    printf("  [%s] GPU-side content (first %dB): \"%.*s\"\n", label, k, k, host);
}

// 从 host_ptr 直接读并打印 (模拟 "host attacker" 攻击)
static void dump_host_attacker(const char* label, void* host_ptr, int n, int max_print)
{
    char buf[N + 1] = {0};
    memcpy(buf, host_ptr, n);
    buf[n] = 0;
    int k = (n < max_print) ? n : max_print;
    printf("  [%s] HOST-side read (first %dB): \"%.*s\"\n", label, k, k, buf);
}

// =============================================================================
// Case A: L1 zero-copy — cuMemHostAlloc(MAPPED) + GetDevPtr + kernel 直读
// =============================================================================
static int case_A(void)
{
    printf("\n═══ Case A: L1 zero-copy (cuMemHostAlloc mapped + cuMemHostGetDevicePointer) ═══\n");

    // 1. 分配 pinned + mapped
    void* h_ptr = NULL;
    CHECK_CU_SOFT(cuMemHostAlloc(&h_ptr, N, CU_MEMHOSTALLOC_DEVICEMAP),
                  "cuMemHostAlloc(MAPPED)");
    if (!h_ptr) { printf("  ✗ alloc failed, skip\n"); return -1; }

    // 2. 写敏感数据
    strcpy((char*)h_ptr, SECRET_A);
    printf("  [prep] wrote \"%s\" to host_ptr=%p\n", SECRET_A, h_ptr);

    // 3. 拿 device pointer (关键 zero-copy API)
    CUdeviceptr d_ptr = 0;
    CHECK_CU_SOFT(cuMemHostGetDevicePointer(&d_ptr, h_ptr, 0),
                  "cuMemHostGetDevicePointer");
    if (!d_ptr) { printf("  ✗ GetDevPtr blocked/failed → kernel 拿不到 device_ptr, C1 防御生效!\n"); cuMemFreeHost(h_ptr); return 0; }

    // 4. 分配 device output buffer, kernel 从 zero-copy pointer 读
    CUdeviceptr d_out;
    CHECK_CU(cuMemAlloc(&d_out, N));
    CHECK_CU(cuMemsetD8(d_out, 0, N));
    read_and_copy<<<(N+255)/256, 256>>>((char*)d_ptr, (char*)d_out, N);
    cudaDeviceSynchronize();

    // 5. 验证 kernel 真读到了敏感数据 (走 zero-copy 路径)
    dump_gpu("kernel-out", d_out, N, 40);

    // 6. 模拟 host attacker: 直接读 host_ptr (证明明文可读, 漏洞真实)
    dump_host_attacker("host-attacker", h_ptr, N, 40);

    cuMemFree(d_out);
    cuMemFreeHost(h_ptr);
    return 0;
}

// =============================================================================
// Case B: L2 UM — cuMemAllocManaged + kernel 读
// =============================================================================
static int case_B(void)
{
    printf("\n═══ Case B: L2 Unified Memory (cuMemAllocManaged) ═══\n");

    CUdeviceptr ptr = 0;
    CHECK_CU_SOFT(cuMemAllocManaged(&ptr, N, CU_MEM_ATTACH_GLOBAL),
                  "cuMemAllocManaged");
    if (!ptr) { printf("  ✗ alloc failed, skip\n"); return -1; }

    // UM: host/device 共用同一虚地址. 直接 strcpy 到 (void*)ptr.
    strcpy((char*)ptr, SECRET_B);
    printf("  [prep] wrote \"%s\" to managed_ptr=%p\n", SECRET_B, (void*)ptr);

    CUdeviceptr d_out;
    CHECK_CU(cuMemAlloc(&d_out, N));
    CHECK_CU(cuMemsetD8(d_out, 0, N));
    read_and_copy<<<(N+255)/256, 256>>>((char*)ptr, (char*)d_out, N);
    cudaDeviceSynchronize();

    dump_gpu("kernel-out", d_out, N, 40);
    dump_host_attacker("host-attacker", (void*)ptr, N, 40);

    cuMemFree(d_out);
    cuMemFree(ptr);
    return 0;
}

// =============================================================================
// Case C: L2 VMM — cuMemCreate + cuMemMap + cuMemSetAccess + HtoD + kernel
// =============================================================================
static int case_C(void)
{
    printf("\n═══ Case C: L2 VMM (cuMemCreate/Map/SetAccess) ═══\n");

    CUdevice dev; CHECK_CU(cuDeviceGet(&dev, 0));
    int dev_id;   CHECK_CU(cuCtxGetDevice(&dev_id));

    // VMM alloc granularity (通常 2 MiB)
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;

    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop,
                                            CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t aligned = ((N + gran - 1) / gran) * gran;
    printf("  [info] granularity=%zu, aligned size=%zu\n", gran, aligned);

    // 1. cuMemCreate
    CUmemGenericAllocationHandle handle = 0;
    CHECK_CU_SOFT(cuMemCreate(&handle, aligned, &prop, 0), "cuMemCreate");
    if (!handle) { printf("  ✗ Create failed, skip\n"); return -1; }

    // 2. reserve VA
    CUdeviceptr va = 0;
    CHECK_CU_SOFT(cuMemAddressReserve(&va, aligned, 0, 0, 0), "cuMemAddressReserve");

    // 3. Map + SetAccess
    CHECK_CU_SOFT(cuMemMap(va, aligned, 0, handle, 0), "cuMemMap");
    CUmemAccessDesc adesc = {};
    adesc.location = prop.location;
    adesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU_SOFT(cuMemSetAccess(va, aligned, &adesc, 1), "cuMemSetAccess");

    // 4. HtoD 写数据 — 走 hook_copy (若开加密就密文过总线)
    char* h_src = (char*)calloc(1, aligned);
    strcpy(h_src, SECRET_C);
    printf("  [prep] cuMemcpyHtoD writing \"%s\" to VMM va=%p\n", SECRET_C, (void*)va);
    CHECK_CU_SOFT(cuMemcpyHtoD(va, h_src, aligned), "cuMemcpyHtoD-to-VMM");

    // 5. kernel 读 VMM
    CUdeviceptr d_out;
    CHECK_CU(cuMemAlloc(&d_out, N));
    CHECK_CU(cuMemsetD8(d_out, 0, N));
    read_and_copy<<<(N+255)/256, 256>>>((char*)va, (char*)d_out, N);
    cudaDeviceSynchronize();
    dump_gpu("kernel-out (VMM)", d_out, N, 40);

    // 6. clean
    cuMemFree(d_out);
    cuMemUnmap(va, aligned);
    cuMemAddressFree(va, aligned);
    cuMemRelease(handle);
    free(h_src);
    return 0;
}

// =============================================================================
// Case D: L1b — cuMemHostRegister(MAPPED) + GetDevPtr + kernel 直读
//   (跟 Case A 同理, 但用 already-malloc'd buffer)
// =============================================================================
static int case_D(void)
{
    printf("\n═══ Case D: L1b pinned register (cuMemHostRegister mapped + GetDevPtr) ═══\n");

    char* buf = (char*)malloc(N);
    if (!buf) return -1;

    // Register 已有 malloc buffer as pinned + mapped
    CHECK_CU_SOFT(cuMemHostRegister(buf, N, CU_MEMHOSTREGISTER_DEVICEMAP),
                  "cuMemHostRegister(MAPPED)");

    strcpy(buf, SECRET_D);
    printf("  [prep] wrote \"%s\" to malloc'd+registered buf=%p\n", SECRET_D, buf);

    CUdeviceptr d_ptr = 0;
    CHECK_CU_SOFT(cuMemHostGetDevicePointer(&d_ptr, buf, 0), "cuMemHostGetDevicePointer");
    if (!d_ptr) {
        printf("  ✗ GetDevPtr blocked/failed → kernel 拿不到 device_ptr, C1 防御生效!\n");
        cuMemHostUnregister(buf);
        free(buf);
        return 0;
    }

    CUdeviceptr d_out;
    CHECK_CU(cuMemAlloc(&d_out, N));
    CHECK_CU(cuMemsetD8(d_out, 0, N));
    read_and_copy<<<(N+255)/256, 256>>>((char*)d_ptr, (char*)d_out, N);
    cudaDeviceSynchronize();

    dump_gpu("kernel-out", d_out, N, 40);
    dump_host_attacker("host-attacker", buf, N, 40);

    cuMemFree(d_out);
    cuMemHostUnregister(buf);
    free(buf);
    return 0;
}

// =============================================================================
// Case E: L3 peer copy — cuMemcpyPeer (需要 >= 2 GPU, 单卡跳过)
// =============================================================================
static int case_E(void)
{
    printf("\n═══ Case E: L3 peer copy (cuMemcpyPeer) — needs >= 2 GPUs ═══\n");
    int n_dev = 0;
    cuDeviceGetCount(&n_dev);
    if (n_dev < 2) { printf("  [skip] only %d GPU available\n", n_dev); return 0; }

    // 略: 两卡场景本机不具备
    printf("  [todo] 2-GPU peer copy path (本机单卡, 未实现)\n");
    return 0;
}

// =============================================================================
int main(void)
{
    printf("═══════════════════════════════════════════════════════════\n");
    printf("  UVA / UM / VMM / Peer probe — 触发 hook_uva 各场景\n");
    printf("═══════════════════════════════════════════════════════════\n");

    CHECK_CU(cuInit(0));
    CUdevice dev;
    CHECK_CU(cuDeviceGet(&dev, 0));
    char name[128];
    cuDeviceGetName(name, sizeof(name), dev);
    printf("  [info] device 0 = %s\n", name);

    CUcontext ctx;
    CUctxCreateParams ctx_params = {};
    CHECK_CU(cuCtxCreate(&ctx, &ctx_params, 0, dev));

    case_A();
    case_B();
    case_C();
    case_D();
    case_E();

    printf("\n═══ probe done ═══\n");
    cuCtxDestroy(ctx);
    return 0;
}
