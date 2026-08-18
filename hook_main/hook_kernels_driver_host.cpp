#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <pthread.h>
#include <atomic>
#include <new>
#include <vector>
#include "hook_graph_crypto.h"
#include "hook_graph_native.h"

extern "C" unsigned char g_decrypt_cubin[];
extern "C" unsigned int  g_decrypt_cubin_len;
extern "C" __thread int  g_in_hook;
extern "C" int cukex_derive_key(uint8_t out_key[16], void** out_aes_key_d);
extern "C" void hook_copy_device_pool_stat(int event, uint64_t bytes,
                                             uint64_t slots);
extern "C" int hook_copy_context_first_error(void* context);

static constexpr uint32_t CHUNK_BYTES = 64u * 16u;
static constexpr int MAX_LAYERS = 6;
static constexpr uint64_t SINGLE_WARP_THRESHOLD = 16u * 1024u;
static constexpr uint32_t POOL_SLOTS = 64;
static constexpr uint32_t PATCH_CAP = 32;

static pthread_mutex_t g_init_mutex = PTHREAD_MUTEX_INITIALIZER;
static uint8_t g_host_key[16];
static int g_initialized = 0;
static CUcontext g_init_ctx = nullptr;
static CUstream g_decrypt_stream = nullptr;
static CUmodule g_module = nullptr;
static CUdeviceptr g_rk = 0;
static CUdeviceptr g_h_data = 0;
static CUdeviceptr g_h_combine = 0;

static CUfunction f_init = nullptr;
static CUfunction f_revert = nullptr;
static CUfunction f_ctr = nullptr;
static CUfunction f_ctr_if_ok = nullptr;
static CUfunction f_phase1 = nullptr;
static CUfunction f_combine = nullptr;
static CUfunction f_finalize_verify = nullptr;
static CUfunction f_single_verify = nullptr;
static CUfunction f_finalize_tag = nullptr;
static CUfunction f_single_tag = nullptr;
static CUfunction f_graph_condition = nullptr;

static int trace_enabled()
{
    const char* v = getenv("HOOK_CUBIN_DECRYPT_TRACE");
    return v && v[0] && v[0] != '0';
}
#define DTRACE(fmt, ...) do { if (trace_enabled()) { \
    fprintf(stderr, "[DRV-NOREG] " fmt "\n", ##__VA_ARGS__); fflush(stderr); \
} } while (0)

struct Guard {
    int previous;
    Guard() : previous(g_in_hook) { g_in_hook = 1; }
    ~Guard() { g_in_hook = previous; }
};

static CUresult launch(CUfunction f,
                       unsigned gx, unsigned gy, unsigned gz,
                       unsigned bx, unsigned by, unsigned bz,
                       unsigned shmem, CUstream stream, void** args)
{
    Guard guard;
    return cuLaunchKernel(f, gx, gy, gz, bx, by, bz,
                          shmem, stream, args, nullptr);
}

static int resolve(CUfunction* out, const char* name)
{
    CUresult rc = cuModuleGetFunction(out, g_module, name);
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "[DRV-NOREG] resolve '%s' failed rc=%d\n", name, (int)rc);
        return -1;
    }
    return 0;
}

extern "C" void hook_cuda_init(void)
{
    if (__atomic_load_n(&g_initialized, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&g_init_mutex);
    if (g_initialized) { pthread_mutex_unlock(&g_init_mutex); return; }

    CUcontext saved = nullptr, primary = nullptr;
    CUdevice dev = 0;
    cuCtxGetCurrent(&saved);
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&primary, dev) != CUDA_SUCCESS ||
        cuCtxSetCurrent(primary) != CUDA_SUCCESS) {
        fprintf(stderr, "[DRV-NOREG] primary context setup failed\n");
        abort();
    }

    void* aes_key_d = nullptr;
    if (cukex_derive_key(g_host_key, &aes_key_d) != 0 || !aes_key_d) {
        fprintf(stderr, "[DRV-NOREG] CUKEX failed\n");
        abort();
    }

    CUresult rc = CUDA_SUCCESS;
    {
        Guard guard;
        rc = cuModuleLoadData(&g_module, g_decrypt_cubin);
    }
    if (rc != CUDA_SUCCESS ||
        resolve(&f_init, "_Z15gpu_init_keymatPKhPjPhS2_") ||
        resolve(&f_revert, "_Z26kernel_deinstrument_revertPhPKjjm") ||
        resolve(&f_ctr, "_Z14kernel_ctr_xorPhmPKjPKhj") ||
        resolve(&f_ctr_if_ok, "_Z20kernel_ctr_xor_if_okPhmPKjPKhjS3_") ||
        resolve(&f_phase1, "_Z25kernel_ghash_phase1_chunkPKhmS0_Ph") ||
        resolve(&f_combine, "_Z26kernel_ghash_combine_layerPKhjjS0_Ph") ||
        resolve(&f_finalize_verify,
                "_Z26kernel_gcm_finalize_verifyPKhS0_S0_mPKjS0_S0_Ph") ||
        resolve(&f_single_verify,
                "_Z28kernel_gcm_singlewarp_verifyPKhmPKjS0_S0_Ph") ||
        resolve(&f_finalize_tag,
                "_Z23kernel_gcm_finalize_tagPKhS0_S0_mPKjS0_Ph") ||
        resolve(&f_single_tag,
                "_Z25kernel_gcm_singlewarp_tagPKhmPKjS0_Ph") ||
        resolve(&f_graph_condition, "hook_graph_condition_all_ok")) {
        fprintf(stderr, "[DRV-NOREG] module initialization failed rc=%d\n", (int)rc);
        abort();
    }

    if (cuMemAlloc(&g_rk, 44u * sizeof(uint32_t)) != CUDA_SUCCESS ||
        cuMemAlloc(&g_h_data, 64u * 16u) != CUDA_SUCCESS ||
        cuMemAlloc(&g_h_combine, MAX_LAYERS * 32u * 16u) != CUDA_SUCCESS) {
        fprintf(stderr, "[DRV-NOREG] key material allocation failed\n");
        abort();
    }

    CUdeviceptr aes = (CUdeviceptr)(uintptr_t)aes_key_d;
    void* init_args[] = { &aes, &g_rk, &g_h_data, &g_h_combine };
    rc = launch(f_init, 1,1,1, 1,1,1, 0, nullptr, init_args);
    if (rc == CUDA_SUCCESS) rc = cuCtxSynchronize();
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "[DRV-NOREG] gpu_init_keymat failed rc=%d\n", (int)rc);
        abort();
    }
    cuMemsetD8(aes, 0, 16);
    cuMemFree(aes);

    if (cuStreamCreate(&g_decrypt_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
        g_decrypt_stream = nullptr;
    g_init_ctx = primary;
    __atomic_store_n(&g_initialized, 1, __ATOMIC_RELEASE);
    fprintf(stderr,
            "[DRV-NOREG] ready module=%p cubin=%u ctx=%p stream=%p "
            "(no nvcc host registration)\n",
            (void*)g_module, g_decrypt_cubin_len, (void*)g_init_ctx,
            (void*)g_decrypt_stream);
    fflush(stderr);

    cuCtxSetCurrent(saved);
    cuDevicePrimaryCtxRelease(dev);
    pthread_mutex_unlock(&g_init_mutex);
}

extern "C" const uint8_t* hook_get_key(void) { return g_host_key; }
extern "C" const uint8_t* hook_get_nonce(void)
{
    static const uint8_t nonce[12] = {0,1,2,3,4,5,6,7,0,0,0,0};
    return nonce;
}
extern "C" void* hook_get_decrypt_stream(void) { return (void*)g_decrypt_stream; }
extern "C" void* hook_get_init_context(void) { return (void*)g_init_ctx; }
extern "C" void hook_gcm_set_force_singlewarp(int) {}

struct Pool {
    CUdeviceptr nonce = 0, tag = 0, patched = 0;
    CUevent events[POOL_SLOTS]{};
    uint32_t next = 0;
    int ready = 0;
};
static thread_local Pool pool;

static int ensure_pool()
{
    if (pool.ready) return 0;
    if (cuMemAlloc(&pool.nonce, POOL_SLOTS * 16u) != CUDA_SUCCESS ||
        cuMemAlloc(&pool.tag, POOL_SLOTS * 16u) != CUDA_SUCCESS ||
        cuMemAlloc(&pool.patched, POOL_SLOTS * PATCH_CAP * sizeof(uint32_t))
            != CUDA_SUCCESS) return -1;
    for (uint32_t i = 0; i < POOL_SLOTS; ++i) {
        if (cuEventCreate(&pool.events[i], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS)
            pool.events[i] = nullptr;
    }
    pool.ready = 1;
    return 0;
}

struct Layer { uint32_t in, pad, groups; };
static int plan(uint32_t n, Layer layers[MAX_LAYERS])
{
    int count = 0;
    while (n > 1 && count < MAX_LAYERS) {
        uint32_t groups = (n + 31u) / 32u;
        layers[count++] = { n, groups * 32u - n, groups };
        n = groups;
    }
    return count;
}

static int verify_ghash(CUdeviceptr data, uint64_t len, CUdeviceptr nonce,
                        CUdeviceptr tag, CUstream stream)
{
    if (len < SINGLE_WARP_THRESHOLD) {
        void* args[] = { &data, &len, &g_rk, &nonce, &tag, &tag };
        CUresult rc = launch(f_single_verify, 1,1,1, 32,1,1, 0, stream, args);
        DTRACE("single verify rc=%d len=%llu", (int)rc,
               (unsigned long long)len);
        return rc == CUDA_SUCCESS ? 0 : -1;
    }

    uint32_t chunks = (uint32_t)((len + CHUNK_BYTES - 1u) / CHUNK_BYTES);
    uint32_t full = (uint32_t)(len / CHUNK_BYTES);
    uint32_t rem = (uint32_t)(len % CHUNK_BYTES);
    uint32_t last_blocks = rem ? (rem + 15u) / 16u : 0;
    uint32_t combine_n = rem ? full : chunks;
    Layer layers[MAX_LAYERS];
    int nl = plan(combine_n, layers);
    if (combine_n > 1 && nl == 0) return -1;

    CUdeviceptr a = 0, b = 0;
    size_t bytes = (size_t)chunks * 16u;
    if (cuMemAllocAsync(&a, bytes, stream) != CUDA_SUCCESS ||
        cuMemAllocAsync(&b, bytes, stream) != CUDA_SUCCESS) return -1;
    void* p1[] = { &data, &len, &g_h_data, &a };
    CUresult rc = launch(f_phase1, chunks,1,1, 32,1,1, 0, stream, p1);
    CUdeviceptr in = a, out = b;
    for (int i = 0; rc == CUDA_SUCCESS && i < nl; ++i) {
        CUdeviceptr hp = g_h_combine + (size_t)i * 32u * 16u;
        void* ca[] = { &in, &layers[i].in, &layers[i].pad, &hp, &out };
        rc = launch(f_combine, layers[i].groups,1,1, 32,1,1, 0, stream, ca);
        CUdeviceptr tmp = in; in = out; out = tmp;
    }
    if (rc == CUDA_SUCCESS) {
        CUdeviceptr partial = rem ? a + (size_t)full * 16u : 0;
        CUdeviceptr hp_last = rem ? g_h_data + (size_t)(last_blocks - 1u) * 16u : 0;
        void* fa[] = {
            &in, &partial, &hp_last, &len, &g_rk, &nonce, &tag, &tag
        };
        rc = launch(f_finalize_verify, 1,1,1, 1,1,1, 0, stream, fa);
    }
    cuMemFreeAsync(a, stream);
    cuMemFreeAsync(b, stream);
    return rc == CUDA_SUCCESS ? 0 : -1;
}

static int make_ghash_tag(CUdeviceptr data, uint64_t len, CUdeviceptr nonce,
                          CUdeviceptr tag, CUstream stream)
{
    if (len < SINGLE_WARP_THRESHOLD) {
        void* args[] = { &data, &len, &g_rk, &nonce, &tag };
        CUresult rc = launch(f_single_tag, 1,1,1, 32,1,1, 0, stream, args);
        DTRACE("single tag rc=%d len=%llu", (int)rc,
               (unsigned long long)len);
        return rc == CUDA_SUCCESS ? 0 : -1;
    }

    uint32_t chunks = (uint32_t)((len + CHUNK_BYTES - 1u) / CHUNK_BYTES);
    uint32_t full = (uint32_t)(len / CHUNK_BYTES);
    uint32_t rem = (uint32_t)(len % CHUNK_BYTES);
    uint32_t last_blocks = rem ? (rem + 15u) / 16u : 0;
    uint32_t combine_n = rem ? full : chunks;
    Layer layers[MAX_LAYERS];
    int nl = plan(combine_n, layers);
    if (combine_n > 1 && nl == 0) return -1;

    CUdeviceptr a = 0, b = 0;
    size_t bytes = (size_t)chunks * 16u;
    if (cuMemAllocAsync(&a, bytes, stream) != CUDA_SUCCESS ||
        cuMemAllocAsync(&b, bytes, stream) != CUDA_SUCCESS) return -1;
    void* p1[] = { &data, &len, &g_h_data, &a };
    CUresult rc = launch(f_phase1, chunks,1,1, 32,1,1, 0, stream, p1);
    CUdeviceptr in = a, out = b;
    for (int i = 0; rc == CUDA_SUCCESS && i < nl; ++i) {
        CUdeviceptr hp = g_h_combine + (size_t)i * 32u * 16u;
        void* ca[] = { &in, &layers[i].in, &layers[i].pad, &hp, &out };
        rc = launch(f_combine, layers[i].groups,1,1, 32,1,1, 0, stream, ca);
        CUdeviceptr tmp = in; in = out; out = tmp;
    }
    if (rc == CUDA_SUCCESS) {
        CUdeviceptr partial = rem ? a + (size_t)full * 16u : 0;
        CUdeviceptr hp_last = rem ? g_h_data + (size_t)(last_blocks - 1u) * 16u : 0;
        void* fa[] = { &in, &partial, &hp_last, &len, &g_rk, &nonce, &tag };
        rc = launch(f_finalize_tag, 1,1,1, 1,1,1, 0, stream, fa);
    }
    cuMemFreeAsync(a, stream);
    cuMemFreeAsync(b, stream);
    return rc == CUDA_SUCCESS ? 0 : -1;
}

extern "C" int hook_gpu_gcm_decrypt_stream(
    void* d_ptr, uint64_t len, const uint8_t* h_nonce,
    const uint8_t* h_tag, uint8_t* host_ok, void* stream,
    const uint32_t* offsets, uint32_t n_offsets)
{
    if (!len) { if (host_ok) *host_ok = 1; return 0; }
    hook_cuda_init();
    if (!g_initialized || ensure_pool()) return -10;
    CUstream s = (CUstream)stream;
    uint32_t idx = pool.next++ % POOL_SLOTS;
    CUdeviceptr nonce = pool.nonce + idx * 16u;
    CUdeviceptr tag = pool.tag + idx * 16u;
    CUdeviceptr patched = pool.patched + idx * PATCH_CAP * sizeof(uint32_t);
    if (pool.events[idx]) cuStreamWaitEvent(s, pool.events[idx], 0);
    if (cuMemcpyHtoDAsync(nonce, h_nonce, 12, s) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(tag, h_tag, 16, s) != CUDA_SUCCESS) return -3;

    CUdeviceptr data = (CUdeviceptr)(uintptr_t)d_ptr;
    if (n_offsets && offsets) {
        if (n_offsets > PATCH_CAP) return -5;
        if (cuMemcpyHtoDAsync(patched, offsets,
                              n_offsets * sizeof(uint32_t), s) != CUDA_SUCCESS)
            return -3;
        void* ra[] = { &data, &patched, &n_offsets, &len };
        if (launch(f_revert, (n_offsets + 63u) / 64u,1,1, 64,1,1,
                   0, s, ra) != CUDA_SUCCESS) return -1;
    }
    if (verify_ghash(data, len, nonce, tag, s)) return -1;
    uint64_t blocks64 = (len + 15u) / 16u;
    unsigned blocks = (unsigned)((blocks64 + 255u) / 256u);
    uint32_t ctr_start = 2;
    void* ca[] = { &data, &len, &g_rk, &nonce, &ctr_start, &tag };
    if (launch(f_ctr_if_ok, blocks,1,1, 256,1,1, 0, s, ca) != CUDA_SUCCESS)
        return -1;
    if (pool.events[idx]) cuEventRecord(pool.events[idx], s);
    if (host_ok && cuMemcpyDtoHAsync(host_ok, tag, 1, s) != CUDA_SUCCESS) return -4;
    return 0;
}

extern "C" int hook_gpu_gcm_encrypt_stream(
    void* d_ptr, uint64_t len, const uint8_t* h_nonce,
    uint8_t* host_tag, void* stream)
{
    if (!len) { if (host_tag) memset(host_tag, 0, 16); return 0; }
    hook_cuda_init();
    if (!g_initialized || ensure_pool()) return -10;
    CUstream s = (CUstream)stream;
    uint32_t idx = pool.next++ % POOL_SLOTS;
    CUdeviceptr nonce = pool.nonce + idx * 16u;
    CUdeviceptr tag = pool.tag + idx * 16u;
    if (pool.events[idx]) cuStreamWaitEvent(s, pool.events[idx], 0);
    if (cuMemcpyHtoDAsync(nonce, h_nonce, 12, s) != CUDA_SUCCESS) return -3;

    CUdeviceptr data = (CUdeviceptr)(uintptr_t)d_ptr;
    uint64_t blocks64 = (len + 15u) / 16u;
    unsigned blocks = (unsigned)((blocks64 + 255u) / 256u);
    uint32_t ctr_start = 2;
    void* ca[] = { &data, &len, &g_rk, &nonce, &ctr_start };
    if (launch(f_ctr, blocks,1,1, 256,1,1, 0, s, ca) != CUDA_SUCCESS) return -1;
    if (make_ghash_tag(data, len, nonce, tag, s)) return -1;
    if (host_tag && cuMemcpyDtoHAsync(host_tag, tag, 16, s) != CUDA_SUCCESS)
        return -4;
    if (pool.events[idx]) cuEventRecord(pool.events[idx], s);
    return 0;
}
extern "C" int hook_gpu_decrypt_stream(void* p, uint64_t n,
                                         const uint8_t* nonce,
                                         const uint8_t* tag, void* s)
{
    return hook_gpu_gcm_decrypt_stream(p, n, nonce, tag, nullptr, s, nullptr, 0);
}
extern "C" int hook_gpu_encrypt_stream(void* p, uint64_t n,
                                         const uint8_t* nonce,
                                         uint8_t* tag, void* s)
{
    return hook_gpu_gcm_encrypt_stream(p, n, nonce, tag, s);
}
extern "C" int hook_gpu_decrypt(void* p, uint64_t n,
                                  const uint8_t* nonce, const uint8_t* tag)
{
    return hook_gpu_decrypt_stream(p, n, nonce, tag, nullptr);
}
extern "C" int hook_gpu_encrypt(void* p, uint64_t n,
                                  const uint8_t* nonce, uint8_t* tag)
{
    int rc = hook_gpu_encrypt_stream(p, n, nonce, tag, nullptr);
    if (!rc && cuCtxSynchronize() != CUDA_SUCCESS) return -1;
    return rc;
}

static CUresult graph_add_kernel_node(
    CUgraphNode* out, CUgraph graph, const CUgraphNode* dependencies,
    size_t dependency_count, CUfunction function,
    unsigned gx, unsigned bx, void** arguments)
{
    CUDA_KERNEL_NODE_PARAMS params{};
    params.func = function;
    params.gridDimX = gx;
    params.gridDimY = 1;
    params.gridDimZ = 1;
    params.blockDimX = bx;
    params.blockDimY = 1;
    params.blockDimZ = 1;
    params.kernelParams = arguments;
    Guard guard;
    return cuGraphAddKernelNode(out, graph, dependencies, dependency_count,
                                &params);
}

static CUresult graph_add_copy_1d(
    CUgraphNode* out, CUgraph graph, const CUgraphNode* dependencies,
    size_t dependency_count, CUdeviceptr destination, CUdeviceptr source,
    size_t bytes)
{
    CUDA_MEMCPY3D params{};
    params.srcMemoryType = CU_MEMORYTYPE_HOST;
    params.srcHost = (const void*)(uintptr_t)source;
    params.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    params.dstDevice = destination;
    params.WidthInBytes = bytes;
    params.Height = 1;
    params.Depth = 1;
    Guard guard;
    return cuGraphAddMemcpyNode(out, graph, dependencies, dependency_count,
                               &params, g_init_ctx);
}

extern "C" int hook_graph_crypto_resource_init(
    hook_graph_crypto_resource_t* resource, uint64_t bytes)
{
    if (!resource || !bytes) return CUDA_ERROR_INVALID_VALUE;
    memset(resource, 0, sizeof(*resource));
    hook_cuda_init();
    if (!g_initialized) return CUDA_ERROR_NOT_INITIALIZED;
    uint64_t chunks64 = (bytes + CHUNK_BYTES - 1u) / CHUNK_BYTES;
    if (chunks64 > UINT32_MAX) return CUDA_ERROR_NOT_SUPPORTED;
    size_t scratch = bytes < SINGLE_WARP_THRESHOLD
                   ? 0 : (size_t)chunks64 * 16u;
    size_t metadata = 64u;
    if (scratch > (SIZE_MAX - metadata) / 2u)
        return CUDA_ERROR_OUT_OF_MEMORY;
    size_t total = metadata + 2u * scratch;
    CUdeviceptr allocation = 0;
    {
        Guard guard;
        CUresult rc = cuMemAlloc(&allocation, total);
        if (rc != CUDA_SUCCESS) return rc;
    }
    resource->allocation = (uint64_t)allocation;
    resource->allocation_bytes = total;
    resource->nonce_in = resource->allocation;
    resource->tag_in = resource->allocation + 16u;
    resource->nonce_out = resource->allocation + 32u;
    resource->tag_out = resource->allocation + 48u;
    resource->scratch_a = resource->allocation + metadata;
    resource->scratch_b = resource->scratch_a + scratch;
    resource->scratch_bytes = scratch;
    return CUDA_SUCCESS;
}

extern "C" void hook_graph_crypto_resource_destroy(
    hook_graph_crypto_resource_t* resource)
{
    if (!resource || !resource->allocation) return;
    Guard guard;
    (void)cuMemFree((CUdeviceptr)resource->allocation);
    memset(resource, 0, sizeof(*resource));
}

extern "C" bool hook_cpu_aes_gcm_encrypt_to(
    const uint8_t*, uint8_t*, uint64_t, const uint8_t*, const uint8_t*,
    uint8_t[16]);
extern "C" int hook_cpu_aes_gcm_decrypt(
    uint8_t*, uint64_t, const uint8_t*, const uint8_t*, const uint8_t[16]);
extern "C" void hook_derive_nonce(uint8_t[12], const uint8_t[8]);

struct NativeShadow {
    uint64_t base = 0;
    uint64_t host_base = 0;
    size_t bytes = 0;
    CUdeviceptr device = 0;
    void* host_allocation = nullptr;
    uint8_t* cipher_in = nullptr;
    uint8_t* cipher_out = nullptr;
    uint8_t* nonce_in = nullptr;
    uint8_t* tag_in = nullptr;
    uint8_t* nonce_out = nullptr;
    uint8_t* tag_out = nullptr;
    uint8_t* ready = nullptr;
    hook_graph_crypto_resource_t crypto{};
};

struct NativeGraphPlan {
    CUcontext context = nullptr;
    CUgraph top = nullptr;
    CUgraph clone = nullptr;
    CUdeviceptr device_ok = 0;
    std::vector<NativeShadow> shadows;
    std::atomic<int> in_flight{0};
    std::atomic<int> completed{0};
    std::atomic<int> auth_result{0};
    CUstream last_stream = nullptr;
    int last_per_thread = 0;
    uint8_t key[16]{};
};

static std::atomic<int> g_graph_input_tamper_used{0};
static std::atomic<int> g_graph_output_tamper_used{0};

static bool native_test_once(const char* name, std::atomic<int>& used)
{
    const char* value = getenv(name);
    if (!value || value[0] != '1') return false;
    int expected = 0;
    return used.compare_exchange_strong(expected, 1,
                                        std::memory_order_acq_rel);
}

static const uint8_t GRAPH_IN_PREFIX[8] = {
    'G','R','A','P','H','I','N','0'
};
static const uint8_t GRAPH_OUT_PREFIX[8] = {
    'G','R','A','P','H','O','U','T'
};

static void CUDA_CB native_graph_pre(void* opaque)
{
    NativeGraphPlan* plan = (NativeGraphPlan*)opaque;
    if (!plan) return;
    int ok = 1;
    plan->completed.store(0, std::memory_order_release);
    plan->auth_result.store(0, std::memory_order_release);
    for (NativeShadow& shadow : plan->shadows) {
        *shadow.ready = 0;
        hook_derive_nonce(shadow.nonce_in, GRAPH_IN_PREFIX);
        hook_derive_nonce(shadow.nonce_out, GRAPH_OUT_PREFIX);
        if (!hook_cpu_aes_gcm_encrypt_to(
                (const uint8_t*)(uintptr_t)shadow.host_base,
                shadow.cipher_in, shadow.bytes, plan->key,
                shadow.nonce_in, shadow.tag_in)) {
            memset(shadow.cipher_in, 0, shadow.bytes);
            memset(shadow.tag_in, 0xa5, 16);
            ok = 0;
        }
    }
    if (!plan->shadows.empty() && native_test_once(
            "HOOK_TEST_GRAPH_UVA_INPUT_TAG_MISMATCH_ONCE",
            g_graph_input_tamper_used))
        plan->shadows[0].tag_in[0] ^= 0x80u;
    if (!ok) plan->auth_result.store(-1, std::memory_order_release);
}

static void CUDA_CB native_graph_post(void* opaque)
{
    NativeGraphPlan* plan = (NativeGraphPlan*)opaque;
    if (!plan) return;
    int ok = plan->auth_result.load(std::memory_order_acquire) >= 0;
    if (!plan->shadows.empty() && native_test_once(
            "HOOK_TEST_GRAPH_UVA_OUTPUT_TAG_MISMATCH_ONCE",
            g_graph_output_tamper_used))
        plan->shadows[0].tag_out[0] ^= 0x80u;
    for (NativeShadow& shadow : plan->shadows) {
        int authenticated = *shadow.ready == 1u &&
            hook_cpu_aes_gcm_decrypt(
                shadow.cipher_out, shadow.bytes, plan->key,
                shadow.nonce_out, shadow.tag_out) == 1;
        if (authenticated) {
            memcpy((void*)(uintptr_t)shadow.host_base,
                   shadow.cipher_out, shadow.bytes);
        } else {
            ok = 0;
        }
        memset(shadow.cipher_out, 0, shadow.bytes);
        *shadow.ready = 0;
    }
    plan->auth_result.store(ok ? 1 : -1, std::memory_order_release);
    plan->completed.store(1, std::memory_order_release);
    plan->in_flight.store(0, std::memory_order_release);
}

static CUresult native_add_copy(
    CUgraphNode* out, CUgraph graph, const CUgraphNode* dependencies,
    size_t dependency_count, int direction, void* host,
    CUdeviceptr device, size_t bytes)
{
    CUDA_MEMCPY3D params{};
    if (direction == 1) {
        params.srcMemoryType = CU_MEMORYTYPE_HOST;
        params.srcHost = host;
        params.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        params.dstDevice = device;
    } else {
        params.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        params.srcDevice = device;
        params.dstMemoryType = CU_MEMORYTYPE_HOST;
        params.dstHost = host;
    }
    params.WidthInBytes = bytes;
    params.Height = 1;
    params.Depth = 1;
    Guard guard;
    return cuGraphAddMemcpyNode(out, graph, dependencies, dependency_count,
                               &params, g_init_ctx);
}

static void native_plan_free(NativeGraphPlan* plan)
{
    if (!plan) return;
    Guard guard;
    if (plan->top) (void)cuGraphDestroy(plan->top);
    if (plan->clone) (void)cuGraphDestroy(plan->clone);
    if (plan->device_ok) (void)cuMemFree(plan->device_ok);
    for (NativeShadow& shadow : plan->shadows) {
        hook_graph_crypto_resource_destroy(&shadow.crypto);
        if (shadow.device) (void)cuMemFree(shadow.device);
        if (shadow.host_allocation)
            (void)cuMemFreeHost(shadow.host_allocation);
    }
    delete plan;
}

extern "C" int hook_graph_native_prepare_mapped(
    void* original_graph_value, void* context_value,
    const hook_graph_native_arg_t* arguments, size_t argument_count,
    void** transformed_graph, void** native_plan)
{
    if (transformed_graph) *transformed_graph = nullptr;
    if (native_plan) *native_plan = nullptr;
    if (!original_graph_value || !context_value || !arguments ||
        !argument_count || !transformed_graph || !native_plan)
        return CUDA_ERROR_INVALID_VALUE;
    hook_cuda_init();
    if (!g_initialized || (CUcontext)context_value != g_init_ctx)
        return CUDA_ERROR_NOT_SUPPORTED;

    NativeGraphPlan* plan = new (std::nothrow) NativeGraphPlan();
    if (!plan) return CUDA_ERROR_OUT_OF_MEMORY;
    plan->context = (CUcontext)context_value;
    memcpy(plan->key, hook_get_key(), 16);

    CUresult rc = CUDA_SUCCESS;
    {
        Guard guard;
        rc = cuGraphClone(&plan->clone, (CUgraph)original_graph_value);
    }
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }

    for (size_t i = 0; i < argument_count; ++i) {
        const hook_graph_native_arg_t& arg = arguments[i];
        size_t shadow_index = plan->shadows.size();
        for (size_t j = 0; j < plan->shadows.size(); ++j) {
            if (plan->shadows[j].base == arg.allocation_base) {
                shadow_index = j;
                break;
            }
        }
        if (shadow_index == plan->shadows.size()) {
            NativeShadow shadow;
            shadow.base = arg.allocation_base;
            shadow.host_base = arg.host_base;
            shadow.bytes = arg.allocation_size;
            if (!shadow.host_base || !shadow.bytes ||
                shadow.bytes > (SIZE_MAX - 128u) / 2u) {
                native_plan_free(plan);
                return CUDA_ERROR_INVALID_VALUE;
            }
            size_t host_bytes = 2u * shadow.bytes + 128u;
            {
                Guard guard;
                rc = cuMemHostAlloc(&shadow.host_allocation, host_bytes,
                                    CU_MEMHOSTALLOC_PORTABLE);
                if (rc == CUDA_SUCCESS)
                    rc = cuMemAlloc(&shadow.device, shadow.bytes);
            }
            if (rc != CUDA_SUCCESS ||
                hook_graph_crypto_resource_init(&shadow.crypto,
                                                shadow.bytes) != CUDA_SUCCESS) {
                if (shadow.device) { Guard guard; (void)cuMemFree(shadow.device); }
                if (shadow.host_allocation) { Guard guard; (void)cuMemFreeHost(shadow.host_allocation); }
                native_plan_free(plan);
                return rc != CUDA_SUCCESS ? rc : CUDA_ERROR_OUT_OF_MEMORY;
            }
            uint8_t* host = (uint8_t*)shadow.host_allocation;
            shadow.cipher_in = host;
            shadow.cipher_out = host + shadow.bytes;
            uint8_t* meta = host + 2u * shadow.bytes;
            shadow.nonce_in = meta;
            shadow.tag_in = meta + 16;
            shadow.nonce_out = meta + 32;
            shadow.tag_out = meta + 48;
            shadow.ready = meta + 64;
            memset(meta, 0, 128);
            plan->shadows.push_back(shadow);
        }
    }
    {
        Guard guard;
        rc = cuMemAlloc(&plan->device_ok, plan->shadows.size());
        if (rc == CUDA_SUCCESS) rc = cuGraphCreate(&plan->top, 0);
    }
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }

    // Replace all pointer arguments in the private clone while restoring the
    // application's argument storage immediately after each SetParams call.
    std::vector<CUgraphNode> handled;
    for (size_t i = 0; i < argument_count; ++i) {
        CUgraphNode original = (CUgraphNode)arguments[i].original_node;
        bool seen = false;
        for (CUgraphNode n : handled) if (n == original) seen = true;
        if (seen) continue;
        CUgraphNode clone_node = nullptr;
        CUDA_KERNEL_NODE_PARAMS params{};
        {
            Guard guard;
            rc = cuGraphNodeFindInClone(&clone_node, original, plan->clone);
            if (rc == CUDA_SUCCESS)
                rc = cuGraphKernelNodeGetParams(clone_node, &params);
        }
        if (rc != CUDA_SUCCESS || !params.kernelParams) {
            native_plan_free(plan);
            return rc != CUDA_SUCCESS ? rc : CUDA_ERROR_NOT_SUPPORTED;
        }
        struct Saved { void** slot; void* value; };
        std::vector<Saved> saved;
        for (size_t k = 0; k < argument_count; ++k) {
            if ((CUgraphNode)arguments[k].original_node != original) continue;
            NativeShadow* shadow = nullptr;
            for (NativeShadow& s : plan->shadows)
                if (s.base == arguments[k].allocation_base) shadow = &s;
            if (!shadow || arguments[k].candidate < shadow->base ||
                arguments[k].candidate - shadow->base >= shadow->bytes) {
                native_plan_free(plan);
                return CUDA_ERROR_INVALID_VALUE;
            }
            void** slot = (void**)params.kernelParams[arguments[k].arg_index];
            if (!slot) continue;
            saved.push_back({slot, *slot});
            *slot = (void*)(uintptr_t)(
                (uint64_t)shadow->device +
                (arguments[k].candidate - shadow->base));
        }
        {
            Guard guard;
            rc = cuGraphKernelNodeSetParams(clone_node, &params);
        }
        for (const Saved& item : saved) *item.slot = item.value;
        if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
        handled.push_back(original);
    }

    CUDA_HOST_NODE_PARAMS host_params{};
    host_params.fn = native_graph_pre;
    host_params.userData = plan;
    CUgraphNode pre = nullptr;
    {
        Guard guard;
        rc = cuGraphAddHostNode(&pre, plan->top, nullptr, 0, &host_params);
    }
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }

    std::vector<CUgraphNode> decrypt_tails;
    for (size_t i = 0; i < plan->shadows.size(); ++i) {
        NativeShadow& shadow = plan->shadows[i];
        CUgraphNode data_copy = nullptr;
        rc = native_add_copy(&data_copy, plan->top, &pre, 1, 1,
                             shadow.cipher_in, shadow.device, shadow.bytes);
        if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
        void* tail = nullptr;
        rc = (CUresult)hook_graph_crypto_add_decrypt(
            plan->top, pre, data_copy, &shadow.crypto,
            (uint64_t)shadow.device, shadow.bytes,
            shadow.nonce_in, shadow.tag_in,
            (uint64_t)plan->device_ok + i, &tail);
        if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
        decrypt_tails.push_back((CUgraphNode)tail);
    }

    CUgraphConditionalHandle conditional = 0;
    {
        Guard guard;
        rc = cuGraphConditionalHandleCreate(
            &conditional, plan->top, plan->context, 0,
            CU_GRAPH_COND_ASSIGN_DEFAULT);
    }
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
    void* gate = nullptr;
    rc = (CUresult)hook_graph_crypto_add_condition_gate(
        plan->top, (void* const*)decrypt_tails.data(), decrypt_tails.size(),
        (uint64_t)plan->device_ok, (uint32_t)plan->shadows.size(),
        (uint64_t)conditional, &gate);
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }

    CUgraphNodeParams conditional_params{};
    conditional_params.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    conditional_params.conditional.handle = conditional;
    conditional_params.conditional.type = CU_GRAPH_COND_TYPE_IF;
    conditional_params.conditional.size = 1;
    conditional_params.conditional.ctx = plan->context;
    CUgraphNode conditional_node = nullptr;
    CUgraphNode gate_node = (CUgraphNode)gate;
    {
        Guard guard;
        rc = cuGraphAddNode(&conditional_node, plan->top, &gate_node,
                            1, &conditional_params);
    }
    if (rc != CUDA_SUCCESS || !conditional_params.conditional.phGraph_out) {
        native_plan_free(plan);
        return rc != CUDA_SUCCESS ? rc : CUDA_ERROR_NOT_SUPPORTED;
    }
    CUgraph body = conditional_params.conditional.phGraph_out[0];
    CUgraphNode app = nullptr;
    {
        Guard guard;
        rc = cuGraphAddChildGraphNode(&app, body, nullptr, 0, plan->clone);
    }
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }

    for (size_t i = 0; i < plan->shadows.size(); ++i) {
        NativeShadow& shadow = plan->shadows[i];
        void* encrypt_tail = nullptr;
        rc = (CUresult)hook_graph_crypto_add_encrypt(
            body, app, &shadow.crypto, (uint64_t)shadow.device,
            shadow.bytes, shadow.nonce_out, &encrypt_tail);
        if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
        CUgraphNode tail = (CUgraphNode)encrypt_tail;
        CUgraphNode cipher_copy = nullptr, tag_copy = nullptr, ready_copy = nullptr;
        rc = native_add_copy(&cipher_copy, body, &tail, 1, 2,
                             shadow.cipher_out, shadow.device, shadow.bytes);
        if (rc == CUDA_SUCCESS)
            rc = native_add_copy(&tag_copy, body, &tail, 1, 2,
                                 shadow.tag_out,
                                 (CUdeviceptr)shadow.crypto.tag_out, 16);
        if (rc == CUDA_SUCCESS)
            rc = native_add_copy(&ready_copy, body, &tail, 1, 2,
                                 shadow.ready, plan->device_ok + i, 1);
        if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
    }

    CUDA_HOST_NODE_PARAMS post_params{};
    post_params.fn = native_graph_post;
    post_params.userData = plan;
    CUgraphNode post = nullptr;
    {
        Guard guard;
        rc = cuGraphAddHostNode(&post, plan->top, &conditional_node, 1,
                                &post_params);
    }
    if (rc != CUDA_SUCCESS) { native_plan_free(plan); return rc; }
    *transformed_graph = plan->top;
    *native_plan = plan;
    return CUDA_SUCCESS;
}

extern "C" void hook_graph_native_destroy(void* native_plan)
{
    native_plan_free((NativeGraphPlan*)native_plan);
}

extern "C" int hook_graph_native_before_launch(
    void* native_plan, void* stream, int per_thread)
{
    NativeGraphPlan* plan = (NativeGraphPlan*)native_plan;
    if (!plan) return CUDA_SUCCESS;
    if (plan->auth_result.load(std::memory_order_acquire) < 0)
        return CUDA_ERROR_UNKNOWN;
    int expected = 0;
    if (!plan->in_flight.compare_exchange_strong(
            expected, 1, std::memory_order_acq_rel))
        return CUDA_ERROR_NOT_READY;
    plan->last_stream = (CUstream)stream;
    plan->last_per_thread = per_thread;
    return CUDA_SUCCESS;
}

extern "C" void hook_graph_native_after_launch(
    void* native_plan, int launch_result)
{
    NativeGraphPlan* plan = (NativeGraphPlan*)native_plan;
    if (plan && launch_result != CUDA_SUCCESS)
        plan->in_flight.store(0, std::memory_order_release);
}

extern "C" int hook_graph_native_complete_stream(
    void* native_plan, void* stream, int per_thread)
{
    NativeGraphPlan* plan = (NativeGraphPlan*)native_plan;
    if (!plan || plan->last_stream != (CUstream)stream ||
        plan->last_per_thread != per_thread ||
        !plan->completed.load(std::memory_order_acquire))
        return CUDA_SUCCESS;
    int result = plan->auth_result.exchange(0, std::memory_order_acq_rel);
    plan->completed.store(0, std::memory_order_release);
    return result < 0 ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}

extern "C" int hook_graph_native_is_in_flight(void* native_plan)
{
    NativeGraphPlan* plan = (NativeGraphPlan*)native_plan;
    return plan && plan->in_flight.load(std::memory_order_acquire) != 0;
}

static CUresult graph_add_verify(
    CUgraph graph, const CUgraphNode* dependencies, size_t dependency_count,
    hook_graph_crypto_resource_t* resource, CUdeviceptr data, uint64_t len,
    CUdeviceptr ok, CUgraphNode* tail)
{
    CUdeviceptr nonce = (CUdeviceptr)resource->nonce_in;
    CUdeviceptr tag = (CUdeviceptr)resource->tag_in;
    if (len < SINGLE_WARP_THRESHOLD) {
        void* args[] = { &data, &len, &g_rk, &nonce, &tag, &ok };
        return graph_add_kernel_node(tail, graph, dependencies,
                                     dependency_count, f_single_verify,
                                     1, 32, args);
    }

    uint32_t chunks = (uint32_t)((len + CHUNK_BYTES - 1u) / CHUNK_BYTES);
    uint32_t full = (uint32_t)(len / CHUNK_BYTES);
    uint32_t rem = (uint32_t)(len % CHUNK_BYTES);
    uint32_t last_blocks = rem ? (rem + 15u) / 16u : 0;
    uint32_t combine_n = rem ? full : chunks;
    Layer layers[MAX_LAYERS];
    int layer_count = plan(combine_n, layers);
    if (combine_n > 1 && layer_count == 0) return CUDA_ERROR_NOT_SUPPORTED;

    CUdeviceptr a = (CUdeviceptr)resource->scratch_a;
    CUdeviceptr b = (CUdeviceptr)resource->scratch_b;
    void* phase_args[] = { &data, &len, &g_h_data, &a };
    CUgraphNode previous = nullptr;
    CUresult rc = graph_add_kernel_node(
        &previous, graph, dependencies, dependency_count, f_phase1,
        chunks, 32, phase_args);
    CUdeviceptr in = a, out = b;
    for (int i = 0; rc == CUDA_SUCCESS && i < layer_count; ++i) {
        CUdeviceptr hp = g_h_combine + (size_t)i * 32u * 16u;
        void* combine_args[] = {
            &in, &layers[i].in, &layers[i].pad, &hp, &out
        };
        CUgraphNode next = nullptr;
        rc = graph_add_kernel_node(&next, graph, &previous, 1, f_combine,
                                   layers[i].groups, 32, combine_args);
        previous = next;
        CUdeviceptr swap = in; in = out; out = swap;
    }
    if (rc != CUDA_SUCCESS) return rc;
    CUdeviceptr partial = rem ? a + (size_t)full * 16u : 0;
    CUdeviceptr hp_last = rem
        ? g_h_data + (size_t)(last_blocks - 1u) * 16u : 0;
    void* final_args[] = {
        &in, &partial, &hp_last, &len, &g_rk, &nonce, &tag, &ok
    };
    return graph_add_kernel_node(tail, graph, &previous, 1,
                                 f_finalize_verify, 1, 1, final_args);
}

extern "C" int hook_graph_crypto_add_decrypt(
    void* graph_value, void* pre_host_node_value,
    void* ciphertext_copy_node_value,
    hook_graph_crypto_resource_t* resource, uint64_t data_value,
    uint64_t bytes, const void* host_nonce, const void* host_tag,
    uint64_t device_ok_value, void** tail_node)
{
    if (!graph_value || !pre_host_node_value || !ciphertext_copy_node_value ||
        !resource || !data_value || !bytes || !host_nonce || !host_tag ||
        !device_ok_value || !tail_node)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph = (CUgraph)graph_value;
    CUgraphNode pre = (CUgraphNode)pre_host_node_value;
    CUgraphNode data_copy = (CUgraphNode)ciphertext_copy_node_value;
    CUgraphNode nonce_copy = nullptr, tag_copy = nullptr;
    CUresult rc = graph_add_copy_1d(
        &nonce_copy, graph, &pre, 1, (CUdeviceptr)resource->nonce_in,
        (CUdeviceptr)(uintptr_t)host_nonce, 12);
    if (rc == CUDA_SUCCESS)
        rc = graph_add_copy_1d(
            &tag_copy, graph, &pre, 1, (CUdeviceptr)resource->tag_in,
            (CUdeviceptr)(uintptr_t)host_tag, 16);
    if (rc != CUDA_SUCCESS) return rc;
    CUgraphNode dependencies[] = { data_copy, nonce_copy, tag_copy };
    CUgraphNode verified = nullptr;
    CUdeviceptr data = (CUdeviceptr)data_value;
    CUdeviceptr ok = (CUdeviceptr)device_ok_value;
    rc = graph_add_verify(graph, dependencies, 3, resource, data, bytes,
                          ok, &verified);
    if (rc != CUDA_SUCCESS) return rc;
    uint32_t ctr_start = 2;
    uint64_t blocks64 = (bytes + 15u) / 16u;
    if (blocks64 > (uint64_t)UINT32_MAX * 256u)
        return CUDA_ERROR_NOT_SUPPORTED;
    unsigned blocks = (unsigned)((blocks64 + 255u) / 256u);
    CUdeviceptr nonce = (CUdeviceptr)resource->nonce_in;
    void* ctr_args[] = { &data, &bytes, &g_rk, &nonce, &ctr_start, &ok };
    CUgraphNode ctr = nullptr;
    rc = graph_add_kernel_node(&ctr, graph, &verified, 1, f_ctr_if_ok,
                               blocks, 256, ctr_args);
    *tail_node = (void*)ctr;
    return rc;
}

static CUresult graph_add_tag(
    CUgraph graph, CUgraphNode dependency,
    hook_graph_crypto_resource_t* resource, CUdeviceptr data,
    uint64_t len, CUgraphNode* tail)
{
    CUdeviceptr nonce = (CUdeviceptr)resource->nonce_out;
    CUdeviceptr tag = (CUdeviceptr)resource->tag_out;
    if (len < SINGLE_WARP_THRESHOLD) {
        void* args[] = { &data, &len, &g_rk, &nonce, &tag };
        return graph_add_kernel_node(tail, graph, &dependency, 1,
                                     f_single_tag, 1, 32, args);
    }
    uint32_t chunks = (uint32_t)((len + CHUNK_BYTES - 1u) / CHUNK_BYTES);
    uint32_t full = (uint32_t)(len / CHUNK_BYTES);
    uint32_t rem = (uint32_t)(len % CHUNK_BYTES);
    uint32_t last_blocks = rem ? (rem + 15u) / 16u : 0;
    uint32_t combine_n = rem ? full : chunks;
    Layer layers[MAX_LAYERS];
    int layer_count = plan(combine_n, layers);
    if (combine_n > 1 && layer_count == 0) return CUDA_ERROR_NOT_SUPPORTED;
    CUdeviceptr a = (CUdeviceptr)resource->scratch_a;
    CUdeviceptr b = (CUdeviceptr)resource->scratch_b;
    void* phase_args[] = { &data, &len, &g_h_data, &a };
    CUgraphNode previous = nullptr;
    CUresult rc = graph_add_kernel_node(&previous, graph, &dependency, 1,
                                        f_phase1, chunks, 32, phase_args);
    CUdeviceptr in = a, out = b;
    for (int i = 0; rc == CUDA_SUCCESS && i < layer_count; ++i) {
        CUdeviceptr hp = g_h_combine + (size_t)i * 32u * 16u;
        void* combine_args[] = {
            &in, &layers[i].in, &layers[i].pad, &hp, &out
        };
        CUgraphNode next = nullptr;
        rc = graph_add_kernel_node(&next, graph, &previous, 1, f_combine,
                                   layers[i].groups, 32, combine_args);
        previous = next;
        CUdeviceptr swap = in; in = out; out = swap;
    }
    if (rc != CUDA_SUCCESS) return rc;
    CUdeviceptr partial = rem ? a + (size_t)full * 16u : 0;
    CUdeviceptr hp_last = rem
        ? g_h_data + (size_t)(last_blocks - 1u) * 16u : 0;
    void* final_args[] = {
        &in, &partial, &hp_last, &len, &g_rk, &nonce, &tag
    };
    return graph_add_kernel_node(tail, graph, &previous, 1,
                                 f_finalize_tag, 1, 1, final_args);
}

extern "C" int hook_graph_crypto_add_encrypt(
    void* graph_value, void* dependency_value,
    hook_graph_crypto_resource_t* resource, uint64_t data_value,
    uint64_t bytes, const void* host_nonce, void** tail_node)
{
    if (!graph_value || !dependency_value || !resource || !data_value ||
        !bytes || !host_nonce || !tail_node)
        return CUDA_ERROR_INVALID_VALUE;
    CUgraph graph = (CUgraph)graph_value;
    CUgraphNode dependency = (CUgraphNode)dependency_value;
    CUgraphNode nonce_copy = nullptr;
    CUresult rc = graph_add_copy_1d(
        &nonce_copy, graph, nullptr, 0,
        (CUdeviceptr)resource->nonce_out,
        (CUdeviceptr)(uintptr_t)host_nonce, 12);
    if (rc != CUDA_SUCCESS) return rc;
    CUdeviceptr data = (CUdeviceptr)data_value;
    CUdeviceptr nonce = (CUdeviceptr)resource->nonce_out;
    uint32_t ctr_start = 2;
    uint64_t blocks64 = (bytes + 15u) / 16u;
    if (blocks64 > (uint64_t)UINT32_MAX * 256u)
        return CUDA_ERROR_NOT_SUPPORTED;
    unsigned blocks = (unsigned)((blocks64 + 255u) / 256u);
    void* ctr_args[] = { &data, &bytes, &g_rk, &nonce, &ctr_start };
    CUgraphNode ctr_dependencies[] = { dependency, nonce_copy };
    CUgraphNode ctr = nullptr;
    rc = graph_add_kernel_node(&ctr, graph, ctr_dependencies, 2, f_ctr,
                               blocks, 256, ctr_args);
    if (rc != CUDA_SUCCESS) return rc;
    CUgraphNode tag_tail = nullptr;
    rc = graph_add_tag(graph, ctr, resource, data, bytes, &tag_tail);
    *tail_node = (void*)tag_tail;
    return rc;
}

extern "C" int hook_graph_crypto_add_condition_gate(
    void* graph_value, void* const* dependencies_value,
    size_t dependency_count, uint64_t device_ok_value,
    uint32_t ok_count, uint64_t conditional_handle_value,
    void** gate_node)
{
    if (!graph_value || !dependencies_value || !dependency_count ||
        !device_ok_value || !ok_count || !conditional_handle_value ||
        !gate_node)
        return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr ok = (CUdeviceptr)device_ok_value;
    CUgraphConditionalHandle handle =
        (CUgraphConditionalHandle)conditional_handle_value;
    void* args[] = { &ok, &ok_count, &handle };
    CUgraphNode node = nullptr;
    CUresult rc = graph_add_kernel_node(
        &node, (CUgraph)graph_value,
        (const CUgraphNode*)dependencies_value, dependency_count,
        f_graph_condition, 1, 1, args);
    *gate_node = (void*)node;
    return rc;
}

struct DeviceStagePool;
struct DeviceStageSlot {
    CUdeviceptr ptr;
    size_t cap;
    uint64_t generation;
    uint64_t last_used_sequence;
    bool in_use;
    bool transient;
    DeviceStagePool* owner;
    DeviceStageSlot* next;
};

struct DeviceStagePool {
    CUcontext context;
    DeviceStageSlot* slots;
    size_t allocated_bytes;
    size_t reserved_bytes;
    size_t slot_count;
    uint64_t sequence;
    DeviceStagePool* next;
};

static pthread_mutex_t g_device_pool_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_device_pool_once = PTHREAD_ONCE_INIT;
static DeviceStagePool* g_device_pools = nullptr;
static size_t g_device_pool_soft = 512ull * 1024ull * 1024ull;
static size_t g_device_pool_hard = 2048ull * 1024ull * 1024ull;
static size_t g_device_pool_max_cached_single = 128ull * 1024ull * 1024ull;
static bool g_device_pool_fail_policy = false;
static thread_local CUresult g_device_pool_last_error = CUDA_SUCCESS;

static size_t device_pool_env_mb(const char* name, size_t fallback)
{
    const char* value = getenv(name);
    if (!value || !*value) return fallback;
    char* end = nullptr;
    unsigned long long mb = strtoull(value, &end, 10);
    if (end == value || *end || !mb ||
        mb > SIZE_MAX / (1024ull * 1024ull)) return fallback;
    return (size_t)mb * 1024ull * 1024ull;
}

static void configure_device_pool()
{
    g_device_pool_soft = device_pool_env_mb("HOOK_POOL_SOFT_BUDGET_MB",
                                             g_device_pool_soft);
    g_device_pool_hard = device_pool_env_mb("HOOK_POOL_HARD_BUDGET_MB",
                                             g_device_pool_hard);
    g_device_pool_max_cached_single = device_pool_env_mb(
        "HOOK_POOL_MAX_CACHED_SINGLE_MB", g_device_pool_max_cached_single);
    if (g_device_pool_soft > g_device_pool_hard)
        g_device_pool_soft = g_device_pool_hard;
    if (g_device_pool_max_cached_single > g_device_pool_hard)
        g_device_pool_max_cached_single = g_device_pool_hard;
    const char* policy = getenv("HOOK_POOL_EXHAUST_POLICY");
    g_device_pool_fail_policy = policy && !strcasecmp(policy, "fail");
}

static size_t device_pool_round(size_t n)
{
    const size_t granularity = n <= 2ull * 1024ull * 1024ull
                             ? 4ull * 1024ull : 2ull * 1024ull * 1024ull;
    if (n > SIZE_MAX - (granularity - 1)) return 0;
    return ((n + granularity - 1) / granularity) * granularity;
}

static DeviceStagePool* device_pool_context_locked(CUcontext context)
{
    for (DeviceStagePool* p = g_device_pools; p; p = p->next)
        if (p->context == context) return p;
    DeviceStagePool* p = (DeviceStagePool*)calloc(1, sizeof(*p));
    if (!p) return nullptr;
    p->context = context;
    p->next = g_device_pools;
    g_device_pools = p;
    return p;
}

static DeviceStageSlot* device_pool_acquire(size_t n)
{
    pthread_once(&g_device_pool_once, configure_device_pool);
    hook_copy_device_pool_stat(1, 0, 0);
    CUcontext context = nullptr;
    size_t cap = device_pool_round(n);
    g_device_pool_last_error = CUDA_SUCCESS;
    CUresult context_rc = cuCtxGetCurrent(&context);
    if (!cap || context_rc != CUDA_SUCCESS || !context) {
        g_device_pool_last_error = context_rc != CUDA_SUCCESS
                                 ? context_rc : CUDA_ERROR_INVALID_CONTEXT;
        return nullptr;
    }
    int poisoned_error = hook_copy_context_first_error((void*)context);
    if (poisoned_error) {
        g_device_pool_last_error = (CUresult)poisoned_error;
        return nullptr;
    }

    pthread_mutex_lock(&g_device_pool_mutex);
    DeviceStagePool* pool = device_pool_context_locked(context);
    if (!pool) {
        pthread_mutex_unlock(&g_device_pool_mutex);
        g_device_pool_last_error = CUDA_ERROR_OUT_OF_MEMORY;
        return nullptr;
    }
    DeviceStageSlot* best = nullptr;
    for (DeviceStageSlot* s = pool->slots; s; s = s->next) {
        if (!s->in_use && s->cap >= n && (!best || s->cap < best->cap))
            best = s;
    }
    if (best) {
        best->in_use = true;
        ++best->generation;
        pthread_mutex_unlock(&g_device_pool_mutex);
        hook_copy_device_pool_stat(2, 0, 0);
        return best;
    }
    if ((g_device_pool_fail_policy && pool->slot_count) ||
        cap > g_device_pool_hard ||
        pool->allocated_bytes + pool->reserved_bytes >
            g_device_pool_hard - cap) {
        size_t allocated = pool->allocated_bytes;
        size_t reserved = pool->reserved_bytes;
        pthread_mutex_unlock(&g_device_pool_mutex);
        hook_copy_device_pool_stat(6, 0, 0);
        fprintf(stderr,
                "[DRV-NOREG] device staging pool exhausted context=%p "
                "request=%zu rounded=%zu allocated=%zu reserved=%zu "
                "hard=%zu policy=%s\n",
                (void*)context, n, cap, allocated, reserved,
                g_device_pool_hard,
                g_device_pool_fail_policy ? "fail" : "grow");
        g_device_pool_last_error = CUDA_ERROR_OUT_OF_MEMORY;
        return nullptr;
    }
    pool->reserved_bytes += cap;
    pthread_mutex_unlock(&g_device_pool_mutex);

    CUdeviceptr ptr = 0;
    CUresult alloc_rc = cuMemAlloc(&ptr, cap);
    DeviceStageSlot* created = alloc_rc == CUDA_SUCCESS && ptr
                             ? (DeviceStageSlot*)calloc(1, sizeof(*created))
                             : nullptr;
    if (!created && ptr) cuMemFree(ptr);

    pthread_mutex_lock(&g_device_pool_mutex);
    pool->reserved_bytes -= cap;
    if (!created) {
        pthread_mutex_unlock(&g_device_pool_mutex);
        g_device_pool_last_error = alloc_rc != CUDA_SUCCESS
                                 ? alloc_rc : CUDA_ERROR_OUT_OF_MEMORY;
        return nullptr;
    }
    created->ptr = ptr;
    created->cap = cap;
    created->generation = 1;
    created->in_use = true;
    created->transient = cap > g_device_pool_max_cached_single;
    created->owner = pool;
    created->next = pool->slots;
    pool->slots = created;
    pool->allocated_bytes += cap;
    ++pool->slot_count;
    size_t bytes = pool->allocated_bytes;
    size_t slots = pool->slot_count;
    pthread_mutex_unlock(&g_device_pool_mutex);
    hook_copy_device_pool_stat(3, bytes, slots);
    return created;
}

static DeviceStageSlot* device_pool_detach_victim_locked(
    DeviceStagePool* pool, DeviceStageSlot* released)
{
    DeviceStageSlot* victim = nullptr;
    if (released && released->transient) {
        victim = released;
    } else if (pool->allocated_bytes > g_device_pool_soft) {
        for (DeviceStageSlot* s = pool->slots; s; s = s->next) {
            if (!s->in_use &&
                (!victim || s->last_used_sequence < victim->last_used_sequence))
                victim = s;
        }
    }
    if (!victim) return nullptr;
    DeviceStageSlot** link = &pool->slots;
    while (*link && *link != victim) link = &(*link)->next;
    if (!*link) return nullptr;
    *link = victim->next;
    victim->next = nullptr;
    pool->allocated_bytes -= victim->cap;
    --pool->slot_count;
    return victim;
}

static void device_pool_release(DeviceStageSlot* slot)
{
    if (!slot) return;
    DeviceStagePool* pool = slot->owner;
    DeviceStageSlot* released = slot;
    for (;;) {
        pthread_mutex_lock(&g_device_pool_mutex);
        if (released) {
            released->in_use = false;
            released->last_used_sequence = ++pool->sequence;
        }
        DeviceStageSlot* victim =
            device_pool_detach_victim_locked(pool, released);
        released = nullptr;
        pthread_mutex_unlock(&g_device_pool_mutex);
        if (!victim) break;
        cuMemFree(victim->ptr);
        free(victim);
        hook_copy_device_pool_stat(5, 0, 0);
    }
    hook_copy_device_pool_stat(4, 0, 0);
}

static DeviceStageSlot* device_pool_find_locked(CUdeviceptr ptr)
{
    for (DeviceStagePool* p = g_device_pools; p; p = p->next)
        for (DeviceStageSlot* s = p->slots; s; s = s->next)
            if (s->ptr == ptr) return s;
    return nullptr;
}

extern "C" void* hook_gpu_staging_dup(const void* src, uint64_t n, void* stream)
{
    if (!n) return nullptr;
    Guard guard;
    g_device_pool_last_error = CUDA_SUCCESS;
    DeviceStageSlot* slot = device_pool_acquire((size_t)n);
    if (!slot) return nullptr;
    CUdeviceptr dst = slot->ptr;
    CUresult rc = stream
        ? cuMemcpyDtoDAsync(dst, (CUdeviceptr)(uintptr_t)src, (size_t)n,
                            (CUstream)stream)
        : cuMemcpyDtoD(dst, (CUdeviceptr)(uintptr_t)src, (size_t)n);
    if (rc != CUDA_SUCCESS) {
        CUresult drain_rc = stream
                          ? cuStreamSynchronize((CUstream)stream)
                          : CUDA_SUCCESS;
        if (drain_rc == CUDA_SUCCESS) device_pool_release(slot);
        g_device_pool_last_error = drain_rc != CUDA_SUCCESS ? drain_rc : rc;
        return nullptr;
    }
    return (void*)(uintptr_t)dst;
}
extern "C" void hook_gpu_staging_free(void* p)
{
    if (!p) return;
    Guard guard;
    pthread_mutex_lock(&g_device_pool_mutex);
    DeviceStageSlot* slot =
        device_pool_find_locked((CUdeviceptr)(uintptr_t)p);
    pthread_mutex_unlock(&g_device_pool_mutex);
    if (slot) device_pool_release(slot);
}
extern "C" void hook_gpu_staging_quarantine(void* p)
{
    if (!p) return;
    // Deliberately leave the slot IN_FLIGHT.  Reusing or freeing memory whose
    // stream completion could not be proven is less safe than a bounded leak.
    hook_copy_device_pool_stat(7, 0, 0);
}
extern "C" CUresult hook_gpu_staging_last_error(void)
{
    return g_device_pool_last_error;
}
extern "C" int hook_gpu_staging_describe(void* p, uint64_t* generation,
                                           size_t* capacity)
{
    if (generation) *generation = 0;
    if (capacity) *capacity = 0;
    if (!p) return 0;
    pthread_mutex_lock(&g_device_pool_mutex);
    DeviceStageSlot* slot =
        device_pool_find_locked((CUdeviceptr)(uintptr_t)p);
    if (slot) {
        if (generation) *generation = slot->generation;
        if (capacity) *capacity = slot->cap;
    }
    pthread_mutex_unlock(&g_device_pool_mutex);
    return slot ? 1 : 0;
}
extern "C" int hook_gpu_dump_text(const void*, uint8_t*, uint32_t) { return -95; }
extern "C" int hook_gpu_poke_text(void*, const uint8_t*, uint32_t) { return -95; }
