#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <pthread.h>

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
                "_Z25kernel_gcm_singlewarp_tagPKhmPKjS0_Ph")) {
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
