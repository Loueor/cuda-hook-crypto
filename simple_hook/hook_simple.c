// hook/hook_simple.c
// 完整诊断版:CPU + GPU 双侧 CTR 加密
// ★ Step 1 改动 (支持 >4GB buffer):
//   - 所有 len/n 从 uint32_t 升 uint64_t
//   - 所有 (uint32_t)n 截断改为 (uint64_t)n
//   - CPU OpenSSL EVP_*Update 拆成 1GB 分块调用 (绕 int inl 限制)

#define _GNU_SOURCE
#include <dlfcn.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <openssl/evp.h>


#define CU_POINTER_ATTRIBUTE_MEMORY_TYPE 2
#define CU_MEMORYTYPE_HOST    0x01
#define CU_MEMORYTYPE_DEVICE  0x02
#define CU_MEMORYTYPE_ARRAY   0x03
#define CU_MEMORYTYPE_UNIFIED 0x04

typedef int      CUresult;
typedef int      CUdriverProcAddressQueryResult;
typedef uint64_t cuuint64_t;
typedef void*    CUdeviceptr;
typedef void*    CUstream;
typedef void*    CUevent;

typedef void* (*re_dlsym_func)(void*, const char*);

typedef CUresult (*cuGetProcAddress_v1_func)(
    const char*, void**, int, cuuint64_t);
typedef CUresult (*cuGetProcAddress_v2_func)(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);

typedef CUresult (*cuMemcpyHtoD_v2_func)(CUdeviceptr, const void*, size_t);
typedef CUresult (*cuMemcpyDtoH_v2_func)(void*, CUdeviceptr, size_t);
typedef CUresult (*cuMemcpyHtoDAsync_v2_func)(
    CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*cuMemcpyDtoHAsync_v2_func)(
    void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuStreamSynchronize_func)(CUstream);
typedef CUresult (*cuMemcpy_func)(CUdeviceptr, CUdeviceptr, size_t);
typedef CUresult (*cuMemcpyAsync_func)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*cuPointerGetAttribute_func)(void*, int, CUdeviceptr);

typedef CUresult (*cuMemHostAlloc_func)(void**, size_t, unsigned int);
typedef CUresult (*cuMemFreeHost_func)(void*);
typedef CUresult (*cuEventCreate_func)(CUevent*, unsigned int);
typedef CUresult (*cuEventDestroy_func)(CUevent);
typedef CUresult (*cuEventRecord_func)(CUevent, CUstream);
typedef CUresult (*cuEventSynchronize_func)(CUevent);
typedef CUresult (*cuEventQuery_func)(CUevent);

#ifdef __cplusplus
extern "C" {
#endif
void           hook_cuda_init(void);
const uint8_t* hook_get_nonce(void);
const uint8_t* hook_get_key(void);

// 老接口(CTR-only,内部会 sync,慢)
int            hook_gpu_decrypt(void* d_ptr, uint64_t len,
                                const uint8_t* nonce, const uint8_t* tag);
int            hook_gpu_encrypt(void* d_ptr, uint64_t len,
                                const uint8_t* nonce, uint8_t* tag_out);
// ★ stream 异步接口 (CTR-only)
int            hook_gpu_decrypt_stream(void* d_ptr, uint64_t len,
                                       const uint8_t* nonce, const uint8_t* tag,
                                       void* stream);
int            hook_gpu_encrypt_stream(void* d_ptr, uint64_t len,
                                       const uint8_t* nonce, uint8_t* tag_out,
                                       void* stream);

// ★★ GCM stream 接口（带 tag 计算/校验）
int            hook_gpu_gcm_encrypt_stream(void* d_ptr, uint64_t len,
                                            const uint8_t* nonce,
                                            uint8_t* host_tag_out,
                                            void* stream);
int            hook_gpu_gcm_decrypt_stream(void* d_ptr, uint64_t len,
                                            const uint8_t* nonce,
                                            const uint8_t* h_tag_expected,
                                            uint8_t* host_ok_out,
                                            void* stream);

void*          hook_gpu_staging_dup(const void* d_src, uint64_t len, void* stream);
void           hook_gpu_staging_free(void* d_staging);

void           hook_gcm_set_force_singlewarp(int v);
#ifdef __cplusplus
}
#endif

static int g_passthrough = -1;
static int is_passthrough(void) {
    if (g_passthrough < 0) {
        g_passthrough = (getenv("HOOK_PASSTHROUGH") != NULL) ? 1 : 0;
    }
    return g_passthrough;
}

// ── 全局变量 ──────────────────────────────────────────────────
static re_dlsym_func              re_pfn_dlsym               = NULL;
static cuGetProcAddress_v1_func   real_cuGetProcAddr_v1      = NULL;
static cuGetProcAddress_v2_func   real_cuGetProcAddr_v2      = NULL;
static cuMemcpyHtoD_v2_func       real_cuMemcpyHtoD_v2       = NULL;
static cuMemcpyDtoH_v2_func       real_cuMemcpyDtoH_v2       = NULL;
static cuMemcpyHtoDAsync_v2_func  real_cuMemcpyHtoDAsync_v2  = NULL;
static cuMemcpyDtoHAsync_v2_func  real_cuMemcpyDtoHAsync_v2  = NULL;
static cuStreamSynchronize_func   real_cuStreamSynchronize   = NULL;
static cuMemcpy_func              real_cuMemcpy              = NULL;
static cuMemcpyAsync_func         real_cuMemcpyAsync         = NULL;
static cuPointerGetAttribute_func real_cuPointerGetAttribute = NULL;
static cuMemHostAlloc_func        real_cuMemHostAlloc        = NULL;
static cuMemFreeHost_func         real_cuMemFreeHost         = NULL;
static cuEventCreate_func         real_cuEventCreate         = NULL;
static cuEventDestroy_func        real_cuEventDestroy        = NULL;
static cuEventRecord_func         real_cuEventRecord         = NULL;
static cuEventSynchronize_func    real_cuEventSynchronize    = NULL;
static cuEventQuery_func          real_cuEventQuery          = NULL;

static __thread int g_in_hook = 0;

// ── Pinned ring buffer pool ────────────────────────────────────
#define PIN_RING_SIZE 4

typedef struct {
    void*   buf;
    size_t  cap;
    CUevent done;
    int     in_use;
    uint8_t tag[16];
    uint8_t nonce[12];
} pin_slot_t;

static __thread pin_slot_t tl_ring[PIN_RING_SIZE];
static __thread int        tl_ring_idx = 0;
static __thread int        tl_ring_inited = 0;

static void init_ring(void) {
    if (tl_ring_inited) return;
    for (int i = 0; i < PIN_RING_SIZE; ++i) {
        tl_ring[i].buf = NULL;
        tl_ring[i].cap = 0;
        tl_ring[i].done = NULL;
        tl_ring[i].in_use = 0;
        if (real_cuEventCreate) {
            real_cuEventCreate(&tl_ring[i].done, 0);
        }
    }
    tl_ring_inited = 1;
    fprintf(stderr, "[PINPOOL] ring inited (%d slots)\n", PIN_RING_SIZE);
    fflush(stderr);
}

static pin_slot_t* acquire_slot(size_t n) {
    init_ring();
    pin_slot_t* s = &tl_ring[tl_ring_idx];
    tl_ring_idx = (tl_ring_idx + 1) % PIN_RING_SIZE;

    if (s->in_use && s->done && real_cuEventSynchronize) {
        real_cuEventSynchronize(s->done);
    }

    if (s->cap < n) {
        if (s->buf) {
            real_cuMemFreeHost(s->buf);
            s->buf = NULL;
            s->cap = 0;
        }
        size_t alloc_size = ((n + (2u<<20) - 1) / (2u<<20)) * (2u<<20);
        CUresult r = real_cuMemHostAlloc(&s->buf, alloc_size, 0);
        if (r != 0) {
            fprintf(stderr, "[PINPOOL] cuMemHostAlloc failed rc=%d size=%zu\n",
                    r, alloc_size);
            s->buf = NULL;
            s->cap = 0;
            return NULL;
        }
        s->cap = alloc_size;
    }
    return s;
}

// ── 计数器 ───────────────────────────────────────────────────
static long g_htod_sync_count  = 0;
static long g_htod_sync_bytes  = 0;
static long g_htod_async_count = 0;
static long g_htod_async_bytes = 0;
static long g_dtoh_sync_count  = 0;
static long g_dtoh_sync_bytes  = 0;
static long g_dtoh_async_count = 0;
static long g_dtoh_async_bytes = 0;
static long g_generic_async_count = 0;
static long g_generic_sync_count  = 0;

// ── Per-call nonce counter ───────────────────────────────────
static uint64_t g_nonce_counter = 0;

static const uint8_t NONCE_PREFIX[8] = {
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07
};

static void derive_nonce(uint8_t* out12) {
    uint64_t cnt = __atomic_fetch_add(&g_nonce_counter, 1, __ATOMIC_RELAXED);
    memcpy(out12, NONCE_PREFIX, 8);
    out12[8]  = (uint8_t)(cnt & 0xFF);
    out12[9]  = (uint8_t)((cnt >> 8) & 0xFF);
    out12[10] = (uint8_t)((cnt >> 16) & 0xFF);
    out12[11] = (uint8_t)((cnt >> 24) & 0xFF);
}

// ── 前向声明 ─────────────────────────────────────────────────
#ifdef __cplusplus
extern "C" {
#endif

CUresult HOOK_cuMemcpyHtoD_v2(CUdeviceptr, const void*, size_t);
CUresult HOOK_cuMemcpyDtoH_v2(void*, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpyHtoDAsync_v2(CUdeviceptr, const void*, size_t, CUstream);
CUresult HOOK_cuMemcpyDtoHAsync_v2(void*, CUdeviceptr, size_t, CUstream);
CUresult my_cuGetProcAddress_v1(const char*, void**, int, cuuint64_t);
CUresult my_cuGetProcAddress_v2(const char*, void**, int, cuuint64_t,
                                 CUdriverProcAddressQueryResult*);
CUresult HOOK_cuMemcpy(CUdeviceptr, CUdeviceptr, size_t);
CUresult HOOK_cuMemcpyAsync(CUdeviceptr, CUdeviceptr, size_t, CUstream);

#ifdef __cplusplus
}
#endif

// ── HOOK_MODE 控制 ───────────────────────────────────────────
typedef enum {
    MODE_FULL_GCM = 0,
    MODE_CPU_GCM_GPU_CTR,
    MODE_CPU_GCM_ONLY,
    MODE_CPU_CTR_ONLY,
    MODE_FULL_GCM_SW,
} hook_mode_t;

static hook_mode_t g_mode = MODE_FULL_GCM;
static int         g_mode_inited = 0;

static const char* mode_name(hook_mode_t m) {
    switch (m) {
        case MODE_CPU_CTR_ONLY:    return "ctr_cpu";
        case MODE_CPU_GCM_ONLY:    return "gcm_cpu";
        case MODE_CPU_GCM_GPU_CTR: return "cpu_gcm_gpu_ctr";
        case MODE_FULL_GCM:        return "cpu_gcm_gpu_gcm";
        case MODE_FULL_GCM_SW:     return "cpu_gcm_gpu_gcm_sw";
    }
    return "unknown";
}

static void init_mode(void) {
    if (g_mode_inited) return;
    const char* m = getenv("HOOK_MODE");
    if (m) {
        if      (!strcmp(m, "ctr_cpu"))            g_mode = MODE_CPU_CTR_ONLY;
        else if (!strcmp(m, "gcm_cpu"))            g_mode = MODE_CPU_GCM_ONLY;
        else if (!strcmp(m, "cpu_gcm_gpu_ctr"))    g_mode = MODE_CPU_GCM_GPU_CTR;
        else if (!strcmp(m, "cpu_gcm_gpu_gcm"))    g_mode = MODE_FULL_GCM;
        else if (!strcmp(m, "cpu_gcm_gpu_gcm_sw")) g_mode = MODE_FULL_GCM_SW;
        else if (!strcmp(m, "full"))               g_mode = MODE_FULL_GCM;
    }
    g_mode_inited = 1;
    fprintf(stderr, "[HOOK] HOOK_MODE = %s\n", mode_name(g_mode));

    if (g_mode == MODE_FULL_GCM_SW) {
        hook_gcm_set_force_singlewarp(1);
    }

    if (g_mode == MODE_CPU_CTR_ONLY || g_mode == MODE_CPU_GCM_ONLY) {
        fprintf(stderr, "[HOOK] WARN: GPU side disabled — data on GPU is "
                        "ciphertext, bench results are throughput-only "
                        "(NOT functional)\n");
    }
    fflush(stderr);
}

// ── CPU AES-128-CTR (无 tag, 双向同算) ──────────────────────────
// ★ Step 1: uint32→uint64, 分 1GB 块以兼容 OpenSSL int inl 限制
static void cpu_aes_ctr_xcrypt(uint8_t*       data,
                                uint64_t       len,
                                const uint8_t* key,
                                const uint8_t* nonce)
{
    // 12B nonce + 4B counter (大端, 起始 1) = 16B IV
    uint8_t iv[16];
    memcpy(iv, nonce, 12);
    iv[12] = 0; iv[13] = 0; iv[14] = 0; iv[15] = 1;

    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    EVP_EncryptInit_ex(ctx, EVP_aes_128_ctr(), NULL, key, iv);

    // 分块: EVP_EncryptUpdate 的 inl 是 int (~2GB 上限), 用 1GB 块循环处理
    const uint64_t CHUNK = (1ULL << 30);  // 1 GB
    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > CHUNK) ? CHUNK : (len - off);
        int outl = 0;
        EVP_EncryptUpdate(ctx, data + off, &outl, data + off, (int)cs);
        off += (uint64_t)outl;  // CTR 是流密码,outl == cs
    }
    // CTR 流密码 Final 不产生输出, 但 API 要求有效 buffer
    uint8_t fbuf[16];
    int finl = 0;
    EVP_EncryptFinal_ex(ctx, fbuf, &finl);
    EVP_CIPHER_CTX_free(ctx);
}

// ── CPU AES-128-GCM 加密（in-place）+ 输出 tag ──────────────────
// ★ Step 1: uint32→uint64, 分 1GB 块
static void cpu_aes_gcm_encrypt(uint8_t*       data,
                                 uint64_t       len,
                                 const uint8_t* key,
                                 const uint8_t* nonce,
                                 uint8_t        tag_out[16])
{
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    EVP_EncryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, NULL, NULL);
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL);
    EVP_EncryptInit_ex(ctx, NULL, NULL, key, nonce);

    // 分块: GCM 是流密码, 多次 Update 数学等价于一次大 Update
    const uint64_t CHUNK = (1ULL << 30);  // 1 GB
    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > CHUNK) ? CHUNK : (len - off);
        int outl = 0;
        EVP_EncryptUpdate(ctx, data + off, &outl, data + off, (int)cs);
        off += (uint64_t)outl;
    }
    uint8_t fbuf[16];
    int finl = 0;
    EVP_EncryptFinal_ex(ctx, fbuf, &finl);
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag_out);
    EVP_CIPHER_CTX_free(ctx);
}

// ── CPU AES-128-GCM 解密（in-place）+ 校验 tag ──────────────────
// ★ Step 1: uint32→uint64, 分 1GB 块
// 返回 1 = OK, 0 = tag 不匹配
static int cpu_aes_gcm_decrypt(uint8_t*       data,
                                uint64_t       len,
                                const uint8_t* key,
                                const uint8_t* nonce,
                                const uint8_t  tag[16])
{
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    EVP_DecryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, NULL, NULL);
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL);
    EVP_DecryptInit_ex(ctx, NULL, NULL, key, nonce);

    const uint64_t CHUNK = (1ULL << 30);
    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > CHUNK) ? CHUNK : (len - off);
        int outl = 0;
        EVP_DecryptUpdate(ctx, data + off, &outl, data + off, (int)cs);
        off += (uint64_t)outl;
    }
    // 必须在 Final 前设置 tag, Final 才能做验证
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, (void*)tag);
    uint8_t fbuf[16];
    int finl = 0;
    int rc = EVP_DecryptFinal_ex(ctx, fbuf, &finl);
    EVP_CIPHER_CTX_free(ctx);
    return (rc > 0) ? 1 : 0;
}

// ── Mode-aware wrappers ──────────────────────────────────────
// ★ Step 1: 所有 len/n 升 uint64_t

static void do_cpu_encrypt(uint8_t* data, uint64_t len,
                            const uint8_t* key, const uint8_t* nonce,
                            uint8_t tag_out[16])
{
    if (g_mode == MODE_CPU_CTR_ONLY) {
        cpu_aes_ctr_xcrypt(data, len, key, nonce);
        if (tag_out) memset(tag_out, 0, 16);
    } else {
        cpu_aes_gcm_encrypt(data, len, key, nonce, tag_out);
    }
}

static int do_cpu_decrypt(uint8_t* data, uint64_t len,
                           const uint8_t* key, const uint8_t* nonce,
                           const uint8_t tag[16])
{
    if (g_mode == MODE_CPU_CTR_ONLY) {
        cpu_aes_ctr_xcrypt(data, len, key, nonce);
        return 1;
    }
    return cpu_aes_gcm_decrypt(data, len, key, nonce, tag);
}

static int do_gpu_encrypt_stream(void* d_ptr, uint64_t n,
                                  const uint8_t* nonce,
                                  uint8_t* host_tag_out, void* stream)
{
    if (g_mode == MODE_CPU_CTR_ONLY || g_mode == MODE_CPU_GCM_ONLY) {
        if (host_tag_out) memset(host_tag_out, 0, 16);
        return 0;
    }
    if (g_mode == MODE_CPU_GCM_GPU_CTR) {
        return hook_gpu_encrypt_stream(d_ptr, n, nonce, host_tag_out, stream);
    }
    return hook_gpu_gcm_encrypt_stream(d_ptr, n, nonce, host_tag_out, stream);
}

static int do_gpu_decrypt_stream(void* d_ptr, uint64_t n,
                                  const uint8_t* nonce, const uint8_t* tag,
                                  uint8_t* host_ok_out, void* stream)
{
    if (g_mode == MODE_CPU_CTR_ONLY || g_mode == MODE_CPU_GCM_ONLY) {
        if (host_ok_out) host_ok_out[0] = 1u;
        return 0;
    }
    if (g_mode == MODE_CPU_GCM_GPU_CTR) {
        return hook_gpu_decrypt_stream(d_ptr, n, nonce, tag, stream);
    }
    return hook_gpu_gcm_decrypt_stream(d_ptr, n, nonce, tag, host_ok_out, stream);
}

// ── 初始化 ───────────────────────────────────────────────────
static void dlsym_init(void)
{
    if (re_pfn_dlsym) return;
    void* h = dlopen("libc.so.6", RTLD_LAZY);
    if (!h) h = dlopen("libdl.so.2", RTLD_LAZY);
    re_pfn_dlsym = (re_dlsym_func)dlvsym(h, "dlsym", "GLIBC_2.2.5");
    if (!re_pfn_dlsym) { exit(1); }
}

static void init_cuda_funcs(void)
{
    static int done = 0;
    if (done) return;
    void* libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!libcuda) { exit(1); }

    real_cuMemcpyHtoD_v2 = (cuMemcpyHtoD_v2_func)
        re_pfn_dlsym(libcuda, "cuMemcpyHtoD_v2");
    if (!real_cuMemcpyHtoD_v2)
        real_cuMemcpyHtoD_v2 = (cuMemcpyHtoD_v2_func)
            re_pfn_dlsym(libcuda, "cuMemcpyHtoD");

    real_cuMemcpyDtoH_v2 = (cuMemcpyDtoH_v2_func)
        re_pfn_dlsym(libcuda, "cuMemcpyDtoH_v2");
    if (!real_cuMemcpyDtoH_v2)
        real_cuMemcpyDtoH_v2 = (cuMemcpyDtoH_v2_func)
            re_pfn_dlsym(libcuda, "cuMemcpyDtoH");

    real_cuMemcpyHtoDAsync_v2 = (cuMemcpyHtoDAsync_v2_func)
        re_pfn_dlsym(libcuda, "cuMemcpyHtoDAsync_v2");
    if (!real_cuMemcpyHtoDAsync_v2)
        real_cuMemcpyHtoDAsync_v2 = (cuMemcpyHtoDAsync_v2_func)
            re_pfn_dlsym(libcuda, "cuMemcpyHtoDAsync");

    real_cuMemcpyDtoHAsync_v2 = (cuMemcpyDtoHAsync_v2_func)
        re_pfn_dlsym(libcuda, "cuMemcpyDtoHAsync_v2");
    if (!real_cuMemcpyDtoHAsync_v2)
        real_cuMemcpyDtoHAsync_v2 = (cuMemcpyDtoHAsync_v2_func)
            re_pfn_dlsym(libcuda, "cuMemcpyDtoHAsync");

    real_cuStreamSynchronize = (cuStreamSynchronize_func)
        re_pfn_dlsym(libcuda, "cuStreamSynchronize");

    real_cuGetProcAddr_v1 = (cuGetProcAddress_v1_func)
        re_pfn_dlsym(libcuda, "cuGetProcAddress");
    real_cuGetProcAddr_v2 = (cuGetProcAddress_v2_func)
        re_pfn_dlsym(libcuda, "cuGetProcAddress_v2");

    real_cuMemcpy = (cuMemcpy_func)
        re_pfn_dlsym(libcuda, "cuMemcpy");
    real_cuMemcpyAsync = (cuMemcpyAsync_func)
        re_pfn_dlsym(libcuda, "cuMemcpyAsync");

    real_cuPointerGetAttribute = (cuPointerGetAttribute_func)
        re_pfn_dlsym(libcuda, "cuPointerGetAttribute_v2");
    if (!real_cuPointerGetAttribute)
        real_cuPointerGetAttribute = (cuPointerGetAttribute_func)
            re_pfn_dlsym(libcuda, "cuPointerGetAttribute");

    real_cuMemHostAlloc = (cuMemHostAlloc_func)
        re_pfn_dlsym(libcuda, "cuMemHostAlloc");
    real_cuMemFreeHost = (cuMemFreeHost_func)
        re_pfn_dlsym(libcuda, "cuMemFreeHost");
    real_cuEventCreate = (cuEventCreate_func)
        re_pfn_dlsym(libcuda, "cuEventCreate");
    real_cuEventDestroy = (cuEventDestroy_func)
        re_pfn_dlsym(libcuda, "cuEventDestroy");
    real_cuEventRecord = (cuEventRecord_func)
        re_pfn_dlsym(libcuda, "cuEventRecord");
    real_cuEventSynchronize = (cuEventSynchronize_func)
        re_pfn_dlsym(libcuda, "cuEventSynchronize");
    real_cuEventQuery = (cuEventQuery_func)
        re_pfn_dlsym(libcuda, "cuEventQuery");

    if (!real_cuMemcpyHtoD_v2 || !real_cuMemcpyDtoH_v2 ||
        !real_cuMemcpyHtoDAsync_v2 || !real_cuMemcpyDtoHAsync_v2 ||
        !real_cuStreamSynchronize) {
        fprintf(stderr, "[hook] failed to resolve some CUDA symbols, exiting\n");
        exit(1);
    }
    if (!real_cuMemHostAlloc || !real_cuMemFreeHost ||
        !real_cuEventCreate || !real_cuEventRecord || !real_cuEventSynchronize) {
        fprintf(stderr, "[hook] WARN: pinned pool / event APIs missing, will fallback to malloc\n");
    }
    done = 1;
}

__attribute__((constructor))
static void hook_lib_init(void)
{
    fprintf(stderr, "[CTOR] starting pid=%d\n", getpid()); fflush(stderr);
    init_mode();
    dlsym_init();
    fprintf(stderr, "[CTOR] dlsym_init done\n"); fflush(stderr);
    init_cuda_funcs();
    fprintf(stderr, "[CTOR] init_cuda_funcs done\n"); fflush(stderr);
}

#ifdef __cplusplus
extern "C" {
#endif

static void maybe_replace_symbol(const char* sym, void** pfn)
{
    if (!pfn || !*pfn || !sym) return;

    static FILE* qlog = NULL;
    if (!qlog) {
        char path[256];
        snprintf(path, sizeof(path), "/tmp/cuda_symbols_queried_%d.log", getpid());
        qlog = fopen(path, "a");
    }
    if (qlog) { fprintf(qlog, "%s\n", sym); fflush(qlog); }

    if (!strcmp(sym, "cuMemcpyHtoD_v2") || !strcmp(sym, "cuMemcpyHtoD")) {
        fprintf(stderr, "[REPLACE] %s\n", sym); fflush(stderr);
        real_cuMemcpyHtoD_v2 = (cuMemcpyHtoD_v2_func)*pfn;
        *pfn = (void*)HOOK_cuMemcpyHtoD_v2;
    }
    else if (!strcmp(sym, "cuMemcpyDtoH_v2") || !strcmp(sym, "cuMemcpyDtoH")) {
        fprintf(stderr, "[REPLACE] %s\n", sym); fflush(stderr);
        real_cuMemcpyDtoH_v2 = (cuMemcpyDtoH_v2_func)*pfn;
        *pfn = (void*)HOOK_cuMemcpyDtoH_v2;
    }
    else if (!strcmp(sym, "cuMemcpyHtoDAsync_v2") || !strcmp(sym, "cuMemcpyHtoDAsync")) {
        fprintf(stderr, "[REPLACE] %s\n", sym); fflush(stderr);
        real_cuMemcpyHtoDAsync_v2 = (cuMemcpyHtoDAsync_v2_func)*pfn;
        *pfn = (void*)HOOK_cuMemcpyHtoDAsync_v2;
    }
    else if (!strcmp(sym, "cuMemcpyDtoHAsync_v2") || !strcmp(sym, "cuMemcpyDtoHAsync")) {
        fprintf(stderr, "[REPLACE] %s\n", sym); fflush(stderr);
        real_cuMemcpyDtoHAsync_v2 = (cuMemcpyDtoHAsync_v2_func)*pfn;
        *pfn = (void*)HOOK_cuMemcpyDtoHAsync_v2;
    }
    else if (!strcmp(sym, "cuGetProcAddress")) {
        *pfn = (void*)my_cuGetProcAddress_v1;
    }
    else if (!strcmp(sym, "cuGetProcAddress_v2")) {
        *pfn = (void*)my_cuGetProcAddress_v2;
    }
    else if (!strcmp(sym, "cuMemcpyAsync")) {
        fprintf(stderr, "[REPLACE] %s\n", sym); fflush(stderr);
        real_cuMemcpyAsync = (cuMemcpyAsync_func)*pfn;
        *pfn = (void*)HOOK_cuMemcpyAsync;
    }
    else if (!strcmp(sym, "cuMemcpy")) {
        fprintf(stderr, "[REPLACE] %s\n", sym); fflush(stderr);
        real_cuMemcpy = (cuMemcpy_func)*pfn;
        *pfn = (void*)HOOK_cuMemcpy;
    }
}

CUresult my_cuGetProcAddress_v1(const char* sym, void** pfn,
                                 int ver, cuuint64_t flags)
{
    if (!real_cuGetProcAddr_v1) return -1;
    CUresult r = real_cuGetProcAddr_v1(sym, pfn, ver, flags);
    if (r == 0) maybe_replace_symbol(sym, pfn);
    return r;
}

CUresult my_cuGetProcAddress_v2(const char* sym, void** pfn,
                                 int ver, cuuint64_t flags,
                                 CUdriverProcAddressQueryResult* st)
{
    if (!real_cuGetProcAddr_v2) {
        if (real_cuGetProcAddr_v1)
            return my_cuGetProcAddress_v1(sym, pfn, ver, flags);
        return -1;
    }
    CUresult r = real_cuGetProcAddr_v2(sym, pfn, ver, flags, st);
    if (r == 0) maybe_replace_symbol(sym, pfn);
    return r;
}

// ── HtoD sync ─────────────────────────────────────────────────
CUresult HOOK_cuMemcpyHtoD_v2(CUdeviceptr dst, const void* src, size_t n)
{
    __atomic_fetch_add(&g_htod_sync_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_htod_sync_bytes, (long)n, __ATOMIC_RELAXED);

    if (is_passthrough()) return real_cuMemcpyHtoD_v2(dst, src, n);

    static int first = 1;
    int log_this = first;
    if (first) {
        fprintf(stderr, "[HOOK] HtoD_v2 FIRST CALL n=%zu\n", n);
        fflush(stderr);
        first = 0;
    }

    if (g_in_hook) return real_cuMemcpyHtoD_v2(dst, src, n);
    g_in_hook = 1;

    uint8_t nonce[12];
    derive_nonce(nonce);
    const uint8_t* key = hook_get_key();

    void* tmp = malloc(n);
    if (!tmp) {
        CUresult r = real_cuMemcpyHtoD_v2(dst, src, n);
        g_in_hook = 0;
        return r;
    }

    memcpy(tmp, src, n);
    uint8_t tag[16];
    // ★ Step 1: (uint32_t)n → (uint64_t)n
    do_cpu_encrypt((uint8_t*)tmp, (uint64_t)n, key, nonce, tag);

    CUresult r = real_cuMemcpyHtoD_v2(dst, tmp, n);
    if (log_this) { fprintf(stderr, "[DBG] HtoD memcpy rc=%d\n", r); fflush(stderr); }
    if (r != 0) {
        free(tmp);
        g_in_hook = 0;
        return r;
    }

    uint8_t ok = 0;
    // ★ Step 1: (uint32_t)n → (uint64_t)n
    int dec_rc = do_gpu_decrypt_stream((void*)dst, (uint64_t)n, nonce, tag, &ok, NULL);
    if (dec_rc == 0) {
        if (real_cuStreamSynchronize) real_cuStreamSynchronize(NULL);
    }
    if (log_this) {
        fprintf(stderr, "[DBG] HtoD gcm_decrypt rc=%d  tag_ok=%u\n", dec_rc, ok);
        fflush(stderr);
    }
    if (dec_rc == 0 && ok != 1u) {
        fprintf(stderr, "[HOOK] WARN: HtoD GCM tag mismatch! n=%zu\n", n);
        fflush(stderr);
    }
    free(tmp);

    g_in_hook = 0;
    return 0;
}

// ── HtoD async (Part 2 优化版) ────────────────────────────────
CUresult HOOK_cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void* src,
                                    size_t n, CUstream stream)
{
    __atomic_fetch_add(&g_htod_async_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_htod_async_bytes, (long)n, __ATOMIC_RELAXED);

    if (is_passthrough()) return real_cuMemcpyHtoDAsync_v2(dst, src, n, stream);

    static int first = 1;
    int log_this = first;
    if (first) {
        fprintf(stderr, "[HOOK] HtoDAsync FIRST CALL n=%zu stream=%p\n",
                n, stream);
        fflush(stderr);
        first = 0;
    }

    if (g_in_hook) return real_cuMemcpyHtoDAsync_v2(dst, src, n, stream);
    g_in_hook = 1;

    uint8_t nonce[12];
    derive_nonce(nonce);
    const uint8_t* key = hook_get_key();

    pin_slot_t* slot = NULL;
    if (real_cuMemHostAlloc && real_cuEventCreate) {
        slot = acquire_slot(n);
    }

    if (!slot) {
        if (log_this) { fprintf(stderr, "[DBG] HtoDAsync FALLBACK to malloc\n"); fflush(stderr); }
        void* tmp = malloc(n);
        if (!tmp) {
            CUresult r = real_cuMemcpyHtoDAsync_v2(dst, src, n, stream);
            g_in_hook = 0;
            return r;
        }
        memcpy(tmp, src, n);
        uint8_t fb_tag[16];
        // ★ Step 1: (uint32_t)n → (uint64_t)n
        do_cpu_encrypt((uint8_t*)tmp, (uint64_t)n, key, nonce, fb_tag);
        CUresult r = real_cuMemcpyHtoDAsync_v2(dst, tmp, n, stream);
        if (r == 0) real_cuStreamSynchronize(stream);
        free(tmp);
        if (r == 0) {
            uint8_t ok = 0;
            // ★ Step 1: (uint32_t)n → (uint64_t)n
            do_gpu_decrypt_stream((void*)dst, (uint64_t)n, nonce, fb_tag, &ok, stream);
            real_cuStreamSynchronize(stream);
            if (ok != 1u) {
                fprintf(stderr, "[HOOK] WARN: HtoDAsync(fallback) GCM tag mismatch! n=%zu\n", n);
                fflush(stderr);
            }
        }
        g_in_hook = 0;
        return r;
    }

    memcpy(slot->buf, src, n);
    memcpy(slot->nonce, nonce, 12);
    // ★ Step 1: (uint32_t)n → (uint64_t)n
    do_cpu_encrypt((uint8_t*)slot->buf, (uint64_t)n, key, slot->nonce, slot->tag);

    CUresult r = real_cuMemcpyHtoDAsync_v2(dst, slot->buf, n, stream);
    if (log_this) { fprintf(stderr, "[DBG] HtoDAsync(pinned) memcpy rc=%d\n", r); fflush(stderr); }
    if (r != 0) {
        g_in_hook = 0;
        return r;
    }

    // ★ Step 1: (uint32_t)n → (uint64_t)n
    int dec_rc = do_gpu_decrypt_stream((void*)dst, (uint64_t)n,
                                       slot->nonce, slot->tag, NULL, stream);
    if (log_this) { fprintf(stderr, "[DBG] HtoDAsync(pinned) gcm_decrypt launch rc=%d\n", dec_rc); fflush(stderr); }

    if (slot->done && real_cuEventRecord) {
        real_cuEventRecord(slot->done, stream);
        slot->in_use = 1;
    }

    g_in_hook = 0;
    return r;
}

// ── DtoH sync ─────────────────────────────────────────────────
CUresult HOOK_cuMemcpyDtoH_v2(void* dst, CUdeviceptr src, size_t n)
{
    __atomic_fetch_add(&g_dtoh_sync_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_dtoh_sync_bytes, (long)n, __ATOMIC_RELAXED);

    if (is_passthrough()) return real_cuMemcpyDtoH_v2(dst, src, n);

    static int first = 1;
    int log_this = first;
    if (first) {
        fprintf(stderr, "[HOOK] DtoH_v2 FIRST CALL n=%zu\n", n);
        fflush(stderr);
        first = 0;
    }

    if (g_in_hook) return real_cuMemcpyDtoH_v2(dst, src, n);
    g_in_hook = 1;

    uint8_t nonce[12];
    derive_nonce(nonce);
    const uint8_t* key = hook_get_key();

    // ★ Step 1: (uint32_t)n → (uint64_t)n
    void* d_staging = hook_gpu_staging_dup((const void*)src, (uint64_t)n, NULL);
    if (!d_staging) {
        CUresult r = real_cuMemcpyDtoH_v2(dst, src, n);
        g_in_hook = 0;
        return r;
    }

    uint8_t tag[16] = {0};
    // ★ Step 1: (uint32_t)n → (uint64_t)n
    int enc_rc = do_gpu_encrypt_stream(d_staging, (uint64_t)n, nonce, tag, NULL);
    if (log_this) { fprintf(stderr, "[DBG] DtoH gcm_encrypt rc=%d\n", enc_rc); fflush(stderr); }
    if (enc_rc != 0) { hook_gpu_staging_free(d_staging); g_in_hook = 0; return -1; }

    CUresult r = real_cuMemcpyDtoH_v2(dst, (CUdeviceptr)d_staging, n);
    if (r != 0) { hook_gpu_staging_free(d_staging); g_in_hook = 0; return r; }

    // ★ Step 1: (uint32_t)n → (uint64_t)n
    int ok = do_cpu_decrypt((uint8_t*)dst, (uint64_t)n, key, nonce, tag);
    if (!ok) {
        fprintf(stderr, "[HOOK] WARN: DtoH GCM tag mismatch! n=%zu\n", n);
        fflush(stderr);
    }
    hook_gpu_staging_free(d_staging);

    g_in_hook = 0;
    return 0;
}

// ── DtoH async ────────────────────────────────────────────────
CUresult HOOK_cuMemcpyDtoHAsync_v2(void* dst, CUdeviceptr src,
                                    size_t n, CUstream stream)
{
    __atomic_fetch_add(&g_dtoh_async_count, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_dtoh_async_bytes, (long)n, __ATOMIC_RELAXED);

    if (is_passthrough()) return real_cuMemcpyDtoHAsync_v2(dst, src, n, stream);

    static int first = 1;
    int log_this = first;
    if (first) {
        fprintf(stderr, "[HOOK] DtoHAsync FIRST CALL n=%zu stream=%p\n",
                n, stream);
        fflush(stderr);
        first = 0;
    }

    if (g_in_hook) return real_cuMemcpyDtoHAsync_v2(dst, src, n, stream);
    g_in_hook = 1;

    uint8_t nonce[12];
    derive_nonce(nonce);
    const uint8_t* key = hook_get_key();

    // ★ Step 1: (uint32_t)n → (uint64_t)n
    void* d_staging = hook_gpu_staging_dup((const void*)src, (uint64_t)n, stream);
    if (!d_staging) {
        CUresult r = real_cuMemcpyDtoHAsync_v2(dst, src, n, stream);
        if (r == 0) real_cuStreamSynchronize(stream);
        g_in_hook = 0;
        return r;
    }

    uint8_t tag[16] = {0};
    // ★ Step 1: (uint32_t)n → (uint64_t)n
    int enc_rc = do_gpu_encrypt_stream(d_staging, (uint64_t)n, nonce, tag, stream);
    if (log_this) { fprintf(stderr, "[DBG] DtoHAsync gcm_encrypt rc=%d\n", enc_rc); fflush(stderr); }
    if (enc_rc != 0) { hook_gpu_staging_free(d_staging); g_in_hook = 0; return -1; }

    CUresult r = real_cuMemcpyDtoHAsync_v2(dst, (CUdeviceptr)d_staging, n, stream);
    if (r != 0) { hook_gpu_staging_free(d_staging); g_in_hook = 0; return r; }

    real_cuStreamSynchronize(stream);

    // ★ Step 1: (uint32_t)n → (uint64_t)n
    int ok = do_cpu_decrypt((uint8_t*)dst, (uint64_t)n, key, nonce, tag);
    if (!ok) {
        fprintf(stderr, "[HOOK] WARN: DtoHAsync GCM tag mismatch! n=%zu\n", n);
        fflush(stderr);
    }

    hook_gpu_staging_free(d_staging);

    g_in_hook = 0;
    return r;
}

// ── 通用 cuMemcpy / cuMemcpyAsync ──────────────────────────────
static int detect_direction(CUdeviceptr dst, CUdeviceptr src,
                             unsigned int* p_dst_type,
                             unsigned int* p_src_type)
{
    unsigned int dt = 0, st = 0;
    if (real_cuPointerGetAttribute) {
        real_cuPointerGetAttribute(&dt,
            CU_POINTER_ATTRIBUTE_MEMORY_TYPE, dst);
        real_cuPointerGetAttribute(&st,
            CU_POINTER_ATTRIBUTE_MEMORY_TYPE, src);
    }
    *p_dst_type = dt;
    *p_src_type = st;
    if (st == CU_MEMORYTYPE_HOST   && dt == CU_MEMORYTYPE_DEVICE) return 1;
    if (st == CU_MEMORYTYPE_DEVICE && dt == CU_MEMORYTYPE_HOST)   return 2;
    if (st == CU_MEMORYTYPE_DEVICE && dt == CU_MEMORYTYPE_DEVICE) return 3;
    if (st == CU_MEMORYTYPE_HOST   && dt == CU_MEMORYTYPE_HOST)   return 4;
    return 0;
}

CUresult HOOK_cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src,
                             size_t n, CUstream stream)
{
    __atomic_fetch_add(&g_generic_async_count, 1, __ATOMIC_RELAXED);

    if (is_passthrough()) return real_cuMemcpyAsync(dst, src, n, stream);
    if (g_in_hook) return real_cuMemcpyAsync(dst, src, n, stream);

    g_in_hook = 1;
    unsigned int dt = 0, st = 0;
    int dir = detect_direction(dst, src, &dt, &st);
    g_in_hook = 0;

    static int first_h2d = 1, first_d2h = 1, first_d2d = 1, first_other = 1;
    if (dir == 1 && first_h2d) {
        fprintf(stderr, "[HOOK] cuMemcpyAsync HtoD FIRST n=%zu stream=%p\n", n, stream);
        fflush(stderr); first_h2d = 0;
    } else if (dir == 2 && first_d2h) {
        fprintf(stderr, "[HOOK] cuMemcpyAsync DtoH FIRST n=%zu stream=%p\n", n, stream);
        fflush(stderr); first_d2h = 0;
    } else if (dir == 3 && first_d2d) {
        fprintf(stderr, "[HOOK] cuMemcpyAsync DtoD FIRST n=%zu stream=%p\n", n, stream);
        fflush(stderr); first_d2d = 0;
    } else if ((dir == 0 || dir == 4) && first_other) {
        fprintf(stderr, "[HOOK] cuMemcpyAsync OTHER(dir=%d) FIRST n=%zu\n", dir, n);
        fflush(stderr); first_other = 0;
    }

    if (dir == 1) return HOOK_cuMemcpyHtoDAsync_v2(dst, (const void*)src, n, stream);
    if (dir == 2) return HOOK_cuMemcpyDtoHAsync_v2((void*)dst, src, n, stream);
    return real_cuMemcpyAsync(dst, src, n, stream);
}

CUresult HOOK_cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n)
{
    __atomic_fetch_add(&g_generic_sync_count, 1, __ATOMIC_RELAXED);

    if (is_passthrough()) return real_cuMemcpy(dst, src, n);
    if (g_in_hook) return real_cuMemcpy(dst, src, n);

    g_in_hook = 1;
    unsigned int dt = 0, st = 0;
    int dir = detect_direction(dst, src, &dt, &st);
    g_in_hook = 0;

    static int first_h2d = 1, first_d2h = 1, first_d2d = 1, first_other = 1;
    if (dir == 1 && first_h2d) {
        fprintf(stderr, "[HOOK] cuMemcpy HtoD FIRST n=%zu\n", n);
        fflush(stderr); first_h2d = 0;
    } else if (dir == 2 && first_d2h) {
        fprintf(stderr, "[HOOK] cuMemcpy DtoH FIRST n=%zu\n", n);
        fflush(stderr); first_d2h = 0;
    } else if (dir == 3 && first_d2d) {
        fprintf(stderr, "[HOOK] cuMemcpy DtoD FIRST n=%zu\n", n);
        fflush(stderr); first_d2d = 0;
    } else if ((dir == 0 || dir == 4) && first_other) {
        fprintf(stderr, "[HOOK] cuMemcpy OTHER(dir=%d) FIRST n=%zu\n", dir, n);
        fflush(stderr); first_other = 0;
    }

    if (dir == 1) return HOOK_cuMemcpyHtoD_v2(dst, (const void*)src, n);
    if (dir == 2) return HOOK_cuMemcpyDtoH_v2((void*)dst, src, n);
    return real_cuMemcpy(dst, src, n);
}

// ── 公开符号导出 ──────────────────────────────────────────────
#undef cuMemcpyHtoD
#undef cuMemcpyDtoH
CUresult cuMemcpyHtoD_v2(CUdeviceptr d,const void* s,size_t n){return HOOK_cuMemcpyHtoD_v2(d,s,n);}
CUresult cuMemcpyHtoD   (CUdeviceptr d,const void* s,size_t n){return HOOK_cuMemcpyHtoD_v2(d,s,n);}
CUresult cuMemcpyDtoH_v2(void* d,CUdeviceptr s,size_t n){return HOOK_cuMemcpyDtoH_v2(d,s,n);}
CUresult cuMemcpyDtoH   (void* d,CUdeviceptr s,size_t n){return HOOK_cuMemcpyDtoH_v2(d,s,n);}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr d,const void* s,size_t n,CUstream st){
    return HOOK_cuMemcpyHtoDAsync_v2(d,s,n,st);
}
CUresult cuMemcpyHtoDAsync   (CUdeviceptr d,const void* s,size_t n,CUstream st){
    return HOOK_cuMemcpyHtoDAsync_v2(d,s,n,st);
}
CUresult cuMemcpyDtoHAsync_v2(void* d,CUdeviceptr s,size_t n,CUstream st){
    return HOOK_cuMemcpyDtoHAsync_v2(d,s,n,st);
}
CUresult cuMemcpyDtoHAsync   (void* d,CUdeviceptr s,size_t n,CUstream st){
    return HOOK_cuMemcpyDtoHAsync_v2(d,s,n,st);
}
CUresult cuMemcpy(CUdeviceptr d, CUdeviceptr s, size_t n) {
    return HOOK_cuMemcpy(d, s, n);
}
CUresult cuMemcpyAsync(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) {
    return HOOK_cuMemcpyAsync(d, s, n, st);
}

CUresult cuGetProcAddress(const char* sym, void** pfn,
                           int ver, cuuint64_t flags)
{
    return my_cuGetProcAddress_v1(sym, pfn, ver, flags);
}
CUresult cuGetProcAddress_v2(const char* sym, void** pfn,
                              int ver, cuuint64_t flags,
                              CUdriverProcAddressQueryResult* st)
{
    return my_cuGetProcAddress_v2(sym, pfn, ver, flags, st);
}

void* dlsym(void* handle, const char* sym)
{
    if (!re_pfn_dlsym) { dlsym_init(); init_cuda_funcs(); }
    if (!sym) return re_pfn_dlsym(handle, sym);

    if (!strcmp(sym, "cuGetProcAddress"))       return (void*)cuGetProcAddress;
    if (!strcmp(sym, "cuGetProcAddress_v2"))    return (void*)cuGetProcAddress_v2;
    if (!strcmp(sym, "cuMemcpyHtoD_v2") || !strcmp(sym, "cuMemcpyHtoD"))
        return (void*)cuMemcpyHtoD_v2;
    if (!strcmp(sym, "cuMemcpyDtoH_v2") || !strcmp(sym, "cuMemcpyDtoH"))
        return (void*)cuMemcpyDtoH_v2;
    if (!strcmp(sym, "cuMemcpyHtoDAsync_v2") || !strcmp(sym, "cuMemcpyHtoDAsync"))
        return (void*)cuMemcpyHtoDAsync_v2;
    if (!strcmp(sym, "cuMemcpyDtoHAsync_v2") || !strcmp(sym, "cuMemcpyDtoHAsync"))
        return (void*)cuMemcpyDtoHAsync_v2;
    if (!strcmp(sym, "cuMemcpy"))               return (void*)cuMemcpy;
    if (!strcmp(sym, "cuMemcpyAsync"))          return (void*)cuMemcpyAsync;
    return re_pfn_dlsym(handle, sym);
}

#ifdef __cplusplus
}
#endif

__attribute__((destructor))
static void hook_lib_fini(void)
{
    long hs_c = __atomic_load_n(&g_htod_sync_count,  __ATOMIC_RELAXED);
    long hs_b = __atomic_load_n(&g_htod_sync_bytes,  __ATOMIC_RELAXED);
    long ha_c = __atomic_load_n(&g_htod_async_count, __ATOMIC_RELAXED);
    long ha_b = __atomic_load_n(&g_htod_async_bytes, __ATOMIC_RELAXED);
    long ds_c = __atomic_load_n(&g_dtoh_sync_count,  __ATOMIC_RELAXED);
    long ds_b = __atomic_load_n(&g_dtoh_sync_bytes,  __ATOMIC_RELAXED);
    long da_c = __atomic_load_n(&g_dtoh_async_count, __ATOMIC_RELAXED);
    long da_b = __atomic_load_n(&g_dtoh_async_bytes, __ATOMIC_RELAXED);
    long ga_c = __atomic_load_n(&g_generic_async_count, __ATOMIC_RELAXED);
    long gs_c = __atomic_load_n(&g_generic_sync_count,  __ATOMIC_RELAXED);

    fprintf(stderr,
        "\n[HOOK SUMMARY] pid=%d\n"
        "  HtoD sync:        %ld calls, %.2f MB\n"
        "  HtoD async:       %ld calls, %.2f MB\n"
        "  DtoH sync:        %ld calls, %.2f MB\n"
        "  DtoH async:       %ld calls, %.2f MB\n"
        "  Generic cuMemcpy:       %ld calls\n"
        "  Generic cuMemcpyAsync:  %ld calls\n"
        "  TOTAL HtoD: %ld calls, %.2f MB\n"
        "  TOTAL DtoH: %ld calls, %.2f MB\n",
        getpid(),
        hs_c, hs_b / 1024.0 / 1024.0,
        ha_c, ha_b / 1024.0 / 1024.0,
        ds_c, ds_b / 1024.0 / 1024.0,
        da_c, da_b / 1024.0 / 1024.0,
        gs_c, ga_c,
        hs_c + ha_c, (hs_b + ha_b) / 1024.0 / 1024.0,
        ds_c + da_c, (ds_b + da_b) / 1024.0 / 1024.0);
    fflush(stderr);
}
