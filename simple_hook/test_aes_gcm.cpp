// =============================================================================
// test_aes_gcm.cpp - AES-128-GCM 加解密正确性测试
//
// 测试两个方向:
//   方向 A: CPU (OpenSSL) 加密 → GPU 解密 → 校验明文 & tag
//   方向 B: GPU 加密 → CPU (OpenSSL) 解密 → 校验明文 & tag
//
// 使用方法:
//   ./test_aes_gcm         # 跑常规 24 个 size (最大 4GB-1)
//   ./test_aes_gcm -big    # 额外跑 6GB (需要 12GB host RAM + 6GB VRAM)
//   ./test_aes_gcm -v      # 详细输出 (per-阶段耗时)
//
// 编译: 见 Makefile 的 test target
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <climits>
#include <cuda_runtime.h>
#include <openssl/evp.h>

// ─── hook 库 API (extern "C" 声明) ─────────────────────────────
extern "C" {
    void           hook_cuda_init(void);
    const uint8_t* hook_get_key(void);
    const uint8_t* hook_get_nonce(void);
    int hook_gpu_gcm_encrypt_stream(void* d_ptr, uint64_t len,
                                     const uint8_t* nonce,
                                     uint8_t* host_tag_out, void* stream);
    int hook_gpu_gcm_decrypt_stream(void* d_ptr, uint64_t len,
                                     const uint8_t* nonce,
                                     const uint8_t* h_tag_expected,
                                     uint8_t* host_ok_out, void* stream);
}

// ─── 工具宏 ─────────────────────────────────────────────────────
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "  [CUDA ERR] %s:%d %s -> %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        return false; \
    } \
} while(0)

static bool g_verbose = false;

// ─── 工具函数 ───────────────────────────────────────────────────

// 快速 PRNG: xorshift64 — 每秒 ~10GB 填充速度
static inline uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void fill_random(uint8_t* buf, uint64_t len, uint64_t seed)
{
    uint64_t state = seed | 1ull;  // 防止 zero state
    uint64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t v = xorshift64(&state);
        memcpy(buf + i, &v, 8);
    }
    if (i < len) {
        uint64_t v = xorshift64(&state);
        memcpy(buf + i, &v, len - i);
    }
}

// 派生 per-test 12 字节 nonce
static void make_nonce(uint8_t out[12], uint64_t test_id)
{
    memset(out, 0, 12);
    // 前 8 字节装 test_id (big-endian),后 4 字节留 0 (CTR 计数空间)
    for (int i = 0; i < 8; ++i)
        out[i] = (uint8_t)(test_id >> (56 - 8*i));
}

// OpenSSL GCM encrypt (分块版,支持 >2GB)
static bool openssl_gcm_encrypt(uint8_t* data, uint64_t len,
                                 const uint8_t* key, const uint8_t* nonce,
                                 uint8_t tag_out[16])
{
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return false;

    if (!EVP_EncryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, NULL, NULL) ||
        !EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL) ||
        !EVP_EncryptInit_ex(ctx, NULL, NULL, key, nonce)) {
        EVP_CIPHER_CTX_free(ctx);
        return false;
    }

    const uint64_t CHUNK = (1ULL << 30);  // 1 GB
    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > CHUNK) ? CHUNK : (len - off);
        int outl = 0;
        if (!EVP_EncryptUpdate(ctx, data + off, &outl, data + off, (int)cs)) {
            EVP_CIPHER_CTX_free(ctx);
            return false;
        }
        off += (uint64_t)outl;
    }
    uint8_t fbuf[16];
    int finl = 0;
    bool ok = EVP_EncryptFinal_ex(ctx, fbuf, &finl) &&
              EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag_out);
    EVP_CIPHER_CTX_free(ctx);
    return ok;
}

// OpenSSL GCM decrypt (分块版)
// 返回: 1 = 明文 + tag 都对, 0 = tag 不匹配, -1 = 内部错误
static int openssl_gcm_decrypt(uint8_t* data, uint64_t len,
                                const uint8_t* key, const uint8_t* nonce,
                                const uint8_t tag[16])
{
    EVP_CIPHER_CTX* ctx = EVP_CIPHER_CTX_new();
    if (!ctx) return -1;

    if (!EVP_DecryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, NULL, NULL) ||
        !EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL) ||
        !EVP_DecryptInit_ex(ctx, NULL, NULL, key, nonce)) {
        EVP_CIPHER_CTX_free(ctx);
        return -1;
    }

    const uint64_t CHUNK = (1ULL << 30);
    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > CHUNK) ? CHUNK : (len - off);
        int outl = 0;
        if (!EVP_DecryptUpdate(ctx, data + off, &outl, data + off, (int)cs)) {
            EVP_CIPHER_CTX_free(ctx);
            return -1;
        }
        off += (uint64_t)outl;
    }
    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, (void*)tag);
    uint8_t fbuf[16];
    int finl = 0;
    int rc = EVP_DecryptFinal_ex(ctx, fbuf, &finl);
    EVP_CIPHER_CTX_free(ctx);
    return (rc > 0) ? 1 : 0;
}

// 字节比对,返回首个不同处的偏移 (UINT64_MAX = 全等)
static uint64_t find_first_diff(const uint8_t* a, const uint8_t* b, uint64_t len)
{
    // 先按 8 字节快速扫描
    uint64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t va, vb;
        memcpy(&va, a + i, 8);
        memcpy(&vb, b + i, 8);
        if (va != vb) {
            // 找到 8 字节差异,定位到具体字节
            for (uint64_t k = i; k < i + 8; ++k)
                if (a[k] != b[k]) return k;
        }
    }
    for (; i < len; ++i)
        if (a[i] != b[i]) return i;
    return UINT64_MAX;
}

using clk = std::chrono::steady_clock;
static double ms_diff(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static double gbps(uint64_t bytes, double ms) {
    return ms > 0.0 ? (bytes / 1e9) / (ms / 1000.0) : 0.0;
}

// ─── 测试统计 ──────────────────────────────────────────────────
struct TestStats {
    double ms_cpu_op   = 0.0;  // CPU OpenSSL 操作
    double ms_h2d      = 0.0;  // host -> device
    double ms_gpu_op   = 0.0;  // GPU kernel (含 sync)
    double ms_d2h      = 0.0;  // device -> host
    double ms_compare  = 0.0;  // memcmp
};

// ─── 方向 A: CPU 加密 → GPU 解密 ───────────────────────────────
static int test_direction_A(uint64_t len, uint64_t test_id, TestStats* st)
{
    // 返回 1=PASS, 0=FAIL, -1=SKIP

    uint8_t* h_plain = (uint8_t*)malloc(len);
    uint8_t* h_work  = (uint8_t*)malloc(len);
    if (!h_plain || !h_work) {
        free(h_plain); free(h_work);
        fprintf(stderr, "  [A] SKIP: host malloc failed (need 2x %.2f GB)\n", len/1e9);
        return -1;
    }

    void* d_buf = nullptr;
    cudaError_t ae = cudaMalloc(&d_buf, len);
    if (ae != cudaSuccess) {
        free(h_plain); free(h_work);
        fprintf(stderr, "  [A] SKIP: cudaMalloc(%.2f GB) -> %s\n",
                len/1e9, cudaGetErrorString(ae));
        return -1;
    }

    fill_random(h_plain, len, 0x5A5A5A5Aull ^ test_id);
    memcpy(h_work, h_plain, len);

    const uint8_t* key = hook_get_key();
    uint8_t nonce[12];
    make_nonce(nonce, test_id);

    uint8_t tag[16] = {0};

    // 1. CPU encrypt (in-place on h_work)
    auto t0 = clk::now();
    if (!openssl_gcm_encrypt(h_work, len, key, nonce, tag)) {
        fprintf(stderr, "  [A] FAIL: OpenSSL encrypt error\n");
        free(h_plain); free(h_work); cudaFree(d_buf);
        return 0;
    }
    auto t1 = clk::now();
    st->ms_cpu_op = ms_diff(t0, t1);

    // 2. Upload ciphertext to GPU
    auto t2 = clk::now();
    CUDA_CHECK(cudaMemcpy(d_buf, h_work, len, cudaMemcpyHostToDevice));
    auto t3 = clk::now();
    st->ms_h2d = ms_diff(t2, t3);

    // 3. GPU decrypt + tag verify
    uint8_t ok = 0;
    auto t4 = clk::now();
    int rc = hook_gpu_gcm_decrypt_stream(d_buf, len, nonce, tag, &ok, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    auto t5 = clk::now();
    st->ms_gpu_op = ms_diff(t4, t5);

    if (rc != 0) {
        fprintf(stderr, "  [A] FAIL: hook_gpu_gcm_decrypt_stream rc=%d\n", rc);
        free(h_plain); free(h_work); cudaFree(d_buf);
        return 0;
    }
    if (ok != 1u) {
        fprintf(stderr, "  [A] FAIL: GPU tag verify mismatch (ok=%u)\n", ok);
        free(h_plain); free(h_work); cudaFree(d_buf);
        return 0;
    }

    // 4. Download decrypted plaintext
    auto t6 = clk::now();
    CUDA_CHECK(cudaMemcpy(h_work, d_buf, len, cudaMemcpyDeviceToHost));
    auto t7 = clk::now();
    st->ms_d2h = ms_diff(t6, t7);

    // 5. Compare with original
    auto t8 = clk::now();
    uint64_t diff = find_first_diff(h_plain, h_work, len);
    auto t9 = clk::now();
    st->ms_compare = ms_diff(t8, t9);

    free(h_plain); free(h_work); cudaFree(d_buf);

    if (diff != UINT64_MAX) {
        fprintf(stderr, "  [A] FAIL: plaintext mismatch at offset %llu\n",
                (unsigned long long)diff);
        return 0;
    }
    return 1;
}

// ─── 方向 B: GPU 加密 → CPU 解密 ───────────────────────────────
static int test_direction_B(uint64_t len, uint64_t test_id, TestStats* st)
{
    uint8_t* h_plain = (uint8_t*)malloc(len);
    uint8_t* h_work  = (uint8_t*)malloc(len);
    if (!h_plain || !h_work) {
        free(h_plain); free(h_work);
        fprintf(stderr, "  [B] SKIP: host malloc failed\n");
        return -1;
    }

    void* d_buf = nullptr;
    cudaError_t ae = cudaMalloc(&d_buf, len);
    if (ae != cudaSuccess) {
        free(h_plain); free(h_work);
        fprintf(stderr, "  [B] SKIP: cudaMalloc -> %s\n", cudaGetErrorString(ae));
        return -1;
    }

    fill_random(h_plain, len, 0xA5A5A5A5ull ^ test_id);

    const uint8_t* key = hook_get_key();
    uint8_t nonce[12];
    // 方向 B 用不同 nonce,避免和方向 A 共享 (key, nonce) 对
    make_nonce(nonce, test_id ^ 0xDEADBEEFull);

    // 1. Upload plaintext to GPU
    auto t0 = clk::now();
    CUDA_CHECK(cudaMemcpy(d_buf, h_plain, len, cudaMemcpyHostToDevice));
    auto t1 = clk::now();
    st->ms_h2d = ms_diff(t0, t1);

    // 2. GPU encrypt
    uint8_t tag[16] = {0};
    auto t2 = clk::now();
    int rc = hook_gpu_gcm_encrypt_stream(d_buf, len, nonce, tag, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    auto t3 = clk::now();
    st->ms_gpu_op = ms_diff(t2, t3);

    if (rc != 0) {
        fprintf(stderr, "  [B] FAIL: hook_gpu_gcm_encrypt_stream rc=%d\n", rc);
        free(h_plain); free(h_work); cudaFree(d_buf);
        return 0;
    }

    // 3. Download ciphertext
    auto t4 = clk::now();
    CUDA_CHECK(cudaMemcpy(h_work, d_buf, len, cudaMemcpyDeviceToHost));
    auto t5 = clk::now();
    st->ms_d2h = ms_diff(t4, t5);

    // 4. CPU OpenSSL decrypt + verify tag
    auto t6 = clk::now();
    int verify = openssl_gcm_decrypt(h_work, len, key, nonce, tag);
    auto t7 = clk::now();
    st->ms_cpu_op = ms_diff(t6, t7);

    if (verify < 0) {
        fprintf(stderr, "  [B] FAIL: OpenSSL decrypt error\n");
        free(h_plain); free(h_work); cudaFree(d_buf);
        return 0;
    }
    if (verify == 0) {
        fprintf(stderr, "  [B] FAIL: OpenSSL tag verify failed "
                "(GPU 算出的 tag 不被 OpenSSL 认可)\n");
        free(h_plain); free(h_work); cudaFree(d_buf);
        return 0;
    }

    // 5. Compare decrypted plaintext with original
    auto t8 = clk::now();
    uint64_t diff = find_first_diff(h_plain, h_work, len);
    auto t9 = clk::now();
    st->ms_compare = ms_diff(t8, t9);

    free(h_plain); free(h_work); cudaFree(d_buf);

    if (diff != UINT64_MAX) {
        fprintf(stderr, "  [B] FAIL: plaintext mismatch at offset %llu\n",
                (unsigned long long)diff);
        return 0;
    }
    return 1;
}

// ─── 测试规模列表 ───────────────────────────────────────────────
struct TestCase {
    uint64_t    len;
    const char* name;
};

#define KB(x)  ((uint64_t)(x) * 1024ull)
#define MB(x)  ((uint64_t)(x) * 1024ull * 1024ull)
#define GB(x)  ((uint64_t)(x) * 1024ull * 1024ull * 1024ull)

static const TestCase TEST_CASES[] = {
    // ── 边界 / 微小数据 ──
    { 1,             "1 B" },
    { 15,            "15 B" },
    { 16,            "16 B  (= 1 AES block)" },
    { 17,            "17 B" },
    { 31,            "31 B" },
    { 32,            "32 B  (= 2 AES blocks)" },
    { 64,            "64 B" },
    { 1023,          "1023 B" },
    { 1024,          "1 KB  (= chunk boundary)" },
    { 1025,          "1 KB + 1" },

    // ── 跨 single-warp 阈值 (SINGLE_WARP_THRESHOLD = 16KB) ──
    { KB(16) - 1,    "16 KB - 1  (single-warp 上限)" },
    { KB(16),        "16 KB  (multi-block 起点)" },
    { KB(16) + 1,    "16 KB + 1" },

    // ── 跨 combine layer 0 (32 chunks * 1KB = 32KB) ──
    { KB(32) - 1,    "32 KB - 1" },
    { KB(32),        "32 KB  (~ layer 1 起点)" },
    { KB(32) + 1,    "32 KB + 1" },

    // ── 跨 combine layer 1 (32^2 * 1KB = 1MB) ──
    { MB(1),         "1 MB" },
    { MB(1) + 17,    "1 MB + 17  (r > 0)" },

    // ── 中等规模 (跨 layer 2 = 32MB) ──
    { MB(16),        "16 MB" },
    { MB(64) + 333,  "64 MB + 333  (r > 0)" },
    { MB(256),       "256 MB" },

    // ── 大规模 (跨 layer 3 = 1GB) ──
    { GB(1),         "1 GB" },
    { GB(2),         "2 GB" },
    { GB(4) - 1,     "4 GB - 1  (uint32_t 旧上限)" },

    // ── 6 GB (默认跳过, 加 -big 启用) ──
    { GB(6),         "6 GB" },
};

static const size_t NUM_CASES        = sizeof(TEST_CASES) / sizeof(TEST_CASES[0]);
static const size_t BIG_CASE_INDEX   = NUM_CASES - 1;  // 最后一个是 6GB

// ─── 报告打印 ───────────────────────────────────────────────────
static const char* result_str(int rc)
{
    if (rc == 1)  return "\033[32mPASS\033[0m";   // green
    if (rc == 0)  return "\033[31mFAIL\033[0m";   // red
    return            "\033[33mSKIP\033[0m";      // yellow
}

// ─── main ──────────────────────────────────────────────────────
int main(int argc, char** argv)
{
    bool run_big = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-big")  || !strcmp(argv[i], "--big"))     run_big = true;
        if (!strcmp(argv[i], "-v")    || !strcmp(argv[i], "--verbose")) g_verbose = true;
        if (!strcmp(argv[i], "-h")    || !strcmp(argv[i], "--help")) {
            printf("Usage: %s [-big] [-v]\n", argv[0]);
            printf("  -big    包含 6GB 测试 (需要 ~12GB host RAM + 6GB VRAM)\n");
            printf("  -v      详细输出每阶段耗时\n");
            return 0;
        }
    }

    printf("==================================================================\n");
    printf("  AES-128-GCM 加解密正确性测试\n");
    printf("  方向 A: CPU(OpenSSL) 加密 → GPU 解密 → 比对明文 & tag\n");
    printf("  方向 B: GPU 加密 → CPU(OpenSSL) 解密 → 比对明文 & tag\n");
    printf("==================================================================\n");

    // GPU 信息
    int dev = 0;
    cudaDeviceProp prop = {};
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        printf("  GPU: %s  VRAM: %.2f / %.2f GB free  SM: %d.%d\n",
               prop.name, free_b/1e9, total_b/1e9, prop.major, prop.minor);
    }

    // 初始化 hook 的 GPU 端 (key expansion, H powers, etc.)
    printf("  Initializing hook GPU state...\n");
    hook_cuda_init();

    size_t end_idx = run_big ? NUM_CASES : BIG_CASE_INDEX;
    printf("  Running %zu cases%s\n", end_idx,
           run_big ? " (含 6GB)" : " (跳过 6GB; 加 -big 启用)");
    printf("------------------------------------------------------------------\n");

    int n_total = 0, n_pass = 0, n_fail = 0, n_skip = 0;
    int first_fail_idx = -1;

    for (size_t i = 0; i < end_idx; ++i) {
        const TestCase& tc = TEST_CASES[i];
        printf("[%2zu] %-32s  len=%llu\n",
               i, tc.name, (unsigned long long)tc.len);

        TestStats sA = {}, sB = {};
        int rA = test_direction_A(tc.len, i * 2 + 1, &sA);
        int rB = test_direction_B(tc.len, i * 2 + 2, &sB);

        printf("     A %s   cpu_enc=%6.1fms (%5.2f GB/s)  "
               "h2d=%5.1fms  gpu_dec=%6.1fms (%5.2f GB/s)  d2h=%5.1fms\n",
               result_str(rA),
               sA.ms_cpu_op, gbps(tc.len, sA.ms_cpu_op),
               sA.ms_h2d,
               sA.ms_gpu_op, gbps(tc.len, sA.ms_gpu_op),
               sA.ms_d2h);
        printf("     B %s   h2d=%5.1fms  gpu_enc=%6.1fms (%5.2f GB/s)  "
               "d2h=%5.1fms  cpu_dec=%6.1fms (%5.2f GB/s)\n",
               result_str(rB),
               sB.ms_h2d,
               sB.ms_gpu_op, gbps(tc.len, sB.ms_gpu_op),
               sB.ms_d2h,
               sB.ms_cpu_op, gbps(tc.len, sB.ms_cpu_op));

        if (g_verbose) {
            printf("        cmp_A=%.1fms  cmp_B=%.1fms\n",
                   sA.ms_compare, sB.ms_compare);
        }

        n_total += 2;
        if (rA == 1)        n_pass++;
        else if (rA == 0) { n_fail++; if (first_fail_idx < 0) first_fail_idx = (int)i; }
        else                n_skip++;
        if (rB == 1)        n_pass++;
        else if (rB == 0) { n_fail++; if (first_fail_idx < 0) first_fail_idx = (int)i; }
        else                n_skip++;

        fflush(stdout);
    }

    printf("==================================================================\n");
    printf("  TOTAL: %d   \033[32mPASS\033[0m: %d   \033[31mFAIL\033[0m: %d   "
           "\033[33mSKIP\033[0m: %d\n",
           n_total, n_pass, n_fail, n_skip);
    if (first_fail_idx >= 0) {
        printf("  首个失败的 case 索引: [%d] %s\n",
               first_fail_idx, TEST_CASES[first_fail_idx].name);
    }
    printf("==================================================================\n");

    return n_fail > 0 ? 1 : 0;
}
