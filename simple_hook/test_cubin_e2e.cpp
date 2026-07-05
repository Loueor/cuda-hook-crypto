// =============================================================================
// test_cubin_e2e.cpp — Phase 6 端到端测试
//
// 直接用 driver API 走完整链路:
//   cuInit → cuCtxCreate → cuModuleLoadData (我们加密) → cuModuleGetFunction
//     → cuMemAlloc → cuMemcpyHtoD → cuLaunchKernel (我们解密) → cuMemcpyDtoH
//
// 测试 3 个 kernel:
//   - simple_add(a, b, c, n):    c[i] = a[i] + b[i]   (无 callee)
//   - scale_by(data, factor, n): data[i] *= factor    (无 callee)
//   - use_helper(data, n):       data[i] = helper_square(data[i])
//                                (calls helper_square — 测 callgraph 解密)
//
// 通过 LD_PRELOAD=./libhook_sm_86.so 运行就走 hook 路径; 不 preload 走 baseline.
//
// 验证维度:
//   1. 数值结果正确  → 解密链路 work
//   2. SUMMARY 显示:
//        cubin_modules_loaded > 0
//        cubin_kernels_encrypted > 0
//        cubin_decrypt_first_triggers > 0
//        cubin_decrypt_first_metas > 0
//        cubin_bytes_encrypted > 0
//
// build: see Makefile.test_cubin_e2e
// =============================================================================

#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#define CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char* es = nullptr; \
        cuGetErrorString(_r, &es); \
        fprintf(stderr, "FATAL %s:%d: %s → CUresult=%d (%s)\n", \
                __FILE__, __LINE__, #call, (int)_r, es ? es : "?"); \
        return 1; \
    } \
} while(0)

#define N 1024

static int g_total = 0;
static int g_passed = 0;
static int g_failed = 0;

#define EXPECT_EQ(actual, expected, msg) do { \
    g_total++; \
    long _a = (long)(actual), _e = (long)(expected); \
    if (_a == _e) { g_passed++; \
        fprintf(stderr, "  ✓ %s (= %ld)\n", msg, _a); \
    } else { g_failed++; \
        fprintf(stderr, "  ✗ FAIL: %s  expected=%ld actual=%ld\n", msg, _e, _a); \
    } \
} while(0)

#define EXPECT_TRUE(cond, msg) do { \
    g_total++; \
    if (cond) { g_passed++; fprintf(stderr, "  ✓ %s\n", msg); } \
    else { g_failed++; fprintf(stderr, "  ✗ FAIL: %s  (at %s:%d)\n", \
                                msg, __FILE__, __LINE__); } \
} while(0)


// ─────────────────────────────────────────────────────────────────────────────
// 加载 fatbin 文件到内存
// ─────────────────────────────────────────────────────────────────────────────
static std::vector<uint8_t> slurp(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "FATAL: cannot open '%s' — did you build it via "
                        "Makefile.test_cubin?\n", path);
        return {};
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v(sz);
    fread(v.data(), 1, sz, f);
    fclose(f);
    return v;
}


// ─────────────────────────────────────────────────────────────────────────────
// Test 1: simple_add(a, b, c, n) - 无 callee
// ─────────────────────────────────────────────────────────────────────────────
static int test_simple_add(CUmodule mod)
{
    fprintf(stderr, "\n[TEST 1] simple_add(a, b, c, n) — no callees\n");

    CUfunction fn = nullptr;
    CHECK(cuModuleGetFunction(&fn, mod, "simple_add"));
    EXPECT_TRUE(fn != nullptr, "cuModuleGetFunction simple_add OK");

    // 准备数据: a[i]=i, b[i]=i*2, expected c[i] = a[i]+b[i] = 3i
    int h_a[N], h_b[N], h_c[N];
    for (int i = 0; i < N; ++i) { h_a[i] = i; h_b[i] = i * 2; h_c[i] = -1; }

    CUdeviceptr d_a, d_b, d_c;
    CHECK(cuMemAlloc(&d_a, N * sizeof(int)));
    CHECK(cuMemAlloc(&d_b, N * sizeof(int)));
    CHECK(cuMemAlloc(&d_c, N * sizeof(int)));
    CHECK(cuMemcpyHtoD(d_a, h_a, N * sizeof(int)));
    CHECK(cuMemcpyHtoD(d_b, h_b, N * sizeof(int)));

    int n = N;
    void* args[] = { &d_a, &d_b, &d_c, &n };
    CHECK(cuLaunchKernel(fn,
                         (N + 255) / 256, 1, 1,
                         256, 1, 1,
                         0, nullptr, args, nullptr));
    CHECK(cuCtxSynchronize());

    CHECK(cuMemcpyDtoH(h_c, d_c, N * sizeof(int)));
    cuMemFree(d_a); cuMemFree(d_b); cuMemFree(d_c);

    int ok = 1;
    int first_bad = -1;
    for (int i = 0; i < N; ++i) {
        if (h_c[i] != h_a[i] + h_b[i]) { ok = 0; first_bad = i; break; }
    }
    if (!ok) {
        fprintf(stderr, "    first mismatch at i=%d: got %d, want %d\n",
                first_bad, h_c[first_bad], h_a[first_bad] + h_b[first_bad]);
    }
    EXPECT_TRUE(ok, "simple_add output correct (all 1024 elements)");
    return 0;
}


// ─────────────────────────────────────────────────────────────────────────────
// Test 2: scale_by(data, factor, n) - 无 callee
// ─────────────────────────────────────────────────────────────────────────────
static int test_scale_by(CUmodule mod)
{
    fprintf(stderr, "\n[TEST 2] scale_by(data, factor, n) — no callees\n");

    CUfunction fn = nullptr;
    CHECK(cuModuleGetFunction(&fn, mod, "scale_by"));
    EXPECT_TRUE(fn != nullptr, "cuModuleGetFunction scale_by OK");

    float h_data[N];
    for (int i = 0; i < N; ++i) h_data[i] = (float)i;
    float factor = 2.5f;

    CUdeviceptr d_data;
    CHECK(cuMemAlloc(&d_data, N * sizeof(float)));
    CHECK(cuMemcpyHtoD(d_data, h_data, N * sizeof(float)));

    int n = N;
    void* args[] = { &d_data, &factor, &n };
    CHECK(cuLaunchKernel(fn,
                         (N + 255) / 256, 1, 1,
                         256, 1, 1,
                         0, nullptr, args, nullptr));
    CHECK(cuCtxSynchronize());

    float h_out[N];
    CHECK(cuMemcpyDtoH(h_out, d_data, N * sizeof(float)));
    cuMemFree(d_data);

    int ok = 1;
    int first_bad = -1;
    for (int i = 0; i < N; ++i) {
        float want = (float)i * factor;
        if (h_out[i] != want) { ok = 0; first_bad = i; break; }
    }
    if (!ok) {
        fprintf(stderr, "    first mismatch at i=%d: got %f, want %f\n",
                first_bad, h_out[first_bad], (float)first_bad * factor);
    }
    EXPECT_TRUE(ok, "scale_by output correct (all 1024 elements)");
    return 0;
}


// ─────────────────────────────────────────────────────────────────────────────
// Test 3: use_helper(data, n) → calls helper_square(x) = x*x
//          这是关键: 测 callgraph 闭包解密
// ─────────────────────────────────────────────────────────────────────────────
static int test_use_helper(CUmodule mod)
{
    fprintf(stderr, "\n[TEST 3] use_helper(data, n) — calls helper_square()\n");
    fprintf(stderr, "         ★ critical: tests callgraph closure decryption\n");

    CUfunction fn = nullptr;
    CHECK(cuModuleGetFunction(&fn, mod, "use_helper"));
    EXPECT_TRUE(fn != nullptr, "cuModuleGetFunction use_helper OK");

    int h_data[N];
    for (int i = 0; i < N; ++i) h_data[i] = i;

    CUdeviceptr d_data;
    CHECK(cuMemAlloc(&d_data, N * sizeof(int)));
    CHECK(cuMemcpyHtoD(d_data, h_data, N * sizeof(int)));

    int n = N;
    void* args[] = { &d_data, &n };
    CHECK(cuLaunchKernel(fn,
                         (N + 255) / 256, 1, 1,
                         256, 1, 1,
                         0, nullptr, args, nullptr));
    CHECK(cuCtxSynchronize());

    int h_out[N];
    CHECK(cuMemcpyDtoH(h_out, d_data, N * sizeof(int)));
    cuMemFree(d_data);

    int ok = 1;
    int first_bad = -1;
    for (int i = 0; i < N; ++i) {
        if (h_out[i] != i * i) { ok = 0; first_bad = i; break; }
    }
    if (!ok) {
        fprintf(stderr, "    first mismatch at i=%d: got %d, want %d\n",
                first_bad, h_out[first_bad], first_bad * first_bad);
    }
    EXPECT_TRUE(ok, "use_helper output correct (data[i] = i*i)");
    return 0;
}


// ─────────────────────────────────────────────────────────────────────────────
int main(int argc, char** argv)
{
    const char* path = (argc > 1) ? argv[1] : "test_kernel.fatbin";
    fprintf(stderr, "════════════════════════════════════════════════════\n");
    fprintf(stderr, "  Phase 6 e2e test — driver API load + launch\n");
    fprintf(stderr, "  fatbin: %s\n", path);
    fprintf(stderr, "  LD_PRELOAD: %s\n", getenv("LD_PRELOAD") ? getenv("LD_PRELOAD") : "(none)");
    fprintf(stderr, "════════════════════════════════════════════════════\n");

    auto fatbin = slurp(path);
    if (fatbin.empty()) return 1;
    fprintf(stderr, "loaded %zu bytes\n", fatbin.size());

    // CUDA init
    CHECK(cuInit(0));
    CUdevice dev;
    CHECK(cuDeviceGet(&dev, 0));
    char name[256];
    cuDeviceGetName(name, sizeof(name), dev);
    fprintf(stderr, "device: %s\n", name);

    CUcontext ctx;
    CHECK(cuCtxCreate(&ctx, 0, dev));

    // 加载 fatbin (driver 这里会让 cudart 调 cuModuleLoadData → 走我们 hook)
    CUmodule mod = nullptr;
    fprintf(stderr, "\n→ cuModuleLoadData (走 hook 加密链路)\n");
    CHECK(cuModuleLoadData(&mod, fatbin.data()));
    fprintf(stderr, "  → module=%p\n", mod);
    EXPECT_TRUE(mod != nullptr, "cuModuleLoadData returned module");

    // 跑 3 个 kernel
    test_simple_add(mod);
    test_scale_by(mod);
    test_use_helper(mod);

    cuModuleUnload(mod);
    cuCtxDestroy(ctx);

    fprintf(stderr, "\n════════════════════════════════════════════════════\n");
    fprintf(stderr, "  RESULT: %d / %d passed  (%d failed)\n",
            g_passed, g_total, g_failed);
    fprintf(stderr, "════════════════════════════════════════════════════\n");

    return (g_failed == 0) ? 0 : 1;
}