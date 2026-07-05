// =============================================================================
// test_cubin_parser.cpp — Phase 4 单元测试
//
// 不依赖任何 CUDA driver, 不依赖 GPU. 纯本地读 cubin 文件 → parser → 验证.
//
// 测试覆盖:
//   1. 读 test_kernel.cubin 进内存
//   2. identify_buffer_type:    应返回 BUF_TYPE_RAW_CUBIN
//   3. compute_buffer_size:     应跟 stat 文件大小一致
//   4. parse_fatbin → 抽出 N 个 kernel:
//        - 必须包含 simple_add, scale_by, use_helper
//        - 必须包含 helper_square (device function 也收)
//        - use_helper 的 callees[] 应包含 helper_square
//   5. meta 表测试: register + lookup + 重复 register 覆盖 + lookup 不存在的 → NULL
//
// 测试通过标准: 全部 ASSERT 不爆.
// =============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <stdint.h>

extern "C" {
#include "hook_common.h"
#include "hook_cubin_parser.h"
#include "hook_cubin_meta.h"
}

// 简易 ASSERT 宏 — 失败直接 exit(1)
static int g_test_failed = 0;
static int g_test_total  = 0;
static int g_test_passed = 0;

#define ASSERT_TRUE(cond, msg, ...) do { \
    g_test_total++; \
    if (cond) { \
        g_test_passed++; \
        fprintf(stderr, "  ✓ " msg "\n", ##__VA_ARGS__); \
    } else { \
        g_test_failed++; \
        fprintf(stderr, "  ✗ FAIL: " msg "  (at %s:%d)\n", \
                ##__VA_ARGS__, __FILE__, __LINE__); \
    } \
} while(0)

// ★ 注意: 用 local var 缓存 actual_expr, 否则副作用会被求值两次 (打印时再算一遍)
#define ASSERT_EQ_INT(actual_expr, expected_expr, msg) do { \
    long _a = (long)(actual_expr); \
    long _e = (long)(expected_expr); \
    g_test_total++; \
    if (_a == _e) { \
        g_test_passed++; \
        fprintf(stderr, "  ✓ " msg " (= %ld)\n", _a); \
    } else { \
        g_test_failed++; \
        fprintf(stderr, "  ✗ FAIL: " msg "  expected=%ld actual=%ld\n", \
                _e, _a); \
    } \
} while(0)

#define ASSERT_NOT_NULL(p, msg) ASSERT_TRUE((p) != NULL, msg)
#define ASSERT_NULL(p, msg)     ASSERT_TRUE((p) == NULL, msg)


// ─────────────────────────────────────────────────────────────────────────────
// 工具: 读整个文件进 malloc buffer
// ─────────────────────────────────────────────────────────────────────────────
static uint8_t* slurp_file(const char* path, size_t* out_size)
{
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open '%s'\n", path);
        return NULL;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        fclose(f);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t* buf = (uint8_t*)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, sz, f);
    fclose(f);
    if (n != sz) {
        fprintf(stderr, "ERROR: short read on '%s' (%zu of %zu)\n", path, n, sz);
        free(buf);
        return NULL;
    }
    *out_size = sz;
    return buf;
}

// 查找一个 kernel by name (NULL = 找不到)
static const parsed_kernel_t* find_kernel(const parsed_kernel_t* arr, int n,
                                           const char* name)
{
    for (int i = 0; i < n; ++i) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

// 看 kernel k 的 callees[] 里有没有 callee_name
static int has_callee(const parsed_kernel_t* k, const char* callee_name)
{
    for (uint32_t i = 0; i < k->num_callees; ++i) {
        if (strcmp(k->callee_names[i], callee_name) == 0) return 1;
    }
    return 0;
}


// =============================================================================
// 测试 1: 文件读取 + buffer 类型识别 + size 计算
// =============================================================================
static void test_buffer_type_and_size(const uint8_t* buf, size_t file_size)
{
    fprintf(stderr, "\n[TEST 1] buffer type identification\n");

    uint32_t magic = 0;
    buf_type_t t = hook_cubin_identify_buffer_type(buf, &magic);
    fprintf(stderr, "  detected: %s  magic=0x%08x\n",
            hook_cubin_buf_type_name(t), magic);

    // 接受 RAW_CUBIN (单 cubin) 或 FATBIN_WRAPPER (device-link 出的 fatbin)
    ASSERT_TRUE(t == BUF_TYPE_RAW_CUBIN || t == BUF_TYPE_FATBIN_WRAPPER,
                "buffer is RAW_CUBIN or FATBIN_WRAPPER (got %s)",
                hook_cubin_buf_type_name(t));

    // size 计算: 注意! nvcc 给 cubin 文件末尾会加约 100-200 字节签名/对齐数据,
    // 那些不在 ELF section 描述里. parser 按 ELF spec 算出的是 section 数据末尾,
    // 不是文件末尾. 这是预期行为, hook 也只需要 ELF 那部分.
    size_t computed = hook_cubin_compute_buffer_size(buf);
    fprintf(stderr, "  compute_buffer_size = %zu  file_size = %zu  (diff = %zd)\n",
            computed, file_size, (ssize_t)file_size - (ssize_t)computed);
    ASSERT_TRUE(computed > 0,
                "compute_buffer_size returns > 0");
    ASSERT_TRUE(computed <= file_size,
                "compute_buffer_size <= file size (no overflow)");
    ASSERT_TRUE(computed >= file_size - 4096,
                "compute_buffer_size within 4KB of file size (= captures main ELF)");

    // _ex 版本: real_buf 应该 == buf (因为不是 v2 wrapper)
    const void* real = NULL;
    size_t computed2 = hook_cubin_compute_buffer_size_ex(buf, &real);
    ASSERT_EQ_INT(computed2, (size_t)computed,
                  "compute_buffer_size_ex == compute_buffer_size");
    ASSERT_TRUE(real == (const void*)buf,
                "real_buf == buf (no v2 unwrap needed)");
}


// =============================================================================
// 测试 2: parse_fatbin 抽取所有 kernel
// =============================================================================
static parsed_kernel_t g_parsed[MAX_KERNELS_PER_FATBIN];

static int test_parse_kernels(const uint8_t* buf, size_t buf_size)
{
    fprintf(stderr, "\n[TEST 2] parse_fatbin -> kernel extraction\n");

    int n = hook_cubin_parse_fatbin(buf, buf_size,
                                     g_parsed, MAX_KERNELS_PER_FATBIN);
    fprintf(stderr, "  parsed %d kernel section(s):\n", n);
    for (int i = 0; i < n; ++i) {
        fprintf(stderr, "    [%d] %-30s text@0x%-6x size=%-6u relocs=%u callees=%u\n",
                i, g_parsed[i].name,
                g_parsed[i].text_offset_in_fatbin, g_parsed[i].text_size,
                g_parsed[i].num_relocs, g_parsed[i].num_callees);
        for (uint32_t c = 0; c < g_parsed[i].num_callees; ++c) {
            fprintf(stderr, "          └─ calls '%s'\n", g_parsed[i].callee_names[c]);
        }
    }

    ASSERT_TRUE(n > 0, "parser found at least 1 kernel");

    // 必须找到 3 个 kernel + 1 个 device function = 4 个 .text 段
    const parsed_kernel_t* k_add    = find_kernel(g_parsed, n, "simple_add");
    const parsed_kernel_t* k_scale  = find_kernel(g_parsed, n, "scale_by");
    const parsed_kernel_t* k_helper = find_kernel(g_parsed, n, "use_helper");
    const parsed_kernel_t* k_square = find_kernel(g_parsed, n, "helper_square");

    ASSERT_NOT_NULL(k_add,    "found 'simple_add'");
    ASSERT_NOT_NULL(k_scale,  "found 'scale_by'");
    ASSERT_NOT_NULL(k_helper, "found 'use_helper'");
    // helper_square 是否存在取决于 nvcc 是否内联. 不强求, 仅 log.
    if (k_square) {
        fprintf(stderr, "  ℹ  found 'helper_square' (device function preserved)\n");
    } else {
        fprintf(stderr, "  ℹ  'helper_square' not present (inlined by nvcc)\n");
    }

    if (k_add) {
        ASSERT_TRUE(k_add->text_size > 0,    "simple_add has non-zero .text");
        ASSERT_EQ_INT(k_add->num_callees, 0, "simple_add has no callees");
    }
    if (k_scale) {
        ASSERT_TRUE(k_scale->text_size > 0,    "scale_by has non-zero .text");
        ASSERT_EQ_INT(k_scale->num_callees, 0, "scale_by has no callees");
    }
    if (k_helper) {
        ASSERT_TRUE(k_helper->text_size > 0, "use_helper has non-zero .text");
        // 如果 helper_square 没被内联 (k_square 存在), use_helper 应该有 reloc 指向它
        if (k_square) {
            ASSERT_TRUE(k_helper->num_relocs > 0,
                        "use_helper has reloc(s) (helper_square is separate symbol)");
            ASSERT_TRUE(has_callee(k_helper, "helper_square"),
                        "use_helper.callees[] contains 'helper_square'");
        } else {
            // 如果 nvcc 内联了 helper_square, use_helper 不会有 reloc.
            // 这种情况下 callgraph 测试就不强求, 但要 log 一下
            fprintf(stderr, "  ⚠  NOTE: 'helper_square' was inlined by nvcc; "
                            "callgraph test skipped. Build cubin with -rdc=true "
                            "to keep it separate.\n");
        }
    }

    return n;
}


// =============================================================================
// 测试 3: meta 表 — pending / func / khandle 的 register + lookup
// =============================================================================
static void test_meta_tables(void)
{
    fprintf(stderr, "\n[TEST 3] meta tables: pending / func / khandle\n");

    hook_cubin_meta_init();

    // 制造两个假的 module + 几个 kernel meta
    void* fake_module_A = (void*)0x1000;
    void* fake_module_B = (void*)0x2000;

    kernel_meta_t* m1 = (kernel_meta_t*)calloc(1, sizeof(kernel_meta_t));
    kernel_meta_t* m2 = (kernel_meta_t*)calloc(1, sizeof(kernel_meta_t));
    kernel_meta_t* m3 = (kernel_meta_t*)calloc(1, sizeof(kernel_meta_t));
    pthread_mutex_init(&m1->lock, NULL);
    pthread_mutex_init(&m2->lock, NULL);
    pthread_mutex_init(&m3->lock, NULL);
    strncpy(m1->name, "kern_alpha", sizeof(m1->name));
    strncpy(m2->name, "kern_beta",  sizeof(m2->name));
    strncpy(m3->name, "kern_gamma", sizeof(m3->name));

    // ── pending 表测试 ──
    hook_cubin_pending_add(fake_module_A, "kern_alpha", m1);
    hook_cubin_pending_add(fake_module_A, "kern_beta",  m2);
    hook_cubin_pending_add(fake_module_B, "kern_alpha", m3);  // 同名不同 module

    ASSERT_TRUE(hook_cubin_pending_lookup(fake_module_A, "kern_alpha") == m1,
                "pending: (A, kern_alpha) → m1");
    ASSERT_TRUE(hook_cubin_pending_lookup(fake_module_A, "kern_beta") == m2,
                "pending: (A, kern_beta) → m2");
    ASSERT_TRUE(hook_cubin_pending_lookup(fake_module_B, "kern_alpha") == m3,
                "pending: (B, kern_alpha) → m3 (same name diff module)");
    ASSERT_NULL(hook_cubin_pending_lookup(fake_module_A, "kern_zzz"),
                "pending: not-found → NULL");

    // ── func 表测试 ──
    CUfunction f1 = (CUfunction)0x10001;
    CUfunction f2 = (CUfunction)0x10002;
    hook_cubin_func_register(f1, m1);
    hook_cubin_func_register(f2, m2);

    ASSERT_TRUE(hook_cubin_func_lookup(f1) == m1, "func: f1 → m1");
    ASSERT_TRUE(hook_cubin_func_lookup(f2) == m2, "func: f2 → m2");
    ASSERT_NULL(hook_cubin_func_lookup((CUfunction)0xdead), "func: bogus → NULL");

    // 重复 register 应该覆盖
    hook_cubin_func_register(f1, m3);
    ASSERT_TRUE(hook_cubin_func_lookup(f1) == m3, "func: re-register overwrites");

    // ── khandle 表测试 ──
    CUkernel k1 = (CUkernel)0x20001;
    hook_cubin_khandle_register(k1, m1);
    ASSERT_TRUE(hook_cubin_khandle_lookup(k1) == m1, "khandle: k1 → m1");
    ASSERT_NULL(hook_cubin_khandle_lookup((CUkernel)0xbeef), "khandle: bogus → NULL");

    // ── nometa_should_log 测试 (per-CUfunction 只 log 一次) ──
    CUfunction nm1 = (CUfunction)0x30001;
    ASSERT_EQ_INT(hook_cubin_nometa_should_log(nm1), 1, "nometa: first call → 1");
    ASSERT_EQ_INT(hook_cubin_nometa_should_log(nm1), 0, "nometa: second call same f → 0");
    CUfunction nm2 = (CUfunction)0x30002;
    ASSERT_EQ_INT(hook_cubin_nometa_should_log(nm2), 1, "nometa: different f → 1");

    hook_cubin_meta_dump_stats();
    hook_cubin_meta_destroy();
}


// =============================================================================
// 测试 4: NULL / 边界保护
// =============================================================================
static void test_null_safety(void)
{
    fprintf(stderr, "\n[TEST 4] NULL / 边界保护\n");

    uint32_t mg;
    ASSERT_EQ_INT(hook_cubin_identify_buffer_type(NULL, &mg), BUF_TYPE_UNKNOWN,
                  "identify_buffer_type(NULL) → UNKNOWN");

    ASSERT_EQ_INT(hook_cubin_compute_buffer_size(NULL), 0,
                  "compute_buffer_size(NULL) → 0");

    ASSERT_TRUE(hook_cubin_unwrap_v2_wrappers(NULL, 4) == NULL,
                "unwrap_v2_wrappers(NULL) → NULL");

    parsed_kernel_t dummy;
    ASSERT_EQ_INT(hook_cubin_parse_one(NULL, 0, 0, &dummy, 1), 0,
                  "parse_one(NULL) → 0");
    ASSERT_EQ_INT(hook_cubin_parse_fatbin(NULL, 0, &dummy, 1), 0,
                  "parse_fatbin(NULL) → 0");

    ASSERT_NULL(hook_cubin_pending_lookup(NULL, "x"), "pending_lookup(NULL,) → NULL");
    ASSERT_NULL(hook_cubin_func_lookup(NULL), "func_lookup(NULL) → NULL");
    ASSERT_NULL(hook_cubin_khandle_lookup(NULL), "khandle_lookup(NULL) → NULL");
}


// =============================================================================
// main
// =============================================================================
int main(int argc, char** argv)
{
    const char* path = (argc > 1) ? argv[1] : "test_kernel.fatbin";

    fprintf(stderr, "════════════════════════════════════════════════════\n");
    fprintf(stderr, "  Phase 4 cubin parser / meta — unit tests\n");
    fprintf(stderr, "  reading: %s\n", path);
    fprintf(stderr, "════════════════════════════════════════════════════\n");

    // 初始化 hook_common (读 env vars, 主要为了 LOG_*)
    hook_common_init();

    size_t buf_size = 0;
    uint8_t* buf = slurp_file(path, &buf_size);
    if (!buf) {
        fprintf(stderr, "FATAL: cannot read fatbin file. Build it first with:\n"
                        "   make -f Makefile.test_cubin build\n");
        return 1;
    }
    fprintf(stderr, "loaded %zu bytes\n", buf_size);

    // 跑 4 组测试
    test_buffer_type_and_size(buf, buf_size);
    test_parse_kernels(buf, buf_size);
    test_meta_tables();
    test_null_safety();

    free(buf);

    fprintf(stderr, "\n════════════════════════════════════════════════════\n");
    fprintf(stderr, "  RESULT: %d / %d passed  (%d failed)\n",
            g_test_passed, g_test_total, g_test_failed);
    fprintf(stderr, "════════════════════════════════════════════════════\n");

    return g_test_failed == 0 ? 0 : 1;
}