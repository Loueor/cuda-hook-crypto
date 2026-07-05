// =============================================================================
// hook_dispatch.c — 派发器实现
//
// 三件事:
//   1. 维护一个符号注册表, 模块通过 hook_register_symbol 填进来
//   2. 拦截 cuGetProcAddress 系列, libcuda 内部派发会被它路由过来
//   3. 拦截 dlsym, 应用直接用 dlsym 拿符号也会被路由过来
//
// 命中规则:
//   - 符号名一致 → *real_storage = 原真函数; 返回 hook_fn 给调用方
//   - 没有命中 → 原样返回真函数 (拦截不破坏行为)
// =============================================================================

#include "hook_common.h"
#include "hook_dispatch.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOG_MODULE     "DISPATCH"
#define LOG_MODULE_BIT LOG_MODULE_COMMON


// ─────────────────────────────────────────────────────────────────
// CUDA cuGetProcAddress 类型 (v1 / v2)
// ─────────────────────────────────────────────────────────────────
typedef CUresult (*cuGetProcAddress_v1_func)(const char*, void**, int, cuuint64_t);
typedef CUresult (*cuGetProcAddress_v2_func)(const char*, void**, int, cuuint64_t,
                                              CUdriverProcAddressQueryResult*);

static cuGetProcAddress_v1_func real_cuGetProcAddr_v1 = NULL;
static cuGetProcAddress_v2_func real_cuGetProcAddr_v2 = NULL;


// ─────────────────────────────────────────────────────────────────
// 符号注册表 (固定大小数组, 简单线性查找; 注册符号通常 < 30 个)
// ─────────────────────────────────────────────────────────────────
#define MAX_REGISTERED_SYMBOLS 64

typedef struct {
    const char* name;
    void**      real_storage;
    void*       hook_fn;
} symbol_entry_t;

static symbol_entry_t g_symbols[MAX_REGISTERED_SYMBOLS];
static int            g_symbol_count = 0;


void hook_register_symbol(const char* name, void** real_storage, void* hook_fn)
{
    if (!name || !real_storage || !hook_fn) {
        LOG_E("hook_register_symbol: NULL arg (name=%p real=%p hook=%p)",
              name, (void*)real_storage, hook_fn);
        return;
    }
    if (g_symbol_count >= MAX_REGISTERED_SYMBOLS) {
        LOG_E("registry full, cannot register '%s' (max=%d)",
              name, MAX_REGISTERED_SYMBOLS);
        return;
    }

    // 重复注册检测 (后注册的覆盖)
    for (int i = 0; i < g_symbol_count; ++i) {
        if (strcmp(g_symbols[i].name, name) == 0) {
            LOG_W("symbol '%s' already registered (old=%p, new=%p), overwriting",
                  name, g_symbols[i].hook_fn, hook_fn);
            g_symbols[i].real_storage = real_storage;
            g_symbols[i].hook_fn      = hook_fn;
            return;
        }
    }

    g_symbols[g_symbol_count].name         = name;
    g_symbols[g_symbol_count].real_storage = real_storage;
    g_symbols[g_symbol_count].hook_fn      = hook_fn;
    g_symbol_count++;
    __atomic_fetch_add(&g_hook_stats.dispatch_symbols_registered, 1,
                       __ATOMIC_RELAXED);
    LOG_D("registered: %-30s -> hook=%p", name, hook_fn);
}


// ─────────────────────────────────────────────────────────────────
// 前向声明 — maybe_replace_symbol 要用到的 (函数在下面才定义)
// ─────────────────────────────────────────────────────────────────
CUresult cuGetProcAddress(const char* sym, void** pfn,
                           int ver, cuuint64_t flags);
CUresult cuGetProcAddress_v2(const char* sym, void** pfn,
                              int ver, cuuint64_t flags,
                              CUdriverProcAddressQueryResult* st);


// 查找注册表; 命中则替换 *pfn, 返回 1; 未命中返回 0
static int maybe_replace_symbol(const char* sym, void** pfn)
{
    if (!pfn || !*pfn || !sym) return 0;

    // ★★★ 关键: cuGetProcAddress 自己被查询时, 必须也替换!
    //         否则 libcudart 拿到 libcuda 的真指针后, 后续所有 cuXxx 查询
    //         都从那个真指针走, 彻底绕过我们的 hook.
    //         (OLD 代码的关键 trick, 在 split 改造里被遗漏)
    if (!strcmp(sym, "cuGetProcAddress")) {
        LOG_D("[REPLACE] cuGetProcAddress  real=%p  hook=%p",
              *pfn, (void*)cuGetProcAddress);
        *pfn = (void*)cuGetProcAddress;
        __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1,
                           __ATOMIC_RELAXED);
        return 1;
    }
    if (!strcmp(sym, "cuGetProcAddress_v2")) {
        LOG_D("[REPLACE] cuGetProcAddress_v2  real=%p  hook=%p",
              *pfn, (void*)cuGetProcAddress_v2);
        *pfn = (void*)cuGetProcAddress_v2;
        __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1,
                           __ATOMIC_RELAXED);
        return 1;
    }

    for (int i = 0; i < g_symbol_count; ++i) {
        if (strcmp(sym, g_symbols[i].name) == 0) {
            LOG_D("[REPLACE] %s  real=%p  hook=%p",
                  sym, *pfn, g_symbols[i].hook_fn);
            *g_symbols[i].real_storage = *pfn;
            *pfn = g_symbols[i].hook_fn;
            __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1,
                               __ATOMIC_RELAXED);
            return 1;
        }
    }
    return 0;
}


// =============================================================================
// cuGetProcAddress 系列 — 我们自己版本 (内部用)
// =============================================================================

CUresult my_cuGetProcAddress_v1(const char* sym, void** pfn,
                                 int ver, cuuint64_t flags)
{
    __atomic_fetch_add(&g_hook_stats.dispatch_cugetproc_calls, 1,
                       __ATOMIC_RELAXED);

    // 诊断 log: 默认关闭, 跑 HOOK_LOG_LEVEL=debug 可查每次调用入参
    LOG_D("[CGP_v1 ENTER] sym=%s ver=%d flags=0x%lx pfn=%p",
          sym ? sym : "(null)", ver, (unsigned long)flags, (void*)pfn);

    if (!real_cuGetProcAddr_v1) {
        LOG_E("my_cuGetProcAddress_v1: real not resolved");
        return (CUresult)-1;
    }
    CUresult r = real_cuGetProcAddr_v1(sym, pfn, ver, flags);

    LOG_D("[CGP_v1 RETURN] sym=%s r=%d *pfn=%p",
          sym ? sym : "(null)", (int)r,
          (pfn && r == 0) ? *pfn : (void*)0xDEADBEEF);

    if (r == 0 && pfn) {
        if (sym) maybe_replace_symbol(sym, pfn);
    }
    return r;
}

CUresult my_cuGetProcAddress_v2(const char* sym, void** pfn,
                                 int ver, cuuint64_t flags,
                                 CUdriverProcAddressQueryResult* st)
{
    __atomic_fetch_add(&g_hook_stats.dispatch_cugetproc_calls, 1,
                       __ATOMIC_RELAXED);

    LOG_D("[CGP_v2 ENTER] sym=%s ver=%d flags=0x%lx pfn=%p st=%p",
          sym ? sym : "(null)", ver, (unsigned long)flags,
          (void*)pfn, (void*)st);

    if (!real_cuGetProcAddr_v2) {
        // fallback: 用 v1
        if (real_cuGetProcAddr_v1) {
            return my_cuGetProcAddress_v1(sym, pfn, ver, flags);
        }
        LOG_E("my_cuGetProcAddress_v2: real not resolved (v1 also not)");
        return (CUresult)-1;
    }

    CUresult r = real_cuGetProcAddr_v2(sym, pfn, ver, flags, st);

    LOG_D("[CGP_v2 RETURN] sym=%s r=%d *pfn=%p st=%d",
          sym ? sym : "(null)", (int)r,
          (pfn && r == 0) ? *pfn : (void*)0xDEADBEEF,
          st ? (int)*st : -999);

    if (r == 0 && pfn) {
        if (sym) maybe_replace_symbol(sym, pfn);
    }
    return r;
}


// =============================================================================
// 公开符号导出 — LD_PRELOAD 把 libcuda 的同名函数 override 成我们这套
// =============================================================================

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


// =============================================================================
// dlsym 拦截 — 覆盖 libc 的 dlsym
//
// 注意调用链:
//   1. app 调 dlsym(handle, "cuMemcpyHtoD_v2")
//   2. LD_PRELOAD 让我们的 dlsym 接到, 在这里查注册表
//      - 命中 → 返回 hook_fn (并且把真函数缓存到 *real_storage)
//      - 未命中 → 调 hook_real_dlsym 拿真函数返回, 透明
//
// 自身保护:
//   - 如果 hook_real_dlsym 还没初始化 (理论不该发生 - constructor 早于 main),
//     懒加载 hook_common_init.
// =============================================================================

void* dlsym(void* handle, const char* sym)
{
    // Safety: lazy init (理论上 constructor 早就跑完, 但备一手)
    if (!hook_real_dlsym) {
        hook_common_init();
    }
    if (!hook_real_dlsym) {
        // 还是不行 - 没救了
        return NULL;
    }

    if (!sym) return hook_real_dlsym(handle, sym);

    __atomic_fetch_add(&g_hook_stats.dispatch_dlsym_calls, 1,
                       __ATOMIC_RELAXED);

    // 诊断 log: 默认关闭, 跑 HOOK_LOG_LEVEL=debug 可查每次 dlsym
    LOG_D("[DLSYM ENTER] handle=%p sym=%s", handle, sym);

    // 优先拦截 cuGetProcAddress 系列 — libcuda 内部派发的主入口
    if (!strcmp(sym, "cuGetProcAddress")) {
        LOG_D("[dlsym] cuGetProcAddress -> hook %p", (void*)cuGetProcAddress);
        __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1,
                           __ATOMIC_RELAXED);
        return (void*)cuGetProcAddress;
    }
    if (!strcmp(sym, "cuGetProcAddress_v2")) {
        LOG_D("[dlsym] cuGetProcAddress_v2 -> hook %p", (void*)cuGetProcAddress_v2);
        __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1,
                           __ATOMIC_RELAXED);
        return (void*)cuGetProcAddress_v2;
    }

    // 已注册的 hook 符号
    for (int i = 0; i < g_symbol_count; ++i) {
        if (strcmp(sym, g_symbols[i].name) == 0) {
            // 缓存真函数 (首次访问时)
            if (g_symbols[i].real_storage && !*g_symbols[i].real_storage) {
                *g_symbols[i].real_storage = hook_real_dlsym(handle, sym);
            }
            LOG_D("[dlsym] %s -> hook=%p", sym, g_symbols[i].hook_fn);
            __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1,
                               __ATOMIC_RELAXED);
            return g_symbols[i].hook_fn;
        }
    }

    // 未拦截透传
    void* passthrough = hook_real_dlsym(handle, sym);
    LOG_D("[DLSYM PASSTHRU] sym=%s -> real=%p", sym, passthrough);
    return passthrough;
}


// =============================================================================
// 初始化 / dump
// =============================================================================

void hook_dispatch_init(void)
{
    real_cuGetProcAddr_v1 = (cuGetProcAddress_v1_func)
        hook_resolve_cuda_symbol("cuGetProcAddress");
    real_cuGetProcAddr_v2 = (cuGetProcAddress_v2_func)
        hook_resolve_cuda_symbol("cuGetProcAddress_v2");

    if (!real_cuGetProcAddr_v1 && !real_cuGetProcAddr_v2) {
        LOG_E("cannot resolve any cuGetProcAddress; dispatch via libcuda will not work");
    } else {
        LOG_D("dispatch init: real cuGetProcAddress=%p, v2=%p",
              (void*)real_cuGetProcAddr_v1, (void*)real_cuGetProcAddr_v2);
    }
}

void hook_dispatch_dump(void)
{
    if (g_symbol_count == 0) {
        LOG_I("registry empty (no module has registered any hooks)");
        return;
    }
    LOG_I("registry: %d symbols", g_symbol_count);
    for (int i = 0; i < g_symbol_count; ++i) {
        void* real_now = g_symbols[i].real_storage
                       ? *g_symbols[i].real_storage : NULL;
        LOG_D("  %-30s hook=%p real(cached)=%p",
              g_symbols[i].name, g_symbols[i].hook_fn, real_now);
    }
}