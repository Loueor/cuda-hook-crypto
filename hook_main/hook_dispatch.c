// =============================================================================
// hook_dispatch.c — 派发器实现  (PTDS / _ptsz / _ptds 变体感知版)
//
// 三件事:
//   1. 维护一个符号注册表, 模块通过 hook_register_symbol[_ptsz] 填进来
//   2. 拦截 cuGetProcAddress 系列, libcuda 内部派发会被它路由过来
//   3. 拦截 dlsym, 应用直接用 dlsym 拿符号也会被路由过来
//
// ★ 变体感知 (本次修复):
//   stream-taking API 有 per-thread 变体: cuLaunchKernel / cuLaunchKernel_ptsz,
//   cuMemcpy / cuMemcpy_ptds ... cuGetProcAddress 用 flags 位选变体:
//     flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM (=2) → 返回 _ptsz/_ptds.
//   旧代码只按【名字】匹配, 把 PTDS 查询换成了 legacy thunk → 语义被悄悄改成
//   全局串行默认流, 破坏 CUTLASS-DSL 之类按 PTDS 编译的 runtime 初始化。
//   现在每个 API 一个 registry entry, 同时持 base + ptsz 两套 real/hook,
//   按 flags (cuGetProcAddress) 或按精确名 (dlsym) 选对的那套, 各自缓存各自的
//   real 指针 —— 不再交叉覆盖。
//
// 命中规则:
//   - variant-less API (load / getfunction / graph-instantiate): 按名匹配, 忽略 flags
//   - variant-ful  API (launch / memcpy): 按 (名, flags) 选 base 或 ptsz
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

// cuGetProcAddress flags: 请求 per-thread-default-stream 变体的位 (CUDA driver ABI)
#ifndef CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
#define CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM 2u
#endif


// ─────────────────────────────────────────────────────────────────
// CUDA cuGetProcAddress 类型 (v1 / v2)
// ─────────────────────────────────────────────────────────────────
typedef CUresult (*cuGetProcAddress_v1_func)(const char*, void**, int, cuuint64_t);
typedef CUresult (*cuGetProcAddress_v2_func)(const char*, void**, int, cuuint64_t,
                                              CUdriverProcAddressQueryResult*);

static cuGetProcAddress_v1_func real_cuGetProcAddr_v1 = NULL;
static cuGetProcAddress_v2_func real_cuGetProcAddr_v2 = NULL;


// ─────────────────────────────────────────────────────────────────
// 符号注册表 (固定大小数组, 简单线性查找; 注册符号通常 < 40 个)
//
// ★ 一个 entry 同时持 base 与 ptsz 两套. variant-less API 的 ptsz_* 全 NULL。
// ─────────────────────────────────────────────────────────────────
#define MAX_REGISTERED_SYMBOLS 128

typedef struct {
    const char* name;        // base 名, e.g. "cuLaunchKernel"
    const char* ptsz_name;   // "cuLaunchKernel_ptsz" / "..._ptds"; NULL = 无变体
    void**      real_base;    void* hook_base;
    void**      real_ptsz;    void* hook_ptsz;   // NULL = 无变体
} symbol_entry_t;

static symbol_entry_t g_symbols[MAX_REGISTERED_SYMBOLS];
static int            g_symbol_count = 0;


// 按 base 名找 entry (dup 检测用); 未命中返回 -1
static int find_entry_by_name(const char* name)
{
    for (int i = 0; i < g_symbol_count; ++i)
        if (strcmp(g_symbols[i].name, name) == 0) return i;
    return -1;
}


// ── variant-less 注册 (load / getfunction / graph-instantiate 等, 签名不变) ──
void hook_register_symbol(const char* name, void** real_storage, void* hook_fn)
{
    if (!name || !real_storage || !hook_fn) {
        LOG_E("hook_register_symbol: NULL arg (name=%p real=%p hook=%p)",
              name, (void*)real_storage, hook_fn);
        return;
    }

    int existing = find_entry_by_name(name);
    if (existing >= 0) {
        LOG_W("symbol '%s' already registered (old=%p, new=%p), overwriting",
              name, g_symbols[existing].hook_base, hook_fn);
        g_symbols[existing].real_base = real_storage;
        g_symbols[existing].hook_base = hook_fn;
        return;
    }
    if (g_symbol_count >= MAX_REGISTERED_SYMBOLS) {
        LOG_E("registry full, cannot register '%s' (max=%d)",
              name, MAX_REGISTERED_SYMBOLS);
        return;
    }

    symbol_entry_t* e = &g_symbols[g_symbol_count++];
    e->name       = name;   e->ptsz_name = NULL;
    e->real_base  = real_storage; e->hook_base = hook_fn;
    e->real_ptsz  = NULL;   e->hook_ptsz = NULL;

    __atomic_fetch_add(&g_hook_stats.dispatch_symbols_registered, 1, __ATOMIC_RELAXED);
    LOG_D("registered: %-30s -> hook=%p (variant-less)", name, hook_fn);
}


// ── 变体注册 (launch / memcpy 等 stream-taking API) ──
//   base_name  : 例如 "cuLaunchKernel"
//   ptsz_name  : 例如 "cuLaunchKernel_ptsz" 或 "cuMemcpy_ptds"
//   两套 real 存储 + 两个 hook thunk 都要给 (thunk 只在最后调用的 real 上不同)。
void hook_register_symbol_ptsz(const char* base_name, const char* ptsz_name,
                               void** real_base, void* hook_base,
                               void** real_ptsz, void* hook_ptsz)
{
    if (!base_name || !real_base || !hook_base) {
        LOG_E("hook_register_symbol_ptsz: NULL base arg (name=%p real=%p hook=%p)",
              base_name, (void*)real_base, hook_base);
        return;
    }

    int existing = find_entry_by_name(base_name);
    symbol_entry_t* e;
    if (existing >= 0) {
        LOG_W("symbol '%s' already registered, overwriting (now variant-aware)", base_name);
        e = &g_symbols[existing];
    } else {
        if (g_symbol_count >= MAX_REGISTERED_SYMBOLS) {
            LOG_E("registry full, cannot register '%s' (max=%d)",
                  base_name, MAX_REGISTERED_SYMBOLS);
            return;
        }
        e = &g_symbols[g_symbol_count++];
        __atomic_fetch_add(&g_hook_stats.dispatch_symbols_registered, 1, __ATOMIC_RELAXED);
    }

    e->name      = base_name;  e->ptsz_name = ptsz_name;
    e->real_base = real_base;  e->hook_base = hook_base;
    e->real_ptsz = real_ptsz;  e->hook_ptsz = hook_ptsz;

    LOG_D("registered: %-30s -> base=%p  %-24s -> ptsz=%p",
          base_name, hook_base, ptsz_name ? ptsz_name : "(none)", hook_ptsz);
}


// ─────────────────────────────────────────────────────────────────
// 前向声明 — maybe_replace_symbol 要用到的 (函数在下面才定义)
//
// ★ 修复 (sm_120 / CUDA 12.9): 外部裸名 cuGetProcAddress 在现代 cuda.h 里
//   直接声明为 5 参数 (带 CUdriverProcAddressQueryResult* symbolStatus),
//   见 cuda.h:24896。4 参数形态只存在于驱动内部 (__CUDA_API_VERSION_INTERNAL)。
//   因此我们导出的裸名也必须是 5 参数, 否则丢 symbolStatus → CUTLASS-DSL 崩。
// ─────────────────────────────────────────────────────────────────
CUresult cuGetProcAddress(const char* sym, void** pfn,
                           int ver, cuuint64_t flags,
                           CUdriverProcAddressQueryResult* st);
CUresult cuGetProcAddress_v2(const char* sym, void** pfn,
                              int ver, cuuint64_t flags,
                              CUdriverProcAddressQueryResult* st);


// 查找注册表; 命中则替换 *pfn, 返回 1; 未命中返回 0
//   ★ flags 决定 base / ptsz: driver 已按 flags 把对应变体指针放进 *pfn,
//     我们据此把它缓存进【对应变体】的 real 存储, 再交出【对应变体】的 hook。
static int maybe_replace_symbol(const char* sym, void** pfn, cuuint64_t flags)
{
    if (!pfn || !*pfn || !sym) return 0;
    const char* no_cgpa = getenv("HOOK_NO_CGPA_REPLACE");
    int skip_cgpa = (no_cgpa && no_cgpa[0] == '1');

    static int cgpa_logged = 0;
    if (!cgpa_logged) {
        cgpa_logged = 1;
        LOG_I("[NO_CGPA_REPLACE] env=%s → %s",
              no_cgpa ? no_cgpa : "(unset)",
              skip_cgpa ? "ACTIVE (skip cuGetProcAddress replace)" : "inactive");
    }

    // ★★★ 关键: cuGetProcAddress 自己被查询时, 必须也替换!
    //         否则 libcudart 拿到 libcuda 的真指针后, 后续所有 cuXxx 查询
    //         都从那个真指针走, 彻底绕过我们的 hook。
    //   两个名字都交出我们的 5 参数 hook (裸名与 _v2 现在同为 5 参数, ABI 一致):
    //     - 给 5 参数调用方: 完全正确
    //     - 给 4 参数调用方: 多出的 r8 参数被忽略, 无害
    if (!skip_cgpa && (!strcmp(sym, "cuGetProcAddress") ||
                       !strcmp(sym, "cuGetProcAddress_v2"))) {
        void* hook = !strcmp(sym, "cuGetProcAddress_v2")
                       ? (void*)cuGetProcAddress_v2
                       : (void*)cuGetProcAddress;
        LOG_D("[REPLACE] %s  real=%p  hook=%p", sym, *pfn, hook);
        *pfn = hook;
        __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1, __ATOMIC_RELAXED);
        return 1;
    }
    {
        const char* e = getenv("HOOK_NO_REG_REPLACE");
        static int logged = 0;
        if (!logged) {
            logged = 1;
            LOG_I("[NO_REG_REPLACE] env=%s passthrough=%d → %s",
                e ? e : "(unset)", g_hook_cfg.passthrough,
                (g_hook_cfg.passthrough && e && e[0]=='1') ? "ACTIVE (skip replace)" : "inactive");
        }
        if (g_hook_cfg.passthrough && e && e[0] == '1') return 0;
    }
    int want_ptsz = (flags & (cuuint64_t)CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != 0;

    for (int i = 0; i < g_symbol_count; ++i) {
        if (strcmp(sym, g_symbols[i].name) != 0) continue;

        if (want_ptsz && g_symbols[i].hook_ptsz) {
            // PTDS 查询, 且我们有匹配的 ptsz thunk: driver 返回的是 _ptsz 指针
            LOG_D("[REPLACE] %s (PTSZ)  real=%p  hook=%p",
                  sym, *pfn, g_symbols[i].hook_ptsz);
            *g_symbols[i].real_ptsz = *pfn;
            *pfn = g_symbols[i].hook_ptsz;
        } else {
            // legacy / default, 或本 API 无变体: driver 返回的是 base 指针
            LOG_D("[REPLACE] %s (base)  real=%p  hook=%p",
                  sym, *pfn, g_symbols[i].hook_base);
            *g_symbols[i].real_base = *pfn;
            *pfn = g_symbols[i].hook_base;
        }
        __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}


// =============================================================================
// cuGetProcAddress 系列 — 我们自己版本 (内部用)
// =============================================================================

CUresult my_cuGetProcAddress_v1(const char* sym, void** pfn,
                                 int ver, cuuint64_t flags)
{
    __atomic_fetch_add(&g_hook_stats.dispatch_cugetproc_calls, 1, __ATOMIC_RELAXED);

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

    if (r == 0 && pfn && sym) maybe_replace_symbol(sym, pfn, flags);
    return r;
}

CUresult my_cuGetProcAddress_v2(const char* sym, void** pfn,
                                 int ver, cuuint64_t flags,
                                 CUdriverProcAddressQueryResult* st)
{
    __atomic_fetch_add(&g_hook_stats.dispatch_cugetproc_calls, 1, __ATOMIC_RELAXED);

    LOG_D("[CGP_v2 ENTER] sym=%s ver=%d flags=0x%lx pfn=%p st=%p",
          sym ? sym : "(null)", ver, (unsigned long)flags, (void*)pfn, (void*)st);

    if (!real_cuGetProcAddr_v2) {
        if (real_cuGetProcAddr_v1) {
            // ★ 老驱动降级路径 (保留以兼容 < 11.3 无 v2 的驱动)。
            //   注意: 此路径丢弃 st 出参 (v1 无此参数)。现代驱动不该走到这,
            //   一旦触发说明 real v2 解析失败, 用 LOG_E 让它可见, 不再静默。
            static int warned = 0;
            if (!warned) {
                warned = 1;
                LOG_E("cuGetProcAddress: real v2 unresolved, DEGRADING to v1 "
                      "(st out-param dropped). Only expected on pre-11.3 drivers. "
                      "sym=%s", sym ? sym : "(null)");
            }
            if (st) *st = 0;   // 尽力而为: 给调用方一个确定的 status, 别让它读未初始化值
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

    if (r == 0 && pfn && sym) maybe_replace_symbol(sym, pfn, flags);
    return r;
}


// =============================================================================
// 公开符号导出 — LD_PRELOAD 把 libcuda 的同名函数 override 成我们这套
// =============================================================================

// ★ 核心修复: 裸名导出改为 5 参数, 转发到 v2 实现。
//   外部世界 (PyTorch / CUTLASS-DSL / SGLang) 解析的裸名 cuGetProcAddress
//   就是 5 参数 (cuda.h:24896)。之前这里是 4 参数 → 丢 st → cudaErrorUnknown。
//   对真正按 4 参数调用的老调用方: 多一个寄存器参数 (r8) 无害, 被忽略。
//   my_cuGetProcAddress_v2 内部自带 v1 降级 (老驱动 real v2 缺失时)。
CUresult cuGetProcAddress(const char* sym, void** pfn,
                           int ver, cuuint64_t flags,
                           CUdriverProcAddressQueryResult* st)
{
    return my_cuGetProcAddress_v2(sym, pfn, ver, flags, st);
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
//   1. app 调 dlsym(handle, "cuMemcpyHtoD_v2")   或   dlsym(handle, "cuLaunchKernel_ptsz")
//   2. LD_PRELOAD 让我们的 dlsym 接到, 在这里查注册表
//      - base 名命中   → 返回 hook_base (缓存 real_base)
//      - ptsz 名命中   → 返回 hook_ptsz (缓存 real_ptsz)   ★ 变体感知
//      - 未命中        → 调 hook_real_dlsym 拿真函数返回, 透明
// =============================================================================

void* dlsym(void* handle, const char* sym)
{
    if (!hook_real_dlsym) {
        hook_common_init();
    }
    if (!hook_real_dlsym) {
        return NULL;
    }
    {
        const char* e = getenv("HOOK_DLSYM_PASSTHRU");
        static int dp_logged = 0;
        if (!dp_logged) {
            dp_logged = 1;
            LOG_I("[DLSYM_PASSTHRU] env=%s → %s",
                  e ? e : "(unset)",
                  (e && e[0] == '1') ? "ACTIVE (fully transparent dlsym)" : "inactive");
        }
        if (e && e[0] == '1') return hook_real_dlsym(handle, sym);
    }
    {
        const char* e = getenv("HOOK_DLSYM_PT_CGPA");
        int active = (e && e[0] == '1');

        static int ptcgpa_logged = 0;
        if (!ptcgpa_logged) {
            ptcgpa_logged = 1;
            LOG_I("[DLSYM_PT_CGPA] env=%s → %s",
                  e ? e : "(unset)",
                  active ? "ACTIVE (pass cuGetProcAddress* through dlsym)" : "inactive");
        }

        if (active && sym &&
            (!strcmp(sym, "cuGetProcAddress") || !strcmp(sym, "cuGetProcAddress_v2"))) {
            LOG_I("[DLSYM_PT_CGPA] passing through: %s", sym);   // 真放行时打, 应该很少
            return hook_real_dlsym(handle, sym);
        }
    }
    if (!sym) return hook_real_dlsym(handle, sym);

    __atomic_fetch_add(&g_hook_stats.dispatch_dlsym_calls, 1, __ATOMIC_RELAXED);

    LOG_D("[DLSYM ENTER] handle=%p sym=%s", handle, sym);

    // 优先拦截 cuGetProcAddress 系列 — libcuda 内部派发的主入口 TODO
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

    // 已注册的 hook 符号 (base 名 / ptsz 名 分别匹配)
    for (int i = 0; i < g_symbol_count; ++i) {
        if (strcmp(sym, g_symbols[i].name) == 0) {
            if (g_symbols[i].real_base && !*g_symbols[i].real_base)
                *g_symbols[i].real_base = hook_real_dlsym(handle, sym);
            LOG_D("[dlsym] %s -> hook_base=%p", sym, g_symbols[i].hook_base);
            __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1, __ATOMIC_RELAXED);
            return g_symbols[i].hook_base;
        }
        if (g_symbols[i].ptsz_name && strcmp(sym, g_symbols[i].ptsz_name) == 0
            && g_symbols[i].hook_ptsz) {
            if (g_symbols[i].real_ptsz && !*g_symbols[i].real_ptsz)
                *g_symbols[i].real_ptsz = hook_real_dlsym(handle, sym);
            LOG_D("[dlsym] %s -> hook_ptsz=%p", sym, g_symbols[i].hook_ptsz);
            __atomic_fetch_add(&g_hook_stats.dispatch_replacements, 1, __ATOMIC_RELAXED);
            return g_symbols[i].hook_ptsz;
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
    // 注意: hook_resolve_cuda_symbol 直接对 libcuda 句柄查, 绕过 LD_PRELOAD,
    // 拿到的是驱动真函数, 不会递归回我们导出的同名 hook。
    real_cuGetProcAddr_v1 = (cuGetProcAddress_v1_func)
        hook_resolve_cuda_symbol("cuGetProcAddress");
    real_cuGetProcAddr_v2 = (cuGetProcAddress_v2_func)
        hook_resolve_cuda_symbol("cuGetProcAddress_v2");

    // ★ 现代驱动 (>=11.3) 上, 裸名 "cuGetProcAddress" 本身就是 5 参数 (v2 ABI)。
    //   若显式 "_v2" 符号解析不到, 用裸名回填 v2 存储 —— 因为它就是 5 参数形态。
    //   这样即便驱动只导出裸名, 我们的 v2 实现仍有真指针可调, 不会误降级到 v1。
    if (!real_cuGetProcAddr_v2 && real_cuGetProcAddr_v1) {
        real_cuGetProcAddr_v2 = (cuGetProcAddress_v2_func)(void*)real_cuGetProcAddr_v1;
        // 裸名既已当作 5 参数 v2 使用, 就不能再被 v1 路径 (4 参数) 误调同一函数,
        // 否则又丢 st。清空 v1 存储: 现代驱动本就不该走 v1 降级。
        real_cuGetProcAddr_v1 = NULL;
        LOG_W("real cuGetProcAddress_v2 symbol not found; "
              "using bare cuGetProcAddress as v2 (5-arg on modern drivers); "
              "v1 path disabled to avoid arg-drop");
    }

    if (!real_cuGetProcAddr_v1 && !real_cuGetProcAddr_v2) {
        LOG_E("cannot resolve any cuGetProcAddress; dispatch via libcuda will not work");
    } else {
        LOG_I("dispatch init: real cuGetProcAddress(bare)=%p, v2=%p",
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
        void* rb = g_symbols[i].real_base ? *g_symbols[i].real_base : NULL;
        void* rp = g_symbols[i].real_ptsz ? *g_symbols[i].real_ptsz : NULL;
        if (g_symbols[i].ptsz_name) {
            LOG_D("  %-28s base(hook=%p real=%p)  %-22s ptsz(hook=%p real=%p)",
                  g_symbols[i].name, g_symbols[i].hook_base, rb,
                  g_symbols[i].ptsz_name, g_symbols[i].hook_ptsz, rp);
        } else {
            LOG_D("  %-28s hook=%p real(cached)=%p",
                  g_symbols[i].name, g_symbols[i].hook_base, rb);
        }
    }
}
