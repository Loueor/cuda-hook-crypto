// =============================================================================
// hook_cubin_jit.c — PTX -> SASS cubin (driver cuLink* 封装)
//
// 只用 driver 自带的 cuLinkCreate/cuLinkAddData/cuLinkComplete/cuLinkDestroy
// (real 符号用 hook_resolve_cuda_symbol 解析, 不依赖 cuda.h)。
// 任一步失败都返回 -1, 调用方据此 passthrough — 绝不弄坏能跑的 load。
// =============================================================================
#include "hook_common.h"
#include "hook_cubin_jit.h"

#include <string.h>
#include <stdlib.h>
#include <pthread.h>

#define LOG_MODULE      "JIT"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN

// ── CUDA 类型/常量本地定义 (避免依赖 cuda.h) ──
typedef int   CUresult_t;        // CUresult 是枚举 = int, 0 = 成功
typedef void* CUlinkState_t;
typedef int   CUjit_option_t;    // CUjit_option 枚举 = int
typedef int   CUjitInputType_t;

// CUjit_option 枚举里我们关心的几个值 (driver ABI 稳定)
#define CU_JIT_TARGET_FROM_CUCONTEXT  8
#define CU_JIT_TARGET                 9
// CUjitInputType
#define CU_JIT_INPUT_PTX              1

typedef CUresult_t (*pfn_cuLinkCreate)(unsigned int, CUjit_option_t*, void**, CUlinkState_t*);
typedef CUresult_t (*pfn_cuLinkAddData)(CUlinkState_t, CUjitInputType_t, void*, size_t,
                                        const char*, unsigned int, CUjit_option_t*, void**);
typedef CUresult_t (*pfn_cuLinkComplete)(CUlinkState_t, void**, size_t*);
typedef CUresult_t (*pfn_cuLinkDestroy)(CUlinkState_t);

static pfn_cuLinkCreate   p_create   = NULL;
static pfn_cuLinkAddData  p_adddata  = NULL;
static pfn_cuLinkComplete p_complete = NULL;
static pfn_cuLinkDestroy  p_destroy  = NULL;
static int                g_resolved = 0;     // 0=未试, 1=成功, -1=失败
static pthread_mutex_t    g_lock     = PTHREAD_MUTEX_INITIALIZER;

// 新 CUDA driver 里 cuLinkCreate/cuLinkAddData 导出名带 _v2; 先试 _v2 再试基名
static void* resolve2(const char* v2, const char* base)
{
    void* p = hook_resolve_cuda_symbol(v2);
    if (!p) p = hook_resolve_cuda_symbol(base);
    return p;
}

static int ensure_resolved(void)
{
    if (__atomic_load_n(&g_resolved, __ATOMIC_ACQUIRE) != 0)
        return g_resolved == 1 ? 0 : -1;

    pthread_mutex_lock(&g_lock);
    if (g_resolved == 0) {
        p_create   = (pfn_cuLinkCreate)   resolve2("cuLinkCreate_v2",  "cuLinkCreate");
        p_adddata  = (pfn_cuLinkAddData)  resolve2("cuLinkAddData_v2", "cuLinkAddData");
        p_complete = (pfn_cuLinkComplete) hook_resolve_cuda_symbol("cuLinkComplete");
        p_destroy  = (pfn_cuLinkDestroy)  hook_resolve_cuda_symbol("cuLinkDestroy");
        int ok = (p_create && p_adddata && p_complete && p_destroy);
        if (!ok) {
            LOG_E("cuLink* not all resolved (create=%p add=%p complete=%p destroy=%p) "
                  "— PTX JIT unavailable",
                  (void*)p_create, (void*)p_adddata,
                  (void*)p_complete, (void*)p_destroy);
        } else {
            LOG_I("cuLink* resolved — PTX JIT available");
        }
        __atomic_store_n(&g_resolved, ok ? 1 : -1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_lock);
    return g_resolved == 1 ? 0 : -1;
}

// app 的选项里有没有指定 target?
static int has_target_option(unsigned int n, const CUjit_option_t* o)
{
    if (!o) return 0;
    for (unsigned int i = 0; i < n; ++i)
        if (o[i] == CU_JIT_TARGET || o[i] == CU_JIT_TARGET_FROM_CUCONTEXT)
            return 1;
    return 0;
}

int hook_cubin_jit_ptx_to_cubin(const char* ptx, size_t ptx_len,
                                unsigned int n_opts, void* opts, void** opt_vals,
                                void** out_cubin, size_t* out_size)
{
    if (out_cubin) *out_cubin = NULL;
    if (out_size)  *out_size  = 0;
    if (!ptx || ptx_len == 0) return -1;
    if (ensure_resolved() != 0) return -1;

    // 所有局部变量先声明, 避免 goto 跳过初始化
    int             rc       = -1;
    CUlinkState_t   state    = NULL;
    void*           cubin    = NULL;     // cuLinkComplete 返回, 由 state 持有
    size_t          csz      = 0;
    void*           copy     = NULL;
    CUresult_t      r        = 0;
    CUjit_option_t* aug_opts = NULL;
    void**          aug_vals = NULL;

    CUjit_option_t* in_opts  = (CUjit_option_t*)opts;
    CUjit_option_t* use_opts = in_opts;
    void**          use_vals = opt_vals;
    unsigned int    use_n    = n_opts;

    // 透传 app 选项; 若没指定 target, 追加 FROM_CUCONTEXT (= 当前卡)
    if (!has_target_option(n_opts, in_opts)) {
        aug_opts = (CUjit_option_t*)malloc((size_t)(n_opts + 1) * sizeof(CUjit_option_t));
        aug_vals = (void**)malloc((size_t)(n_opts + 1) * sizeof(void*));
        if (!aug_opts || !aug_vals) {
            free(aug_opts); free(aug_vals);
            return -1;
        }
        for (unsigned int i = 0; i < n_opts; ++i) {
            aug_opts[i] = in_opts ? in_opts[i] : 0;
            aug_vals[i] = opt_vals ? opt_vals[i] : NULL;
        }
        aug_opts[n_opts] = CU_JIT_TARGET_FROM_CUCONTEXT;
        aug_vals[n_opts] = (void*)0;     // 该选项的 value 被 driver 忽略
        use_opts = aug_opts;
        use_vals = aug_vals;
        use_n    = n_opts + 1;
    }

    r = p_create(use_n, use_opts, use_vals, &state);
    if (r != 0 || !state) {
        LOG_W("cuLinkCreate failed rc=%d (no current context?) → caller passthrough",
              (int)r);
        goto done;
    }

    // PTX 当 null-terminated 文本传; size 含结尾 '\0'
    r = p_adddata(state, CU_JIT_INPUT_PTX, (void*)ptx, ptx_len, "ptx", 0, NULL, NULL);
    if (r != 0) {
        LOG_W("cuLinkAddData(PTX) failed rc=%d → passthrough", (int)r);
        goto done;
    }

    r = p_complete(state, &cubin, &csz);
    if (r != 0 || !cubin || csz == 0) {
        LOG_W("cuLinkComplete (ptxas) failed rc=%d → passthrough", (int)r);
        goto done;
    }

    // cubin 由 state 持有, destroy 前必须 copy 出来
    copy = malloc(csz);
    if (!copy) {
        LOG_E("JIT: malloc(%zu) for cubin copy failed", csz);
        goto done;
    }
    memcpy(copy, cubin, csz);
    if (out_cubin) *out_cubin = copy; else free(copy);
    if (out_size)  *out_size  = csz;
    LOG_I("JIT: PTX (%zu B) → SASS cubin (%zu B) OK", ptx_len, csz);
    rc = 0;

done:
    if (state) p_destroy(state);
    free(aug_opts);
    free(aug_vals);
    return rc;
}