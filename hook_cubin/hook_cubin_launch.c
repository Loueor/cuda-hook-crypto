// =============================================================================
// hook_cubin_launch.c — Phase 6 主体
//
// 解密链路总览:
//
// 1. cuModuleGetFunction(mod, name) → CUfunction
//      ├─ real_cuModuleGetFunction
//      ├─ pending_lookup(mod, name) → meta
//      ├─ func_register(*func, meta)
//      └─ 预解析 meta->func_handle / meta->gpu_addr
//
// 2. cuLaunchKernel(f, ..., stream)
//      ├─ func_lookup(f) → meta
//      ├─ if !meta: nometa stats, passthrough
//      ├─ if meta->decrypted && num_callees==0: hit_cached, passthrough
//      ├─ if is_capturing_stream(stream):
//      │     capture_defer stats++; passthrough (留给 graph hook)
//      └─ else:
//            force_kernel_load(f)            ← driver 把 SASS 上 GPU (仍密文)
//            decrypt_closure(meta, stream)   ← BFS, 同 stream 上 enqueue 解密
//            real_cuLaunchKernel             ← 同 stream, 顺序保证看到明文
//
// 3. cuGraphInstantiate(graph)
//      ├─ real_cuGraphInstantiate            ← driver 此时把所有 kernel SASS 上 GPU
//      └─ graph_decrypt_all_kernels(graph):
//            遍历 graph 所有 kernel node
//            for each kernel_node: 拿 func → meta → ensure_decrypted_oob
// =============================================================================

#include "hook_common.h"
#include "hook_dispatch.h"
#include "hook_cubin_meta.h"
#include "hook_graph_copy.h"
#include "hook_cubin_launch.h"
#include "hook_dbg.h"   // ★ DEBUG: dump+diff before decrypt
#include "hook_cubin_patch.h"   // ★ patch 模式: DUMP 标签文字区分
#include "hook_uva.h"   // ★ C2.1: pre_launch UVA arg scanner

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>

#define LOG_MODULE      "LAUNCH"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN

// Opt-in, flush-on-every-line trace for diagnosing a host-side stall inside
// the first encrypted-kernel launch.  Keep this independent of LOG_LEVEL so
// the last completed CUDA call is always visible in a killed/timeout process.
static int g_decrypt_trace = -1;
// Runtime Graph APIs enter these Driver wrappers while the outer hook guard
// may already be set.  A separate guard prevents recursive Graph handling
// without accidentally bypassing lifecycle protection.
static __thread unsigned int g_graph_lifecycle_depth;
static int decrypt_trace_enabled(void)
{
    if (g_decrypt_trace < 0) {
        const char* v = getenv("HOOK_CUBIN_DECRYPT_TRACE");
        g_decrypt_trace = (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return g_decrypt_trace;
}
#define DEC_TRACE(fmt, ...) do {                                              \
    if (decrypt_trace_enabled()) {                                            \
        fprintf(stderr, "[DEC-TRACE/LAUNCH] " fmt "\n", ##__VA_ARGS__);    \
        fflush(stderr);                                                       \
    }                                                                         \
} while (0)


// ─────────────────────────────────────────────────────────────────
// CUDA 类型 forward (避免依赖 cuda.h)
// ─────────────────────────────────────────────────────────────────
typedef void* CUstream;
typedef void* CUkernel;
typedef void* CUgraph;
typedef void* CUgraphExec;
typedef void* CUgraphNode;
typedef void* CUcontext;
typedef void* CUfunction;
typedef int   CUresult;
typedef int   CUstreamCaptureStatus;
typedef int   CUgraphNodeType;
typedef int   CUfunction_attribute;

#define CU_STREAM_CAPTURE_STATUS_NONE     0
#define CU_GRAPH_NODE_TYPE_KERNEL         0
#define CU_FUNC_ATTRIBUTE_BINARY_VERSION  6

// ── 最小 CUlaunchConfig (对齐 cuda.h 真实布局, 仅为从 config 取 hStream) ──
//   字段顺序/类型必须与 /usr/local/cuda/include/cuda.h 的 CUlaunchConfig_st 一致,
//   否则 hStream 偏移错位会取到垃圾 stream。已对照本机头文件确认 (hStream @ off 0x20)。
typedef struct {
    unsigned int  gridDimX, gridDimY, gridDimZ;
    unsigned int  blockDimX, blockDimY, blockDimZ;
    unsigned int  sharedMemBytes;
    CUstream      hStream;
    void*         attrs;        // 真实是 CUlaunchAttribute*; 这里不解引用, void* 即可
    unsigned int  numAttrs;
} hook_CUlaunchConfig;

typedef struct {
    CUfunction    func;
    unsigned int  gridDimX, gridDimY, gridDimZ;
    unsigned int  blockDimX, blockDimY, blockDimZ;
    unsigned int  sharedMemBytes;
    void**        kernelParams;
    void**        extra;
    CUkernel      kern;
    CUcontext     ctx;
} cuda_kernel_node_params_local;


// ─────────────────────────────────────────────────────────────────
// 真函数指针 typedef
// ─────────────────────────────────────────────────────────────────
typedef CUresult (*cuModuleGetFunction_func)  (CUfunction*, void*, const char*);
typedef CUresult (*cuLibraryGetKernel_func)   (CUkernel*, void*, const char*);
typedef CUresult (*cuKernelGetFunction_func)  (CUfunction*, CUkernel);
typedef CUresult (*cuLibraryGetUnifiedFunction_func)(void**, void*, const char*);

typedef CUresult (*cuFuncLoad_func)           (CUfunction);
typedef CUresult (*cuFuncGetAttribute_func)   (int*, CUfunction_attribute, CUfunction);

typedef CUresult (*cuLaunchKernel_func)       (CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);
typedef CUresult (*cuLaunchKernelEx_func)     (const void*, CUfunction, void**, void**);
typedef CUresult (*cuLaunchCooperativeKernel_func)(CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**);

typedef CUresult (*cuStreamIsCapturing_func)  (CUstream, CUstreamCaptureStatus*);
// ★ cuStreamGetCaptureInfo v1 签名 (3 参): status + id 出参. id 我们不用, 但签名要对.
typedef CUresult (*cuStreamGetCaptureInfo_func)(CUstream, CUstreamCaptureStatus*, cuuint64_t*);
typedef CUresult (*cuStreamSynchronize_func)  (CUstream);
typedef CUresult (*cuCtxSetCurrent_func)       (CUcontext);

// ★ 异步解密事件排序所需的 driver 符号
typedef CUresult (*cuEventCreate_func)        (CUevent*, unsigned int);
typedef CUresult (*cuEventRecord_func)        (CUevent, CUstream);
typedef CUresult (*cuStreamWaitEvent_func)    (CUstream, CUevent, unsigned int);
typedef CUresult (*cuEventDestroy_func)       (CUevent);

typedef CUresult (*cuGraphInstantiate_func)              (CUgraphExec*, CUgraph,
                                                            CUgraphNode*, char*, size_t);
typedef CUresult (*cuGraphInstantiateWithFlags_func)     (CUgraphExec*, CUgraph, uint64_t);
typedef CUresult (*cuGraphInstantiateWithParams_func)    (CUgraphExec*, CUgraph, void*);
typedef CUresult (*cuGraphGetNodes_func)                 (CUgraph, CUgraphNode*, size_t*);
typedef CUresult (*cuGraphNodeGetType_func)              (CUgraphNode, CUgraphNodeType*);
typedef CUresult (*cuGraphKernelNodeGetParams_func)      (CUgraphNode,
                                                            cuda_kernel_node_params_local*);
// ★ graph 执行入口 (新增 hook, 用于可观测性: 看 graph launch 时 kernel 是否已解密)
typedef CUresult (*cuGraphLaunch_func)                   (CUgraphExec, CUstream);


static cuModuleGetFunction_func        real_cuModuleGetFunction        = NULL;
static cuLibraryGetKernel_func         real_cuLibraryGetKernel         = NULL;
static cuKernelGetFunction_func        real_cuKernelGetFunction        = NULL;
static cuLibraryGetUnifiedFunction_func real_cuLibraryGetUnifiedFunction = NULL;

static cuFuncLoad_func                 real_cuFuncLoad                 = NULL;
static cuFuncGetAttribute_func         real_cuFuncGetAttribute         = NULL;

static cuLaunchKernel_func              real_cuLaunchKernel              = NULL;
static cuLaunchKernelEx_func            real_cuLaunchKernelEx            = NULL;
static cuLaunchCooperativeKernel_func   real_cuLaunchCooperativeKernel   = NULL;

static cuStreamIsCapturing_func        real_cuStreamIsCapturing        = NULL;
// ★ capture 检测的另外 3 个变体 (PTDS 环境下 sglang 用 ptsz 语义, 非 ptsz 查不到):
static cuStreamIsCapturing_func        real_cuStreamIsCapturing_ptsz   = NULL;
static cuStreamGetCaptureInfo_func     real_cuStreamGetCaptureInfo      = NULL;
static cuStreamGetCaptureInfo_func     real_cuStreamGetCaptureInfo_ptsz = NULL;
static cuStreamSynchronize_func        real_cuStreamSynchronize        = NULL;
static cuCtxSetCurrent_func            real_cuCtxSetCurrent            = NULL;

// ★ 异步解密事件排序
static cuEventCreate_func              real_cuEventCreate              = NULL;
static cuEventRecord_func              real_cuEventRecord              = NULL;
static cuStreamWaitEvent_func          real_cuStreamWaitEvent          = NULL;
static cuEventDestroy_func             real_cuEventDestroy             = NULL;

static cuGraphInstantiate_func              real_cuGraphInstantiate              = NULL;
static cuGraphInstantiateWithFlags_func     real_cuGraphInstantiateWithFlags     = NULL;
static cuGraphInstantiateWithParams_func    real_cuGraphInstantiateWithParams    = NULL;
static cuGraphGetNodes_func                 real_cuGraphGetNodes                 = NULL;
static cuGraphNodeGetType_func              real_cuGraphNodeGetType              = NULL;
static cuGraphKernelNodeGetParams_func      real_cuGraphKernelNodeGetParams      = NULL;
static cuGraphLaunch_func                    real_cuGraphLaunch                   = NULL;

// ★ PTDS 修复: per-thread-default-stream 变体的真函数指针 (launch 系)
static cuLaunchKernel_func              real_cuLaunchKernel_ptsz              = NULL;
static cuLaunchKernelEx_func            real_cuLaunchKernelEx_ptsz            = NULL;
static cuLaunchCooperativeKernel_func   real_cuLaunchCooperativeKernel_ptsz   = NULL;
static cuGraphLaunch_func                    real_cuGraphLaunch_ptsz              = NULL;


extern int hook_gpu_gcm_decrypt_stream(void* d_ptr, uint64_t data_len,
                                        const uint8_t* h_nonce,
                                        const uint8_t* h_tag_expected,
                                        uint8_t* host_ok_out,
                                        void* stream,
                                        const uint32_t* h_patched_offsets,
                                        uint32_t num_patched);
extern const uint8_t* hook_get_key(void);
// ★ 专用解密流 (hook_kernels.cu 提供). NULL = 创建失败, 回退默认流.
extern void* hook_get_decrypt_stream(void);
extern void* hook_get_init_context(void);
static int is_capturing_stream(CUstream stream);

// =============================================================================
// 解密 helper
// =============================================================================

// ★ 由 hook_cubin_meta_destroy 调用, 释放 meta 的 done_evt.
//   声明在 hook_cubin_meta.h。evt==NULL 或符号未解析时 no-op。
void hook_cubin_launch_destroy_event(void* done_evt)
{
    if (done_evt && real_cuEventDestroy)
        real_cuEventDestroy((CUevent)done_evt);
}

static void force_kernel_load(CUfunction f)
{
    if (real_cuFuncLoad) { real_cuFuncLoad(f); return; }
    if (real_cuFuncGetAttribute) {
        int v = 0;
        real_cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_BINARY_VERSION, f);
    }
}


// ─────────────────────────────────────────────────────────────────
// ★ DUMP-FUNC (debug): 按函数名 dump 指定 kernel 的 .text 指令, 看 driver 在
//   load 期间改写了哪些指令 (reloc / SW28xxxx workaround 等). 不需要解密.
//   两侧:
//     before = 加载前原始明文 (load 钩子里从 real_fatbin 抓, 见
//              hook_cubin_dump_capture_host); 仅当 encrypt_cubin=1 走了 parse 时有.
//     after  = 加载后 GPU 上的字节 (首次 launch 时用 hook_gpu_dump_text 读回;
//              .text/code 区不能直接 cuMemcpyDtoH).
//   两侧都有 → 逐 16B 指令 before/after diff; 只有 after → 只打 GPU 侧 (离线对
//   cubin dump 同偏移比). 每函数只 dump 一次.
//
//   gate (都在 hook_cubin_launch_register 里读一次, 不设则零开销):
//     HOOK_DUMP_FUNC=<mangled 名子串>   要 dump 的函数 (strstr 匹配, 必填)
//     HOOK_DUMP_OFF=<偏移>              起始偏移, 相对 .text 头 (默认 0; 自动 16B 对齐)
//     HOOK_DUMP_LEN=<字节数>            长度 (默认 256; 上限 8192; 自动 16B 对齐)
//
//   纯 debug: launch 时会插一次 NULL-stream sync, production 不要设这些 env.
// ─────────────────────────────────────────────────────────────────
#define DUMP_TAB_MAX  64
#define DUMP_LEN_CAP  8192u
#define DUMP_CFG_MAX  64

// ── 抓取时机 ──
//   0 = launch (默认): 首次 launch 时抓 after (driver 一定已 load+可同步)
//   1 = load        : load 阶段 (pre_resolve 后) force_load+sync 抓 after.
//                      gpu_addr 拿不到的 kernel LOG_W 跳过, 不抓 (不 fallback launch).
static int g_dump_when = 0;     // 由 HOOK_DUMP_WHEN 设置

// ── 配置表: 从 HOOK_DUMP_FUNC_<i> / HOOK_DUMP_OFF_<i> / HOOK_DUMP_LEN_<i> 读 ──
//   精确全名匹配 (非子串). 每条独立 off/len.
typedef struct {
    char     name[256];     // 精确匹配的 mangled 全名
    uint64_t off;           // 相对 .text 头偏移 (16B 对齐)
    uint32_t len;           // 字节数 (16B 对齐, 上限 DUMP_LEN_CAP)
} dump_cfg_t;
static dump_cfg_t g_dump_cfg[DUMP_CFG_MAX];
static int        g_dump_cfg_n = 0;       // >0 即功能开启

// 精确查配置: name 命中返回第一个 idx, 否则 -1. (用于"是否命中"判断)
static int dump_cfg_find(const char* name)
{
    if (!name || !name[0]) return -1;
    for (int i = 0; i < g_dump_cfg_n; ++i)
        if (strcmp(g_dump_cfg[i].name, name) == 0) return i;
    return -1;
}

// 从 start 起找下一条名字匹配的配置 idx; 没有返回 -1. 用于遍历同名多条.
//   用法: for (int ci=dump_cfg_find_next(name,0); ci>=0; ci=dump_cfg_find_next(name,ci+1))
static int dump_cfg_find_next(const char* name, int start)
{
    if (!name || !name[0]) return -1;
    for (int i = start; i < g_dump_cfg_n; ++i)
        if (strcmp(g_dump_cfg[i].name, name) == 0) return i;
    return -1;
}

// ── 运行表: 命中的 func 在这里登记, before 快照也存这里 ──
//   ★ 同名多偏移: 一个 kernel(同名)可有多条 cfg(不同 off), 每条 off 是一个
//     独立运行项. 去重 key = (name, cfg_off). 同一个 CUfunction f 会对应多条.
static struct {
    char       name[256];     // kernel 精确全名
    uint64_t   cfg_off;       // ★ 这条运行项对应的配置偏移 (与 name 共同做 key)
    CUfunction f;             // GetFunction 时填 (同名多条会填同一个 f)
    uint8_t    dumped;        // dump 过没
    uint8_t    have_host;     // host(改写后)快照有效?
    uint64_t   host_off;      // 快照对应的 .text 偏移 (= cfg_off, 截断后仍是起点)
    uint32_t   host_len;      // 快照字节数
    uint8_t*   host_bytes;    // malloc 的 host .text 副本
} g_dump_tab[DUMP_TAB_MAX];
static int             g_dump_count = 0;
static pthread_mutex_t g_dump_lock  = PTHREAD_MUTEX_INITIALIZER;

// 按 (name, off) 找/建一个运行项 (调用方须已持 g_dump_lock). 返回 idx; 表满 -1.
static int dump_find_or_make_locked(const char* name, uint64_t off)
{
    for (int i = 0; i < g_dump_count; ++i)
        if (g_dump_tab[i].cfg_off == off &&
            strcmp(g_dump_tab[i].name, name) == 0)   // ★ (name, off) 双键精确
            return i;
    if (g_dump_count >= DUMP_TAB_MAX) return -1;
    int i = g_dump_count++;
    memset(&g_dump_tab[i], 0, sizeof(g_dump_tab[0]));
    strncpy(g_dump_tab[i].name, name, sizeof(g_dump_tab[0].name) - 1);
    g_dump_tab[i].cfg_off = off;
    return i;
}

// ── load 路径在 load 阶段抓 after+diff 的入口在下方 hook_cubin_dump_at_load ──

// 为一条 (name, cfg_idx) 抓 before 快照. 调用方不持锁. 内部自管锁.
static void dump_capture_one(const char* name, int ci,
                             const uint8_t* text_base, uint32_t text_size)
{
    uint64_t want_off = g_dump_cfg[ci].off;
    uint32_t want_len = g_dump_cfg[ci].len;
    if (want_off >= text_size) {
        LOG_W("DUMP-FUNC '%s' off=0x%llx 越过 .text size %u — 这条跳过",
              name, (unsigned long long)want_off, text_size);
        return;
    }

    uint32_t len = want_len;
    if ((uint64_t)want_off + len > text_size)
        len = text_size - (uint32_t)want_off;             // 截到 .text 末尾
    len &= ~15u;
    if (len == 0) return;

    uint8_t* snap = (uint8_t*)malloc(len);
    if (!snap) return;
    memcpy(snap, text_base + want_off, len);

    pthread_mutex_lock(&g_dump_lock);
    int i = dump_find_or_make_locked(name, want_off);     // ★ (name, off) 双键
    if (i < 0) { pthread_mutex_unlock(&g_dump_lock); free(snap); return; }
    if (g_dump_tab[i].host_bytes) free(g_dump_tab[i].host_bytes);   // 覆盖旧快照
    g_dump_tab[i].host_bytes = snap;
    g_dump_tab[i].host_off   = want_off;
    g_dump_tab[i].host_len   = len;
    g_dump_tab[i].have_host  = 1;
    pthread_mutex_unlock(&g_dump_lock);
    LOG_I("DUMP-FUNC captured host(before=改写后) '%s' off=0x%llx len=%u",
          name, (unsigned long long)want_off, len);
}

// ★ load 路径调: 把【精确匹配】kernel 的【所有配置偏移】各抓一份 before 快照.
//   text_base 指向【要抓的那一刻】的 .text 头:
//     - patch 模式: copy + text_offset (改写后字节)
//     - 其它(加密=0诊断等): 同 load.c 传进来的指针
//   同名多条 (kernelX@0x100, kernelX@0x800) 会各存各的.
//   非 static — load.c 通过 hook_cubin_launch.h 调用.
void hook_cubin_dump_capture_host(const char* name,
                                  const uint8_t* text_base, uint32_t text_size)
{
    if (g_dump_cfg_n == 0 || !name || !name[0] || !text_base) return;
    // 遍历所有名字匹配的配置, 每条 off 各抓一份
    for (int ci = dump_cfg_find_next(name, 0); ci >= 0;
         ci = dump_cfg_find_next(name, ci + 1)) {
        dump_capture_one(name, ci, text_base, text_size);
    }
}

// GetFunction 路径登记 (按名【精确】匹配配置, 把 f 填到【所有同名运行项】)
static void hook_cubin_dump_register(CUfunction f, const char* name)
{
    if (g_dump_cfg_n == 0 || !f || !name || !name[0]) return;
    if (dump_cfg_find(name) < 0) return;                  // 精确不命中

    pthread_mutex_lock(&g_dump_lock);
    // 把 f 填到所有同名运行项 (capture 时已按 off 建好多条); 若某 off 还没运行项
    // 则现建一个 (有 cfg 没 capture 的情况, e.g. off 越界没存成 before).
    int filled = 0;
    for (int ci = dump_cfg_find_next(name, 0); ci >= 0;
         ci = dump_cfg_find_next(name, ci + 1)) {
        int i = dump_find_or_make_locked(name, g_dump_cfg[ci].off);
        if (i >= 0) {
            g_dump_tab[i].f = f;
            filled++;
            LOG_I("DUMP-FUNC registered f=%p '%s' @off=0x%llx (have_host=%u)",
                  f, name, (unsigned long long)g_dump_cfg[ci].off,
                  g_dump_tab[i].have_host);
        } else {
            LOG_W("DUMP-FUNC table full (cap=%d), '%s' @off=0x%llx not registered",
                  DUMP_TAB_MAX, name, (unsigned long long)g_dump_cfg[ci].off);
        }
    }
    (void)filled;
    pthread_mutex_unlock(&g_dump_lock);
}

// 用 key (通常是 khandle) 查它登记过的 name — 给 cuKernelGetFunction 续链
static const char* hook_cubin_dump_name_for(CUfunction key)
{
    if (g_dump_cfg_n == 0 || !key) return NULL;
    const char* nm = NULL;
    pthread_mutex_lock(&g_dump_lock);
    for (int i = 0; i < g_dump_count; ++i) {
        if (g_dump_tab[i].f == key) { nm = g_dump_tab[i].name; break; }
    }
    pthread_mutex_unlock(&g_dump_lock);
    return nm;   // 表只增不改, 指针在进程内稳定
}

// ── 核心: 读 GPU(after) + 配 before + 打印. 调用方已把 idx 的 dumped 占位置 1.
//   f = 该 kernel 的 CUfunction (解析 GPU 基址用). 内部自管 g_in_hook 保护.
//   返回 0 = 成功 dump; -1 = gpu_addr 拿不到 (调用方决定是否撤回 dumped 以便重试).
//   ★ emit_core 自身【不】改 dumped — 避免在调用方的循环里造成死循环.
static int dump_emit_core(int idx, CUfunction f)
{
    char     name[256];
    pthread_mutex_lock(&g_dump_lock);
    strncpy(name, g_dump_tab[idx].name, sizeof(name) - 1);
    name[sizeof(name) - 1] = '\0';
    int      have_host = g_dump_tab[idx].have_host;
    uint64_t entry_cfg_off = g_dump_tab[idx].cfg_off;   // 本运行项对应的配置偏移
    // off/len: 有 before 快照就用快照的; 否则按本运行项的 cfg_off 去配置表取 len.
    uint64_t off; uint32_t len;
    if (have_host) {
        off = g_dump_tab[idx].host_off;
        len = g_dump_tab[idx].host_len;
    } else {
        // 按 (name, cfg_off) 精确找回这条配置的 len; 找不到给默认.
        off = entry_cfg_off;
        len = 256;
        for (int c = 0; c < g_dump_cfg_n; ++c) {
            if (g_dump_cfg[c].off == entry_cfg_off &&
                strcmp(g_dump_cfg[c].name, name) == 0) {
                len = g_dump_cfg[c].len;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_dump_lock);

    int prev_in_hook = g_in_hook;
    g_in_hook = 1;   // 防 readback 的 cuFuncLoad/cuMemcpy 重入本库 hook

    // 1) 确保 SASS 已在 GPU (driver 此刻已做完 load-time 改写)
    force_kernel_load(f);
    if (real_cuStreamSynchronize) real_cuStreamSynchronize(NULL);

    // 2) GPU .text 基址
    uint64_t base = hook_cubin_get_gpu_func_addr(f);
    if (!base) {
        // ★ 不在这里撤回 dumped (避免调用方循环死循环); 返回 -1 交调用方处理.
        if (g_dump_when == 1) {
            LOG_W("DUMP '%s' f=%p off=0x%llx: load 阶段 gpu_addr=0 — 这条不抓 "
                  "(HOOK_DUMP_WHEN=load; 不 fallback 到 launch)",
                  name, f, (unsigned long long)off);
        } else {
            LOG_E("DUMP '%s' f=%p off=0x%llx: gpu_addr=0 (cuGetExportTable offset? "
                  "not loaded yet?)", name, f, (unsigned long long)off);
        }
        g_in_hook = prev_in_hook;
        return -1;
    }

    // 3) 读回 GPU(after) [off, off+len)
    uint8_t* gpu = (uint8_t*)malloc(len);
    if (!gpu) { g_in_hook = prev_in_hook; return -1; }
    int rc = hook_gpu_dump_text((const void*)(uintptr_t)(base + off), gpu, len);
    if (rc != 0) {
        LOG_E("DUMP '%s': hook_gpu_dump_text(0x%llx +0x%llx, %u) rc=%d",
              name, (unsigned long long)base, (unsigned long long)off, len, rc);
        free(gpu);
        g_in_hook = prev_in_hook;
        return -1;
    }

    // 4) 取 host(before=改写后) 副本 (用完即弃)
    uint8_t* host = NULL;
    if (have_host) {
        pthread_mutex_lock(&g_dump_lock);
        if (g_dump_tab[idx].have_host && g_dump_tab[idx].host_bytes
            && g_dump_tab[idx].host_len == len) {
            host = (uint8_t*)malloc(len);
            if (host) memcpy(host, g_dump_tab[idx].host_bytes, len);
        }
        if (g_dump_tab[idx].host_bytes) {
            free(g_dump_tab[idx].host_bytes);
            g_dump_tab[idx].host_bytes = NULL;
            g_dump_tab[idx].have_host  = 0;
        }
        pthread_mutex_unlock(&g_dump_lock);
    }

    // 5) 打印
    const char* when_tag = (g_dump_when == 1) ? "WHEN=load" : "WHEN=launch";
    if (host) {
        int changed_insns = 0;
        LOG_E("==== DUMP before/after '%s' off=0x%llx len=%u (%s) ====",
              name, (unsigned long long)off, len, when_tag);
        LOG_E("  host=%s  gpu=加载后(GPU显存)  func=%p base=0x%llx",
              hook_cubin_patch_enabled()
                ? "改写后(CPU侧buffer)"
                : "加载前(原始明文)",
              f, (unsigned long long)base);
        for (uint32_t o = 0; o < len; o += 16) {
            uint32_t row = (len - o < 16) ? (len - o) : 16;
            int diff = (memcmp(host + o, gpu + o, row) != 0);
            uint64_t abs_off = off + o;
            uint64_t insn = abs_off / 16;
            char hh[16*3+1], hg[16*3+1];
            int ph = 0, pg = 0;
            for (uint32_t b = 0; b < row; ++b) {
                ph += snprintf(hh+ph, sizeof(hh)-(size_t)ph, "%02x ", host[o+b]);
                pg += snprintf(hg+pg, sizeof(hg)-(size_t)pg, "%02x ", gpu[o+b]);
            }
            LOG_E("  +0x%05llx insn %-6llu %s",
                  (unsigned long long)abs_off, (unsigned long long)insn,
                  diff ? ">>> CHANGED" : "(same)");
            LOG_E("        host: %s", hh);
            LOG_E("        gpu : %s", hg);
            if (diff) {
                char hm[16*3+1];
                int pm = 0;
                for (uint32_t b = 0; b < row; ++b)
                    pm += snprintf(hm+pm, sizeof(hm)-(size_t)pm, "%s ",
                                   host[o+b] == gpu[o+b] ? ".." : "##");
                LOG_E("        mask: %s", hm);
                changed_insns++;
            }
        }
        LOG_E("==== end '%s': %d 条指令 host!=gpu (off=0x%llx..0x%llx) ====",
              name, changed_insns, (unsigned long long)off,
              (unsigned long long)(off + len - 1));
        free(host);
    } else {
        LOG_E("==== DUMP GPU .text (post-load only) '%s' off=0x%llx len=%u (%s) ====",
              name, (unsigned long long)off, len, when_tag);
        LOG_E("  func=%p base=0x%llx (no host snapshot — 离线对 cubin dump 同偏移比)",
              f, (unsigned long long)base);
        for (uint32_t o = 0; o < len; o += 16) {
            uint32_t row = (len - o < 16) ? (len - o) : 16;
            char hex[16*3+1];
            int p = 0;
            for (uint32_t b = 0; b < row; ++b)
                p += snprintf(hex+p, sizeof(hex)-(size_t)p, "%02x ", gpu[o+b]);
            uint64_t abs_off = off + o;
            LOG_E("  +0x%05llx | %-48s| insn %llu",
                  (unsigned long long)abs_off, hex, (unsigned long long)(abs_off/16));
        }
        LOG_E("==== end DUMP '%s' ====", name);
    }

    free(gpu);
    g_in_hook = prev_in_hook;
    return 0;
}

// launch 路径: 仅 WHEN=launch 生效. f 是登记的待 dump 函数且没 dump → emit.
//   WHEN=load 时 launch 路径不抓 (load 阶段已抓过), 直接 return.
static void hook_cubin_dump_if_match(CUfunction f)
{
    if (g_dump_cfg_n == 0 || !f) return;
    if (g_dump_when != 0) return;          // load 模式: launch 不抓

    // ★ 一个 f 可能对应多条同名运行项 (不同 off). 本次调用内逐条 emit.
    //   tried[]: 本轮已尝试过的 idx, 防止 emit 失败撤回 dumped 后又被重选 → 死循环.
    //   (撤回 dumped 是为了【下一次 launch】还能重试; 本轮靠 tried[] 跳过.)
    int tried[DUMP_TAB_MAX] = {0};
    for (;;) {
        int idx = -1;
        pthread_mutex_lock(&g_dump_lock);
        for (int i = 0; i < g_dump_count; ++i) {
            if (g_dump_tab[i].f == f && !g_dump_tab[i].dumped && !tried[i]) {
                idx = i; break;
            }
        }
        if (idx >= 0) g_dump_tab[idx].dumped = 1;   // 占位防并发重复
        pthread_mutex_unlock(&g_dump_lock);

        if (idx < 0) break;                          // 该 f 的都处理完了
        tried[idx] = 1;
        int rc = dump_emit_core(idx, f);
        if (rc != 0) {
            // gpu_addr 暂拿不到: 撤回占位, 留待下次 launch 重试 (本轮 tried 跳过)
            pthread_mutex_lock(&g_dump_lock);
            g_dump_tab[idx].dumped = 0;
            pthread_mutex_unlock(&g_dump_lock);
        }
    }
}

// load 路径: 仅 WHEN=load 生效. load.c 在 pre_resolve(已拿到 fn+gpu_addr)后调.
//   name 精确命中配置 → 对【该名字的每条 off】各 emit 一次 (force_load+sync 抓 after).
//   非 static — 通过 hook_cubin_launch.h 暴露给 load.c.
void hook_cubin_dump_at_load(const char* name, CUfunction f)
{
    if (g_dump_cfg_n == 0 || g_dump_when != 1 || !name || !f) return;
    if (dump_cfg_find(name) < 0) return;   // 精确不命中

    // ★ 遍历该名字的所有配置偏移, 每条对应一个运行项, 各 emit 一次.
    for (int ci = dump_cfg_find_next(name, 0); ci >= 0;
         ci = dump_cfg_find_next(name, ci + 1)) {
        uint64_t off = g_dump_cfg[ci].off;

        int idx;
        pthread_mutex_lock(&g_dump_lock);
        idx = dump_find_or_make_locked(name, off);   // capture 没建则现建
        if (idx >= 0) {
            if (g_dump_tab[idx].dumped) {            // 这条已 dump 过, 跳过
                idx = -1;
            } else {
                g_dump_tab[idx].f      = f;
                g_dump_tab[idx].dumped = 1;          // 占位
            }
        }
        pthread_mutex_unlock(&g_dump_lock);

        // load 模式失败 (gpu_addr=0) 按用户要求: 不抓不重试, 保持 dumped=1.
        if (idx >= 0) (void)dump_emit_core(idx, f);
    }
}

// use_app_stream:
//   1 = 非 capturing 普通 launch: 解密排进调用方【应用流 stream】, done_evt 也
//       record 在这条应用流上。stream A / B 各自在自己的流上解密 → 天然并行。
//       slot 复用由 kernels.cu 的 per-slot event 保护 (不再依赖专用单流 in-order)。
//   0 = OOB / graph instantiate 兜底: 用【专用解密流】g_decrypt_stream + host sync
//       (老行为不动)。capturing 流也强制走这条 (见入口双保险), 绝不把解密录进 graph。
static int decrypt_one_meta_locked(kernel_meta_t* m, void* stream, int is_oob,
                                   int use_app_stream)
{
    DEC_TRACE("meta-enter name='%s' stream=%p is_oob=%d use_app_stream=%d "
              "num_segs=%u decrypted=%u",
              m ? m->name : "(null)", stream, is_oob, use_app_stream,
              m ? m->num_segs : 0u,
              m ? (unsigned)__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE) : 0u);
    // ★ 双保险: 即便上层漏判, 只要 stream 正在 capture, 一律踢回专用流 + host sync,
    //   绝不把解密录进 graph (否则 replay 时在明文上二次解密 → 崩)。
    //   is_capturing_stream 已处理 PTDS (4-API 取并集)。
    if (use_app_stream && stream && is_capturing_stream((CUstream)stream)) {
        use_app_stream = 0;
    }

    void* gpu_addr = m->gpu_addr;
    if (!gpu_addr && m->func_handle) {
        uint64_t a = hook_cubin_get_gpu_func_addr(m->func_handle);
        if (a) {
            gpu_addr = (void*)a;
            m->gpu_addr = gpu_addr;
        }
    }
    if (!gpu_addr) {
        LOG_E("decrypt FAIL '%s': no gpu_addr (func_handle=%p). "
              "Possible causes: (a) cuGetExportTable offset wrong for this driver "
              "version (extend KNOWN_OFFSETS in hook_cubin_meta.c), "
              "(b) kernel not loaded yet (cuFuncLoad failed). "
              "Launch will likely crash with encrypted SASS — fix this first.",
              m->name, (void*)m->func_handle);
        return -1;
    }
    DEC_TRACE("meta-address name='%s' gpu_addr=%p code_size=%u",
              m->name, gpu_addr, m->code_size);

    LOG_D("decrypt %s '%s' gpu_addr=%p num_segs=%u",
          is_oob ? "(oob)" : "(on stream)", m->name, gpu_addr, m->num_segs);

    // ★ HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT: 真正 launch 前 (此刻 kernel 还没跑),
    //   取 GPU .text 跟 load 时存的明文快照比, 看 driver 在 load→launch 之间
    //   是否改了明文. 加密路径无明文快照 → 自动 no-op; flag 没开 → no-op.
    hook_dbg_diff_plaintext_at_launch(m, gpu_addr, m->code_size);

    // ★ 解密流选择:
    //   use_app_stream=1 (非 capturing 普通 launch): 直接用调用方的应用流 stream。
    //     stream A / B 各自在自己的流上解密 → 天然并行 (并行度继承应用流的并行度,
    //     不管 A/B 是不同线程还是同线程多流)。段之间顺序由这条应用流自身 in-order
    //     保证; slot 复用由 kernels.cu 的 per-slot event 保护。done_evt (下面) 也
    //     record 在这条应用流上, 跨流消费者 cuStreamWaitEvent 到它即可。
    //   use_app_stream=0 (OOB/capturing): 用【专用解密流】+ host sync (老行为)。
    //   任一情形 dec_stream 为 NULL 时回退 (退化但不崩)。
    void* dec_stream;
    if (use_app_stream && stream) {
        dec_stream = stream;                       // 应用流并行解密
    } else {
        dec_stream = hook_get_decrypt_stream();    // 专用解密流 (OOB/capturing)
        if (!dec_stream) dec_stream = stream;
    }
    DEC_TRACE("stream-selected name='%s' app_stream=%p dec_stream=%p",
              m->name, stream, dec_stream);

    int seg_failures = 0;
    for (uint32_t i = 0; i < m->num_segs; ++i) {
        const crypto_segment_t* s = &m->segs[i];
        void* seg_addr = (uint8_t*)gpu_addr + s->offset;
        DEC_TRACE("seg-before name='%s' index=%u/%u addr=%p off=0x%x len=%u "
                  "patched=%u",
                  m->name, i, m->num_segs, seg_addr, s->offset, s->length,
                  s->num_patched);

        // ★ DEBUG: 解密前比对 GPU 字节 vs 加密 snapshot.
        //   gate 在 HOOK_DEBUG_DIFF=1, 不开 = 立即返回 no-op.
        //   注意: dump kernel 内部 cudaDeviceSync 会强制全 stream 同步,
        //   仅 debug 使用; production 务必不要开.
        hook_dbg_diff_against_gpu(m, gpu_addr, i);

        int r = hook_gpu_gcm_decrypt_stream(seg_addr, s->length,
                                             s->nonce, s->tag, NULL, dec_stream,
                                             s->patched_blocks, s->num_patched);
        DEC_TRACE("seg-after name='%s' index=%u rc=%d", m->name, i, r);
        if (r != 0) {
            LOG_E("decrypt FAIL seg[%u/%u] '%s' off=0x%x len=%u rc=%d",
                  i, m->num_segs, m->name, s->offset, s->length, r);
            seg_failures++;
        }
    }
    if (seg_failures > 0) {
        LOG_E("decrypt '%s' had %d/%u segment failures — launch may crash",
              m->name, seg_failures, m->num_segs);
    }

    // ★ 在解密流上 record 完成 event。消费者 (每个 launch 入口) 会 cuStreamWaitEvent
    //   到自己的 launch 流上, 形成 GPU 侧 happens-before, host 不阻塞。
    //   共享 callee 的跨线程 race 也被此修复: 即便线程 B 跳过了 C 的解密, 它 launch
    //   前仍会等 C 的 done_evt。
    int have_event = 0;
    if (real_cuEventCreate && real_cuEventRecord && m->num_segs > 0) {
        if (!m->done_evt) {
            CUevent ev = NULL;
            DEC_TRACE("done-event-create-before name='%s'", m->name);
            CUresult ce = real_cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING);
            DEC_TRACE("done-event-create-after name='%s' rc=%d event=%p",
                      m->name, (int)ce, (void*)ev);
            if (ce == 0 && ev) {
                m->done_evt = (void*)ev;
            } else {
                LOG_E("cuEventCreate failed rc=%d for '%s' — no async ordering; "
                      "falling back to host sync", (int)ce, m->name);
            }
        }
        if (m->done_evt) {
            DEC_TRACE("done-event-record-before name='%s' event=%p stream=%p",
                      m->name, m->done_evt, dec_stream);
            CUresult re = real_cuEventRecord((CUevent)m->done_evt, (CUstream)dec_stream);
            DEC_TRACE("done-event-record-after name='%s' rc=%d", m->name, (int)re);
            if (re == 0) {
                have_event = 1;
                __atomic_store_n(&m->evt_valid, 1, __ATOMIC_RELEASE);
            } else {
                LOG_E("cuEventRecord failed rc=%d for '%s' — falling back to host sync",
                      (int)re, m->name);
            }
        }
    }

    // ★ Fallback: 没有可用 event (符号缺失 / create/record 失败) 时, 用旧的 host
    //   同步兜底, 保证正确性 (代价是 host 阻塞)。有 event 时【绝不】在这里 host sync,
    //   那正是异步的意义。OOB 路径无 launch 流可等, 同样靠 event; event 不可用才 sync。
    if (!have_event && real_cuStreamSynchronize) {
        DEC_TRACE("fallback-sync-before name='%s' stream=%p", m->name, dec_stream);
        real_cuStreamSynchronize((CUstream)dec_stream);
        DEC_TRACE("fallback-sync-after name='%s'", m->name);
    }

    __atomic_store_n(&m->decrypted, 1, __ATOMIC_RELEASE);
    DEC_TRACE("meta-exit name='%s' failures=%d have_event=%d",
              m->name, seg_failures, have_event);
    return (seg_failures > 0) ? -1 : 0;
}

// ★ 消费者侧统一入口: 在真正 launch 前, 把 meta (及其 callee) 的 done_evt 等到
//   本次 launch 所用的 stream 上。纯 GPU 侧依赖, host 不阻塞。
//   - 对 decrypted==1 的缓存命中同样要调 (另一条从未等过此 event 的流仍需等)。
//   - event 不可用 (evt_valid==0) 的 meta 跳过 (要么没解密, 要么走了 host-sync 兜底)。
//   在已 acquire g_in_hook 保护的区段调用。
static void wait_meta_events_on_stream(kernel_meta_t* m, void* stream)
{
    if (!m || !real_cuStreamWaitEvent) return;
    if (is_capturing_stream(stream)) {
        LOG_D("wait_meta_events: stream=%p capturing → skip event wait '%s' "
              "(already decrypted at warmup; wait would break capture)",
              stream, m->name);
        return;
    }
    // root 自身
    if (__atomic_load_n(&m->evt_valid, __ATOMIC_ACQUIRE) && m->done_evt) {
        DEC_TRACE("consumer-wait-root-before name='%s' stream=%p event=%p",
                  m->name, stream, m->done_evt);
        real_cuStreamWaitEvent((CUstream)stream, (CUevent)m->done_evt, 0);
        DEC_TRACE("consumer-wait-root-after name='%s'", m->name);
    }
    // 直接 callee (闭包解密时它们也各自 record 了 event)
    for (uint32_t i = 0; i < m->num_callees; ++i) {
        kernel_meta_t* c = m->callees[i];
        if (c && __atomic_load_n(&c->evt_valid, __ATOMIC_ACQUIRE) && c->done_evt) {
            DEC_TRACE("consumer-wait-callee-before root='%s' callee='%s' "
                      "stream=%p event=%p", m->name, c->name, stream, c->done_evt);
            real_cuStreamWaitEvent((CUstream)stream, (CUevent)c->done_evt, 0);
            DEC_TRACE("consumer-wait-callee-after root='%s' callee='%s'",
                      m->name, c->name);
        }
    }
}

static void decrypt_closure(kernel_meta_t* root, void* stream, int is_oob)
{
    if (!root) return;
    if (__atomic_load_n(&root->decrypted, __ATOMIC_ACQUIRE) &&
        root->num_callees == 0) return;

    #define MAX_CLOSURE_NODES 256
    kernel_meta_t* queue[MAX_CLOSURE_NODES];
    kernel_meta_t* visited[MAX_CLOSURE_NODES];
    int qhead = 0, qtail = 0, n_vis = 0;

    queue[qtail++] = root;
    int n_decrypted = 0;

    while (qhead < qtail) {
        kernel_meta_t* cur = queue[qhead++];

        int already = 0;
        for (int i = 0; i < n_vis; ++i) if (visited[i] == cur) { already = 1; break; }
        if (already) continue;
        if (n_vis < MAX_CLOSURE_NODES) visited[n_vis++] = cur;

        if (!__atomic_load_n(&cur->decrypted, __ATOMIC_ACQUIRE)) {
            pthread_mutex_lock(&cur->lock);
            if (!__atomic_load_n(&cur->decrypted, __ATOMIC_RELAXED)) {
                // 非 OOB (is_oob==0) = 普通 launch = 在应用流上并行解密 (use_app_stream=1);
                // OOB (is_oob==1)    = graph instantiate 兜底 = 专用流 + host sync (use_app_stream=0)。
                if (decrypt_one_meta_locked(cur, stream, is_oob, /*use_app_stream=*/!is_oob) == 0) {
                    n_decrypted++;
                    if (is_oob) {
                        __atomic_fetch_add(&g_hook_stats.cubin_decrypt_oob_metas, 1,
                                             __ATOMIC_RELAXED);
                    } else {
                        __atomic_fetch_add(&g_hook_stats.cubin_decrypt_first_metas, 1,
                                             __ATOMIC_RELAXED);
                    }
                }
            }
            pthread_mutex_unlock(&cur->lock);
        }

        for (uint32_t i = 0; i < cur->num_callees; ++i) {
            if (cur->callees[i] && qtail < MAX_CLOSURE_NODES) {
                queue[qtail++] = cur->callees[i];
            }
        }
    }
    LOG_D("decrypt_closure(root='%s'): visited=%d, newly=%d %s",
          root->name, n_vis, n_decrypted, is_oob ? "(OOB)" : "(stream)");

    #undef MAX_CLOSURE_NODES
}

// CUDA 13 libcudart may keep per-thread launch state active while calling the
// Driver entry point.  Even Driver-only nested work on that same thread can
// prevent the outer Runtime call from completing.  A fixed worker performs
// the complete decrypt closure on the primary context and synchronizes the
// private decrypt stream before waking the intercepted application thread.
typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t  have_job;
    pthread_cond_t  finished;
    pthread_t       thread;
    CUfunction      func;
    kernel_meta_t*  meta;
    int             pending;
    int             done;
    int             started;
    int             failed;
} decrypt_worker_t;

static decrypt_worker_t g_dec_worker = {
    PTHREAD_MUTEX_INITIALIZER,
    PTHREAD_COND_INITIALIZER,
    PTHREAD_COND_INITIALIZER,
    (pthread_t)0, NULL, NULL, 0, 0, 0, 0
};
static pthread_once_t g_dec_worker_once = PTHREAD_ONCE_INIT;
static int g_decrypt_worker_enabled = 0;

static void* decrypt_worker_main(void* unused)
{
    (void)unused;
    CUcontext ctx = (CUcontext)hook_get_init_context();
    CUresult ctx_rc = (ctx && real_cuCtxSetCurrent)
        ? real_cuCtxSetCurrent(ctx) : (CUresult)-1;
    DEC_TRACE("worker-start ctx=%p rc=%d", (void*)ctx, (int)ctx_rc);

    pthread_mutex_lock(&g_dec_worker.mutex);
    if (ctx_rc != 0) g_dec_worker.failed = 1;
    for (;;) {
        while (!g_dec_worker.pending)
            pthread_cond_wait(&g_dec_worker.have_job, &g_dec_worker.mutex);

        CUfunction f = g_dec_worker.func;
        kernel_meta_t* m = g_dec_worker.meta;
        g_dec_worker.pending = 0;
        pthread_mutex_unlock(&g_dec_worker.mutex);

        int previous_in_hook = g_in_hook;
        g_in_hook = 1;
        DEC_TRACE("worker-job-before name='%s' f=%p", m ? m->name : "(null)",
                  (void*)f);
        if (!g_dec_worker.failed && m) {
            force_kernel_load(f);
            // NULL application stream forces the private decrypt stream while
            // preserving first-launch accounting (is_oob=0).
            decrypt_closure(m, NULL, 0);
            if (real_cuStreamSynchronize) {
                void* ds = hook_get_decrypt_stream();
                CUresult sync_rc = real_cuStreamSynchronize((CUstream)ds);
                DEC_TRACE("worker-job-sync name='%s' stream=%p rc=%d",
                          m->name, ds, (int)sync_rc);
                if (sync_rc != 0) g_dec_worker.failed = 1;
            }
        }
        DEC_TRACE("worker-job-after name='%s' failed=%d", m ? m->name : "(null)",
                  g_dec_worker.failed);
        g_in_hook = previous_in_hook;

        pthread_mutex_lock(&g_dec_worker.mutex);
        g_dec_worker.done = 1;
        pthread_cond_signal(&g_dec_worker.finished);
    }
    return NULL;
}

static void decrypt_worker_start_once(void)
{
    int rc = pthread_create(&g_dec_worker.thread, NULL, decrypt_worker_main, NULL);
    if (rc == 0) {
        g_dec_worker.started = 1;
    } else {
        g_dec_worker.failed = 1;
        LOG_E("decrypt worker pthread_create failed rc=%d", rc);
    }
}

static int decrypt_on_worker(CUfunction f, kernel_meta_t* m)
{
    pthread_once(&g_dec_worker_once, decrypt_worker_start_once);
    if (!g_dec_worker.started || g_dec_worker.failed) return -1;

    pthread_mutex_lock(&g_dec_worker.mutex);
    g_dec_worker.func = f;
    g_dec_worker.meta = m;
    g_dec_worker.done = 0;
    g_dec_worker.pending = 1;
    pthread_cond_signal(&g_dec_worker.have_job);
    while (!g_dec_worker.done)
        pthread_cond_wait(&g_dec_worker.finished, &g_dec_worker.mutex);
    int failed = g_dec_worker.failed;
    pthread_mutex_unlock(&g_dec_worker.mutex);
    return failed ? -1 : 0;
}

// ★ capture 检测调试开关: 1=每次 launch 打印 4 个 API 的返回 (日志巨大, 仅定位用);
//   0=静默。改这一个值即可关。默认 1 (你要求"都打印")。
static int g_cap_debug = 1;

// ★ 解密后【额外】host 同步开关。默认 0 = 纯异步 (event 排序已保证正确性)。
//   HOOK_SYNC_AFTER_DECRYPT=1 时在 event 之外再做一次 host cuStreamSynchronize,
//   作为调试/老 driver (event 符号缺失) 的兜底。在 launch_register 里按 env 覆盖。
static int g_sync_after_decrypt = 0;

static void ensure_decrypted_on_stream(CUfunction f, kernel_meta_t* m, void* stream)
{
    if (!m) return;
    if (__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE) &&
        m->num_callees == 0) return;
    LOG_D("ensure '%s' on stream=%p (callees=%u)", m->name, stream, m->num_callees);
    if (g_decrypt_worker_enabled) {
        DEC_TRACE("ensure-worker-before name='%s' f=%p", m->name, (void*)f);
        int worker_rc = decrypt_on_worker(f, m);
        DEC_TRACE("ensure-worker-after name='%s' rc=%d", m->name, worker_rc);
        if (worker_rc == 0) {
            // The worker synchronized the private decrypt stream, so no event
            // insertion or CUDA call is needed on the Runtime callback thread.
            __atomic_fetch_add(&g_hook_stats.cubin_decrypt_first_triggers, 1,
                               __ATOMIC_RELAXED);
            return;
        }
        LOG_E("decrypt worker failed for '%s'; falling back to inline path", m->name);
    }
    DEC_TRACE("ensure-force-load-before name='%s' f=%p stream=%p", m->name, f, stream);
    force_kernel_load(f);
    DEC_TRACE("ensure-force-load-after name='%s'", m->name);
    DEC_TRACE("ensure-closure-before name='%s'", m->name);
    decrypt_closure(m, stream, 0);
    DEC_TRACE("ensure-closure-after name='%s'", m->name);

    // ★ 异步排序 (取代旧的 host cuStreamSynchronize):
    //   解密已排到【专用解密流】并 record 了 done_evt。这里把本次 launch 所用的
    //   stream 通过 cuStreamWaitEvent 依赖到 done_evt 上 —— GPU 侧 happens-before,
    //   host 不阻塞。无论目标 kernel 之后走哪条 stream, 只要它 launch 前调了本函数
    //   (每个 launch 入口都调), .text 都保证已解密。跨线程共享 callee 也安全: 见
    //   wait_meta_events_on_stream 会等所有 callee 的 event。
    DEC_TRACE("ensure-consumer-wait-before name='%s'", m->name);
    wait_meta_events_on_stream(m, stream);
    DEC_TRACE("ensure-consumer-wait-after name='%s'", m->name);

    // ★ 兼容开关: HOOK_SYNC_AFTER_DECRYPT=1 时【额外】做一次 host 同步 (调试/兜底,
    //   例如 event 符号缺失的老 driver)。默认 0 = 纯异步, 不阻塞 host。
    if (g_sync_after_decrypt && real_cuStreamSynchronize) {
        void* ds = hook_get_decrypt_stream();
        DEC_TRACE("ensure-sync-before name='%s' stream=%p", m->name,
                  ds ? ds : stream);
        CUresult sync_rc = real_cuStreamSynchronize((CUstream)(ds ? ds : stream));
        DEC_TRACE("ensure-sync-after name='%s' rc=%d", m->name, (int)sync_rc);
    }
    __atomic_fetch_add(&g_hook_stats.cubin_decrypt_first_triggers, 1, __ATOMIC_RELAXED);
}

static void ensure_decrypted_oob(CUfunction f, kernel_meta_t* m)
{
    if (!m) return;
    if (__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE) &&
        m->num_callees == 0) return;
    LOG_D("ensure '%s' OOB (callees=%u)", m->name, m->num_callees);
    force_kernel_load(f);
    decrypt_closure(m, NULL, 1);
    // ★ OOB (graph instantiate) 路径必须【host 同步】, 不能只靠 event:
    //   解密发生在 instantiate 时, 而 graph 在之后某次 cuGraphLaunch 才在 app 流上
    //   replay。event 无法跨越 "instantiate→(未来的)replay" 这道边界 (那时我们无从
    //   给未知的 replay 流插 wait)。instantiate 本就是 out-of-band 时刻, 一次有界
    //   host 同步可接受, 保证 replay 前 .text 已是明文。
    if (real_cuStreamSynchronize) {
        void* ds = hook_get_decrypt_stream();
        real_cuStreamSynchronize((CUstream)ds);   // ds==NULL → 同步默认流, 亦可
    }
    __atomic_fetch_add(&g_hook_stats.cubin_decrypt_oob_triggers, 1, __ATOMIC_RELAXED);
}

// 用 4 个 API 查同一个 stream 的 capture 状态, 任一报 capturing 即算 capturing。
// 背景: PTDS 编译下 sglang 用 ptsz 语义, 非 ptsz 的 cuStreamIsCapturing 查不到 →
//   必须同时问 ptsz 变体与 GetCaptureInfo, 取并集才可靠。
static int is_capturing_stream(CUstream stream)
{
    CUstreamCaptureStatus s_is = CU_STREAM_CAPTURE_STATUS_NONE;   // IsCapturing
    CUstreamCaptureStatus s_isp = CU_STREAM_CAPTURE_STATUS_NONE;  // IsCapturing_ptsz
    CUstreamCaptureStatus s_gi = CU_STREAM_CAPTURE_STATUS_NONE;   // GetCaptureInfo
    CUstreamCaptureStatus s_gip = CU_STREAM_CAPTURE_STATUS_NONE;  // GetCaptureInfo_ptsz
    cuuint64_t id_dummy = 0;   // GetCaptureInfo 的 id 出参, 不用

    int have_is  = (real_cuStreamIsCapturing       != NULL);
    int have_isp = (real_cuStreamIsCapturing_ptsz  != NULL);
    int have_gi  = (real_cuStreamGetCaptureInfo     != NULL);
    int have_gip = (real_cuStreamGetCaptureInfo_ptsz != NULL);

    if (have_is)  real_cuStreamIsCapturing(stream, &s_is);
    if (have_isp) real_cuStreamIsCapturing_ptsz(stream, &s_isp);
    if (have_gi)  real_cuStreamGetCaptureInfo(stream, &s_gi, &id_dummy);
    if (have_gip) real_cuStreamGetCaptureInfo_ptsz(stream, &s_gip, &id_dummy);

    int capturing =
        (s_is  != CU_STREAM_CAPTURE_STATUS_NONE) ||
        (s_isp != CU_STREAM_CAPTURE_STATUS_NONE) ||
        (s_gi  != CU_STREAM_CAPTURE_STATUS_NONE) ||
        (s_gip != CU_STREAM_CAPTURE_STATUS_NONE);

    if (g_cap_debug) {
        // 每个 API: 'x'=未解析(NULL), 否则打 status 数值
        LOG_I("is_capturing(stream=%p) → capturing=%d  "
              "IsCap=%s%d IsCap_ptsz=%s%d GetInfo=%s%d GetInfo_ptsz=%s%d",
              stream, capturing,
              have_is  ? "" : "x", s_is,
              have_isp ? "" : "x", s_isp,
              have_gi  ? "" : "x", s_gi,
              have_gip ? "" : "x", s_gip);
    }
    return capturing;
}


// =============================================================================
// GetFunction 系列 hook
// =============================================================================

CUresult HOOK_cuModuleGetFunction(CUfunction* func, void* mod, const char* name)
{
    HOOK_API_HIT(HOOK_API_cuModuleGetFunction);
    if (!real_cuModuleGetFunction) return (CUresult)-1;

    // ★ 防重入: 原语/integrity 内部调用时 (g_in_hook=1), 只透传真函数,
    //   不打 ENTER 日志、不做 meta 绑定 / export-table trick。
    if (g_in_hook) {
        return real_cuModuleGetFunction(func, mod, name);
    }

    LOG_I("ENTER cuModuleGetFunction name=%s mod=%p", name ? name : "(null)", mod);
    CUresult r = real_cuModuleGetFunction(func, mod, name);

    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin)
        return r;

    if (r == 0 && func && *func && mod && name) {
        hook_cubin_dump_register(*func, name);   // ★ DUMP-FUNC
        kernel_meta_t* m = hook_cubin_pending_lookup(mod, name);
        if (m) {
            hook_cubin_func_register(*func, m);
            if (!m->func_handle) {
                m->func_handle = *func;
                if (!m->gpu_addr) {
                    uint64_t a = hook_cubin_get_gpu_func_addr(*func);
                    if (a) m->gpu_addr = (void*)a;
                }
            }
            LOG_D("cuModuleGetFunction '%s' → func=%p meta=%p gpu_addr=%p",
                  name, *func, (void*)m, m->gpu_addr);
        }
    }
    return r;
}

CUresult HOOK_cuLibraryGetKernel(CUkernel* khandle, void* lib, const char* name)
{
    HOOK_API_HIT(HOOK_API_cuLibraryGetKernel);
    if (!real_cuLibraryGetKernel) return (CUresult)-1;

    // ★ 防重入: 原语/integrity 内部调用 (g_in_hook=1) 时只透传真函数,
    //   不做 meta 绑定 / export-table trick, 避免污染原语自己的 kernel。
    if (g_in_hook) {
        return real_cuLibraryGetKernel(khandle, lib, name);
    }

    LOG_I("ENTER cuLibraryGetKernel name=%s lib=%p", name ? name : "(null)", lib);
    CUresult r = real_cuLibraryGetKernel(khandle, lib, name);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin)
        return r;
    if (r == 0 && khandle && *khandle && lib && name) {
        hook_cubin_dump_register((CUfunction)(void*)*khandle, name);  // ★ DUMP-FUNC
        kernel_meta_t* m = hook_cubin_pending_lookup(lib, name);
        if (m) {
            hook_cubin_khandle_register(*khandle, m);
            hook_cubin_func_register((CUfunction)(void*)*khandle, m);
            if (!m->func_handle) {
                m->func_handle = (CUfunction)(void*)*khandle;
                if (!m->gpu_addr) {
                    uint64_t a = hook_cubin_get_gpu_func_addr(m->func_handle);
                    if (a) m->gpu_addr = (void*)a;
                }
            }
            LOG_I("cuLibraryGetKernel '%s' khandle=%p meta=%p (dual-registered)",
                  name, (void*)*khandle, (void*)m);
        }
    }
    return r;
}

CUresult HOOK_cuKernelGetFunction(CUfunction* func, CUkernel khandle)
{
    HOOK_API_HIT(HOOK_API_cuKernelGetFunction);
    if (!real_cuKernelGetFunction) return (CUresult)-1;

    // ★ 防重入: 同上
    if (g_in_hook) {
        return real_cuKernelGetFunction(func, khandle);
    }

    LOG_I("ENTER cuKernelGetFunction khandle=%p", khandle);
    CUresult r = real_cuKernelGetFunction(func, khandle);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin)
        return r;
    if (r == 0 && func && *func && khandle) {
        // ★ DUMP-FUNC: khandle 在 cuLibraryGetKernel 时按名登记过, 续链到真 func
        const char* dn = hook_cubin_dump_name_for((CUfunction)(void*)khandle);
        if (dn) hook_cubin_dump_register(*func, dn);
        kernel_meta_t* m = hook_cubin_khandle_lookup(khandle);
        if (m) {
            hook_cubin_func_register(*func, m);
            if (!m->func_handle) {
                m->func_handle = *func;
                if (!m->gpu_addr) {
                    uint64_t a = hook_cubin_get_gpu_func_addr(*func);
                    if (a) m->gpu_addr = (void*)a;
                }
            }
            LOG_D("cuKernelGetFunction khandle=%p → func=%p meta=%p gpu_addr=%p",
                  (void*)khandle, *func, (void*)m, m->gpu_addr);
        }
    }
    return r;
}

CUresult HOOK_cuLibraryGetUnifiedFunction(void** fptr_out, void* lib, const char* name)
{
    HOOK_API_HIT(HOOK_API_cuLibraryGetUnifiedFunction);
    if (!real_cuLibraryGetUnifiedFunction) return (CUresult)-1;

    // ★ 防重入: 同上
    if (g_in_hook) {
        return real_cuLibraryGetUnifiedFunction(fptr_out, lib, name);
    }

    LOG_I("ENTER cuLibraryGetUnifiedFunction name=%s lib=%p",
          name ? name : "(null)", lib);
    CUresult r = real_cuLibraryGetUnifiedFunction(fptr_out, lib, name);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin)
        return r;
    if (r == 0 && fptr_out && *fptr_out && lib && name) {
        hook_cubin_dump_register((CUfunction)(void*)*fptr_out, name);  // ★ DUMP-FUNC
        kernel_meta_t* m = hook_cubin_pending_lookup(lib, name);
        if (m) {
            hook_cubin_func_register((CUfunction)(void*)*fptr_out, m);
            if (!m->func_handle) {
                m->func_handle = (CUfunction)(void*)*fptr_out;
                if (!m->gpu_addr) {
                    uint64_t a = hook_cubin_get_gpu_func_addr(m->func_handle);
                    if (a) m->gpu_addr = (void*)a;
                }
            }
            LOG_I("cuLibraryGetUnifiedFunction '%s' fptr=%p meta=%p (registered)",
                  name, *fptr_out, (void*)m);
        }
    }
    return r;
}

// =============================================================================
// Launch 系列 hook (3 个变体)
// =============================================================================

static CUresult finish_uva_launch(hook_uva_launch_ctx_t* ctx,
                                  CUresult launch_rc)
{
    if (!ctx || ctx->n_swaps <= 0) return launch_rc;
    CUresult cleanup_rc = hook_uva_post_launch_cleanup(ctx, launch_rc == 0);
    /* Preserve the original launch error.  Once submission succeeds, however,
     * write-back/synchronize/authentication failure is the operation result. */
    return launch_rc != 0 ? launch_rc : cleanup_rc;
}

CUresult HOOK_cuLaunchKernel(CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream stream,
    void** params, void** extra)
{
    HOOK_API_HIT(HOOK_API_cuLaunchKernel);
    DEC_TRACE("driver-launch-enter f=%p stream=%p in_hook=%d", (void*)f,
              (void*)stream, g_in_hook);
    if (g_in_hook)
        __atomic_fetch_add(&g_hook_stats.cubin_launch_internal, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_hook_stats.cubin_launch_app, 1, __ATOMIC_RELAXED);
    // ★ C2.1/C2.2: UVA arg scanner + encrypt-swap (env-gated, 默认零开销)
    hook_uva_launch_ctx_t uva_ctx = {0};
    DEC_TRACE("driver-launch-uva-scan-before f=%p in_hook=%d", (void*)f, g_in_hook);
    if (hook_uva_pre_launch_scan((void*)f, params, (void*)stream, &uva_ctx)) {
        return (CUresult)801;   // STRICT refuse (scanner 已 cleanup ctx)
    }
    DEC_TRACE("driver-launch-uva-scan-after f=%p swaps=%u", (void*)f,
              (unsigned)uva_ctx.n_swaps);
    CUresult _final_rc;
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin || g_in_hook
        || !real_cuLaunchKernel) {
        DEC_TRACE("driver-launch-passthrough-before f=%p real=%p in_hook=%d",
                  (void*)f, (void*)real_cuLaunchKernel, g_in_hook);
        _final_rc = real_cuLaunchKernel
             ? real_cuLaunchKernel(f, gx,gy,gz, bx,by,bz, shmem, stream, params, extra)
             : (CUresult)-1;
        DEC_TRACE("driver-launch-passthrough-after f=%p rc=%d", (void*)f,
                  (int)_final_rc);
        goto _uva_cleanup;
    }

    kernel_meta_t* m = hook_cubin_func_lookup(f);
    hook_cubin_dump_if_match(f);   // ★ DUMP-FUNC: no-op unless HOOK_DUMP_FUNC set
    if (m) {
        g_in_hook = 1;
        if (!__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) {
            LOG_I("FIRST launch '%s' f=%p grid=(%u,%u,%u) block=(%u,%u,%u) stream=%p",
                  m->name, f, gx,gy,gz, bx,by,bz, stream);
            if (is_capturing_stream(stream)) {
                __atomic_fetch_add(&g_hook_stats.cubin_capture_defers, 1,
                                     __ATOMIC_RELAXED);
                LOG_I("  → [GRAPH] CAPTURE detected on stream=%p, DEFER decrypt '%s' "
                      "(decrypted=%d) to cuGraphInstantiate. WARNING: if app executes "
                      "this kernel during capture, it runs CIPHERTEXT → illegal instruction!",
                      stream, m->name,
                      __atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE));
            } else {
                LOG_I("  → [GRAPH] non-capture stream=%p, decrypt-on-stream '%s'",
                      stream, m->name);
                ensure_decrypted_on_stream(f, m, stream);
            }
        } else {
            __atomic_fetch_add(&g_hook_stats.cubin_launch_hits_cached, 1,
                                 __ATOMIC_RELAXED);
            // ★ 缓存命中也必须等 event: 本条 stream 可能【从未】等过此 event
            //   (另一线程/另一条流做的解密)。幂等且廉价 (已完成的 event 近乎零成本)。
            if (!g_decrypt_worker_enabled) wait_meta_events_on_stream(m, stream);
        }
        g_in_hook = 0;
    } else {
        __atomic_fetch_add(&g_hook_stats.cubin_launch_nometa, 1, __ATOMIC_RELAXED);
        if (hook_cubin_nometa_should_log(f)) {
            LOG_D("nometa cuLaunchKernel f=%p stream=%p", f, stream);
        }
    }

    DEC_TRACE("driver-launch-app-real-before f=%p stream=%p", (void*)f,
              (void*)stream);
    _final_rc = real_cuLaunchKernel(f, gx,gy,gz, bx,by,bz, shmem, stream, params, extra);
    DEC_TRACE("driver-launch-app-real-after f=%p rc=%d", (void*)f,
              (int)_final_rc);
    if (decrypt_trace_enabled() && real_cuStreamSynchronize) {
        const char* sync_app = getenv("HOOK_SYNC_AFTER_APP_LAUNCH");
        if (sync_app && sync_app[0] == '1') {
            DEC_TRACE("driver-launch-app-sync-before f=%p stream=%p", (void*)f,
                      (void*)stream);
            CUresult app_sync_rc = real_cuStreamSynchronize(stream);
            DEC_TRACE("driver-launch-app-sync-after f=%p rc=%d", (void*)f,
                      (int)app_sync_rc);
        }
    }
_uva_cleanup:
    return finish_uva_launch(&uva_ctx, _final_rc);
}

CUresult HOOK_cuLaunchKernelEx(const void* config, CUfunction f,
                                void** params, void** extra)
{
    HOOK_API_HIT(HOOK_API_cuLaunchKernelEx);
    if (g_in_hook)
        __atomic_fetch_add(&g_hook_stats.cubin_launch_internal, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_hook_stats.cubin_launch_app, 1, __ATOMIC_RELAXED);
    // ★ C2.1/C2.2: UVA arg scanner + encrypt-swap
    CUstream _uva_stream = NULL;
    if (config) _uva_stream = ((const hook_CUlaunchConfig*)config)->hStream;
    hook_uva_launch_ctx_t uva_ctx = {0};
    if (hook_uva_pre_launch_scan((void*)f, params, (void*)_uva_stream, &uva_ctx)) {
        return (CUresult)801;
    }
    CUresult _final_rc;
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin || g_in_hook
        || !real_cuLaunchKernelEx) {
        _final_rc = real_cuLaunchKernelEx
             ? real_cuLaunchKernelEx(config, f, params, extra)
             : (CUresult)-1;
        goto _uva_cleanup;
    }

    kernel_meta_t* m = hook_cubin_func_lookup(f);
    hook_cubin_dump_if_match(f);   // ★ DUMP-FUNC
    if (m) {
        g_in_hook = 1;
        if (!__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) {
            // ★ cuLaunchKernelEx 的 stream 藏在 config 里 (不是直接参数), 解析出来
            //   才能跟 cuLaunchKernel 一样判 capture。镜像结构见文件顶部
            //   hook_CUlaunchConfig (字段布局对齐本机 cuda.h)。
            CUstream stream = NULL;
            if (config)
                stream = ((const hook_CUlaunchConfig*)config)->hStream;

            LOG_I("FIRST launchEx '%s' f=%p stream=%p", m->name, f, stream);
            if (is_capturing_stream(stream)) {
                __atomic_fetch_add(&g_hook_stats.cubin_capture_defers, 1,
                                     __ATOMIC_RELAXED);
                LOG_I("  → [GRAPH] CAPTURE detected on stream=%p, DEFER decrypt '%s' "
                      "(decrypted=%d) to cuGraphInstantiate. WARNING: if app executes "
                      "this kernel during capture, it runs CIPHERTEXT → illegal instruction!",
                      stream, m->name,
                      __atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE));
            } else {
                LOG_I("  → [GRAPH] non-capture stream=%p, decrypt-on-stream '%s'",
                      stream, m->name);
                ensure_decrypted_on_stream(f, m, stream);
            }
        } else {
            __atomic_fetch_add(&g_hook_stats.cubin_launch_hits_cached, 1,
                                 __ATOMIC_RELAXED);
            // ★ 缓存命中也等 event。stream 藏在 config 里, 重新取出。
            CUstream cs = NULL;
            if (config)
                cs = ((const hook_CUlaunchConfig*)config)->hStream;
            if (!g_decrypt_worker_enabled) wait_meta_events_on_stream(m, cs);
        }
        g_in_hook = 0;
    } else {
        __atomic_fetch_add(&g_hook_stats.cubin_launch_nometa, 1, __ATOMIC_RELAXED);
    }
    _final_rc = real_cuLaunchKernelEx(config, f, params, extra);
_uva_cleanup:
    return finish_uva_launch(&uva_ctx, _final_rc);
}

CUresult HOOK_cuLaunchCooperativeKernel(CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream stream, void** params)
{
    HOOK_API_HIT(HOOK_API_cuLaunchCooperativeKernel);
    if (g_in_hook)
        __atomic_fetch_add(&g_hook_stats.cubin_launch_internal, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_hook_stats.cubin_launch_app, 1, __ATOMIC_RELAXED);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin || g_in_hook
        || !real_cuLaunchCooperativeKernel) {
        return real_cuLaunchCooperativeKernel
             ? real_cuLaunchCooperativeKernel(f, gx,gy,gz, bx,by,bz, shmem, stream, params)
             : (CUresult)-1;
    }

    kernel_meta_t* m = hook_cubin_func_lookup(f);
    hook_cubin_dump_if_match(f);   // ★ DUMP-FUNC
    if (m) {
        g_in_hook = 1;
        if (!__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) {
            LOG_I("FIRST coop launch '%s' f=%p", m->name, f);
            if (is_capturing_stream(stream)) {
                __atomic_fetch_add(&g_hook_stats.cubin_capture_defers, 1,
                                     __ATOMIC_RELAXED);
                LOG_I("  → [GRAPH] coop CAPTURE on stream=%p, DEFER '%s' "
                      "(may execute ciphertext during capture!)", stream, m->name);
            } else {
                ensure_decrypted_on_stream(f, m, stream);
            }
        } else {
            __atomic_fetch_add(&g_hook_stats.cubin_launch_hits_cached, 1,
                                 __ATOMIC_RELAXED);
            if (!g_decrypt_worker_enabled) wait_meta_events_on_stream(m, stream);
        }
        g_in_hook = 0;
    } else {
        __atomic_fetch_add(&g_hook_stats.cubin_launch_nometa, 1, __ATOMIC_RELAXED);
    }
    return real_cuLaunchCooperativeKernel(f, gx,gy,gz, bx,by,bz, shmem, stream, params);
}


// =============================================================================
// Graph Instantiate 系列 (3 个变体)
// =============================================================================

static void graph_decrypt_all_kernels(CUgraph graph)
{
    __atomic_fetch_add(&g_hook_stats.cubin_graphs_instantiated, 1, __ATOMIC_RELAXED);

    if (!real_cuGraphGetNodes || !real_cuGraphNodeGetType ||
        !real_cuGraphKernelNodeGetParams) {
        LOG_W("graph traversal symbols missing, skip OOB decrypt");
        return;
    }

    size_t num = 0;
    real_cuGraphGetNodes(graph, NULL, &num);
    LOG_I("[GRAPH] instantiate: graph=%p has %zu node(s) total, scanning for kernels",
          graph, num);
    if (num == 0) return;

    CUgraphNode* nodes = (CUgraphNode*)calloc(num, sizeof(CUgraphNode));
    if (!nodes) return;
    real_cuGraphGetNodes(graph, nodes, &num);

    int n_kernel_nodes = 0, n_decrypted = 0, n_already = 0, n_unknown = 0;
    for (size_t i = 0; i < num; ++i) {
        CUgraphNodeType t = -1;
        real_cuGraphNodeGetType(nodes[i], &t);
        if (t != CU_GRAPH_NODE_TYPE_KERNEL) continue;
        n_kernel_nodes++;

        cuda_kernel_node_params_local p;
        memset(&p, 0, sizeof(p));
        real_cuGraphKernelNodeGetParams(nodes[i], &p);
        if (!p.func) continue;

        kernel_meta_t* m = hook_cubin_func_lookup(p.func);
        if (!m) {
            n_unknown++;
            LOG_I("  [GRAPH] node[%zu] func=%p UNKNOWN (no meta — not from our load, "
                  "or func not registered). If this kernel is encrypted, replay will crash!",
                  i, p.func);
            continue;
        }
        if (__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) { n_already++; continue; }

        LOG_I("  [GRAPH] node[%zu] '%s' decrypted=0 → OOB decrypt now", i, m->name);
        ensure_decrypted_oob(p.func, m);
        n_decrypted++;
    }
    free(nodes);

    LOG_I("[GRAPH] instantiate done: %d kernel node(s) (decrypted=%d already=%d unknown=%d)",
          n_kernel_nodes, n_decrypted, n_already, n_unknown);
}

CUresult HOOK_cuGraphInstantiate(CUgraphExec* exec, CUgraph graph,
                                  CUgraphNode* err_node, char* log, size_t log_size)
{
    HOOK_API_HIT(HOOK_API_cuGraphInstantiate);
    if (g_hook_cfg.passthrough || g_graph_lifecycle_depth ||
        (!g_hook_cfg.enable_cubin && !hook_graph_lifecycle_enabled())
        || !real_cuGraphInstantiate) {
        return real_cuGraphInstantiate
             ? real_cuGraphInstantiate(exec, graph, err_node, log, log_size)
             : (CUresult)-1;
    }
    hook_graph_copy_prepare_t* copy_prep = NULL;
    CUresult prep_rc = hook_graph_copy_prepare(graph, 0, &copy_prep);
    if (prep_rc != 0) return prep_rc;
    CUgraph instantiate_graph =
        hook_graph_copy_instantiate_graph(copy_prep, graph);
    ++g_graph_lifecycle_depth;
    int previous_in_hook = g_in_hook;
    g_in_hook = 1;
    CUresult r = real_cuGraphInstantiate(exec, instantiate_graph,
                                         err_node, log, log_size);
    g_in_hook = previous_in_hook;
    r = hook_graph_copy_finish(copy_prep, r, r == 0 && exec ? *exec : NULL);
    if (r != 0 && exec) *exec = NULL;
    if (r == 0 && g_hook_cfg.enable_cubin) graph_decrypt_all_kernels(graph);
    --g_graph_lifecycle_depth;
    return r;
}

CUresult HOOK_cuGraphInstantiateWithFlags(CUgraphExec* exec, CUgraph graph,
                                            uint64_t flags)
{
    HOOK_API_HIT(HOOK_API_cuGraphInstantiateWithFlags);
    if (g_hook_cfg.passthrough || g_graph_lifecycle_depth ||
        (!g_hook_cfg.enable_cubin && !hook_graph_lifecycle_enabled())
        || !real_cuGraphInstantiateWithFlags) {
        return real_cuGraphInstantiateWithFlags
             ? real_cuGraphInstantiateWithFlags(exec, graph, flags)
             : (CUresult)-1;
    }
    hook_graph_copy_prepare_t* copy_prep = NULL;
    CUresult prep_rc = hook_graph_copy_prepare(graph, flags, &copy_prep);
    if (prep_rc != 0) return prep_rc;
    CUgraph instantiate_graph =
        hook_graph_copy_instantiate_graph(copy_prep, graph);
    ++g_graph_lifecycle_depth;
    int previous_in_hook = g_in_hook;
    g_in_hook = 1;
    CUresult r = real_cuGraphInstantiateWithFlags(exec, instantiate_graph, flags);
    g_in_hook = previous_in_hook;
    r = hook_graph_copy_finish(copy_prep, r, r == 0 && exec ? *exec : NULL);
    if (r != 0 && exec) *exec = NULL;
    if (r == 0 && g_hook_cfg.enable_cubin) graph_decrypt_all_kernels(graph);
    --g_graph_lifecycle_depth;
    return r;
}

CUresult HOOK_cuGraphInstantiateWithParams(CUgraphExec* exec, CUgraph graph,
                                            void* params)
{
    HOOK_API_HIT(HOOK_API_cuGraphInstantiateWithParams);
    if (g_hook_cfg.passthrough || g_graph_lifecycle_depth ||
        (!g_hook_cfg.enable_cubin && !hook_graph_lifecycle_enabled())
        || !real_cuGraphInstantiateWithParams) {
        return real_cuGraphInstantiateWithParams
             ? real_cuGraphInstantiateWithParams(exec, graph, params)
             : (CUresult)-1;
    }
    uint64_t instantiate_flags = params ? *(const uint64_t*)params : 0;
    hook_graph_copy_prepare_t* copy_prep = NULL;
    CUresult prep_rc = hook_graph_copy_prepare(
        graph, instantiate_flags, &copy_prep);
    if (prep_rc != 0) return prep_rc;
    CUgraph instantiate_graph =
        hook_graph_copy_instantiate_graph(copy_prep, graph);
    ++g_graph_lifecycle_depth;
    int previous_in_hook = g_in_hook;
    g_in_hook = 1;
    CUresult r = real_cuGraphInstantiateWithParams(exec, instantiate_graph,
                                                   params);
    g_in_hook = previous_in_hook;
    r = hook_graph_copy_finish(copy_prep, r, r == 0 && exec ? *exec : NULL);
    if (r != 0 && exec) *exec = NULL;
    if (r == 0 && g_hook_cfg.enable_cubin) graph_decrypt_all_kernels(graph);
    --g_graph_lifecycle_depth;
    return r;
}


// ─────────────────────────────────────────────────────────────────
// HOOK_cuGraphLaunch — graph 执行入口 (新增, 主要为可观测性)
//
// 解密模型回顾: graph 的 kernel 在 cuGraphInstantiate 时由 graph_decrypt_all_kernels
//   OOB 解密 (兜底)。graph launch 本身【不触发解密】—— 它执行的是已实例化的 exec,
//   此刻 SASS 应该已是明文 (instantiate 时解过)。
//
// 本 hook 不做解密 (拿到的是 CUgraphExec, 无法直接遍历 kernel node), 只打 log:
//   - 记录 graph launch 发生 (第几次、哪个 exec、哪个 stream)
//   - 提示: 若 instantiate 阶段日志里有 UNKNOWN 节点 (func 无 meta), 那些 kernel
//     可能仍是密文, 这次 launch 会执行密文 → illegal instruction。排查 graph
//     问题时, 对照 instantiate 的 "[GRAPH] instantiate done" 统计看 unknown 数。
//
// 首次 launch 单独 INFO (便于定位), 之后降为 DEBUG 防刷屏。
// ─────────────────────────────────────────────────────────────────
CUresult HOOK_cuGraphLaunch(CUgraphExec exec, CUstream stream)
{
    HOOK_API_HIT(HOOK_API_cuGraphLaunch);
    if (g_hook_cfg.passthrough || g_graph_lifecycle_depth ||
        (!g_hook_cfg.enable_cubin && !hook_graph_lifecycle_enabled())
        || !real_cuGraphLaunch) {
        return real_cuGraphLaunch
             ? real_cuGraphLaunch(exec, stream)
             : (CUresult)-1;
    }

    ++g_graph_lifecycle_depth;
    CUgraphExec selected_exec = exec;
    CUresult copy_rc = hook_graph_copy_before_launch(
        exec, stream, 0, &selected_exec);
    if (copy_rc != 0) {
        --g_graph_lifecycle_depth;
        return copy_rc;
    }

    // 用一个静态原子计数区分"首次/后续"(仅用于日志降噪, 非精确 per-exec)。
    static uint64_t g_graph_launch_count = 0;
    uint64_t n = __atomic_fetch_add(&g_graph_launch_count, 1, __ATOMIC_RELAXED);

    if (n == 0) {
        LOG_I("[GRAPH] FIRST cuGraphLaunch exec=%p stream=%p — graph kernels should "
              "already be DECRYPTED (done at cuGraphInstantiate). If instantiate logged "
              "UNKNOWN nodes, those run CIPHERTEXT here → illegal instruction.",
              (void*)exec, (void*)stream);
    } else {
        LOG_D("[GRAPH] cuGraphLaunch #%llu exec=%p stream=%p",
              (unsigned long long)n, (void*)exec, (void*)stream);
    }

    CUresult launch_rc = real_cuGraphLaunch(selected_exec, stream);
    CUresult result = hook_graph_copy_after_launch(
        exec, selected_exec, stream, 0, launch_rc);
    --g_graph_lifecycle_depth;
    return result;
}


// =============================================================================
// ★ PTDS 修复: _ptsz 变体 thunk。函数体与 base 版逐字相同, 仅最后调用的 real 不同。
//   PTDS 编译的 runtime (sglang/CUTLASS-DSL) 通过 cuGetProcAddress(flags=PTDS)
//   或 dlsym("..._ptsz") 拿到这些, 派发器据此交出对应变体, 语义不再被改成 legacy。
// =============================================================================
CUresult HOOK_cuLaunchKernel_ptsz(CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream stream,
    void** params, void** extra)
{
    HOOK_API_HIT(HOOK_API_cuLaunchKernel);
    DEC_TRACE("driver-launch-ptsz-enter f=%p stream=%p in_hook=%d", (void*)f,
              (void*)stream, g_in_hook);
    if (g_in_hook)
        __atomic_fetch_add(&g_hook_stats.cubin_launch_internal, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_hook_stats.cubin_launch_app, 1, __ATOMIC_RELAXED);
    // ★ C2.1/C2.2: UVA arg scanner + encrypt-swap
    hook_uva_launch_ctx_t uva_ctx = {0};
    DEC_TRACE("driver-launch-ptsz-uva-before f=%p in_hook=%d", (void*)f, g_in_hook);
    if (hook_uva_pre_launch_scan((void*)f, params, (void*)stream, &uva_ctx)) {
        return (CUresult)801;
    }
    DEC_TRACE("driver-launch-ptsz-uva-after f=%p swaps=%u", (void*)f,
              (unsigned)uva_ctx.n_swaps);
    CUresult _final_rc;
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin || g_in_hook
        || !real_cuLaunchKernel_ptsz) {
        DEC_TRACE("driver-launch-ptsz-passthrough-before f=%p real=%p in_hook=%d",
                  (void*)f, (void*)real_cuLaunchKernel_ptsz, g_in_hook);
        _final_rc = real_cuLaunchKernel_ptsz
             ? real_cuLaunchKernel_ptsz(f, gx,gy,gz, bx,by,bz, shmem, stream, params, extra)
             : (CUresult)-1;
        DEC_TRACE("driver-launch-ptsz-passthrough-after f=%p rc=%d", (void*)f,
                  (int)_final_rc);
        goto _uva_cleanup;
    }

    kernel_meta_t* m = hook_cubin_func_lookup(f);
    hook_cubin_dump_if_match(f);
    if (m) {
        g_in_hook = 1;
        if (!__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) {
            LOG_I("FIRST launch(ptsz) '%s' f=%p grid=(%u,%u,%u) block=(%u,%u,%u) stream=%p",
                  m->name, f, gx,gy,gz, bx,by,bz, stream);
            if (is_capturing_stream(stream)) {
                __atomic_fetch_add(&g_hook_stats.cubin_capture_defers, 1, __ATOMIC_RELAXED);
                LOG_I("  → [GRAPH] CAPTURE on stream=%p, DEFER decrypt '%s' to instantiate "
                      "(ciphertext if executed during capture!)", stream, m->name);
            } else {
                ensure_decrypted_on_stream(f, m, stream);
            }
        } else {
            __atomic_fetch_add(&g_hook_stats.cubin_launch_hits_cached, 1, __ATOMIC_RELAXED);
            if (!g_decrypt_worker_enabled) wait_meta_events_on_stream(m, stream);
        }
        g_in_hook = 0;
    } else {
        __atomic_fetch_add(&g_hook_stats.cubin_launch_nometa, 1, __ATOMIC_RELAXED);
        if (hook_cubin_nometa_should_log(f)) {
            LOG_D("nometa cuLaunchKernel_ptsz f=%p stream=%p", f, stream);
        }
    }
    _final_rc = real_cuLaunchKernel_ptsz(f, gx,gy,gz, bx,by,bz, shmem, stream, params, extra);
_uva_cleanup:
    return finish_uva_launch(&uva_ctx, _final_rc);
}

CUresult HOOK_cuLaunchKernelEx_ptsz(const void* config, CUfunction f,
                                     void** params, void** extra)
{
    HOOK_API_HIT(HOOK_API_cuLaunchKernelEx);
    if (g_in_hook)
        __atomic_fetch_add(&g_hook_stats.cubin_launch_internal, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_hook_stats.cubin_launch_app, 1, __ATOMIC_RELAXED);
    // ★ C2.1/C2.2: UVA arg scanner + encrypt-swap
    CUstream _uva_stream = NULL;
    if (config) _uva_stream = ((const hook_CUlaunchConfig*)config)->hStream;
    hook_uva_launch_ctx_t uva_ctx = {0};
    if (hook_uva_pre_launch_scan((void*)f, params, (void*)_uva_stream, &uva_ctx)) {
        return (CUresult)801;
    }
    CUresult _final_rc;
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin || g_in_hook
        || !real_cuLaunchKernelEx_ptsz) {
        _final_rc = real_cuLaunchKernelEx_ptsz
             ? real_cuLaunchKernelEx_ptsz(config, f, params, extra)
             : (CUresult)-1;
        goto _uva_cleanup;
    }

    kernel_meta_t* m = hook_cubin_func_lookup(f);
    hook_cubin_dump_if_match(f);
    if (m) {
        g_in_hook = 1;
        if (!__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) {
            CUstream stream = NULL;
            if (config)
                stream = ((const hook_CUlaunchConfig*)config)->hStream;
            LOG_I("FIRST launchEx(ptsz) '%s' f=%p stream=%p", m->name, f, stream);
            if (is_capturing_stream(stream)) {
                __atomic_fetch_add(&g_hook_stats.cubin_capture_defers, 1, __ATOMIC_RELAXED);
                LOG_I("  → [GRAPH] CAPTURE on stream=%p, DEFER decrypt '%s' to instantiate "
                      "(ciphertext if executed during capture!)", stream, m->name);
            } else {
                ensure_decrypted_on_stream(f, m, stream);
            }
        } else {
            __atomic_fetch_add(&g_hook_stats.cubin_launch_hits_cached, 1, __ATOMIC_RELAXED);
            CUstream cs = NULL;                        // ★ 缓存命中也等 event
            if (config)
                cs = ((const hook_CUlaunchConfig*)config)->hStream;
            if (!g_decrypt_worker_enabled) wait_meta_events_on_stream(m, cs);
        }
        g_in_hook = 0;
    } else {
        __atomic_fetch_add(&g_hook_stats.cubin_launch_nometa, 1, __ATOMIC_RELAXED);
    }
    _final_rc = real_cuLaunchKernelEx_ptsz(config, f, params, extra);
_uva_cleanup:
    return finish_uva_launch(&uva_ctx, _final_rc);
}

CUresult HOOK_cuLaunchCooperativeKernel_ptsz(CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream stream, void** params)
{
    HOOK_API_HIT(HOOK_API_cuLaunchCooperativeKernel);
    if (g_in_hook)
        __atomic_fetch_add(&g_hook_stats.cubin_launch_internal, 1, __ATOMIC_RELAXED);
    else
        __atomic_fetch_add(&g_hook_stats.cubin_launch_app, 1, __ATOMIC_RELAXED);
    if (g_hook_cfg.passthrough || !g_hook_cfg.enable_cubin || g_in_hook
        || !real_cuLaunchCooperativeKernel_ptsz) {
        return real_cuLaunchCooperativeKernel_ptsz
             ? real_cuLaunchCooperativeKernel_ptsz(f, gx,gy,gz, bx,by,bz, shmem, stream, params)
             : (CUresult)-1;
    }

    kernel_meta_t* m = hook_cubin_func_lookup(f);
    hook_cubin_dump_if_match(f);
    if (m) {
        g_in_hook = 1;
        if (!__atomic_load_n(&m->decrypted, __ATOMIC_ACQUIRE)) {
            LOG_I("FIRST coop launch(ptsz) '%s' f=%p", m->name, f);
            if (is_capturing_stream(stream)) {
                __atomic_fetch_add(&g_hook_stats.cubin_capture_defers, 1, __ATOMIC_RELAXED);
                LOG_I("  → [GRAPH] coop CAPTURE on stream=%p, DEFER '%s' "
                      "(may execute ciphertext during capture!)", stream, m->name);
            } else {
                ensure_decrypted_on_stream(f, m, stream);
            }
        } else {
            __atomic_fetch_add(&g_hook_stats.cubin_launch_hits_cached, 1, __ATOMIC_RELAXED);
            if (!g_decrypt_worker_enabled) wait_meta_events_on_stream(m, stream);
        }
        g_in_hook = 0;
    } else {
        __atomic_fetch_add(&g_hook_stats.cubin_launch_nometa, 1, __ATOMIC_RELAXED);
    }
    return real_cuLaunchCooperativeKernel_ptsz(f, gx,gy,gz, bx,by,bz, shmem, stream, params);
}

CUresult HOOK_cuGraphLaunch_ptsz(CUgraphExec exec, CUstream stream)
{
    HOOK_API_HIT(HOOK_API_cuGraphLaunch);
    if (g_hook_cfg.passthrough || g_graph_lifecycle_depth ||
        (!g_hook_cfg.enable_cubin && !hook_graph_lifecycle_enabled())
        || !real_cuGraphLaunch_ptsz) {
        return real_cuGraphLaunch_ptsz
             ? real_cuGraphLaunch_ptsz(exec, stream)
             : (CUresult)-1;
    }
    ++g_graph_lifecycle_depth;
    CUgraphExec selected_exec = exec;
    CUresult copy_rc = hook_graph_copy_before_launch(
        exec, stream, 1, &selected_exec);
    if (copy_rc != 0) {
        --g_graph_lifecycle_depth;
        return copy_rc;
    }
    CUresult launch_rc = real_cuGraphLaunch_ptsz(selected_exec, stream);
    CUresult result = hook_graph_copy_after_launch(
        exec, selected_exec, stream, 1, launch_rc);
    --g_graph_lifecycle_depth;
    return result;
}


// =============================================================================
// 给 load 路径用的 pre-resolve API
// =============================================================================

CUresult hook_cubin_launch_pre_resolve_module(void* module, const char* name,
                                                kernel_meta_t* m)
{
    if (!module || !name || !m) return (CUresult)-1;
    if (!real_cuModuleGetFunction) {
        LOG_D("pre_resolve_module: real_cuModuleGetFunction NULL, skip");
        return (CUresult)-1;
    }
    CUfunction fn = NULL;
    CUresult r = real_cuModuleGetFunction(&fn, module, name);
    if (r != 0 || !fn) {
        LOG_D("pre_resolve_module '%s' rc=%d (可能 device function 不暴露)", name, r);
        return r;
    }
    m->func_handle = fn;
    hook_cubin_func_register(fn, m);
    if (!m->gpu_addr) {
        uint64_t a = hook_cubin_get_gpu_func_addr(fn);
        if (a) m->gpu_addr = (void*)a;
    }
    LOG_D("pre_resolve_module '%s' → fn=%p gpu_addr=%p", name, fn, m->gpu_addr);

    // ★ DUMP-FUNC WHEN=load: 此刻 fn + gpu_addr 已就绪, 在 load 阶段就抓 after+diff.
    //   (WHEN=launch 时本调用 no-op; before 快照已由 capture_host 在加密循环里存好.)
    hook_cubin_dump_at_load(name, fn);

    return 0;
}


// =============================================================================
// Init / register
// =============================================================================

void hook_cubin_launch_register(void)
{
    {
        const char* v = getenv("HOOK_CUBIN_DECRYPT_WORKER");
        g_decrypt_worker_enabled = (v && v[0] == '1') ? 1 : 0;
        LOG_I("decrypt_worker = %d (HOOK_CUBIN_DECRYPT_WORKER)",
              g_decrypt_worker_enabled);
    }
    // ★ 改法2 开关: HOOK_SYNC_AFTER_DECRYPT=0 关闭解密后同步 (默认开)
    {
        const char* v = getenv("HOOK_SYNC_AFTER_DECRYPT");
        if (v) g_sync_after_decrypt = (v[0] == '1') ? 1 : 0;
        LOG_I("sync_after_decrypt = %d (HOOK_SYNC_AFTER_DECRYPT)", g_sync_after_decrypt);
    }

    real_cuModuleGetFunction       = (cuModuleGetFunction_func)
        hook_resolve_cuda_symbol("cuModuleGetFunction");
    real_cuLibraryGetKernel        = (cuLibraryGetKernel_func)
        hook_resolve_cuda_symbol("cuLibraryGetKernel");
    real_cuKernelGetFunction       = (cuKernelGetFunction_func)
        hook_resolve_cuda_symbol("cuKernelGetFunction");
    real_cuLibraryGetUnifiedFunction = (cuLibraryGetUnifiedFunction_func)
        hook_resolve_cuda_symbol("cuLibraryGetUnifiedFunction");

    real_cuFuncLoad                = (cuFuncLoad_func)
        hook_resolve_cuda_symbol("cuFuncLoad");
    real_cuFuncGetAttribute        = (cuFuncGetAttribute_func)
        hook_resolve_cuda_symbol("cuFuncGetAttribute");

    real_cuLaunchKernel            = (cuLaunchKernel_func)
        hook_resolve_cuda_symbol("cuLaunchKernel");
    if (!real_cuLaunchKernel) {
        real_cuLaunchKernel        = (cuLaunchKernel_func)
            hook_resolve_cuda_symbol("cuLaunchKernel_ptsz");
    }
    real_cuLaunchKernelEx          = (cuLaunchKernelEx_func)
        hook_resolve_cuda_symbol("cuLaunchKernelEx");
    real_cuLaunchCooperativeKernel = (cuLaunchCooperativeKernel_func)
        hook_resolve_cuda_symbol("cuLaunchCooperativeKernel");
    // ★ PTDS 修复: 解析 launch 系的 _ptsz 变体真函数
    real_cuLaunchKernel_ptsz            = (cuLaunchKernel_func)
        hook_resolve_cuda_symbol("cuLaunchKernel_ptsz");
    real_cuLaunchKernelEx_ptsz          = (cuLaunchKernelEx_func)
        hook_resolve_cuda_symbol("cuLaunchKernelEx_ptsz");
    real_cuLaunchCooperativeKernel_ptsz = (cuLaunchCooperativeKernel_func)
        hook_resolve_cuda_symbol("cuLaunchCooperativeKernel_ptsz");
    real_cuGraphLaunch_ptsz             = (cuGraphLaunch_func)
        hook_resolve_cuda_symbol("cuGraphLaunch_ptsz");

    real_cuStreamIsCapturing       = (cuStreamIsCapturing_func)
        hook_resolve_cuda_symbol("cuStreamIsCapturing");
    // ★ PTDS: 额外解析 ptsz 变体 + GetCaptureInfo, capture 检测取并集
    real_cuStreamIsCapturing_ptsz  = (cuStreamIsCapturing_func)
        hook_resolve_cuda_symbol("cuStreamIsCapturing_ptsz");
    real_cuStreamGetCaptureInfo    = (cuStreamGetCaptureInfo_func)
        hook_resolve_cuda_symbol("cuStreamGetCaptureInfo");
    real_cuStreamGetCaptureInfo_ptsz = (cuStreamGetCaptureInfo_func)
        hook_resolve_cuda_symbol("cuStreamGetCaptureInfo_ptsz");
    real_cuStreamSynchronize       = (cuStreamSynchronize_func)
        hook_resolve_cuda_symbol("cuStreamSynchronize");
    real_cuCtxSetCurrent           = (cuCtxSetCurrent_func)
        hook_resolve_cuda_symbol("cuCtxSetCurrent");

    // ★ 异步解密事件排序: 解析 cuEvent* / cuStreamWaitEvent.
    //   注: 用 base (非 _ptsz) 变体. done_evt record 在【专用解密流】(显式非默认流),
    //   wait 作用在 app 显式 launch 流上, 两者都是显式流, base 语义正确。
    real_cuEventCreate     = (cuEventCreate_func)     hook_resolve_cuda_symbol("cuEventCreate");
    real_cuEventRecord     = (cuEventRecord_func)     hook_resolve_cuda_symbol("cuEventRecord");
    real_cuStreamWaitEvent = (cuStreamWaitEvent_func) hook_resolve_cuda_symbol("cuStreamWaitEvent");
    real_cuEventDestroy    = (cuEventDestroy_func)    hook_resolve_cuda_symbol("cuEventDestroy");
    if (!real_cuEventCreate || !real_cuEventRecord || !real_cuStreamWaitEvent) {
        LOG_E("event symbols not all resolved (create=%p record=%p wait=%p) — "
              "async decrypt ordering unavailable; will fall back to host sync",
              (void*)real_cuEventCreate, (void*)real_cuEventRecord,
              (void*)real_cuStreamWaitEvent);
    } else {
        LOG_I("event ordering available (cuEventCreate/Record/StreamWaitEvent resolved)");
    }

    // ★ DUMP-FUNC: 读带索引的配置 (精确多条) + 抓取时机
    //   HOOK_DUMP_FUNC_<i> / HOOK_DUMP_OFF_<i> / HOOK_DUMP_LEN_<i>, i 从 0 扫到缺失.
    //   HOOK_DUMP_WHEN = launch(默认) | load
    {
        const char* w = getenv("HOOK_DUMP_WHEN");
        if (w && (w[0] == 'l' || w[0] == 'L') &&
            (w[1] == 'o' || w[1] == 'O'))         // "load"
            g_dump_when = 1;
        else
            g_dump_when = 0;                       // 默认 launch

        g_dump_cfg_n = 0;
        for (int i = 0; i < DUMP_CFG_MAX; ++i) {
            char kf[64], ko[64], kl[64];
            snprintf(kf, sizeof(kf), "HOOK_DUMP_FUNC_%d", i);
            snprintf(ko, sizeof(ko), "HOOK_DUMP_OFF_%d",  i);
            snprintf(kl, sizeof(kl), "HOOK_DUMP_LEN_%d",  i);
            const char* vf = getenv(kf);
            if (!vf || !vf[0]) break;              // 缺失 → 停止扫描

            dump_cfg_t* c = &g_dump_cfg[g_dump_cfg_n];
            memset(c, 0, sizeof(*c));
            strncpy(c->name, vf, sizeof(c->name) - 1);

            const char* o = getenv(ko);
            const char* l = getenv(kl);
            c->off = (o && o[0]) ? (uint64_t)strtoull(o, NULL, 0) : 0;
            c->len = (l && l[0]) ? (uint32_t)strtoul(l, NULL, 0) : 256;
            if (c->len == 0) c->len = 256;
            c->off &= ~(uint64_t)0xF;              // 16B 对齐
            c->len  = (c->len + 15u) & ~15u;
            if (c->len > DUMP_LEN_CAP) c->len = DUMP_LEN_CAP;

            LOG_I("DUMP-FUNC[%d]: name='%s' off=0x%llx len=%u",
                  i, c->name, (unsigned long long)c->off, c->len);
            g_dump_cfg_n++;
        }

        if (g_dump_cfg_n > 0) {
            LOG_I("DUMP-FUNC mode ON: %d func(s), WHEN=%s, 精确匹配 "
                  "(before=改写后/CPU侧, after=GPU显存; 需 encrypt_cubin=1)",
                  g_dump_cfg_n, g_dump_when ? "load" : "launch");
        }
    }

    real_cuGraphInstantiate            = (cuGraphInstantiate_func)
        hook_resolve_cuda_symbol("cuGraphInstantiate");
    real_cuGraphInstantiateWithFlags   = (cuGraphInstantiateWithFlags_func)
        hook_resolve_cuda_symbol("cuGraphInstantiateWithFlags");
    real_cuGraphInstantiateWithParams  = (cuGraphInstantiateWithParams_func)
        hook_resolve_cuda_symbol("cuGraphInstantiateWithParams");
    real_cuGraphGetNodes               = (cuGraphGetNodes_func)
        hook_resolve_cuda_symbol("cuGraphGetNodes");
    real_cuGraphNodeGetType            = (cuGraphNodeGetType_func)
        hook_resolve_cuda_symbol("cuGraphNodeGetType");
    real_cuGraphKernelNodeGetParams    = (cuGraphKernelNodeGetParams_func)
        hook_resolve_cuda_symbol("cuGraphKernelNodeGetParams");
    real_cuGraphLaunch                 = (cuGraphLaunch_func)
        hook_resolve_cuda_symbol("cuGraphLaunch");

    LOG_D("real funcs resolved:");
    LOG_D("  GetFunc     module=%p library=%p kernel=%p unifiedFn=%p",
      (void*)real_cuModuleGetFunction, (void*)real_cuLibraryGetKernel,
      (void*)real_cuKernelGetFunction, (void*)real_cuLibraryGetUnifiedFunction);
    LOG_D("  ForceLoad   cuFuncLoad=%p cuFuncGetAttribute=%p",
          (void*)real_cuFuncLoad, (void*)real_cuFuncGetAttribute);
    LOG_D("  Launch      kernel=%p kernelEx=%p coopkernel=%p",
          (void*)real_cuLaunchKernel, (void*)real_cuLaunchKernelEx,
          (void*)real_cuLaunchCooperativeKernel);
    LOG_D("  Stream      isCapturing=%p sync=%p",
          (void*)real_cuStreamIsCapturing, (void*)real_cuStreamSynchronize);
    LOG_D("  Graph       inst=%p withFlags=%p withParams=%p",
          (void*)real_cuGraphInstantiate, (void*)real_cuGraphInstantiateWithFlags,
          (void*)real_cuGraphInstantiateWithParams);
    LOG_D("  GraphIntros getNodes=%p nodeType=%p kernNodeParams=%p",
          (void*)real_cuGraphGetNodes, (void*)real_cuGraphNodeGetType,
          (void*)real_cuGraphKernelNodeGetParams);

    #define REG_IF(name, real_var, hook_fn) \
        do { if (real_var) hook_register_symbol(name, (void**)&(real_var), \
                                                  (void*)(hook_fn)); } while (0)

    // ★ PTDS 修复: 同时登记 base + ptsz 两个变体 (各自独立 real 存储)
    #define REG_PTSZ(base, ptszname, rv, hk, rv_ptsz, hk_ptsz) \
        do { if (rv) hook_register_symbol_ptsz(base, ptszname, \
                 (void**)&(rv), (void*)(hk), \
                 (void**)&(rv_ptsz), (void*)(hk_ptsz)); } while (0)

    REG_IF("cuModuleGetFunction",    real_cuModuleGetFunction, HOOK_cuModuleGetFunction);
    REG_IF("cuLibraryGetKernel",     real_cuLibraryGetKernel,  HOOK_cuLibraryGetKernel);
    REG_IF("cuKernelGetFunction",    real_cuKernelGetFunction, HOOK_cuKernelGetFunction);
    REG_IF("cuLibraryGetUnifiedFunction", real_cuLibraryGetUnifiedFunction, HOOK_cuLibraryGetUnifiedFunction);

    // ★ PTDS 修复: launch 系改用变体注册 (base + _ptsz)
    REG_PTSZ("cuLaunchKernel", "cuLaunchKernel_ptsz",
             real_cuLaunchKernel, HOOK_cuLaunchKernel,
             real_cuLaunchKernel_ptsz, HOOK_cuLaunchKernel_ptsz);
    REG_PTSZ("cuLaunchKernelEx", "cuLaunchKernelEx_ptsz",
             real_cuLaunchKernelEx, HOOK_cuLaunchKernelEx,
             real_cuLaunchKernelEx_ptsz, HOOK_cuLaunchKernelEx_ptsz);
    REG_PTSZ("cuLaunchCooperativeKernel", "cuLaunchCooperativeKernel_ptsz",
             real_cuLaunchCooperativeKernel, HOOK_cuLaunchCooperativeKernel,
             real_cuLaunchCooperativeKernel_ptsz, HOOK_cuLaunchCooperativeKernel_ptsz);

    REG_IF("cuGraphInstantiate",             real_cuGraphInstantiate,             HOOK_cuGraphInstantiate);
    REG_IF("cuGraphInstantiateWithFlags",    real_cuGraphInstantiateWithFlags,    HOOK_cuGraphInstantiateWithFlags);
    REG_IF("cuGraphInstantiateWithParams",   real_cuGraphInstantiateWithParams,   HOOK_cuGraphInstantiateWithParams);
    REG_PTSZ("cuGraphLaunch", "cuGraphLaunch_ptsz",
             real_cuGraphLaunch, HOOK_cuGraphLaunch,
             real_cuGraphLaunch_ptsz, HOOK_cuGraphLaunch_ptsz);

    #undef REG_IF
    #undef REG_PTSZ

    LOG_I("launch hook registered");
}


// =============================================================================
// LD_PRELOAD 同名导出 thunk
// =============================================================================

CUresult cuModuleGetFunction (CUfunction* f, void* m, const char* n) {
    return HOOK_cuModuleGetFunction(f, m, n);
}
CUresult cuLibraryGetKernel  (CUkernel* k, void* l, const char* n) {
    return HOOK_cuLibraryGetKernel(k, l, n);
}
CUresult cuKernelGetFunction (CUfunction* f, CUkernel k) {
    return HOOK_cuKernelGetFunction(f, k);
}
CUresult cuLibraryGetUnifiedFunction (void** f, void* l, const char* n) {
    return HOOK_cuLibraryGetUnifiedFunction(f, l, n);
}

CUresult cuLaunchKernel (CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream s, void** params, void** extra) {
    return HOOK_cuLaunchKernel(f, gx,gy,gz, bx,by,bz, shmem, s, params, extra);
}
CUresult cuLaunchKernelEx (const void* cfg, CUfunction f,
                            void** params, void** extra) {
    return HOOK_cuLaunchKernelEx(cfg, f, params, extra);
}
CUresult cuLaunchCooperativeKernel (CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream s, void** params) {
    return HOOK_cuLaunchCooperativeKernel(f, gx,gy,gz, bx,by,bz, shmem, s, params);
}

CUresult cuGraphInstantiate (CUgraphExec* e, CUgraph g,
                              CUgraphNode* err, char* log, size_t log_sz) {
    return HOOK_cuGraphInstantiate(e, g, err, log, log_sz);
}
CUresult cuGraphInstantiateWithFlags (CUgraphExec* e, CUgraph g, uint64_t fl) {
    return HOOK_cuGraphInstantiateWithFlags(e, g, fl);
}
CUresult cuGraphInstantiateWithParams (CUgraphExec* e, CUgraph g, void* p) {
    return HOOK_cuGraphInstantiateWithParams(e, g, p);
}
CUresult cuGraphLaunch (CUgraphExec e, CUstream s) {
    return HOOK_cuGraphLaunch(e, s);
}


// =============================================================================
// ★ PTDS 修复: 对外导出的 _ptsz 包装 (供 LD_PRELOAD 直接 override / dlsym 精确名)
//   version script 里 cu* 通配会自动导出它们。
// =============================================================================
CUresult cuLaunchKernel_ptsz (CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream s, void** params, void** extra) {
    return HOOK_cuLaunchKernel_ptsz(f, gx,gy,gz, bx,by,bz, shmem, s, params, extra);
}
CUresult cuLaunchKernelEx_ptsz (const void* cfg, CUfunction f,
                                 void** params, void** extra) {
    return HOOK_cuLaunchKernelEx_ptsz(cfg, f, params, extra);
}
CUresult cuLaunchCooperativeKernel_ptsz (CUfunction f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int shmem, CUstream s, void** params) {
    return HOOK_cuLaunchCooperativeKernel_ptsz(f, gx,gy,gz, bx,by,bz, shmem, s, params);
}
CUresult cuGraphLaunch_ptsz (CUgraphExec e, CUstream s) {
    return HOOK_cuGraphLaunch_ptsz(e, s);
}
