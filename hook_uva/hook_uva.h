// =============================================================================
// hook_uva.h
//
// UVA/UM/VMM 泄漏观测模块 (dry-run).
//
// 目的: 现有 hook_copy 只拦 cuMemcpy* 系列, 但 CPU↔GPU 数据还可以走这些路径
//   绕过它: cuMemHostAlloc(Mapped)+cuMemHostGetDevicePointer (zero-copy pinned),
//   cuMemHostRegister (pytorch pin_memory=True), cuMemAllocManaged / Prefetch
//   /Advise (统一内存), cuMemCreate+cuMemMap+cuMemSetAccess (VMM/expandable
//   segments), cuMemcpyPeer* (多卡张量并行). 本模块拦截这些 API 但只 passthrough
//   + 计数 + 首次命中 LOG_W. 不阻塞、不加密、不改应用行为. 用途: 先量出漏洞面
//   实际发生频率和大小, 再决定要不要加密.
//
// 接入点:
//   1. hook_main constructor 调 hook_uva_register():
//        - dlsym 每个 real_* 指针 (跟 hook_copy 独立, 各模块各自持一份)
//        - hook_register_symbol 把 hook 函数注册到 dispatch (让 libcuda 内部
//          cuGetProcAddress 派发也命中)
//   2. LD_PRELOAD 机制直接 override 同名符号 (hook.ld 用 cu* 通配, 自动导出)
//   3. hook_main destructor 调 hook_uva_dump(stderr) 打 SUMMARY.
//
// 覆盖 API (13 个, 不含 IPC — CUipcMemHandle 是 struct-by-value 64B, 签名易错):
//   Managed:   cuMemAllocManaged
//   Pinned:    cuMemHostAlloc, cuMemHostRegister{,_v2},
//              cuMemHostGetDevicePointer{,_v2}
//   UM:        cuMemPrefetchAsync, cuMemAdvise
//   VMM:       cuMemCreate, cuMemMap, cuMemSetAccess
//   Peer:      cuMemcpyPeer, cuMemcpyPeerAsync
// =============================================================================

#ifndef HOOK_UVA_H
#define HOOK_UVA_H

#include "hook_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// 由 hook_main constructor 调用. 内部先无条件 dlsym real_*, 然后 (无 env
// 开关) 一律注册进 dispatch — dry-run 模式恒开, 不受 HOOK_ENABLE_COPY 影响.
void hook_uva_register(void);
void hook_uva_page_install_after_signals(void);
// Module/library load invalidates cached CUfunction parameter layouts.  Called
// by hook_cubin_load before a new module can reuse a function handle.
void hook_uva_param_cache_invalidate_all(void);

// CUDA Graph kernel nodes do not re-enter cuLaunchKernel* during replay.
// The graph lifecycle owner uses these read-only helpers to reuse the ordinary
// launch scanner's exact parameter layout cache and configuration.
int hook_uva_graph_scan_enabled(void);
int hook_uva_encrypt_enabled(void);
const char* hook_uva_kernel_name(void* function);
int hook_uva_pointer_param_layout(void* function,
                                  uint16_t* pointer_indices,
                                  int* pointer_count,
                                  int* param_count,
                                  int* truncated);

// 由 hook_main destructor 调用 (也可从 SIGUSR1 handler 调). 打每个 API 的
// 命中次数 + 累计字节数; 从未命中的 API 不显示.
void hook_uva_dump(FILE* out);

// ─────────────────────────────────────────────────────────────────
// C2.1 / C2.2: launch-time UVA pointer detection + encrypt-swap
//
// hook_cubin_launch 里 4 个 launch 入口调这个流程:
//   1. pre_launch_scan(f, params, &ctx)
//      - SCAN 模式: 检测 UVA arg, 计数
//      - STRICT 模式: 命中 → 返回 1, 调用者 return err801
//      - ENCRYPT 模式 (C2.2): 检测 shadow_map 命中 → 分配 tmp_dev, CPU encrypt
//        shadow→real, GPU decrypt real→tmp_dev, swap *params[i] = tmp_dev,
//        记录到 ctx.swaps[]. 返回 0 (让 launch 继续)
//   2. launch 执行 (kernel 读 tmp_dev 明文)
//   3. post_launch_cleanup(stream, &ctx)
//      - cuFree(tmp_dev) 清理 (第一版不做 write-back)
//
// 参数:
//   f              — CUfunction
//   kernel_params  — cuLaunchKernel 的 params 数组
//   ctx            — 调用者提供的 stack 结构体, hook 填 swap 记录
//
// 返回:
//   0 = OK, 继续 launch
//   1 = STRICT 命中, 调用者应 return err801 (不执行 launch, 不需要 cleanup)
// ─────────────────────────────────────────────────────────────────

// C2.2 单条 swap 记录 (per UVA arg)
typedef struct hook_uva_swap_s {
    void*  tmp_dev;        // 临时明文 device buffer
    size_t size;           // 逻辑大小 (=app 请求 size)
    size_t actual_size;    // ★ pool bucket size (>=size); pool release 需要
    void*  shadow_entry;   // opaque uva_shadow_entry_t*, used for write-back
    uint8_t writeback_nonce[12];
    uint8_t writeback_tag[16];
    int     writeback_queued;
    int     writeback_required; // UNKNOWN/RW=1; trusted enforce READ=0
} hook_uva_swap_t;

typedef struct hook_uva_param_restore_s {
    void** slot;          // application-owned argument storage
    void*  original;      // value observed before temporary substitution
} hook_uva_param_restore_t;

// C2.2 launch ctx (调用者 stack 上; 单次 launch 最多 8 个 UVA arg)
#define HOOK_UVA_MAX_SWAPS 8
typedef struct hook_uva_launch_ctx_s {
    int              n_swaps;
    hook_uva_swap_t  swaps[HOOK_UVA_MAX_SWAPS];
    void*            stream;    // 调用者 launch 用的 stream, cleanup 排队 free 用
    hook_uva_param_restore_t* restores;
    int              n_restores;
    int              restore_capacity;
} hook_uva_launch_ctx_t;

int  hook_uva_pre_launch_scan(void* f, void** kernel_params,
                               void* stream,
                               hook_uva_launch_ctx_t* ctx /* nullable */);
// kernel_submitted=0 is the abort path: wait for pre-launch work, then release.
// Returns CUDA_SUCCESS or the concrete write-back/synchronize/authentication error.
CUresult hook_uva_post_launch_cleanup(hook_uva_launch_ctx_t* ctx,
                                      int kernel_submitted);

#ifdef __cplusplus
}
#endif

#endif // HOOK_UVA_H
