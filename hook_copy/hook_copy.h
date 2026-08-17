// =============================================================================
// hook_copy.h
//
// Copy 模块: 拦截 cuMemcpy* 系列, 在 CPU 侧做 AES-GCM 加密 / GPU 侧解密
// (或反向)。
//
// 接入点:
//   1. hook_main constructor 调 hook_copy_register():
//        - 解析 libcuda 里 cuMemcpy* 等真函数指针 (无条件)
//        - 如果 HOOK_ENABLE_COPY=1, 通过 hook_register_symbol 把 hook 函数
//          注册到 dispatch (这样 libcuda 内部的 cuGetProcAddress 派发也会被
//          路由到我们的 hook)
//
//   2. .so 还会通过 LD_PRELOAD 机制直接 override cuMemcpy* 同名符号
//      (这条路径独立于 dispatch, 永远生效, 但 hook 函数体内部会按 env 决定
//      是否真做加密)
// =============================================================================

#ifndef HOOK_COPY_H
#define HOOK_COPY_H

#include "hook_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// 由 hook_main constructor 调用 (无论 HOOK_ENABLE_COPY 真假都要调,
// 因为 LD_PRELOAD 直接导出的符号需要 real_* 可用以便 passthrough)
void hook_copy_register(void);

// Internal entry points used by the CUDA Graph memcpy protector.  They submit
// the same fail-closed, native-like asynchronous transactions as the public
// Driver wrappers, but carry an explicit Graph provenance label.
CUresult hook_copy_graph_htod_async(CUdeviceptr dst, const void* src,
                                    size_t bytes, CUstream stream,
                                    int per_thread);
CUresult hook_copy_graph_dtoh_async(void* dst, CUdeviceptr src,
                                    size_t bytes, CUstream stream,
                                    int per_thread);
CUresult hook_copy_graph_synchronize(CUstream stream, int per_thread);

#ifdef __cplusplus
}
#endif

#endif // HOOK_COPY_H
