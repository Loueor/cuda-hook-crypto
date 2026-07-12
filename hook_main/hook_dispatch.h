// =============================================================================
// hook_dispatch.h
//
// 派发器: 拦截 dlsym / cuGetProcAddress / cuGetProcAddress_v2,
// 让 app 和 libcuda 内部派发都能拿到我们的 hook 函数, 而不是真函数。
//
// 各模块 (copy / cubin) 在 init 时通过 hook_register_symbol() 注册自己想拦
// 截的符号; 派发器在符号查询时命中注册表就替换。
//
// 注: 派发器还会通过 .so 导出 dlsym / cuGetProcAddress / cuGetProcAddress_v2
// 这三个符号, 利用 LD_PRELOAD 机制直接 override libc / libcuda 的同名函数。
// 这意味着 LD_PRELOAD 一加载我们的 .so, 拦截就自动生效。
// =============================================================================

#ifndef HOOK_DISPATCH_H
#define HOOK_DISPATCH_H

#include "hook_common.h"

#ifdef __cplusplus
extern "C" {
#endif


// 各模块通过这个 API 注册自己的 hook 符号。
//
// 参数:
//   name:         CUDA driver API 符号名 (静态字符串, 不会被复制), 如:
//                   "cuMemcpyHtoD_v2", "cuModuleLoadData", ...
//   real_storage: 调用方持有的真函数指针变量的 *地址*。派发器命中后会:
//                   *real_storage = <原来的真函数指针>
//                 这样调用方就可以在自己的 hook 里通过这个变量 call 真函数。
//   hook_fn:      调用方提供的 hook 函数指针。派发器命中后会让 driver/app 拿
//                 到这个 hook 而不是真函数。
//
// 调用时机: 在 hook_main 的 constructor 里, hook_dispatch_init() 之后。
void hook_register_symbol(const char* name,
                          void**      real_storage,
                          void*       hook_fn);

// 为接受流的 API 提供变体感知注册，这些 API 有按线程（_ptsz / _ptds）变体。
// base 和 ptsz 各自保持自己的真实存储和桩函数。
void hook_register_symbol_ptsz(const char* base_name, const char* ptsz_name,
                               void** real_base, void* hook_base,
                               void** real_ptsz, void* hook_ptsz);
// 由 hook_main constructor 调用 (在 hook_common_init 之后, 在各模块
// register 之前)。负责:
//   1. 解析真实 cuGetProcAddress / cuGetProcAddress_v2 的函数指针
void hook_dispatch_init(void);


// 由 hook_main destructor 在 hook_dump_summary 之前调用 (可选)。
// 打印注册表内容到 log, 方便诊断。
void hook_dispatch_dump(void);


#ifdef __cplusplus
}
#endif

#endif // HOOK_DISPATCH_H