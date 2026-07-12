// =============================================================================
// hook_cubin_load.h — cuModuleLoadData / cuLibraryLoadData 系列 hook
//
// 4 个 hook 入口:
//   - HOOK_cuModuleLoadData       / HOOK_cuModuleLoadDataEx
//   - HOOK_cuModuleLoad           (文件路径变体, 内部走 LoadData)
//   - HOOK_cuLibraryLoadData      (CUDA 12 Library API)
//   - HOOK_cuLibraryLoadFromFile  (文件路径变体)
//
// 工作流程 (每个入口都一样):
//   1. unwrap V2 wrapper (如有), 算 buffer 总长
//   2. parse_fatbin → 抽出所有 kernel + reloc + callgraph
//   3. malloc 一份可写副本, in-place 对每个 kernel 的 .text 段加密
//      (reloc 区间 skip, 剩余连续段独立 GCM, 每段独立 nonce)
//   4. 给每个 kernel 建 kernel_meta_t (含 segs[]), pending_add 入表
//   5. 把改写后的副本传给 real_cuModuleLoadData/...
//   6. 不 free meta — 所有权移交给 pending_table (Phase 6 launch hook 消费)
//
// Phase 5 暂不做:
//   - cuModuleGetFunction / cuLibraryGetKernel hook (Phase 6)
//   - m->func_handle / m->gpu_addr 预解析 (Phase 6 lazy 或 eager 处理)
//   - cuLaunchKernel hook + GPU 解密 (Phase 6)
//
// 这意味着 Phase 5 加密完后 launch 一定 fail — 这是预期的中间态.
// =============================================================================

#ifndef HOOK_CUBIN_LOAD_H
#define HOOK_CUBIN_LOAD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// CUDA forward declarations (避免依赖 cuda.h)
typedef int   CUresult;
typedef void* CUmodule;
typedef void* CUlibrary;


// ─────────────────────────────────────────────────────────────────
// 模块初始化
// ─────────────────────────────────────────────────────────────────

// 在 hook_main 的 ctor 里调用. 解析 libcuda 的 real_cuModule* / real_cuLibrary*
// 函数指针; 把 hook 入口注册到 dispatch 表.
void hook_cubin_load_register(void);


// ─────────────────────────────────────────────────────────────────
// Hook 入口 (导出符号, dispatch 表里也注册)
// ─────────────────────────────────────────────────────────────────

CUresult HOOK_cuModuleLoadData(CUmodule* mod, const void* fatbin);
CUresult HOOK_cuModuleLoadDataEx(CUmodule* mod, const void* fatbin,
                                  unsigned int n_opts, void* opts, void** vals);
CUresult HOOK_cuModuleLoad(CUmodule* mod, const char* path);

CUresult HOOK_cuLibraryLoadData(CUlibrary* lib, const void* code,
                                 void* jitOpts, void** jitVals, unsigned int nJit,
                                 void* libOpts, void** libVals, unsigned int nLib);
CUresult HOOK_cuLibraryLoadFromFile(CUlibrary* lib, const char* path,
                                     void* jitOpts, void** jitVals, unsigned int nJit,
                                     void* libOpts, void** libVals, unsigned int nLib);


#ifdef __cplusplus
}
#endif

#endif // HOOK_CUBIN_LOAD_H