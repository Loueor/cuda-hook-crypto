// =============================================================================
// hook_cubin_launch.h — Phase 6: GetFunction / Launch / Graph hook
//
// 闭合 cubin 加密链路:
//   - GetFunction 系列: 把 driver 返回的 CUfunction 跟 meta 绑定
//                       (pending 表 → func 表)
//   - Launch 系列:      首次 launch 时触发 GPU 上 AES-GCM 解密. callgraph
//                       闭包 BFS, 解密 root 跟所有 callee 的 .text.
//                       capture 模式延迟到 graph instantiate.
//   - GraphInstantiate: capture 模式的兜底解密 (OOB 同步).
//
// 依赖:
//   - hook_cubin_meta 提供 (CUfunction → meta), (CUkernel → meta) 查询,
//     以及 GPU 地址解析 (cuGetExportTable trick)
//   - hook_kernels.cu 的 hook_gpu_gcm_decrypt_stream / hook_get_key
// =============================================================================

#ifndef HOOK_CUBIN_LAUNCH_H
#define HOOK_CUBIN_LAUNCH_H

#include <stdint.h>   // ★ DUMP-FUNC: hook_cubin_dump_capture_host 用

#ifdef __cplusplus
extern "C" {
#endif

// 在 hook_main ctor 里调用. 解析 libcuda 真函数, 注册 hook 入口到 dispatch.
void hook_cubin_launch_register(void);


// 给 hook_cubin_load.c 用: load 路径预解析 m->func_handle / m->gpu_addr
// (Phase 5 留空的字段). 调用前要持锁/原子保证 meta 已 published.
//
// 内部用 real_cuModuleGetFunction + hook_cubin_get_gpu_func_addr.
struct kernel_meta_s;
typedef struct kernel_meta_s kernel_meta_t;
typedef void* CUmodule;
typedef void* CUlibrary;
typedef int   CUresult;

CUresult hook_cubin_launch_pre_resolve_module(void* module, const char* name,
                                                kernel_meta_t* m);

// ★ DUMP-FUNC (debug): load 路径在【加密前】调用, 抓 .text 明文快照作为
//   before/after 的 before. text_base 指向加密前的 .text 头
//   (real_fatbin + text_offset_in_fatbin). 未设 HOOK_DUMP_FUNC 或名字不匹配
//   时是 no-op. 实现在 hook_cubin_launch.c.
void hook_cubin_dump_capture_host(const char* name,
                                  const uint8_t* text_base, uint32_t text_size);

// ★ DUMP-FUNC WHEN=load: load 阶段 (fn+gpu_addr 就绪后) 抓 GPU after + diff.
//   仅当 HOOK_DUMP_WHEN=load 且 name 精确命中配置时生效, 否则 no-op.
//   实现在 hook_cubin_launch.c; 目前由 pre_resolve_module 内部调用.
void hook_cubin_dump_at_load(const char* name, void* func_handle);

#ifdef __cplusplus
}
#endif

#endif // HOOK_CUBIN_LAUNCH_H