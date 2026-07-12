// =============================================================================
// hook_cubin_jit.h — 用 driver 的 cuLink* 把 PTX 编成当前卡的 SASS cubin
//
// 用途: 某些 fatbin 只带 PTX (没有 <=target 的 SASS ELF). 之前我们直接 passthrough
// 让 driver 自己 JIT, 那部分 SASS 就没被加密 (覆盖漏洞). 这里抢在 driver 前面把
// PTX 编成 cubin, 编出来的 cubin 再喂进现有加密管线, 从而补上覆盖。
// =============================================================================
#ifndef HOOK_CUBIN_JIT_H
#define HOOK_CUBIN_JIT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// 把一段 PTX 文本编成当前 context 所在卡的 SASS cubin。
//   ptx       : PTX 文本 (必须 null-terminated)
//   ptx_len   : 字节数, 含结尾 '\0' (cuLinkAddData 对 PTX 要求把 '\0' 算进去)
//   n_opts/opts/opt_vals :
//               透传给 cuLinkCreate 的 CUjit_option 数组 (= app 传给
//               cuModuleLoadDataEx / cuLibraryLoadData 的 JIT 选项); 没有就传 0/NULL/NULL.
//               若其中没有指定 target, 内部会追加 CU_JIT_TARGET_FROM_CUCONTEXT.
//   out_cubin : 成功时指向 malloc 出来的 cubin 副本, 调用方负责 free
//   out_size  : cubin 字节数
//
// 返回 0 成功; -1 失败 (无 current context / cuLink 符号缺失 / ptxas 失败 / OOM).
// 失败时调用方应 passthrough (把原始 fatbin 交给 driver, 让它自己 JIT)。
int hook_cubin_jit_ptx_to_cubin(const char* ptx, size_t ptx_len,
                                unsigned int n_opts, void* opts, void** opt_vals,
                                void** out_cubin, size_t* out_size);

#ifdef __cplusplus
}
#endif

#endif // HOOK_CUBIN_JIT_H