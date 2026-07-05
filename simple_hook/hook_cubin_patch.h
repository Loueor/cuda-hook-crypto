// =============================================================================
// hook_cubin_patch.h — CPU 侧定点改写 SASS 指令 (不加解密)
//
// 用途: 在 cubin load 时, 对指定 kernel 的 .text 在指定 offset 处, 用用户给的
//   原始字节覆盖原指令 —— 完全不做 AES-GCM, 只是改写后把明文 copy 交给 driver.
//   然后可配合 HOOK_DUMP_FUNC 验证"改写后的字节加载到 GPU 后是否变样".
//
// 触发 (带索引的环境变量, 从 _0 往上扫到第一个缺失的下标为止):
//   FUN_NAME_NEEDED_WRITEN_0    = <精确 mangled 全名>  (精确匹配, 非子串)
//   OFFSET_NEEDED_WRITTEN_0     = 0x100                (相对 .text 头, 0x/十进制都行)
//   NEW_HEX_YOU_WANT_TO_WRITE_0 = "47 79 00 00 10 0d 00 00 00 00 80 03 00 ea 0f 00"
//                                 (小端排列, 与 ELF/GPU 一致; 空格可有可无)
//   _1 / _2 / ... 同理.
//
// 设了任意一条 patch, 整个 cubin 走【不加密】路径 (同 HOOK_DIFF_*_NOENCRYPT):
//   copy 保持明文, 只在交给 driver 前对匹配 kernel 改写.
//
// 第一版: 单条 (_0) 跑通; 内部用数组 + 循环, 已支持多条扩展.
// =============================================================================

#ifndef HOOK_CUBIN_PATCH_H
#define HOOK_CUBIN_PATCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 在 hook_main ctor 里调一次. 解析所有 FUN_NAME_NEEDED_WRITEN_<i> 等 env,
// 把补丁条目存进内部表. 无 env 时 = no-op, 后续 enabled() 返回 0.
void hook_cubin_patch_init(void);

// 是否至少有一条有效补丁. load 路径用它决定是否强制走不加密改写路径.
int hook_cubin_patch_enabled(void);

// 有效补丁条数 (供 SUMMARY 显示).
int hook_cubin_patch_count(void);

// 对一个 kernel 的 .text 应用所有【精确匹配该 kernel 名】的补丁.
//   kernel_name : 当前 kernel 的 mangled 全名 (精确比较)
//   text_ptr    : 可写副本里这个 kernel 的 .text 起点 (改写就地写这里)
//   text_size   : 这个 kernel 的 .text 字节数 (越界保护用)
// 命中并写入时打印 LOG_I("PATCH '<name>' .text+0x<off>: <old> -> <new>").
// 越界 (off + len > text_size) 的条目 LOG_E 报错并跳过, 不写.
// 返回实际写入的补丁条数.
int hook_cubin_patch_apply(const char* kernel_name,
                           uint8_t* text_ptr, uint32_t text_size);

#ifdef __cplusplus
}
#endif

#endif // HOOK_CUBIN_PATCH_H