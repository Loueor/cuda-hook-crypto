#ifndef HOOK_DBG_H
#define HOOK_DBG_H

#include "hook_cubin_meta.h"   // kernel_meta_t, crypto_segment_t

#ifdef __cplusplus
extern "C" {
#endif

// 在 load 加密完成后调用, 保存这个 kernel 每个 seg 的 ciphertext snapshot.
// text_after_encrypt 是 copy buffer 里 .text 的起始指针 (此时已是密文).
// 若 HOOK_DEBUG_DIFF != 1, no-op.
void hook_dbg_save_snapshot(const kernel_meta_t* m,
                             const uint8_t* text_after_encrypt);

// 在 launch 解密前调用. 用 hook_gpu_dump_text 取 GPU 字节,
// 跟 snapshot 比, 把 diff 详情 LOG_E 打出来.
// 若 HOOK_DEBUG_DIFF != 1 或没找到 snapshot, no-op.
void hook_dbg_diff_against_gpu(const kernel_meta_t* m,
                                const void* gpu_text_base,
                                uint32_t seg_idx);

// ── HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT (不加密, launch 前比明文) ──
// load 时调用: 存这个 kernel 的整段【明文】.text 快照 (key = meta).
// 跟 DEBUG_DIFF 的 save_snapshot 不同: 这里存明文(不是密文), 且不分段.
// 若 HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT != 1, no-op.
void hook_dbg_save_plaintext(const kernel_meta_t* m,
                              const uint8_t* plain_text, uint32_t len);

// 在 launch 真正执行前调用 (decrypt_one_meta_locked 内, seg 循环前).
// 取 GPU .text, 跟 load 时存的明文快照逐 16B 比, 报 driver 在 load→launch
// 之间对【明文】改了哪些指令. 若 flag != 1 或没快照, no-op.
void hook_dbg_diff_plaintext_at_launch(const kernel_meta_t* m,
                                        const void* gpu_text_base,
                                        uint32_t code_size);

// 实现在 hook_kernels.cu
int hook_gpu_dump_text(const void* gpu_src, uint8_t* h_dst, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif // HOOK_DBG_H