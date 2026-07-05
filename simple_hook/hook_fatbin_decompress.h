// =============================================================================
// hook_fatbin_decompress.h — NVIDIA fatbin (LZ4-block) 解压 + 选架构
//
// 背景: 较新的 CUDA toolkit (12.x) 默认把 fatbin 里每个 cubin entry 的 payload
//   用 LZ4-block 压缩 (entry flags bit 0x2000). 我们的 parser 只认未压缩 ELF,
//   raw ELFMAG 扫不到就误判成 "PTX-only" 跳过. 这个模块负责:
//     1) 把 LZ4-block 压缩流解开 (hook_nv_lz4_decompress)
//     2) 给一个 fatbin 容器, 按 target_sm 选出最佳 arch 的 entry, 若它是压缩的
//        就解压成一块"裸 cubin ELF" (hook_fatbin_decompress_select)
//   调用方拿到裸 cubin 后, 当作 real_fatbin 走原有 parse/encrypt 流程, 最后把
//   裸 cubin 直接交给 driver (cuModuleLoadData/cuLibraryLoadData 都收裸 cubin).
//
// 纯内存操作, 不依赖任何 CUDA driver 调用.
// =============================================================================

#ifndef HOOK_FATBIN_DECOMPRESS_H
#define HOOK_FATBIN_DECOMPRESS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ─────────────────────────────────────────────────────────────────
// NVIDIA fatbin 压缩 = 标准 LZ4 block 格式. 把 src 解压到 dst.
//   src / src_len : 压缩字节流 (entry payload, 长度用 entry 头里的 payload_size)
//   dst / dst_cap : 输出缓冲, dst_cap 必须 >= 解压后大小 (entry 头 uncompressed_size)
// 返回写入字节数; 出错 (越界 / 损坏) 返回 0.
// ─────────────────────────────────────────────────────────────────
size_t hook_nv_lz4_decompress(const uint8_t* src, size_t src_len,
                              uint8_t* dst, size_t dst_cap);

// ─────────────────────────────────────────────────────────────────
// 给一个已 unwrap 的 fatbin 容器 (magic 0xBA55ED50) + 目标 sm:
//   选 "arch <= target_sm 里最高的那个" entry (target_sm==0 => 选最高的).
//   如果选中的 entry 是压缩的 → 解压成一块新 malloc 的裸 cubin ELF.
//
//   out_cubin / out_size: 解压出的裸 cubin, 或 (返回 2 时) 一段 PTX 文本.
//                          调用方负责 free(*out_cubin).
//
// 返回:
//    1  = 产出了裸 cubin (ELF), 在 *out_cubin / *out_size —— 直接进加密管线
//    2  = 没有 ELF<=target, 但有 PTX<=target: *out_cubin 是 null-terminated 的
//         PTX 文本, *out_size 含结尾 '\0'. 调用方应 cuLink JIT 成 cubin 再加密;
//         JIT 失败则 free 后 passthrough.
//    0  = 无需处理 (不是 fatbin 容器 / 没有可用 ELF 也没 PTX / 选中的 ELF 本就未压缩)
//         —— 调用方应保持 real_fatbin 不变, 走原有 extract_and_parse 路径
//   -1  = 出错 (格式异常 / 解压失败) —— 调用方保持 real_fatbin 不变即可,
//         会像以前一样 passthrough
// ─────────────────────────────────────────────────────────────────
int hook_fatbin_decompress_select(const void* fatbin, size_t fatbin_size,
                                  int target_sm,
                                  void** out_cubin, size_t* out_size);

#ifdef __cplusplus
}
#endif

#endif // HOOK_FATBIN_DECOMPRESS_H