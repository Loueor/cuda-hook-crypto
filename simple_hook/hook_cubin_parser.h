// =============================================================================
// hook_cubin_parser.h — fatbin/cubin 二进制解析
//
// 职责:
//   - 识别 cuModuleLoadData/cuLibraryLoadData 收到的 buffer 类型
//     (FATBIN wrapper / 裸 cubin / PTX 文本 / driver private __fatBinC_Wrapper_t)
//   - 透明 deref __fatBinC_Wrapper_t (0x466243b1)
//   - 计算 buffer 的真实字节数 (供后续 memcpy / hash)
//   - 解析 ELF (EM_CUDA), 抽出每个 kernel 的 .text 段范围 + reloc 区间 + callgraph
//
// 不依赖任何 CUDA driver 调用 (纯内存解析). 可以独立单元测试.
// =============================================================================

#ifndef HOOK_CUBIN_PARSER_H
#define HOOK_CUBIN_PARSER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ─────────────────────────────────────────────────────────────────
// 常量 / 限制
// ─────────────────────────────────────────────────────────────────

// SASS 指令尺寸 (sm_70+ Volta 及以后均为 16 字节 / 128-bit)
#define SASS_INSN_SIZE              16

// fatbinary magic
#define FATBIN_MAGIC                0xBA55ED50u

// CUDA 4.0+ host stub 用的 __fatBinC_Wrapper_t magic
//   layout: u32 magic; u32 seq; u64 ptr; u64 data_ptr;
#define FATBIN_V2_MAGIC             0x466243b1u
#define FATBIN_V2_MAX_UNWRAP_DEPTH  4

// kernel 解析上限 (一个 .text 段最多多少 callee)
//   注: 原 MAX_SEGMENTS_PER_KERNEL (=64) 已删除 —— reloc 表与 segs 改为按
//   实际数量动态分配 (见 parsed_kernel_t / kernel_meta_t), 不再有段数上限。
#define MAX_CALLEES_PER_KERNEL      32

// 一个 fatbin 里最多多少 kernel (vLLM 量级几千就够)
#define MAX_KERNELS_PER_FATBIN      4096

// kernel mangled 名最大长度. torch 的 curand/cutlass 模板实例名可达数百字符
// (实测 446), 必须存全名做精确比较 —— 否则按前 255 截断, 兄弟实例(只有尾部
// 不同)会在 pending 表里互相覆盖 → 解密时套错 meta → TAG MISMATCH.
#define KERNEL_NAME_MAX             2048


// ─────────────────────────────────────────────────────────────────
// buffer 类型识别
// ─────────────────────────────────────────────────────────────────
typedef enum {
    BUF_TYPE_UNKNOWN          = 0,
    BUF_TYPE_FATBIN_WRAPPER,        // 0xBA55ED50 fatbinary header
    BUF_TYPE_RAW_CUBIN,             // ELF EM_CUDA
    BUF_TYPE_PTX_TEXT,              // ASCII ".version" / ".target"
    BUF_TYPE_DRIVER_FATBIN_V2,      // 0x466243b1 driver private wrapper
} buf_type_t;

const char* hook_cubin_buf_type_name(buf_type_t t);

// 识别 buffer 类型. out_magic 可为 NULL.
buf_type_t hook_cubin_identify_buffer_type(const void* buf, uint32_t* out_magic);


// ─────────────────────────────────────────────────────────────────
// fatbin v2 wrapper 透明 deref
// ─────────────────────────────────────────────────────────────────

// 如果 buf 是 __fatBinC_Wrapper_t (magic 0x466243b1), deref 出真正的 fatbin/cubin
// 起点指针 (offset 8 处的 u64 ptr). 否则返回 buf 本身.
// 递归 unwrap, max_depth 防恶意循环.
const void* hook_cubin_unwrap_v2_wrappers(const void* buf, int max_depth);


// ─────────────────────────────────────────────────────────────────
// 计算 buffer 总长度 (supports FATBIN / 裸 ELF / V2_wrapper)
// ─────────────────────────────────────────────────────────────────

// 计算 buf 的总字节数. _ex 版本同时返回 unwrap 后的"真实指针"
// (调用方应当用 *out_real_buf 做后续解析/拷贝).
// 不认识的 layout 返回 0.
size_t hook_cubin_compute_buffer_size_ex(const void* buf,
                                          const void** out_real_buf);
size_t hook_cubin_compute_buffer_size(const void* buf);

// 计算一个独立 ELF 的 on-disk 字节大小 (自描述, 从 section header 推算)
size_t hook_cubin_compute_elf_size(const uint8_t* data, size_t max_bytes);


// ─────────────────────────────────────────────────────────────────
// parsed_kernel_t — 一个 .text.<name> 段的解析结果
// ─────────────────────────────────────────────────────────────────
typedef struct {
    char        name[KERNEL_NAME_MAX];                        // kernel symbol 名 (存全名)
    uint32_t    text_offset_in_fatbin;                        // .text 在外层 fatbin buffer 里的字节偏移
    uint32_t    text_size;                                    // .text 字节数

    // 已排序 + 合并的 reloc 区间 (相对 .text 起始). 加密时要 skip 这些区间.
    //   ★ 动态分配 (不再是定长 64): 按该 kernel 实际 reloc
    //     数量 malloc, 不截断。reloc_cap = 已分配容量, num_relocs = 实际填入数。
    //   所有权: 属于 parsed_kernel_t 数组的持有者 (load.c encrypt_fatbin 局部),
    //     由 hook_cubin_parsed_array_free() 统一释放。meta/pending 表不持有这些
    //     指针 (meta 只拷贝 segs 的值), 故无二次 free 风险。
    uint32_t*   reloc_offsets;       // malloc(reloc_cap * 4); 无 reloc 时为 NULL
    uint32_t*   reloc_lengths;       // malloc(reloc_cap * 4); 无 reloc 时为 NULL
    uint32_t    reloc_cap;           // 已分配容量 (元素个数)
    uint32_t    num_relocs;

    // callgraph: 这个 kernel 通过 reloc 调到的 .text.<callee> 名字列表
    // (后续解密时要做闭包: 解密这个 kernel 前先把所有 callee 也解密)
    char        callee_names[MAX_CALLEES_PER_KERNEL][256];
    uint32_t    num_callees;
} parsed_kernel_t;


// ─────────────────────────────────────────────────────────────────
// 解析 API
// ─────────────────────────────────────────────────────────────────

// 解析单个 cubin ELF, 写入 out[]. 返回写入的 kernel 个数.
// cubin_offset_in_buf: 这个 ELF 在外层 fatbin buffer 里的字节偏移
//   (写到 parsed_kernel_t::text_offset_in_fatbin 时要加上这个 base)
int hook_cubin_parse_one(const uint8_t* cubin,
                          size_t cubin_size,
                          size_t cubin_offset_in_buf,
                          parsed_kernel_t* out,
                          int max_out);

// 扫描整个 buffer, 找出所有 EM_CUDA ELF 并逐个解析. 返回写入的 kernel 总数.
int hook_cubin_extract_and_parse(const uint8_t* buf,
                                  size_t buf_size,
                                  parsed_kernel_t* out,
                                  int max_out);

// 主入口: 给 fatbin buffer (已 unwrap), 解析所有 kernel
int hook_cubin_parse_fatbin(const void* fatbin_buf,
                             size_t buf_size,
                             parsed_kernel_t* out,
                             int max_out);


// ─────────────────────────────────────────────────────────────────
// 释放 parsed_kernel_t 数组里每个元素动态分配的 reloc 表
//
// parsed_kernel_t::reloc_offsets / reloc_lengths 现在是 malloc 出来的 (见上)。
// 调用方 calloc 出 parsed[] 数组后, 不能只 free(parsed) —— 那会漏掉每个元素
// 的两个 reloc 指针。必须先调本函数逐个 free 内部 reloc 表, 再 free(parsed)。
//   arr   : parsed_kernel_t 数组首地址 (可为 NULL, no-op)
//   count : 数组元素个数 (一般传 calloc 时的 MAX_KERNELS_PER_FATBIN, 因为
//           未填充的元素被 memset/calloc 清 0, reloc 指针为 NULL, free(NULL) 安全)
// 本函数只 free 内部 reloc 指针并置 NULL; 不 free(arr) 本身 (由调用方做)。
void hook_cubin_parsed_array_free(parsed_kernel_t* arr, int count);


// ─────────────────────────────────────────────────────────────────
// 配置 (env var)
// ─────────────────────────────────────────────────────────────────

// 从 HOOK_TARGET_SM 读目标 sm. 0 = 不过滤 (所有 cubin 都收).
// 默认 89 (sm_89, RTX 4090/L40). hook_cubin_parse_one 在 cubin_sm > target_sm
// 时会跳过 (因为 GPU 跑不了那段代码).
int hook_cubin_get_target_sm(void);


#ifdef __cplusplus
}
#endif

#endif // HOOK_CUBIN_PARSER_H