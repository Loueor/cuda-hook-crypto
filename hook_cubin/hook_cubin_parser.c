// =============================================================================
// hook_cubin_parser.c — fatbin/cubin 解析实现
//
// 从 hook_only.c (2505 行) 抽出, 重命名前缀避免冲突, 改用 hook_common.h 的 LOG_*.
// 不依赖任何 CUDA driver 调用, 纯内存解析.
// =============================================================================

#include "hook_common.h"
#include "hook_cubin_parser.h"

#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <elf.h>
#include <sys/stat.h>    // ★ NOELF-DUMP: mkdir
#include <sys/types.h>   // ★ NOELF-DUMP
#include <unistd.h>      // ★ NOELF-DUMP: getpid

#ifndef EM_CUDA
#define EM_CUDA 190     // NVIDIA CUDA architecture
#endif

#define LOG_MODULE      "PARSER"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN


// =============================================================================
// Section 1: buffer 类型识别
// =============================================================================

const char* hook_cubin_buf_type_name(buf_type_t t)
{
    switch (t) {
        case BUF_TYPE_FATBIN_WRAPPER:    return "FATBIN_WRAPPER";
        case BUF_TYPE_RAW_CUBIN:         return "RAW_CUBIN_ELF";
        case BUF_TYPE_PTX_TEXT:          return "PTX_TEXT";
        case BUF_TYPE_DRIVER_FATBIN_V2:  return "DRIVER_FATBIN_V2";
        default:                         return "UNKNOWN";
    }
}

buf_type_t hook_cubin_identify_buffer_type(const void* buf, uint32_t* out_magic)
{
    if (!buf) {
        if (out_magic) *out_magic = 0;
        return BUF_TYPE_UNKNOWN;
    }
    const uint8_t* p = (const uint8_t*)buf;
    uint32_t m;
    memcpy(&m, p, 4);
    if (out_magic) *out_magic = m;

    if (m == FATBIN_MAGIC)    return BUF_TYPE_FATBIN_WRAPPER;
    if (m == FATBIN_V2_MAGIC) return BUF_TYPE_DRIVER_FATBIN_V2;
    if (memcmp(p, ELFMAG, SELFMAG) == 0) return BUF_TYPE_RAW_CUBIN;

    // PTX 文本: 通常以 "//" 注释开头或 ".version" 指令开头
    if (p[0] == '/' && p[1] == '/') return BUF_TYPE_PTX_TEXT;
    if (p[0] == '.' && (memcmp(p, ".version", 8) == 0 ||
                         memcmp(p, ".target",  7) == 0)) {
        return BUF_TYPE_PTX_TEXT;
    }
    return BUF_TYPE_UNKNOWN;
}


// =============================================================================
// Section 2: __fatBinC_Wrapper_t 透明 deref
// =============================================================================

const void* hook_cubin_unwrap_v2_wrappers(const void* buf, int max_depth)
{
    if (!buf || max_depth <= 0) return buf;
    const uint8_t* p = (const uint8_t*)buf;
    uint32_t m;
    memcpy(&m, p, 4);
    if (m != FATBIN_V2_MAGIC) return buf;

    // __fatBinC_Wrapper_t layout:
    //   offset 0:  u32 magic    = 0x466243b1
    //   offset 4:  u32 seq      (cubin 序号, 从 1 开始, 我们不用)
    //   offset 8:  u64 ptr      → 真正的 fatbin (0xBA55ED50) 或裸 cubin (ELF)
    //   offset 16: u64 data_ptr (data segment 指针, 常为 NULL)
    const void* real;
    memcpy(&real, p + 8, sizeof(void*));
    if (!real) return buf;  // 异常 ptr=NULL, 保守不 unwrap

    return hook_cubin_unwrap_v2_wrappers(real, max_depth - 1);
}


// =============================================================================
// Section 3: 计算 buffer 总长度
// =============================================================================

size_t hook_cubin_compute_elf_size(const uint8_t* data, size_t max_bytes)
{
    if (max_bytes < sizeof(Elf64_Ehdr)) return 0;
    if (memcmp(data, ELFMAG, SELFMAG) != 0) return 0;
    if (data[EI_CLASS] != ELFCLASS64) return 0;

    const Elf64_Ehdr* eh = (const Elf64_Ehdr*)data;
    if (eh->e_shoff == 0 || eh->e_shnum == 0) return 0;

    // 找最后一个 section 的结尾就是 ELF 的总长 (假设 section header table 在末尾)
    if (eh->e_shoff + (size_t)eh->e_shnum * eh->e_shentsize > max_bytes) return 0;
    const Elf64_Shdr* shdrs = (const Elf64_Shdr*)(data + eh->e_shoff);

    size_t end = eh->e_shoff + (size_t)eh->e_shnum * eh->e_shentsize;
    for (uint16_t i = 0; i < eh->e_shnum; ++i) {
        if (shdrs[i].sh_type == 8 /* SHT_NOBITS */) continue;
        size_t e = shdrs[i].sh_offset + shdrs[i].sh_size;
        if (e > end) end = e;
    }
    // ★ 算上 program header 表(它可能排在 section 数据/section header 表之后)
    if (eh->e_phoff && eh->e_phnum) {
        size_t ph_end = eh->e_phoff + (size_t)eh->e_phnum * eh->e_phentsize;
        if (ph_end > end) end = ph_end;
    }
    if (end > max_bytes) return 0;
    return end;
}

size_t hook_cubin_compute_buffer_size_ex(const void* buf, const void** out_real_buf)
{
    if (out_real_buf) *out_real_buf = NULL;
    if (!buf) return 0;

    // 透明 unwrap → 之后看到的就是 0xBA55ED50 / ELF / 其他
    const void* real = hook_cubin_unwrap_v2_wrappers(buf, FATBIN_V2_MAX_UNWRAP_DEPTH);
    if (out_real_buf) *out_real_buf = real;
    if (!real) return 0;

    const uint8_t* p = (const uint8_t*)real;
    uint32_t m;
    memcpy(&m, p, 4);

    // 1) 标准 fatbinary header
    if (m == FATBIN_MAGIC) {
        uint16_t header_size;
        uint64_t fat_size;
        memcpy(&header_size, p + 6, 2);
        memcpy(&fat_size, p + 8, 8);
        size_t total = (size_t)header_size + (size_t)fat_size;
        if (total < 16 || total > (1ull << 30)) return 0;
        return total;
    }

    // 2) 裸 ELF (raw cubin)
    if (memcmp(p, ELFMAG, SELFMAG) == 0) {
        return hook_cubin_compute_elf_size(p, 256ull << 20);
    }

    // 3) 未知 layout
    return 0;
}

size_t hook_cubin_compute_buffer_size(const void* buf)
{
    return hook_cubin_compute_buffer_size_ex(buf, NULL);
}


// =============================================================================
// Section 4: 配置
// =============================================================================

int hook_cubin_get_target_sm(void)
{
    if (g_hook_cfg.target_sm != 0) return (int)g_hook_cfg.target_sm;
    const char* env = getenv("HOOK_TARGET_SM");
    if (env && env[0]) return atoi(env);

    // 自动探测当前 device 的 compute capability (major*10 + minor)，缓存一次
    static int cached = -1;
    if (cached < 0) {
        cached = 0;
        typedef int (*ctxdev_t)(int*);
        typedef int (*devattr_t)(int*, int, int);
        ctxdev_t  ctxdev  = (ctxdev_t)  hook_resolve_cuda_symbol("cuCtxGetDevice");
        devattr_t devattr = (devattr_t) hook_resolve_cuda_symbol("cuDeviceGetAttribute");
        int dev = 0, major = 0, minor = 0;
        if (ctxdev && devattr && ctxdev(&dev) == 0) {
            devattr(&major, 75 /*COMPUTE_CAPABILITY_MAJOR*/, dev);
            devattr(&minor, 76 /*COMPUTE_CAPABILITY_MINOR*/, dev);
            if (major > 0) { cached = major*10 + minor;
                LOG_I("target_sm auto-detected = sm_%d", cached); }
        }
    }
    return cached;   // 0 = 仍拿不到 → 不过滤 (选最高 arch)
}


// =============================================================================
// Section 5: 解析单个 cubin (核心)
// =============================================================================

int hook_cubin_parse_one(const uint8_t* cubin,
                          size_t cubin_size,
                          size_t cubin_offset_in_buf,
                          parsed_kernel_t* out,
                          int max_out)
{
    if (!cubin || !out || max_out <= 0) return 0;
    if (cubin_size < sizeof(Elf64_Ehdr)) return 0;
    if (memcmp(cubin, ELFMAG, SELFMAG) != 0) return 0;
    if (cubin[EI_CLASS] != ELFCLASS64) return 0;

    const Elf64_Ehdr* eh = (const Elf64_Ehdr*)cubin;
    if (eh->e_machine != EM_CUDA) return 0;

    int target_sm = hook_cubin_get_target_sm();
    int cubin_sm  = (int)(eh->e_flags & 0xff);
    LOG_D("cubin@offset=%zu size=%zu sm=%d (target=%d)",
          cubin_offset_in_buf, cubin_size, cubin_sm, target_sm);

    // sm 过滤: 接受 cubin_sm <= target_sm (NVIDIA forward-compat 模式)
    //   - target_sm == 0: 全收, 不过滤
    //   - cubin_sm <= target_sm: 收 (原生匹配或 forward-compat)
    //   - cubin_sm  > target_sm: 跳过 (GPU 跑不了)
    if (target_sm != 0 && cubin_sm > target_sm) {
        LOG_D("  → SKIP (cubin sm=%d > target sm=%d, GPU can't run this)",
              cubin_sm, target_sm);
        return 0;
    }

    if (eh->e_shoff == 0 || eh->e_shnum == 0 ||
        eh->e_shstrndx >= eh->e_shnum) return 0;

    const Elf64_Shdr* shdrs = (const Elf64_Shdr*)(cubin + eh->e_shoff);
    const char* shstrtab = (const char*)(cubin + shdrs[eh->e_shstrndx].sh_offset);

    // ── 预扫描: 找 symtab + sym strtab. 用于 callgraph 抽取 ───────────────
    //   reloc 指向 sym idx, 要把它解析成 sym name, 再判断这个 name 是不是
    //   另一个 .text.<name> 段 (= 被 CALL 的 device function).
    const Elf64_Sym* symtab = NULL;
    size_t           symtab_count = 0;
    const char*      sym_strtab = NULL;
    for (uint16_t k = 0; k < eh->e_shnum; ++k) {
        if (shdrs[k].sh_type == SHT_SYMTAB) {
            symtab       = (const Elf64_Sym*)(cubin + shdrs[k].sh_offset);
            symtab_count = shdrs[k].sh_size / sizeof(Elf64_Sym);
            uint32_t link = shdrs[k].sh_link;
            if (link < eh->e_shnum) {
                sym_strtab = (const char*)(cubin + shdrs[link].sh_offset);
            }
            break;
        }
    }

    // 第一遍: 列出所有 .text.<name>, 记录段名 (callee 名字匹配用)
    #define MAX_TEXT_NAMES_PER_CUBIN 512
    const char* kernel_names_in_cubin[MAX_TEXT_NAMES_PER_CUBIN];
    int n_kernel_names = 0;
    for (uint16_t i = 0; i < eh->e_shnum; ++i) {
        const char* sec_name = shstrtab + shdrs[i].sh_name;
        if (strncmp(sec_name, ".text.", 6) != 0) continue;
        if (!(shdrs[i].sh_flags & SHF_EXECINSTR)) continue;
        if (shdrs[i].sh_size == 0) continue;
        if (n_kernel_names < MAX_TEXT_NAMES_PER_CUBIN) {
            kernel_names_in_cubin[n_kernel_names++] = sec_name + 6;  // 去 .text. 前缀
        }
    }
    LOG_D("cubin has %d .text section(s)", n_kernel_names);

    int out_count = 0;

    // 第二遍: 对每个 .text.<name> 段建 parsed_kernel_t
    for (uint16_t i = 0; i < eh->e_shnum && out_count < max_out; ++i) {
        const char* sec_name = shstrtab + shdrs[i].sh_name;

        if (strncmp(sec_name, ".text.", 6) != 0) continue;
        if (!(shdrs[i].sh_flags & SHF_EXECINSTR)) continue;
        if (shdrs[i].sh_size == 0) continue;
        if (shdrs[i].sh_size > (1u << 28)) continue;   // sanity 256MB

        const char* kname = sec_name + 6;

        // 不过滤 device function: 全部收, 后面靠 callgraph 闭包解密
        parsed_kernel_t* k = &out[out_count];
        memset(k, 0, sizeof(*k));
        strncpy(k->name, kname, sizeof(k->name) - 1);
        k->text_size              = (uint32_t)shdrs[i].sh_size;
        k->text_offset_in_fatbin  = (uint32_t)(cubin_offset_in_buf + shdrs[i].sh_offset);
        k->num_relocs = 0;
        k->num_callees = 0;
        k->reloc_offsets = NULL;
        k->reloc_lengths = NULL;
        k->reloc_cap     = 0;

        // ── 预扫描: 先数出指向该 .text 的 reloc 总数, 据此一次性 malloc ──
        //   ★ 动态分配取代旧的定长 64 截断: 把这个 kernel 的所有 reloc 全记下来,
        //     不再 "塞满 64 就丢弃"。reloc 全 = 后续切段才能把全部 reloc 洞 skip 掉。
        //   reloc 全是等长 SASS_INSN_SIZE (下面填充时写死), 故只需数 entry 个数。
        {
            size_t reloc_total = 0;
            for (uint16_t j = 0; j < eh->e_shnum; ++j) {
                if (shdrs[j].sh_type != SHT_REL && shdrs[j].sh_type != SHT_RELA) continue;
                if (shdrs[j].sh_info != i) continue;
                int    is_rela2    = (shdrs[j].sh_type == SHT_RELA);
                size_t entry_size2 = is_rela2 ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel);
                if (entry_size2 == 0) continue;
                reloc_total += shdrs[j].sh_size / entry_size2;
            }
            if (reloc_total > 0) {
                // 上限 sanity: reloc 不可能多于 .text 的指令数 (每条 16B)。
                size_t max_insns = (size_t)k->text_size / SASS_INSN_SIZE;
                if (max_insns > 0 && reloc_total > max_insns) reloc_total = max_insns;

                k->reloc_offsets = (uint32_t*)malloc(reloc_total * sizeof(uint32_t));
                k->reloc_lengths = (uint32_t*)malloc(reloc_total * sizeof(uint32_t));
                if (!k->reloc_offsets || !k->reloc_lengths) {
                    // fail-closed: 分配失败 → 无法保证这个 kernel 被完整加密保护。
                    //   宁可终止进程, 也不让 kernel 漏加密 (与校验/握手失败同立场)。
                    LOG_E("parse: kernel '%s' reloc malloc(%zu) FAILED — aborting "
                          "(fail-closed: refuse to leave kernel unencrypted)",
                          k->name, reloc_total);
                    fprintf(stderr,
                            "[PARSER] FATAL: reloc malloc failed for '%s' — aborting\n",
                            k->name);
                    fflush(stderr);
                    abort();
                }
                k->reloc_cap = (uint32_t)reloc_total;
            }
        }

        // ── 找指向该 .text 的所有 reloc section ──
        for (uint16_t j = 0; j < eh->e_shnum; ++j) {
            if (shdrs[j].sh_type != SHT_REL && shdrs[j].sh_type != SHT_RELA) continue;
            if (shdrs[j].sh_info != i) continue;

            int is_rela = (shdrs[j].sh_type == SHT_RELA);
            size_t entry_size = is_rela ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel);
            if (entry_size == 0) continue;
            size_t rcount = shdrs[j].sh_size / entry_size;

            for (size_t r_idx = 0; r_idx < rcount; ++r_idx) {
                uint64_t r_off;
                uint64_t r_info;
                if (is_rela) {
                    const Elf64_Rela* r =
                        (const Elf64_Rela*)(cubin + shdrs[j].sh_offset) + r_idx;
                    r_off  = r->r_offset;
                    r_info = r->r_info;
                } else {
                    const Elf64_Rel* r =
                        (const Elf64_Rel*)(cubin + shdrs[j].sh_offset) + r_idx;
                    r_off  = r->r_offset;
                    r_info = r->r_info;
                }
                if (r_off >= k->text_size) continue;     // 越界保护

                // 诊断: reloc 详细信息
                uint32_t r_type = (uint32_t)(r_info & 0xffffffffu);
                uint32_t r_sym  = (uint32_t)(r_info >> 32);
                const char* r_sym_name = "?";
                if (sym_strtab && r_sym < symtab_count) {
                    const char* nm = sym_strtab + symtab[r_sym].st_name;
                    if (nm && *nm) r_sym_name = nm;
                }
                LOG_D("  reloc[%zu] r_offset=0x%lx r_type=0x%x sym_idx=%u sym='%s'",
                      r_idx, (unsigned long)r_off, r_type, r_sym, r_sym_name);

                // sm_70+ 一条 SASS 是 16 字节, r_off 落在哪条指令上 → 整条 skip
                uint32_t insn_start =
                    (uint32_t)((r_off / SASS_INSN_SIZE) * SASS_INSN_SIZE);
                if (k->num_relocs < k->reloc_cap) {
                    k->reloc_offsets[k->num_relocs] = insn_start;
                    k->reloc_lengths[k->num_relocs] = SASS_INSN_SIZE;
                    k->num_relocs++;
                } else {
                    // 正常情况下到不了这里 (cap = 预扫描数出的精确总数)。
                    // 万一 reloc section 在两次扫描间被并发改了 (不该发生), 兜底丢弃。
                    LOG_W("kernel '%s' reloc exceeds pre-scanned cap %u — skipping extra",
                          k->name, k->reloc_cap);
                }

                // ── callgraph 抽取: reloc 指向的 sym 是不是另一个 .text.<name>? ──
                //   ELF64 reloc: r_info 高 32 位 = sym idx
                uint32_t sym_idx = (uint32_t)(r_info >> 32);
                if (sym_idx >= symtab_count || !sym_strtab) continue;
                const char* target_sym = sym_strtab + symtab[sym_idx].st_name;
                if (!target_sym || !*target_sym) continue;

                // 在 kernel_names_in_cubin 中查找
                int is_callee = 0;
                for (int kn = 0; kn < n_kernel_names; ++kn) {
                    if (strcmp(target_sym, kernel_names_in_cubin[kn]) == 0) {
                        is_callee = 1;
                        break;
                    }
                }
                if (!is_callee) continue;

                // 自己引自己 (自指 reloc) 跳过
                if (strcmp(target_sym, kname) == 0) continue;

                // 去重 + 加入 callee 列表
                int already = 0;
                for (uint32_t c = 0; c < k->num_callees; ++c) {
                    if (strcmp(k->callee_names[c], target_sym) == 0) {
                        already = 1;
                        break;
                    }
                }
                if (!already && k->num_callees < MAX_CALLEES_PER_KERNEL) {
                    strncpy(k->callee_names[k->num_callees], target_sym,
                            sizeof(k->callee_names[0]) - 1);
                    k->num_callees++;
                    LOG_D("  callgraph: '%s' --reloc@0x%lx--> '%s'",
                          kname, (unsigned long)r_off, target_sym);
                }
            }
        }

        // 排序 + 去重合并 (同一条 SASS 上多个 reloc 会展开成同一个 16B 区间)
        if (k->num_relocs > 0) {
            // 选择排序 (prototype 数量小)
            for (uint32_t a = 0; a + 1 < k->num_relocs; ++a) {
                uint32_t min_idx = a;
                for (uint32_t b = a + 1; b < k->num_relocs; ++b) {
                    if (k->reloc_offsets[b] < k->reloc_offsets[min_idx]) min_idx = b;
                }
                if (min_idx != a) {
                    uint32_t to = k->reloc_offsets[a];
                    uint32_t tl = k->reloc_lengths[a];
                    k->reloc_offsets[a] = k->reloc_offsets[min_idx];
                    k->reloc_lengths[a] = k->reloc_lengths[min_idx];
                    k->reloc_offsets[min_idx] = to;
                    k->reloc_lengths[min_idx] = tl;
                }
            }
            // 合并重叠 / 相邻
            uint32_t merged = 1;
            for (uint32_t a = 1; a < k->num_relocs; ++a) {
                uint32_t prev_end = k->reloc_offsets[merged-1] +
                                    k->reloc_lengths[merged-1];
                if (k->reloc_offsets[a] <= prev_end) {
                    uint32_t cur_end = k->reloc_offsets[a] + k->reloc_lengths[a];
                    if (cur_end > prev_end)
                        k->reloc_lengths[merged-1] = cur_end - k->reloc_offsets[merged-1];
                } else {
                    k->reloc_offsets[merged] = k->reloc_offsets[a];
                    k->reloc_lengths[merged] = k->reloc_lengths[a];
                    merged++;
                }
            }
            k->num_relocs = merged;
        }

        LOG_D("kernel '%s' .text@0x%x size=%u relocs=%u callees=%u",
              k->name, k->text_offset_in_fatbin, k->text_size,
              k->num_relocs, k->num_callees);
        for (uint32_t c = 0; c < k->num_callees; ++c) {
            LOG_D("  └─ calls '%s'", k->callee_names[c]);
        }
        out_count++;
    }

    return out_count;

    #undef MAX_TEXT_NAMES_PER_CUBIN
}


// =============================================================================
// Section 5.5 (DEBUG): dump "没找到 EM_CUDA ELF" 的 buffer, 搞清它到底是什么
//
// extract_and_parse 在整段 buffer 里扫不到任何 EM_CUDA ELF 时调用. 目的是区分:
//   (a) 真·纯 PTX fatbin (没有 SASS, 只能 JIT)              —— 跳过是对的
//   (b) 压缩过的 SASS/PTX fatbin (raw ELFMAG 扫不到 → 误判) —— parser 得先解压
//   (c) 其它奇怪 layout
//
// 做两件事:
//   1) 把整段原始 buffer 落盘 (默认 /tmp/hook_noelf_dump, 可用 HOOK_DUMP_NOELF_DIR
//      改路径), 文件名带 pid+seq+size, 之后可离线 cuobjdump / xxd.
//   2) 解析 0xBA55ED50 fatbinary header + 逐个 entry header, 打到日志:
//      kind(PTX/ELF) / sm / 各 size / flags / payload 头几个字节;
//      用 "payload 是不是 ELFMAG/PTX 明文" 来判定是否被压缩 (这个判定不依赖
//      易变的 header 偏移, 最稳).
//
// 不依赖任何 env 开关默认就会跑 (这是个低频 error 路径); 每进程最多落盘 DUMP_CAP
// 个文件防失控. 结构化日志永远打.
// =============================================================================

static void dbg_hex(const uint8_t* p, size_t n, char* out, size_t out_cap)
{
    static const char hx[] = "0123456789abcdef";
    size_t maxb = (out_cap > 1) ? (out_cap - 1) / 3 : 0;
    if (n > maxb) n = maxb;
    size_t o = 0;
    for (size_t i = 0; i < n; ++i) {
        out[o++] = hx[(p[i] >> 4) & 0xf];
        out[o++] = hx[p[i] & 0xf];
        out[o++] = ' ';
    }
    out[o] = '\0';
}

static void hook_cubin_dump_noelf_buffer(const uint8_t* buf, size_t buf_size)
{
    if (!buf || buf_size == 0) return;

    static volatile int s_seq = 0;
    int seq = __sync_fetch_and_add(&s_seq, 1);
    const int DUMP_CAP = 64;   // 每进程最多落盘多少个原始文件

    // ── 1) 原始 buffer 落盘 ──────────────────────────────────────
    const char* dir = getenv("HOOK_DUMP_NOELF_DIR");
    if (!dir || !dir[0]) dir = "/tmp/hook_noelf_dump";

    if (seq < DUMP_CAP) {
        mkdir(dir, 0755);   // 已存在则失败, 忽略
        char path[1024];
        snprintf(path, sizeof(path), "%s/noelf_pid%d_seq%02d_%zub.fatbin",
                 dir, (int)getpid(), seq, buf_size);
        FILE* f = fopen(path, "wb");
        if (f) {
            size_t wr = fwrite(buf, 1, buf_size, f);
            fclose(f);
            LOG_E("NOELF-DUMP: wrote raw buffer -> %s (%zu/%zu bytes)",
                  path, wr, buf_size);
            LOG_E("NOELF-DUMP: inspect:  cuobjdump -lelf -lptx %s   "
                  "(also: cuobjdump -sass %s ; xxd %s | head -40)",
                  path, path, path);
        } else {
            LOG_E("NOELF-DUMP: fopen('%s') failed, raw buffer NOT written "
                  "(check HOOK_DUMP_NOELF_DIR / 权限)", path);
        }
    } else if (seq == DUMP_CAP) {
        LOG_E("NOELF-DUMP: hit file cap (%d this process), stop writing files "
              "(下面的结构化日志仍会打)", DUMP_CAP);
    }

    // ── 2) 结构化解析 (永远执行) ─────────────────────────────────
    char head[3 * 32 + 1];
    dbg_hex(buf, 32, head, sizeof(head));
    LOG_E("NOELF-DUMP seq=%d size=%zu  head[0..31]= %s", seq, buf_size, head);

    uint32_t magic = 0;
    memcpy(&magic, buf, 4);

    // 情况: 整个 buffer 就是一个裸 ELF (那 scan 没收多半是 e_machine != EM_CUDA)
    if (memcmp(buf, ELFMAG, SELFMAG) == 0 && buf_size >= sizeof(Elf64_Ehdr)) {
        const Elf64_Ehdr* eh = (const Elf64_Ehdr*)buf;
        LOG_E("NOELF-DUMP: buffer 是 RAW ELF, e_machine=%u (EM_CUDA=%d) "
              "e_flags=0x%x (sm=%d). %s",
              (unsigned)eh->e_machine, EM_CUDA, (unsigned)eh->e_flags,
              (int)(eh->e_flags & 0xff),
              (eh->e_machine == EM_CUDA)
                  ? "(本该被收, 反而没收?! 查 compute_elf_size)"
                  : "(不是 CUDA ELF -> 所以被跳过)");
        return;
    }

    if (magic != FATBIN_MAGIC) {
        LOG_E("NOELF-DUMP: 不是 0xBA55ED50 fatbinary (magic=0x%08x). "
              "无法逐 entry 走; 看上面的 head hex / 落盘文件.", magic);
        return;
    }

    // 0xBA55ED50 fatbinary header: magic@0, ver@4(u16), hdr_size@6(u16), fat_size@8(u64)
    uint16_t wrap_ver = 0, wrap_hdr = 0;
    uint64_t fat_size = 0;
    memcpy(&wrap_ver, buf + 4, 2);
    memcpy(&wrap_hdr, buf + 6, 2);
    memcpy(&fat_size, buf + 8, 8);
    LOG_E("NOELF-DUMP: fatbinary v=%u header_size=%u fat_size=%llu (buf_size=%zu)",
          (unsigned)wrap_ver, (unsigned)wrap_hdr,
          (unsigned long long)fat_size, buf_size);

    size_t off = wrap_hdr ? (size_t)wrap_hdr : 16;
    size_t end = (size_t)wrap_hdr + (size_t)fat_size;
    if (end > buf_size) end = buf_size;

    int idx = 0;
    int n_ptx = 0, n_elf = 0, n_comp = 0, n_other = 0;

    while (off + 16 <= end) {
        uint16_t kind = 0, ever = 0;
        uint32_t ehdr_size = 0;
        uint64_t padded = 0;
        memcpy(&kind,      buf + off + 0, 2);
        memcpy(&ever,      buf + off + 2, 2);
        memcpy(&ehdr_size, buf + off + 4, 4);
        memcpy(&padded,    buf + off + 8, 8);

        if (ehdr_size < 16 || ehdr_size > 1024 || off + ehdr_size > end) {
            LOG_E("  entry[%d]@0x%zx: header 不合理 (kind=%u ehdr_size=%u) — 停止",
                  idx, off, (unsigned)kind, (unsigned)ehdr_size);
            break;
        }

        const uint8_t* payload = buf + off + ehdr_size;
        size_t payload_avail = end - (off + ehdr_size);
        size_t payload_show  = payload_avail < 16 ? payload_avail : 16;

        // best-effort sm/flags (布局随版本变, 仅参考; 以下面 hdr hex 为准)
        uint32_t arch_guess = 0;
        uint64_t flags_guess = 0;
        if (ehdr_size >= 0x24) memcpy(&arch_guess,  buf + off + 0x20, 4);
        if (ehdr_size >= 0x34) memcpy(&flags_guess, buf + off + 0x2c, 8);

        const char* kind_s = (kind == 1) ? "PTX" : (kind == 2) ? "ELF" : "?";
        const char* verdict;
        if (payload_avail >= 4 && memcmp(payload, ELFMAG, SELFMAG) == 0) {
            verdict = "payload=ELF(明文)"; n_elf++;
        } else if (payload_avail >= 2 && payload[0] == '/' && payload[1] == '/') {
            verdict = "payload=PTX(明文)"; n_ptx++;
        } else if (payload_avail >= 1 && payload[0] == '.') {
            verdict = "payload=PTX(明文?)"; n_ptx++;
        } else {
            verdict = "payload=非明文 -> 多半被压缩"; n_comp++;
        }
        if (kind != 1 && kind != 2) n_other++;

        // dump header (最多 64B) + payload 头 16B
        char hhex[3 * 64 + 1];
        size_t hshow = ehdr_size < 64 ? ehdr_size : 64;
        dbg_hex(buf + off, hshow, hhex, sizeof(hhex));
        char phex[3 * 16 + 1];
        dbg_hex(payload, payload_show, phex, sizeof(phex));

        LOG_E("  entry[%d]@0x%zx kind=%u(%s) ver=%u ehdr=%u padded=%llu "
              "sm~=%u flags~=0x%llx | %s",
              idx, off, (unsigned)kind, kind_s, (unsigned)ever,
              (unsigned)ehdr_size, (unsigned long long)padded,
              (unsigned)(arch_guess & 0xff),
              (unsigned long long)flags_guess, verdict);
        LOG_E("      hdr%zuB= %s", hshow, hhex);
        LOG_E("      pay16B= %s", phex);

        size_t next = off + ehdr_size + (size_t)padded;
        if (next <= off) { LOG_E("  entry 前进卡住 (padded=0?), 停止"); break; }
        off = next;
        idx++;
        if (idx > 256) { LOG_E("  entry 太多 (>256), 停止"); break; }
    }

    LOG_E("NOELF-DUMP summary: %d entries | ELF(明文)=%d PTX(明文)=%d "
          "压缩/未知payload=%d 异常kind=%d", idx, n_elf, n_ptx, n_comp, n_other);
    if (n_comp > 0 && n_elf == 0) {
        LOG_E("NOELF-DUMP ==> 极可能【压缩的 fatbin】: raw ELFMAG 扫不到所以被判成 "
              "PTX-only. parser 要先解压(LZ4/NV scheme)再找 EM_CUDA ELF.");
    } else if (n_ptx > 0 && n_elf == 0 && n_comp == 0) {
        LOG_E("NOELF-DUMP ==> 确实是【纯 PTX】fatbin (无 SASS), 只能 JIT.");
    }
}


// =============================================================================
// Section 6: 扫描 buffer 找所有 ELF, 逐个 parse
// =============================================================================

int hook_cubin_extract_and_parse(const uint8_t* buf,
                                      size_t buf_size,
                                      parsed_kernel_t* out,
                                      int max_out)
    {
        if (!buf || !out || max_out <= 0 || buf_size == 0) return 0;
 
        int target_sm = hook_cubin_get_target_sm();
 
        // ─── PASS 1: 预扫所有 EM_CUDA ELF, 找出 driver 会选的那个 SM 变种 ───
        // CUDA driver 的选择规则:
        //   1. exact match  (cubin_sm == device_sm)  优先
        //   2. 否则 cubin_sm <= device_sm 里最高的    (forward-compat)
        //   3. 没有 SASS 就 JIT PTX                   (我们不处理)
        // best_sm = -1 表示"还没找到任何可用的 SASS 变种"
        int best_sm  = -1;        // 选中的 SM (符合规则 1+2)
        int max_sm   = -1;        // fatbin 里出现过的最高 SM (用于 diag)
        int n_elfs   = 0;         // 总 EM_CUDA ELF 个数 (diag)
 
        {
            size_t i = 0;
            while (i + SELFMAG < buf_size) {
                if (memcmp(buf + i, ELFMAG, SELFMAG) == 0 &&
                    i + sizeof(Elf64_Ehdr) <= buf_size &&
                    buf[i + EI_CLASS] == ELFCLASS64)
                {
                    size_t elf_size = hook_cubin_compute_elf_size(buf + i, buf_size - i);
                    if (elf_size > 0) {
                        const Elf64_Ehdr* eh = (const Elf64_Ehdr*)(buf + i);
                        if (eh->e_machine == EM_CUDA) {
                            int cubin_sm = (int)(eh->e_flags & 0xff);
                            n_elfs++;
                            if (cubin_sm > max_sm) max_sm = cubin_sm;
                            // 候选: target_sm==0 时全收, 否则只收 <= target
                            if (target_sm == 0 || cubin_sm <= target_sm) {
                                if (cubin_sm > best_sm) best_sm = cubin_sm;
                            }
                            LOG_D("scan: elf@0x%zx sm=%d size=%zu", i, cubin_sm, elf_size);
                        }
                        i += elf_size;
                        continue;
                    }
                }
                ++i;
            }
        }
 
        // ─── 决策 ───
        if (n_elfs == 0) {
            // 整个 buffer 里一个 EM_CUDA ELF 都没有 — 可能是 PTX-only fatbin.
            // ★ user-requested: LOG_E + return 0 → encrypt_fatbin 返回 NULL
            //   → load 走 passthrough (不加密但继续跑). 不 abort, 方便后续调试.
            //   TODO: 后续添加 PTX-only fatbin 的处理逻辑 (大概率得 JIT 拦截
            //         或者直接 passthrough + 标记).
            LOG_E("parse_fatbin: NO EM_CUDA ELF found in %zu-byte buffer "
                  "(likely PTX-only fatbin). Encryption SKIPPED for this load. "
                  "If this kernel runs, it's plaintext.",
                  buf_size);
            hook_cubin_dump_noelf_buffer(buf, buf_size);   // ★ NOELF-DUMP: 落盘 + 解析
            return 0;
        }
 
        if (best_sm < 0) {
            // 有 SASS, 但全部 sm > target_sm — GPU 跑不了任何一个.
            // driver 这种情况下也跑不了 (会 fallback PTX, 但我们没有 PTX).
            // 同样: LOG_E + return 0, 不 abort.
            LOG_E("parse_fatbin: NO usable SASS variant <= target_sm=%d "
                  "(max found in fatbin=%d). All variants are newer than current GPU. "
                  "Encryption SKIPPED.",
                  target_sm, max_sm);
            return 0;
        }
 
        LOG_I("parse_fatbin: selected best_sm=%d (target_sm=%d, "
              "%d ELF(s) in fatbin, max_sm=%d)",
              best_sm, target_sm, n_elfs, max_sm);
 
        // ─── PASS 2: 只解析 cubin_sm == best_sm 的 ELF, 其他全跳过 ───
        int total = 0;
        size_t i = 0;
        while (i + SELFMAG < buf_size && total < max_out) {
            if (memcmp(buf + i, ELFMAG, SELFMAG) == 0 &&
                i + sizeof(Elf64_Ehdr) <= buf_size &&
                buf[i + EI_CLASS] == ELFCLASS64)
            {
                size_t elf_size = hook_cubin_compute_elf_size(buf + i, buf_size - i);
                if (elf_size > 0) {
                    const Elf64_Ehdr* eh = (const Elf64_Ehdr*)(buf + i);
                    if (eh->e_machine == EM_CUDA) {
                        int cubin_sm = (int)(eh->e_flags & 0xff);
                        if (cubin_sm == best_sm) {
                            int n = hook_cubin_parse_one(buf + i, elf_size, i,
                                                          out + total, max_out - total);
                            total += n;
                            LOG_D("pick: elf@0x%zx sm=%d → %d kernel(s) parsed",
                                  i, cubin_sm, n);
                        } else {
                            LOG_D("drop: elf@0x%zx sm=%d (not best_sm=%d)",
                                  i, cubin_sm, best_sm);
                        }
                    }
                    i += elf_size;
                    continue;
                }
            }
            ++i;
        }
        return total;
    }


int hook_cubin_parse_fatbin(const void* fatbin_buf,
                             size_t buf_size,
                             parsed_kernel_t* out,
                             int max_out)
{
    if (!fatbin_buf || !out || max_out <= 0) return 0;
    if (buf_size == 0) return 0;

    int n = hook_cubin_extract_and_parse((const uint8_t*)fatbin_buf, buf_size,
                                          out, max_out);
    LOG_I("parse_fatbin: %d kernel(s) found in %zu bytes", n, buf_size);
    return n;
}

// ─────────────────────────────────────────────────────────────────
// 释放 parsed_kernel_t 数组里每个元素动态分配的 reloc 表
//   见 hook_cubin_parser.h 的说明。只 free 内部 reloc 指针并置 NULL,
//   不 free(arr) 本身 (由调用方做)。free(NULL) 安全, 故未填充的元素
//   (reloc 指针为 NULL) 也能安全遍历。
// ─────────────────────────────────────────────────────────────────
void hook_cubin_parsed_array_free(parsed_kernel_t* arr, int count)
{
    if (!arr || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        free(arr[i].reloc_offsets);
        free(arr[i].reloc_lengths);
        arr[i].reloc_offsets = NULL;
        arr[i].reloc_lengths = NULL;
        arr[i].reloc_cap     = 0;
        arr[i].num_relocs    = 0;
    }
}