// =============================================================================
// integrity.cpp — GPU 完整性校验 (checksum) 模块实现
//
// 从 checksum_launcher.cpp 抽出. 对外接口见 integrity.h.
// 公开 API: run_integrity_checksum_with_modules() + IntegrityResult.
// 下面的类型定义和辅助函数 (timer / ResolvedSeg / resolve_* / read_* 等)
// 都是本模块内部实现细节, 一律内部链接 (static / 匿名), 不对外暴露.
// =============================================================================

#include "integrity.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cinttypes>
#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <algorithm>
#include <elf.h>

// ── 内部类型 (原在 integrity.h, 现收为模块内部) ──
using timer = std::chrono::high_resolution_clock;
using Time  = decltype(timer::now());

struct TextSection {
    std::string name;
    std::string sym;
    uint64_t    file_offset;
    uint64_t    size;
    uint64_t    gpu_addr;
};

struct ResolvedSeg {
    bool        valid;
    std::string label;
    uint64_t    min_addr;
    uint64_t    pow2_size;
    uint64_t    span_total;
    size_t      total_syms;
    size_t      resolved_syms;
};

static double seconds(decltype(timer::now() - timer::now()) x) {
    return std::chrono::duration<double>(x).count();
}

// ============================================================================
// export-table trick: 拿 CUfunction 对应的 GPU 上 .text.* 段起始地址
// ============================================================================
static CUuuid CU_ETID_ToolsModule = {{
    '\x6e','\x16','\x3f','\xbe','\xb9','\x58','\x44','\x4d',
    '\x83','\x5c','\xe1','\x82','\xaf','\xf1','\x99','\x1e'
}};
typedef CUresult (*pfn_get_func_addr_t)(CUfunction, uint64_t*);

static uint64_t get_gpu_func_addr(CUfunction fn) {
    const void **etbl = nullptr;
    if (cuGetExportTable((const void**)&etbl, &CU_ETID_ToolsModule)
            != CUDA_SUCCESS) return 0;
    pfn_get_func_addr_t pfn = nullptr;
    std::memcpy(&pfn, (uint8_t*)etbl + 0x138, 8);
    if (!pfn) return 0;
    uint64_t addr = 0;
    pfn(fn, &addr);
    return addr;
}


// ── 内存读取 helper: 从 buf[off] 拷 n 字节到 dst, 带边界检查 ──
//   越界返回 false (调用方据此报错退出, 与原 fread 失败同义).
//   解法B: cubin 从 .so 内存数组来, 没有文件路径, ELF 解析改为直接读内存.
static inline bool mem_read(const uint8_t* buf, size_t buf_len,
                            uint64_t off, void* dst, size_t n) {
    if (off + n > buf_len) return false;
    std::memcpy(dst, buf + off, n);
    return true;
}

static std::vector<TextSection> read_text_sections(const uint8_t* buf, size_t buf_len) {
    std::vector<TextSection> out;
    if (!buf || buf_len < sizeof(Elf64_Ehdr)) {
        printf("[integrity][err] read_text_sections: buf null or too small\n");
        std::exit(1);
    }
    Elf64_Ehdr eh;
    if (!mem_read(buf, buf_len, 0, &eh, sizeof(eh))) std::exit(1);
    Elf64_Shdr ss;
    if (!mem_read(buf, buf_len,
                  eh.e_shoff + (uint64_t)eh.e_shstrndx * eh.e_shentsize,
                  &ss, sizeof(ss))) std::exit(1);
    std::vector<char> strtab(ss.sh_size);
    if (!mem_read(buf, buf_len, ss.sh_offset, strtab.data(), ss.sh_size)) std::exit(1);
    for (int i = 0; i < eh.e_shnum; i++) {
        Elf64_Shdr sh;
        if (!mem_read(buf, buf_len,
                      eh.e_shoff + (uint64_t)i * eh.e_shentsize,
                      &sh, sizeof(sh))) std::exit(1);
        const char* nm = strtab.data() + sh.sh_name;
        if (std::strncmp(nm, ".text.", 6) != 0) continue;
        TextSection ts{nm, nm + 6, sh.sh_offset, sh.sh_size, 0};
        out.push_back(ts);
    }
    return out;
}

static uint64_t next_pow2_ceil(uint64_t x) {
    if (x <= 1) return 1;
    if ((x & (x - 1)) == 0) return x;
    uint64_t p = 1; while (p < x) p <<= 1; return p;
}

// ============================================================================
// (v7 NEW) 按 section name 查 section header.
//   - 用于 --cp1 模式下定位 .nv.global.init / .nv.constant3 / .nv.constant4
//   - 返回 section index (在 SHT 里的下标), 找不到返回 -1.
//   - 顺便把 sh 信息回填到 *out_shdr.
// ============================================================================
static int find_section_by_name(const uint8_t* buf, size_t buf_len, const char* name,
                                Elf64_Shdr* out_shdr) {
    if (!buf || buf_len < sizeof(Elf64_Ehdr)) return -1;
    Elf64_Ehdr eh;
    if (!mem_read(buf, buf_len, 0, &eh, sizeof(eh))) return -1;
    Elf64_Shdr ss;
    if (!mem_read(buf, buf_len,
                  eh.e_shoff + (uint64_t)eh.e_shstrndx * eh.e_shentsize,
                  &ss, sizeof(ss))) return -1;
    std::vector<char> strtab(ss.sh_size);
    if (!mem_read(buf, buf_len, ss.sh_offset, strtab.data(), ss.sh_size)) return -1;
    int found = -1;
    for (int i = 0; i < eh.e_shnum; i++) {
        Elf64_Shdr sh;
        if (!mem_read(buf, buf_len,
                      eh.e_shoff + (uint64_t)i * eh.e_shentsize,
                      &sh, sizeof(sh))) return -1;
        const char* nm = strtab.data() + sh.sh_name;
        if (std::strcmp(nm, name) == 0) {
            found = i;
            if (out_shdr) *out_shdr = sh;
            break;
        }
    }
    return found;
}

// ============================================================================
// (v7 NEW) 找 symtab 里 st_shndx == section_idx 且能 cuModuleGetGlobal 解析的
//          符号 (st_info == 0x11 = STB_GLOBAL << 4 | STT_OBJECT).
//   - 返回 (name, elf_size) 列表. elf_size 只是 fallback, 真实 size 还是看
//     cuModuleGetGlobal 返回值.
//   - 找不到 symtab 或没有匹配符号时返回空 vector.
// ============================================================================
struct SymInSection {
    std::string name;
    uint64_t    elf_size;
};
static std::vector<SymInSection>
    find_symbols_in_section(const uint8_t* buf, size_t buf_len, int section_idx) {
    std::vector<SymInSection> out;
    if (!buf || buf_len < sizeof(Elf64_Ehdr)) return out;

    Elf64_Ehdr eh;
    if (!mem_read(buf, buf_len, 0, &eh, sizeof(eh))) return out;

    Elf64_Shdr symtab_hdr{}, strtab_hdr{};
    bool found = false;
    for (int i = 0; i < eh.e_shnum; i++) {
        Elf64_Shdr sh;
        if (!mem_read(buf, buf_len,
                      eh.e_shoff + (uint64_t)i * eh.e_shentsize,
                      &sh, sizeof(sh))) return out;
        if (sh.sh_type == SHT_SYMTAB) {
            symtab_hdr = sh;
            if (!mem_read(buf, buf_len,
                          eh.e_shoff + (uint64_t)sh.sh_link * eh.e_shentsize,
                          &strtab_hdr, sizeof(strtab_hdr))) return out;
            found = true;
            break;
        }
    }
    if (!found) return out;

    std::vector<char> strtab(strtab_hdr.sh_size);
    if (!mem_read(buf, buf_len, strtab_hdr.sh_offset,
                  strtab.data(), strtab_hdr.sh_size)) return out;

    size_t n = symtab_hdr.sh_size / symtab_hdr.sh_entsize;
    for (size_t i = 0; i < n; i++) {
        Elf64_Sym sym;
        if (!mem_read(buf, buf_len,
                      symtab_hdr.sh_offset + i * symtab_hdr.sh_entsize,
                      &sym, sizeof(sym))) return out;
        if ((int)sym.st_shndx != section_idx) continue;
        // (v7.1) 只过滤 type==OBJECT, binding 不限. CUDA 编译器对 static
        // __device__ const 数据 (e.g. .nv.constant 里的 SHA-256 K 表, lgamma
        // 表) 给 LOCAL binding, 之前只认 GLOBAL+OBJECT (st_info==0x11) 会漏掉.
        // 现在认 LOCAL+OBJECT (0x01), GLOBAL+OBJECT (0x11), WEAK+OBJECT (0x21).
        // cuModuleGetGlobal 实测 LOCAL OBJECT 也能解出来.
        if ((sym.st_info & 0xf) != STT_OBJECT) continue;
        std::string nm = strtab.data() + sym.st_name;
        if (nm.empty()) continue;
        out.push_back({nm, (uint64_t)sym.st_size});
    }
    return out;
}

// ============================================================================
// (v7 NEW) 统一的"一个 seg 的解析结果".
//   - 给 --cp1 模式用. 一个 ResolvedSeg 描述一个 seg 要指向哪个 GPU 地址,
//     以及该 seg 的 next_pow2 覆盖范围.
// ============================================================================

// 把 read_text_sections 那一坨逻辑包成 seg 解析:
//   遍历所有 .text.* section, 每个用 cuModuleGetFunction + export-table 拿
//   GPU 地址, 然后算 min/max + top_size + next_pow2.
static ResolvedSeg resolve_text_for_seg(const uint8_t* buf, size_t buf_len, CUmodule mod) {
    ResolvedSeg r{}; r.label = ".text.*";
    auto secs = read_text_sections(buf, buf_len);
    r.total_syms = secs.size();
    if (secs.empty()) return r;

    std::vector<TextSection*> resolved;
    for (auto& s : secs) {
        CUfunction fn;
        if (cuModuleGetFunction(&fn, mod, s.sym.c_str()) != CUDA_SUCCESS) continue;
        s.gpu_addr = get_gpu_func_addr(fn);
        if (s.gpu_addr) resolved.push_back(&s);
    }
    r.resolved_syms = resolved.size();
    if (resolved.empty()) return r;

    std::sort(resolved.begin(), resolved.end(),
              [](TextSection* a, TextSection* b){
                  return a->gpu_addr < b->gpu_addr;
              });
    uint64_t min_addr = resolved.front()->gpu_addr;
    uint64_t max_addr = resolved.back()->gpu_addr;
    uint64_t top_size = resolved.back()->size;
    uint64_t span     = max_addr - min_addr + top_size;
    r.min_addr   = min_addr;
    r.span_total = span;
    r.pow2_size  = next_pow2_ceil(span);
    r.valid      = true;
    return r;
}

// 对一个非 text section (.nv.global.init / .nv.constant3 / .nv.constant4):
//   - find_section_by_name 拿 section index
//   - find_symbols_in_section 拿该节内 OBJECT 符号
//   - 每个符号 cuModuleGetGlobal 拿 GPU 地址
//   - 算 min/max_end + next_pow2
static ResolvedSeg resolve_object_section_for_seg(const uint8_t* buf, size_t buf_len,
                                                  CUmodule mod,
                                                  const char* sec_name) {
    ResolvedSeg r{}; r.label = sec_name;
    Elf64_Shdr sh{};
    int idx = find_section_by_name(buf, buf_len, sec_name, &sh);
    if (idx < 0) {
        printf("  [warn] section %s not found in cubin\n", sec_name);
        return r;
    }
    auto syms = find_symbols_in_section(buf, buf_len, idx);
    r.total_syms = syms.size();
    if (syms.empty()) {
        // 没有任何 OBJECT 符号 (LOCAL/GLOBAL/WEAK 都没有). 真匿名编译器字面量,
        // 没办法走 cuModuleGetGlobal. 报错让用户看到, 而不是悄悄成功成空 seg.
        printf("  [warn] no OBJECT symbols (any binding) in section %s\n"
               "         (truly anonymous compiler-emitted literals;\n"
               "          can't be resolved via cuModuleGetGlobal)\n",
               sec_name);
        return r;
    }

    uint64_t min_addr = UINT64_MAX, max_end = 0;
    size_t   resolved = 0;
    for (auto& s : syms) {
        CUdeviceptr dptr = 0; size_t sz = 0;
        if (cuModuleGetGlobal(&dptr, &sz, mod, s.name.c_str())
                != CUDA_SUCCESS) continue;
        uint64_t addr = (uint64_t)dptr;
        uint64_t end  = addr + (sz ? sz : s.elf_size);
        if (addr < min_addr) min_addr = addr;
        if (end  > max_end ) max_end  = end;
        ++resolved;
    }
    r.resolved_syms = resolved;
    if (!resolved) {
        printf("  [warn] cuModuleGetGlobal could not resolve any symbol in %s\n",
               sec_name);
        return r;
    }
    uint64_t span = max_end - min_addr;
    uint64_t pow2 = next_pow2_ceil(span);
    if (pow2 < 4) pow2 = 4;     // mask 至少 4B 对齐才有意义
    r.min_addr   = min_addr;
    r.span_total = span;
    r.pow2_size  = pow2;
    r.valid      = true;
    return r;
}

// ----------------------------------------------------------------------------
// (v7 NEW) resolve_constants_for_seg:
//   专门给 seg[3] 用. 探查 .nv.constant3 / .nv.constant4 两个 section,
//   按下面策略决定 seg[3] 指向哪里:
//     A) 两者都解到符号:
//        计算合并区间 [min(c3.min,c4.min), max(c3.end,c4.end)].
//        gap = merged_span - (c3.span + c4.span)
//        如果 gap <= 4096 (一个 page) → "挨着" → 合并:
//            base = min(c3.min, c4.min)        ← 必须取小的, 不然覆盖不到另一个
//            pow2 = next_pow2(merged_span)
//        如果 gap > 4096 → 不挨着 → 只用 .nv.constant3 (user 指定优先).
//     B) 只有 c3 解到 → 用 c3.
//     C) 只有 c4 解到 → 用 c4.
//     D) 都没解到 → invalid, 让上层报错退出.
// ----------------------------------------------------------------------------
static ResolvedSeg resolve_constants_for_seg(const uint8_t* buf, size_t buf_len, CUmodule mod) {
    printf("  -- seg[3] probe .nv.constant3 / .nv.constant4 --\n");
    ResolvedSeg c3 = resolve_object_section_for_seg(buf, buf_len, mod, ".nv.constant3");
    ResolvedSeg c4 = resolve_object_section_for_seg(buf, buf_len, mod, ".nv.constant4");

    printf("    .nv.constant3: %s",
           c3.valid ? "RESOLVED" : "UNRESOLVED");
    if (c3.valid) {
        printf(" min=0x%016llx end=0x%016llx span=0x%llx (%zu/%zu syms)",
               (unsigned long long)c3.min_addr,
               (unsigned long long)(c3.min_addr + c3.span_total),
               (unsigned long long)c3.span_total,
               c3.resolved_syms, c3.total_syms);
    }
    printf("\n");
    printf("    .nv.constant4: %s",
           c4.valid ? "RESOLVED" : "UNRESOLVED");
    if (c4.valid) {
        printf(" min=0x%016llx end=0x%016llx span=0x%llx (%zu/%zu syms)",
               (unsigned long long)c4.min_addr,
               (unsigned long long)(c4.min_addr + c4.span_total),
               (unsigned long long)c4.span_total,
               c4.resolved_syms, c4.total_syms);
    }
    printf("\n");

    // case A: 两者都解到
    if (c3.valid && c4.valid) {
        uint64_t c3_end = c3.min_addr + c3.span_total;
        uint64_t c4_end = c4.min_addr + c4.span_total;
        uint64_t merged_min = (c3.min_addr < c4.min_addr) ? c3.min_addr : c4.min_addr;
        uint64_t merged_end = (c3_end       > c4_end      ) ? c3_end       : c4_end;
        uint64_t merged_span = merged_end - merged_min;
        uint64_t individual  = c3.span_total + c4.span_total;
        // gap 可能是负的 (重叠), uint 减法包装一下
        int64_t  gap = (int64_t)merged_span - (int64_t)individual;
        const int64_t ADJACENT_GAP = 4096;     // 4 KiB 阈值

        if (gap <= ADJACENT_GAP) {
            // 挨着, 合并
            uint64_t pow2 = next_pow2_ceil(merged_span);
            if (pow2 < 4) pow2 = 4;
            ResolvedSeg r{};
            r.valid         = true;
            r.label         = ".nv.constant3+4 (merged)";
            r.min_addr      = merged_min;
            r.span_total    = merged_span;
            r.pow2_size     = pow2;
            r.total_syms    = c3.total_syms    + c4.total_syms;
            r.resolved_syms = c3.resolved_syms + c4.resolved_syms;
            printf("    decision: MERGE c3+c4 (gap=%lld B, merged_span=0x%llx, "
                   "base=0x%016llx, pow2=0x%llx)\n",
                   (long long)gap,
                   (unsigned long long)merged_span,
                   (unsigned long long)merged_min,
                   (unsigned long long)pow2);
            if (merged_min != c3.min_addr) {
                printf("    note: .nv.constant4 is at lower address than "
                       ".nv.constant3, base set to c4.min to cover both\n");
            }
            return r;
        } else {
            printf("    decision: NOT adjacent (gap=%lld B > %lld B), "
                   "using .nv.constant3 only\n",
                   (long long)gap, (long long)ADJACENT_GAP);
            c3.label = ".nv.constant3 (c4 not adjacent)";
            return c3;
        }
    }

    // case B: 只有 c3
    if (c3.valid) {
        printf("    decision: only .nv.constant3 resolved, using it\n");
        c3.label = ".nv.constant3 (c4 unresolved)";
        return c3;
    }

    // case C: 只有 c4
    if (c4.valid) {
        printf("    decision: only .nv.constant4 resolved, using it\n");
        c4.label = ".nv.constant4 (c3 unresolved)";
        return c4;
    }

    // case D: 都没解到
    printf("    decision: NEITHER c3 nor c4 has resolvable symbols\n");
    ResolvedSeg none{};
    none.label = ".nv.constant3/4 (both unresolved)";
    return none;
}
// ============================================================================

// ── 完整性校验入口 (整合用): main 和 check module 都由调用方传入 ──
//   两个 module 都已 cuModuleLoad 好, 本函数不 load / 不 unload 任何一个,
//   所有权全部归调用方. 用于让 integrate_main 先 load 主 cubin、后 load cukex,
//   复现 "先主后 check" 的加载顺序, 同时各 cubin 全程只加载一次.
//
// main_buf/len   : 主 cubin 内存字节 (含 checksum_kernel / copy_gpu_mem)
// kernel_name    : checksum kernel 名
// check_buf/len  : 被校验的 cubin 内存字节 (cukex_kernel)
// main_mod       : 主 cubin 已加载好的 module
// check_mod      : check cubin 已加载好的 module
// gridSize/blockSize : <=0 时自动选
// warmup_iters   : GPU warm-up 空跑次数 (整合链路一般 0)
// out            : 三样产出
// 返回 0 成功; 非 0 失败.
// 前置: 调用方已 cuInit + 建好 CUcontext; 两 module 已加载好.
int run_integrity_checksum_with_modules(const uint8_t* main_buf, size_t main_len,
                                        const char* kernel_name,
                                        const uint8_t* check_buf, size_t check_len,
                                        CUmodule main_mod,
                                        CUmodule check_mod,
                                        int gridSize, int blockSize,
                                        int warmup_iters,
                                        IntegrityResult* out)
{
    if (!out) return 1;
    *out = IntegrityResult{};

    if (!main_buf || !check_buf || main_len == 0 || check_len == 0) {
        printf("[integrity][err] null/empty cubin buffer\n");
        return 1;
    }

    // ---- 主 cubin module: 外部传入借用, 不 load / 不 unload ----
    CUmodule mod = main_mod;

    CUfunction kfunc = nullptr;
    CUDA_DRV_CHECK(cuModuleGetFunction(&kfunc, mod, kernel_name));

    // init_kernel: 设置 checksum_func, 可选.
    CUfunction init_kernel = nullptr;
    if (cuModuleGetFunction(&init_kernel, mod, "init_kernel") == CUDA_SUCCESS) {
        void* init_args[] = {};
        CUDA_DRV_CHECK(cuLaunchKernel(init_kernel, 1,1,1, 1,1,1,
                                      0, nullptr, init_args, 0));
        CUDA_DRV_CHECK(cuCtxSynchronize());
    }

    // ---- dumper (copy_gpu_mem): CPU 参考要用它把各 seg dump 回 host ----
    CUfunction dumper_func = nullptr;
    if (cuModuleGetFunction(&dumper_func, mod, "copy_gpu_mem") != CUDA_SUCCESS) {
        printf("[integrity][err] main cubin has no copy_gpu_mem "
               "(needed for CPU reference dump)\n");
        return 1;
    }

    // ---- 解析 4 段 (与原 --cp1 一致) ----
    ResolvedSeg check_segs[NUM_SEGMENTS];
    static const char* CP1_SEG_LABELS[NUM_SEGMENTS] = {
        "main   .text.*",
        "check  .text.*",
        "check  .nv.global.init",
        "check  .nv.const{3,4}",
    };
    check_segs[0] = resolve_text_for_seg(main_buf, main_len, mod);
    check_segs[1] = resolve_text_for_seg(check_buf, check_len, check_mod);
    check_segs[2] = resolve_object_section_for_seg(check_buf, check_len, check_mod,
                                                   ".nv.global.init");
    check_segs[3] = resolve_constants_for_seg(check_buf, check_len, check_mod);

    printf("[integrity] cp1 seg resolve:\n");
    for (int s = 0; s < (int)NUM_SEGMENTS; s++) {
        auto& r = check_segs[s];
        const char* lbl = !r.label.empty() ? r.label.c_str() : CP1_SEG_LABELS[s];
        printf("  seg[%d] %-26s: ", s, lbl);
        if (r.valid) {
            printf("min=0x%016llx span=0x%llx pow2=0x%llx (%zu/%zu syms)\n",
                   (unsigned long long)r.min_addr,
                   (unsigned long long)r.span_total,
                   (unsigned long long)r.pow2_size,
                   r.resolved_syms, r.total_syms);
        } else {
            printf("UNRESOLVED (%zu/%zu syms)\n", r.resolved_syms, r.total_syms);
        }
    }
    for (int s = 0; s < (int)NUM_SEGMENTS; s++) {
        if (!check_segs[s].valid) {
            printf("[integrity][err] seg[%d] failed to resolve\n", s);
            goto fail;
        }
        if (check_segs[s].pow2_size > 0xFFFFFFFFull) {
            printf("[integrity][err] seg[%d] pow2=0x%llx > 4GB\n",
                   s, (unsigned long long)check_segs[s].pow2_size);
            goto fail;
        }
    }

    {
        // ---- 准备 State (固定种子 0xDEADBEEF) ----
        State state;
        {
            std::mt19937 prng2(0xDEADBEEFu);
            state.c = prng2();
            for (int i = 0; i < (int)STATE_SIZE; i++) state.d[i] = prng2();
        }
        for (int s = 0; s < (int)NUM_SEGMENTS; s++) {
            uint64_t base = check_segs[s].min_addr;
            state.mem_lo[s]   = (uint32_t)(base & 0xFFFFFFFFull);
            state.mem_hi[s]   = (uint32_t)(base >> 32);
            state.mem_mask[s] = (uint32_t)((check_segs[s].pow2_size - 1) & ~3u);
        }

        CUdeviceptr dev_state = 0, clocks_buf = 0;
        CUDA_DRV_CHECK(cuMemAlloc(&dev_state, sizeof(State)));
        CUDA_DRV_CHECK(cuMemcpyHtoD(dev_state, &state, sizeof(State)));
        CUDA_DRV_CHECK(cuMemAlloc(&clocks_buf, sizeof(uint64_t)));

        if (gridSize <= 0 || blockSize <= 0) {
            CUDA_DRV_CHECK(cuOccupancyMaxPotentialBlockSize(
                &gridSize, &blockSize, kfunc, nullptr, 0, 0));
        }

        CUdeviceptr seg[NUM_SEGMENTS];
        for (int s = 0; s < (int)NUM_SEGMENTS; s++)
            seg[s] = (CUdeviceptr)check_segs[s].min_addr;

        bool copy_memory = false;
        void* args[] = {
            (void*)&dev_state,
            (void*)&seg[0],
            (void*)&copy_memory,
            (void*)&clocks_buf,
        };

        // sync_bar / global_reduce_tmp 复原 (与原 main 一致)
        CUdeviceptr sync_bar_ptr = 0; size_t sync_bar_size = 0;
        if (cuModuleGetGlobal(&sync_bar_ptr, &sync_bar_size, mod, "sync_bar")
                == CUDA_SUCCESS) {
            CUDA_DRV_CHECK(cuMemsetD8(sync_bar_ptr, 0, sync_bar_size));
        }
        CUdeviceptr grt_ptr = 0; size_t grt_size = 0;
        cuModuleGetGlobal(&grt_ptr, &grt_size, mod, "global_reduce_tmp");

        auto reset_run_state = [&]() {
            CUDA_DRV_CHECK(cuMemcpyHtoD(dev_state, &state, sizeof(State)));
            if (sync_bar_size > 0)
                CUDA_DRV_CHECK(cuMemsetD8(sync_bar_ptr, 0, sync_bar_size));
            if (grt_size > 0)
                CUDA_DRV_CHECK(cuMemsetD8(grt_ptr, 0, grt_size));
        };

        // ---- warm-up (可选) ----
        if (warmup_iters > 0) {
            for (int w = 0; w < warmup_iters; w++) {
                reset_run_state();
                CUDA_DRV_CHECK(cuLaunchKernel(kfunc, gridSize,1,1, blockSize,1,1,
                                              0, nullptr, args, 0));
                CUDA_DRV_CHECK(cuCtxSynchronize());
            }
            reset_run_state();
        }

        // ---- CPU 参考: launch 前 dump 4 段到 host mirror ----
        //   cp1 模式 4 段都是别 module 的独立显存, 与主 cubin sync_bar 不重叠,
        //   原 v6 sync_bar patch 不触发, 这里省略.
        std::vector<std::vector<uint8_t>> host_mirrors(NUM_SEGMENTS);
        CpuMirror mirror{};
        for (int s = 0; s < (int)NUM_SEGMENTS; s++) {
            uint64_t sz = (uint64_t)state.mem_mask[s] + 4ULL;
            host_mirrors[s].resize(sz);
        }
        {
            size_t max_sz = 0;
            for (int s = 0; s < (int)NUM_SEGMENTS; s++)
                if (host_mirrors[s].size() > max_sz) max_sz = host_mirrors[s].size();
            CUdeviceptr staging = 0;
            CUDA_DRV_CHECK(cuMemAlloc(&staging, max_sz));
            for (int s = 0; s < (int)NUM_SEGMENTS; s++) {
                uint64_t src_addr = (uint64_t)seg[s];
                uint64_t dst_addr = (uint64_t)staging;
                uint64_t sz       = host_mirrors[s].size();
                void* dargs[] = { (void*)&src_addr, (void*)&dst_addr, (void*)&sz };
                CUDA_DRV_CHECK(cuLaunchKernel(dumper_func, 64,1,1, 256,1,1,
                                              0, nullptr, dargs, 0));
                CUDA_DRV_CHECK(cuCtxSynchronize());
                CUDA_DRV_CHECK(cuMemcpyDtoH(host_mirrors[s].data(), staging, sz));
            }
            cuMemFree(staging);
            for (int s = 0; s < (int)NUM_SEGMENTS; s++) {
                mirror.mem_lo  [s] = state.mem_lo  [s];
                mirror.mem_hi  [s] = state.mem_hi  [s];
                mirror.mem_mask[s] = state.mem_mask[s];
                mirror.host_buf[s] = host_mirrors[s].data();
            }
        }

        // ---- GPU launch (计时段: 预留度量点) ----
        Time t1 = timer::now();
        CUDA_DRV_CHECK(cuLaunchKernel(kfunc, gridSize,1,1, blockSize,1,1,
                                      0, nullptr, args, 0));
        CUDA_DRV_CHECK(cuCtxSynchronize());
        Time t2 = timer::now();
        out->gpu_seconds = seconds(t2 - t1);

        // ---- 取 GPU checksum: dev_state.c → 独立 4 字节显存 (DtoD, host 不读) ----
        //   State 第一个字段是 c (uint32_t), dev_state 前 4 字节即 c.
        CUdeviceptr gpu_cs = 0;
        CUDA_DRV_CHECK(cuMemAlloc(&gpu_cs, sizeof(uint32_t)));
        CUDA_DRV_CHECK(cuMemcpyDtoD(gpu_cs, dev_state, sizeof(uint32_t)));
        out->gpu_checksum_d = gpu_cs;

        // ---- CPU 参考 checksum (不与 GPU 比对) ----
        State state_cpu = state;
        checksum_kernel_reference(&state_cpu, &mirror,
                                  (uint32_t)gridSize, (uint32_t)blockSize,
                                  /*copied_memory=*/false);
        out->cpu_checksum = state_cpu.c;

        // ---- 清理 (gpu_checksum_d 不释放, 交给调用方) ----
        cuMemFree(dev_state);
        cuMemFree(clocks_buf);
        out->valid = true;
    }

    // main_mod / check_mod 均为外部借用, 本函数不 unload.
    return 0;

fail:
    // 同上, 失败路径也不 unload 借用的 module.
    return 1;
}
// ============================================================================