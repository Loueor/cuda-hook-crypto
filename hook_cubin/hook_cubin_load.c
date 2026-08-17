// =============================================================================
// hook_cubin_load.c — Phase 5
//
// 拦截 4 个 cubin/library 加载入口, 加密 .text, pending 入表, 改写后传给真 driver.
//
// 加密策略:
//   - 一个 .text 段被 reloc 切成 N+1 个"连续明文段" (N = reloc 数)
//   - 每段独立 AES-128-GCM, 用 hook_derive_nonce() 派生独立 nonce
//   - 加密后 reloc 区间保持明文 (让 driver 完成 relocation 处理)
//   - 段元数据 (offset/length/nonce/tag) 存进 kernel_meta_t::segs[]
//
// 副本所有权:
//   - 副本 buffer 在调真 cuModuleLoadData 之后立即 free (driver 已经把内容
//     吸收到 GPU module 里, 不需要保留)
//   - 但 metas[] 里的 kernel_meta_t* 不能 free, 所有权移交给 pending_table.
//     Phase 6 的 cuModuleGetFunction hook 会从 pending 找到它并用于解密.
// =============================================================================

#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dladdr / Dl_info: 反查 fatbin 指针属于哪个 .so */
#endif
#include "hook_common.h"
#include "hook_uva.h"
#include "hook_dispatch.h"
#include "hook_cubin_parser.h"
#include "hook_cubin_meta.h"
#include "hook_cubin_load.h"
#include "hook_cubin_launch.h"   // Phase 6: pre_resolve_module API
#include "hook_dbg.h"
#include "hook_fatbin_decompress.h"   // ★ Path C: 压缩 fatbin → 裸 cubin
#include "hook_cubin_jit.h"           // ★ PTX-only fatbin → cuLink JIT → cubin
#include "hook_cubin_patch.h"         // ★ CPU 侧定点改写 SASS 指令 (不加密)
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <unistd.h>

#define LOG_MODULE      "LOAD"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN


// ─────────────────────────────────────────────────────────────────
// 真函数指针 (从 libcuda 拿到)
// ─────────────────────────────────────────────────────────────────
typedef CUresult (*cuModuleLoadData_func)      (CUmodule*, const void*);
typedef CUresult (*cuModuleLoadDataEx_func)    (CUmodule*, const void*,
                                                 unsigned int, void*, void**);
typedef CUresult (*cuModuleLoad_func)          (CUmodule*, const char*);
typedef CUresult (*cuLibraryLoadData_func)     (CUlibrary*, const void*,
                                                 void*, void**, unsigned int,
                                                 void*, void**, unsigned int);
typedef CUresult (*cuLibraryLoadFromFile_func) (CUlibrary*, const char*,
                                                 void*, void**, unsigned int,
                                                 void*, void**, unsigned int);

typedef CUresult (*cuLibraryGetModule_func)    (void** /*CUmodule**/, void* /*CUlibrary*/);

static cuModuleLoadData_func        real_cuModuleLoadData        = NULL;
static cuModuleLoadDataEx_func      real_cuModuleLoadDataEx      = NULL;
static cuModuleLoad_func            real_cuModuleLoad            = NULL;
static cuLibraryLoadData_func       real_cuLibraryLoadData       = NULL;
static cuLibraryLoadFromFile_func   real_cuLibraryLoadFromFile   = NULL;
static cuLibraryGetModule_func      real_cuLibraryGetModule      = NULL;

// hook_kernels.cu 导出的 AES key (16 字节)
extern const uint8_t* hook_get_key(void);

// hook_kernels.cu 的 CUKEX 原语触发点: 在 GPU 上跑 integrity + 派生 key, 填充
//   g_cukex_host_key (hook_get_key 返回它)。幂等 (内部 if(g_initialized)return),
//   无条件调只跑一次。
//   ★ 必须在 cubin 加密用 hook_get_key() 之前调 —— 否则首次 cuModuleLoadData
//     发生在原语之前时, g_cukex_host_key 还是全 0, 会用空 key 加密 cubin .text,
//     之后用真 key 解密 → TAG MISMATCH / 非法指令。copy 链路 (hook_copy.c) 一直
//     是这么做的 (加密前先 hook_cuda_init), cubin load 链路之前漏了这步。
extern void hook_cuda_init(void);


// 注: g_in_hook 是 hook_common.h 里声明的全局 thread-local, 跨模块共享.
// 不能在这里 static __thread 重复定义.


// nonce 前缀 (8 字节). 后 4 字节由 hook_derive_nonce 全局原子计数器派生
static const uint8_t SASS_NONCE_PREFIX[8] = {
    'S', 'A', 'S', 'S', 'N', 'O', 'N', 'C'
};


// ─────────────────────────────────────────────────────────────────
// 加密 helper: 把 .text 切成 (reloc, plain, reloc, plain, ...) 序列,
// 对所有 plain 段独立 GCM 加密, 写入 out_segs[].
// 返回写入段数.
//
// 注: text_ptr 必须指向可写副本 (因为 in-place 加密).
//     v2 wrapper 路径里 driver 给的是 const 数据, 这种情况我们不创建副本,
//     直接 passthrough (encrypt_fatbin_image 上层处理).
// ─────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────
// 反插桩 (de-instrument) — 见 hook_cubin_meta.h 的方案说明.
//
// 对一段【已加密】的密文逐 16B 块扫描, 把会触发 driver 插桩的块做可逆变形:
//   触发条件 byte[0]==0x92 && (byte[1]&0x0f)==0x09 && (byte[9]&0x70)==0x30
//   变形     bit6 清 0 (byte[9] &= ~0x40), 即 (bit4,5,6) 110→010, 不再触发.
// 记下被变形块在【本段内】的字节偏移到 s->patched_blocks (按需 malloc).
//
// 前提: 调用前 tag 必须已算完 (变形会改密文, 但 tag 是在变形前的真密文上算的;
//   解密端 GHASH 前会照偏移还原回真密文, tag 才一致). 段 offset/length 16 对齐
//   (reloc 切段保证), 故块偏移 = 0,16,32,...
//
// 返回 0 成功 (s->patched_blocks / s->num_patched 已填, 或都为 NULL/0);
//      -1 失败 (超限 / malloc 失败) → 调用方回退 passthrough.
//   失败时本函数不残留分配 (要么没 malloc, 要么 free 后置 NULL).
// ─────────────────────────────────────────────────────────────────
static int deinstrument_segment(uint8_t* seg_ptr, uint32_t seg_len,
                                crypto_segment_t* s)
{
    s->patched_blocks = NULL;
    s->num_patched    = 0;
    if (!seg_ptr || seg_len < SASS_INSN_SIZE) return 0;

    // 先用栈上临时数组收集 (避免边扫边 malloc); 超过上限即判失败.
    uint32_t tmp[MAX_PATCHED_BLOCKS_PER_SEG];
    uint32_t n = 0;

    for (uint32_t off = 0; off + SASS_INSN_SIZE <= seg_len; off += SASS_INSN_SIZE) {
        uint8_t* blk = seg_ptr + off;
        if (blk[0] == 0x92 &&
            (blk[1] & 0x0f) == 0x09 &&
            (blk[9] & 0x70) == 0x30) {
            if (n >= MAX_PATCHED_BLOCKS_PER_SEG) {
                LOG_E("deinstrument: seg len=%u has > %d trigger blocks "
                      "(over limit) — caller should passthrough this kernel",
                      seg_len, MAX_PATCHED_BLOCKS_PER_SEG);
                return -1;
            }
            tmp[n++] = off;
             LOG_I("deinstrument HIT: seg_off=0x%x  byte9: 0x%02x -> 0x%02x",
                  off, blk[9], (uint8_t)(blk[9] & ~0x40));
            blk[9] |= 0x40;   // bit6 置 1: 0x30→0x70, 不再触发
        }
    }

    if (n == 0) return 0;   // 没有触发块: 保持 NULL/0, 零分配

    uint32_t* arr = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
    if (!arr) {
        LOG_E("deinstrument: malloc(%zu) for %u offsets failed — passthrough",
              (size_t)n * sizeof(uint32_t), n);
        return -1;
    }
    memcpy(arr, tmp, (size_t)n * sizeof(uint32_t));
    s->patched_blocks = arr;
    s->num_patched    = n;
    LOG_I("deinstrument: seg len=%u patched %u block(s)", seg_len, n);
    return 0;
}



// 释放一个 meta 的段相关动态内存 (load 路径丢弃 meta 时用):
//   1) 每段按需 malloc 的 patched_blocks (反插桩偏移表, NULL 安全)
//   2) ★ segs 动态数组本身
// 顺序: 先逐段 free patched_blocks, 再 free(segs)。与 hook_cubin_meta_destroy
// 里的释放等价。凡是要 free(meta) 结构体的地方, 都必须先调它, 否则泄漏。
static void free_meta_segs(kernel_meta_t* m)
{
    if (!m) return;
    for (uint32_t si = 0; si < m->num_segs; ++si) {
        free(m->segs[si].patched_blocks);
        m->segs[si].patched_blocks = NULL;
        m->segs[si].num_patched = 0;
    }
    free(m->segs);          // ★ 动态 segs 数组本身
    m->segs = NULL;
    m->segs_cap = 0;
    m->num_segs = 0;
}


static int encrypt_text_with_skips(uint8_t* text_ptr,
                                    uint32_t text_size,
                                    const uint32_t* reloc_offs,
                                    const uint32_t* reloc_lens,
                                    uint32_t num_relocs,
                                    crypto_segment_t* out_segs,
                                    uint32_t out_segs_cap)
{
    if (!text_ptr || text_size == 0 || !out_segs) return 0;

    const uint8_t* key = hook_get_key();
    uint32_t cursor  = 0;
    uint32_t seg_idx = 0;
    uint32_t total_bytes_encrypted = 0;

    LOG_D("encrypt_text: text_size=%u num_relocs=%u", text_size, num_relocs);

    // 失败回退时, 清理本次已 emit 段 (0..seg_idx-1) 按需 malloc 的 patched_blocks,
    // 防止 return -1 后调用方 free(m) 漏掉它们 → 泄漏. (谁分配谁清理)
    #define CLEANUP_PATCHED() do { \
        for (uint32_t _c = 0; _c < seg_idx; ++_c) { \
            free(out_segs[_c].patched_blocks); \
            out_segs[_c].patched_blocks = NULL; \
            out_segs[_c].num_patched = 0; \
        } \
    } while (0)

    // 一个 helper: 给 [start, end) 这段明文加密成一个 segment
    #define EMIT_SEG(start, end) do { \
        if ((end) > (start) && seg_idx < out_segs_cap) { \
            crypto_segment_t* s = &out_segs[seg_idx]; \
            s->offset = (start); \
            s->length = (end) - (start); \
            hook_derive_nonce(s->nonce, SASS_NONCE_PREFIX); \
            bool ok = hook_cpu_aes_gcm_encrypt(text_ptr + (start), s->length, \
                                                 key, s->nonce, s->tag); \
            if (!ok) { \
                LOG_E("encrypt_text: GCM encrypt FAILED at seg[%u] off=0x%x len=%u", \
                      seg_idx, s->offset, s->length); \
                CLEANUP_PATCHED(); \
                return -1; \
            } \
            /* 反插桩: tag 已算完, 现在对密文做可逆变形 + 记偏移. */ \
            if (deinstrument_segment(text_ptr + (start), s->length, s) != 0) { \
                CLEANUP_PATCHED(); \
                return -1; \
            } \
            LOG_D("  seg[%u] off=0x%x len=%u  (encrypted)", \
                  seg_idx, s->offset, s->length); \
            total_bytes_encrypted += s->length; \
            seg_idx++; \
        } \
    } while (0)

    // 遍历 reloc 区间, 中间夹的明文段每段独立加密
    for (uint32_t i = 0; i < num_relocs; ++i) {
        uint32_t reloc_start = reloc_offs[i];
        uint32_t reloc_end   = reloc_offs[i] + reloc_lens[i];

        // 明文段: [cursor, reloc_start)
        if (reloc_start > cursor) {
            EMIT_SEG(cursor, reloc_start);
        }
        cursor = reloc_end;
    }
    // 尾巴明文段: [cursor, text_size)
    if (cursor < text_size) {
        EMIT_SEG(cursor, text_size);
    }

    #undef EMIT_SEG
    #undef CLEANUP_PATCHED

    __atomic_fetch_add(&g_hook_stats.cubin_bytes_encrypted,
                       total_bytes_encrypted, __ATOMIC_RELAXED);

    LOG_D("encrypt_text done: %u segs, %u bytes encrypted",
          seg_idx, total_bytes_encrypted);
    return (int)seg_idx;
}


// ─────────────────────────────────────────────────────────────────
// V2 wrapper layout — driver 在 .rodata 里定义, 我们逆向出来的.
// 必须跟 NVIDIA 的 __fatBinC_Wrapper_t 一致, 改了 magic/version 字段顺序
// driver 会拒收.
// ─────────────────────────────────────────────────────────────────
#define FATBINWRAP_MAGIC   0x466243b1u

typedef struct {
    uint32_t magic;       // 0x466243b1
    uint32_t version;     // 1
    void*    data;        // → 真 fatbin 字节
    void*    filename;    // 通常 NULL
} fatbinwrap_t;


// ─────────────────────────────────────────────────────────────────
// 把整个 fatbin/cubin buffer 加密一遍:
//   1) compute size + unwrap (区分 raw cubin / V2 wrapper)
//   2) parse → 拿到 parsed[]
//   3) 创建可写副本 (raw 和 wrapper 都做)
//   4) 对每个 kernel 的 .text 加密
//   5) 为每个 kernel 建 kernel_meta_t* 填到 metas[]
//   6) callee 指针解析
//   7) wrapper case: 额外造一个 fake wrapper 指向加密副本
//      (这样 driver 看到的还是 wrapper, 走 wrapper 代码路径, 但里面是我们的内容)
//
// out_copy_size 表加密副本本身大小 (用于诊断).
// out_wrapper_for_driver 是要传给 real_cuModuleLoadData 的指针 — wrapper case
//   下是 fake_wrapper, raw case 下就是 copy buffer.
// 返回值是 copy buffer (用于 caller 释放), wrapper case 下 fake_wrapper 内嵌一起 free.
//
// Caller free 顺序:
//   if (wrapper_for_driver != copy_buffer) free(wrapper_for_driver);  // fake_wrapper
//   if (copy_buffer) free(copy_buffer);                                // 加密副本
// ─────────────────────────────────────────────────────────────────
typedef struct {
    parsed_kernel_t*  parsed;          // calloc 出来, caller free
    kernel_meta_t**   metas;           // calloc 出来, caller free 数组; 元素不 free
    int               n;
} load_parse_result_t;

// ─────────────────────────────────────────────────────────────────
// DEBUG: 把匹配 HOOK_DUMP_KERNEL_MATCH 的【明文】fatbin dump 到文件,
//        供离线 cuobjdump / nvdisasm 分析 reloc 和 SASS.
//   ★ 必须传加密前的 real_fatbin, 否则 .text 是密文, 反汇编不出来.
//   gate: HOOK_DUMP_KERNEL_MATCH(精确全名) + HOOK_DUMP_DIR(目录)
// ─────────────────────────────────────────────────────────────────
static void hook_dump_plaintext_if_match(const void* real_fatbin,
                                          size_t buf_size,
                                          const parsed_kernel_t* parsed,
                                          int n)
{
    const char* want = getenv("HOOK_DUMP_KERNEL_MATCH");
    const char* dir  = getenv("HOOK_DUMP_DIR");
    if (!want || !want[0] || !dir || !dir[0] || !real_fatbin || buf_size == 0)
        return;
    static int announced = 0;
    if (!announced) {
        announced = 1;
        LOG_I("plaintext fatbin dump ON: match='%s' dir='%s' "
              "(每个含匹配 kernel 的 fatbin 写一份明文到该目录)", want, dir);
    }
    for (int i = 0; i < n; ++i) {
        if (!parsed[i].name[0] || strcmp(parsed[i].name, want) != 0) continue;

        char path[1400];
        int pre = snprintf(path, sizeof(path), "%s/", dir);
        snprintf(path + pre, sizeof(path) - (size_t)pre,
                 "dump_pid%d_%.120s.fatbin", (int)getpid(), parsed[i].name);
        for (char* p = path + pre; *p; ++p)        // 文件名安全化
            if (*p == '/' || *p == ' ') *p = '_';

        FILE* f = fopen(path, "wb");
        if (f) {
            size_t wr = fwrite(real_fatbin, 1, buf_size, f);
            fclose(f);
            LOG_E("DUMP matched '%s' -> %s (%zu/%zu B, PLAINTEXT)",
                  parsed[i].name, path, wr, buf_size);
        } else {
            LOG_E("DUMP fopen failed: %s", path);
        }
        return;   // 一个 fatbin dump 一次就够
    }
}

// ─────────────────────────────────────────────────────────────────
// 来源定位: fatbin/cubin 指针通常落在某个已加载 .so 的数据段 (嵌入的 .nv_fatbin)
//   里, 用 dladdr 反查它属于哪个动态库 —— 这就是该 kernel 的来源文件。
//   返回 .so 路径 (dli_fname); 查不到 (如堆上 buffer / 从文件读入) 返回占位串。
//   out_sym 非空时写入最近符号名 (常是 __fatbinwrap_* 之类) 或 NULL。
// ─────────────────────────────────────────────────────────────────
static const char* hook_origin_so(const void* p, const char** out_sym)
{
    if (out_sym) *out_sym = NULL;
    Dl_info info;
    if (p && dladdr(p, &info) && info.dli_fname && info.dli_fname[0]) {
        if (out_sym) *out_sym = info.dli_sname;   // 可能为 NULL
        return info.dli_fname;
    }
    return "(not in a loaded .so)";
}

// ─────────────────────────────────────────────────────────────────
// HOOK_DIFF_RELOC: 诊断模式 — 完全不加密. 把"我们手里的明文 .text" 与
//   "driver 重定位后 GPU 上的 .text" 逐 16B 对比, 报告 driver 到底改了哪些
//   指令; 并交叉核对 parser 的 reloc 表, 标出 parser 漏掉的那些 (= 全覆盖
//   加密下 GCM tag mismatch 的根源). 只读, 不写回. kernel 仍以明文正常运行.
//   用法: HOOK_ENCRYPT_CUBIN=1 + HOOK_DIFF_RELOC=1 (不要用 HOOK_PASSTHROUGH,
//   那会在最外层直接 return real_, 连 parse/meta/gpu_addr 都拿不到).
// ─────────────────────────────────────────────────────────────────
// HOOK_DIFF_LOAD_NOENCRYPT (旧名 HOOK_DIFF_RELOC): 不加密, 在 LOAD 后比明文.
static int g_diff_load_noencrypt = -1;   // -1=未初始化, 0=关, 1=开
static int hook_diff_load_noencrypt_enabled(void)
{
    if (g_diff_load_noencrypt < 0) {
        const char* e = getenv("HOOK_DIFF_LOAD_NOENCRYPT");
        if (!e || !e[0]) e = getenv("HOOK_DIFF_RELOC");   // 向后兼容旧名
        g_diff_load_noencrypt = (e && e[0] && e[0] != '0') ? 1 : 0;
        LOG_I("HOOK_DIFF_LOAD_NOENCRYPT = %d (%s)", g_diff_load_noencrypt,
              g_diff_load_noencrypt
                ? "ON: NO encrypt; diff plaintext vs GPU .text AFTER LOAD (read-only)"
                : "OFF");
    }
    return g_diff_load_noencrypt;
}

// HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT: 不加密, 在 LAUNCH 前比明文.
//   跟上面同为不加密诊断, 区别只在比对时机 (launch 前 vs load 后).
//   实现的 save/diff 在 hook_dbg.c; 这里只需要知道开没开 (不重复 LOG,
//   规范 LOG 由 hook_dbg.c 的 pt_enabled() 负责).
static int g_diff_before_launch = -1;
static int hook_diff_before_launch_enabled(void)
{
    if (g_diff_before_launch < 0) {
        const char* e = getenv("HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT");
        g_diff_before_launch = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return g_diff_before_launch;
}

// 两种不加密诊断模式的并集: 决定走"不加密明文路径" (parse/meta/gpu_addr 照常,
//   但不加密, 不解密). load/launch 钩子里所有"是否走诊断不加密路径"的判断用这个.
static int hook_noencrypt_enabled(void)
{
    return hook_diff_load_noencrypt_enabled()
        || hook_diff_before_launch_enabled()
        || hook_cubin_patch_enabled();      // ★ patch 模式也走不加密路径
}

static void* encrypt_fatbin_image(const void* fatbin,
                                   unsigned int jit_n_opts, void* jit_opts,
                                   void** jit_opt_vals,
                                   size_t* out_copy_size,
                                   void** out_wrapper_for_driver,
                                   load_parse_result_t* out_res,
                                   int* out_jitted)
{
    if (out_res) {
        out_res->parsed = NULL;
        out_res->metas  = NULL;
        out_res->n      = 0;
    }
    if (out_copy_size) *out_copy_size = 0;
    if (out_wrapper_for_driver) *out_wrapper_for_driver = NULL;
    if (out_jitted) *out_jitted = 0;

    // ★ CUKEX: 加密用 hook_get_key() 之前, 先确保原语已跑、key 已派生。
    //   幂等 (只第一次真跑, 之后零开销)。此刻已在 cuModuleLoadData hook 内、
    //   g_in_hook=1, 原语内部嵌套的 cuModuleLoadData / <<<launch>>> 会因 g_in_hook
    //   被 passthrough (不再加密、不再递归), 防重入设计正确处理。原语自管 context
    //   (切 primary、跑完恢复), 不影响这里后续的纯 CPU 加密。
    hook_cuda_init();

    // 1) unwrap + size
    const void* real_fatbin = NULL;
    size_t buf_size = hook_cubin_compute_buffer_size_ex(fatbin, &real_fatbin);
    int was_wrapped = (real_fatbin && real_fatbin != fatbin);

    if (buf_size == 0 || !real_fatbin) {
        LOG_D("encrypt_fatbin: unrecognized layout → passthrough");
        return NULL;
    }

    // 1.5) ★ Path C: 压缩 fatbin 处理.
    //   较新 CUDA toolkit 默认把 fatbin 里每个 cubin 用 LZ4 压缩 (entry flag 0x2000),
    //   parser 的 raw-ELF 扫描扫不到 → 之前误判 PTX-only 跳过. 这里按 target_sm 选最佳
    //   arch 的 entry; 若它是压缩的, 解压成一块裸 cubin ELF, 之后整条流程
    //   (parse/encrypt/meta/...) 都在这块明文 cubin 上跑, 最后把裸 cubin 直接交给 driver
    //   (cuModuleLoadData / cuLibraryLoadData 都收裸 cubin).
    //   drc==0: 选中的 entry 本就未压缩 → real_fatbin 不变, 走原有路径 (零回归).
    //   drc<0 : 解压失败 → 同样不变, 像以前一样 passthrough.
    void* decompressed = NULL;
    {
        void*  cub = NULL;
        size_t cub_sz = 0;
        int drc = hook_fatbin_decompress_select(real_fatbin, buf_size,
                                                 hook_cubin_get_target_sm(),
                                                 &cub, &cub_sz);
        if (drc == 1 && cub) {
            decompressed = cub;
            real_fatbin  = cub;      // 之后整条流程都在这块明文 cubin 上
            buf_size     = cub_sz;
            was_wrapped  = 0;        // 给 driver 裸 cubin, 不套 fatbin wrapper
        } else if (drc == 2 && cub) {
            // ★ 只有 PTX<=target: 抢在 driver 前面把 PTX 编成 sm cubin, 再当
            //   "解压结果" 走加密管线。JIT 选项透传给 cuLink (尊重 app 的编译配置)。
            //   JIT 失败 → real_fatbin 不变 (仍是压缩 PTX fatbin) → 下面 parse 找不到
            //   kernel → passthrough, 让 driver 自己 JIT (不崩, 只是这块没保护)。
            void*  jit_cubin = NULL;
            size_t jit_size  = 0;
            int jr = hook_cubin_jit_ptx_to_cubin((const char*)cub, cub_sz,
                                                 jit_n_opts, jit_opts, jit_opt_vals,
                                                 &jit_cubin, &jit_size);
            free(cub);   // PTX 文本用完即弃
            if (jr == 0 && jit_cubin) {
                decompressed = jit_cubin;
                real_fatbin  = jit_cubin;
                buf_size     = jit_size;
                was_wrapped  = 0;
                if (out_jitted) *out_jitted = 1;
                LOG_I("encrypt_fatbin: JIT'd PTX → %zu-byte cubin, entering encrypt path",
                      jit_size);
            } else {
                LOG_W("encrypt_fatbin: PTX JIT failed → passthrough (driver will JIT)");
            }
        }
    }

    // 2) parse
    parsed_kernel_t* parsed = (parsed_kernel_t*)calloc(MAX_KERNELS_PER_FATBIN,
                                                         sizeof(parsed_kernel_t));
    if (!parsed) {
        // fail-closed: 分配失败 → 整个 fatbin 无法加密保护。abort (不 passthrough)。
        LOG_E("encrypt_fatbin: parsed[] calloc FAILED — aborting (fail-closed)");
        fprintf(stderr, "[CUBIN-LOAD] FATAL: parsed[] calloc failed — aborting\n");
        fflush(stderr);
        abort();
    }
    int n = hook_cubin_parse_fatbin(real_fatbin, buf_size,
                                     parsed, MAX_KERNELS_PER_FATBIN);
    if (n <= 0) {
        LOG_D("encrypt_fatbin: 0 kernels matched target SM → passthrough");
        hook_cubin_parsed_array_free(parsed, MAX_KERNELS_PER_FATBIN);
        free(parsed);
        free(decompressed);
        return NULL;
    }
    // ★ DEBUG: dump 明文 fatbin(加密前)供离线分析
    hook_dump_plaintext_if_match(real_fatbin, buf_size, parsed, n);

    // ★ DUMP-FUNC: 抓 host 侧明文快照 (加载前) 作为 before/after 的 before.
    //   读 real_fatbin (加密前原始明文); 仅匹配 HOOK_DUMP_FUNC 的 kernel 才存.
    //   no-op 当 HOOK_DUMP_FUNC 未设. 注意: 仅当 encrypt_cubin=1 走到这里才有 before;
    //   想要 before/after 请用 encrypt_cubin=1 + encrypt_vllm_only=1 (目标 kernel 不被加密但仍被解析).
    //
    //   ★ PATCH 模式例外: 此模式下 before 要等于"改写后的字节", 所以这里【不】抓,
    //     改到下面 per-kernel 循环里、apply patch 之后从 copy 抓 (见那段注释).
    if (!hook_cubin_patch_enabled())
    for (int di = 0; di < n; ++di) {
        hook_cubin_dump_capture_host(parsed[di].name,
                                     (const uint8_t*)real_fatbin
                                         + parsed[di].text_offset_in_fatbin,
                                     parsed[di].text_size);
    }

    // 3) 可写副本 — raw 和 wrapper 都做.
    //   ★ Path C: 解压出的裸 cubin 本身就是私有可写 buffer, 直接当 copy 用,
    //   省一次 malloc+memcpy, 也免去额外释放跟踪 (所有权移交 copy, 由 caller free).
    void* copy;
    if (decompressed) {
        copy = decompressed;
        decompressed = NULL;            // 所有权转给 copy
    } else {
        copy = malloc(buf_size);
        if (!copy) {
            // fail-closed: 分配失败 → 整个 fatbin 无法加密。abort (不 passthrough)。
            LOG_E("encrypt_fatbin: copy malloc(%zu) FAILED — aborting (fail-closed)",
                  buf_size);
            fprintf(stderr, "[CUBIN-LOAD] FATAL: copy malloc failed — aborting\n");
            fflush(stderr);
            abort();
        }
        memcpy(copy, real_fatbin, buf_size);
    }

    // 4) + 5) 给每个 kernel 加密 + 建 meta
    kernel_meta_t** metas = (kernel_meta_t**)calloc(n, sizeof(kernel_meta_t*));
    if (!metas) {
        // fail-closed: 分配失败 → 整个 fatbin 无法加密。abort (不 passthrough)。
        LOG_E("encrypt_fatbin: metas[] calloc FAILED — aborting (fail-closed)");
        fprintf(stderr, "[CUBIN-LOAD] FATAL: metas[] calloc failed — aborting\n");
        fflush(stderr);
        abort();
    }

    int n_built = 0;
    int n_skipped_scope = 0;
    for (int i = 0; i < n; ++i) {
        // ★ Phase 7 scope filter: 默认只加密 vllm:: 命名空间下的 kernel.
        //   cutlass/cub 等开源 kernel 的 reloc/fixup 机制 parser 没完全覆盖,
        //   driver 装载时会改写部分字节 → GCM tag mismatch. 跳过它们: 让
        //   driver 看到原始明文, launch hook 在 func_table 找不到 meta 自然 passthrough.
        //   _ZN4vllm 覆盖 vllm::* 包括 vllm::awq:: 嵌套.
        // diff 诊断模式要看所有 kernel (含 cutlass), 不受 scope filter 限制
        if (!hook_noencrypt_enabled() &&
            g_hook_cfg.encrypt_vllm_only &&
            strncmp(parsed[i].name, "_ZN4vllm", 8) != 0) {
            LOG_D("encrypt_fatbin: scope-filter skip non-vllm kernel '%s'",
                  parsed[i].name);
            n_skipped_scope++;
            continue;
        }

        kernel_meta_t* m = (kernel_meta_t*)calloc(1, sizeof(kernel_meta_t));
        if (!m) {
            // fail-closed: 分配失败 → 这个 kernel 无法加密保护。abort (不跳过)。
            LOG_E("encrypt_fatbin: meta calloc FAILED at kernel '%s' — aborting "
                  "(fail-closed)", parsed[i].name);
            fprintf(stderr,
                    "[CUBIN-LOAD] FATAL: meta calloc failed for '%s' — aborting\n",
                    parsed[i].name);
            fflush(stderr);
            abort();
        }
        pthread_mutex_init(&m->lock, NULL);
        strncpy(m->name, parsed[i].name, sizeof(m->name) - 1);
        m->code_size  = parsed[i].text_size;
        m->decrypted  = 0;
        m->done_evt   = NULL;        // ★ 异步解密 event, 首次解密时懒创建
        m->evt_valid  = 0;
        m->func_handle = NULL;       // Phase 6 GetFunction hook 填
        m->gpu_addr    = NULL;
        m->num_callees = 0;          // 下面第二遍填

        uint8_t* text_ptr = (uint8_t*)copy + parsed[i].text_offset_in_fatbin;

        // ★ 不加密诊断路径 (DIFF_LOAD_NOENCRYPT 或 DIFF_BEFORE_LAUNCH_NOENCRYPT):
        //   copy 保持明文交给 driver, 不分段不加密. meta 仍正常注册, 让 pre_resolve
        //   抓到 gpu_addr 供 diff 读回 GPU.
        //   decrypted 标志按模式分:
        //   - DIFF_LOAD: load 时已比完, 标 decrypted=1 → launch (decrypted&&callees==0)
        //     快速放行, 绝不去"解密"明文 (否则搞坏它).
        //   - DIFF_BEFORE_LAUNCH: 必须 decrypted=0, 这样首次 launch 会进
        //     decrypt_one_meta_locked (seg 循环空转无害), 在那里 launch 前比明文.
        //     同时这里存一份明文快照供 launch 时比对.
        if (hook_noencrypt_enabled()) {
            m->num_segs = 0;            // 不分段不加密; diff 直接扫整段 .text

            // ★ PATCH 模式: 在 copy(可写副本)上对精确匹配本 kernel 的补丁改写.
            //   改写就地写 text_ptr, 之后这块明文交给 driver.
            //   越界拒绝 + 打印 old->new 都在 apply 内部处理.
            if (hook_cubin_patch_enabled()) {
                hook_cubin_patch_apply(parsed[i].name, text_ptr,
                                       parsed[i].text_size);
                // before 快照 = 改写后的字节 (从 copy 抓), 供 launch 时与
                //   GPU 读回的 after 对比 → 验证"改写后字节加载到 GPU 是否变样".
                hook_cubin_dump_capture_host(parsed[i].name, text_ptr,
                                             parsed[i].text_size);
            }

            if (hook_diff_before_launch_enabled()) {
                m->decrypted = 0;       // 让 launch 触发 decrypt_one_meta_locked → 比明文
                hook_dbg_save_plaintext(m, text_ptr, parsed[i].text_size);
            } else {
                m->decrypted = 1;       // DIFF_LOAD / PATCH: 阻止 launch 碰明文
            }
            metas[i] = m;
            n_built++;
            continue;
        }

        // ★ 动态分配 segs: 段数上界 = num_relocs + 1 (reloc 是洞, 洞之间夹着段;
        //   最坏所有 reloc 不相邻 → num_relocs+1 段)。按上界分配, 绝不溢出;
        //   实际段数 (合并相邻后) ≤ 上界, 多出的 slot 不用 (num_segs 记实际数)。
        //   +1 保证至少 1 段 (num_relocs==0 时整段 .text 是一段)。
        uint32_t segs_cap = parsed[i].num_relocs + 1;
        m->segs = (crypto_segment_t*)calloc(segs_cap, sizeof(crypto_segment_t));
        if (!m->segs) {
            // fail-closed: 分配失败 → 无法保证这个 kernel 被完整加密。宁可终止
            //   进程, 也不让 kernel 漏加密 (与校验/握手失败同立场)。
            LOG_E("encrypt_fatbin: segs calloc(%u) FAILED at kernel '%s' — aborting "
                  "(fail-closed: refuse to leave kernel unencrypted)",
                  segs_cap, parsed[i].name);
            fprintf(stderr,
                    "[CUBIN-LOAD] FATAL: segs calloc failed for '%s' — aborting\n",
                    parsed[i].name);
            fflush(stderr);
            abort();
        }
        m->segs_cap = segs_cap;

        int ns = encrypt_text_with_skips(text_ptr, parsed[i].text_size,
                                          parsed[i].reloc_offsets,
                                          parsed[i].reloc_lengths,
                                          parsed[i].num_relocs,
                                          m->segs, segs_cap);
        if (ns < 0) {
            LOG_E("encrypt_fatbin: encrypt FAILED for kernel '%s' — "
                  "discarding this meta; this kernel will be unhookable",
                  parsed[i].name);
            pthread_mutex_destroy(&m->lock);
            free_meta_segs(m);
            free(m);
            continue;
        }
        m->num_segs = (uint32_t)ns;
        hook_dbg_save_snapshot(m, text_ptr);
        metas[i] = m;
        n_built++;
    }

    // 6) 第二遍扫描: 把 callee_names 字符串解析成 metas 指针
    //    diff 模式不解密, 不需要 callee 链; 跳过它能让 launch 命中
    //    (decrypted && num_callees==0) 的快速放行分支.
    if (!hook_noencrypt_enabled())
    for (int i = 0; i < n; ++i) {
        if (!metas[i]) continue;
        for (uint32_t c = 0; c < parsed[i].num_callees; ++c) {
            const char* callee = parsed[i].callee_names[c];
            for (int j = 0; j < n; ++j) {
                if (i == j || !metas[j]) continue;
                if (strcmp(metas[j]->name, callee) == 0) {
                    if (metas[i]->num_callees < MAX_CALLEES_PER_KERNEL) {
                        metas[i]->callees[metas[i]->num_callees++] = metas[j];
                    }
                    break;
                }
            }
        }
    }

    // 7) wrapper case: 造 fake wrapper 指向加密副本
    void* wrapper_for_driver = copy;   // raw case 默认
    if (was_wrapped) {
        fatbinwrap_t* fake = (fatbinwrap_t*)malloc(sizeof(fatbinwrap_t));
        if (!fake) {
            LOG_E("encrypt_fatbin: fake wrapper malloc failed");
            // 已经加密了 metas, 没拦截就 leak. fall back 到给 driver 传 copy 直接.
            // driver 可能看到裸 fatbin 也能 work (方案 ii fallback).
            LOG_W("encrypt_fatbin: falling back to scheme-ii (raw fatbin to driver)");
        } else {
            // 复制原 wrapper 的 magic/version/filename (尊重 driver 内部约定),
            // 只把 data 指向我们的加密副本.
            const fatbinwrap_t* orig = (const fatbinwrap_t*)fatbin;
            fake->magic    = orig->magic;     // 应该 == FATBINWRAP_MAGIC
            fake->version  = orig->version;
            fake->data     = copy;            // ★ 关键: 指我们的副本
            fake->filename = orig->filename;
            wrapper_for_driver = fake;
            LOG_D("encrypt_fatbin: built fake wrapper=%p → encrypted_copy=%p",
                  (void*)fake, copy);
        }
    }

    LOG_I("encrypt_fatbin: %d kernels parsed, %d metas built, "
          "%d scope-filtered, %s wrapper, buf_size=%zu",
          n, n_built, n_skipped_scope, was_wrapped ? "V2" : "no", buf_size);

    if (out_res) {
        out_res->parsed = parsed;     // ★ 所有权移交给 out_res, 这里不 free
        out_res->metas  = metas;      //   (reloc 表随 parsed 一起移交, 由调用方
        out_res->n      = n;          //    用 pr.parsed 那两处统一 free)
    } else {
        free(metas);
        hook_cubin_parsed_array_free(parsed, MAX_KERNELS_PER_FATBIN);
        free(parsed);
    }
    if (out_copy_size) *out_copy_size = buf_size;
    if (out_wrapper_for_driver) *out_wrapper_for_driver = wrapper_for_driver;
    return copy;
}


// ─────────────────────────────────────────────────────────────────
// ★ HOOK_FIX_GPU_TEXT (可选, 默认关) — driver 强制修正
//
//   背景: driver 在 load 时会改写 .text 里极少数指令 (reloc/WAR 站点,
//   偏移无法从 cubin 元数据可靠提取). 全覆盖加密时这些位置被 driver
//   覆盖成一条 trap/BRA → GCM tag mismatch + 解密出垃圾 → crash.
//
//   开启后: load 完(driver 已改写)、解密前, 比对【GPU 上的 .text】与
//   【我们写下去的密文】, 把被 driver 改掉的 16 字节指令用我们的密文
//   原样写回 GPU. 之后正常解密 → tag 通过 → 得到正确明文 (= 不加密基线).
//
//   - 只在【加密段 m->segs[]】内比对/修复; reloc 跳过区不碰 (那是 driver
//     合法补丁, 要保留).
//   - 比对按 16 字节指令边界对齐.
//   - 零额外常驻内存: 复用 load hook 里【马上要 free 的】加密副本 copy.
//
//   ★ 前提假设: driver 在 cuModuleLoadData 当时就改 (而非 GetFunction /
//     launch 时才改). 若开启后 smoke test 仍崩, 说明改写发生得更晚 —
//     需把本修复挪到 launch hook 解密前(那时需另存密文, 见对话记录).
//
//   gpu_base = m->gpu_addr  (kernel .text 的 GPU 基址, pre_resolve 填好)
//   enc_text = copy + parsed[i].text_offset_in_fatbin
//              (传给 driver 的加密副本里, 这个 kernel 的 .text 起点;
//               load hook 内 copy 仍活着)
// ─────────────────────────────────────────────────────────────────
extern int hook_gpu_dump_text(const void* gpu_src, uint8_t* h_dst, uint32_t n);
extern int hook_gpu_poke_text(void* gpu_dst, const uint8_t* h_src, uint32_t n);

static int g_fix_gpu_text = -1;   // -1=未初始化, 0=关, 1=开

static void hook_fix_gpu_text_if_enabled(kernel_meta_t* m, const uint8_t* enc_text)
{
    if (g_fix_gpu_text < 0) {
        const char* e = getenv("HOOK_FIX_GPU_TEXT");
        g_fix_gpu_text = (e && e[0] && e[0] != '0') ? 1 : 0;
        LOG_I("HOOK_FIX_GPU_TEXT = %d (%s)", g_fix_gpu_text,
              g_fix_gpu_text
                ? "ON: restore driver-modified .text bytes right after load"
                : "OFF");
    }
    if (!g_fix_gpu_text || !m || !enc_text) return;
    if (!m->gpu_addr || m->code_size == 0 || m->num_segs == 0) {
        LOG_W("FIX '%s': skip (gpu_addr=%p code_size=%u num_segs=%u)",
              m->name, m->gpu_addr, m->code_size, m->num_segs);
        return;
    }

    uint32_t n = m->code_size;
    uint8_t* gpu_buf = (uint8_t*)malloc(n);
    if (!gpu_buf) { LOG_E("FIX '%s': malloc(%u) failed", m->name, n); return; }

    // 读回 GPU 上的 .text (走 hook_dbg 同款 kernel; cuMemcpyDtoH 对 .text 无效)
    int rc = hook_gpu_dump_text((const void*)m->gpu_addr, gpu_buf, n);
    if (rc != 0) {
        LOG_W("FIX '%s': hook_gpu_dump_text(gpu=%p, %u) rc=%d → skip",
              m->name, m->gpu_addr, n, rc);
        free(gpu_buf);
        return;
    }

    int scanned = 0, fixed = 0, pokefail = 0;
    for (uint32_t s = 0; s < m->num_segs; ++s) {
        uint32_t seg_off = m->segs[s].offset;
        uint32_t seg_end = seg_off + m->segs[s].length;
        if (seg_end > n) seg_end = n;                  // 防御: 不越过 .text
        // 对齐到 16 字节指令边界 (相对 .text 基址)
        uint32_t p = (seg_off + 15u) & ~15u;
        for (; p + 16u <= seg_end; p += 16u) {
            scanned++;
            if (memcmp(gpu_buf + p, enc_text + p, 16) == 0) continue;
            // driver 改了这条 16 字节指令: 用我们的密文写回去
            int pr2 = hook_gpu_poke_text(
                          (void*)((uint8_t*)m->gpu_addr + p), enc_text + p, 16);
            if (pr2 == 0) {
                fixed++;
                const uint8_t* gb = gpu_buf  + p;   // before: driver 改写后 GPU 上的真实指令
                const uint8_t* eb = enc_text + p;   // after : 我们写回的密文 (非明文指令, launch 时才解密)
                LOG_I("FIX '%s': restored .text+0x%x (16B) overwritten by driver\n"
                      "      before(gpu/driver): %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x\n"
                      "      after (ciphertext): %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x",
                      m->name, p,
                      gb[0],gb[1],gb[2],gb[3],   gb[4],gb[5],gb[6],gb[7],
                      gb[8],gb[9],gb[10],gb[11], gb[12],gb[13],gb[14],gb[15],
                      eb[0],eb[1],eb[2],eb[3],   eb[4],eb[5],eb[6],eb[7],
                      eb[8],eb[9],eb[10],eb[11], eb[12],eb[13],eb[14],eb[15]);
            } else {
                pokefail++;
                LOG_W("FIX '%s': poke .text+0x%x rc=%d FAILED", m->name, p, pr2);
            }
        }
    }
    free(gpu_buf);
    LOG_I("FIX '%s': scanned=%d fixed=%d pokefail=%d (%u segs, %u B)",
          m->name, scanned, fixed, pokefail, m->num_segs, n);
}


// 某 16B 窗口 [p, p+16) 是否落在 parser 已识别的 reloc 区间内 (= parser 知道的点)
static int hook_offset_in_parser_reloc(const parsed_kernel_t* pk, uint32_t p)
{
    if (!pk) return 0;
    for (uint32_t k = 0; k < pk->num_relocs; ++k) {
        uint32_t rs = pk->reloc_offsets[k];
        uint32_t re = rs + pk->reloc_lengths[k];
        if (p < re && rs < p + 16u) return 1;   // 区间重叠
    }
    return 0;
}

// ★ HOOK_DIFF_RELOC 的核心: 明文 vs GPU(driver 重定位后) 只读对比.
//   对每条被 driver 改过的 16B 指令, 报告偏移 + 是否 parser 已知 reloc +
//   改前(nvcc)/改后(gpu) 各 16 字节. 末尾汇总 missed = parser 漏掉的条数,
//   missed>0 即全覆盖加密下会崩的根源. 不写回 GPU.
static void hook_diff_reloc_report(kernel_meta_t* m, const uint8_t* plain_text,
                                   const parsed_kernel_t* pk)
{
    if (!m || !plain_text) return;
    if (!m->gpu_addr || m->code_size == 0) {
        LOG_W("DIFF '%s': skip (gpu_addr=%p code_size=%u — function 未暴露?)",
              m->name, m->gpu_addr, m->code_size);
        return;
    }
    uint32_t n = m->code_size;
    uint8_t* gpu_buf = (uint8_t*)malloc(n);
    if (!gpu_buf) { LOG_E("DIFF '%s': malloc(%u) failed", m->name, n); return; }

    int rc = hook_gpu_dump_text((const void*)m->gpu_addr, gpu_buf, n);
    if (rc != 0) {
        LOG_W("DIFF '%s': hook_gpu_dump_text(gpu=%p, %u) rc=%d → skip",
              m->name, m->gpu_addr, n, rc);
        free(gpu_buf);
        return;
    }

    int scanned = 0, changed = 0, known = 0, missed = 0;
    for (uint32_t p = 0; p + 16u <= n; p += 16u) {
        scanned++;
        if (memcmp(gpu_buf + p, plain_text + p, 16) == 0) continue;
        changed++;
        int in_reloc = hook_offset_in_parser_reloc(pk, p);
        if (in_reloc) known++; else missed++;
        const uint8_t* a = plain_text + p;   // before: nvcc 原始指令
        const uint8_t* b = gpu_buf   + p;    // after : driver 重定位后
        LOG_I("DIFF '%s' .text+0x%x %s\n"
              "      before(nvcc): %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x\n"
              "      after (gpu) : %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x",
              m->name, p,
              in_reloc ? "[parser KNOWN reloc]" : "[★ parser MISSED — 全覆盖加密会崩在这]",
              a[0],a[1],a[2],a[3], a[4],a[5],a[6],a[7],
              a[8],a[9],a[10],a[11], a[12],a[13],a[14],a[15],
              b[0],b[1],b[2],b[3], b[4],b[5],b[6],b[7],
              b[8],b[9],b[10],b[11], b[12],b[13],b[14],b[15]);
    }
    free(gpu_buf);
    LOG_I("DIFF '%s': scanned=%d changed=%d (known=%d missed=%d)%s (%u B)",
          m->name, scanned, changed, known, missed,
          missed > 0 ? "  ← MISSED relocs 会让全覆盖加密 GCM mismatch" : "",
          n);
}


// ─────────────────────────────────────────────────────────────────
// 通用 cuModuleLoadData impl (LoadData 和 LoadDataEx 共享)
// ─────────────────────────────────────────────────────────────────
static CUresult cuModuleLoadData_impl(CUmodule* mod, const void* fatbin,
                                       int is_ex, unsigned int n_opts,
                                       void* opts, void** opt_vals)
{
    
    __atomic_fetch_add(&g_hook_stats.cubin_modules_loaded, 1, __ATOMIC_RELAXED);
    // passthrough / re-entrancy: 直接转真函数.
    //   ★ HOOK_DIFF_RELOC 例外: 诊断模式即便 passthrough=1 或 encrypt_cubin=0 也要
    //   走完整 parse+meta+gpu_addr (但仍尊重 enable_cubin 主开关 + g_in_hook 重入).
    if (g_in_hook || !g_hook_cfg.enable_cubin
    || (!hook_noencrypt_enabled()
        && (g_hook_cfg.passthrough || !g_hook_cfg.encrypt_cubin)))  {
        if (is_ex) return real_cuModuleLoadDataEx(mod, fatbin, n_opts, opts, opt_vals);
        return real_cuModuleLoadData(mod, fatbin);
    }
    g_in_hook = 1;

    

    uint32_t magic = 0;
    buf_type_t btype = hook_cubin_identify_buffer_type(fatbin, &magic);
    const char* osym = NULL;
    const char* oso  = hook_origin_so(fatbin, &osym);
    LOG_I("cuModuleLoadData%s: fatbin=%p type=%s magic=0x%08x from=%s%s%s",
          is_ex ? "Ex" : "", fatbin,
          hook_cubin_buf_type_name(btype), magic,
          oso, osym ? " +" : "", osym ? osym : "");

    load_parse_result_t pr = {0};
    size_t copy_size = 0;
    void* wrapper_for_driver = NULL;
    int   jitted = 0;
    void* copy = encrypt_fatbin_image(fatbin, n_opts, opts, opt_vals,
                                      &copy_size, &wrapper_for_driver, &pr, &jitted);

    const void* input = wrapper_for_driver ? wrapper_for_driver : fatbin;
    if (!copy) {
        __atomic_fetch_add(&g_hook_stats.cubin_passthrough_loads, 1, __ATOMIC_RELAXED);
        LOG_I("  → passthrough (no encryption applied)");
    }

    CUresult r;
    if (jitted) {
        // 我们已把 PTX 编成成品 cubin → 交 driver 的是 cubin, JIT 选项已无意义
        // (app 想要的编译配置已在 cuLink 那步落地)。用无选项形式, 避免二次动 log 缓冲。
        r = real_cuModuleLoadData(mod, input);
    } else if (is_ex) {
        r = real_cuModuleLoadDataEx(mod, input, n_opts, opts, opt_vals);
    } else {
        r = real_cuModuleLoadData(mod, input);
    }

    // ★ 新增: 检测 driver 缓存返回的同一 CUmodule.
    // vLLM/PyTorch 经常用同一 fatbin 调多次 cuModuleLoadData, driver 走缓存
    // 返回同 CUmodule. 我们这次新加密的字节被 driver 丢弃了 (GPU 上还是
    // 第一次加密的密文). 所以新 meta (新 nonces) 跟 GPU 状态不匹配, 必须
    // 全部丢弃, 保留 pending 表里已有的老 meta.
    bool is_cached_module = false;
    if (r == 0 && pr.metas && mod && *mod && pr.n > 0) {
        // 拿第一个 kernel 名字探一下 — 如果在表里就是缓存命中
        for (int i = 0; i < pr.n; ++i) {
            if (pr.parsed[i].name[0] &&
                hook_cubin_pending_lookup((void*)*mod, pr.parsed[i].name) != NULL) {
                is_cached_module = true;
                break;
            }
        }
    }
 
    if (r == 0 && pr.metas && mod && *mod && is_cached_module) {
        // 缓存命中: 保留老 meta, 释放本次新建的所有 meta.
        LOG_I("  → CACHED module=%p detected (driver returned existing), "
              "freeing %d redundant new metas, keeping existing", (void*)*mod, pr.n);
        for (int i = 0; i < pr.n; ++i) {
            if (pr.metas[i]) {
                pthread_mutex_destroy(&pr.metas[i]->lock);
                free_meta_segs(pr.metas[i]);
                free(pr.metas[i]);
                pr.metas[i] = NULL;
            }
        }
        __atomic_fetch_add(&g_hook_stats.cubin_passthrough_loads, 1,
                           __ATOMIC_RELAXED);
    } else if (r == 0 && pr.metas && mod && *mod) {
        // 正常路径: 第一次见这个 module, 注册新 meta.
        for (int i = 0; i < pr.n; ++i) {
            if (!pr.metas[i]) continue;
            hook_cubin_pending_add((void*)*mod, pr.parsed[i].name, pr.metas[i]);
            __atomic_fetch_add(&g_hook_stats.cubin_kernels_encrypted, 1,
                               __ATOMIC_RELAXED);
            LOG_I("    encrypted+registered [%d/%d] '%s' (text=%u, segs=%u)",
                  i + 1, pr.n, pr.parsed[i].name,
                  pr.metas[i]->code_size, pr.metas[i]->num_segs); 
            // Phase 6: 预解析 func_handle + gpu_addr
            hook_cubin_launch_pre_resolve_module((void*)*mod, pr.parsed[i].name,
                                                   pr.metas[i]);
            // ★ HOOK_DIFF_RELOC (诊断): 明文 vs GPU 只读对比, 报告 driver reloc.
            //   否则 ★ HOOK_FIX_GPU_TEXT: 修复 driver load 时改写的 .text 字节.
            //   copy 此刻还活着; +offset = 这个 kernel 在 copy 里的 .text 起点.
            if (hook_diff_load_noencrypt_enabled())
                hook_diff_reloc_report(
                    pr.metas[i],
                    (const uint8_t*)copy + pr.parsed[i].text_offset_in_fatbin,
                    &pr.parsed[i]);
            else
                hook_fix_gpu_text_if_enabled(
                    pr.metas[i],
                    (const uint8_t*)copy + pr.parsed[i].text_offset_in_fatbin);
        }
        LOG_I("  → %d kernels registered for module=%p", pr.n, (void*)*mod);
    } else if (r != 0) {
        LOG_W("  → driver failed rc=%d, meta NOT registered", r);
        // driver 失败时 meta 是孤儿. 释放它们 (table 没有引用)
        if (pr.metas) {
            for (int i = 0; i < pr.n; ++i) {
                if (pr.metas[i]) {
                    pthread_mutex_destroy(&pr.metas[i]->lock);
                    free_meta_segs(pr.metas[i]);
                    free(pr.metas[i]);
                }
            }
        }
    }

    // 不论成败, parsed/metas 数组壳 free; copy 也 free (driver 已经吸走内容).
    // wrapper case 下 wrapper_for_driver 是独立 malloc 的 fake wrapper, 也 free.
    if (pr.metas)  free(pr.metas);
    if (pr.parsed) {
        hook_cubin_parsed_array_free(pr.parsed, MAX_KERNELS_PER_FATBIN);  // 先 free 内部 reloc 表
        free(pr.parsed);
    }
    if (wrapper_for_driver && wrapper_for_driver != copy) free(wrapper_for_driver);
    if (copy)      free(copy);

    g_in_hook = 0;
    return r;
}


// ─────────────────────────────────────────────────────────────────
// HOOK_cuModuleLoadData / HOOK_cuModuleLoadDataEx
// ─────────────────────────────────────────────────────────────────
CUresult HOOK_cuModuleLoadData(CUmodule* mod, const void* fatbin)
{
    HOOK_API_HIT(HOOK_API_cuModuleLoadData);
    hook_uva_param_cache_invalidate_all();
    return cuModuleLoadData_impl(mod, fatbin, 0, 0, NULL, NULL);
}

CUresult HOOK_cuModuleLoadDataEx(CUmodule* mod, const void* fatbin,
                                   unsigned int n, void* opts, void** vals)
{
    HOOK_API_HIT(HOOK_API_cuModuleLoadDataEx);
    hook_uva_param_cache_invalidate_all();
    return cuModuleLoadData_impl(mod, fatbin, 1, n, opts, vals);
}


// ─────────────────────────────────────────────────────────────────
// HOOK_cuModuleLoad — 文件路径变体. 自己读文件入内存, 走 LoadData pipeline.
// 不能直接调 real_cuModuleLoad, 那样 driver 从磁盘读未加密字节会绕开我们.
// ─────────────────────────────────────────────────────────────────
CUresult HOOK_cuModuleLoad(CUmodule* mod, const char* path)
{
    HOOK_API_HIT(HOOK_API_cuModuleLoad);
    hook_uva_param_cache_invalidate_all();
    if (g_in_hook || !g_hook_cfg.enable_cubin || !real_cuModuleLoad || !path
    || (!hook_noencrypt_enabled()
        && (g_hook_cfg.passthrough || !g_hook_cfg.encrypt_cubin))){
        return real_cuModuleLoad ? real_cuModuleLoad(mod, path) : (CUresult)-1;
    }

    LOG_I("cuModuleLoad: path='%s' → reading file → LoadData pipe", path);

    FILE* f = fopen(path, "rb");
    if (!f) {
        LOG_W("cuModuleLoad: fopen('%s') failed → fallback to real", path);
        return real_cuModuleLoad(mod, path);
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return real_cuModuleLoad(mod, path); }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        LOG_W("cuModuleLoad: empty/invalid file '%s' → fallback", path);
        return real_cuModuleLoad(mod, path);
    }
    void* buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return real_cuModuleLoad(mod, path); }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        LOG_W("cuModuleLoad: short read %zu/%ld → fallback", got, sz);
        return real_cuModuleLoad(mod, path);
    }

    LOG_D("cuModuleLoad: %ld bytes read from '%s', entering LoadData pipeline",
          sz, path);

    // 走 HOOK_cuModuleLoadData 拿到 encrypt + driver 调用
    CUresult r = HOOK_cuModuleLoadData(mod, buf);
    free(buf);
    return r;
}


// ─────────────────────────────────────────────────────────────────
// HOOK_cuLibraryLoadData — CUDA 12 Library API
// ─────────────────────────────────────────────────────────────────
CUresult HOOK_cuLibraryLoadData(CUlibrary* lib, const void* code,
                                 void* jitOpts, void** jitVals, unsigned int nJit,
                                 void* libOpts, void** libVals, unsigned int nLib)
{
    HOOK_API_HIT(HOOK_API_cuLibraryLoadData);
    hook_uva_param_cache_invalidate_all();
    
    __atomic_fetch_add(&g_hook_stats.cubin_modules_loaded, 1, __ATOMIC_RELAXED);
    if (g_in_hook || !g_hook_cfg.enable_cubin || !real_cuLibraryLoadData
    || (!hook_noencrypt_enabled()
        && (g_hook_cfg.passthrough || !g_hook_cfg.encrypt_cubin))) {
        return real_cuLibraryLoadData
             ? real_cuLibraryLoadData(lib, code, jitOpts, jitVals, nJit,
                                       libOpts, libVals, nLib)
             : (CUresult)-1;
    }
    g_in_hook = 1;
    uint32_t magic = 0;
    buf_type_t btype = hook_cubin_identify_buffer_type(code, &magic);
    const char* osym = NULL;
    const char* oso  = hook_origin_so(code, &osym);
    LOG_I("cuLibraryLoadData: code=%p type=%s magic=0x%08x from=%s%s%s",
          code, hook_cubin_buf_type_name(btype), magic,
          oso, osym ? " +" : "", osym ? osym : "");

    load_parse_result_t pr = {0};
    size_t copy_size = 0;
    void* wrapper_for_driver = NULL;
    int   jitted = 0;
    void* copy = encrypt_fatbin_image(code, nJit, jitOpts, jitVals,
                                      &copy_size, &wrapper_for_driver, &pr, &jitted);
    const void* input = wrapper_for_driver ? wrapper_for_driver : code;

    if (!copy) {
        __atomic_fetch_add(&g_hook_stats.cubin_passthrough_loads, 1, __ATOMIC_RELAXED);
        LOG_I("  → passthrough (no encryption applied)");
    }

    CUresult r;
    if (jitted) {
        // 成品 cubin: 丢掉 JIT 选项 (已在 cuLink 落地), 保留 library 选项
        r = real_cuLibraryLoadData(lib, input, NULL, NULL, 0, libOpts, libVals, nLib);
    } else {
        r = real_cuLibraryLoadData(lib, input, jitOpts, jitVals, nJit,
                                   libOpts, libVals, nLib);
    }

    // ★ 同 cuModuleLoadData_impl: 检测 driver 缓存返回的同一 CUlibrary.
    bool is_cached_lib = false;
    if (r == 0 && pr.metas && lib && *lib && pr.n > 0) {
        for (int i = 0; i < pr.n; ++i) {
            if (pr.parsed[i].name[0] &&
                hook_cubin_pending_lookup((void*)*lib, pr.parsed[i].name) != NULL) {
                is_cached_lib = true;
                break;
            }
        }
    }
 
    if (r == 0 && pr.metas && lib && *lib && is_cached_lib) {
        LOG_I("  → CACHED library=%p detected, freeing %d redundant metas",
              (void*)*lib, pr.n);
        for (int i = 0; i < pr.n; ++i) {
            if (pr.metas[i]) {
                pthread_mutex_destroy(&pr.metas[i]->lock);
                free_meta_segs(pr.metas[i]);
                free(pr.metas[i]);
                pr.metas[i] = NULL;
            }
        }
        __atomic_fetch_add(&g_hook_stats.cubin_passthrough_loads, 1,
                           __ATOMIC_RELAXED);
    } else if (r == 0 && pr.metas && lib && *lib) {
        // 正常路径
        for (int i = 0; i < pr.n; ++i) {
            if (!pr.metas[i]) continue;
            hook_cubin_pending_add((void*)*lib, pr.parsed[i].name, pr.metas[i]);
            __atomic_fetch_add(&g_hook_stats.cubin_kernels_encrypted, 1,
                               __ATOMIC_RELAXED);
            LOG_D("    encrypted+registered [%d/%d] '%s' (text=%u, segs=%u)",
                  i + 1, pr.n, pr.parsed[i].name,
                  pr.metas[i]->code_size, pr.metas[i]->num_segs);
        }
        LOG_I("  → %d kernels registered for library=%p", pr.n, (void*)*lib);


        // ★ A 方案: 主动调 cuLibraryGetModule 拿到 CUmodule, 把 meta 在
       //   (mod, name) 下 dual-register.
        //   cudart 内部用 cuLibraryGetModule(lib) → mod, 然后
        //   cuModuleGetFunction(mod, name). 不做这步那条 lookup 必失败.
        if (real_cuLibraryGetModule) {
                void* internal_mod = NULL;
                CUresult mr = real_cuLibraryGetModule(&internal_mod, (void*)*lib);
                if (mr == 0 && internal_mod && internal_mod != (void*)*lib) {
                    int dual_n = 0;
                    for (int i = 0; i < pr.n; ++i) {
                        if (!pr.metas[i]) continue;
                        hook_cubin_pending_add_alias(internal_mod,
                                                pr.parsed[i].name, pr.metas[i]);
                        // 同时给 mod 路径也 pre-resolve func_handle / gpu_addr
                        hook_cubin_launch_pre_resolve_module(internal_mod,
                                                            pr.parsed[i].name,
                                                            pr.metas[i]);
                        // ★ HOOK_DIFF_RELOC (诊断) 否则 HOOK_FIX_GPU_TEXT
                        if (hook_diff_load_noencrypt_enabled())
                            hook_diff_reloc_report(
                                pr.metas[i],
                                (const uint8_t*)copy + pr.parsed[i].text_offset_in_fatbin,
                                &pr.parsed[i]);
                        else
                            hook_fix_gpu_text_if_enabled(
                                pr.metas[i],
                                (const uint8_t*)copy + pr.parsed[i].text_offset_in_fatbin);
                        dual_n++;
                    }
                    LOG_I("  → dual-registered %d kernels under mod=%p "
                        "(= cuLibraryGetModule(lib=%p))",
                        dual_n, internal_mod, (void*)*lib);
                } else {
                    LOG_W("  → cuLibraryGetModule(lib=%p) failed (rc=%d, mod=%p); "
                        "cuModuleGetFunction(mod,...) lookups via this lib WILL FAIL",
                        (void*)*lib, (int)mr, internal_mod);
                }
            } else {
                LOG_W("  → real_cuLibraryGetModule unavailable on this driver; "
                    "cuModuleGetFunction(mod,...) lookups via lib WILL FAIL");
            }
    } else if (r != 0) {
        LOG_W("  → driver failed rc=%d, meta NOT registered", r);
        if (pr.metas) {
            for (int i = 0; i < pr.n; ++i) {
                if (pr.metas[i]) {
                    pthread_mutex_destroy(&pr.metas[i]->lock);
                    free_meta_segs(pr.metas[i]);
                    free(pr.metas[i]);
                }
            }
        }
    }

    if (pr.metas)  free(pr.metas);
    if (pr.parsed) {
        hook_cubin_parsed_array_free(pr.parsed, MAX_KERNELS_PER_FATBIN);  // 先 free 内部 reloc 表
        free(pr.parsed);
    }
    if (wrapper_for_driver && wrapper_for_driver != copy) free(wrapper_for_driver);
    if (copy)      free(copy);

    g_in_hook = 0;
    return r;
}


// ─────────────────────────────────────────────────────────────────
// HOOK_cuLibraryLoadFromFile — 文件路径变体
// ─────────────────────────────────────────────────────────────────
CUresult HOOK_cuLibraryLoadFromFile(CUlibrary* lib, const char* path,
                                     void* jitOpts, void** jitVals, unsigned int nJit,
                                     void* libOpts, void** libVals, unsigned int nLib)
{
    HOOK_API_HIT(HOOK_API_cuLibraryLoadFromFile);
    hook_uva_param_cache_invalidate_all();
    if (g_in_hook || !g_hook_cfg.enable_cubin
    || !real_cuLibraryLoadFromFile || !path
    || (!hook_noencrypt_enabled()
        && (g_hook_cfg.passthrough || !g_hook_cfg.encrypt_cubin))) {
        return real_cuLibraryLoadFromFile
             ? real_cuLibraryLoadFromFile(lib, path, jitOpts, jitVals, nJit,
                                           libOpts, libVals, nLib)
             : (CUresult)-1;
    }

    LOG_I("cuLibraryLoadFromFile: path='%s' → reading file → LoadData pipe", path);

    FILE* f = fopen(path, "rb");
    if (!f) {
        LOG_W("cuLibraryLoadFromFile: fopen('%s') failed → fallback", path);
        return real_cuLibraryLoadFromFile(lib, path, jitOpts, jitVals, nJit,
                                           libOpts, libVals, nLib);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return real_cuLibraryLoadFromFile(lib, path, jitOpts, jitVals, nJit,
                                           libOpts, libVals, nLib);
    }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return real_cuLibraryLoadFromFile(lib, path, jitOpts, jitVals, nJit,
                                           libOpts, libVals, nLib);
    }
    void* buf = malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return real_cuLibraryLoadFromFile(lib, path, jitOpts, jitVals, nJit,
                                           libOpts, libVals, nLib);
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return real_cuLibraryLoadFromFile(lib, path, jitOpts, jitVals, nJit,
                                           libOpts, libVals, nLib);
    }

    CUresult r = HOOK_cuLibraryLoadData(lib, buf, jitOpts, jitVals, nJit,
                                          libOpts, libVals, nLib);
    free(buf);
    return r;
}


// =============================================================================
// 初始化 — 解析真函数 + 注册到 dispatch
// =============================================================================
void hook_cubin_load_register(void)
{
    // 解析 libcuda 真函数指针
    real_cuModuleLoadData = (cuModuleLoadData_func)
        hook_resolve_cuda_symbol("cuModuleLoadData");
    real_cuModuleLoadDataEx = (cuModuleLoadDataEx_func)
        hook_resolve_cuda_symbol("cuModuleLoadDataEx");
    real_cuModuleLoad = (cuModuleLoad_func)
        hook_resolve_cuda_symbol("cuModuleLoad");
    real_cuLibraryLoadData = (cuLibraryLoadData_func)
        hook_resolve_cuda_symbol("cuLibraryLoadData");
    real_cuLibraryLoadFromFile = (cuLibraryLoadFromFile_func)
        hook_resolve_cuda_symbol("cuLibraryLoadFromFile");
    real_cuLibraryGetModule = (cuLibraryGetModule_func)
        hook_resolve_cuda_symbol("cuLibraryGetModule");
    LOG_D("real funcs resolved:");
    LOG_D("  cuModuleLoadData       = %p", (void*)real_cuModuleLoadData);
    LOG_D("  cuModuleLoadDataEx     = %p", (void*)real_cuModuleLoadDataEx);
    LOG_D("  cuModuleLoad           = %p", (void*)real_cuModuleLoad);
    LOG_D("  cuLibraryLoadData      = %p", (void*)real_cuLibraryLoadData);
    LOG_D("  cuLibraryLoadFromFile  = %p", (void*)real_cuLibraryLoadFromFile);
    LOG_D("  cuLibraryGetModule     = %p", (void*)real_cuLibraryGetModule);

    // 注册到 dispatch (让 cudart 通过 cuGetProcAddress 查这些名字时被拦)
    #define REG_IF(name, real_var, hook_fn) \
        do { if (real_var) hook_register_symbol(name, (void**)&(real_var), \
                                                  (void*)(hook_fn)); } while (0)

    REG_IF("cuModuleLoadData",        real_cuModuleLoadData,        HOOK_cuModuleLoadData);
    REG_IF("cuModuleLoadDataEx",      real_cuModuleLoadDataEx,      HOOK_cuModuleLoadDataEx);
    REG_IF("cuModuleLoad",            real_cuModuleLoad,            HOOK_cuModuleLoad);
    REG_IF("cuLibraryLoadData",       real_cuLibraryLoadData,       HOOK_cuLibraryLoadData);
    REG_IF("cuLibraryLoadFromFile",   real_cuLibraryLoadFromFile,   HOOK_cuLibraryLoadFromFile);

    #undef REG_IF

    LOG_I("load hook registered");
}


// =============================================================================
// LD_PRELOAD 同名导出 thunk
//   程序直接调 driver API (#include <cuda.h>) 时, ld.so 会在我们的 .so 里
//   找到这些同名符号优先解析, 绕开 cudart dispatch 也能拦到. 跟 hook_copy.c
//   末尾的 cuMemcpyHtoD thunk 是同样的模式.
// =============================================================================
CUresult cuModuleLoadData       (CUmodule* m, const void* d) {
    return HOOK_cuModuleLoadData(m, d);
}
CUresult cuModuleLoadDataEx     (CUmodule* m, const void* d,
                                  unsigned int n, void* o, void** v) {
    return HOOK_cuModuleLoadDataEx(m, d, n, o, v);
}
CUresult cuModuleLoad           (CUmodule* m, const char* p) {
    return HOOK_cuModuleLoad(m, p);
}
CUresult cuLibraryLoadData      (CUlibrary* l, const void* c,
                                  void* jo, void** jv, unsigned int nj,
                                  void* lo, void** lv, unsigned int nl) {
    return HOOK_cuLibraryLoadData(l, c, jo, jv, nj, lo, lv, nl);
}
CUresult cuLibraryLoadFromFile  (CUlibrary* l, const char* p,
                                  void* jo, void** jv, unsigned int nj,
                                  void* lo, void** lv, unsigned int nl) {
    return HOOK_cuLibraryLoadFromFile(l, p, jo, jv, nj, lo, lv, nl);
}
