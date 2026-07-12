// =============================================================================
// hook_fatbin_decompress.c — NVIDIA fatbin (LZ4-block) 解压 + 选架构 实现
// 见 hook_fatbin_decompress.h 的说明.
// =============================================================================

// 默认 (进 hook 树编译): 用 hook_common 的 LOG_* + parser 的 FATBIN_MAGIC.
// 加 -DHOOK_FBDEC_STANDALONE (树外单测): LOG_* 走 stderr, 不依赖任何树内头/库,
//   随便哪个目录都能编, 不用桩 hook_common.h.
#ifndef HOOK_FBDEC_STANDALONE
#include <zstd.h>     // 需要 -lzstd; Ubuntu: apt install libzstd-dev
#endif

#ifdef HOOK_FBDEC_STANDALONE
  #include <stdio.h>
  #define LOG_E(...) do{ fprintf(stderr,"[FBDEC E] "); fprintf(stderr,__VA_ARGS__); fputc('\n',stderr);}while(0)
  #define LOG_W(...) do{ fprintf(stderr,"[FBDEC W] "); fprintf(stderr,__VA_ARGS__); fputc('\n',stderr);}while(0)
  #define LOG_I(...) do{ fprintf(stderr,"[FBDEC I] "); fprintf(stderr,__VA_ARGS__); fputc('\n',stderr);}while(0)
  #define LOG_D(...) do{ fprintf(stderr,"[FBDEC D] "); fprintf(stderr,__VA_ARGS__); fputc('\n',stderr);}while(0)
  #ifndef FATBIN_MAGIC
  #define FATBIN_MAGIC 0xBA55ED50u
  #endif
#else
  #include "hook_common.h"            // LOG_*, 基础设施
  #include "hook_cubin_parser.h"      // FATBIN_MAGIC
  #define LOG_MODULE      "FBDEC"
  #define LOG_MODULE_BIT  LOG_MODULE_CUBIN
#endif

#include "hook_fatbin_decompress.h"
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

// 本模块用到的 entry 头字段偏移 (CUDA 12.x, entry version 0x0101; 逆向得到).
// 关键: 是否压缩用 "payload 头是不是 ELF magic" 判 (不依赖这些偏移),
//       所以即便版本变动导致下面偏移漂移, 压缩判定仍然正确.
#define FBENT_KIND_OFF        0x00   // u16  1=PTX, 2=ELF(SASS cubin)
#define FBENT_KIND_ELF        2      // 只对 ELF(SASS) entry 加密; PTX 跳过 (driver JIT)
#define FBENT_HDRSIZE_OFF     0x04   // u32  这个 entry 头多长
#define FBENT_PADDED_OFF      0x08   // u64  payload 占位 (8 对齐) — 走 entry 用它
#define FBENT_PAYSIZE_OFF     0x10   // u32  payload 实际字节 (压缩流长度)
#define FBENT_ARCH_OFF        0x1c   // u32  sm (70/75/80/86/90/100/120)
#define FBENT_UNCOMP_OFF      0x38   // u64  解压后字节数

#define FBENT_KIND_PTX        1      // PTX = 中间码文本; 没 ELF 时回退到它做 JIT
#define FBENT_FLAGS_OFF       0x28   // u32  bit13 (0x2000) = payload 被压缩
#define FBENT_FLAG_COMPRESSED 0x2000
// ELF magic: 7f 45 4c 46
static inline int is_elf_magic(const uint8_t* p, size_t avail)
{
    return avail >= 4 && p[0] == 0x7f && p[1] == 'E' && p[2] == 'L' && p[3] == 'F';
}


// =============================================================================
// LZ4-block 解压 (NVIDIA fatbin 压缩格式)
// =============================================================================
size_t hook_nv_lz4_decompress(const uint8_t* src, size_t src_len,
                              uint8_t* dst, size_t dst_cap)
{
    if (!src || !dst) return 0;

    size_t ip = 0, op = 0;
    while (ip < src_len) {
        uint8_t tok  = src[ip++];
        size_t  lit  = (size_t)(tok >> 4);     // literal 长度 (高 4 位)
        size_t  mlen = (size_t)(tok & 0x0f);   // match 长度 (低 4 位)

        // 扩展 literal 长度
        if (lit == 0xf) {
            uint8_t b;
            do {
                if (ip >= src_len) return 0;
                b = src[ip++];
                lit += b;
            } while (b == 0xff);
        }

        // 拷 literal
        if (ip + lit > src_len)  return 0;     // 输入越界 → 损坏
        if (op + lit > dst_cap)  return 0;     // 输出越界 → 损坏
        memcpy(dst + op, src + ip, lit);
        ip += lit;
        op += lit;

        if (ip >= src_len) break;              // 最后一个 sequence: 只有 literal
        if (op >= dst_cap) break;              // 输出已满 (容忍尾部 padding)

        // 2 字节小端 offset (back-reference)
        if (ip + 2 > src_len) return 0;
        size_t offset = (size_t)src[ip] | ((size_t)src[ip + 1] << 8);
        ip += 2;
        if (offset == 0 || offset > op) return 0;   // 非法回引

        // 扩展 match 长度
        if (mlen == 0xf) {
            uint8_t b;
            do {
                if (ip >= src_len) return 0;
                b = src[ip++];
                mlen += b;
            } while (b == 0xff);
        }
        mlen += 4;                              // LZ4 最小匹配长度

        if (op + mlen > dst_cap) return 0;
        // 逐字节拷 (offset 可能 < mlen, 即重叠拷贝, 必须逐字节)
        size_t s = op - offset;
        for (size_t k = 0; k < mlen; ++k) dst[op + k] = dst[s + k];
        op += mlen;

        if (op >= dst_cap) break;
    }
    return op;
}

// zstd frame magic = 0xFD2FB528 (小端: 28 b5 2f fd)
static inline int is_zstd_magic(const uint8_t* p, size_t avail) {
    return avail >= 4 && p[0]==0x28 && p[1]==0xb5 && p[2]==0x2f && p[3]==0xfd;
}

// 统一解压入口: 按 payload 头 magic 选 zstd (CUDA 12.4+) 或 LZ4-block (旧 toolkit).
// 返回写入 dst 的字节数; 出错返回 0 (与 hook_nv_lz4_decompress 语义一致).
static size_t nv_decompress_auto(const uint8_t* src, size_t src_len,
                                 uint8_t* dst, size_t dst_cap)
{
    if (!src || !dst || src_len == 0) return 0;
    if (is_zstd_magic(src, src_len)) {
        size_t fsz = ZSTD_findFrameCompressedSize(src, src_len);  // 精确 frame 长度
        if (ZSTD_isError(fsz)) fsz = src_len;                     // 退而求其次
        size_t got = ZSTD_decompress(dst, dst_cap, src, fsz);
        if (ZSTD_isError(got)) {
            LOG_E("FBDEC: ZSTD_decompress failed: %s (fsz=%zu cap=%zu)",
                  ZSTD_getErrorName(got), fsz, dst_cap);
            return 0;
        }
        return got;
    }
    return hook_nv_lz4_decompress(src, src_len, dst, dst_cap);    // 旧 LZ4-block
}


// =============================================================================
// 选最佳 arch entry, 压缩则解压成裸 cubin
// =============================================================================
int hook_fatbin_decompress_select(const void* fatbin, size_t fatbin_size,
                                  int target_sm,
                                  void** out_cubin, size_t* out_size)
{
    if (out_cubin) *out_cubin = NULL;
    if (out_size)  *out_size  = 0;
    if (!fatbin || fatbin_size < 16) return 0;

    const uint8_t* buf = (const uint8_t*)fatbin;

    uint32_t magic;
    memcpy(&magic, buf, 4);
    if (magic != FATBIN_MAGIC) return 0;        // 不是 fatbinary 容器, 不归我管

    uint16_t wrap_hdr;
    uint64_t fat_size;
    memcpy(&wrap_hdr, buf + 6, 2);
    memcpy(&fat_size, buf + 8, 8);
    size_t end = (size_t)wrap_hdr + (size_t)fat_size;
    if (end > fatbin_size) end = fatbin_size;

    // ── PASS 1: 走 entry, 选 arch <= target 里最高的 (target==0 => 最高) ──
    size_t off          = wrap_hdr ? (size_t)wrap_hdr : 16;
    size_t best_elf_off = 0;  int best_elf_arch = -1;  int found_elf = 0;
    size_t best_ptx_off = 0;  int best_ptx_arch = -1;  int found_ptx = 0;
    int    n_ent        = 0;

    while (off + 16 <= end) {
        uint32_t ehdr;
        uint64_t padded;
        memcpy(&ehdr,   buf + off + FBENT_HDRSIZE_OFF, 4);
        memcpy(&padded, buf + off + FBENT_PADDED_OFF,  8);
        if (ehdr < 16 || ehdr > 1024 || off + ehdr > end) {
            LOG_W("FBDEC: entry@0x%zx bad header (ehdr=%u), stop walk", off, ehdr);
            break;
        }
        uint32_t arch = 0;
        if (ehdr >= FBENT_ARCH_OFF + 4)
            memcpy(&arch, buf + off + FBENT_ARCH_OFF, 4);

        uint16_t kind = 0;
        memcpy(&kind, buf + off + FBENT_KIND_OFF, 2);   // 1=PTX, 2=ELF(SASS)

        int a = (int)arch;
        // 分别记下 arch<=target 里最高的 ELF 和最高的 PTX; 优先 ELF, 没 ELF 才用 PTX
        if (target_sm == 0 || a <= target_sm) {
            if (kind == FBENT_KIND_ELF) {
                if (a > best_elf_arch) { best_elf_arch = a; best_elf_off = off; found_elf = 1; }
            } else if (kind == FBENT_KIND_PTX) {
                if (a > best_ptx_arch) { best_ptx_arch = a; best_ptx_off = off; found_ptx = 1; }
            }
        }
        n_ent++;

        size_t next = off + ehdr + (size_t)padded;
        if (next <= off) break;                 // 防止卡死
        off = next;
    }

    // ── 优先 ELF(SASS): 有就按原逻辑 (压缩则解压成裸 cubin, 否则交给 parser) ──
    if (found_elf) {
        size_t best_off  = best_elf_off;
        int    best_arch = best_elf_arch;

        uint32_t ehdr;
        memcpy(&ehdr, buf + best_off + FBENT_HDRSIZE_OFF, 4);
        const uint8_t* payload = buf + best_off + ehdr;
        size_t payload_avail   = end - (best_off + ehdr);

        // 不依赖偏移的压缩判定: payload 头是 ELF magic → 未压缩
        if (is_elf_magic(payload, payload_avail)) {
            LOG_I("FBDEC: best ELF arch=%d entry@0x%zx is plain (not compressed) "
                  "→ leave to extract_and_parse", best_arch, best_off);
            return 0;
        }
        if (ehdr < FBENT_UNCOMP_OFF + 8) {
            LOG_W("FBDEC: ELF arch=%d entry@0x%zx compressed but ehdr=%u too small "
                  "to read sizes → cannot handle", best_arch, best_off, ehdr);
            return -1;
        }
        uint32_t paysize;
        uint64_t usize;
        memcpy(&paysize, buf + best_off + FBENT_PAYSIZE_OFF, 4);
        memcpy(&usize,   buf + best_off + FBENT_UNCOMP_OFF,  8);
        size_t comp_len = paysize;
        if (comp_len > payload_avail) comp_len = payload_avail;
        if (usize == 0 || usize > (512ull << 20)) {
            LOG_W("FBDEC: ELF arch=%d uncompressed_size=%llu unreasonable → skip",
                  best_arch, (unsigned long long)usize);
            return -1;
        }
        uint8_t* out = (uint8_t*)malloc(usize);
        if (!out) {
            LOG_E("FBDEC: malloc(%llu) failed", (unsigned long long)usize);
            return -1;
        }
        size_t got = nv_decompress_auto(payload, comp_len, out, usize);
        if (got != usize) {
            LOG_E("FBDEC: decompress size mismatch: got=%zu want=%llu "
                  "(ELF arch=%d entry@0x%zx comp_len=%zu)",
                  got, (unsigned long long)usize, best_arch, best_off, comp_len);
            free(out);
            return -1;
        }
        if (!is_elf_magic(out, usize)) {
            LOG_E("FBDEC: decompressed output is not an ELF (arch=%d)", best_arch);
            free(out);
            return -1;
        }
        LOG_I("FBDEC: decompressed ELF arch=%d entry@0x%zx: %zu (compressed) → "
              "%llu (bare cubin)",
              best_arch, best_off, comp_len, (unsigned long long)usize);
        if (out_cubin) *out_cubin = out; else free(out);
        if (out_size)  *out_size  = usize;
        return 1;
    }

    // ── 没有 ELF 但有 PTX<=target: 取出 PTX 文本 (返回 2), 交上层 cuLink JIT ──
    if (found_ptx) {
        size_t best_off  = best_ptx_off;
        int    best_arch = best_ptx_arch;

        uint32_t ehdr;
        memcpy(&ehdr, buf + best_off + FBENT_HDRSIZE_OFF, 4);
        const uint8_t* payload = buf + best_off + ehdr;
        size_t payload_avail   = end - (best_off + ehdr);
        if (payload_avail == 0) return 0;

        // PTX 是文本, 没有 ELF magic 可依赖; 用 flags 位判压缩 (偏移可能漂移,
        // 判错也只是 passthrough, 不会崩).
        uint32_t flags = 0;
        if (ehdr >= FBENT_FLAGS_OFF + 4)
            memcpy(&flags, buf + best_off + FBENT_FLAGS_OFF, 4);
        int compressed = (flags & FBENT_FLAG_COMPRESSED) != 0;

        uint8_t* ptx     = NULL;
        size_t   ptx_len = 0;     // 不含结尾 '\0'

        if (compressed) {
            if (ehdr < FBENT_UNCOMP_OFF + 8) return 0;
            uint32_t paysize;
            uint64_t usize;
            memcpy(&paysize, buf + best_off + FBENT_PAYSIZE_OFF, 4);
            memcpy(&usize,   buf + best_off + FBENT_UNCOMP_OFF,  8);
            size_t comp_len = paysize;
            if (comp_len > payload_avail) comp_len = payload_avail;
            if (usize == 0 || usize > (512ull << 20)) return 0;
            ptx = (uint8_t*)malloc(usize + 1);
            if (!ptx) return -1;
            size_t got = nv_decompress_auto(payload, comp_len, ptx, usize);
            if (got != usize) { free(ptx); return 0; }   // 解错 → passthrough
            ptx_len = usize;
        } else {
            // 未压缩: PTX 是 null-terminated 文本, 长度按 strnlen 取 (不信 paysize)
            size_t len = 0;
            while (len < payload_avail && payload[len] != '\0') len++;
            ptx = (uint8_t*)malloc(len + 1);
            if (!ptx) return -1;
            memcpy(ptx, payload, len);
            ptx_len = len;
        }
        ptx[ptx_len] = '\0';

        // 合理性检查: PTX 文本应以可见 ASCII 起头 (nvcc 产出以 "//" 注释开头).
        // 不像文本 → 多半判错了, 回退 passthrough 让 driver 自己 JIT.
        if (ptx_len < 8 || !((ptx[0] == '/' && ptx[1] == '/') ||
                             ptx[0] == '.' || ptx[0] == '\n' ||
                             ptx[0] == ' ' || ptx[0] == '\t')) {
            LOG_W("FBDEC: PTX arch=%d entry@0x%zx doesn't look like text "
                  "(first=0x%02x) → passthrough", best_arch, best_off,
                  (unsigned)ptx[0]);
            free(ptx);
            return 0;
        }

        LOG_I("FBDEC: extracted PTX arch=%d entry@0x%zx: %zu bytes (%s) → JIT",
              best_arch, best_off, ptx_len, compressed ? "decompressed" : "plain");
        if (out_cubin) *out_cubin = ptx; else free(ptx);
        if (out_size)  *out_size  = ptx_len + 1;   // 含结尾 '\0' (cuLinkAddData 要算上)
        return 2;
    }

    // ── ELF / PTX 都没有 <=target → 原样放行 ──
    LOG_I("FBDEC: no ELF or PTX entry with arch<=target_sm=%d (scanned %d) "
          "→ leave as-is", target_sm, n_ent);
    return 0;
}