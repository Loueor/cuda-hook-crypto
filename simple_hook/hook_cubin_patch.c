// =============================================================================
// hook_cubin_patch.c — 见 hook_cubin_patch.h 的说明
// =============================================================================
#include "hook_common.h"
#include "hook_cubin_patch.h"
#include "hook_cubin_parser.h"   // KERNEL_NAME_MAX

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define LOG_MODULE      "PATCH"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN

// 一条补丁能写多少字节的上限 (足够覆盖很多条 16B 指令; 防御性, 避免离谱输入)
#define PATCH_MAX_BYTES   4096
// 最多多少条补丁 (带索引 env 扫描上限)
#define PATCH_MAX_ENTRIES 64

typedef struct {
    char     name[KERNEL_NAME_MAX];     // 精确匹配的 kernel 全名
    uint32_t offset;                    // 相对 .text 头的字节偏移
    uint8_t  bytes[PATCH_MAX_BYTES];    // 要写入的新字节 (小端, 原样)
    uint32_t len;                       // 字节数 (从 hex 解析得出)
} patch_entry_t;

static patch_entry_t g_patches[PATCH_MAX_ENTRIES];
static int           g_patch_n   = 0;
static int           g_inited    = 0;

// ── hex 字符串解析 ────────────────────────────────────────────
// 接受形如 "47 79 00 00 ... 0f 00" 的串; 空格/tab/换行任意, 也容忍无分隔的
// "4779000010..." 形式. 解析出的字节写入 out[], 上限 cap. 返回字节数; 出错返回 -1.
//   - 只认 [0-9a-fA-F]; 其它非空白字符视为错误.
//   - 每个字节须是 2 个 hex 位; 落单的 1 位视为错误.
static int parse_hex_bytes(const char* s, uint8_t* out, uint32_t cap)
{
    if (!s) return -1;
    uint32_t n = 0;
    int hi = -1;   // 高半字节暂存, -1 = 当前无半字节挂起
    for (const char* p = s; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isspace(c)) {
            // 空白处不允许把一个字节切两半: 若有挂起的高半字节, 说明落单
            if (hi >= 0) {
                LOG_E("hex parse: odd nibble before whitespace near '%s'", p);
                return -1;
            }
            continue;
        }
        int v;
        if      (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else {
            LOG_E("hex parse: invalid char '%c' (0x%02x)", c, c);
            return -1;
        }
        if (hi < 0) {
            hi = v;
        } else {
            if (n >= cap) {
                LOG_E("hex parse: too many bytes (cap=%u)", cap);
                return -1;
            }
            out[n++] = (uint8_t)((hi << 4) | v);
            hi = -1;
        }
    }
    if (hi >= 0) {
        LOG_E("hex parse: trailing odd nibble (got %u full bytes + 1 nibble)", n);
        return -1;
    }
    return (int)n;
}

// 读一条带索引的补丁 env (idx). 三个 env 都齐 + 合法才算成功.
//   返回 1 = 成功填入 *e; 0 = 该索引的 FUN_NAME 不存在 (扫描应停止);
//   -1 = FUN_NAME 存在但其它 env 缺失/非法 (跳过这条, 继续扫下一个).
static int load_one_patch(int idx, patch_entry_t* e)
{
    char k_name[64], k_off[64], k_hex[64];
    snprintf(k_name, sizeof(k_name), "FUN_NAME_NEEDED_WRITEN_%d", idx);
    snprintf(k_off,  sizeof(k_off),  "OFFSET_NEEDED_WRITTEN_%d",  idx);
    snprintf(k_hex,  sizeof(k_hex),  "NEW_HEX_YOU_WANT_TO_WRITE_%d", idx);

    const char* v_name = getenv(k_name);
    if (!v_name || !v_name[0]) return 0;       // 这个下标没有 → 停止扫描

    const char* v_off = getenv(k_off);
    const char* v_hex = getenv(k_hex);
    if (!v_off || !v_off[0]) {
        LOG_E("patch[%d]: %s set but %s missing → skip", idx, k_name, k_off);
        return -1;
    }
    if (!v_hex || !v_hex[0]) {
        LOG_E("patch[%d]: %s set but %s missing → skip", idx, k_name, k_hex);
        return -1;
    }

    // name (精确全名)
    memset(e, 0, sizeof(*e));
    strncpy(e->name, v_name, sizeof(e->name) - 1);

    // offset: 支持 0x / 十进制
    char* endp = NULL;
    unsigned long long off = strtoull(v_off, &endp, 0);
    if (endp == v_off || (endp && *endp != '\0')) {
        LOG_E("patch[%d] '%s': bad offset '%s' → skip", idx, e->name, v_off);
        return -1;
    }
    e->offset = (uint32_t)off;

    // hex bytes
    int nb = parse_hex_bytes(v_hex, e->bytes, PATCH_MAX_BYTES);
    if (nb <= 0) {
        LOG_E("patch[%d] '%s': hex parse failed for '%s' → skip",
              idx, e->name, v_hex);
        return -1;
    }
    e->len = (uint32_t)nb;
    return 1;
}

void hook_cubin_patch_init(void)
{
    if (g_inited) return;
    g_inited = 1;
    g_patch_n = 0;

    for (int i = 0; i < PATCH_MAX_ENTRIES; ++i) {
        patch_entry_t tmp;
        int r = load_one_patch(i, &tmp);
        if (r == 0) break;            // 下标缺失 → 停止
        if (r < 0)  continue;         // 这条非法 → 跳过 (但后面可能还有)
        if (g_patch_n >= PATCH_MAX_ENTRIES) break;
        g_patches[g_patch_n++] = tmp;

        // 打印这条补丁的概要 (hex 只显示前若干字节, 避免日志爆炸)
        char hex[16 * 3 + 8];
        int p = 0;
        uint32_t show = tmp.len < 16 ? tmp.len : 16;
        for (uint32_t b = 0; b < show; ++b)
            p += snprintf(hex + p, sizeof(hex) - (size_t)p, "%02x ", tmp.bytes[b]);
        if (tmp.len > show)
            snprintf(hex + p, sizeof(hex) - (size_t)p, "...");
        LOG_I("patch[%d] loaded: name='%s' .text+0x%x len=%u  bytes=%s",
              i, tmp.name, tmp.offset, tmp.len, hex);
    }

    if (g_patch_n > 0) {
        LOG_E("HOOK PATCH MODE ON: %d patch(es) loaded — cubin runs in "
              "NO-ENCRYPT mode; matched kernels' .text will be overwritten "
              "in the CPU buffer before driver load.", g_patch_n);
    } else {
        LOG_D("no FUN_NAME_NEEDED_WRITEN_* env → patch mode off");
    }
}

int hook_cubin_patch_enabled(void)
{
    if (!g_inited) hook_cubin_patch_init();
    return g_patch_n > 0;
}

int hook_cubin_patch_count(void)
{
    if (!g_inited) hook_cubin_patch_init();
    return g_patch_n;
}

int hook_cubin_patch_apply(const char* kernel_name,
                           uint8_t* text_ptr, uint32_t text_size)
{
    if (!g_inited) hook_cubin_patch_init();
    if (g_patch_n == 0 || !kernel_name || !text_ptr || text_size == 0)
        return 0;

    int applied = 0;
    for (int i = 0; i < g_patch_n; ++i) {
        const patch_entry_t* e = &g_patches[i];
        // 精确全名匹配 (避免误伤别的 kernel)
        if (strcmp(e->name, kernel_name) != 0) continue;

        // 越界保护: 拒绝并报错, 不写 (防止踩到隔壁 kernel)
        if ((uint64_t)e->offset + e->len > text_size) {
            LOG_E("PATCH '%s' .text+0x%x len=%u REJECTED: exceeds .text size %u "
                  "(off+len=%llu) — not writing",
                  kernel_name, e->offset, e->len, text_size,
                  (unsigned long long)e->offset + e->len);
            continue;
        }

        // 16B 对齐提醒 (SASS 指令 16B 边界; 没对齐多半填错了, 但仍然写)
        if (e->offset & 15u) {
            LOG_W("PATCH '%s' .text+0x%x not 16B-aligned (SASS insn boundary is "
                  "16B) — writing anyway as requested",
                  kernel_name, e->offset);
        }

        // 打印旧 -> 新 (按本条字节数显示, 上限 16B/行以内做摘要)
        uint8_t* dst = text_ptr + e->offset;
        char old_hex[PATCH_MAX_BYTES * 3 + 8];
        char new_hex[PATCH_MAX_BYTES * 3 + 8];
        int po = 0, pn = 0;
        uint32_t show = e->len;
        // 防止超长日志: 真要写很多就只摘要前 64 字节
        if (show > 64) show = 64;
        for (uint32_t b = 0; b < show; ++b) {
            po += snprintf(old_hex + po, sizeof(old_hex) - (size_t)po, "%02x ", dst[b]);
            pn += snprintf(new_hex + pn, sizeof(new_hex) - (size_t)pn, "%02x ", e->bytes[b]);
        }
        const char* ell = (e->len > show) ? "..." : "";

        // 实际改写
        memcpy(dst, e->bytes, e->len);
        applied++;

        LOG_I("PATCH '%s' .text+0x%x (%u B): old[ %s%s] -> new[ %s%s]",
              kernel_name, e->offset, e->len, old_hex, ell, new_hex, ell);
    }
    return applied;
}