// =============================================================================
// hook_dbg.c — debug-only dump+diff, gate 在 HOOK_DEBUG_DIFF=1
// 用 kernel_meta_t* 作为 snapshot key, 跟正常路径完全解耦.
// =============================================================================

#include "hook_common.h"
#include "hook_cubin_meta.h"
#include "hook_dbg.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>

#define LOG_MODULE      "DBG"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN

// ─── snapshot 数据结构 ─────────────────────────────────────────
typedef struct {
    uint8_t*  data;        // own, malloc 的 ciphertext copy
    uint32_t  len;
    uint32_t  offset;
} dbg_snap_seg_t;

typedef struct {
    const kernel_meta_t* meta_ptr;   // key
    char                  name[256];
    uint32_t              n_segs;
    // ★ 动态分配 (不再定长 64): 按 m->num_segs malloc。
    //   与 kernel_meta_t::segs 动态化保持一致, 避免段数 > 64 时越界。
    //   注: 调试专用结构 (HOOK_DEBUG_DIFF=1), 池子退出时随进程回收。
    dbg_snap_seg_t*       segs;      // malloc(n_segs * sizeof); 0 段时为 NULL
} dbg_snap_t;

#define DBG_SNAPS_CAP 16384
static dbg_snap_t*      g_snaps      = NULL;
static uint32_t         g_snaps_n    = 0;
static pthread_mutex_t  g_snaps_lock = PTHREAD_MUTEX_INITIALIZER;

static int g_enabled = -1;

static int dbg_enabled(void)
{
    if (g_enabled == -1) {
        const char* e = getenv("HOOK_DEBUG_DIFF");
        g_enabled = (e && atoi(e) != 0) ? 1 : 0;
        if (g_enabled) {
            LOG_E("HOOK_DEBUG_DIFF=1 — will save snapshot at load, "
                  "dump+diff GPU bytes at launch. SLOW, debug only.");
        }
    }
    return g_enabled;
}

// ─── save: load 时调用 ────────────────────────────────────────
void hook_dbg_save_snapshot(const kernel_meta_t* m,
                             const uint8_t* text_after_encrypt)
{
    if (!dbg_enabled() || !m || !text_after_encrypt || m->num_segs == 0) return;

    pthread_mutex_lock(&g_snaps_lock);
    if (!g_snaps) {
        g_snaps = (dbg_snap_t*)calloc(DBG_SNAPS_CAP, sizeof(dbg_snap_t));
        if (!g_snaps) { pthread_mutex_unlock(&g_snaps_lock); return; }
    }
    if (g_snaps_n >= DBG_SNAPS_CAP) {
        LOG_W("dbg snapshot table full (%u), skip meta=%p", g_snaps_n, (void*)m);
        pthread_mutex_unlock(&g_snaps_lock);
        return;
    }

    dbg_snap_t* e = &g_snaps[g_snaps_n++];
    e->meta_ptr = m;
    strncpy(e->name, m->name, sizeof(e->name) - 1);
    e->n_segs = m->num_segs;
    e->segs   = NULL;

    // ★ 动态分配 segs 数组 (按实际段数)。分配失败则放弃这条快照 (n_segs 归 0,
    //   lookup 时按 0 段处理, 不越界)。
    if (e->n_segs > 0) {
        e->segs = (dbg_snap_seg_t*)calloc(e->n_segs, sizeof(dbg_snap_seg_t));
        if (!e->segs) {
            LOG_W("dbg snap segs calloc(%u) fail meta=%p — skip snapshot",
                  e->n_segs, (void*)m);
            e->n_segs = 0;
            pthread_mutex_unlock(&g_snaps_lock);
            return;
        }
    }

    for (uint32_t i = 0; i < e->n_segs; ++i) {
        const crypto_segment_t* s = &m->segs[i];
        e->segs[i].offset = s->offset;
        e->segs[i].len    = s->length;
        e->segs[i].data   = (uint8_t*)malloc(s->length);
        if (e->segs[i].data) {
            memcpy(e->segs[i].data, text_after_encrypt + s->offset, s->length);
        } else {
            LOG_W("dbg snap malloc fail meta=%p seg[%u] len=%u",
                  (void*)m, i, s->length);
        }
    }

    LOG_D("dbg snapshot saved: meta=%p name='%s' n_segs=%u",
          (void*)m, e->name, e->n_segs);
    pthread_mutex_unlock(&g_snaps_lock);
}

static const dbg_snap_t* dbg_lookup(const kernel_meta_t* m)
{
    if (!dbg_enabled() || !m || !g_snaps) return NULL;
    pthread_mutex_lock(&g_snaps_lock);
    const dbg_snap_t* found = NULL;
    for (uint32_t i = 0; i < g_snaps_n; ++i) {
        if (g_snaps[i].meta_ptr == m) { found = &g_snaps[i]; break; }
    }
    pthread_mutex_unlock(&g_snaps_lock);
    return found;
}

// hex 化
static void hex_of(const uint8_t* bytes, uint32_t n, char* out)
{
    for (uint32_t i = 0; i < n; ++i) sprintf(out + i*3, "%02x ", bytes[i]);
    out[n*3] = '\0';
}

// ─── diff: launch 解密前调用 ──────────────────────────────────
void hook_dbg_diff_against_gpu(const kernel_meta_t* m,
                                const void* gpu_text_base,
                                uint32_t seg_idx)
{
    if (!dbg_enabled() || !m || !gpu_text_base) return;

    const dbg_snap_t* snap = dbg_lookup(m);
    if (!snap) {
        LOG_W("DIFF: no snapshot for meta=%p name='%s'", (void*)m, m->name);
        return;
    }
    if (seg_idx >= snap->n_segs) {
        LOG_W("DIFF: seg_idx=%u >= n_segs=%u meta=%p name='%s'",
              seg_idx, snap->n_segs, (void*)m, snap->name);
        return;
    }
    const dbg_snap_seg_t* s = &snap->segs[seg_idx];
    if (!s->data) {
        LOG_W("DIFF: snap seg has no data, meta=%p seg[%u]", (void*)m, seg_idx);
        return;
    }

    // 拷 GPU 字节下来
    uint8_t* gpu_buf = (uint8_t*)malloc(s->len);
    if (!gpu_buf) {
        LOG_W("DIFF: malloc gpu_buf %u failed", s->len);
        return;
    }
    const void* gpu_src = (const uint8_t*)gpu_text_base + s->offset;
    int rc = hook_gpu_dump_text(gpu_src, gpu_buf, s->len);
    if (rc != 0) {
        LOG_E("DIFF: hook_gpu_dump_text failed rc=%d meta=%p name='%s' "
              "seg[%u] off=0x%x len=%u",
              rc, (void*)m, snap->name, seg_idx, s->offset, s->len);
        free(gpu_buf);
        return;
    }

    // 字节对比
    uint32_t diff_count = 0;
    uint32_t first_diff = UINT32_MAX;
    uint32_t last_diff  = 0;
    for (uint32_t i = 0; i < s->len; ++i) {
        if (gpu_buf[i] != s->data[i]) {
            if (first_diff == UINT32_MAX) first_diff = i;
            last_diff = i;
            diff_count++;
        }
    }

    if (diff_count == 0) {
        LOG_I("DIFF MATCH meta=%p name='%s' seg[%u] off=0x%x len=%u",
              (void*)m, snap->name, seg_idx, s->offset, s->len);
    } else {
        // 取 first_diff 前后 32 字节做 context
        uint32_t ctx_start = (first_diff > 8) ? (first_diff - 8) : 0;
        uint32_t ctx_end   = ctx_start + 32;
        if (ctx_end > s->len) ctx_end = s->len;
        uint32_t ctx_n = ctx_end - ctx_start;

        char hex_exp[128] = {0};
        char hex_got[128] = {0};
        char mask[128]    = {0};
        hex_of(s->data + ctx_start, ctx_n, hex_exp);
        hex_of(gpu_buf  + ctx_start, ctx_n, hex_got);
        for (uint32_t j = 0; j < ctx_n; ++j) {
            uint8_t a = s->data[ctx_start + j];
            uint8_t b = gpu_buf[ctx_start + j];
            sprintf(mask + j*3, (a == b) ? ".. " : "## ");
        }

        LOG_E("DIFF MISMATCH meta=%p name='%s' seg[%u] off=0x%x len=%u",
              (void*)m, snap->name, seg_idx, s->offset, s->len);
        LOG_E("  diff_bytes=%u of %u (%.3f%%), first=+0x%x, last=+0x%x",
              diff_count, s->len, 100.0 * diff_count / s->len,
              first_diff, last_diff);
        LOG_E("  context @ +0x%x..+0x%x (around first diff):",
              ctx_start, ctx_end);
        LOG_E("    encrypted (we sent): %s", hex_exp);
        LOG_E("    on GPU              : %s", hex_got);
        LOG_E("    mask                : %s", mask);

        // 找前 4 个 cluster (相邻 diff <16B 算一个)
        if (diff_count > 1) {
            uint32_t cluster_n = 0;
            uint32_t cs = UINT32_MAX, cl = 0;
            for (uint32_t i = 0; i < s->len && cluster_n < 4; ++i) {
                if (gpu_buf[i] != s->data[i]) {
                    if (cs == UINT32_MAX) cs = i;
                    else if (i - cl > 16) {
                        LOG_E("  cluster[%u]: +0x%x..+0x%x (span=%u, "
                              "insn_idx=%u..%u)",
                              cluster_n, cs, cl, cl - cs + 1,
                              cs / 16, cl / 16);
                        cluster_n++;
                        cs = i;
                    }
                    cl = i;
                }
            }
            if (cs != UINT32_MAX && cluster_n < 4) {
                LOG_E("  cluster[%u]: +0x%x..+0x%x (span=%u, insn_idx=%u..%u)",
                      cluster_n, cs, cl, cl - cs + 1, cs / 16, cl / 16);
            }
        }
    }

    free(gpu_buf);
}

// =============================================================================
// HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT — 不加密, launch 前比明文
//   独立于 DEBUG_DIFF: 存的是整段【明文】.text (load 时), launch 真正执行前
//   再取 GPU .text 跟它逐 16B 比. 用来判断 driver 在 load→launch 之间是否
//   对明文动过手 (DIFF_LOAD_NOENCRYPT 只测 load 后那一刻).
// =============================================================================

typedef struct {
    const kernel_meta_t* meta_ptr;   // key
    char                  name[256];
    uint8_t*              text;       // own: malloc 的整段明文 .text
    uint32_t              len;
} dbg_pt_snap_t;

#define DBG_PT_SNAPS_CAP 16384
static dbg_pt_snap_t*   g_pt_snaps      = NULL;
static uint32_t         g_pt_snaps_n    = 0;
static pthread_mutex_t  g_pt_snaps_lock = PTHREAD_MUTEX_INITIALIZER;

static int g_pt_enabled = -1;
static int pt_enabled(void)
{
    if (g_pt_enabled == -1) {
        const char* e = getenv("HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT");
        g_pt_enabled = (e && atoi(e) != 0) ? 1 : 0;
        if (g_pt_enabled) {
            LOG_E("HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT=1 — NO encrypt; save "
                  "plaintext .text at load, diff GPU vs plaintext BEFORE launch "
                  "(detect driver writes between load and launch). SLOW, debug only.");
        }
    }
    return g_pt_enabled;
}

void hook_dbg_save_plaintext(const kernel_meta_t* m,
                              const uint8_t* plain_text, uint32_t len)
{
    if (!pt_enabled() || !m || !plain_text || len == 0) return;

    pthread_mutex_lock(&g_pt_snaps_lock);
    if (!g_pt_snaps) {
        g_pt_snaps = (dbg_pt_snap_t*)calloc(DBG_PT_SNAPS_CAP, sizeof(dbg_pt_snap_t));
        if (!g_pt_snaps) { pthread_mutex_unlock(&g_pt_snaps_lock); return; }
    }
    if (g_pt_snaps_n >= DBG_PT_SNAPS_CAP) {
        LOG_W("pt snapshot table full (%u), skip meta=%p", g_pt_snaps_n, (void*)m);
        pthread_mutex_unlock(&g_pt_snaps_lock);
        return;
    }

    dbg_pt_snap_t* e = &g_pt_snaps[g_pt_snaps_n++];
    e->meta_ptr = m;
    strncpy(e->name, m->name, sizeof(e->name) - 1);
    e->len  = len;
    e->text = (uint8_t*)malloc(len);
    if (e->text) {
        memcpy(e->text, plain_text, len);
        LOG_D("pt snapshot saved: meta=%p name='%s' len=%u", (void*)m, e->name, len);
    } else {
        LOG_W("pt snap malloc fail meta=%p len=%u", (void*)m, len);
    }
    pthread_mutex_unlock(&g_pt_snaps_lock);
}

static const dbg_pt_snap_t* pt_lookup(const kernel_meta_t* m)
{
    if (!g_pt_snaps) return NULL;
    pthread_mutex_lock(&g_pt_snaps_lock);
    const dbg_pt_snap_t* found = NULL;
    for (uint32_t i = 0; i < g_pt_snaps_n; ++i) {
        if (g_pt_snaps[i].meta_ptr == m) { found = &g_pt_snaps[i]; break; }
    }
    pthread_mutex_unlock(&g_pt_snaps_lock);
    return found;
}

void hook_dbg_diff_plaintext_at_launch(const kernel_meta_t* m,
                                        const void* gpu_text_base,
                                        uint32_t code_size)
{
    if (!pt_enabled() || !m || !gpu_text_base) return;

    const dbg_pt_snap_t* snap = pt_lookup(m);
    if (!snap || !snap->text) return;     // 非本模式注册的 kernel: 静默跳过

    uint32_t n = snap->len;
    if (code_size && code_size < n) n = code_size;   // 防御: 取小

    uint8_t* gpu_buf = (uint8_t*)malloc(n);
    if (!gpu_buf) { LOG_W("PTDIFF: malloc %u failed '%s'", n, snap->name); return; }

    int rc = hook_gpu_dump_text(gpu_text_base, gpu_buf, n);
    if (rc != 0) {
        LOG_E("PTDIFF: hook_gpu_dump_text rc=%d '%s' len=%u → skip",
              rc, snap->name, n);
        free(gpu_buf);
        return;
    }

    int scanned = 0, changed = 0;
    for (uint32_t p = 0; p + 16u <= n; p += 16u) {
        scanned++;
        if (memcmp(gpu_buf + p, snap->text + p, 16) == 0) continue;
        changed++;
        const uint8_t* a = snap->text + p;   // load 时明文 (= nvcc)
        const uint8_t* b = gpu_buf    + p;    // launch 前 GPU
        char ha[16*3+1], hb[16*3+1], hm[16*3+1];
        hex_of(a, 16, ha);
        hex_of(b, 16, hb);
        for (int j = 0; j < 16; ++j) sprintf(hm + j*3, "%s ", a[j]==b[j] ? ".." : "##");
        LOG_E("PTDIFF '%s' .text+0x%x  (insn %u)  driver changed plaintext load->launch:\n"
              "      load (nvcc) : %s\n"
              "      gpu @launch : %s\n"
              "      mask        : %s",
              snap->name, p, p/16, ha, hb, hm);
    }
    free(gpu_buf);
    LOG_E("PTDIFF '%s': scanned=%d changed=%d (%u B)%s",
          snap->name, scanned, changed, n,
          changed == 0
            ? "  <- plaintext load->launch UNCHANGED (driver never touched plaintext)"
            : "  <- plaintext CHANGED before launch (driver did modify plaintext; load-time diff measured too early)");
}