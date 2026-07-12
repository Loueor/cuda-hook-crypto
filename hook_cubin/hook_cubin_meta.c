// =============================================================================
// hook_cubin_meta.c — kernel meta 表管理实现
//
// 三张表用开放寻址 hash 表 (线性探测) + per-table mutex, 负载因子 0.7 自动翻倍重哈希.
// 全覆盖 torch (几万 kernel) 量级也 O(1); pending 的 name 用 strdup 存全名, 无长度上限.
// =============================================================================

#include "hook_common.h"
#include "hook_cubin_meta.h"

#include <string.h>
#include <stdlib.h>
#include <pthread.h>

#define LOG_MODULE      "META"
#define LOG_MODULE_BIT  LOG_MODULE_CUBIN


// ─────────────────────────────────────────────────────────────────
// ★ 关闭标志 (use-after-free 防护)
//   meta 的生命周期 = 整个进程; 唯一释放点是 hook_cubin_meta_destroy (进程退出).
//   但若退出期间仍有 in-flight launch 持有 func_lookup 返回的 meta 指针, 就可能
//   在 destroy 释放该 meta (及其 done_evt) 后被 launch 读到 → use-after-free。
//   方案: destroy 一开始就把本标志置 1; 每个 launch/lookup hook 入口检查它, 命中
//   即当作 passthrough (不碰任何 meta / event), 把 late launch 变成对真 driver
//   函数的干净转发。__ATOMIC_SEQ_CST 保证与 destroy 的释放有清晰全序。
static int g_meta_shutting_down = 0;

int hook_cubin_meta_is_shutting_down(void)
{
    return __atomic_load_n(&g_meta_shutting_down, __ATOMIC_ACQUIRE);
}


// ─────────────────────────────────────────────────────────────────
// GPU 地址解析 (cuGetExportTable trick)
// ─────────────────────────────────────────────────────────────────

// driver 内部 ToolsModule 的 UUID (从 NVIDIA 内部头反推, 570.x 验证可用)
typedef struct { char bytes[16]; } CUuuid_t;
static const CUuuid_t CU_ETID_ToolsModule = {{
    '\x6e','\x16','\x3f','\xbe','\xb9','\x58','\x44','\x4d',
    '\x83','\x5c','\xe1','\x82','\xaf','\xf1','\x99','\x1e'
}};

// driver 不同主版本里 GetFuncAddr 的偏移不一定一致. 我们试一组已知/推测的
// 偏移, 每个都试调一下: 返回值 (GPU 地址) 落在合理范围 (0x7f00... ~ 0x8000...
// 用户态 mmap 区) 就认为是对的, 缓存下来.
//
// 验证用一个已知有效的 CUfunction (调用方传入).
static const uint32_t KNOWN_OFFSETS[] = {
    0x138,   // driver 570.x (我们 e2e 测试验证过)
    0x130,   // 推测兜底
    0x140,   // 推测兜底
    0x128,   // 旧版本推测
    0x150,   // 新版本推测
};
#define NUM_KNOWN_OFFSETS (sizeof(KNOWN_OFFSETS) / sizeof(KNOWN_OFFSETS[0]))

// 合理 GPU 地址范围 (sm_70 ~ sm_90 已知都在这个区间).
// 失败时 driver 通常返回 0 或非常小的值, 内核地址几乎不可能这么低.
#define GPU_ADDR_MIN  ((uint64_t)0x100000ULL)              // 1 MB
#define GPU_ADDR_MAX  ((uint64_t)0x10000000000000ULL)      // 上限充裕

static uint32_t g_resolved_offset = 0;   // 0 = 没解过

// typedef 必须在 try_offset_with_func 之前 — 它用到 pfn_get_func_addr_t
typedef int (*cuGetExportTable_func)(const void**, const CUuuid_t*);
typedef int (*pfn_get_func_addr_t)(CUfunction, uint64_t*);

static cuGetExportTable_func g_real_cuGetExportTable = NULL;
static pfn_get_func_addr_t   g_pfn_get_func_addr     = NULL;
static int                    g_etbl_resolved         = 0;
static pthread_mutex_t        g_etbl_lock             = PTHREAD_MUTEX_INITIALIZER;

// 工具: 用一个 CUfunction 试一个偏移, 看返回的地址是否落在合理范围
static int try_offset_with_func(const void** etbl, uint32_t off,
                                  CUfunction fn, uint64_t* out_addr)
{
    pfn_get_func_addr_t pfn;
    memcpy(&pfn, (const uint8_t*)etbl + off, sizeof(pfn));
    if (!pfn) return 0;
    uint64_t addr = 0;
    int r = pfn(fn, &addr);
    if (r != 0 || addr < GPU_ADDR_MIN || addr > GPU_ADDR_MAX) return 0;
    *out_addr = addr;
    return 1;
}


void hook_cubin_meta_resolve_export_table(void)
{
    // 解析 cuGetExportTable 真函数. driver 必须已经 mapped.
    // GetFuncAddr 内部指针的 probe 推迟到首次 hook_cubin_get_gpu_func_addr 调用,
    // 因为需要 valid CUfunction 探测正确偏移.
    g_real_cuGetExportTable = (cuGetExportTable_func)
        hook_resolve_cuda_symbol("cuGetExportTable");

    if (g_real_cuGetExportTable) {
        LOG_I("real cuGetExportTable = %p (GetFuncAddr probe deferred until first launch)",
              (void*)g_real_cuGetExportTable);
    } else {
        LOG_E("cuGetExportTable not resolved — GPU addr lookup unavailable, "
              "decrypt will FAIL when launch happens");
    }
}

uint64_t hook_cubin_get_gpu_func_addr(CUfunction fn)
{
    if (!fn || !g_real_cuGetExportTable) return 0;

    // 懒解析 GetFuncAddr 函数指针 (需要 ctx 存在 + 一个 valid CUfunction 当 probe)
    if (!__atomic_load_n(&g_etbl_resolved, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&g_etbl_lock);
        if (!g_etbl_resolved) {
            const void** etbl = NULL;
            int r = g_real_cuGetExportTable((const void**)&etbl, &CU_ETID_ToolsModule);
            if (r != 0 || !etbl) {
                LOG_E("cuGetExportTable(ToolsModule) FAILED rc=%d etbl=%p — "
                      "GPU addr lookup unavailable, decrypt will FAIL",
                      r, (void*)etbl);
            } else {
                // 用 fn 当 probe 试每个偏移, 第一个返回合理 GPU 地址的就用
                uint64_t probe_addr = 0;
                for (size_t i = 0; i < NUM_KNOWN_OFFSETS; ++i) {
                    if (try_offset_with_func(etbl, KNOWN_OFFSETS[i], fn, &probe_addr)) {
                        g_resolved_offset = KNOWN_OFFSETS[i];
                        memcpy(&g_pfn_get_func_addr,
                               (const uint8_t*)etbl + g_resolved_offset,
                               sizeof(pfn_get_func_addr_t));
                        LOG_I("ToolsModule probe success: offset=0x%x → addr=0x%lx "
                              "(GetFuncAddr=%p)",
                              g_resolved_offset, probe_addr,
                              (void*)g_pfn_get_func_addr);
                        break;
                    } else {
                        LOG_D("ToolsModule probe offset=0x%x → no valid addr",
                              KNOWN_OFFSETS[i]);
                    }
                }
                if (!g_pfn_get_func_addr) {
                    LOG_E("ToolsModule probe FAILED across all %zu candidate "
                          "offsets — GPU addr lookup will return 0, decrypt "
                          "will FAIL. driver version may have changed offset; "
                          "extend KNOWN_OFFSETS[] in hook_cubin_meta.c",
                          NUM_KNOWN_OFFSETS);
                }
            }
            __atomic_store_n(&g_etbl_resolved, 1, __ATOMIC_RELEASE);
        }
        pthread_mutex_unlock(&g_etbl_lock);
    }
    if (!g_pfn_get_func_addr) return 0;

    uint64_t addr = 0;
    int r = g_pfn_get_func_addr(fn, &addr);
    if (r != 0) {
        LOG_D("GetFuncAddr(fn=%p) rc=%d", fn, r);
        return 0;
    }
    return addr;
}


// ─────────────────────────────────────────────────────────────────
// 容量配置 (跟 hook_only.c 保持一致)
// ─────────────────────────────────────────────────────────────────
#define META_NOMETA_LOG_MAX 256

// 三张表初始容量 (slot 数, 必须是 2 的幂)。负载 > 0.7 时翻倍重哈希,
// 所以这只是起点; 全覆盖 torch 时会自动长上去, 不会再 "table full"。
#define META_PENDING_INIT_CAP  (1u << 14)   // 16384
#define META_FUNC_INIT_CAP     (1u << 14)   // 16384
#define META_KHANDLE_INIT_CAP  (1u << 12)   // 4096


// ----- hash 工具 -------------------------------------------------
// 指针 hash: Murmur3 finalizer 变体
static inline uint64_t meta_hash_ptr(const void* p)
{
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}
// 字符串 hash: FNV-1a 64
static inline uint64_t meta_hash_str(const char* s)
{
    uint64_t h = 1469598103934665603ULL;
    while (*s) { h ^= (uint8_t)(*s++); h *= 1099511628211ULL; }
    return h;
}
static inline uint64_t meta_pending_hash(const void* mod, const char* name)
{
    return meta_hash_ptr(mod) * 0x9e3779b97f4a7c15ULL + meta_hash_str(name);
}


// =============================================================================
// 三张表 — 开放寻址 hash 表 (线性探测), 负载 0.7 自动翻倍, 仅在 destroy 时整表清空
//
// 空槽判定:  pending: name==NULL   func/khandle: key==NULL (有效句柄不会是 NULL)
// 所有访问都在各自 mutex 下进行; grow 也持锁完成, 因此与 lookup 无竞争。
// 负载恒 < 0.7 => 探测序列里一定有空槽, 查到空槽即未命中, 不会死循环。
// =============================================================================

// ----- pending 表 — (module/library, name) -> meta --------------
typedef struct {
    void*           mod;       // key 的一半
    char*           name;      // key 的一半; strdup 持有; NULL = 空槽
    kernel_meta_t*  meta;
    bool            owns_meta; // true=本条目拥有 meta(destroy 时 free); false=别名(dual-reg), 不 free
} meta_pending_ent_t;
static meta_pending_ent_t* g_pending       = NULL;
static size_t              g_pending_cap   = 0;   // 2 的幂
static int                 g_pending_count = 0;
static pthread_mutex_t     g_pending_lock  = PTHREAD_MUTEX_INITIALIZER;

// ----- func 表 — CUfunction -> meta -----------------------------
typedef struct {
    CUfunction      key;     // NULL = 空槽
    kernel_meta_t*  meta;
} meta_func_ent_t;
static meta_func_ent_t* g_func       = NULL;
static size_t           g_func_cap   = 0;
static int              g_func_count = 0;
static pthread_mutex_t  g_func_lock  = PTHREAD_MUTEX_INITIALIZER;

// ----- khandle 表 — CUkernel -> meta ----------------------------
typedef struct {
    CUkernel        key;     // NULL = 空槽
    kernel_meta_t*  meta;
} meta_khandle_ent_t;
static meta_khandle_ent_t* g_khandle       = NULL;
static size_t              g_khandle_cap   = 0;
static int                 g_khandle_count = 0;
static pthread_mutex_t     g_khandle_lock  = PTHREAD_MUTEX_INITIALIZER;

// ----- "no meta" 日志频率控制 (定长即可, 满了就停打, 正好静音) ----
static struct {
    CUfunction f;
} g_nometa_seen[META_NOMETA_LOG_MAX];
static int             g_nometa_seen_count = 0;
static pthread_mutex_t g_nometa_lock = PTHREAD_MUTEX_INITIALIZER;


// ----- grow helpers (必须持对应锁调用) --------------------------
// cap==0 时分配 init_cap; 否则负载 > 0.7 时翻倍并重哈希。返回 0 成功 / -1 分配失败。
static int meta_pending_grow(void)
{
    if (g_pending_cap == 0) {
        g_pending = (meta_pending_ent_t*)calloc(META_PENDING_INIT_CAP, sizeof(*g_pending));
        if (!g_pending) return -1;
        g_pending_cap = META_PENDING_INIT_CAP;
        return 0;
    }
    if ((size_t)(g_pending_count + 1) * 10 <= g_pending_cap * 7) return 0;
    size_t ncap = g_pending_cap << 1;
    meta_pending_ent_t* nt = (meta_pending_ent_t*)calloc(ncap, sizeof(*nt));
    if (!nt) return -1;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < g_pending_cap; ++i) {
        if (!g_pending[i].name) continue;
        size_t j = meta_pending_hash(g_pending[i].mod, g_pending[i].name) & mask;
        while (nt[j].name) j = (j + 1) & mask;
        nt[j] = g_pending[i];                  // 连 strdup 指针一起搬, 所有权转移
    }
    free(g_pending);
    g_pending = nt;
    g_pending_cap = ncap;
    LOG_I("pending table grew -> cap=%zu (count=%d)", g_pending_cap, g_pending_count);
    return 0;
}

static int meta_func_grow(void)
{
    if (g_func_cap == 0) {
        g_func = (meta_func_ent_t*)calloc(META_FUNC_INIT_CAP, sizeof(*g_func));
        if (!g_func) return -1;
        g_func_cap = META_FUNC_INIT_CAP;
        return 0;
    }
    if ((size_t)(g_func_count + 1) * 10 <= g_func_cap * 7) return 0;
    size_t ncap = g_func_cap << 1;
    meta_func_ent_t* nt = (meta_func_ent_t*)calloc(ncap, sizeof(*nt));
    if (!nt) return -1;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < g_func_cap; ++i) {
        if (!g_func[i].key) continue;
        size_t j = meta_hash_ptr(g_func[i].key) & mask;
        while (nt[j].key) j = (j + 1) & mask;
        nt[j] = g_func[i];
    }
    free(g_func);
    g_func = nt;
    g_func_cap = ncap;
    LOG_I("func table grew -> cap=%zu (count=%d)", g_func_cap, g_func_count);
    return 0;
}

static int meta_khandle_grow(void)
{
    if (g_khandle_cap == 0) {
        g_khandle = (meta_khandle_ent_t*)calloc(META_KHANDLE_INIT_CAP, sizeof(*g_khandle));
        if (!g_khandle) return -1;
        g_khandle_cap = META_KHANDLE_INIT_CAP;
        return 0;
    }
    if ((size_t)(g_khandle_count + 1) * 10 <= g_khandle_cap * 7) return 0;
    size_t ncap = g_khandle_cap << 1;
    meta_khandle_ent_t* nt = (meta_khandle_ent_t*)calloc(ncap, sizeof(*nt));
    if (!nt) return -1;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < g_khandle_cap; ++i) {
        if (!g_khandle[i].key) continue;
        size_t j = meta_hash_ptr(g_khandle[i].key) & mask;
        while (nt[j].key) j = (j + 1) & mask;
        nt[j] = g_khandle[i];
    }
    free(g_khandle);
    g_khandle = nt;
    g_khandle_cap = ncap;
    LOG_I("khandle table grew -> cap=%zu (count=%d)", g_khandle_cap, g_khandle_count);
    return 0;
}


// =============================================================================
// init / destroy
// =============================================================================

void hook_cubin_meta_init(void)
{
    pthread_mutex_lock(&g_pending_lock);
    (void)meta_pending_grow();
    pthread_mutex_unlock(&g_pending_lock);

    pthread_mutex_lock(&g_func_lock);
    (void)meta_func_grow();
    pthread_mutex_unlock(&g_func_lock);

    pthread_mutex_lock(&g_khandle_lock);
    (void)meta_khandle_grow();
    pthread_mutex_unlock(&g_khandle_lock);

    LOG_I("meta init (hash tables): pending_cap=%zu func_cap=%zu khandle_cap=%zu",
          g_pending_cap, g_func_cap, g_khandle_cap);
}

void hook_cubin_meta_destroy(void)
{
    // ★ 先置关闭标志, 再释放任何 meta。此后每个 launch/lookup hook 入口检查到它,
    //   会 passthrough 而不触碰 meta / done_evt, 避免 use-after-free。
    //
    //   ⚠ 残留窗口 (已知, 可接受): 某线程可能在标志置位【前】调 func_lookup 拿到有效
    //   meta 指针, 随后 stall; destroy 置位并 free 该 meta; 线程恢复后仍用已释放指针。
    //   flag-at-lookup 把窗口缩到极小, 但不彻底关闭。彻底关闭需对 meta 引用计数 /
    //   epoch 回收 (更大改动)。当前契约: destroy 只在进程退出的 destructor 里跑,
    //   此时 CUDA 已在拆除、应用不再发起新 launch, 故该窗口在实践中不触发。
    //   若将来引入"运行期按 module 卸载 meta", 必须先上引用计数, 不能只靠本标志。
    __atomic_store_n(&g_meta_shutting_down, 1, __ATOMIC_RELEASE);

    // pending 表是 meta 的 owner; func/khandle 只持引用。
    pthread_mutex_lock(&g_pending_lock);
    int freed = 0;
    if (g_pending) {
        for (size_t i = 0; i < g_pending_cap; ++i) {
            if (!g_pending[i].name) continue;
            // 只有 owner 条目 free meta; 别名条目(dual-reg)跳过, 防 double free
            if (g_pending[i].meta && g_pending[i].owns_meta) {
                kernel_meta_t* m = g_pending[i].meta;
                // 反插桩: 释放每段按需 malloc 的 patched_blocks (NULL 安全, free(NULL) no-op).
                //   只在 owner 处执行一次, 与 free(meta) 同源, 不会 double free.
                for (uint32_t si = 0; si < m->num_segs; ++si) {
                    free(m->segs[si].patched_blocks);
                    m->segs[si].patched_blocks = NULL;
                }
                // ★ 动态 segs: 先 free 每段的 patched_blocks (上面), 再 free segs 数组本身,
                //   最后 free(meta)。顺序不能反 (free(segs) 后就不能再读 segs[si])。
                free(m->segs);
                m->segs = NULL;
                // ★ 释放异步解密的完成 event (NULL 安全). 由 launch.c 实现
                //   (那里有 real_cuEventDestroy).
                if (m->done_evt) {
                    hook_cubin_launch_destroy_event(m->done_evt);
                    m->done_evt = NULL;
                    m->evt_valid = 0;
                }
                pthread_mutex_destroy(&m->lock);
                free(m);
                freed++;
            }
            free(g_pending[i].name);
        }
        free(g_pending);
        g_pending = NULL;
    }
    g_pending_cap = 0;
    g_pending_count = 0;
    pthread_mutex_unlock(&g_pending_lock);

    pthread_mutex_lock(&g_func_lock);
    free(g_func);
    g_func = NULL;
    g_func_cap = 0;
    g_func_count = 0;
    pthread_mutex_unlock(&g_func_lock);

    pthread_mutex_lock(&g_khandle_lock);
    free(g_khandle);
    g_khandle = NULL;
    g_khandle_cap = 0;
    g_khandle_count = 0;
    pthread_mutex_unlock(&g_khandle_lock);

    pthread_mutex_lock(&g_nometa_lock);
    g_nometa_seen_count = 0;
    pthread_mutex_unlock(&g_nometa_lock);

    LOG_I("meta destroy: freed %d kernel_meta_t", freed);
}


// =============================================================================
// pending 表
// =============================================================================

static void pending_add_impl(void* mod, const char* name, kernel_meta_t* m, bool owns)
{
    if (!mod || !name || !m) {
        LOG_W("pending_add: NULL arg (mod=%p name=%p meta=%p)", mod, name, (void*)m);
        return;
    }

    pthread_mutex_lock(&g_pending_lock);

    if (meta_pending_grow() != 0) {
        LOG_E("pending: alloc failed (cap=%zu count=%d), cannot add '%s'",
              g_pending_cap, g_pending_count, name);
        pthread_mutex_unlock(&g_pending_lock);
        return;
    }

    size_t mask = g_pending_cap - 1;
    size_t i = meta_pending_hash(mod, name) & mask;
    for (;;) {
        if (!g_pending[i].name) {                 // 空槽 -> 插入
            char* dup = strdup(name);
            if (!dup) {
                LOG_E("pending: strdup failed, cannot add '%s'", name);
                break;
            }
            g_pending[i].mod  = mod;
            g_pending[i].name = dup;
            g_pending[i].meta = m;
            g_pending[i].owns_meta = owns;
            g_pending_count++;
            break;
        }
        if (g_pending[i].mod == mod && strcmp(g_pending[i].name, name) == 0) {
            // 同 key -> 覆盖 (后注册赢, 保留旧语义)
            if (g_pending[i].meta != m) {
                LOG_W("pending: dup (mod=%p name='%s') old_meta=%p new=%p; overwriting",
                      mod, name, (void*)g_pending[i].meta, (void*)m);
            }
            g_pending[i].meta = m;
            break;
        }
        i = (i + 1) & mask;
    }

    pthread_mutex_unlock(&g_pending_lock);
}

// 公开接口: 拥有所有权的注册 (destroy 时 free meta)
void hook_cubin_pending_add(void* mod, const char* name, kernel_meta_t* m)
{
    pending_add_impl(mod, name, m, true);
}

// 公开接口: 别名注册 (dual-register 用 — 把同一 meta 挂到第二个 key 下供 lookup;
//   destroy 时不 free, 由 owner 条目负责, 防 double free)
void hook_cubin_pending_add_alias(void* mod, const char* name, kernel_meta_t* m)
{
    pending_add_impl(mod, name, m, false);
}

kernel_meta_t* hook_cubin_pending_lookup(void* mod, const char* name)
{
    if (!mod || !name) return NULL;

    kernel_meta_t* r = NULL;
    pthread_mutex_lock(&g_pending_lock);
    if (g_pending_cap) {
        size_t mask = g_pending_cap - 1;
        size_t i = meta_pending_hash(mod, name) & mask;
        for (;;) {
            if (!g_pending[i].name) break;        // 空槽 -> 未命中
            if (g_pending[i].mod == mod && strcmp(g_pending[i].name, name) == 0) {
                r = g_pending[i].meta;
                break;
            }
            i = (i + 1) & mask;
        }
    }
    pthread_mutex_unlock(&g_pending_lock);
    return r;
}


// =============================================================================
// func 表
// =============================================================================

void hook_cubin_func_register(CUfunction f, kernel_meta_t* m)
{
    if (!f || !m) return;

    pthread_mutex_lock(&g_func_lock);

    if (meta_func_grow() != 0) {
        LOG_E("func: alloc failed (cap=%zu count=%d), cannot register f=%p",
              g_func_cap, g_func_count, f);
        pthread_mutex_unlock(&g_func_lock);
        return;
    }

    size_t mask = g_func_cap - 1;
    size_t i = meta_hash_ptr(f) & mask;
    for (;;) {
        if (!g_func[i].key) {                     // 空槽 -> 插入
            g_func[i].key  = f;
            g_func[i].meta = m;
            g_func_count++;
            break;
        }
        if (g_func[i].key == f) {                 // 同 key -> 覆盖
            if (g_func[i].meta != m) {
                LOG_W("func: dup (f=%p) old_meta=%p new=%p; overwriting",
                      f, (void*)g_func[i].meta, (void*)m);
            }
            g_func[i].meta = m;
            break;
        }
        i = (i + 1) & mask;
    }

    pthread_mutex_unlock(&g_func_lock);
}

kernel_meta_t* hook_cubin_func_lookup(CUfunction f)
{
    if (!f) return NULL;
    // ★ 关闭中: 返回 NULL, 让所有 launch hook 走 m==NULL 的 passthrough 分支,
    //   绝不把已可能被释放的 meta 指针交出去 (防 use-after-free)。
    if (__atomic_load_n(&g_meta_shutting_down, __ATOMIC_ACQUIRE)) return NULL;

    kernel_meta_t* r = NULL;
    pthread_mutex_lock(&g_func_lock);
    if (g_func_cap) {
        size_t mask = g_func_cap - 1;
        size_t i = meta_hash_ptr(f) & mask;
        for (;;) {
            if (!g_func[i].key) break;
            if (g_func[i].key == f) {
                r = g_func[i].meta;
                break;
            }
            i = (i + 1) & mask;
        }
    }
    pthread_mutex_unlock(&g_func_lock);
    return r;
}


// =============================================================================
// khandle 表
// =============================================================================

void hook_cubin_khandle_register(CUkernel k, kernel_meta_t* m)
{
    if (!k || !m) return;

    pthread_mutex_lock(&g_khandle_lock);

    if (meta_khandle_grow() != 0) {
        LOG_E("khandle: alloc failed (cap=%zu count=%d), cannot register k=%p",
              g_khandle_cap, g_khandle_count, k);
        pthread_mutex_unlock(&g_khandle_lock);
        return;
    }

    size_t mask = g_khandle_cap - 1;
    size_t i = meta_hash_ptr(k) & mask;
    for (;;) {
        if (!g_khandle[i].key) {
            g_khandle[i].key  = k;
            g_khandle[i].meta = m;
            g_khandle_count++;
            break;
        }
        if (g_khandle[i].key == k) {
            if (g_khandle[i].meta != m) {
                LOG_W("khandle: dup (k=%p) old_meta=%p new=%p; overwriting",
                      k, (void*)g_khandle[i].meta, (void*)m);
            }
            g_khandle[i].meta = m;
            break;
        }
        i = (i + 1) & mask;
    }

    pthread_mutex_unlock(&g_khandle_lock);
}

kernel_meta_t* hook_cubin_khandle_lookup(CUkernel k)
{
    if (!k) return NULL;
    if (__atomic_load_n(&g_meta_shutting_down, __ATOMIC_ACQUIRE)) return NULL;  // ★ 关闭中

    kernel_meta_t* r = NULL;
    pthread_mutex_lock(&g_khandle_lock);
    if (g_khandle_cap) {
        size_t mask = g_khandle_cap - 1;
        size_t i = meta_hash_ptr(k) & mask;
        for (;;) {
            if (!g_khandle[i].key) break;
            if (g_khandle[i].key == k) {
                r = g_khandle[i].meta;
                break;
            }
            i = (i + 1) & mask;
        }
    }
    pthread_mutex_unlock(&g_khandle_lock);
    return r;
}

// =============================================================================
// "no meta" 日志频率控制
// =============================================================================

int hook_cubin_nometa_should_log(CUfunction f)
{
    if (!f) return 0;

    int should = 0;
    pthread_mutex_lock(&g_nometa_lock);
    for (int i = 0; i < g_nometa_seen_count; ++i) {
        if (g_nometa_seen[i].f == f) {
            pthread_mutex_unlock(&g_nometa_lock);
            return 0;
        }
    }
    if (g_nometa_seen_count < META_NOMETA_LOG_MAX) {
        g_nometa_seen[g_nometa_seen_count++].f = f;
        should = 1;
    }
    pthread_mutex_unlock(&g_nometa_lock);
    return should;
}


// =============================================================================
// 调试 dump
// =============================================================================

void hook_cubin_meta_dump_stats(void)
{
    pthread_mutex_lock(&g_pending_lock);
    int p = g_pending_count;
    pthread_mutex_unlock(&g_pending_lock);

    pthread_mutex_lock(&g_func_lock);
    int f = g_func_count;
    pthread_mutex_unlock(&g_func_lock);

    pthread_mutex_lock(&g_khandle_lock);
    int k = g_khandle_count;
    pthread_mutex_unlock(&g_khandle_lock);

    LOG_I("meta tables: pending=%d  func=%d  khandle=%d", p, f, k);
}