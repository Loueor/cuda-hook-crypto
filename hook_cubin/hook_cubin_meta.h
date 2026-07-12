// =============================================================================
// hook_cubin_meta.h — kernel 加密 metadata 表管理
//
// 用三张表把 cubin 解析结果与 CUDA driver 句柄关联起来:
//
//   1) pending_table : (CUmodule/CUlibrary, kernel_name) → kernel_meta_t*
//        cuModuleLoadData / cuLibraryLoadData 时填. 还没拿到 CUfunction 句柄.
//
//   2) func_table    : CUfunction → kernel_meta_t*
//        cuModuleGetFunction 拿到 CUfunction 后建. 是 cuLaunchKernel 的查询路径.
//
//   3) khandle_table : CUkernel → kernel_meta_t*
//        cuLibraryGetKernel (CUDA 12+ Library API) 路径专用. 后续 cuKernelGetFunction
//        把它升级成 CUfunction 后再进 func_table.
//
// 这一层只管"表"; 解密本身在 Phase 6 里实现.
// =============================================================================

#ifndef HOOK_CUBIN_META_H
#define HOOK_CUBIN_META_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#include "hook_cubin_parser.h"   // 用 MAX_CALLEES_PER_KERNEL

#ifdef __cplusplus
extern "C" {
#endif

// CUDA 类型 forward declarations (避免依赖 cuda.h)
typedef void* CUfunction;
typedef void* CUkernel;


// ─────────────────────────────────────────────────────────────────
// 反插桩 (de-instrument) — 见下方说明
//
// 背景: driver 在 load 时会扫描每条 SASS 指令, 若某条 16B 指令满足
//   byte[0]==0x92 && (byte[1]&0x0f)==0x09 && (byte[9]&0x70)==0x30
//   就把整条指令替换掉 (插桩). AES-GCM 加密后的密文是伪随机的, 每个 16B
//   块有约 1/32768 概率恰好长成这个触发态, 一旦被 driver 改写, launch 时
//   读回解密就会 TAG MISMATCH.
//
// 方案: 加密 (算完 tag) 后, 扫描密文, 把触发态的块做可逆变形 (bit6 清 0,
//   110→010, 不再触发); 记下这些块在【段内】的字节偏移. 解密时 (GHASH 前)
//   照偏移把 bit6 置回 1 (010→110) 还原成真密文, GHASH 才能得到一致的 tag.
//
// 上限: 单段平均触发数 = 段内块数/32768 ≪ 1, 32 是天文级保险丝. 超限的段
//   回退 passthrough (不加密该 kernel) + LOG_E, 绝不让 load 崩.
//
// 存储: patched_blocks 是【按需 malloc】的指针 (不是定长数组), 只有真正
//   含变形块的段才分配 (绝大多数段 num_patched==0, 指针保持 NULL, 零开销).
//   所有权: pending 表是 meta 的 owner, meta_destroy 时对每段 free 非 NULL 的
//   patched_blocks (见 hook_cubin_meta.c). 加密端 malloc, 见 hook_cubin_load.c.
// ─────────────────────────────────────────────────────────────────
#define MAX_PATCHED_BLOCKS_PER_SEG  32

// ─────────────────────────────────────────────────────────────────
// crypto_segment_t — 一个"非 reloc 连续段"的加密元数据
//
// 一个 kernel 的 .text 因 reloc 被打散, 每段独立做 AES-GCM.
// ─────────────────────────────────────────────────────────────────
typedef struct {
    uint32_t  offset;        // 相对 .text 起始的字节偏移
    uint32_t  length;        // 字节数
    uint8_t   nonce[12];     // 每段独立 nonce
    uint8_t   tag[16];       // GCM 认证 tag

    // ── 反插桩变形记录 (de-instrument) ──
    // 加密后被变形 (bit6 清 0) 的 16B 块, 在【本段内】的字节偏移 (16 的倍数).
    // 解密端 GHASH 前照此把 bit6 置回 1 还原. num_patched==0 时解密端整段跳过.
    //   patched_blocks: 按需 malloc(num_patched * 4); 无变形块时为 NULL.
    //   所有权归 owner meta, 由 hook_cubin_meta_destroy 释放.
    uint32_t* patched_blocks;
    uint32_t  num_patched;
} crypto_segment_t;


// ─────────────────────────────────────────────────────────────────
// kernel_meta_t — 一个 kernel 的全部加密元数据
// ─────────────────────────────────────────────────────────────────
struct kernel_meta_s;
typedef struct kernel_meta_s kernel_meta_t;

struct kernel_meta_s {
    char              name[KERNEL_NAME_MAX];

    uint32_t          code_size;                                  // .text 总字节数
    // ★ 动态分配 (不再定长 64): 按 kernel 实际段数 malloc。
    //   段数上界 = num_relocs + 1 (reloc 是洞, 洞之间夹着段)。load.c 按此分配。
    //   segs_cap = 已分配容量, num_segs = 实际填入段数。
    //   所有权: meta 的 owner (pending 表 owns_meta 条目)。释放顺序见
    //   hook_cubin_meta_destroy: 先逐段 free patched_blocks, 再 free(segs), 再 free(meta)。
    crypto_segment_t* segs;          // malloc(segs_cap * sizeof); 不分段时为 NULL
    uint32_t          segs_cap;      // 已分配容量 (段数)
    uint32_t          num_segs;

    int               decrypted;                                  // 0 = 未解密, 1 = 已 enqueue 解密
    pthread_mutex_t   lock;

    // ── ★ 异步解密的 GPU 侧完成信号 (event) ──
    //   解密不再靠 host cuStreamSynchronize 排序; 而是: 解密 kernel 全部 enqueue
    //   到【专用解密流】后 cuEventRecord(done_evt, decrypt_stream); 每个 launch
    //   入口 (含 decrypted==1 缓存命中) 在真正 launch 前对【自己的 launch 流】
    //   做 cuStreamWaitEvent(launch_stream, done_evt) —— 纯 GPU 侧依赖, host 不阻塞.
    //   evt_valid/done_evt 可见性: 生产者 record 后 __atomic_store(evt_valid,1,RELEASE);
    //   消费者 __atomic_load ACQUIRE 命中后才读 done_evt.
    //   所有权: 与 meta 同生命周期, hook_cubin_meta_destroy 里 cuEventDestroy.
    void*             done_evt;      // CUevent (void*); NULL = 尚未创建
    int               evt_valid;     // 0 = done_evt 未 record; 1 = 已 record 可等待

    // cuModuleGetFunction 时填入 (可能 NULL)
    CUfunction        func_handle;

    // export-table trick 拿到的 GPU .text 起始地址 (Phase 5/6 用)
    void*             gpu_addr;

    // 直接 callee 的 meta 指针 (做闭包解密时遍历)
    kernel_meta_t*    callees[MAX_CALLEES_PER_KERNEL];
    uint32_t          num_callees;
};


// ─────────────────────────────────────────────────────────────────
// 模块初始化 / 清理
// ─────────────────────────────────────────────────────────────────

// 一次性初始化所有锁 (其他模块 init 之后调用即可)
void hook_cubin_meta_init(void);

// ★ 由 hook_cubin_launch.c 实现 (那里持有 real_cuEventDestroy). meta_destroy 对
//   每个 owner meta 调一次, 释放 done_evt. evt==NULL 时 no-op.
void hook_cubin_launch_destroy_event(void* done_evt);

// 释放所有 kernel_meta_t 与表项. 通常进程退出前调用.
void hook_cubin_meta_destroy(void);

// ★ 是否正在关闭 (meta_destroy 已开始). launch/lookup hook 入口用它决定
//   是否 passthrough, 防 use-after-free. 见 meta.c 的 g_meta_shutting_down.
int hook_cubin_meta_is_shutting_down(void);


// ─────────────────────────────────────────────────────────────────
// pending 表 — (module/library, kernel_name) → meta
//   cuModuleLoadData 时填; cuModuleGetFunction 时消费.
// ─────────────────────────────────────────────────────────────────

// 注册 (module_or_lib, name) → meta. 注意:
//   - 调用方持有 meta 的所有权 (calloc 出来传进来), 表存指针.
//   - 重复 (module, name) 会被覆盖 (后注册的赢).
void hook_cubin_pending_add(void* module_or_lib,
                             const char* name,
                             kernel_meta_t* meta);
void hook_cubin_pending_add_alias(void* mod, const char* name, kernel_meta_t* m); 
// 查 (module_or_lib, name). 未命中返回 NULL.
kernel_meta_t* hook_cubin_pending_lookup(void* module_or_lib,
                                          const char* name);


// ─────────────────────────────────────────────────────────────────
// func 表 — CUfunction → meta
//   cuModuleGetFunction 拿到 CUfunction 后建.
// ─────────────────────────────────────────────────────────────────

void hook_cubin_func_register(CUfunction f, kernel_meta_t* meta);
kernel_meta_t* hook_cubin_func_lookup(CUfunction f);


// ─────────────────────────────────────────────────────────────────
// khandle 表 — CUkernel → meta
//   cuLibraryGetKernel (CUDA 12 Library API) 路径用.
// ─────────────────────────────────────────────────────────────────

void hook_cubin_khandle_register(CUkernel k, kernel_meta_t* meta);
kernel_meta_t* hook_cubin_khandle_lookup(CUkernel k);


// ─────────────────────────────────────────────────────────────────
// GPU 地址解析 (cuGetExportTable + 内部 GetFuncAddr trick)
//
// driver 内部有一张 ToolsModule export table, 偏移 0x138 处放着
// CUresult (*)(CUfunction, uint64_t*) 函数 — 给定 CUfunction 返回该 kernel
// 在 GPU 显存里 .text 段的物理起始地址.
//
// 这个 trick driver 570.x 验证过. 主版本换了可能要重新找偏移.
// 没拿到时返回 0, 调用方按"暂时拿不到" fallback.
// ─────────────────────────────────────────────────────────────────

// 在 ctor 里调一次. 解析 real_cuGetExportTable, 然后懒初始化 GetFuncAddr 内部指针.
// 失败也无所谓, 后续调用会返回 0.
void hook_cubin_meta_resolve_export_table(void);

// 拿一个 kernel 在 GPU 上的 .text 起始地址. 0 表示拿不到.
uint64_t hook_cubin_get_gpu_func_addr(CUfunction f);


// ─────────────────────────────────────────────────────────────────
// 工具: 限制 "no meta" 日志频率 (per-CUfunction 只报告一次)
// ─────────────────────────────────────────────────────────────────

// 返回 1 = 这次需要打 log; 返回 0 = 这个 CUfunction 已经打过了, 别再刷
int hook_cubin_nometa_should_log(CUfunction f);


// ─────────────────────────────────────────────────────────────────
// 调试 dump
// ─────────────────────────────────────────────────────────────────

void hook_cubin_meta_dump_stats(void);


#ifdef __cplusplus
}
#endif

#endif // HOOK_CUBIN_META_H