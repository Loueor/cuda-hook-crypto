// =============================================================================
// hook_common.h
//
// 整套 hook 库的共享基础设施接口:
//   - CUDA driver API 类型定义 (不依赖 cuda.h, 二进制兼容)
//   - 全局配置结构 (从环境变量加载)
//   - 统一日志接口 (LOG_E/W/I/D 宏)
//   - 共享 hook 状态 (重入保护、libcuda 句柄、dlsym)
//   - CPU AES-GCM (分 1GB 块, 支持 uint64_t len)
//   - Per-call nonce 派生
//   - 全局统计
//   - 初始化/清理入口
//
// 各模块 (hook_copy.c / hook_cubin_*.c / hook_dispatch.c) 都 include 这一份头。
//
// 使用约定:
//   每个 .c 文件顶部 (在 #include 之后) 必须定义:
//     #define LOG_MODULE     "COPY"        // 字符串前缀
//     #define LOG_MODULE_BIT LOG_MODULE_COPY  // 用于 HOOK_LOG_MODULES 位 mask
//   然后就可以用 LOG_E("foo=%d", x) 之类的宏。
// =============================================================================

#ifndef HOOK_COMMON_H
#define HOOK_COMMON_H

#define _GNU_SOURCE
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// ─────────────────────────────────────────────────────────────────
// CUDA Driver API 类型 (自己 typedef, 避免直接依赖 cuda.h)
// ─────────────────────────────────────────────────────────────────
typedef int      CUresult;
typedef int      CUdriverProcAddressQueryResult;
typedef int      CUstreamCaptureStatus;
typedef int      CUgraphNodeType;
typedef int      CUfunction_attribute;
typedef uint64_t cuuint64_t;
typedef void*    CUdeviceptr;
typedef void*    CUstream;
typedef void*    CUevent;
typedef void*    CUmodule;
typedef void*    CUfunction;
typedef void*    CUlibrary;
typedef void*    CUkernel;
typedef void*    CUgraph;
typedef void*    CUgraphExec;
typedef void*    CUgraphNode;
typedef void*    CUcontext;

typedef struct { char bytes[16]; } CUuuid;

// CUDA pointer memory type 常量 (cuPointerGetAttribute 用)
#define CU_POINTER_ATTRIBUTE_MEMORY_TYPE 2
#define CU_MEMORYTYPE_HOST    0x01
#define CU_MEMORYTYPE_DEVICE  0x02
#define CU_MEMORYTYPE_ARRAY   0x03
#define CU_MEMORYTYPE_UNIFIED 0x04

// event 常量 (cuEventCreate flags)
#define CU_EVENT_DISABLE_TIMING          0x2

// stream / graph 常量
#define CU_STREAM_CAPTURE_STATUS_NONE    0
#define CU_GRAPH_NODE_TYPE_KERNEL        0
#define CU_GRAPH_NODE_TYPE_MEMCPY        1
#define CU_GRAPH_NODE_TYPE_CHILD_GRAPH   4
#define CU_FUNC_ATTRIBUTE_BINARY_VERSION 6


// ─────────────────────────────────────────────────────────────────
// 日志等级与模块位 mask
// ─────────────────────────────────────────────────────────────────
typedef enum {
    LOG_LEVEL_ERROR = 0,
    LOG_LEVEL_WARN  = 1,
    LOG_LEVEL_INFO  = 2,
    LOG_LEVEL_DEBUG = 3,
} hook_log_level_t;

typedef enum {
    LOG_MODULE_COMMON = 0x01,
    LOG_MODULE_COPY   = 0x02,
    LOG_MODULE_CUBIN  = 0x04,
    LOG_MODULE_ALL    = 0x07,
} hook_log_module_t;


// ─────────────────────────────────────────────────────────────────
// 全局配置 (load_config 从环境变量解析一次, 之后只读)
// ─────────────────────────────────────────────────────────────────
typedef struct {
    // 主开关
    bool passthrough;          // HOOK_PASSTHROUGH

    // 模块开关
    bool enable_copy;          // HOOK_ENABLE_COPY     (默认 true)
    bool enable_cubin;         // HOOK_ENABLE_CUBIN    (默认 true)

    // 加解密开关 (拦截但是否真做 GCM)
    bool encrypt_copy;         // HOOK_ENCRYPT_COPY    (默认 true)
    bool encrypt_cubin;        // HOOK_ENCRYPT_CUBIN   (默认 true)
    bool copy_fail_closed;     // enforced true; 加密失败禁止明文回退

    // 日志
    hook_log_level_t  log_level;       // HOOK_LOG_LEVEL  (默认 WARN)
    uint32_t          log_modules;     // HOOK_LOG_MODULES 位 mask
    char              log_file[256];   // HOOK_LOG_FILE: ""=stderr, "auto"=per-thread, "<path>"=global file
    bool              log_per_thread;  // 派生 (log_file == "auto" 时为 true)

    // cubin 专用
    int               target_sm;       // HOOK_TARGET_SM    (默认 0 = 不过滤)
    char              dump_v2_path[256]; // HOOK_DUMP_V2_PATH (默认空)
    bool              encrypt_vllm_only; // HOOK_ENCRYPT_VLLM_ONLY (默认 false; 只加密 _ZN4vllm 前缀的 kernel)

    // 诊断/修正开关 — 各模块也各自 getenv (load.c / dbg.c); 这里集中存一份, 仅供 SUMMARY 显示.
    //   解析规则照搬模块: 存在且首字符非 '0' 即为开 (注意跟 env_bool 不同, "off"/"false" 也算开).
    bool              fix_gpu_text;     // HOOK_FIX_GPU_TEXT  (load 后修正 driver 改写的 .text)
    bool              diff_load_noencrypt;     // HOOK_DIFF_LOAD_NOENCRYPT (旧名 HOOK_DIFF_RELOC): 不加密, load 后比明文
    bool              diff_before_launch;      // HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT: 不加密, launch 前比明文
    bool              debug_diff;       // HOOK_DEBUG_DIFF    (launch 时 dump+diff GPU 字节, 慢)
     // ── DUMP 系列诊断 env (仅 SUMMARY 显示原始值; 真实生效判定在各模块内部) ──
    char              dump_kernel_match[256];  // HOOK_DUMP_KERNEL_MATCH
    char              dump_dir[256];           // HOOK_DUMP_DIR
    char              dump_func[256];          // HOOK_DUMP_FUNC
    char              dump_off[64];            // HOOK_DUMP_OFF (原始字符串, 不解析)
    char              dump_len[64];            // HOOK_DUMP_LEN (原始字符串, 不解析)
    char              stats_dir[256];          // HOOK_STATS_DIR
} hook_config_t;

extern hook_config_t g_hook_cfg;   // 由 hook_common_init 填充


// ─────────────────────────────────────────────────────────────────
// 日志接口 — 各模块通过 LOG_E/W/I/D 宏使用
// ─────────────────────────────────────────────────────────────────
void hook_log(hook_log_level_t level,
              uint32_t          module_bit,
              const char*       module_name,
              const char*       file, int line,
              const char*       fmt, ...) __attribute__((format(printf, 6, 7)));

// 这些宏要求每个 .c 顶部定义 LOG_MODULE (字符串) 和 LOG_MODULE_BIT (枚举值)
#define LOG_E(...) hook_log(LOG_LEVEL_ERROR, (uint32_t)LOG_MODULE_BIT, LOG_MODULE, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_W(...) hook_log(LOG_LEVEL_WARN,  (uint32_t)LOG_MODULE_BIT, LOG_MODULE, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_I(...) hook_log(LOG_LEVEL_INFO,  (uint32_t)LOG_MODULE_BIT, LOG_MODULE, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_D(...) hook_log(LOG_LEVEL_DEBUG, (uint32_t)LOG_MODULE_BIT, LOG_MODULE, __FILE__, __LINE__, __VA_ARGS__)


// ─────────────────────────────────────────────────────────────────
// 共享 hook 状态
// ─────────────────────────────────────────────────────────────────

// 重入保护: 每个 hook 函数顶部检查 if (g_in_hook) → 直接 passthrough
//   (TLS, fork 后子线程会重置为 0)
extern __thread int g_in_hook;

// 真实 dlsym (绕过 LD_PRELOAD 的 dlsym 自身)
typedef void* (*hook_dlsym_func_t)(void*, const char*);
extern hook_dlsym_func_t hook_real_dlsym;

// 用 hook_real_dlsym + libcuda 句柄解析符号; 返回 NULL 表示找不到
void* hook_resolve_cuda_symbol(const char* sym);


// ─────────────────────────────────────────────────────────────────
// CPU AES-GCM (分 1GB 块, 支持 uint64_t len)
//
//   encrypt:  in-place, len 字节; nonce 12 字节; tag_out 16 字节
//             成功返回 true
//
//   decrypt:  in-place 解密 + 验证 tag
//             返回 1 = 明文还原 & tag 验证通过
//             返回 0 = tag 不匹配 (此时 data 内容可能已被部分覆写,
//                                 业务层应丢弃)
//             返回 -1 = OpenSSL API 错误
// ─────────────────────────────────────────────────────────────────
bool hook_cpu_aes_gcm_encrypt(uint8_t* data, uint64_t len,
                               const uint8_t* key, const uint8_t* nonce,
                               uint8_t tag_out[16]);

// Out-of-place form used by HtoD: application plaintext is read directly and
// the hidden pinned staging slot receives ciphertext only.
bool hook_cpu_aes_gcm_encrypt_to(const uint8_t* src, uint8_t* dst, uint64_t len,
                                  const uint8_t* key, const uint8_t* nonce,
                                  uint8_t tag_out[16]);

int hook_cpu_aes_gcm_decrypt(uint8_t* data, uint64_t len,
                              const uint8_t* key, const uint8_t* nonce,
                              const uint8_t tag[16]);


// ─────────────────────────────────────────────────────────────────
// Per-call nonce 派生
//   prefix8: 8 字节固定前缀 (每个模块自选, e.g. "COPYNONC", "SASSNONC")
//   后 4 字节由全局原子 counter 递增
// ─────────────────────────────────────────────────────────────────
void hook_derive_nonce(uint8_t out12[12], const uint8_t prefix8[8]);


// ─────────────────────────────────────────────────────────────────
// 全局统计 (各模块自己 atomic add, hook_dump_summary 一次性 dump)
// ─────────────────────────────────────────────────────────────────
typedef struct {
    // DISPATCH (Phase 2+)
    uint64_t dispatch_symbols_registered;   // 各模块注册了多少 hook 符号
    uint64_t dispatch_dlsym_calls;          // 我们 dlsym 被调用的总次数
    uint64_t dispatch_cugetproc_calls;      // cuGetProcAddress 被调用的总次数
    uint64_t dispatch_replacements;         // 实际命中注册表的次数 (符号被替换)

    // COPY
    uint64_t copy_htod_count;
    uint64_t copy_htod_bytes;
    uint64_t copy_dtoh_count;
    uint64_t copy_dtoh_bytes;
    uint64_t copy_passthrough_count;     // 因 ENABLE/ENCRYPT 关闭走 passthrough
    uint64_t copy_encrypt_failed;
    uint64_t copy_decrypt_failed;
    uint64_t copy_auth_failed;
    uint64_t copy_plaintext_fallback;    // 安全模式下应恒为 0
    uint64_t copy_context_poisoned;
    uint64_t copy_context_fail_fast;
    uint64_t copy_host_pool_quarantined;
    uint64_t copy_device_pool_quarantined;
    uint64_t copy_direction_unknown;
    uint64_t copy_ptds_observed;
    uint64_t copy_ptsz_observed;
    uint64_t copy_2d_observed;
    uint64_t copy_3d_observed;
    uint64_t copy_async_submitted;
    uint64_t copy_async_completed;
    uint64_t copy_async_failed;
    uint64_t copy_async_inflight_peak;
    uint64_t copy_pinned_pool_acquires;
    uint64_t copy_pinned_pool_reuses;
    uint64_t copy_pinned_pool_grows;
    uint64_t copy_pinned_pool_releases;
    uint64_t copy_pinned_pool_trims;
    uint64_t copy_pinned_pool_exhausted;
    uint64_t copy_pinned_pool_peak_bytes;
    uint64_t copy_pinned_pool_peak_slots;
    uint64_t copy_device_pool_acquires;
    uint64_t copy_device_pool_reuses;
    uint64_t copy_device_pool_grows;
    uint64_t copy_device_pool_releases;
    uint64_t copy_device_pool_trims;
    uint64_t copy_device_pool_exhausted;
    uint64_t copy_device_pool_peak_bytes;
    uint64_t copy_device_pool_peak_slots;
    uint64_t copy_timing_samples;
    uint64_t copy_timing_init_ns;
    uint64_t copy_timing_host_stage_ns;
    uint64_t copy_timing_cpu_encrypt_ns;
    uint64_t copy_timing_htod_ns;
    uint64_t copy_timing_gpu_decrypt_ns;
    uint64_t copy_htod_pipeline_calls;
    uint64_t copy_htod_pipeline_bytes;
    uint64_t copy_htod_pipeline_total_ns;
    uint64_t copy_htod_pipeline_cpu_encrypt_ns;
    uint64_t copy_htod_pipeline_wait_ns;
    uint64_t copy_dtoh_timing_samples;
    uint64_t copy_dtoh_timing_init_ns;
    uint64_t copy_dtoh_timing_gpu_stage_ns;
    uint64_t copy_dtoh_timing_gpu_encrypt_ns;
    uint64_t copy_dtoh_timing_host_pool_ns;
    uint64_t copy_dtoh_timing_pcie_ns;
    uint64_t copy_dtoh_timing_cpu_decrypt_ns;
    uint64_t copy_dtoh_timing_host_commit_ns;
    uint64_t copy_dtoh_timing_host_copy_ns;
    uint64_t copy_dtoh_timing_host_scrub_ns;
    uint64_t copy_htod_bucket_samples[4];
    uint64_t copy_htod_bucket_host_stage_ns[4];
    uint64_t copy_htod_bucket_cpu_encrypt_ns[4];
    uint64_t copy_htod_bucket_pcie_ns[4];
    uint64_t copy_htod_bucket_gpu_decrypt_ns[4];
    uint64_t copy_dtoh_bucket_samples[4];
    uint64_t copy_dtoh_bucket_gpu_stage_ns[4];
    uint64_t copy_dtoh_bucket_gpu_encrypt_ns[4];
    uint64_t copy_dtoh_bucket_host_pool_ns[4];
    uint64_t copy_dtoh_bucket_pcie_ns[4];
    uint64_t copy_dtoh_bucket_cpu_decrypt_ns[4];
    uint64_t copy_dtoh_bucket_host_commit_ns[4];
    uint64_t copy_dtoh_bucket_host_copy_ns[4];
    uint64_t copy_dtoh_bucket_host_scrub_ns[4];

    // CUDA Graph memcpy protection (PCIe host<->device nodes)
    uint64_t graph_copy_add_seen;
    uint64_t graph_copy_set_seen;
    uint64_t graph_copy_protected_exec;
    uint64_t graph_copy_launches;
    uint64_t graph_copy_htod;
    uint64_t graph_copy_dtoh;
    uint64_t graph_copy_rejected;
    uint64_t graph_copy_exec_updates_rejected;
    uint64_t graph_uva_nodes_scanned;
    uint64_t graph_uva_args_examined;
    uint64_t graph_uva_mapped_hits;
    uint64_t graph_uva_managed_hits;
    uint64_t graph_uva_host_vmm_hits;
    uint64_t graph_uva_attr_hits;
    uint64_t graph_uva_reservations;
    uint64_t graph_uva_unscannable;
    uint64_t graph_uva_exec_plans;
    uint64_t graph_uva_first_replays;
    uint64_t graph_uva_rejected;
    uint64_t graph_uva_node_sets;
    uint64_t graph_uva_exec_sets;
    uint64_t graph_uva_exec_updates;

    // CUBIN
    uint64_t cubin_modules_loaded;
    uint64_t cubin_kernels_encrypted;
    uint64_t cubin_bytes_encrypted;
    uint64_t cubin_decrypt_first_triggers;
    uint64_t cubin_decrypt_first_metas;
    uint64_t cubin_decrypt_oob_triggers;
    uint64_t cubin_decrypt_oob_metas;
    uint64_t cubin_launch_hits_cached;
    uint64_t cubin_launch_nometa;
    uint64_t cubin_capture_defers;
    uint64_t cubin_graphs_instantiated;
    uint64_t cubin_passthrough_loads;
    uint64_t cubin_launch_app;        // ★ 经 cuLaunch* 入口时 g_in_hook==0:应用真实 launch
    uint64_t cubin_launch_internal;   // ★ 经入口时 g_in_hook==1:hook 自发(fix dump/poke、解密
} hook_stats_t;

extern hook_stats_t g_hook_stats;


// ─────────────────────────────────────────────────────────────────
// 每个被拦 CUDA API 的"真实调用次数" (per-call, 在 HOOK_cuXxx 入口 atomic add).
// 注意区别: 上面 DISPATCH 段统计的是"符号被解析/替换"的次数; 这里是"函数真正
// 被调用"的次数. 用途: 看 vLLM 到底走哪条加载/launch 路径 (Module vs Library,
// 直接 launch vs CUDA graph), 而那正是和 torch.logspace repro 的差异所在.
// 加新 API: enum 加一项 + g_api_names[] 加一行 + 在对应 HOOK_cuXxx 入口加
//           HOOK_API_HIT(HOOK_API_xxx);  SUMMARY 自动循环打印, 无需改打印代码.
// ─────────────────────────────────────────────────────────────────
typedef enum {
    HOOK_API_cuModuleLoadData = 0,
    HOOK_API_cuModuleLoadDataEx,
    HOOK_API_cuModuleLoad,
    HOOK_API_cuLibraryLoadData,
    HOOK_API_cuLibraryLoadFromFile,
    HOOK_API_cuModuleGetFunction,
    HOOK_API_cuLibraryGetKernel,
    HOOK_API_cuKernelGetFunction,
    HOOK_API_cuLibraryGetUnifiedFunction,
    HOOK_API_cuLaunchKernel,
    HOOK_API_cuLaunchKernelEx,
    HOOK_API_cuLaunchCooperativeKernel,
    HOOK_API_cuGraphInstantiate,
    HOOK_API_cuGraphInstantiateWithFlags,
    HOOK_API_cuGraphInstantiateWithParams,
    HOOK_API_cuGraphLaunch,
    HOOK_API__MAX
} hook_api_id_t;

extern uint64_t          g_api_calls[HOOK_API__MAX];
extern const char* const g_api_names[HOOK_API__MAX];

#define HOOK_API_HIT(id) __atomic_fetch_add(&g_api_calls[(id)], 1, __ATOMIC_RELAXED)
  // Dump SUMMARY 到指定 stream + 带 reason tag + 时间戳.
    // 可被多次调用 (例如 SIGUSR1 handler). 没有 dedup guard.
void hook_dump_summary_to(FILE* out, const char* reason);
 
// 由 hook_main destructor / signal handler 调用 (内部原子去重, 只 dump 一次)
void hook_dump_summary(void);


// ─────────────────────────────────────────────────────────────────
// 初始化/清理 — 由 hook_main constructor 调用
// ─────────────────────────────────────────────────────────────────
void hook_common_init(void);   // 加载 env, init log, dlsym 解析, dlopen libcuda
void hook_common_fini(void);   // 关闭 log 文件等


#ifdef __cplusplus
}
#endif

#endif // HOOK_COMMON_H
