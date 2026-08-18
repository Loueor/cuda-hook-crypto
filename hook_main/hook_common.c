// =============================================================================
// hook_common.c — 共享基础设施实现
// =============================================================================

#include "hook_common.h"

#include <dlfcn.h>
#include <unistd.h>
#include <string.h>
#include <strings.h>      // strcasecmp
#include <stdlib.h>
#include <stdarg.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <openssl/evp.h>
#include <openssl/rand.h>   // RAND_bytes: 每进程随机 nonce 前缀

// patch 模块计数 (SUMMARY 显示用). extern 声明避免最底层 common 反向 include
// 上层 cubin 头. 实现在 hook_cubin_patch.c.
extern int hook_cubin_patch_count(void);

#define LOG_MODULE     "COMMON"
#define LOG_MODULE_BIT LOG_MODULE_COMMON


// =============================================================================
// 全局状态
// =============================================================================

hook_config_t       g_hook_cfg        = {0};
hook_stats_t        g_hook_stats      = {0};

// 每个被拦 CUDA API 的调用次数 (enum / HOOK_API_HIT 宏在 hook_common.h).
// 名字用 designated initializer, 顺序跟 enum 自动对齐.
uint64_t g_api_calls[HOOK_API__MAX] = {0};
const char* const g_api_names[HOOK_API__MAX] = {
    [HOOK_API_cuModuleLoadData]             = "cuModuleLoadData",
    [HOOK_API_cuModuleLoadDataEx]           = "cuModuleLoadDataEx",
    [HOOK_API_cuModuleLoad]                 = "cuModuleLoad",
    [HOOK_API_cuLibraryLoadData]            = "cuLibraryLoadData",
    [HOOK_API_cuLibraryLoadFromFile]        = "cuLibraryLoadFromFile",
    [HOOK_API_cuModuleGetFunction]          = "cuModuleGetFunction",
    [HOOK_API_cuLibraryGetKernel]           = "cuLibraryGetKernel",
    [HOOK_API_cuKernelGetFunction]          = "cuKernelGetFunction",
    [HOOK_API_cuLibraryGetUnifiedFunction]  = "cuLibraryGetUnifiedFunction",
    [HOOK_API_cuLaunchKernel]               = "cuLaunchKernel",
    [HOOK_API_cuLaunchKernelEx]             = "cuLaunchKernelEx",
    [HOOK_API_cuLaunchCooperativeKernel]    = "cuLaunchCooperativeKernel",
    [HOOK_API_cuGraphInstantiate]           = "cuGraphInstantiate",
    [HOOK_API_cuGraphInstantiateWithFlags]  = "cuGraphInstantiateWithFlags",
    [HOOK_API_cuGraphInstantiateWithParams] = "cuGraphInstantiateWithParams",
    [HOOK_API_cuGraphLaunch]                = "cuGraphLaunch",
};
hook_dlsym_func_t   hook_real_dlsym   = NULL;
__thread int        g_in_hook         = 0;

static void* g_libcuda_handle = NULL;


// =============================================================================
// 日志输出: 同时支持 stderr / 全局文件 / per-thread 文件
// =============================================================================

static FILE*           g_log_global_file    = NULL;

// per-thread 模式: 每个 (pid, tid) 一个 /tmp/hook_pid<P>_tid<T>.log
static __thread FILE*  g_log_tls_file       = NULL;
static __thread pid_t  g_log_tls_pid        = 0;
static __thread pid_t  g_log_tls_tid        = 0;
static __thread int    g_log_tls_failed     = 0;

static pid_t hook_gettid(void)
{
    return (pid_t)syscall(SYS_gettid);
}

static const char* level_str(hook_log_level_t lv)
{
    switch (lv) {
        case LOG_LEVEL_ERROR: return "ERROR";
        case LOG_LEVEL_WARN:  return "WARN ";
        case LOG_LEVEL_INFO:  return "INFO ";
        case LOG_LEVEL_DEBUG: return "DEBUG";
    }
    return "?    ";
}

// 取得本线程应该写入的 log 文件 (NULL = 不写文件, 只 stderr)
static FILE* get_log_file(void)
{
    // 1. per-thread 模式
    if (g_hook_cfg.log_per_thread) {
        pid_t cur_pid = getpid();
        pid_t cur_tid = hook_gettid();

        // fork 检测: pid 变了说明在子进程, 旧 fd 实际还能用但要换新文件名
        if (g_log_tls_file
            && g_log_tls_pid == cur_pid
            && g_log_tls_tid == cur_tid) {
            return g_log_tls_file;
        }
        if (g_log_tls_failed) return NULL;
        if (g_log_tls_file) {
            fclose(g_log_tls_file);
            g_log_tls_file = NULL;
        }

        char path[512];
        snprintf(path, sizeof(path), "/tmp/hook_pid%d_tid%d.log",
                 (int)cur_pid, (int)cur_tid);
        g_log_tls_file = fopen(path, "a");
        if (!g_log_tls_file) {
            g_log_tls_failed = 1;
            return NULL;
        }
        setvbuf(g_log_tls_file, NULL, _IOLBF, 0);   // 行缓冲, crash 时尽量不丢
        g_log_tls_pid = cur_pid;
        g_log_tls_tid = cur_tid;

        // 首次写入: header
        time_t now = time(NULL);
        struct tm tm_buf;
        localtime_r(&now, &tm_buf);
        char tbuf[64];
        strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M:%S", &tm_buf);
        fprintf(g_log_tls_file,
                "──── log opened pid=%d tid=%d at %s ────\n",
                (int)cur_pid, (int)cur_tid, tbuf);
        return g_log_tls_file;
    }

    // 2. 全局文件模式
    if (g_log_global_file) return g_log_global_file;

    // 3. fallback: 只写 stderr
    return NULL;
}

void hook_log(hook_log_level_t level,
              uint32_t          module_bit,
              const char*       module_name,
              const char*       file, int line,
              const char*       fmt, ...)
{
    // 过滤: 等级
    if ((int)level > (int)g_hook_cfg.log_level) return;

    // 过滤: 模块
    if (!(module_bit & g_hook_cfg.log_modules)) return;

    // 格式化 body
    char body[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(body, sizeof(body), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof(body)) n = (int)sizeof(body) - 1;

    pid_t pid = getpid();
    pid_t tid = hook_gettid();

    // 写日志文件 (如配置了 file)
    FILE* lf = get_log_file();
    if (lf) {
        fprintf(lf, "[%s][%s][pid=%d tid=%d] %s",
                level_str(level), module_name, (int)pid, (int)tid, body);
        if (n == 0 || body[n - 1] != '\n') fputc('\n', lf);
        // 行缓冲已经自动 flush 了
    }

    // 同时写 stderr:
    //   - ERROR/WARN 永远写 (生产可见)
    //   - INFO/DEBUG 仅当没有 log 文件 或 用户没要求文件输出时
    bool stderr_echo = (level <= LOG_LEVEL_WARN) || (lf == NULL);
    if (stderr_echo) {
        fprintf(stderr, "[HOOK %s/%s pid=%d tid=%d] %s",
                level_str(level), module_name, (int)pid, (int)tid, body);
        if (n == 0 || body[n - 1] != '\n') fputc('\n', stderr);
        fflush(stderr);
    }

    (void)file; (void)line;   // 当前格式不带 source location; 留着方便后续扩展
}


// =============================================================================
// 环境变量解析
// =============================================================================

static bool env_bool(const char* name, bool default_value)
{
    const char* v = getenv(name);
    if (!v || !*v) return default_value;
    if (!strcmp(v, "0") || !strcasecmp(v, "false")
        || !strcasecmp(v, "off") || !strcasecmp(v, "no"))
        return false;
    return true;
}

// load.c / dbg.c 里几个诊断开关的解析规则: 存在、非空、首字符非 '0' 即为开.
// 注意跟 env_bool 不同 — 这个把 "off"/"false" 也算开. 这里照搬, 保证 SUMMARY
// 显示的值和那些模块的实际行为完全一致.
static bool env_flag_loose(const char* name)
{
    const char* e = getenv(name);
    return (e && e[0] && e[0] != '0');
}

static int env_int(const char* name, int default_value)
{
    const char* v = getenv(name);
    return (v && *v) ? atoi(v) : default_value;
}

static hook_log_level_t env_log_level(void)
{
    const char* v = getenv("HOOK_LOG_LEVEL");
    if (!v || !*v) return LOG_LEVEL_WARN;
    if (!strcasecmp(v, "error")) return LOG_LEVEL_ERROR;
    if (!strcasecmp(v, "warn"))  return LOG_LEVEL_WARN;
    if (!strcasecmp(v, "info"))  return LOG_LEVEL_INFO;
    if (!strcasecmp(v, "debug")) return LOG_LEVEL_DEBUG;
    // 也认数字
    int n = atoi(v);
    if (n >= 0 && n <= 3) return (hook_log_level_t)n;
    return LOG_LEVEL_WARN;
}

static uint32_t env_log_modules(void)
{
    const char* v = getenv("HOOK_LOG_MODULES");
    if (!v || !*v) return (uint32_t)LOG_MODULE_ALL;

    uint32_t mask = 0;
    char buf[256];
    strncpy(buf, v, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    char* save = NULL;
    char* tok = strtok_r(buf, ", ", &save);
    while (tok) {
        if      (!strcasecmp(tok, "common")) mask |= LOG_MODULE_COMMON;
        else if (!strcasecmp(tok, "copy"))   mask |= LOG_MODULE_COPY;
        else if (!strcasecmp(tok, "cubin"))  mask |= LOG_MODULE_CUBIN;
        else if (!strcasecmp(tok, "all"))    mask |= LOG_MODULE_ALL;
        tok = strtok_r(NULL, ", ", &save);
    }
    return mask ? mask : (uint32_t)LOG_MODULE_ALL;
}

static void load_config(void)
{
    g_hook_cfg.passthrough    = env_bool("HOOK_PASSTHROUGH",   false);
    g_hook_cfg.enable_copy    = env_bool("HOOK_ENABLE_COPY",   true);
    g_hook_cfg.enable_cubin   = env_bool("HOOK_ENABLE_CUBIN",  true);
    g_hook_cfg.encrypt_copy   = env_bool("HOOK_ENCRYPT_COPY",  true);
    g_hook_cfg.encrypt_cubin  = env_bool("HOOK_ENCRYPT_CUBIN", true);
    g_hook_cfg.copy_fail_closed = true;  // security invariant, not user-disableable

    g_hook_cfg.log_level      = env_log_level();
    g_hook_cfg.log_modules    = env_log_modules();

    const char* lf = getenv("HOOK_LOG_FILE");
    if (lf && *lf) {
        if (!strcmp(lf, "stderr") || !strcmp(lf, "-")) {
            // 显式要求只写 stderr: log_file 留空 (因为"未设"现在已改成落地文件)
            g_hook_cfg.log_file[0] = '\0';
        } else {
            strncpy(g_hook_cfg.log_file, lf, sizeof(g_hook_cfg.log_file) - 1);
            if (!strcmp(lf, "auto")) {
                g_hook_cfg.log_per_thread = true;
            }
        }
    } else {
        // 默认: 落到当前工作目录的 per-pid 文件 ./hook_<pid>.log.
        //   (以前默认只写 stderr; 改成文件方便事后 grep. CWD 不可写会自动回退 stderr.
        //    多进程各写各的 pid 文件, 不互相覆盖. 想恢复只写 stderr: HOOK_LOG_FILE=stderr)
        snprintf(g_hook_cfg.log_file, sizeof(g_hook_cfg.log_file),
                 "hook_%d.log", (int)getpid());
    }

    // HARDCODED: 默认 sm_89 (RTX 4080 SUPER 等). 用 HOOK_TARGET_SM env 覆盖.
    // TODO: 后续改成调 cuDeviceGetAttribute() 自动探测当前 GPU 的 SM.
    g_hook_cfg.target_sm = env_int("HOOK_TARGET_SM", 0);
    g_hook_cfg.encrypt_vllm_only = env_bool("HOOK_ENCRYPT_VLLM_ONLY", false);
    const char* dv = getenv("HOOK_DUMP_V2_PATH");
    if (dv && *dv) {
        strncpy(g_hook_cfg.dump_v2_path, dv,
                sizeof(g_hook_cfg.dump_v2_path) - 1);
    }

    // 诊断/修正开关 (与 load.c / dbg.c 同规则解析; 仅用于 SUMMARY 显示, 模块那边各自照常 getenv)
    g_hook_cfg.fix_gpu_text = env_flag_loose("HOOK_FIX_GPU_TEXT");
    g_hook_cfg.diff_load_noencrypt = env_flag_loose("HOOK_DIFF_LOAD_NOENCRYPT")
                                  || env_flag_loose("HOOK_DIFF_RELOC");   // 兼容旧名
    g_hook_cfg.diff_before_launch  = env_flag_loose("HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT");
    g_hook_cfg.debug_diff   = env_flag_loose("HOOK_DEBUG_DIFF");
    // DUMP 系列: 存原始 env 值, 仅供 SUMMARY 显示 (生效判定在模块内, 不在这里复刻)
    #define COPY_ENV(field, name) do {                          \
        const char* _v = getenv(name);                          \
        if (_v && _v[0]) {                                      \
            strncpy(g_hook_cfg.field, _v, sizeof(g_hook_cfg.field) - 1); \
            g_hook_cfg.field[sizeof(g_hook_cfg.field) - 1] = '\0'; \
        } else {                                               \
            g_hook_cfg.field[0] = '\0';                        \
        }                                                      \
    } while (0)

    COPY_ENV(dump_kernel_match, "HOOK_DUMP_KERNEL_MATCH");
    COPY_ENV(dump_dir,          "HOOK_DUMP_DIR");
    COPY_ENV(dump_func,         "HOOK_DUMP_FUNC");
    COPY_ENV(dump_off,          "HOOK_DUMP_OFF");
    COPY_ENV(dump_len,          "HOOK_DUMP_LEN");
    COPY_ENV(stats_dir,         "HOOK_STATS_DIR");
    #undef COPY_ENV
}

static void open_global_log_file(void)
{
    if (!g_hook_cfg.log_file[0])         return;
    if (g_hook_cfg.log_per_thread)       return;   // per-thread 模式不用 global

    g_log_global_file = fopen(g_hook_cfg.log_file, "a");
    if (g_log_global_file) {
        setvbuf(g_log_global_file, NULL, _IOLBF, 0);
    } else {
        fprintf(stderr,
                "[HOOK] WARN: cannot open log file '%s', fallback to stderr\n",
                g_hook_cfg.log_file);
    }
}


// =============================================================================
// dlsym 解析 (绕过 LD_PRELOAD 的 dlsym 自身)
// =============================================================================

static void init_dlsym(void)
{
    void* h = dlopen("libc.so.6", RTLD_LAZY);
    if (!h) h = dlopen("libdl.so.2", RTLD_LAZY);
    if (!h) {
        fprintf(stderr, "[HOOK] FATAL: cannot dlopen libc.so.6 / libdl.so.2\n");
        exit(1);
    }
    // GLIBC_2.2.5: x86_64 glibc 上 dlsym 的标准版本号
    hook_real_dlsym = (hook_dlsym_func_t)dlvsym(h, "dlsym", "GLIBC_2.2.5");
    if (!hook_real_dlsym) {
        fprintf(stderr, "[HOOK] FATAL: cannot resolve real dlsym via dlvsym\n");
        exit(1);
    }
}


// =============================================================================
// libcuda 句柄 & 符号解析
// =============================================================================

static void open_libcuda(void)
{
    g_libcuda_handle = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!g_libcuda_handle) {
        fprintf(stderr,
                "[HOOK] FATAL: cannot dlopen libcuda.so.1: %s\n", dlerror());
        exit(1);
    }
}

void* hook_resolve_cuda_symbol(const char* sym)
{
    if (!g_libcuda_handle || !sym) return NULL;
    if (hook_real_dlsym) {
        return hook_real_dlsym(g_libcuda_handle, sym);
    }
    return dlsym(g_libcuda_handle, sym);
}


// =============================================================================
// CPU AES-128-GCM (分 1GB 块, 支持 uint64_t len)
//
// 原理: 同一个 EVP_CIPHER_CTX 上分多次 Update, 数学等价于单次大 Update,
//       绕过 EVP_*Update 的 int inl 上限 (~2GB-1).
// =============================================================================

#define GCM_CHUNK_BYTES  (1ULL << 30)   // 1 GB

typedef struct hook_cpu_gcm_tls_s {
    EVP_CIPHER_CTX* encrypt;
    EVP_CIPHER_CTX* decrypt;
} hook_cpu_gcm_tls_t;

static pthread_key_t g_cpu_gcm_tls_key;
static pthread_once_t g_cpu_gcm_tls_once = PTHREAD_ONCE_INIT;
static int g_cpu_gcm_tls_ready;

static void cpu_gcm_tls_destroy(void* opaque)
{
    hook_cpu_gcm_tls_t* tls = (hook_cpu_gcm_tls_t*)opaque;
    if (!tls) return;
    EVP_CIPHER_CTX_free(tls->encrypt);
    EVP_CIPHER_CTX_free(tls->decrypt);
    free(tls);
}

static void cpu_gcm_tls_init(void)
{
    g_cpu_gcm_tls_ready =
        (pthread_key_create(&g_cpu_gcm_tls_key, cpu_gcm_tls_destroy) == 0);
}

static EVP_CIPHER_CTX* cpu_gcm_tls_ctx(bool encrypt)
{
    pthread_once(&g_cpu_gcm_tls_once, cpu_gcm_tls_init);
    if (!g_cpu_gcm_tls_ready) return NULL;
    hook_cpu_gcm_tls_t* tls = pthread_getspecific(g_cpu_gcm_tls_key);
    if (!tls) {
        tls = calloc(1, sizeof(*tls));
        if (!tls || pthread_setspecific(g_cpu_gcm_tls_key, tls) != 0) {
            free(tls);
            return NULL;
        }
    }
    EVP_CIPHER_CTX** selected = encrypt ? &tls->encrypt : &tls->decrypt;
    if (!*selected) *selected = EVP_CIPHER_CTX_new();
    if (*selected && !EVP_CIPHER_CTX_reset(*selected)) return NULL;
    return *selected;
}

bool hook_cpu_aes_gcm_encrypt_to(const uint8_t* src, uint8_t* dst, uint64_t len,
                                  const uint8_t* key, const uint8_t* nonce,
                                  uint8_t tag_out[16])
{
    if ((!src || !dst) && len) return false;
    EVP_CIPHER_CTX* ctx = cpu_gcm_tls_ctx(true);
    if (!ctx) return false;

    if (!EVP_EncryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, NULL, NULL) ||
        !EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL) ||
        !EVP_EncryptInit_ex(ctx, NULL, NULL, key, nonce)) {
        return false;
    }

    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > GCM_CHUNK_BYTES) ? GCM_CHUNK_BYTES : (len - off);
        int outl = 0;
        if (!EVP_EncryptUpdate(ctx, dst + off, &outl,
                               src + off, (int)cs)) {
            return false;
        }
        off += (uint64_t)outl;
    }

    uint8_t fbuf[16];   // CTR/GCM 模式 Final 不产生输出, 这个 buffer 不会被写
    int finl = 0;
    bool ok = EVP_EncryptFinal_ex(ctx, fbuf, &finl) &&
              EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag_out);
    return ok;
}

bool hook_cpu_aes_gcm_encrypt(uint8_t* data, uint64_t len,
                               const uint8_t* key, const uint8_t* nonce,
                               uint8_t tag_out[16])
{
    return hook_cpu_aes_gcm_encrypt_to(data, data, len, key, nonce, tag_out);
}

int hook_cpu_aes_gcm_decrypt(uint8_t* data, uint64_t len,
                              const uint8_t* key, const uint8_t* nonce,
                              const uint8_t tag[16])
{
    EVP_CIPHER_CTX* ctx = cpu_gcm_tls_ctx(false);
    if (!ctx) return -1;

    if (!EVP_DecryptInit_ex(ctx, EVP_aes_128_gcm(), NULL, NULL, NULL) ||
        !EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL) ||
        !EVP_DecryptInit_ex(ctx, NULL, NULL, key, nonce)) {
        return -1;
    }

    uint64_t off = 0;
    while (off < len) {
        uint64_t cs = (len - off > GCM_CHUNK_BYTES) ? GCM_CHUNK_BYTES : (len - off);
        int outl = 0;
        if (!EVP_DecryptUpdate(ctx, data + off, &outl,
                                data + off, (int)cs)) {
            return -1;
        }
        off += (uint64_t)outl;
    }

    EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, (void*)tag);
    uint8_t fbuf[16];
    int finl = 0;
    int rc = EVP_DecryptFinal_ex(ctx, fbuf, &finl);
    return (rc > 0) ? 1 : 0;
}


// =============================================================================
// Per-call nonce 派生
// =============================================================================

static uint64_t g_nonce_counter = 0;   // 全局原子 counter, 跨模块共享

// ─────────────────────────────────────────────────────────────────
// nonce 布局 (设计 2: 随机前缀 + 大计数器)
//
//   nonce (12 字节) = [4 字节每进程随机前缀] + [8 字节全局递增计数器]
//
// 背景 (为什么改): 旧布局是 [8 字节固定前缀]+[4 字节计数器]。固定前缀对同一模块
//   恒定, 不提供唯一性; 真正唯一的只有 4 字节计数器 = 2^32 有效空间。key 长命
//   (= 推理服务寿命, 不轮换) 场景下, 2^32 次加密后计数器回绕 → (key,nonce) 重用
//   → AES-GCM 认证性崩溃 (可恢复 H、伪造 tag)。
//
// 新布局解决:
//   - 进程内唯一: 8 字节全局原子计数器 = 2^64 空间, 以任何现实频率都【永不回绕】
//     (每秒千万次也要跑约 5800 万年), 物理上不重复。
//   - 跨进程/多 worker 共用同一 key 时不撞: 4 字节前缀在【每个进程启动时】用
//     CSPRNG (RAND_bytes) 随机生成一次。不同 worker 进程前缀不同 (2^32 种, 碰撞
//     概率极低), 故即便它们共享同一个 key, nonce 空间也被前缀隔开。
//
// 注意:
//   - 参数 prefix8 现在【只用前若干位做模块区分/日志辨识, 不再决定唯一性】。为保持
//     ABI 兼容 (各模块调用点不改) 仍保留该参数, 但不再依赖它做安全性。实际前缀
//     取自本进程随机 g_nonce_prefix, 与模块无关 (模块间由共享计数器天然错开)。
//   - RAND_bytes 失败按【致命】处理: 绝不退回可预测/全零前缀 (那会制造可预测甚至
//     重复的 nonce)。宁可 abort, 不可用坏前缀继续。
// ─────────────────────────────────────────────────────────────────
static uint8_t         g_nonce_prefix[4];             // 每进程随机, init 一次
static pthread_once_t  g_nonce_prefix_once = PTHREAD_ONCE_INIT;

static void init_nonce_prefix(void)
{
    if (RAND_bytes(g_nonce_prefix, sizeof(g_nonce_prefix)) != 1) {
        // CSPRNG 不可用 = 无法安全生成 nonce 前缀 = 致命。
        fprintf(stderr,
            "[HOOK][FATAL] RAND_bytes failed for nonce prefix — cannot generate "
            "cryptographically safe nonces, aborting to avoid nonce reuse\n");
        fflush(stderr);
        abort();
    }
}

void hook_derive_nonce(uint8_t out12[12], const uint8_t prefix8[8])
{
    (void)prefix8;   // 兼容旧签名; 唯一性不再依赖调用方前缀 (见上方说明)

    // 懒初始化每进程随机前缀 (线程安全, 只跑一次; 即便在 hook_common_init 之前
    // 被调用也安全)。
    pthread_once(&g_nonce_prefix_once, init_nonce_prefix);

    uint64_t cnt = __atomic_fetch_add(&g_nonce_counter, 1, __ATOMIC_RELAXED);

    // [0..3]  = 每进程随机前缀 (跨进程隔离)
    // [4..11] = 8 字节小端计数器 (进程内 2^64 唯一, 永不回绕)
    memcpy(out12, g_nonce_prefix, 4);
    out12[4]  = (uint8_t)( cnt        & 0xFF);
    out12[5]  = (uint8_t)((cnt >>  8) & 0xFF);
    out12[6]  = (uint8_t)((cnt >> 16) & 0xFF);
    out12[7]  = (uint8_t)((cnt >> 24) & 0xFF);
    out12[8]  = (uint8_t)((cnt >> 32) & 0xFF);
    out12[9]  = (uint8_t)((cnt >> 40) & 0xFF);
    out12[10] = (uint8_t)((cnt >> 48) & 0xFF);
    out12[11] = (uint8_t)((cnt >> 56) & 0xFF);
}


// =============================================================================
// 统计 dump
// =============================================================================

// 自适应字节数显示 helper. 输出到调用方提供的 16 字节缓冲区.
// "0 B" / "1.6 KB" / "15.0 MB" 等. 不像 "0.00 MB" 那样把小数据藏成 0.
static void fmt_bytes(uint64_t n, char* out, size_t out_sz)
{
    if (n < 1024ULL) {
        snprintf(out, out_sz, "%lu B", (unsigned long)n);
    } else if (n < 1024ULL * 1024ULL) {
        snprintf(out, out_sz, "%.2f KiB", n / 1024.0);
    } else if (n < 1024ULL * 1024ULL * 1024ULL) {
        snprintf(out, out_sz, "%.2f MiB", n / (1024.0 * 1024.0));
    } else {
        snprintf(out, out_sz, "%.2f GiB", n / (1024.0 * 1024.0 * 1024.0));
    }
}

void hook_dump_summary_to(FILE* out, const char* reason)
{
    if (!out) return;
 
    // 时间戳
    time_t now = time(NULL);
    struct tm tm_buf;
    localtime_r(&now, &tm_buf);
    char tbuf[64];
    strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M:%S", &tm_buf);
 
    fprintf(out,
        "\n"
        "════════════════════ [HOOK SUMMARY pid=%d  reason=%s  time=%s] ════════════════════\n"
        "  config:\n"
        "    passthrough        = %d\n"
        "    enable_copy        = %d   encrypt_copy  = %d   copy_fail_closed = %d\n"
        "    enable_cubin       = %d   encrypt_cubin = %d\n"
        "    log_level          = %s   log_modules   = 0x%x\n"
        "    log_file           = '%s' (per_thread=%d)\n"
        "    target_sm          = %d\n"
        "    encrypt_vllm_only  = %d   (只加密 _ZN4vllm 前缀 kernel; 0=全部)\n"
        "    fix_gpu_text       = %d   (load 后修复 driver 改写的 .text; 慢, 仅调试)\n"
        "    diff_load_noencrypt= %d   diff_before_launch = %d   (不加密诊断: load后比 / launch前比;\n"
        "                                env: HOOK_DIFF_LOAD_NOENCRYPT[旧名 HOOK_DIFF_RELOC] / HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT)\n"
        "    debug_diff         = %d   (launch 时 dump+diff GPU 字节; 很慢, 仅调试)\n"
        "    dump_v2_path       = '%s'\n",
        (int)getpid(), reason ? reason : "?", tbuf,
        g_hook_cfg.passthrough,
        g_hook_cfg.enable_copy,  g_hook_cfg.encrypt_copy,
        g_hook_cfg.copy_fail_closed,
        g_hook_cfg.enable_cubin, g_hook_cfg.encrypt_cubin,
        level_str(g_hook_cfg.log_level), g_hook_cfg.log_modules,
        g_hook_cfg.log_file[0] ? g_hook_cfg.log_file : "(stderr)",
        g_hook_cfg.log_per_thread,
        g_hook_cfg.target_sm,
        g_hook_cfg.encrypt_vllm_only,
        g_hook_cfg.fix_gpu_text,
        g_hook_cfg.diff_load_noencrypt, g_hook_cfg.diff_before_launch,
        g_hook_cfg.debug_diff,
        g_hook_cfg.dump_v2_path[0] ? g_hook_cfg.dump_v2_path : "(none)");
 
    
    fprintf(out,
        "  [DUMP env]  (原始值; 是否生效见各行说明)\n"
        "    HOOK_DUMP_KERNEL_MATCH = '%s'  (精确全名; 需与 DUMP_DIR 同时非空才生效;\n"
        "                                     生效则 load 时把整份明文 fatbin 写盘供离线反汇编)\n"
        "    HOOK_DUMP_DIR          = '%s'  (上面 dump 的输出目录; 空 → 不生效)\n"
        "    HOOK_DUMP_FUNC_<i>     : 精确全名多条 (i 从 0 扫到缺失); 配 HOOK_DUMP_OFF_<i>/\n"
        "                             HOOK_DUMP_LEN_<i> (各条独立 off/len). 读 GPU .text 与\n"
        "                             host(改写后)逐 16B diff. (实际生效条数见 launch 日志)\n"
        "    HOOK_DUMP_WHEN         = '%s'  (launch=首次 launch 抓 after [默认]; load=load 阶段抓)\n"
        "    HOOK_STATS_DIR         = '%s'  (SIGUSR1 stats dump 目录; 空 → ./ 当前工作目录)\n",
        g_hook_cfg.dump_kernel_match[0] ? g_hook_cfg.dump_kernel_match : "(none)",
        g_hook_cfg.dump_dir[0]          ? g_hook_cfg.dump_dir          : "(none)",
        getenv("HOOK_DUMP_WHEN")        ? getenv("HOOK_DUMP_WHEN")     : "launch",
        g_hook_cfg.stats_dir[0]         ? g_hook_cfg.stats_dir         : "(none → ./)");

    {
        int npatch = hook_cubin_patch_count();
        fprintf(out,
            "  [PATCH env]  (CPU 侧定点改写 SASS; 设了任意一条则 cubin 走不加密改写路径)\n"
            "    FUN_NAME_NEEDED_WRITEN_<i> / OFFSET_NEEDED_WRITTEN_<i> / "
            "NEW_HEX_YOU_WANT_TO_WRITE_<i>\n"
            "    active patches = %d  %s\n",
            npatch,
            npatch > 0
              ? "(精确全名匹配; load 时在 copy 改写, 打印 old->new; 越界拒绝)"
              : "(none — 未设 FUN_NAME_NEEDED_WRITEN_0)");
    }

    // [CUKEX env] — cukex 密钥协商 / 原语完整性校验相关 env (primitive / handshake
    //   自己 getenv 干活, 这里独立 getenv 一次仅供显示; 与 HOOK_DUMP_WHEN 同款
    //   "仅 summary 显示" 模式)。GRID/BLOCK 默认 -1 = 让 integrity 自动选。
    {
        const char* gs = getenv("CUKEX_GRID_SIZE");
        const char* bs = getenv("CUKEX_BLOCK_SIZE");
        const char* vk = getenv("CUKEX_VERIFY_KEY");
        const char* hl = getenv("CUKEX_HS_LOG");
        fprintf(out,
            "  [CUKEX env]  (密钥协商 / 完整性校验; 由 cukex 模块读取)\n"
            "    CUKEX_GRID_SIZE   = %-16s (原语校验 GPU grid 维度; -1 = 自动)\n"
            "    CUKEX_BLOCK_SIZE  = %-16s (原语校验 GPU block 维度; -1 = 自动)\n"
            "    CUKEX_VERIFY_KEY  = %-16s (派生密钥后做一次自校验; 1=开)\n"
            "    CUKEX_HS_LOG      = %-16s (打印握手 / 密钥协商过程日志; 1=开)\n",
            (gs && gs[0]) ? gs : "(unset → -1, auto)",
            (bs && bs[0]) ? bs : "(unset → -1, auto)",
            (vk && vk[0]) ? vk : "(unset)",
            (hl && hl[0]) ? hl : "(unset)");
    }

    // [DISPATCH env] — dispatch / dlsym 层的行为开关。这些 env 由 dispatch 模块
    //   内部各自 getenv 干活 (且大多只在首次命中时 LOG_E 打一行), config 结构体
    //   里不落地。这里 dump 时统一临时 getenv 一次, 仅供 SUMMARY 显示原始值,
    //   把"设了但忘了/拼错"的情况一眼暴露出来。判定规则: 首字符 '1' 为开。
    {
        #define SHOW_ENV(name) ({ const char* _v = getenv(name);   \
                                  (_v && _v[0]) ? _v : "(unset)"; })
        fprintf(out,
            "  [DISPATCH env]  (dispatch/dlsym 行为开关; 原始值; 首字符=='1' 生效)\n"
            "    HOOK_NO_REG_REPLACE     = %-7s (需配合 passthrough=1; 跳过注册表符号替换)\n"
            "    HOOK_NO_CGPA_REPLACE    = %-7s (不替换 cuGetProcAddress 自身; 会漏掉后续内部派发)\n"
            "    HOOK_DLSYM_PASSTHRU     = %-7s (dlsym 完全透明, 全不拦; 排障用)\n"
            "    HOOK_DLSYM_PT_CGPA      = %-7s (仅让 cuGetProcAddress* 经 dlsym 透传)\n"
            "    HOOK_DLSYM_MINIMAL      = %-7s (dlsym 最小拦截模式; 未被本版本代码引用, 可能已废弃)\n"
            "    HOOK_SYNC_AFTER_DECRYPT = %-7s (解密后强制同步; 慢, 仅调试正确性; 由 cubin launch 读取)\n"
            "    HOOK_INERT              = %-7s (加载但不注册任何 hook; 仅验证注入链路)\n",
            SHOW_ENV("HOOK_NO_REG_REPLACE"),
            SHOW_ENV("HOOK_NO_CGPA_REPLACE"),
            SHOW_ENV("HOOK_DLSYM_PASSTHRU"),
            SHOW_ENV("HOOK_DLSYM_PT_CGPA"),
            SHOW_ENV("HOOK_DLSYM_MINIMAL"),
            SHOW_ENV("HOOK_SYNC_AFTER_DECRYPT"),
            SHOW_ENV("HOOK_INERT"));
        #undef SHOW_ENV
    }

    fprintf(out,
        "  [DISPATCH]\n"
        "    symbols registered  : %lu\n"
        "    dlsym calls         : %lu\n"
        "    cuGetProc calls     : %lu\n"
        "    symbols replaced    : %lu\n",
        (unsigned long)g_hook_stats.dispatch_symbols_registered,
        (unsigned long)g_hook_stats.dispatch_dlsym_calls,
        (unsigned long)g_hook_stats.dispatch_cugetproc_calls,
        (unsigned long)g_hook_stats.dispatch_replacements);

    fprintf(out, "  [API CALLS]  (每个被拦 CUDA 入口的真实调用次数)\n");
    for (int _i = 0; _i < HOOK_API__MAX; ++_i)
        fprintf(out, "    %-30s : %lu\n",
                g_api_names[_i], (unsigned long)g_api_calls[_i]);
 
    char buf_htod[16], buf_dtoh[16];
    fmt_bytes(g_hook_stats.copy_htod_bytes, buf_htod, sizeof(buf_htod));
    fmt_bytes(g_hook_stats.copy_dtoh_bytes, buf_dtoh, sizeof(buf_dtoh));
    fprintf(out,
        "  [COPY]\n"
        "    HtoD                : %lu calls, %s encrypted\n"
        "    DtoH                : %lu calls, %s encrypted\n"
        "    passthrough         : %lu (env disabled)\n"
        "    crypto failures     : encrypt=%lu decrypt=%lu auth=%lu\n"
        "    plaintext fallback  : %lu (fail-closed mode expects 0)\n"
        "    context fail-stop   : poisoned=%lu fail_fast=%lu quarantined_host=%lu quarantined_device=%lu\n"
        "    direction unknown   : %lu\n"
        "    variant/surface APIs: ptds=%lu ptsz=%lu copy2D=%lu copy3D=%lu\n"
        "    native async       : submitted=%lu completed=%lu failed=%lu inflight_peak=%lu\n"
        "    pinned staging pool : acquires=%lu reuses=%lu grows=%lu releases=%lu trims=%lu exhausted=%lu peak=%lu bytes/%lu slots\n"
        "    device staging pool : acquires=%lu reuses=%lu grows=%lu releases=%lu trims=%lu exhausted=%lu peak=%lu bytes/%lu slots\n"
        "    HtoD timing (ms)    : samples=%lu init=%.3f host_stage=%.3f cpu_encrypt=%.3f pcie_copy=%.3f gpu_decrypt_auth=%.3f\n"
        "    HtoD pipeline       : calls=%lu bytes=%lu total_ms=%.3f cpu_encrypt_ms=%.3f wait_ms=%.3f\n"
        "    DtoH timing (ms)    : samples=%lu init=%.3f gpu_stage=%.3f gpu_encrypt_auth=%.3f host_pool=%.3f pcie_copy=%.3f cpu_decrypt_auth=%.3f host_copy=%.3f host_scrub=%.3f host_commit=%.3f\n",
        (unsigned long)g_hook_stats.copy_htod_count, buf_htod,
        (unsigned long)g_hook_stats.copy_dtoh_count, buf_dtoh,
        (unsigned long)g_hook_stats.copy_passthrough_count,
        (unsigned long)g_hook_stats.copy_encrypt_failed,
        (unsigned long)g_hook_stats.copy_decrypt_failed,
        (unsigned long)g_hook_stats.copy_auth_failed,
        (unsigned long)g_hook_stats.copy_plaintext_fallback,
        (unsigned long)g_hook_stats.copy_context_poisoned,
        (unsigned long)g_hook_stats.copy_context_fail_fast,
        (unsigned long)g_hook_stats.copy_host_pool_quarantined,
        (unsigned long)g_hook_stats.copy_device_pool_quarantined,
        (unsigned long)g_hook_stats.copy_direction_unknown,
        (unsigned long)g_hook_stats.copy_ptds_observed,
        (unsigned long)g_hook_stats.copy_ptsz_observed,
        (unsigned long)g_hook_stats.copy_2d_observed,
        (unsigned long)g_hook_stats.copy_3d_observed,
        (unsigned long)g_hook_stats.copy_async_submitted,
        (unsigned long)g_hook_stats.copy_async_completed,
        (unsigned long)g_hook_stats.copy_async_failed,
        (unsigned long)g_hook_stats.copy_async_inflight_peak,
        (unsigned long)g_hook_stats.copy_pinned_pool_acquires,
        (unsigned long)g_hook_stats.copy_pinned_pool_reuses,
        (unsigned long)g_hook_stats.copy_pinned_pool_grows,
        (unsigned long)g_hook_stats.copy_pinned_pool_releases,
        (unsigned long)g_hook_stats.copy_pinned_pool_trims,
        (unsigned long)g_hook_stats.copy_pinned_pool_exhausted,
        (unsigned long)g_hook_stats.copy_pinned_pool_peak_bytes,
        (unsigned long)g_hook_stats.copy_pinned_pool_peak_slots,
        (unsigned long)g_hook_stats.copy_device_pool_acquires,
        (unsigned long)g_hook_stats.copy_device_pool_reuses,
        (unsigned long)g_hook_stats.copy_device_pool_grows,
        (unsigned long)g_hook_stats.copy_device_pool_releases,
        (unsigned long)g_hook_stats.copy_device_pool_trims,
        (unsigned long)g_hook_stats.copy_device_pool_exhausted,
        (unsigned long)g_hook_stats.copy_device_pool_peak_bytes,
        (unsigned long)g_hook_stats.copy_device_pool_peak_slots,
        (unsigned long)g_hook_stats.copy_timing_samples,
        (double)g_hook_stats.copy_timing_init_ns / 1.0e6,
        (double)g_hook_stats.copy_timing_host_stage_ns / 1.0e6,
        (double)g_hook_stats.copy_timing_cpu_encrypt_ns / 1.0e6,
        (double)g_hook_stats.copy_timing_htod_ns / 1.0e6,
        (double)g_hook_stats.copy_timing_gpu_decrypt_ns / 1.0e6,
        (unsigned long)g_hook_stats.copy_htod_pipeline_calls,
        (unsigned long)g_hook_stats.copy_htod_pipeline_bytes,
        (double)g_hook_stats.copy_htod_pipeline_total_ns / 1.0e6,
        (double)g_hook_stats.copy_htod_pipeline_cpu_encrypt_ns / 1.0e6,
        (double)g_hook_stats.copy_htod_pipeline_wait_ns / 1.0e6,
        (unsigned long)g_hook_stats.copy_dtoh_timing_samples,
        (double)g_hook_stats.copy_dtoh_timing_init_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_gpu_stage_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_gpu_encrypt_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_host_pool_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_pcie_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_cpu_decrypt_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_host_copy_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_host_scrub_ns / 1.0e6,
        (double)g_hook_stats.copy_dtoh_timing_host_commit_ns / 1.0e6);

    fprintf(out,
        "  [GRAPH COPY]\n"
        "    API observed        : add=%lu set=%lu\n"
        "    protected           : exec=%lu launches=%lu HtoD=%lu DtoH=%lu\n"
        "    fail-closed reject  : unsupported=%lu exec_update=%lu\n",
        (unsigned long)g_hook_stats.graph_copy_add_seen,
        (unsigned long)g_hook_stats.graph_copy_set_seen,
        (unsigned long)g_hook_stats.graph_copy_protected_exec,
        (unsigned long)g_hook_stats.graph_copy_launches,
        (unsigned long)g_hook_stats.graph_copy_htod,
        (unsigned long)g_hook_stats.graph_copy_dtoh,
        (unsigned long)g_hook_stats.graph_copy_rejected,
        (unsigned long)g_hook_stats.graph_copy_exec_updates_rejected);

    fprintf(out,
        "  [GRAPH UVA]\n"
        "    scan                : nodes=%lu pointer_args=%lu unscannable=%lu\n"
        "    hits                : mapped=%lu managed=%lu host_vmm=%lu attr=%lu reservations=%lu\n"
        "    lifecycle           : exec_plans=%lu first_replays=%lu node_sets=%lu exec_sets=%lu exec_updates=%lu\n"
        "    fail-closed reject  : %lu\n",
        (unsigned long)g_hook_stats.graph_uva_nodes_scanned,
        (unsigned long)g_hook_stats.graph_uva_args_examined,
        (unsigned long)g_hook_stats.graph_uva_unscannable,
        (unsigned long)g_hook_stats.graph_uva_mapped_hits,
        (unsigned long)g_hook_stats.graph_uva_managed_hits,
        (unsigned long)g_hook_stats.graph_uva_host_vmm_hits,
        (unsigned long)g_hook_stats.graph_uva_attr_hits,
        (unsigned long)g_hook_stats.graph_uva_reservations,
        (unsigned long)g_hook_stats.graph_uva_exec_plans,
        (unsigned long)g_hook_stats.graph_uva_first_replays,
        (unsigned long)g_hook_stats.graph_uva_node_sets,
        (unsigned long)g_hook_stats.graph_uva_exec_sets,
        (unsigned long)g_hook_stats.graph_uva_exec_updates,
        (unsigned long)g_hook_stats.graph_uva_rejected);

    static const char* copy_bucket_names[4] = {
        "<=4KiB", "<=1MiB", "<=16MiB", ">16MiB"
    };
    for (int b = 0; b < 4; ++b) {
        uint64_t hn = g_hook_stats.copy_htod_bucket_samples[b];
        if (hn) {
            fprintf(out,
                "      HtoD bucket %-7s n=%lu avg_ms: host_stage=%.6f cpu_encrypt=%.6f pcie=%.6f gpu_decrypt_auth=%.6f\n",
                copy_bucket_names[b], (unsigned long)hn,
                (double)g_hook_stats.copy_htod_bucket_host_stage_ns[b] / 1.0e6 / hn,
                (double)g_hook_stats.copy_htod_bucket_cpu_encrypt_ns[b] / 1.0e6 / hn,
                (double)g_hook_stats.copy_htod_bucket_pcie_ns[b] / 1.0e6 / hn,
                (double)g_hook_stats.copy_htod_bucket_gpu_decrypt_ns[b] / 1.0e6 / hn);
        }
        uint64_t dn = g_hook_stats.copy_dtoh_bucket_samples[b];
        if (dn) {
            fprintf(out,
                "      DtoH bucket %-7s n=%lu avg_ms: gpu_stage=%.6f gpu_encrypt_auth=%.6f host_pool=%.6f pcie=%.6f cpu_decrypt_auth=%.6f host_copy=%.6f host_scrub=%.6f host_commit=%.6f\n",
                copy_bucket_names[b], (unsigned long)dn,
                (double)g_hook_stats.copy_dtoh_bucket_gpu_stage_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_gpu_encrypt_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_host_pool_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_pcie_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_cpu_decrypt_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_host_copy_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_host_scrub_ns[b] / 1.0e6 / dn,
                (double)g_hook_stats.copy_dtoh_bucket_host_commit_ns[b] / 1.0e6 / dn);
        }
    }
 
    char buf_cubin[16];
    fmt_bytes(g_hook_stats.cubin_bytes_encrypted, buf_cubin, sizeof(buf_cubin));
    fprintf(out,
        "  [CUBIN]\n"
        "    modules loaded      : %lu\n"
        "    kernels encrypted   : %lu (%s of .text)\n"
        "    decrypt FIRST       : %lu triggers, %lu metas decrypted\n"
        "    decrypt OOB (graph) : %lu triggers, %lu metas decrypted\n"
        "    launch cache hits   : %lu (already-decrypted re-launches)\n"
        "    launch no-meta      : %lu (kernels not from our hooked load)\n"
        "    capture defers      : %lu (deferred to graph hook)\n"
        "    graphs instantiated : %lu\n"
        "    passthrough loads   : %lu (unrecognized cubin format)\n"
        "    launch app (real)   : %lu (真实调用者发起)\n"
        "    launch internal     : %lu (fix/decrypt 自发, 已含在上方 cuLaunchKernel 计数内)\n",
        (unsigned long)g_hook_stats.cubin_modules_loaded,
        (unsigned long)g_hook_stats.cubin_kernels_encrypted, buf_cubin,
        (unsigned long)g_hook_stats.cubin_decrypt_first_triggers,
        (unsigned long)g_hook_stats.cubin_decrypt_first_metas,
        (unsigned long)g_hook_stats.cubin_decrypt_oob_triggers,
        (unsigned long)g_hook_stats.cubin_decrypt_oob_metas,
        (unsigned long)g_hook_stats.cubin_launch_hits_cached,
        (unsigned long)g_hook_stats.cubin_launch_nometa,
        (unsigned long)g_hook_stats.cubin_capture_defers,
        (unsigned long)g_hook_stats.cubin_graphs_instantiated,
        (unsigned long)g_hook_stats.cubin_passthrough_loads,
        (unsigned long)g_hook_stats.cubin_launch_app,
        (unsigned long)g_hook_stats.cubin_launch_internal);
 
    fprintf(out,
        "════════════════════════════════════════════════════════════════\n");
    fflush(out);
}
 
 
void hook_dump_summary(void)
{
    // 原子去重: destructor 和 signal handler 都可能调到, 只让第一个赢.
    // SIGUSR1 走 hook_dump_summary_to() 直接, 不受这个 guard 影响.
    static volatile int dumped = 0;
    if (__atomic_exchange_n(&dumped, 1, __ATOMIC_SEQ_CST)) return;
 
    hook_dump_summary_to(stderr, "destructor");
}

// =============================================================================
// 初始化 / 清理
// =============================================================================

void hook_common_init(void)
{
    static int done = 0;
    if (done) return;

    load_config();
    open_global_log_file();
    init_dlsym();
    open_libcuda();

    LOG_I("hook_common_init: done");
    LOG_I("  passthrough=%d", g_hook_cfg.passthrough);
    LOG_I("  enable_copy=%d  encrypt_copy=%d  copy_fail_closed=%d",
          g_hook_cfg.enable_copy, g_hook_cfg.encrypt_copy,
          g_hook_cfg.copy_fail_closed);
    LOG_I("  enable_cubin=%d encrypt_cubin=%d",
          g_hook_cfg.enable_cubin, g_hook_cfg.encrypt_cubin);
    LOG_I("  log_level=%s log_modules=0x%x",
          level_str(g_hook_cfg.log_level), g_hook_cfg.log_modules);
    LOG_I("  log_file='%s' per_thread=%d",
          g_hook_cfg.log_file[0] ? g_hook_cfg.log_file : "(stderr)",
          g_hook_cfg.log_per_thread);
    LOG_I("  target_sm=%d", g_hook_cfg.target_sm);
    LOG_I("  encrypt_vllm_only=%d", g_hook_cfg.encrypt_vllm_only);
    LOG_I("  dump_v2_path='%s'",
          g_hook_cfg.dump_v2_path[0] ? g_hook_cfg.dump_v2_path : "(none)");

    done = 1;
}

void hook_common_fini(void)
{
    if (g_log_global_file) {
        fclose(g_log_global_file);
        g_log_global_file = NULL;
    }
    // TLS log 文件无法在这里关闭 (其它线程的 TLS 访问不到), OS 退出时自然回收
}
