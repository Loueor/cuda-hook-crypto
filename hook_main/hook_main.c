// =============================================================================
// hook_main.c
//
// .so 加载/卸载的统一入口:
//   - constructor: 初始化 hook_common → 初始化 dispatch → 各模块注册 hook
//                  → 注册致命信号 handler + SIGUSR1 stats-dump handler
//   - destructor:  dump dispatch 注册表 → dump 总统计 → 关闭文件
//
// Phase 3: copy 模块已经接入。
//   - HOOK_ENABLE_COPY=1 (默认): copy hook 已注册到 dispatch + LD_PRELOAD 直接
//                                导出, 两条路径都生效
//   - HOOK_ENABLE_COPY=0:        real_* 还是会被解析以让 LD_PRELOAD 直接导出
//                                能 passthrough; dispatch 注册表不填
//
// vLLM 集成期可观测性补丁 (2026-05-25):
//   SIGUSR1 触发时, 当前进程立刻把 stats dump 到
//   ${HOOK_STATS_DIR:-/tmp}/hook_stats_pid${pid}.log (append 模式).
//   用途: vLLM V1 worker 子进程 SIGKILL 退出, dtor 不跑, 看不到 SUMMARY.
//   Python 端用 psutil 找到所有子进程, 在关键节点发 SIGUSR1, 强制 dump.
// =============================================================================

#include "hook_common.h"
#include "hook_dispatch.h"
#include "hook_copy.h"
#include "hook_uva.h"
#include "hook_cubin_meta.h"
#include "hook_cubin_load.h"
#include "hook_cubin_launch.h"
#include "hook_cubin_patch.h"

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <signal.h>

#define LOG_MODULE     "MAIN"
#define LOG_MODULE_BIT LOG_MODULE_COMMON
static int g_lib_active = 0;

static int is_compile_subprocess(void)
{
    FILE* f = fopen("/proc/self/comm", "r");
    if (!f) return 0;
    char name[32] = {0};
    if (!fgets(name, sizeof(name), f)) { fclose(f); return 0; }
    fclose(f);
    size_t n = strlen(name);
    if (n > 0 && name[n - 1] == '\n') name[n - 1] = '\0';

    static const char* skip[] = {
        "gcc", "g++", "cc", "c++",
        "cc1", "cc1plus",
        "ld", "ld.bfd", "ld.gold", "ld.lld", "collect2",
        "as", "ar", "ranlib", "nm", "objdump", "objcopy", "strip",
        "ptxas", "fatbinary", "nvlink", "cudafe++", "cicc",
        "make", "cmake", "ninja",
        NULL,
    };
    for (int i = 0; skip[i]; ++i) {
        if (strcmp(name, skip[i]) == 0) return 1;
    }
    return 0;
}
// ─────────────────────────────────────────────────────────────────
// 致命信号 handler — 在 crash 前 dump 一次 summary
// ─────────────────────────────────────────────────────────────────
static void sigfatal_handler(int signo)
{
    fprintf(stderr,
        "\n[HOOK] caught fatal signal %d, dumping summary before exit\n",
        signo);
    fflush(stderr);

    hook_dispatch_dump();
    hook_dump_summary();
    hook_uva_dump(stderr);   // UVA/UM/VMM leak SUMMARY on fatal signal
    raise(signo);
}


// ─────────────────────────────────────────────────────────────────
// SIGUSR1 handler — 实时 dump stats 到 per-pid 文件
//
// 警告: fopen/fprintf 严格说不是 async-signal-safe (内部用 malloc/lock).
// 对 debug 场景的实际风险: 极低 (因为 stats 文件每个 pid 独立, fopen 出
// 的新 FILE* 有自己的 lock, 不跟 stderr/log_file 抢). 如果真撞上死锁,
// 改成 self-pipe + 后台线程模式.
// ─────────────────────────────────────────────────────────────────
static void sigusr1_handler(int signo)
{
    (void)signo;
    // TEMP: dump 函数有 bug 待修, 先关掉 SIGUSR1 dump todo
    // return;
    const char* dir = getenv("HOOK_STATS_DIR");
    if (!dir || !*dir) dir = ".";   // 默认: 进程当前工作目录 (你跑命令的目录)

    char path[512];
    snprintf(path, sizeof(path),
             "%s/hook_stats_pid%d.log", dir, (int)getpid());

    FILE* f = fopen(path, "a");
    if (!f) {
        // 静默失败 — handler 内不该 spam stderr.
        // 用户可以通过 strace -e openat 确认是否到达此路径.
        return;
    }

    hook_dump_summary_to(f, "SIGUSR1");
    hook_uva_dump(f);   // UVA SUMMARY 也一并 dump 到 per-pid stats 文件
    fclose(f);
}


static void install_signal_handlers(void)
{
    // 致命信号: 一次性 (SA_RESETHAND), dump 后转给系统默认
    struct sigaction sa_fatal;
    memset(&sa_fatal, 0, sizeof(sa_fatal));
    sa_fatal.sa_handler = sigfatal_handler;
    sigemptyset(&sa_fatal.sa_mask);
    sa_fatal.sa_flags = SA_RESETHAND;

    sigaction(SIGSEGV, &sa_fatal, NULL);
    sigaction(SIGILL,  &sa_fatal, NULL);
    sigaction(SIGABRT, &sa_fatal, NULL);
    sigaction(SIGBUS,  &sa_fatal, NULL);
    sigaction(SIGFPE,  &sa_fatal, NULL);
    sigaction(SIGTERM, &sa_fatal, NULL);

    // SIGUSR1: 可重复触发的 stats dump
    //   - 无 SA_RESETHAND  → handler 一直在
    //   - SA_RESTART       → 不打断 host 的 read/write 等阻塞 syscall
    struct sigaction sa_usr;
    memset(&sa_usr, 0, sizeof(sa_usr));
    sa_usr.sa_handler = sigusr1_handler;
    sigemptyset(&sa_usr.sa_mask);
    sa_usr.sa_flags = SA_RESTART;

    sigaction(SIGUSR1, &sa_usr, NULL);
}


// ─────────────────────────────────────────────────────────────────
// Constructor
// ─────────────────────────────────────────────────────────────────
__attribute__((constructor))
static void hook_lib_init(void)
{
    // ★ Skip for build-toolchain subprocesses (gcc/cc1/ld/as/...).
    //   They inherit LD_PRELOAD from vLLM/Triton subprocess.check_call but
    //   never make CUDA calls; loading libhook can crash cc1.
    if (is_compile_subprocess()) {
        // 静默 return, 不输出, 不留痕. 这里 stderr 都不写, 避免污染编译工具
        // 的 stderr (有些 build 系统对 stderr 内容敏感).
        return;
    }
    fprintf(stderr,
        "\n════════════ HOOK LIB LOADING pid=%d ════════════\n",
        (int)getpid());
    fflush(stderr);

    g_lib_active = 1;

    // 1. 共享基础设施
    hook_common_init();
    const char* inert = getenv("HOOK_INERT");
    if (inert && inert[0] == '1') {
    install_signal_handlers();
    g_lib_active = 1;
    LOG_I("INERT MODE: loaded but no hooks registered");
    fprintf(stderr, "════ HOOK INERT (no hooks) ════\n");
    return;
    }
    // 2. 派发器
    hook_dispatch_init();

    // 3. 各模块注册 (无条件调用; 内部按 g_hook_cfg.enable_* 决定行为)
    hook_copy_register();
    hook_uva_register();   // UVA/UM/VMM 观测 (dry-run, 恒开, 无 env 开关)

    // Phase 4 + 5 + 6: cubin 全链路.
    //   meta 表先 init (被动 storage), 然后 load 入口注册到 dispatch,
    //   再注册 launch 系列 hook (GetFunction / Launch / Graph).
    //   cuGetExportTable trick 用于查 GPU 地址 — load 时预解析 + launch 兜底
    //   都会用. 必须在 launch_register 之后调 (这时 libcuda 已经 mapped).
    hook_cubin_meta_init();
    hook_cubin_patch_init();        // ★ 解析 patch env (须在 load_register 前/后均可, 此处早读)
    hook_cubin_load_register();
    hook_cubin_launch_register();
    hook_cubin_meta_resolve_export_table();

    // 4. 信号 handler (致命 + SIGUSR1 stats dump)
    install_signal_handlers();
    hook_uva_page_install_after_signals();

    LOG_I("ready (Phase 6 — copy + cubin full pipeline live + SIGUSR1 stats dump)");

    fprintf(stderr,
        "════════════════════════════════════════════════════\n");
    fflush(stderr);
}


// ─────────────────────────────────────────────────────────────────
// Destructor
// ─────────────────────────────────────────────────────────────────
__attribute__((destructor))
static void hook_lib_fini(void)
{
    if (!g_lib_active) return;   // ★ ctor 跳过了, dtor 也跳过

    hook_dispatch_dump();
    hook_dump_summary();
    hook_uva_dump(stderr);   // UVA/UM/VMM leak SUMMARY (独立于 hook_dump_summary)
    // Phase 5: 释放所有 kernel_meta_t (pending 表持有它们的所有权)
    hook_cubin_meta_destroy();
    hook_common_fini();
}
