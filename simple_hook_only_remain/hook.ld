/*
 * hook.ld — linker version script for libhook_*.so
 *
 * 只把 global 段的符号当 public 导出, 其余全 local (运行时 hidden).
 *
 * 用法 (Makefile LDFLAGS): -Wl,--version-script=hook.ld
 *
 * 导出 (global):
 *   - cu* / CU*   driver API 名, 给 LD_PRELOAD 拦截
 *   - dlsym       拦截 cudart 的 dlsym 查询
 *
 * 隐藏 (local):
 *   - cukex_*     ★ CUKEX 接入: cukex 那套是 .so 内部实现, 绝不导出.
 *                 cukex_ 以 'cu' 开头, 会被 global 的 cu* 通配命中; 但
 *                 version script 里 local 的具体匹配优先于 global 的通配,
 *                 所以这条 cukex_* 会把它们正确拉回 local (hidden).
 *   - HOOK_cu* / hook_* / real_cu* / g_*  内部实现/状态
 */
{
    global:
        cu*;
        CU*;
        dlsym;
    local:
        cukex_*;
        *;
};
