#!/usr/bin/env bash
# repro_loadfatbin.sh
# A2 路线: 不走 torch, 直接 driver API loadfatbin + launch 那份 hook dump 出来的
#   float8_e4m3fn fill fatbin, 挂 hook 看加载期 reloc (FIX/DIFF) 跟 torch 路径
#   (repro_fill.sh 模式1~4) 报的 fixed/changed 一不一致.
#
# 用法: 放在有 libhook_sm_89.so + 那份 .fatbin 的目录, ./repro_loadfatbin.sh
#   换 fatbin:  FATBIN=xxx.fatbin ./repro_loadfatbin.sh
#   换日志目录: LOG_DIR=/tmp ./repro_loadfatbin.sh
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"
SRC=${SRC:-repro_loadfatbin.c}
BIN=${BIN:-./repro_loadfatbin}

# fatbin: 默认自动找那份 float8_e4m3fn vec4 dump; 可用 FATBIN 覆盖.
if [[ -z "${FATBIN:-}" ]]; then
    FATBIN=$(ls -t dump_pid*Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_.fatbin 2>/dev/null | head -1)
fi
[[ -n "${FATBIN:-}" && -f "$FATBIN" ]] || {
    echo "✗ 没找到 fatbin (用 FATBIN=xxx.fatbin 指定)"; exit 1; }
echo "✓ 用 fatbin: $FATBIN ($(stat -c%s "$FATBIN") 字节)"

# ---- 编译 (需要 libcuda; 不需要 nvcc) ----
[[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC"; exit 1; }
echo "════════ 编译 ════════"
if ! gcc "$SRC" -o "${BIN#./}" -lcuda 2> "$LOG_DIR/build.log"; then
    echo "✗ 编译失败, 见 $LOG_DIR/build.log:"; cat "$LOG_DIR/build.log"; exit 1
fi
echo "✓ 编译出 $BIN"

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

echo ""
echo "════════ 模式 1: FIX  (加密 + 加载后修复 driver 改的字节) ════════"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=1 HOOK_DIFF_RELOC=0 HOOK_DEBUG_DIFF=0 \
    HOOK_LOG_FILE="$LOG_DIR/lfb_fix.log" "$BIN" "$FATBIN"
echo "  ---- driver 改过的偏移 (fixed>=1) ----"
grep -E "restored \.text\+0x" "$LOG_DIR/lfb_fix.log" || echo "  (无 fixed>=1)"
echo "  fixed>=1 总数: $(grep -cE 'restored \.text\+0x' "$LOG_DIR/lfb_fix.log")"

echo ""
echo "════════ 模式 4: BEFORE_LAUNCH  (不加密, launch 前比明文) ════════"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=0 HOOK_DIFF_LOAD_NOENCRYPT=0 \
    HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT=1 HOOK_DEBUG_DIFF=0 \
    HOOK_LOG_FILE="$LOG_DIR/lfb_before_launch.log" "$BIN" "$FATBIN"
echo "  ---- launch 前明文是否被 driver 改 (PTDIFF changed>=1) ----"
grep -E "PTDIFF '[^']+': scanned=" "$LOG_DIR/lfb_before_launch.log" | grep -v "changed=0 " | head -20 \
  || echo "  (全部 changed=0 — launch 前明文仍与 nvcc 一致)"

echo ""
echo "════════ 怎么读 ════════"
echo "  · 跟 repro_fill.sh 对比: 若 standalone loadfatbin 也出现 fixed>=1, 且偏移落在"
echo "    float8_e4m3fn 那个 kernel 内 —— 证明 reloc 是 driver 加载期行为, 与 torch 无关."
echo "  · 若这里 fixed=0 而 torch 路径 fixed>=1 —— 说明触发条件不只是'加载这份 fatbin',"
echo "    需进一步看差异 (是否多 kernel / 多 TU 同时加载才触发)."