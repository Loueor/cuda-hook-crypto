#!/usr/bin/env bash
# repro_loadonly.sh
# 隔离测试: 只 load (不 launch) 这份 fatbin, 只跑 FIX 这一个模式,
#   看 fixed 现象还在不在.
#
# 用法: 放在有 libhook_sm_89.so + 那份 .fatbin 的目录, ./repro_loadonly.sh
#   换 fatbin:  FATBIN=xxx.fatbin ./repro_loadonly.sh
#   换日志目录: LOG_DIR=/tmp ./repro_loadonly.sh
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"
SRC=${SRC:-repro_loadonly.c}
BIN=${BIN:-./repro_loadonly}

if [[ -z "${FATBIN:-}" ]]; then
    FATBIN=$(ls -t dump_pid*Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_.fatbin 2>/dev/null | head -1)
fi
[[ -n "${FATBIN:-}" && -f "$FATBIN" ]] || {
    echo "✗ 没找到 fatbin (用 FATBIN=xxx.fatbin 指定)"; exit 1; }
echo "✓ 用 fatbin: $FATBIN ($(stat -c%s "$FATBIN") 字节)"

[[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC"; exit 1; }
echo "════════ 编译 ════════"
if ! gcc "$SRC" -o "${BIN#./}" -lcuda 2> "$LOG_DIR/build_loadonly.log"; then
    echo "✗ 编译失败, 见 $LOG_DIR/build_loadonly.log:"; cat "$LOG_DIR/build_loadonly.log"; exit 1
fi
echo "✓ 编译出 $BIN"

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info
        CUKEX_VERIFY_KEY=1 CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1)

echo ""
echo "════════ 只 LOAD + FIX  (加密, 加载后修复 driver 改的字节, 不 launch) ════════"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=1 HOOK_DIFF_RELOC=0 HOOK_DEBUG_DIFF=0 \
    HOOK_LOG_FILE="$LOG_DIR/loadonly_fix.log" "$BIN" "$FATBIN"
echo ""
echo "  ---- driver 改过的偏移 (fixed>=1) ----"
grep -E "restored \.text\+0x" "$LOG_DIR/loadonly_fix.log" || echo "  (无 fixed>=1)"
echo "  fixed>=1 总数: $(grep -cE 'restored \.text\+0x' "$LOG_DIR/loadonly_fix.log")"

echo ""
echo "════════ 怎么读 ════════"
echo "  · 有 fixed>=1  → 只 load(没 launch)就触发 fixed → 铁证: fixed 是 load 期行为, 与 launch 无关."
echo "  · 跟 repro_loadfatbin.sh 的 lfb_fix.log 比: 若同一批函数/偏移 → 完全一致, launch 不影响."
echo "  · 若无 fixed  → 意外: 说明要 launch 才触发, 跟现有理解相反, 需重查."