#!/usr/bin/env bash
# repro_t1_dual.sh
# 单独跑 t1 场景: 往 0x4e0 写 [92 39 ...], 只 load 不 launch,
# 同时 dump 两个窗口:
#   FUNC_0 @ 0x4e0 len=256  -> 看被写入/被改写的点
#   FUNC_1 @ 0x1200 len=256 -> 看 BRA 0x4e0 跳转目标处的桩代码
# 目的: 把 0x4e0 改写 与 0x1200 桩 放在同一次加载里一起看.
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"
SRC=${SRC:-repro_loadonly.c}
BIN=${BIN:-./repro_loadonly}

rm -f "$LOG_DIR"/t1_dual.log 2>/dev/null

if [[ -z "${FATBIN:-}" ]]; then
    FATBIN=$(ls -t dump_pid*Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_.fatbin 2>/dev/null | head -1)
fi
[[ -n "${FATBIN:-}" && -f "$FATBIN" ]] || { echo "✗ 没找到 fatbin"; exit 1; }
echo "✓ fatbin: $FATBIN"

# 没有可执行就编一个
if [[ ! -x "$BIN" ]]; then
    [[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC"; exit 1; }
    gcc "$SRC" -o "${BIN#./}" -lcuda || { echo "✗ 编译失败"; exit 1; }
    echo "✓ 编译出 $BIN"
fi

KNAME="_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIN3c1013Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_"
# WHEX="92 39 0e ea 83 43 16 f1 41 35 35 a2 35 ed 48 17"
WHEX="88 16 d7 cc e9 16 73 8e 4b 41 31 c4 72 35 4c 66"   
LOG="$LOG_DIR/t1_dual.log"

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

echo "════════ t1: 写 [$WHEX] @0x4e0, dump 0x4e0 + 0x1200 ════════"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    FUN_NAME_NEEDED_WRITEN_0="$KNAME" \
    OFFSET_NEEDED_WRITTEN_0="0x4e0" \
    NEW_HEX_YOU_WANT_TO_WRITE_0="$WHEX" \
    HOOK_DUMP_FUNC_0="$KNAME" \
    HOOK_DUMP_OFF_0="0x4e0" \
    HOOK_DUMP_LEN_0="256" \
    HOOK_DUMP_FUNC_1="$KNAME" \
    HOOK_DUMP_OFF_1="0x1200" \
    HOOK_DUMP_LEN_1="256" \
    HOOK_DUMP_WHEN=load \
    HOOK_LOG_FILE="$LOG" "$BIN" "$FATBIN"

echo ""
echo "════════ 窗口1: 0x4e0 (被写入/改写的点) ════════"
# 老格式: ==== DUMP before/after ... + host:/gpu :
grep -E '==== DUMP|host:|gpu :|host!=gpu' "$LOG" | grep -A3 -E '0x4e0|0x004e0' || \
grep -E '==== DUMP|host:|gpu :|host!=gpu' "$LOG" | head -20

echo ""
echo "════════ 窗口2: 0x1200 (BRA 跳转目标处的桩代码) ════════"
# 两种格式都抓: 竖线单行格式 +0x012.. | bytes | insn N, 以及可能的 host:/gpu :
grep -E '\+0x012[0-9a-f][0-9a-f]' "$LOG" || \
grep -E '0x1200|0x01200' "$LOG" || \
echo "  (没抓到 0x1200 段 — 可能格式不同或越界, 下面打印全部 dump 相关行)"

echo ""
echo "════════ 兜底: 所有含 0x12.. 或 dump 的行 ════════"
grep -nE '0x12[0-9a-f][0-9a-f]|==== DUMP|insn [0-9]' "$LOG" | head -60

echo ""
echo "  (完整日志: $LOG)"