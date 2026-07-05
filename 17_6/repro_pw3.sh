#!/usr/bin/env bash
# repro_pw3.sh —— 精简版定点写值实验, 只跑 3 次.
#   run1: @0x20 写 92 39 ...          (单点)
#   run2: @0x20 写 ff ff ...          (单点, 同点不同值, 对照 run1)
#   run3: @0x20 @0x30 @0x40 都写 92 39 ...  (一次 load 同时改三点)
# 全部: 只 load 不 launch (repro_loadonly.c), dump off=0x0 len=512, dump@load.
# 目标 kernel: probe_kernel (extern "C", 不 mangle).
# 用法: 放进 17_6/ 目录, cd 进去后 ./repro_pw3.sh
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"
SRC=${SRC:-repro_loadonly.c}
BIN=${BIN:-./repro_loadonly}
CUBIN=${CUBIN:-./probe_kernel.cubin}

[[ -f "$CUBIN" ]] || { echo "✗ 没找到 cubin: $CUBIN (用 CUBIN=xxx 指定)"; exit 1; }
echo "✓ 用 cubin: $CUBIN ($(stat -c%s "$CUBIN") 字节)"

rm -f "$LOG_DIR"/pw3_run*.log "$LOG_DIR"/build_pw3.log 2>/dev/null
echo "✓ 已清旧日志 (pw3_run*.log / build_pw3.log)"

[[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC"; exit 1; }
echo "════════ 编译 ════════"
if ! gcc "$SRC" -o "${BIN#./}" -lcuda 2> "$LOG_DIR/build_pw3.log"; then
    echo "✗ 编译失败:"; cat "$LOG_DIR/build_pw3.log"; exit 1
fi
rm -f "$LOG_DIR/build_pw3.log"
echo "✓ 编译出 $BIN"

KNAME="probe_kernel"
# 双窗口 dump:
#   窗口0: 0x0   len=384    -> 整个 probe_kernel .text (被写入/改写的点)
#   窗口1: 0x180 len=12416  -> .text 末尾往后, 看看有没有 BRA 桩 (纯探查, 可能空/越界)
DUMP_OFF0="0x0";   DUMP_LEN0=384
DUMP_OFF1="0x180"; DUMP_LEN1=$((12800-384))   # =12416
HEX_A="92 39 0e ea 83 43 16 f1 41 35 35 a2 35 ed 48 17"
HEX_F="ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff"

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

norm() { echo "$1" | tr -s ' ' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }

# off (0x..) -> dump 段标记形式 +0x000xx (5 位十六进制)
mark_of() { printf '+0x%05x' "$(( $1 ))"; }

# 从 log 里按写入偏移定位那条 insn 的 host: / 'gpu :' 行
extract_at() {
    local log="$1" off="$2" which="$3"
    local mark; mark=$(mark_of "$off")
    awk -v m="$mark" -v w="$which" '
        index($0, m) { found=1; next }
        found && index($0, w) { print $0; exit }
    ' "$log" | sed -E "s/.*${which}[[:space:]]*//"
}

# 跑一次单点; 参数: tag off hex
run_single() {
    local tag="${1:-}" off="${2:-}" hex="${3:-}"
    local log="$LOG_DIR/pw3_${tag}.log"
    echo ""
    echo "════════ $tag : 写 [$hex] @ .text+$off ════════"
    env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
        FUN_NAME_NEEDED_WRITEN_0="$KNAME" \
        OFFSET_NEEDED_WRITTEN_0="$off" \
        NEW_HEX_YOU_WANT_TO_WRITE_0="$hex" \
        HOOK_DUMP_FUNC_0="$KNAME" \
        HOOK_DUMP_OFF_0="$DUMP_OFF0" \
        HOOK_DUMP_LEN_0="$DUMP_LEN0" \
        HOOK_DUMP_FUNC_1="$KNAME" \
        HOOK_DUMP_OFF_1="$DUMP_OFF1" \
        HOOK_DUMP_LEN_1="$DUMP_LEN1" \
        HOOK_DUMP_WHEN=load \
        HOOK_LOG_FILE="$log" "$BIN" "$CUBIN" >/dev/null 2>&1 || \
        echo "  ⚠ 程序非 0 退出, 仍尝试读 log"
    report_one "$log" "$off" "$hex"
    show_window2 "$log"
}

# 打印窗口2 (0x180 往后) 探查到的内容
show_window2() {
    local log="$1"
    echo "  ---- 窗口2 (0x180 往后) 探查 ----"
    if [[ ! -f "$log" ]]; then echo "       <无 log>"; return; fi
    # 抓 0x180 及之后的 dump 行 (host:/gpu: 或单行格式), 最多 40 行
    local got
    got=$(awk '/\+0x0018[0-9a-f]/{p=1} p' "$log" | grep -E '\+0x|host:|gpu :|insn|DUMP|end ' | head -40)
    if [[ -n "$got" ]]; then echo "$got" | sed 's/^/       /'
    else echo "       <0x180 之后没抓到 dump 内容 — 大概率越界/空 (probe_kernel .text 仅 384B)>"; fi
}

# 读单个偏移的 host/gpu 并打印 + 判读
report_one() {
    local log="$1" off="$2" hex="$3" host="" gpu=""
    if [[ -f "$log" ]]; then
        host=$(norm "$(extract_at "$log" "$off" 'host:')")
        gpu=$(norm "$(extract_at "$log" "$off" 'gpu :')")
    fi
    echo "  @$off 写入(NEW_HEX): $hex"
    echo "       host(改写后CPU): ${host:-<未抓到>}"
    echo "       gpu (load后GPU): ${gpu:-<未抓到>}"
    if [[ -n "$host" && "$host" != "$(norm "$hex")" ]]; then
        echo "       ⚠ host != NEW_HEX —— 写入可能没生效, 这次存疑!"
    fi
    if [[ -z "$gpu" ]]; then echo "       判读: <gpu未抓到>"
    elif [[ "$gpu" == "$(norm "$hex")" ]]; then echo "       判读: gpu==写入值 -> driver 没改这个点"
    else echo "       判读: gpu!=写入值 -> driver 改了这个点 (gpu=$gpu)"; fi
}

# ---- run1 ----
run_single run1 0x20 "$HEX_A"
# ---- run2 ----
run_single run2 0x20 "$HEX_F"

# ---- run3: 一次 load 同时写三点 ----
echo ""
echo "════════ run3 : @0x20 @0x30 @0x40 都写 [$HEX_A] (一次 load 同时改三点) ════════"
log3="$LOG_DIR/pw3_run3.log"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    FUN_NAME_NEEDED_WRITEN_0="$KNAME" OFFSET_NEEDED_WRITTEN_0=0x20 NEW_HEX_YOU_WANT_TO_WRITE_0="$HEX_A" \
    FUN_NAME_NEEDED_WRITEN_1="$KNAME" OFFSET_NEEDED_WRITTEN_1=0x30 NEW_HEX_YOU_WANT_TO_WRITE_1="$HEX_A" \
    FUN_NAME_NEEDED_WRITEN_2="$KNAME" OFFSET_NEEDED_WRITTEN_2=0x40 NEW_HEX_YOU_WANT_TO_WRITE_2="$HEX_A" \
    HOOK_DUMP_FUNC_0="$KNAME" HOOK_DUMP_OFF_0="$DUMP_OFF0" HOOK_DUMP_LEN_0="$DUMP_LEN0" \
    HOOK_DUMP_FUNC_1="$KNAME" HOOK_DUMP_OFF_1="$DUMP_OFF1" HOOK_DUMP_LEN_1="$DUMP_LEN1" \
    HOOK_DUMP_WHEN=load \
    HOOK_LOG_FILE="$log3" "$BIN" "$CUBIN" >/dev/null 2>&1 || \
    echo "  ⚠ 程序非 0 退出, 仍尝试读 log"
for off in 0x20 0x30 0x40; do
    report_one "$log3" "$off" "$HEX_A"
done
show_window2 "$log3"

echo ""
echo "════════════════════ 小结 ════════════════════"
echo "  · run1 vs run2 (同点 0x20, 不同值): 若两次 gpu 相同且都≠写入值"
echo "    -> 同点不论塞啥都被覆盖成同一固定值 = 重定位/固定 fixup."
echo "  · run3 三点: 看哪几个点 gpu≠写入值 (被 driver 改), 哪几个 gpu==写入值 (没动)."
echo ""
echo "  (看完整 dump 段: grep -nE '==== DUMP|insn|host:|gpu :' $LOG_DIR/pw3_run1.log)"