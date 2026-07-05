#!/usr/bin/env bash
# repro_pointwrite.sh
# 定点写值实验, 回答 A/B 分叉 (fixed 是"重定位/固定 fixup" 还是"内容相关变换").
#
# 两类样本:
#   t1-t27 : 写入偏移固定 0x4e0, 写入值在变 (随机+全00/ff/01)
#            -> 问"同一点塞不同值, driver 改写结果变不变".
#   t28-t30: 写入值固定 (同一串), 写入偏移在变 (0x4f0/0x500/0x510)
#            -> 问"同一个值放不同位置, driver 改不改" (测 driver 是否只挑特定偏移动手).
#
# 所有组的 dump 窗口都固定 off=0x4e0 len=256 (覆盖 0x4e0..0x5df), 所以写入点都在窗口内.
# grep 时按【各组自己的写入偏移】去 dump 段里定位对应 insn 的 host/gpu.
#
# 只 load 不 launch (复用 repro_loadonly.c, 跟 fixed 复现同场景, 排除 launch 干扰).
# 用法: ./repro_pointwrite.sh   (换 FATBIN=xxx / LOG_DIR=/tmp 可覆盖)
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"
SRC=${SRC:-repro_loadonly.c}
BIN=${BIN:-./repro_loadonly}

# ---- 每次跑前清掉本脚本自己产的旧日志 (只删自己的, 不碰别的实验) ----
rm -f "$LOG_DIR"/pw_t*.log "$LOG_DIR"/build_pw.log 2>/dev/null
echo "✓ 已清旧日志 (pw_t*.log / build_pw.log)"

if [[ -z "${FATBIN:-}" ]]; then
    FATBIN=$(ls -t dump_pid*Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_.fatbin 2>/dev/null | head -1)
fi
[[ -n "${FATBIN:-}" && -f "$FATBIN" ]] || {
    echo "✗ 没找到 fatbin (用 FATBIN=xxx.fatbin 指定)"; exit 1; }
echo "✓ 用 fatbin: $FATBIN ($(stat -c%s "$FATBIN") 字节)"

[[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC (需要 repro_loadonly.c)"; exit 1; }
echo "════════ 编译 ════════"
if ! gcc "$SRC" -o "${BIN#./}" -lcuda 2> "$LOG_DIR/build_pw.log"; then
    echo "✗ 编译失败, 见 $LOG_DIR/build_pw.log:"; cat "$LOG_DIR/build_pw.log"; exit 1
fi
# 编译成功: build 日志没用, 删掉 (失败时上面已 cat 出来并 exit)
rm -f "$LOG_DIR/build_pw.log"
echo "✓ 编译出 $BIN"

KNAME="_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIN3c1013Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_"
DUMP_OFF="0x4e0"   # dump 窗口起点, 所有组不变
DUMP_LEN=256

# 固定写入值 (t28-t30 用)
FIXED_HEX="92 39 0e ea 83 43 16 f1 41 35 35 a2 35 ed 48 17"

# 每组: "写入偏移|写入值".  t1-t27 偏移=0x4e0; t28-t30 值=FIXED_HEX 偏移递增 0x10.
SPECS=(
  "0x4e0|92 39 0e ea 83 43 16 f1 41 35 35 a2 35 ed 48 17"
  "0x4e0|47 79 00 00 10 0d 00 00 00 00 80 03 00 ea 0f 00"
  "0x4e0|88 16 d7 cc e9 16 73 8e 4b 41 31 c4 72 35 4c 66"
  "0x4e0|00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00"
  "0x4e0|ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff ff"
  "0x4e0|01 01 01 01 01 01 01 01 01 01 01 01 01 01 01 01"
  "0x4e0|d6 77 e4 a5 9e cb 3f 01 4f de cd 42 27 a0 1e bf"
  "0x4e0|92 39 00 00 00 00 00 00 00 30 01 00 00 c0 0f 00"
  "0x4e0|e4 f8 37 3d 52 c4 dd a8 cc e6 17 95 09 64 56 92"
  "0x4e0|ff 45 2e bd 1d 24 60 48 bf d6 47 41 f7 14 c5 75"
  "0x4e0|80 69 f8 f1 7d e2 94 9a 44 2f 24 e3 74 10 a6 db"
  "0x4e0|a4 dc aa be 6a 92 9f 9f c2 e2 64 40 bc 66 8e 4f"
  "0x4e0|d9 4f f2 74 c1 fe 8c 4e ad b7 5b 23 75 ca 23 85"
  "0x4e0|f4 72 29 37 f0 f1 55 2a cf 69 ac 2a 52 48 28 5c"
  "0x4e0|5f cd 67 ed 13 73 e3 23 d3 36 10 e3 1c 4d 7d aa"
  "0x4e0|7f 11 52 b2 fe a8 2b 88 94 75 0d b8 d5 d6 6c 6e"
  "0x4e0|54 51 e7 63 9c 3d 71 1d 50 e2 97 32 26 17 ba 98"
  "0x4e0|fe fc cd d4 d4 d9 59 64 65 c8 d1 ea 8a bf 0b 1d"
  "0x4e0|7b b0 95 3f 34 aa 98 e1 92 0a b8 e7 e2 c3 f4 f1"
  "0x4e0|47 cb d6 6a f5 82 13 d7 db cc 26 3b aa 77 8d 0f"
  "0x4e0|89 9d a0 6e 08 a8 03 96 e1 2f 10 a7 34 8a c8 cf"
  "0x4e0|a0 07 8d 0b 8c f1 c0 51 df ec 49 81 ad 2b 3a dd"
  "0x4e0|94 66 28 59 ef 9a 4c f6 de f7 4d c9 79 9e 93 07"
  "0x4e0|15 a2 76 68 b9 c0 be a1 29 01 9b 11 00 13 96 8e"
  "0x4e0|6c be 82 bc a7 00 3f 4a dd d5 b0 42 df 4f ed 9f"
  "0x4e0|ad b9 dc d8 6d be f6 ab 02 b0 5d 3d 40 b5 03 8d"
  "0x4e0|0e d2 3c ad e0 f3 b0 28 ca 91 3b 2a 03 47 f9 5d"
  "0x4f0|$FIXED_HEX"
  "0x500|$FIXED_HEX"
  "0x510|$FIXED_HEX"
)

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

norm() { echo "$1" | tr -s ' ' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }

# 把 0x4f0 这种规范成 dump 段里的标记形式 +0x004f0 (5 位十六进制, 跟你给的格式一致)
mark_of() {
    local off="$1"; local n=$(( off ))   # 0x.. -> 十进制
    printf '+0x%05x' "$n"
}

# 从 log 里, 按写入偏移定位那条 insn 的 host / gpu 行
# dump 段格式:  +0x004f0 insn 16 ...\n        host: ..\n        gpu : ..
extract_at() {
    local log="$1" off="$2" which="$3"   # which = host: 或 'gpu :'
    local mark; mark=$(mark_of "$off")
    # 找到 mark 那行的行号, 取其后 1-3 行里第一条匹配 which 的
    awk -v m="$mark" -v w="$which" '
        index($0, m) { found=1; next }
        found && index($0, w) { print $0; exit }
    ' "$log" | sed -E "s/.*${which}[[:space:]]*//"
}

RES_OFF=(); RES_HEX=(); RES_HOST=(); RES_GPU=()

idx=0
for spec in "${SPECS[@]}"; do
    idx=$((idx+1))
    tag="t$idx"
    woff="${spec%%|*}"
    whex="${spec#*|}"
    log="$LOG_DIR/pw_${tag}.log"

    echo ""
    echo "════════ $tag : 写 [$whex] @ .text+$woff  (dump 窗口 $DUMP_OFF+$DUMP_LEN) ════════"
    env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
        FUN_NAME_NEEDED_WRITEN_0="$KNAME" \
        OFFSET_NEEDED_WRITTEN_0="$woff" \
        NEW_HEX_YOU_WANT_TO_WRITE_0="$whex" \
        HOOK_DUMP_FUNC_0="$KNAME" \
        HOOK_DUMP_OFF_0="$DUMP_OFF" \
        HOOK_DUMP_LEN_0="$DUMP_LEN" \
        HOOK_DUMP_WHEN=load \
        HOOK_LOG_FILE="$log" "$BIN" "$FATBIN" >/dev/null 2>&1 || \
        echo "  ⚠ 程序非 0 退出, 仍尝试读 log"

    host=""; gpu=""
    if [[ -f "$log" ]]; then
        host=$(norm "$(extract_at "$log" "$woff" 'host:')")
        gpu=$(norm "$(extract_at "$log" "$woff" 'gpu :')")
    fi

    echo "  写入(NEW_HEX): $whex"
    echo "  host(改写后CPU): ${host:-<未抓到>}"
    echo "  gpu (load后GPU): ${gpu:-<未抓到>}"
    if [[ -n "$host" && "$host" != "$(norm "$whex")" ]]; then
        echo "  ⚠ host != NEW_HEX —— 写入可能没生效, 这次数据存疑!"
    fi

    RES_OFF+=("$woff"); RES_HEX+=("$whex"); RES_HOST+=("$host"); RES_GPU+=("$gpu")
done

echo ""
echo "════════════════════ 三方对照 ════════════════════"
i=0
while [[ $i -lt ${#RES_OFF[@]} ]]; do
    printf "  t%-2d @%-6s 写:%s\n" "$((i+1))" "${RES_OFF[$i]}" "${RES_HEX[$i]}"
    printf "        gpu:%s\n" "${RES_GPU[$i]:-<?>}"
    i=$((i+1))
done

# ---- 判读 1: t1-t27 (同偏移 0x4e0, 变值) gpu 是否全同 ----
echo ""
echo "════════ 判读 A组 (t1-t27, 偏移固定 0x4e0, 变写入值) ════════"
first=""; allsame=1; miss=0; uniq=""
i=0
while [[ $i -lt 27 ]]; do
    g="${RES_GPU[$i]:-}"
    if [[ -z "$g" ]]; then miss=$((miss+1));
    else
        [[ -z "$first" ]] && first="$g"
        [[ "$g" != "$first" ]] && allsame=0
        case "|$uniq|" in *"|$g|"*) :;; *) uniq="${uniq}${g}|";; esac
    fi
    i=$((i+1))
done
if [[ $miss -gt 0 ]]; then echo "  ⚠ 有 $miss/27 组 gpu 没抓到, 看 pw_*.log 确认格式."; fi
if [[ -z "$first" ]]; then echo "  ⚠ 一组都没抓到, 无法判读.";
elif [[ $allsame -eq 1 ]]; then
    echo "  → 全部抓到的 gpu 完全相同 (与写入值无关): 固定值 = $first"
    echo "    ★ 强指向 (A): 不论塞什么, 同一偏移 driver 都覆盖成同一固定值 = 重定位/固定 fixup."
else
    echo "  → gpu 不全相同. 出现过的不同值:"
    echo "$uniq" | tr '|' '\n' | sed '/^$/d' | sed 's/^/       /'
fi

# ---- 判读 2: t28-t30 (固定值, 变偏移) 各偏移改没改 ----
echo ""
echo "════════ 判读 B组 (t28-t30, 写入值固定, 偏移 0x4f0/0x500/0x510) ════════"
echo "  看每组 gpu 跟写入值(host)比: 改了(gpu!=host)还是没改(gpu==host)."
i=27
while [[ $i -lt ${#RES_OFF[@]} ]]; do
    g="${RES_GPU[$i]:-}"; h="${RES_HOST[$i]:-}"
    if [[ -z "$g" ]]; then verdict="<gpu未抓到>"
    elif [[ "$g" == "$h" ]]; then verdict="gpu==host  -> driver 没改这个偏移"
    else verdict="gpu!=host  -> driver 改了这个偏移"; fi
    printf "    t%d @%s : %s\n" "$((i+1))" "${RES_OFF[$i]}" "$verdict"
    i=$((i+1))
done
echo "  · 若 0x4e0 被改、0x4f0/0x500/0x510 不被改 -> driver 只挑特定偏移动手 (重定位表登记的点), 再次印证 A."
echo "  · 若都被改 -> 改写不只认偏移, 需再想."

echo ""
echo "  (完整 dump 段: grep -E '==== DUMP|insn|host:|gpu :|host!=gpu' $LOG_DIR/pw_t1.log)"