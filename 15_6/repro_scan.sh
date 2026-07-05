#!/usr/bin/env bash
# repro_scan.sh
# 四组扫描: 测"什么字节特征触发 driver 把指令替换成 BRA 跳桩".
# 每组生成 N 条探针写到 _Z12checksum_ptx5State 的 .text+0x20, 只 load 不 launch,
# dump 0x20 看 gpu: gpu==写入=没触发; gpu 变 BRA(47 79...)=触发. 统计每组触发率.
#
# 组定义 (见 gen_probe.py):
#   g1 opcode=0x992 + bit76-78=110 + 其余随机   (复刻真实密文指纹)
#   g2 opcode=0x992, bit76-78 随机, 其余随机     (去掉ctrl约束)
#   g3 opcode=0x947(合法BRA) + bit76-78=110      (对照, 预期不触发)
#   g4 = g1 (占位, 见脚本末尾说明)
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-./scan_logs}; mkdir -p "$LOG_DIR"
SRC=${SRC:-repro_loadonly.c}
BIN=${BIN:-./repro_loadonly}
GEN=${GEN:-./gen_probe.py}
[[ -f "$GEN" ]] || { echo "✗ 没找到 $GEN"; exit 1; }

CUBIN=${CUBIN:-./cuda_src_ptx.cubin}
[[ -f "$CUBIN" ]] || { echo "✗ 没找到 cubin: $CUBIN"; exit 1; }
echo "✓ cubin: $CUBIN"

rm -f "$LOG_DIR"/scan_*.log 2>/dev/null

if [[ ! -x "$BIN" ]]; then
    [[ -f "$SRC" ]] || { echo "✗ 没找到 $SRC"; exit 1; }
    gcc "$SRC" -o "${BIN#./}" -lcuda || { echo "✗ 编译失败"; exit 1; }
    echo "✓ 编译出 $BIN"
fi

KNAME="_Z12checksum_ptx5State"
OFF="0x20"
N=${N:-20}    # 每组条数

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

norm() { echo "$1" | tr -s ' ' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }

# 跑一条: 写 whex 到 0x20, dump, 返回 gpu 字节
run_one() {
    local whex="$1" log="$2"
    env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
        FUN_NAME_NEEDED_WRITEN_0="$KNAME" \
        OFFSET_NEEDED_WRITTEN_0="$OFF" \
        NEW_HEX_YOU_WANT_TO_WRITE_0="$whex" \
        HOOK_DUMP_FUNC_0="$KNAME" \
        HOOK_DUMP_OFF_0="$OFF" \
        HOOK_DUMP_LEN_0="64" \
        HOOK_DUMP_WHEN=load \
        HOOK_LOG_FILE="$log" "$BIN" "$CUBIN" >/dev/null 2>&1 || true
    awk '/\+0x00020/{f=1;next} f&&/gpu :/{sub(/.*gpu :[[:space:]]*/,"");print;exit}' "$log" 2>/dev/null
}

# 判定: gpu 是否 != 写入值 (不等=被driver改了=触发; 相等=原样保留=未触发)
# 注意要规范化空白再比, 且 gpu 可能含多余尾随字符
is_triggered() {
    local gpu whex
    gpu=$(norm "$1"); whex=$(norm "$2")
    [[ "$gpu" != "$whex" ]]
}

run_group() {
    local g="$1" desc="$2"
    local trig=0 total=0 miss=0
    echo ""
    echo "════════ 组 $g : $desc ════════"
    for ((i=1;i<=N;i++)); do
        local whex gpu log="$LOG_DIR/scan_${g}_${i}.log"
        whex=$(python3 "$GEN" "$g" "$((1000*${g#g} + i))")
        gpu=$(run_one "$whex" "$log")
        total=$((total+1))
        if [[ -z "$gpu" ]]; then
            miss=$((miss+1))
            printf "  %2d 写:%s\n      gpu:<未抓到>\n" "$i" "$whex"
        elif is_triggered "$gpu" "$whex"; then
            trig=$((trig+1))
            local mark=""
            [[ "$(norm "$gpu")" == 47\ 79* ]] && mark=" (=BRA跳桩)"
            printf "  %2d 写:%s\n      gpu:%s  [触发: 被改]%s\n" "$i" "$whex" "$(norm "$gpu")" "$mark"
        else
            printf "  %2d 写:%s\n      gpu:%s  [未触发: 原样保留]\n" "$i" "$whex" "$(norm "$gpu")"
        fi
    done
    echo "  --- 组 $g 触发率: $trig/$total (未抓到 $miss) ---"
    eval "RATE_$g=\"$trig/$total\""
}

run_group g1 "opcode=0x992 + bit76-78=110 + 其余随机 (复刻真实密文)"
run_group g2 "opcode=0x992, bit76-78 随机, 其余随机"
run_group g3 "opcode=0x947(合法BRA) + bit76-78=110 (对照)"
run_group g4 "opcode随机, 只锁 bit76-78=110, 其余随机"

echo ""
echo "════════════════════ 汇总 ════════════════════"
echo "  g1 (完整指纹)        触发率: ${RATE_g1:-?}"
echo "  g2 (只锁opcode)      触发率: ${RATE_g2:-?}"
echo "  g3 (合法opcode对照)  触发率: ${RATE_g3:-?}"
echo "  g4 (只锁bit76-78)    触发率: ${RATE_g4:-?}"
echo ""
echo "════════ 判读 ════════"
echo "  · g1 全触发 + g3 零触发  -> opcode 是关键: opcode=0x992(非法)触发, 合法opcode不触发."
echo "    => 解决方向: 让密文 opcode 落在合法值, driver 就不替换."
echo "  · g1≈g2 (放开bit76-78触发率不变) -> bit76-78 不影响触发, 只 opcode 决定."
echo "  · g4 触发率高 (光锁bit76-78,opcode随机也触发) -> 多数随机opcode本就非法, 符合预期;"
echo "    若 g4 明显低于 g1 -> bit76-78 反而是'抑制触发'的关键位, 需再看."
echo "  · g3 也触发 -> 不只 opcode, 连合法BRA都被换, 触发条件另有其因."