#!/usr/bin/env bash
# repro_fill.sh
# 在 FIX / DIFF / DEBUG_DIFF / BEFORE_LAUNCH 四种模式下跑标准 torch fill
# (触发 FillFunctor fatbin), 看是否出现 reloc (fixed>=1 / changed>=1),
# 并自动反汇编每个 fixed=1 的偏移 (带指令编码 + 小端内存序字节).
#
# 目的: 验证 reloc 是 driver 正常加载行为 (与 vLLM / 加密无关) —— standalone 也复现.
#       并用模式4 判别 driver 改写是【内容相关】(只动密文) 还是【launch 时机重定位】.
# 用法: 放在有 libhook_sm_89.so 的目录, ./repro_fill.sh
#       想换日志目录: LOG_DIR=/tmp ./repro_fill.sh
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }
LOG_DIR=${LOG_DIR:-.}; mkdir -p "$LOG_DIR"
PY=${PY:-repro_fill.py}
[[ -f "$PY" ]] || { echo "✗ 没找到 $PY"; exit 1; }

COMMON=(HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 HOOK_PASSTHROUGH=0
        HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info)

echo "════════ 模式 1: FIX  (加密 + 加载后修复 driver 改的字节) ════════"
# HOOK_DUMP_KERNEL_MATCH/HOOK_DUMP_DIR: 让 hook 把它【实际处理的那份明文 cubin】
#   dump 出来 (加密前), 供下面反汇编 —— 零歧义, 不用从 libtorch 猜 arch/TU.
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=1 HOOK_DIFF_RELOC=0 HOOK_DEBUG_DIFF=0 \
    HOOK_DUMP_KERNEL_MATCH=_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIN3c1013Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_ HOOK_DUMP_DIR="$LOG_DIR" \
    HOOK_LOG_FILE="$LOG_DIR/fill_fix.log" python3 "$PY"
echo "  ---- driver 改过的 kernel + 偏移 (fixed>=1) ----"
grep -E "restored \.text\+0x" "$LOG_DIR/fill_fix.log" || echo "  (无 fixed>=1)"
echo "  fixed>=1 总数: $(grep -cE 'restored \.text\+0x' "$LOG_DIR/fill_fix.log")"

echo ""
echo "════════ 模式 2: DIFF  (不加密, 明文加载, 看 driver 是否改明文) ════════"
# 注: HOOK_DIFF_RELOC 已更名 HOOK_DIFF_LOAD_NOENCRYPT (旧名仍兼容). 这里在 LOAD 后比.
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=0 HOOK_DIFF_LOAD_NOENCRYPT=1 HOOK_DEBUG_DIFF=0 \
    HOOK_LOG_FILE="$LOG_DIR/fill_diff.log" python3 "$PY"
echo "  ---- 明文是否被 driver 改 (changed / MISSED / KNOWN) ----"
grep -E "changed=[1-9]|\[.*MISSED|\[.*KNOWN|missed=[1-9]" "$LOG_DIR/fill_diff.log" | head -20 \
  || echo "  (无 changed>=1 / 无 missed —— 注意: 这不代表没 reloc, 见下方说明)"

echo ""
echo "════════ 模式 3: DEBUG_DIFF  (load 存快照, launch 时再 diff) ════════"
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=0 HOOK_DIFF_RELOC=0 HOOK_DEBUG_DIFF=1 \
    HOOK_LOG_FILE="$LOG_DIR/fill_dbg.log" python3 "$PY"
echo "  ---- launch 时 GPU 字节 vs 快照 ----"
grep -E "DIFF (MATCH|MISMATCH)" "$LOG_DIR/fill_dbg.log" | sort | uniq -c | head
grep -E "DIFF MISMATCH" "$LOG_DIR/fill_dbg.log" | head || true

echo ""
echo "════════ 模式 4: BEFORE_LAUNCH  (不加密, 在 launch 前比明文) ════════"
# 跟模式2(DIFF)同样不加密, 区别在比对时机: 模式2 在 load 后立刻比, 这里推迟到
# kernel 真正 launch 之前再比. 用途: 判断 driver 在 load→launch 之间有没有动过
# 【明文】—— 区分 "driver 只动密文(内容相关)" vs "load 时测太早(launch 时机)".
env LD_PRELOAD="$HOOK_SO" "${COMMON[@]}" \
    HOOK_FIX_GPU_TEXT=0 HOOK_DIFF_LOAD_NOENCRYPT=0 \
    HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT=1 HOOK_DEBUG_DIFF=0 \
    HOOK_LOG_FILE="$LOG_DIR/fill_before_launch.log" python3 "$PY"
echo "  ---- launch 前: 明文是否被 driver 改 (PTDIFF changed>=1) ----"
grep -E "PTDIFF '[^']+': scanned=" "$LOG_DIR/fill_before_launch.log" | grep -v "changed=0 " | head -20 \
  || echo "  (全部 changed=0 — launch 前明文仍与 nvcc 一致, driver 没碰明文)"
echo "  changed>=1 的 kernel 数: $(grep -E "PTDIFF '[^']+': scanned=" "$LOG_DIR/fill_before_launch.log" | grep -v "changed=0 " | wc -l)"
echo "  ---- 被改的具体偏移 (拿来跟模式1 FIX 的 restored 偏移对比) ----"
grep -E "PTDIFF '[^']+' \.text\+0x" "$LOG_DIR/fill_before_launch.log" | head -20 || echo "  (无 — 明文 launch 前没被改)"

echo ""
echo "════════ 反汇编 + 原始字节 (fixed=1 的指令) ════════"
mapfile -t HITS < <(
  grep -E "restored \.text\+0x" "$LOG_DIR/fill_fix.log" \
  | sed -E "s/.*FIX '([^']+)':[[:space:]]*restored[[:space:]]*\.text\+(0x[0-9a-fA-F]+).*/\1|\2/"
)

# cuobjdump 的 64-bit 大端 hex 字 → 小端(内存序)字节串
le_bytes() { local w=${1#0x}; w=$(printf '%016s' "$w" | tr ' ' 0)
             local o="" i; for ((i=14;i>=0;i-=2)); do o+="${w:$i:2} "; done; printf '%s' "$o"; }

if [[ ${#HITS[@]} -eq 0 ]]; then
    echo "  (没有 fixed=1, 无需反汇编)"
else
    # 用 hook 自己 dump 的【加密前明文 cubin】(模式1 已设 HOOK_DUMP_KERNEL_MATCH=FillFunctor)
    CUBIN=$(ls -t "$LOG_DIR"/dump_pid*FillFunctor*.fatbin 2>/dev/null | head -1)
    if [[ -n "$CUBIN" ]]; then
        echo "  ✓ 用 hook dump 的真身 cubin: $CUBIN  ($(stat -c%s "$CUBIN") 字节, 加密前明文)"
    elif command -v cuobjdump >/dev/null; then
        echo "  ⚠ 没找到 hook dump 文件; 退回从 libtorch 抽 + 按大小匹配"
        SIZE=$(grep -oE "found in [0-9]+ bytes" "$LOG_DIR/fill_fix.log" | grep -oE "[0-9]+" | sort -rn | head -1)
        TORCH_DIR=$(python3 -c "import torch,os;print(os.path.dirname(torch.__file__))" 2>/dev/null||true)
        TORCH_SO="${TORCH_SO:-$TORCH_DIR/lib/libtorch_cuda.so}"
        mkdir -p /tmp/tcf && (cd /tmp/tcf && rm -f ./*.cubin 2>/dev/null
                              cuobjdump --extract-elf all "$TORCH_SO" >/dev/null 2>&1)||true
        for c in /tmp/tcf/*.cubin; do
            [[ -f "$c" && -n "${SIZE:-}" && "$(stat -c%s "$c")" == "$SIZE" ]] \
              && grep -q "11FillFunctor" "$c" && { CUBIN="$c"; break; }
        done
        [[ -n "$CUBIN" ]] && echo "  按大小($SIZE)选中: $CUBIN"
    fi

    if [[ -z "${CUBIN:-}" ]]; then
        echo "  (没拿到 cubin, 跳过)"
    elif ! command -v cuobjdump >/dev/null; then
        echo "  (没有 cuobjdump, 无法出编码 hex)"
    else
        # cuobjdump -sass: 每个 function 偏移从 /*0000*/ 重新算 → 跟日志 .text+0xNN 对齐,
        # 且每条指令自带 16 字节编码 (两个 64-bit 大端字; nvdisasm 不给编码, 所以用 cuobjdump).
        SASS=/tmp/fill_sass.txt
        cuobjdump -sass "$CUBIN" > "$SASS" 2>/dev/null || true
        for h in "${HITS[@]}"; do
            kname=${h%|*}; koff=${h#*|}
            rawhex=$(printf '%x' "$((koff))")
            echo ""
            echo "  ─── .text+$koff  @ ${kname:0:64} ───"
            # 1) 抽出该 function 那一段
            seg=$(awk -v k="$kname" '
                /Function[ \t]*:/ {
                    n=$0; sub(/.*Function[ \t]*:[ \t]*/,"",n); sub(/[ \t]+$/,"",n)
                    grab=(n==k); if(grab) print; next
                }
                grab { print }
            ' "$SASS")
            if [[ -z "$seg" ]]; then
                echo "    ⚠ cuobjdump 里没这个 function 名 (mangled 不符? dump 是别的 arch?)"; continue
            fi
            # 2) 段内定位 /*0xNNN*/ 那条 + 下一行(高 64 位)
            ln=$(printf '%s\n' "$seg" | grep -nE "/\*0*${rawhex}\*/" | head -1 | cut -d: -f1)
            if [[ -z "$ln" ]]; then
                echo "    ⚠ 偏移 $koff 不在该 function 内 (越界? 看 fix.log 里该 kernel 的 len)"; continue
            fi
            pair=$(printf '%s\n' "$seg" | sed -n "${ln},$((ln+1))p")
            mnem=$(printf '%s\n' "$pair" | sed -n '1p' \
                   | sed -E 's#[[:space:]]*/\* 0x[0-9a-fA-F]{16} \*/##g; s/^[[:space:]]*//; s/[[:space:]]+$//')
            mapfile -t W < <(printf '%s\n' "$pair" \
                             | grep -oE '/\* 0x[0-9a-fA-F]{16} \*/' | grep -oE '0x[0-9a-fA-F]{16}')
            low=${W[0]:-}; high=${W[1]:-}
            echo "    指令          : $mnem"
            if [[ -n "$low" && -n "$high" ]]; then
                echo "    cuobjdump编码 : $low  $high   (低64  高64)"
                echo "    小端(内存序)  : $(le_bytes "$low")$(le_bytes "$high") (= 日志/on-GPU 同序, 直接比这行)"
            else
                echo "    ⚠ 没解析到编码 hex"
            fi
        done
        echo ""
        echo "  >> 验证: 上面'小端(内存序)'是该指令【加密前明文】字节. 跟模式3(fill_dbg.log)里同 kernel"
        echo "     同偏移的 'on GPU' 那行字节比较:"
        echo "       · 明文 == on GPU 的值  → driver 把密文写回成了明文值 → 是加载期重定位/fixup;"
        echo "         再看'指令'是不是 LDC / MOV c[..] / 地址load / CALL 这类【可重定位】指令即可坐实."
        echo "       · 明文 != on GPU 的值  → on GPU 是运行期解析出的另一个地址 → 同样是重定位."
        echo "       · 指令是纯算术/分支 且 两者还相等 → 才需考虑非重定位的别的原因."
    fi
fi

echo ""
echo "════════ 怎么读 ════════"
echo "  · 模式1 有 fixed>=1  → driver 加载时确实改了这些字节 (这些偏移就是 driver 动手的点)."
echo "  · 模式2 changed=0 (load 后比明文) → 明文加载时 driver 没改明文."
echo "  · 模式4 (launch 前比明文) 是关键判别:"
echo "       - PTDIFF 全 changed=0 → driver 从头到尾没碰明文, 只在看到密文(乱码)时才替换"
echo "         → 【内容相关】: 问题是 driver 把我们的密文换成它自己的指令, 不是时机问题."
echo "       - PTDIFF changed>=1 且偏移 == 模式1 restored 偏移 → driver 对明文也改, 但在 launch 时"
echo "         → load 时(模式2)测太早, 这其实是 launch 时机重定位."
echo "  · 模式3 launch MISMATCH → 加密路径下 load 之后又被改 (与模式4 互为印证)."
echo "  · 反汇编看那几条指令: 是分支 (BRA, 像 logspace 0x6f0) 还是引用符号/常量."