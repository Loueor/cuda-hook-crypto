#!/usr/bin/env bash
# repro_logspace.sh
# 复现日志里 RangeFactories 的 logspace kernel 在 .text+0x6f0 的 fixed=1, 并看清那条 reloc.
# 放在 ~/LLM_test/24_5/ 里跑 (有 libhook_sm_89.so). 用法: ./repro_logspace.sh
set -uo pipefail

HOOK_SO=${HOOK_SO:-./libhook_sm_89.so}
[[ -f "$HOOK_SO" ]] || { echo "✗ 没找到 $HOOK_SO"; exit 1; }

# 日志落点: 默认当前目录. 想放别处直接覆盖: LOG_DIR=/tmp ./repro_logspace.sh
LOG_DIR=${LOG_DIR:-.}
mkdir -p "$LOG_DIR"

# 日志里 fixed=1 的那个 kernel 的全名 (用于过滤/反汇编定位)
KFULL='_ZN50_GLOBAL__N__fa15d16e_17_RangeFactories_cu_38772b0829elementwise_kernel_with_indexIlZZZN2at6native17logspace_cuda_outERKN3c106ScalarES6_ldRNS1_6TensorEENKUlvE0_clEvENKUlvE4_clEvEUllE_EEvT_T0_PN15function_traitsISD_E11result_typeE'
# 这个变体在 logspace 诸多实例里的唯一片段
KUNIQ='logspace_cuda_outERKN3c106ScalarES6_ldRNS1_6TensorEENKUlvE0_clEvENKUlvE4'

echo "════════ 方式 A: torch 触发同一个 fatbin 加载 (最可靠, 直接复现日志) ════════"
echo "  (整个 RangeFactories fatbin 一次加载 78 kernel; 走 PyTorch, 但 reloc 是 driver 干的)"
# ↓ 与 run_smoke.sh 的 2|3|4|5|6) 块完全对齐.
#   (你那边 HOOK_ENABLE_CUBIN/HOOK_ENCRYPT_CUBIN 靠 hook 默认值开启; 独立脚本里显式写上更稳)
LD_PRELOAD="$HOOK_SO" HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 \
    HOOK_FIX_GPU_TEXT=1 HOOK_PASSTHROUGH=0 HOOK_DIFF_RELOC=0 HOOK_DEBUG_DIFF=1 \
    HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info HOOK_LOG_FILE=$LOG_DIR/repro_fix.log \
    python3 repro_logspace.py
echo "  ---- 这个 kernel 的 FIX 结果 (应看到 restored .text+0x6f0 + fixed=1) ----"
grep -E "logspace_cuda_out.*NKUlvE0_clEvENKUlvE4.*(restored|fixed=[1-9])" $LOG_DIR/repro_fix.log \
  || grep -E "restored .text|fixed=[1-9]" $LOG_DIR/repro_fix.log | head

echo ""
echo "  ---- 再用 DIFF 模式跑一次, 看它是 KNOWN 还是 MISSED + 改前/改后字节 ----"
LD_PRELOAD="$HOOK_SO" HOOK_ENABLE_CUBIN=1 HOOK_DIFF_RELOC=1 HOOK_PASSTHROUGH=0 \
    HOOK_LOG_LEVEL=info HOOK_LOG_FILE=$LOG_DIR/repro_diff.log \
    python3 repro_logspace.py
grep -E "logspace_cuda_out.*NKUlvE0_clEvENKUlvE4|MISSED|KNOWN|before\(nvcc\)|after \(gpu\)" $LOG_DIR/repro_diff.log \
  | grep -A2 "NKUlvE0_clEvENKUlvE4" | head -20 \
  || grep -E "MISSED|KNOWN|changed=" $LOG_DIR/repro_diff.log | head

echo ""
echo "════════ 方式 B: 抽真实 cubin → 纯 C load_only 加载 (零 PyTorch, 证明 reloc 与框架无关) ════════"
TORCH_DIR=$(python3 -c "import torch,os;print(os.path.dirname(torch.__file__))" 2>/dev/null || true)
TORCH_SO="${TORCH_SO:-$TORCH_DIR/lib/libtorch_cuda.so}"
if [[ ! -f "$TORCH_SO" ]]; then
    echo "  跳过 (找不到 $TORCH_SO; 设 TORCH_SO=路径 可启用)"
else
    [[ -x ./load_only ]] || { echo "  先编译 load_only: gcc load_only.c -o load_only -I/usr/local/cuda/include -lcuda"; }
    echo "  抽 cubin (★较重: 会抽出 libtorch 全部 cubin, 几 GB / 几分钟; 只做一次)..."
    mkdir -p /tmp/tc && (cd /tmp/tc && rm -f ./*.cubin 2>/dev/null; cuobjdump --extract-elf all "$TORCH_SO" >/dev/null 2>&1) || true
    # 只挑你 sm_89 能跑的 arch. CUDA 小版本前向兼容: sm_86(Ampere) 的 SASS 能在
    #   sm_89(Ada, 同主版本 8) 上跑; sm_90(Hopper)/sm_100/sm_120(Blackwell) 是别的
    #   主版本, 跑不了 (硬塞会 rc=209). sm_89 原生优先, 否则退 sm_86.
    HIT=$(cd /tmp/tc && for c in *.sm_89.cubin *.sm_86.cubin; do
            [[ -f "$c" ]] && grep -q "17logspace_cuda_out" "$c" && { echo "$c"; break; }
          done)
    if [[ -n "${HIT:-}" ]]; then
        CUBIN="/tmp/tc/$(basename "$HIT")"
        echo "  找到含 logspace 的 cubin: $CUBIN ($(stat -c%s "$CUBIN") 字节)"
        if [[ -x ./load_only ]]; then
            echo "  --- 纯 C 加载它 (FIX 模式), 看是否同样 fixed=1 @0x6f0 ---"
            LD_PRELOAD="$HOOK_SO" HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 \
                HOOK_FIX_GPU_TEXT=1 HOOK_PASSTHROUGH=0 HOOK_DIFF_RELOC=0 HOOK_DEBUG_DIFF=1 \
                HOOK_ENCRYPT_VLLM_ONLY=0 HOOK_LOG_LEVEL=info HOOK_LOG_FILE=$LOG_DIR/repro_c.log \
                ./load_only "$CUBIN"
            grep -E "logspace_cuda_out.*NKUlvE0_clEvENKUlvE4.*(restored|fixed=[1-9])" $LOG_DIR/repro_c.log \
              || grep -E "restored .text|fixed=[1-9]" $LOG_DIR/repro_c.log | head
        fi
        echo ""
        echo "  --- 这条 reloc 到底是什么指令? nvdisasm 看 logspace kernel 的 0x6f0 ---"
        nvdisasm -c "$CUBIN" > /tmp/rf_disasm.txt 2>/dev/null || true
        awk -v k="$KUNIQ" 'index($0,k){p=1;n=0} p{print;n++; if(n>270)p=0}' /tmp/rf_disasm.txt \
            | grep -nE "/\*0*6f0\*/" -B3 -A3 | head -20
        echo "  (完整反汇编在 /tmp/rf_disasm.txt; 全名: $KFULL)"
    else
        echo "  没在 sm_89/sm_86 的 cubin 里找到 logspace (抽取失败, 或这台机的 RangeFactories"
        echo "    只有别的 arch); 方式 A 的结果已足够复现, 方式 B 可跳过."
    fi
fi

echo ""
echo "════════ 看什么 ════════"
echo "  - 0x6f0 那条指令引用了什么符号 (@lo/@hi(...) / 常量bank / 全局) = 这次 reloc 的本体."
echo "  - DIFF 标 [★ MISSED] = parser 漏标的就是它; 改前(nvcc)/改后(gpu) 能看出 driver 填了什么."
echo "  - 方式 B 零 PyTorch 也同样 fixed=1 → 证明 reloc 纯粹是 cubin+driver 的行为, 与框架无关."