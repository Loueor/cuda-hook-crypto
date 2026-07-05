#!/usr/bin/env bash
# vLLM + CUDA hook 分阶段冒烟测试 wrapper.
# 用法: ./run_smoke.sh <stage 0-7> [vllm_smoke.py 的额外参数, 如 --allow-divergence]
set -euo pipefail

STAGE=${1:?用法: $0 <stage 0-8> [extra args]}
shift || true
EXTRA_ARGS=("$@")

# ★ 默认: python 收到的 stage 跟 shell stage 一致.
#   stage 7 之类的"hook 配置变体"会 override 这个, 复用其它 stage 的 python 测试逻辑.
PY_STAGE="$STAGE"

HOOK_SO=./libhook_sm_89.so
LOG_DIR=./smoke_logs
mkdir -p "$LOG_DIR"

if [[ ! -f "$HOOK_SO" ]]; then
    echo "✗ 找不到 $HOOK_SO. 请先: make clean && make GPU_ARCH=sm_89" >&2
    exit 1
fi

# 自动找 python (现代 Ubuntu 一般只有 python3)
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
if [[ -z "$PYTHON_BIN" ]]; then
    echo "✗ 找不到 python3 或 python. 请设 PYTHON_BIN=/path/to/python" >&2
    exit 1
fi

# 干净环境, 防止上次残留
unset LD_PRELOAD HOOK_PASSTHROUGH HOOK_LOG_FILE HOOK_LOG_LEVEL HOOK_STATS_DIR
unset HOOK_ENABLE_COPY HOOK_ENCRYPT_COPY HOOK_ENABLE_CUBIN HOOK_ENCRYPT_CUBIN
unset HOOK_ENCRYPT_VLLM_ONLY

HOOK_LOG="$LOG_DIR/hook_stage${STAGE}.log"
PY_LOG="$LOG_DIR/py_stage${STAGE}.log"
STATS_DIR="$LOG_DIR/stage${STAGE}_stats"

# 清理上次的 stats 文件 (避免老数据混入)
rm -rf "$STATS_DIR"
mkdir -p "$STATS_DIR"

case "$STAGE" in
    0)
        echo "▶ stage 0: 无 hook baseline"
        ;;
    1)
        echo "▶ stage 1: passthrough hook"
        export LD_PRELOAD="$HOOK_SO"
        export HOOK_PASSTHROUGH=1
        export HOOK_LOG_FILE="$HOOK_LOG"
        export HOOK_LOG_LEVEL=warn
        export HOOK_STATS_DIR="$(realpath "$STATS_DIR")"
        ;;
    2|3|4|5|6)
        echo "▶ stage $STAGE: 完整 hook 启用"
        export CUKEX_VERIFY_KEY=1
        export CUKEX_GRID_SIZE=1
        export CUKEX_BLOCK_SIZE=1
        export HOOK_FIX_GPU_TEXT=1
        export HOOK_PASSTHROUGH=0
        export HOOK_DIFF_RELOC=0
        export HOOK_DEBUG_DIFF=1
        export LD_PRELOAD="$HOOK_SO"
        export HOOK_LOG_FILE="$HOOK_LOG"
        export HOOK_LOG_LEVEL=debug
        export HOOK_STATS_DIR="$(realpath "$STATS_DIR")"
        export HOOK_ENCRYPT_VLLM_ONLY=0
        ;;
    7)
        echo "▶ stage 7: copy-only (cubin passthrough)"
        export LD_PRELOAD="$HOOK_SO"
        export HOOK_ENABLE_COPY=1
        export HOOK_ENCRYPT_COPY=1
        export HOOK_ENABLE_CUBIN=0          # ★ cubin 整条路径 passthrough
        export HOOK_LOG_FILE="$HOOK_LOG"
        export HOOK_LOG_LEVEL=warn
        export HOOK_STATS_DIR="$(realpath "$STATS_DIR")"
        PY_STAGE=2                          # ★ 借用 vllm_smoke.py 的 stage 2 测试逻辑 (eager + 1 prompt × 16 tok)
        ;;
    8)
        echo "▶ stage 8: copy-only (cubin passthrough) × async + graph bench"
        export LD_PRELOAD="$HOOK_SO"
        export HOOK_ENABLE_COPY=1
        export HOOK_ENCRYPT_COPY=1
        export HOOK_ENABLE_CUBIN=0          # ★ cubin passthrough, 跟 stage 7 同
        export HOOK_LOG_FILE="$HOOK_LOG"
        export HOOK_LOG_LEVEL=info          # bench 跑不要 debug 日志, 太吵
        export HOOK_STATS_DIR="$(realpath "$STATS_DIR")"
        PY_STAGE=6                          # ★ 借用 stage 6 (async + graph + 4 prompts × 128 tok × 3 iter)
        ;;
    *)
        echo "✗ 未知 stage: $STAGE (合法范围 0-7)" >&2
        exit 1
        ;;
esac

echo "  python 解释器 → $PYTHON_BIN"
echo "  python stage  → $PY_STAGE$([ "$PY_STAGE" != "$STAGE" ] && echo " (借用)" || echo "")"
echo "  python 输出   → $PY_LOG"
[[ -n "${HOOK_LOG_FILE:-}" ]] && echo "  hook log      → $HOOK_LOG_FILE"
[[ -n "${HOOK_STATS_DIR:-}" ]] && echo "  hook stats    → $HOOK_STATS_DIR/"
echo ""

set +e
"$PYTHON_BIN" vllm_smoke.py --stage "$PY_STAGE" "${EXTRA_ARGS[@]}" 2>&1 | tee "$PY_LOG"
PY_EXIT=${PIPESTATUS[0]}
set -e

echo ""
if [[ "$PY_EXIT" -eq 0 ]]; then
    echo "✓ stage $STAGE OK"
else
    echo "✗ stage $STAGE FAILED (python exit=$PY_EXIT)"
fi

# ─────────────────────────────────────────────────────────────────
# 每进程 SIGUSR1 snapshot
# ─────────────────────────────────────────────────────────────────
if [[ -n "${HOOK_STATS_DIR:-}" ]]; then
    shopt -s nullglob
    stats_files=("$HOOK_STATS_DIR"/hook_stats_pid*.log)
    shopt -u nullglob

    if [[ ${#stats_files[@]} -gt 0 ]]; then
        echo ""
        echo "──── SIGUSR1 snapshot ${#stats_files[@]} 个进程的 stats ────"
        for f in "${stats_files[@]}"; do
            echo ""
            echo "════════ $(basename "$f") ════════"
            cat "$f"
        done
    else
        echo ""
        echo "── (没有 stats 文件; 如果是 stage 0 正常, 否则 SIGUSR1 handler 没触发)"
    fi
fi

# ─────────────────────────────────────────────────────────────────
# 主 hook log tail (作为补充)
# ─────────────────────────────────────────────────────────────────
if [[ -n "${HOOK_LOG_FILE:-}" && -f "${HOOK_LOG_FILE}" ]]; then
    echo ""
    echo "──── 主 hook log tail (最后 30 行, 完整在 $HOOK_LOG_FILE) ────"
    tail -30 "${HOOK_LOG_FILE}"
fi

exit "$PY_EXIT"