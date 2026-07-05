#!/bin/bash
# run_vllm_experiments.sh — vLLM analog of run_llama_server_experiments.sh.
#
# Each label runs ONE python3 bench_vllm.py process; bench_vllm.py loads the
# model once and sweeps the full (batch_size × max_tokens) grid internally.
# This is the symmetric counterpart to llama-server's "one server per label".
#
# LD_PRELOAD is process-scoped, so the entire sweep for a given label runs
# under the same hook state — exactly the comparison we want.
#
# Output JSONL schema matches the llama-server bench, so the same aggregator
# ingests both result files.

set -u

TS=$(date +%Y%m%d_%H%M%S)
RESULTS="results_vllm_${TS}.jsonl"
LOG="run_vllm_${TS}.log"

# --- config ---
# AWQ-quantized Qwen2.5-7B by default (matches bench_vllm.py defaults).
# To use a different model, change MODEL + QUANTIZATION + DTYPE together:
#   AWQ:                    quant="awq",   dtype="float16"
#   GPTQ:                   quant="gptq",  dtype="float16"
#   fp16/bf16 (no quant):   quant="",      dtype="bfloat16"
# Note: vLLM does NOT support GGUF — that's llama.cpp territory.
MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
QUANTIZATION="awq"
DTYPE="float16"
GPU_MEM=0.85

# Same sweep grid as the llama-server bench so cross-engine comparison is fair.
BATCH_SIZES="2,4,8,16,32,48"
MAX_TOKENS_LIST="256,512"
ITERATIONS=3

BENCH=./bench_vllm.py

# label : path to .so   (empty path = no LD_PRELOAD = baseline)
LIBS=(
    "baseline:"
    "ctr:$PWD/libhook_simple_ctr_sm_89.so"
    "gcm:$PWD/libhook_simple_gcm_sm_89.so"
)

# --- sanity checks ---
[ -f "$BENCH" ] || { echo "ERROR: bench script not found: $BENCH" >&2; exit 1; }
for entry in "${LIBS[@]}"; do
    libpath="${entry#*:}"
    if [ -n "$libpath" ] && [ ! -f "$libpath" ]; then
        echo "ERROR: hook library not found: $libpath" >&2
        exit 1
    fi
done
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not in PATH" >&2; exit 1; }

echo "Results -> $RESULTS"
echo "Log     -> $LOG"
echo "Model    : $MODEL"
echo "Quant    : ${QUANTIZATION:-none}  dtype=$DTYPE  gpu_mem=$GPU_MEM"
echo "Sweep    : batch_sizes=$BATCH_SIZES  max_tokens=$MAX_TOKENS_LIST  iters=$ITERATIONS"
echo "Labels   : $(printf '%s ' "${LIBS[@]%%:*}")"
echo

# --- helpers ---
# Trap Ctrl-C / SIGTERM. Foreground pipeline children receive the signal
# from the same terminal process group, so they exit naturally; we just
# print a marker and bail out cleanly.
trap 'echo; echo "Interrupted." >&2; exit 130' INT TERM

run_label() {
    local label="$1"
    local libpath="$2"

    echo "=== running label=$label ===" | tee -a "$LOG"

    # stdbuf -o0 -e0  -> hook printfs reach the log/terminal in real time
    # 2>&1 | tee -a   -> see progress live AND keep a full transcript
    # PIPESTATUS[0]   -> capture python's exit code, not tee's
    if [ -z "$libpath" ]; then
        # baseline: no LD_PRELOAD
        stdbuf -o0 -e0 python3 "$BENCH" \
            --model "$MODEL" \
            --quantization "$QUANTIZATION" \
            --dtype "$DTYPE" \
            --gpu-mem "$GPU_MEM" \
            --batch-sizes "$BATCH_SIZES" \
            --max-tokens-list "$MAX_TOKENS_LIST" \
            --iterations "$ITERATIONS" \
            --label "$label" \
            --output "$RESULTS" 2>&1 | tee -a "$LOG"
    else
        env LD_PRELOAD="$libpath" \
            stdbuf -o0 -e0 python3 "$BENCH" \
            --model "$MODEL" \
            --quantization "$QUANTIZATION" \
            --dtype "$DTYPE" \
            --gpu-mem "$GPU_MEM" \
            --batch-sizes "$BATCH_SIZES" \
            --max-tokens-list "$MAX_TOKENS_LIST" \
            --iterations "$ITERATIONS" \
            --label "$label" \
            --output "$RESULTS" 2>&1 | tee -a "$LOG"
    fi
    local rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        echo "ERROR: bench exited with code $rc for label=$label" | tee -a "$LOG" >&2
        return 1
    fi
    return 0
}

# --- main sweep ---
for entry in "${LIBS[@]}"; do
    label="${entry%%:*}"
    libpath="${entry#*:}"
    run_label "$label" "$libpath" || exit 1
    sleep 3   # let the GPU release memory before the next label
done

echo
echo "Done. Aggregate with the same script you used for the llama-server run:"
echo "    python3 aggregate.py $RESULTS"

