#!/bin/bash
# run_llama_server_experiments.sh — for each hook label, start llama-server
# with the appropriate LD_PRELOAD, run the client-side bench across the full
# (batch_size x max_tokens) sweep, then shut the server down.
#
# Output schema is identical to run_experiments.sh / bench_vllm.py, so the
# resulting JSONL drops into the same aggregator as the vLLM run.

set -u
# 让 localhost 流量绕过 HTTP 代理（Clash/v2ray 之类）
export no_proxy="127.0.0.1,localhost,::1"
export NO_PROXY="127.0.0.1,localhost,::1"
TS=$(date +%Y%m%d_%H%M%S)
RESULTS="results_llama_server_${TS}.jsonl"
LOG="run_llama_server_${TS}.log"

# --- config ---
MODEL="qwen2.5-7b-instruct-q4_k_m.gguf"
SERVER_BIN=./llama.cpp/build/bin/llama-server
HOST=127.0.0.1
PORT=8080

# Wider batch sweep so we cross the roofline knee (~batch 18 for 4-bit on
# 4080 SUPER); two output lengths so we can separate prefill-dominated and
# decode-dominated regimes.
BATCH_SIZES=(2 4 8 16 32 48)
MAX_TOKENS_LIST=(256 512)
ITERATIONS=3

NP=48                       # parallel slots — must be >= max(BATCH_SIZES)
# Total KV-cache context. llama-server divides this evenly across NP slots,
# so per-slot context = CTX/NP. Each slot must hold (prompt + max_tokens),
# i.e. roughly 32 + 512 = 544 tokens with our PROMPT_POOL. Use 1024/slot
# for headroom -> CTX = NP * 1024.
CTX=$(( NP * 1024 ))

BENCH=./bench_llama_server.py

# label : path to .so   (empty path = no LD_PRELOAD = baseline)
LIBS=(
    "baseline:"
    "ctr:$PWD/libhook_simple_ctr_sm_89.so"
    "gcm:$PWD/libhook_simple_gcm_sm_89.so"
)

# --- sanity checks ---
[ -x "$SERVER_BIN" ] || { echo "ERROR: server binary not executable: $SERVER_BIN" >&2; exit 1; }
[ -f "$MODEL" ]      || { echo "ERROR: model not found: $MODEL" >&2; exit 1; }
[ -f "$BENCH" ]      || { echo "ERROR: bench script not found: $BENCH" >&2; exit 1; }
for entry in "${LIBS[@]}"; do
    libpath="${entry#*:}"
    if [ -n "$libpath" ] && [ ! -f "$libpath" ]; then
        echo "ERROR: hook library not found: $libpath" >&2
        exit 1
    fi
done

echo "Results -> $RESULTS"
echo "Log     -> $LOG"
echo "Server   : NP=$NP slots, CTX=$CTX (per-slot=$((CTX/NP)))"
echo

# --- helpers ---
SERVER_PID=""

start_server() {
    local libpath="$1"
    local label="$2"

    local log_offset=0
    [ -f "$LOG" ] && log_offset=$(wc -l < "$LOG")

    echo "--- starting server (label=$label) ---" | tee -a "$LOG"
    if [ -z "$libpath" ]; then
        "$SERVER_BIN" -m "$MODEL" -ngl 99 -c "$CTX" -np "$NP" \
            --cont-batching --host "$HOST" --port "$PORT" \
            >>"$LOG" 2>&1 &
    else
        env LD_PRELOAD="$libpath" \
            "$SERVER_BIN" -m "$MODEL" -ngl 99 -c "$CTX" -np "$NP" \
            --cont-batching --host "$HOST" --port "$PORT" \
            >>"$LOG" 2>&1 &
    fi
    SERVER_PID=$!

    local ready_marker="all slots are idle"
    local waited=0
    local max_wait=180
    while [ $waited -lt $max_wait ]; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "ERROR: server process died during startup" | tee -a "$LOG" >&2
            return 1
        fi
        if tail -n +$((log_offset + 1)) "$LOG" 2>/dev/null | grep -q "$ready_marker"; then
            local http_ok=0
            for _ in 1 2 3 4 5; do
                if command -v curl >/dev/null 2>&1; then
                    local code
                    code=$(curl -sS -o /dev/null -w "%{http_code}" \
                                "http://${HOST}:${PORT}/v1/models" 2>/dev/null || echo "000")
                    if [ "$code" = "200" ]; then
                        http_ok=1
                        break
                    fi
                elif command -v wget >/dev/null 2>&1; then
                    if wget -q -O /dev/null "http://${HOST}:${PORT}/v1/models"; then
                        http_ok=1
                        break
                    fi
                else
                    http_ok=1
                    break
                fi
                sleep 1
            done
            if [ "$http_ok" = "1" ]; then
                echo "    server up (pid=$SERVER_PID, after ${waited}s)" | tee -a "$LOG"
                sleep 2
                return 0
            fi
        fi
        sleep 1
        waited=$((waited + 1))
    done
    echo "ERROR: server failed to come up within ${max_wait}s" | tee -a "$LOG" >&2
    stop_server
    exit 1
}

stop_server() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "--- stopping server (pid=$SERVER_PID) ---" | tee -a "$LOG"
        kill "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 10); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}

trap stop_server EXIT INT TERM


# --- main sweep ---
TOTAL=$(( ${#LIBS[@]} * ${#BATCH_SIZES[@]} * ${#MAX_TOKENS_LIST[@]} ))
i=0
for entry in "${LIBS[@]}"; do
    label="${entry%%:*}"
    libpath="${entry#*:}"

    start_server "$libpath" "$label"

    for batch in "${BATCH_SIZES[@]}"; do
        for mt in "${MAX_TOKENS_LIST[@]}"; do
            i=$((i+1))
            echo "=== [$i/$TOTAL] label=$label  batch=$batch  max_tokens=$mt ===" | tee -a "$LOG"
            python3 "$BENCH" \
                --server "http://${HOST}:${PORT}" \
                --batch-size "$batch" \
                --max-tokens "$mt" \
                --iterations "$ITERATIONS" \
                --label "$label" \
                --output "$RESULTS" 2>&1 | tee -a "$LOG"
            sleep 1
        done
    done

    stop_server
    sleep 3   # let the GPU settle before the next label
done

echo
echo "Done. Aggregate with the same script you used for the vLLM run:"
echo "    python3 aggregate.py $RESULTS"