#!/usr/bin/env bash
set -uo pipefail

if [[ $# -lt 6 || $# -gt 7 ]]; then
    echo "usage: $0 ENGINE MODE MODEL MODEL_NAME PORT ROOT [hook|baseline]" >&2
    exit 2
fi

ENGINE=$1
MODE=$2
MODEL=$3
MODEL_NAME=$4
PORT=$5
ROOT=$6
PROTECTION=${7:-hook}
STAMP=$(date +%Y%m%d-%H%M%S)
RUN_DIR="$ROOT/${ENGINE}-${MODEL_NAME}-${MODE}-${STAMP}"
HOOK=/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
CLIENT=/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix/client_workload.py

mkdir -p "$RUN_DIR"
cd "$RUN_DIR" || exit 2

GPU_FRACTION=0.78
if [[ "$MODEL_NAME" == llama31-8b-awq ]]; then
    GPU_FRACTION=0.65
fi

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 60); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

cat > metadata.txt <<EOF
ENGINE=$ENGINE
MODE=$MODE
MODEL=$MODEL
MODEL_NAME=$MODEL_NAME
PORT=$PORT
GPU_FRACTION=$GPU_FRACTION
PROTECTION=$PROTECTION
RUN_DIR=$RUN_DIR
HOOK=$HOOK
HOOK_SHA256=$(sha256sum "$HOOK" | awk '{print $1}')
STARTED=$(date --iso-8601=seconds)
EOF

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY='*'
export no_proxy='*'

if [[ "$ENGINE" == vllm ]]; then
    source /home/guanghui/vllm_cuda13_env/activate_cuda13.sh > activation.txt
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    cmd=(python -m vllm.entrypoints.openai.api_server
        --model "$MODEL" --served-model-name hook-test
        --host 127.0.0.1 --port "$PORT"
        --dtype float16 --quantization awq
        --max-model-len 2048 --max-num-seqs 4
        --gpu-memory-utilization "$GPU_FRACTION" --enable-cumem-allocator
        --disable-log-stats)
    [[ "$MODE" == eager ]] && cmd+=(--enforce-eager)
else
    source /home/guanghui/sglang_cuda13_env/activate_cuda13.sh > activation.txt
    cmd=(python -m sglang.launch_server
        --model-path "$MODEL" --served-model-name hook-test
        --host 127.0.0.1 --port "$PORT"
        --dtype half --quantization awq
        --context-length 2048 --max-running-requests 4
        --mem-fraction-static "$GPU_FRACTION"
        --cuda-graph-max-bs-decode 4
        --cuda-graph-max-bs-prefill 4)
    [[ "$MODE" == eager ]] && cmd+=(--disable-cuda-graph)
fi

printf '%q ' "${cmd[@]}" > command.txt
printf '\n' >> command.txt
if [[ "$PROTECTION" == hook ]]; then
    setsid env \
        LD_PRELOAD="$HOOK" \
        CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1 \
        HOOK_ENABLE_COPY=1 HOOK_ENCRYPT_COPY=1 \
        HOOK_ENABLE_CUBIN=1 HOOK_ENCRYPT_CUBIN=1 \
        HOOK_UVA_ENCRYPT=0 HOOK_UVA_BACKTRACE=0 \
        HOOK_LOG_LEVEL=WARN HOOK_LOG_FILE=auto \
        HOOK_STATS_DIR="$RUN_DIR" \
        "${cmd[@]}" > server.stdout 2> server.stderr &
else
    setsid "${cmd[@]}" > server.stdout 2> server.stderr &
fi
SERVER_PID=$!
echo "SERVER_PID=$SERVER_PID" >> metadata.txt

READY=0
for _ in $(seq 1 900); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
    fi
    if python - "$PORT" <<'PY' >/dev/null 2>&1
import sys, urllib.request
urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=2).read()
PY
    then
        READY=1
        break
    fi
    sleep 1
done

if [[ "$READY" -ne 1 ]]; then
    echo "READY=0" >> metadata.txt
    exit 10
fi
echo "READY=1" >> metadata.txt

python "$CLIENT" --engine "$ENGINE" --port "$PORT" --output results.json \
    > client.stdout 2> client.stderr
CLIENT_RC=$?
echo "CLIENT_RC=$CLIENT_RC" >> metadata.txt

if [[ "$PROTECTION" == hook ]]; then
    kill -USR1 -- "-$SERVER_PID" 2>/dev/null || true
    sleep 2
fi
cleanup
wait "$SERVER_PID" 2>/dev/null || true
SERVER_PID=

grep -hE "CUDAGraph|CUDA Graph|cuda.graph|Captur|capture|native async|crypto failures|plaintext fallback|context fail-stop|copy HtoD|copy DtoH|VMM|mapped" \
    server.stdout server.stderr hook_*.log 2>/dev/null > evidence.txt || true
echo "FINISHED=$(date --iso-8601=seconds)" >> metadata.txt
echo "$RUN_DIR"
exit "$CLIENT_RC"
