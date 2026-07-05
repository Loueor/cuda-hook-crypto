#!/usr/bin/env bash
# vLLM server 模式 + CUDA hook 冒烟测试 wrapper (完整版).
# ─────────────────────────────────────────────────────────────────
# 流程:
#   1. 日志清零 (覆盖写, 不残留上次内容)
#   2. 设完整 hook 环境 + LD_PRELOAD, 后台起 vllm serve
#   3. 轮询 /health 等就绪 (curl 全程 --noproxy + 127.0.0.1)
#   4. 就绪后逐条发 4 个 prompt (max_tokens=1024, return_token_ids=true)
#   5. 用 jq 把响应 token_ids 跟 server_baseline.json 逐条比对
#   6. 比对前给 server 进程树发 SIGUSR1 (hook dump stats 落盘)
#   7. 不管成败, 退出前 kill server + EngineCore (trap 兜底)
#
# 前提:
#   - 已激活装了 vllm 0.17.1 的环境 (which vllm)
#   - server_baseline.json 已由 gen_server_baseline.py 生成 (4 条 × 1024 tok)
#   - jq 已安装
# ─────────────────────────────────────────────────────────────────
set -uo pipefail   # 注意: 不用 -e, 比对失败要自己处理退出码, 不能让中途命令直接 kill 脚本

# ── 配置 ──────────────────────────────────────────────────────────
HOOK_SO=./libhook_sm_89.so
MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
PORT=8000
MAX_MODEL_LEN=8192
GPU_MEM_UTIL=0.85
MAX_TOKENS=1024            # ★ 必须跟 baseline 一致
READY_TIMEOUT=600
POLL_INTERVAL=2
REQ_TIMEOUT=300           # 单条推理请求的 curl 超时 (1024 tok, 留足余量)

BASELINE_FILE=./server_baseline.json
LOG_DIR=./smoke_logs
SERVER_LOG="$LOG_DIR/server.log"
HOOK_LOG="$LOG_DIR/hook_server.log"
STATS_DIR="$LOG_DIR/server_stats"
RESP_DIR="$LOG_DIR/server_resp"        # 每条 prompt 的原始响应 json

PROMPTS=(
    "你好，请介绍一下你自己。"
    "如何评价 Qwen 2.5 系列模型？"
    "写一个 Python 脚本来计算两个矩阵的乘积。"
    "解释一下大模型推理中 CUDA Hook 的作用。"
)

HEALTH_URL="http://127.0.0.1:${PORT}/health"
COMPL_URL="http://127.0.0.1:${PORT}/v1/completions"

# ── 前置检查 ──────────────────────────────────────────────────────
if [[ ! -f "$HOOK_SO" ]]; then
    echo "✗ 找不到 $HOOK_SO. 请先: make clean && make GPU_ARCH=sm_89" >&2
    exit 1
fi
if ! command -v vllm >/dev/null 2>&1; then
    echo "✗ 找不到 vllm 命令. 请确认已激活正确的 venv (which vllm)." >&2
    exit 1
fi
if ! command -v jq >/dev/null 2>&1; then
    echo "✗ 找不到 jq. 请先: sudo apt install jq" >&2
    exit 1
fi
if [[ ! -f "$BASELINE_FILE" ]]; then
    echo "✗ 找不到 baseline $BASELINE_FILE. 请先跑 gen_server_baseline.py 生成." >&2
    exit 1
fi
# baseline 条数要跟 prompt 数一致
bl_n=$(jq 'length' "$BASELINE_FILE")
if [[ "$bl_n" != "${#PROMPTS[@]}" ]]; then
    echo "✗ baseline 条数 ($bl_n) 跟 prompt 数 (${#PROMPTS[@]}) 不一致." >&2
    exit 1
fi
# 端口预检
if ss -ltn 2>/dev/null | grep -q ":${PORT}\b"; then
    echo "✗ 端口 $PORT 已被占用. 请先关掉占用进程 (ss -ltnp | grep :$PORT)." >&2
    exit 1
fi

# ── 日志清零 (覆盖写) ────────────────────────────────────────────
mkdir -p "$LOG_DIR"
rm -rf "$STATS_DIR" "$RESP_DIR"
mkdir -p "$STATS_DIR" "$RESP_DIR"
: > "$SERVER_LOG"      # 清空
: > "$HOOK_LOG"        # 清空

# ── 干净环境 + 设 hook 环境变量 ──────────────────────────────────
unset LD_PRELOAD HOOK_PASSTHROUGH HOOK_LOG_FILE HOOK_LOG_LEVEL HOOK_STATS_DIR
unset HOOK_FIX_GPU_TEXT HOOK_DIFF_RELOC HOOK_DEBUG_DIFF HOOK_ENCRYPT_VLLM_ONLY

export HOOK_FIX_GPU_TEXT=1
export HOOK_PASSTHROUGH=0
export HOOK_DIFF_RELOC=0
export HOOK_DEBUG_DIFF=1
export LD_PRELOAD="$HOOK_SO"
export HOOK_LOG_FILE="$HOOK_LOG"
export HOOK_LOG_LEVEL=warn
export HOOK_STATS_DIR="$(realpath "$STATS_DIR")"
export HOOK_ENCRYPT_VLLM_ONLY=0

# ── server 进程清理 (trap 兜底: 不管怎么退出都杀掉 server) ──────────
SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo ""
        echo "▶ 清理: 杀掉 server 进程树 (PID=$SERVER_PID) ..."
        # 先礼后兵: TERM 整个进程组, 等几秒, 还在就 KILL
        kill -TERM -- "-${SERVER_PID}" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL -- "-${SERVER_PID}" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
    fi
}
trap cleanup EXIT INT TERM

echo "▶ vLLM server 冒烟测试 (带 hook)"
echo "  model         → $MODEL"
echo "  port          → $PORT"
echo "  max_tokens    → $MAX_TOKENS  (须与 baseline 一致)"
echo "  baseline      → $BASELINE_FILE ($bl_n 条)"
echo "  LD_PRELOAD    → $LD_PRELOAD"
echo "  server log    → $SERVER_LOG"
echo "  hook log      → $HOOK_LOG"
echo "  hook stats    → $HOOK_STATS_DIR/"
echo ""

# ── 后台启动 server (setsid 建独立进程组, 方便整组 kill) ──────────
echo "▶ 后台启动 vllm serve (cuda graph 模式) ..."
setsid vllm serve "$MODEL" \
    --quantization awq \
    --dtype float16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --no-enable-prefix-caching \
    --port "$PORT" \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "  server PID (进程组) = $SERVER_PID"
echo ""

# ── 轮询 /health 等就绪 ──────────────────────────────────────────
echo "▶ 等待 server 就绪 (轮询 $HEALTH_URL) ..."
elapsed=0
ready=0
while [[ $elapsed -lt $READY_TIMEOUT ]]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo ""
        echo "✗ server 进程 ($SERVER_PID) 已退出 (启动失败). server.log 末尾:"
        echo "──────────────────────────────────────────"
        tail -40 "$SERVER_LOG"
        exit 1
    fi
    code=$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 2 "$HEALTH_URL" 2>/dev/null || true)
    if [[ "$code" == "200" ]]; then
        ready=1
        break
    fi
    sleep "$POLL_INTERVAL"
    elapsed=$((elapsed + POLL_INTERVAL))
    printf "\r  已等待 %3ds / %ds (HTTP=%s) ..." "$elapsed" "$READY_TIMEOUT" "${code:-000}"
done
echo ""

if [[ "$ready" -ne 1 ]]; then
    echo "✗ 超时 ${READY_TIMEOUT}s server 仍未就绪. server.log 末尾:"
    echo "──────────────────────────────────────────"
    tail -40 "$SERVER_LOG"
    exit 1
fi
echo "✓ server 已就绪 (耗时约 ${elapsed}s)"
echo ""

# ── SIGUSR1 snapshot: 给 server 进程组所有进程发信号, 让 hook dump stats ──
snapshot() {
    local reason="$1"
    echo "  [snapshot:$reason] 给 server 进程组 $SERVER_PID 发 SIGUSR1 ..."
    # 对整个进程组发 (负号), 覆盖 APIServer + EngineCore + worker
    kill -USR1 -- "-${SERVER_PID}" 2>/dev/null || true
    sleep 1   # 等 hook 落盘
}

# 推理前先打一针 snapshot (load 完的状态)
snapshot "after_ready"
echo ""

# ── 逐条发请求 + 比对 baseline ───────────────────────────────────
echo "▶ 逐条发送 ${#PROMPTS[@]} 个 prompt 并跟 baseline 比对 ..."
echo ""
all_pass=1

for i in "${!PROMPTS[@]}"; do
    prompt="${PROMPTS[$i]}"
    resp_file="$RESP_DIR/resp_${i}.json"

    # 用 jq 安全构造请求体 (中文/特殊字符都不会出问题)
    req_body=$(jq -n \
        --arg model "$MODEL" \
        --arg prompt "$prompt" \
        --argjson max_tokens "$MAX_TOKENS" \
        '{model:$model, prompt:$prompt, max_tokens:$max_tokens,
          temperature:0, ignore_eos:true, return_token_ids:true}')

    echo "  p[$i] 发送中: ${prompt:0:24} ..."
    http_code=$(curl -s --noproxy '*' --max-time "$REQ_TIMEOUT" \
        -o "$resp_file" -w '%{http_code}' \
        -H 'Content-Type: application/json' \
        -X POST "$COMPL_URL" -d "$req_body" 2>/dev/null || echo "000")

    if [[ "$http_code" != "200" ]]; then
        echo "    ✗ p[$i] 请求失败 HTTP=$http_code. 响应内容:"
        head -c 500 "$resp_file" 2>/dev/null; echo ""
        all_pass=0
        continue
    fi

    # 提取本条响应的 token_ids (server) 和 baseline 的 token_ids, 各导成每行一个数字
    hooked_ids="$RESP_DIR/hooked_${i}.txt"
    base_ids="$RESP_DIR/base_${i}.txt"

    if ! jq -e '.choices[0].token_ids' "$resp_file" >/dev/null 2>&1 \
         || [[ "$(jq -r '.choices[0].token_ids' "$resp_file")" == "null" ]]; then
        echo "    ✗ p[$i] 响应里没有 token_ids (return_token_ids 没生效?). 响应片段:"
        head -c 500 "$resp_file"; echo ""
        all_pass=0
        continue
    fi

    jq -r '.choices[0].token_ids[]' "$resp_file" > "$hooked_ids"
    jq -r ".[$i].token_ids[]"       "$BASELINE_FILE" > "$base_ids"

    n_hooked=$(wc -l < "$hooked_ids")
    n_base=$(wc -l < "$base_ids")

    if diff -q "$base_ids" "$hooked_ids" >/dev/null 2>&1; then
        echo "    ✓ p[$i] token_ids 完全匹配 baseline ($n_hooked tok)"
    else
        all_pass=0
        # 找第一个不一样的行号 (token 下标, 1-based)
        diff_line=$(diff <(cat -n "$base_ids") <(cat -n "$hooked_ids") \
                    | grep -m1 '^<' | awk '{print $2}')
        echo "    ✗ p[$i] 跟 baseline 不一致!"
        echo "        baseline len=$n_base  hooked len=$n_hooked  第一个分叉 token# ≈ ${diff_line:-?}"
        if [[ -n "${diff_line:-}" ]]; then
            lo=$(( diff_line>2 ? diff_line-2 : 1 ))
            hi=$(( diff_line+4 ))
            echo "        baseline 附近: $(sed -n "${lo},${hi}p" "$base_ids" | tr '\n' ' ')"
            echo "        hooked   附近: $(sed -n "${lo},${hi}p" "$hooked_ids" | tr '\n' ' ')"
        fi
    fi
done

echo ""

# 退出前再打一针 snapshot
snapshot "before_exit"

# ── stats 汇总输出 ───────────────────────────────────────────────
shopt -s nullglob
stats_files=("$HOOK_STATS_DIR"/hook_stats_pid*.log)
shopt -u nullglob
if [[ ${#stats_files[@]} -gt 0 ]]; then
    echo ""
    echo "──── SIGUSR1 snapshot: ${#stats_files[@]} 个进程的 stats ────"
    for f in "${stats_files[@]}"; do
        echo ""
        echo "════════ $(basename "$f") ════════"
        cat "$f"
    done
else
    echo ""
    echo "── (没有 stats 文件; 检查 SIGUSR1 handler 是否触发)"
fi

# ── hook log tail ────────────────────────────────────────────────
if [[ -s "$HOOK_LOG" ]]; then
    echo ""
    echo "──── hook log tail (最后 30 行, 完整在 $HOOK_LOG) ────"
    tail -30 "$HOOK_LOG"
fi

echo ""
if [[ "$all_pass" -eq 1 ]]; then
    echo "✓✓ SERVER 冒烟测试 PASSED: 全部 ${#PROMPTS[@]} 条输出匹配 baseline"
    EXIT_CODE=0
else
    echo "✗✗ SERVER 冒烟测试 FAILED: 有 prompt 输出跟 baseline 不一致"
    EXIT_CODE=1
fi

# cleanup 由 trap EXIT 自动执行 (杀 server)
exit "$EXIT_CODE"