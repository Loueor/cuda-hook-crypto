#!/usr/bin/env bash
# SGLang server 模式 + CUDA hook 冒烟测试 wrapper.
# ─────────────────────────────────────────────────────────────────
# 用法:
#   ./run_sglang_smoke.sh baseline   # 无 hook 起 server, 发 4 条, 存 sglang_baseline.json
#   ./run_sglang_smoke.sh hook       # 带 hook 起 server, 发 4 条, 跟 baseline 逐 token 比对
#   ./run_sglang_smoke.sh all        # 先 baseline 再 hook (中间彻底关 server + 等 20s 回收显存)
#
# 与 vLLM 版的关键差异 (SGLang 0.4.6):
#   - 启动:   python -m sglang.launch_server --model-path ... (AWQ 不传 --quantization, 自动识别)
#   - 端口:   30000 (SGLang 默认)
#   - 健康:   轮询 /health_generate (真跑一次生成才算就绪, 比 /health 可靠)
#   - 发请求: 用原生 /generate 接口 (OpenAI 接口不返回 token_ids!)
#             请求体: {"text":..., "sampling_params":{"temperature":0,"max_new_tokens":N,"ignore_eos":true}}
#             响应里 .output_ids 就是生成的 token 数组 → 拿它比对
#   - 显存参数: --mem-fraction-static (对标 vLLM 的 gpu-memory-utilization)
#   - ★ --disable-cuda-graph: 定位 CUDA Graph 路径问题 (临时, 验证用)
#
# 前提: 已激活 sglang 环境; jq 已装; 模型在 HF 缓存里 (用 HF_HUB_OFFLINE=1 离线加载).
# ─────────────────────────────────────────────────────────────────
set -uo pipefail

MODE="${1:?用法: $0 <baseline|hook|hook_no_graph|all>}"
case "$MODE" in
    baseline|hook|hook_no_graph|all) ;;
    *) echo "✗ 未知模式: $MODE (合法: baseline|hook|hook_no_graph|all)" >&2; exit 1 ;;
esac

# ── 配置 ──────────────────────────────────────────────────────────
HOOK_SO=./libhook_sm_89.so
MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
PORT=30000
MEM_FRACTION=0.85
MAX_NEW_TOKENS=128            # ★ baseline 和 hook 两边必须一致 (降到128: return_logprob 在长输出下很慢, 会超时)
READY_TIMEOUT=600
POLL_INTERVAL=2
REQ_TIMEOUT=300
SHUTDOWN_SETTLE=20             # ★ all 模式两遍之间, 关 server 后额外等 20s 回收显存

BASELINE_FILE=./sglang_baseline.json
LOG_DIR=./smoke_logs_sglang
HEALTH_PATH="/health_generate"
GEN_PATH="/generate"

PROMPTS=(
    "你好，请介绍一下你自己。"
    "如何评价 Qwen 2.5 系列模型？"
    "写一个 Python 脚本来计算两个矩阵的乘积。"
    "解释一下大模型推理中 CUDA Hook 的作用。"
)

HEALTH_URL="http://127.0.0.1:${PORT}${HEALTH_PATH}"
GEN_URL="http://127.0.0.1:${PORT}${GEN_PATH}"

# ── 前置检查 ──────────────────────────────────────────────────────
if ! command -v python >/dev/null 2>&1 && ! command -v python3 >/dev/null 2>&1; then
    echo "✗ 找不到 python." >&2; exit 1
fi
PYTHON_BIN="$(command -v python3 || command -v python)"
if ! command -v jq >/dev/null 2>&1; then
    echo "✗ 找不到 jq. 请先: sudo apt install jq" >&2; exit 1
fi
# 需要 hook 的模式才检查 .so
if [[ "$MODE" == "hook" || "$MODE" == "hook_no_graph" || "$MODE" == "all" ]]; then
    if [[ ! -f "$HOOK_SO" ]]; then
        echo "✗ 找不到 $HOOK_SO. 请先: make clean && make GPU_ARCH=sm_89" >&2; exit 1
    fi
fi
# hook / hook_no_graph 模式 (非 all) 要求 baseline 已存在
if [[ "$MODE" == "hook" || "$MODE" == "hook_no_graph" ]]; then
    if [[ ! -f "$BASELINE_FILE" ]]; then
        echo "✗ 找不到 baseline $BASELINE_FILE. 请先跑 './$0 baseline' 或 './$0 all'." >&2; exit 1
    fi
fi

mkdir -p "$LOG_DIR"

# ─────────────────────────────────────────────────────────────────
# 核心函数: 跑一轮 (起 server → 等就绪 → 发请求 → 存/比对 → 关 server)
#   $1 = round 名 ("baseline" | "hook")
# 返回: 0 成功, 非 0 失败
# ─────────────────────────────────────────────────────────────────
run_one_round() {
    local round="$1"
    local use_hook=0
    [[ "$round" != "baseline" ]] && use_hook=1

    local server_log="$LOG_DIR/server_${round}.log"
    local hook_log="$LOG_DIR/hook_${round}.log"
    local stats_dir="$LOG_DIR/stats_${round}"
    local resp_dir="$LOG_DIR/resp_${round}"

    # 日志清零 (覆盖)
    rm -rf "$stats_dir" "$resp_dir"
    mkdir -p "$stats_dir" "$resp_dir"
    : > "$server_log"
    : > "$hook_log"

    # 干净环境
    unset LD_PRELOAD HOOK_PASSTHROUGH HOOK_LOG_FILE HOOK_LOG_LEVEL HOOK_STATS_DIR
    unset HOOK_FIX_GPU_TEXT HOOK_DIFF_RELOC HOOK_DEBUG_DIFF HOOK_ENCRYPT_VLLM_ONLY

    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  ROUND: $round  (hook=$use_hook)"
    echo "════════════════════════════════════════════════════════════"

    if [[ "$use_hook" -eq 1 ]]; then
        export CUKEX_VERIFY_KEY=1
        export CUKEX_GRID_SIZE=1
        export CUKEX_BLOCK_SIZE=1
        export HOOK_FIX_GPU_TEXT=1
        export HOOK_PASSTHROUGH=0 #todo
        export HOOK_DIFF_RELOC=0
        export HOOK_DEBUG_DIFF=1
        export LD_PRELOAD="$HOOK_SO"
        export HOOK_LOG_FILE="$hook_log"
        export HOOK_LOG_LEVEL=debug
        export HOOK_STATS_DIR="$(realpath "$stats_dir")"
        export HOOK_ENCRYPT_VLLM_ONLY=0
        echo "  LD_PRELOAD → $LD_PRELOAD"
    else
        echo "  (无 hook baseline)"
    fi
    echo "  server log → $server_log"
    echo ""

    # 后台起 server (setsid 建独立进程组; HF 离线避开代理)
    #   ★ 仅 hook_no_graph 轮加 --disable-cuda-graph, 定位 graph 路径是否为崩溃根因
    local nograph_flag=""
    [[ "$round" == "hook_no_graph" ]] && nograph_flag="--disable-cuda-graph"
    if [[ -n "$nograph_flag" ]]; then
        echo "▶ 启动 sglang server (--disable-cuda-graph) ..."
    else
        echo "▶ 启动 sglang server ..."
    fi
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY='*' no_proxy='*' \
    setsid "$PYTHON_BIN" -m sglang.launch_server \
        --model-path "$MODEL" \
        --dtype half \
        --host 0.0.0.0 \
        --port "$PORT" \
        --mem-fraction-static "$MEM_FRACTION" \
        $nograph_flag \
        > "$server_log" 2>&1 &
    local server_pid=$!
    echo "  server PID (进程组) = $server_pid"

    # 把 pid 存到外层变量, 方便 cleanup / snapshot
    ROUND_SERVER_PID="$server_pid"

    # 轮询 /health_generate 等就绪
    echo "▶ 等待就绪 (轮询 $HEALTH_URL) ..."
    local elapsed=0 ready=0 code
    while [[ $elapsed -lt $READY_TIMEOUT ]]; do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            echo ""
            echo "✗ server 进程已退出 (启动失败). $server_log 末尾:"
            echo "──────────────────────────────────────────"
            tail -40 "$server_log"
            return 1
        fi
        code=$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 3 "$HEALTH_URL" 2>/dev/null || true)
        if [[ "$code" == "200" ]]; then ready=1; break; fi
        sleep "$POLL_INTERVAL"
        elapsed=$((elapsed + POLL_INTERVAL))
        printf "\r  已等待 %3ds / %ds (HTTP=%s) ..." "$elapsed" "$READY_TIMEOUT" "${code:-000}"
    done
    echo ""
    if [[ "$ready" -ne 1 ]]; then
        echo "✗ 超时 ${READY_TIMEOUT}s 未就绪. $server_log 末尾:"
        tail -40 "$server_log"
        kill_server "$server_pid"
        return 1
    fi
    echo "✓ server 已就绪 (约 ${elapsed}s)"
    echo ""

    # snapshot (仅 hook 轮有意义; baseline 没加载 hook 跳过)
    if [[ "$use_hook" -eq 1 ]]; then
        echo "  [snapshot:after_ready] SIGUSR1 → 进程组 $server_pid"
        kill -USR1 -- "-${server_pid}" 2>/dev/null || true
        sleep 1
    fi

    # 逐条发请求
    echo "▶ 逐条发送 ${#PROMPTS[@]} 个 prompt (/generate, max_new_tokens=$MAX_NEW_TOKENS) ..."
    local round_ok=1
    local i prompt resp_file req_body http_code
    for i in "${!PROMPTS[@]}"; do
        prompt="${PROMPTS[$i]}"
        resp_file="$resp_dir/resp_${i}.json"
        req_body=$(jq -n \
            --arg text "$prompt" \
            --argjson mnt "$MAX_NEW_TOKENS" \
            '{text:$text, sampling_params:{temperature:0, max_new_tokens:$mnt, ignore_eos:true}, return_logprob:true}')

        echo "  p[$i] 发送: ${prompt:0:24} ..."
        http_code=$(curl -s --noproxy '*' --max-time "$REQ_TIMEOUT" \
            -o "$resp_file" -w '%{http_code}' \
            -H 'Content-Type: application/json' \
            -X POST "$GEN_URL" -d "$req_body" 2>/dev/null || echo "000")

        if [[ "$http_code" != "200" ]]; then
            echo "    ✗ p[$i] 请求失败 HTTP=$http_code. 响应:"
            head -c 400 "$resp_file" 2>/dev/null; echo ""
            round_ok=0
        fi
    done
    echo ""

    # 退出前 snapshot
    if [[ "$use_hook" -eq 1 ]]; then
        echo "  [snapshot:before_exit] SIGUSR1 → 进程组 $server_pid"
        kill -USR1 -- "-${server_pid}" 2>/dev/null || true
        sleep 1
    fi

    # 关 server (本轮结束就关, 释放显存)
    kill_server "$server_pid"
    ROUND_SERVER_PID=""

    # baseline 轮: 把 output_ids 汇总存成 sglang_baseline.json
    if [[ "$round" == "baseline" ]]; then
        echo "▶ 保存 baseline → $BASELINE_FILE"
        local tmp="$LOG_DIR/_baseline_build.json"
        echo "[]" > "$tmp"
        for i in "${!PROMPTS[@]}"; do
            resp_file="$resp_dir/resp_${i}.json"
            if ! jq -e '.meta_info.output_token_logprobs' "$resp_file" >/dev/null 2>&1; then
                echo "    ✗ p[$i] 响应里没有 output_token_logprobs! 响应片段:"
                head -c 400 "$resp_file"; echo ""
                round_ok=0
                continue
            fi
            jq --arg prompt "${PROMPTS[$i]}" \
               '{prompt:$prompt, token_ids:[.meta_info.output_token_logprobs[][1]], text:.text}' \
               "$resp_file" > "$LOG_DIR/_one.json"
            jq ". + [$(cat "$LOG_DIR/_one.json")]" "$tmp" > "$tmp.next" && mv "$tmp.next" "$tmp"
        done
        mv "$tmp" "$BASELINE_FILE"
        echo "  ✓ 已存 $(jq 'length' "$BASELINE_FILE") 条"
        [[ "$round_ok" -eq 1 ]] && echo "✓ baseline 轮完成" || echo "✗ baseline 轮有错"
        return $(( round_ok == 1 ? 0 : 1 ))
    fi

    # hook 轮: 逐条跟 baseline 比对
    echo "▶ 跟 baseline 逐 token 比对 ..."
    local all_pass=1
    for i in "${!PROMPTS[@]}"; do
        resp_file="$resp_dir/resp_${i}.json"
        if ! jq -e '.meta_info.output_token_logprobs' "$resp_file" >/dev/null 2>&1; then
            echo "  ✗ p[$i] 响应里没有 output_token_logprobs!"; all_pass=0; continue
        fi
        local hooked_ids="$resp_dir/hooked_${i}.txt"
        local base_ids="$resp_dir/base_${i}.txt"
        jq -r '.meta_info.output_token_logprobs[][1]' "$resp_file"     > "$hooked_ids"
        jq -r ".[$i].token_ids[]"                     "$BASELINE_FILE" > "$base_ids"
        local n_h n_b
        n_h=$(wc -l < "$hooked_ids"); n_b=$(wc -l < "$base_ids")
        if diff -q "$base_ids" "$hooked_ids" >/dev/null 2>&1; then
            echo "  ✓ p[$i] token_ids 完全匹配 baseline ($n_h tok)"
        else
            all_pass=0
            local dl
            dl=$(diff <(cat -n "$base_ids") <(cat -n "$hooked_ids") | grep -m1 '^<' | awk '{print $2}')
            echo "  ✗ p[$i] 不一致!  base_len=$n_b hooked_len=$n_h  第一个分叉 token# ≈ ${dl:-?}"
            if [[ -n "${dl:-}" ]]; then
                local lo=$(( dl>2 ? dl-2 : 1 )) hi=$(( dl+4 ))
                echo "      baseline 附近: $(sed -n "${lo},${hi}p" "$base_ids" | tr '\n' ' ')"
                echo "      hooked   附近: $(sed -n "${lo},${hi}p" "$hooked_ids" | tr '\n' ' ')"
            fi
        fi
    done

    # stats 汇总
    shopt -s nullglob
    local sfiles=("$stats_dir"/hook_stats_pid*.log)
    shopt -u nullglob
    if [[ ${#sfiles[@]} -gt 0 ]]; then
        echo ""
        echo "──── SIGUSR1 snapshot: ${#sfiles[@]} 个进程 stats ────"
        for f in "${sfiles[@]}"; do
            echo ""; echo "════ $(basename "$f") ════"; cat "$f"
        done
    fi

    echo ""
    if [[ "$all_pass" -eq 1 ]]; then
        echo "✓✓ HOOK 轮 PASSED: 全部 ${#PROMPTS[@]} 条匹配 baseline"
        return 0
    else
        echo "✗✗ HOOK 轮 FAILED: 有输出跟 baseline 不一致"
        return 1
    fi
}

# ── 关 server: TERM 进程组 → 等退出 → 轮询确认进程没了 ──────────────
kill_server() {
    local pid="$1"
    [[ -z "$pid" ]] && return 0
    kill -0 "$pid" 2>/dev/null || return 0
    echo "▶ 关闭 server (PID 组 $pid) ..."
    kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    local w=0
    while [[ $w -lt 15 ]]; do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1; w=$((w+1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        sleep 1
    fi
    echo "  server 已关闭"
}

# ── trap 兜底: 脚本任何方式退出都尝试关掉当前轮 server ──────────────
ROUND_SERVER_PID=""
cleanup() {
    [[ -n "${ROUND_SERVER_PID:-}" ]] && kill_server "$ROUND_SERVER_PID"
}
trap cleanup EXIT INT TERM

# ─────────────────────────────────────────────────────────────────
# 主调度
# ─────────────────────────────────────────────────────────────────
OVERALL=0

if [[ "$MODE" == "baseline" ]]; then
    run_one_round baseline || OVERALL=1
elif [[ "$MODE" == "hook" ]]; then
    run_one_round hook || OVERALL=1
elif [[ "$MODE" == "hook_no_graph" ]]; then
    run_one_round hook_no_graph || OVERALL=1
elif [[ "$MODE" == "all" ]]; then
    if ! run_one_round baseline; then
        echo ""
        echo "✗ baseline 轮失败, 按设定直接停止, 不跑 hook 轮."
        exit 1
    fi
    echo ""
    echo "▶ baseline 轮结束, 等待 ${SHUTDOWN_SETTLE}s 让显存回收 ..."
    sleep "$SHUTDOWN_SETTLE"
    run_one_round hook || OVERALL=1
fi

echo ""
echo "════════════════════════════════════════════════════════════"
if [[ "$OVERALL" -eq 0 ]]; then
    echo "  ✓ 全部完成 (MODE=$MODE)"
else
    echo "  ✗ 有失败 (MODE=$MODE), 详见上面输出"
fi
echo "════════════════════════════════════════════════════════════"
exit "$OVERALL"