#!/usr/bin/env bash
# lib_bench.sh — vLLM bench 实验框架的函数库
# 用法: source lib_bench.sh, 然后调用 start_server / run_bench / stop_server 等

# ─── 路径常量 (你的实际环境) ─────────────────────────────────
ROOT="${ROOT:-$HOME/LLM_test/26_5}"
HOOK_SO="${HOOK_SO:-$HOME/LLM_test/26_5/libhook_sm_89.so}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
# NVBit 监控工具（实验 E 用，单挂，不与 libhook 同用）
MONITOR_SO="${MONITOR_SO:-/home/guanghui/CUDA_Kernel_Encryption/monitor/monitor.so}"

mkdir -p "$ROOT/results" "$ROOT/logs"

# ─── 颜色 (终端可读性) ──────────────────────────────────────
C_RED='\033[0;31m'
C_GREEN='\033[0;32m'
C_YELLOW='\033[0;33m'
C_BLUE='\033[0;34m'
C_BOLD='\033[1m'
C_END='\033[0m'

log_info() { echo -e "${C_BLUE}[INFO]${C_END} $*" >&2; }
log_ok()   { echo -e "${C_GREEN}[ OK ]${C_END} $*" >&2; }
log_warn() { echo -e "${C_YELLOW}[WARN]${C_END} $*" >&2; }
log_err()  { echo -e "${C_RED}[FAIL]${C_END} $*" >&2; }
log_step() { echo -e "\n${C_BOLD}══════ $* ══════${C_END}" >&2; }

# ─── 干净环境 ────────────────────────────────────────────
clear_proxy() {
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    export no_proxy=localhost,127.0.0.1,::1
    export NO_PROXY=localhost,127.0.0.1,::1
}

# ─── 进程清理助手 ────────────────────────────────────────
# 递归列出某进程的所有后代 PID
_descendants() {
    local pid="$1" c
    for c in $(pgrep -P "$pid" 2>/dev/null || true); do
        _descendants "$c"
        echo "$c"
    done
}

# 杀掉 nvidia-smi 报告的所有在用 GPU 的进程
# (关键: 不靠进程名, 名字匹配不到的孤儿 EngineCore 在这里一网打尽)
_kill_gpu_apps() {
    local sig="${1:-KILL}" p
    command -v nvidia-smi >/dev/null || return 0
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true); do
        if [[ "$p" == "$$" || "$p" == "${PPID:-}" ]]; then continue; fi
        kill "-$sig" "$p" 2>/dev/null || true
    done
}

# 轮询等显存真回落; 迟迟不降就把占 GPU 的进程再补一刀
# 用法: wait_gpu_free [最多轮询次数, 每次 2s, 默认 30 → 60s]
wait_gpu_free() {
    local max="${1:-30}" used i
    command -v nvidia-smi >/dev/null || return 0
    for ((i=0; i<max; i++)); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        if ! [[ "$used" =~ ^[0-9]+$ ]]; then sleep 2; continue; fi
        if (( used < 2000 )); then return 0; fi
        if (( i == 3 )); then
            log_warn "显存仍占 ${used} MiB, 强杀占用 GPU 的进程"
            _kill_gpu_apps KILL
        fi
        sleep 2
    done
    log_warn "等显存回落超时, 仍占 ${used:-?} MiB. 继续, 可能影响下一组."
    return 0
}

# 干掉所有残留 vllm/EngineCore 进程, 等 GPU 显存释放
# (在「即将启动新 server」之前调用是安全的: 此刻不该有任何合法 server 在跑)
kill_lingering() {
    pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
    pkill -9 -f "EngineCore"       2>/dev/null || true
    pkill -9 -if "vllm"            2>/dev/null || true   # 兜底: 改了名的 worker / 残留 bench 客户端
    _kill_gpu_apps KILL                                  # 关键: 按 GPU 占用杀, 不靠名字
    sleep 2
    wait_gpu_free 30
}

# ─── 启动 server (后台) ────────────────────────────────────
# 用法: start_server <hook_mode> <server_extra> <out_dir>
#   hook_mode = none | copy_only | passthrough
#   server_extra = 额外 vllm 启动参数 (字符串)
#   out_dir = 这组实验的结果目录
# 设置全局: $SERVER_PID, $SERVER_LOG
start_server() {
    local hook_mode="$1"
    local server_extra="$2"
    local out_dir="$3"

    SERVER_LOG="$out_dir/server.log"
    : > "$SERVER_LOG"

    # 写下 server 命令到 args.txt, 便于追溯
    local args_file="$out_dir/server_args.txt"
    local env_file="$out_dir/hook_env.txt"

    # 标准 server 参数
    local std_args=(
        --model "$MODEL"
        --quantization awq
        --dtype float16
        --gpu-memory-utilization 0.70
        --max-num-seqs 128
        --max-num-batched-tokens 4096
        --enable-chunked-prefill
        --port 8000
    )

    # 额外参数 (从 experiments.txt 来)
    local extra_args=()
    if [[ -n "$server_extra" && "$server_extra" != "$" ]]; then
        # shellcheck disable=SC2206
        extra_args=( $server_extra )
    fi

    # hook 环境变量
    local hook_env=()
    case "$hook_mode" in
        none)
            : > "$env_file"
            log_info "Server: hook=none (baseline)"
            ;;
        copy_only)
            hook_env=(
                "LD_PRELOAD=$HOOK_SO"
                "HOOK_ENABLE_COPY=1"
                "HOOK_ENCRYPT_COPY=1"
                "HOOK_ENABLE_CUBIN=0"
                "HOOK_LOG_LEVEL=warn"
                "HOOK_LOG_FILE=$out_dir/hook.log"
                "HOOK_STATS_DIR=$out_dir"
                "HOOK_TARGET_SM=89"
            )
            printf '%s\n' "${hook_env[@]}" > "$env_file"
            log_info "Server: hook=copy_only"
            ;;
        passthrough)
            hook_env=(
                "LD_PRELOAD=$HOOK_SO"
                "HOOK_PASSTHROUGH=1"
                "HOOK_LOG_LEVEL=warn"
                "HOOK_LOG_FILE=$out_dir/hook.log"
                "HOOK_STATS_DIR=$out_dir"
            )
            printf '%s\n' "${hook_env[@]}" > "$env_file"
            log_info "Server: hook=passthrough"
            ;;
        monitor)
            # NVBit 监控：必须用 CUDA_INJECTION64_PATH（LD_PRELOAD 会被 vLLM 内部丢掉）
            # 单挂，不与 libhook 同用（共用同一套注入机制会冲突）
            mkdir -p "$out_dir/monitor_logs"
            hook_env=(
                "CUDA_INJECTION64_PATH=$MONITOR_SO"
                "LOG_LEVEL=1"                       # 1=INFO(看关键事件+次数)；要全量参数改 2
                "LOG_DIR=$out_dir/monitor_logs"
                "LOG_FLUSH_EACH=1"                  # 防被 SIGKILL 丢明细日志
                "MANGLED_NAMES=1"
            )
            printf '%s\n' "${hook_env[@]}" > "$env_file"
            log_info "Server: hook=monitor (NVBit, CUDA_INJECTION64_PATH=$MONITOR_SO)"
            ;;
        *)
            log_err "未知 hook_mode: $hook_mode"
            return 1
            ;;
    esac

    # 把完整命令写到 args.txt
    {
        echo "# Server 启动命令"
        printf 'env'
        for e in "${hook_env[@]}"; do printf ' %s' "$e"; done
        echo " TF_CPP_MIN_LOG_LEVEL=3 \\"
        echo "    $PYTHON_BIN -m vllm.entrypoints.openai.api_server \\"
        for a in "${std_args[@]}" "${extra_args[@]}"; do
            echo "        $a \\"
        done
    } > "$args_file"

    # 真启动
    if [[ ${#hook_env[@]} -gt 0 ]]; then
        env "${hook_env[@]}" TF_CPP_MIN_LOG_LEVEL=3 \
            "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
            "${std_args[@]}" "${extra_args[@]}" \
            > "$SERVER_LOG" 2>&1 &
    else
        TF_CPP_MIN_LOG_LEVEL=3 \
            "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
            "${std_args[@]}" "${extra_args[@]}" \
            > "$SERVER_LOG" 2>&1 &
    fi
    SERVER_PID=$!
    log_info "Server PID = $SERVER_PID, log = $SERVER_LOG"
}

# ─── 等 server ready ──────────────────────────────────────
# 用法: wait_server_ready [超时秒数, 默认 180]
# 返回: 0=ready, 1=超时/崩了
wait_server_ready() {
    local timeout="${1:-180}"
    local i
    for i in $(seq 1 "$timeout"); do
        # server 进程死了直接退
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            log_err "Server 进程 ($SERVER_PID) 启动期间挂了"
            return 1
        fi
        # 探针
        if curl -sf --max-time 2 http://localhost:8000/v1/models > /dev/null 2>&1; then
            log_ok "Server ready (${i}s)"
            return 0
        fi
        sleep 1
    done
    log_err "Server ready 等待超时 (${timeout}s)"
    return 1
}

# ─── 启动后台 GPU 监控, 每秒采样 ─────────────────────────────
# 用法: start_gpu_monitor <out_csv>
# 设置全局: $GPU_MON_PID
start_gpu_monitor() {
    local out_csv="$1"
    {
        echo "ts,gpu_util_pct,mem_used_mb,mem_free_mb,power_w,sm_clock_mhz"
        while true; do
            local row
            row=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free,power.draw,clocks.sm \
                              --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
            local ts
            ts=$(date +%s)
            echo "$ts,$row"
            sleep 1
        done
    } > "$out_csv" &
    GPU_MON_PID=$!
}

stop_gpu_monitor() {
    [[ -n "${GPU_MON_PID:-}" ]] && kill "$GPU_MON_PID" 2>/dev/null || true
    GPU_MON_PID=""
}

# ─── 给 server 发 SIGUSR1, 触发 hook 把 stats dump 出来 ────
# 仅在 hook 模式下调用
dump_hook_stats() {
    local hook_mode="$1"
    [[ "$hook_mode" == "none" ]] && return 0
    # NVBit 不响应 SIGUSR1，它在进程退出(nvbit_at_term)时汇总，发信号无效且可能误伤
    [[ "$hook_mode" == "monitor" ]] && { log_info "monitor(NVBit) 退出时自动汇总，跳过 SIGUSR1"; return 0; }
    log_info "发 SIGUSR1 给 server 让 hook dump stats..."
    # 给主进程和所有 children 都发 (worker 通常是 EngineCore_DP0)
    kill -USR1 "$SERVER_PID" 2>/dev/null || true
    # 找子进程一起发
    local children
    children=$(pgrep -P "$SERVER_PID" 2>/dev/null || true)
    for c in $children; do
        kill -USR1 "$c" 2>/dev/null || true
    done
    sleep 2  # 给 hook 时间落盘
}

# ─── 停止 server ──────────────────────────────────────────
# 流程: 优雅 SIGTERM(让 vLLM 自己关 worker; monitor 的 NVBit 借此写完 summary)
#       → 超 grace 秒不退就 SIGKILL 整棵进程树
#       → 按名字 + GPU 占用兜底清孤儿
#       → 等显存真回落, 再交还主循环
# 用法: stop_server [优雅等待秒数, 默认 10; monitor 模式传 35 让 nvbit_at_term 写完]
stop_server() {
    local grace="${1:-10}" pid="${SERVER_PID:-}" kids k i
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        log_info "停止 server PID=$pid... (优雅等待 ${grace}s)"
        kids=$(_descendants "$pid")                 # 先记下整棵进程树
        # 先 SIGTERM (优雅): 让 vLLM 自己干净关闭 worker
        kill -TERM "$pid" 2>/dev/null || true
        for ((i=0; i<grace; i++)); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        # 还活着就 SIGKILL 整棵树
        if kill -0 "$pid" 2>/dev/null; then
            log_warn "Server 不肯优雅退出, SIGKILL 整棵进程树"
            kill -KILL "$pid" 2>/dev/null || true
        fi
        sleep 1
        for k in $kids; do kill -KILL "$k" 2>/dev/null || true; done   # 收掉漏网后代
    fi
    # 兜底: 名字匹配 + GPU 占用, 双保险清孤儿 (名字对不上的 EngineCore 就死在这一步)
    pkill -9 -f "EngineCore" 2>/dev/null || true
    pkill -9 -if "vllm"      2>/dev/null || true
    _kill_gpu_apps KILL
    SERVER_PID=""
    wait_gpu_free 30                                 # 关键: 确认显存空了再交还主循环
}

# ─── 跑 bench ──────────────────────────────────────────────
# 用法: run_bench <in_len> <out_len> <rps> <n_prompts> <concur> <result_json> <bench_log>
# 返回: 0=成功, 1=失败 (含部分失败)
run_bench() {
    local in_len="$1"
    local out_len="$2"
    local rps="$3"
    local n_prompts="$4"
    local concur="$5"
    local result_json="$6"
    local bench_log="$7"

    log_info "Bench: in=$in_len out=$out_len rps=$rps n=$n_prompts concur=$concur"

    TF_CPP_MIN_LOG_LEVEL=3 \
    vllm bench serve \
        --backend vllm \
        --model "$MODEL" \
        --dataset-name random \
        --random-input-len "$in_len" \
        --random-output-len "$out_len" \
        --num-prompts "$n_prompts" \
        --request-rate "$rps" \
        --max-concurrency "$concur" \
        --save-result \
        --result-filename "$result_json" \
        2>&1 | tee "$bench_log"
    local rc=${PIPESTATUS[0]}

    if [[ $rc -ne 0 ]]; then
        log_err "vllm bench 命令本身退出非零 (rc=$rc)"
        return 1
    fi

    # 检查 bench 输出里是否有失败请求
    if grep -q "Failed requests: *[1-9]" "$bench_log"; then
        local n_failed
        n_failed=$(grep "Failed requests:" "$bench_log" | head -1 | awk '{print $3}')
        log_warn "Bench 完成但有 $n_failed 个请求失败"
        # 如果失败 > 10% 视为整体失败
        local threshold=$((n_prompts / 10))
        if [[ $n_failed -gt $threshold ]]; then
            log_err "失败请求数 $n_failed > 10% ($threshold), 视为实验失败"
            return 1
        fi
    fi

    return 0
}

# ─── 检查 server log 有没有崩溃迹象 ─────────────────────────
check_server_log() {
    local log_file="$1"
    if grep -qE "OutOfMemoryError|CUDA out of memory|EngineDeadError|EngineCore encountered a fatal" "$log_file"; then
        log_err "Server log 包含致命错误:"
        grep -E "OutOfMemoryError|CUDA out of memory|EngineDeadError|EngineCore encountered" "$log_file" | head -3 >&2
        return 1
    fi
    return 0
}
# 被 bench_driver.sh 通过 source 加载

# 用 python3 来解 json 比 jq 更通用 (不要求装 jq)
append_to_summary() {
    local id="$1" hook="$2" in_len="$3" out_len="$4" rps="$5" n="$6" concur="$7" extra="$8"
    local status="$9" out_dir="${10}"

    local json_file="$out_dir/bench.json"
    local ts
    ts=$(date '+%Y-%m-%d %H:%M:%S')

    # 默认空值
    local duration=""
    local n_success=""
    local n_failed=""
    local ttft_mean=""
    local ttft_p99=""
    local tpot_mean=""
    local tpot_p99=""
    local out_tps=""
    local total_tps=""

    if [[ -f "$json_file" ]]; then
        # 用 python 解析 json
        local parsed
        parsed=$(python3 - "$json_file" <<'PYEOF' 2>/dev/null || echo ""
import json, sys
try:
    with open(sys.argv[1]) as f:
        d = json.load(f)
    fields = [
        d.get("duration", ""),
        d.get("completed", ""),
        d.get("num_prompts", "") - d.get("completed", 0) if isinstance(d.get("num_prompts"), int) else "",
        d.get("mean_ttft_ms", ""),
        d.get("p99_ttft_ms", ""),
        d.get("mean_tpot_ms", ""),
        d.get("p99_tpot_ms", ""),
        d.get("output_throughput", ""),
        d.get("total_token_throughput", ""),
    ]
    print(",".join(str(x) for x in fields))
except Exception as e:
    print(f",,,,,,,,", file=sys.stderr)
PYEOF
)
        if [[ -n "$parsed" ]]; then
            IFS=',' read -r duration n_success n_failed ttft_mean ttft_p99 tpot_mean tpot_p99 out_tps total_tps <<< "$parsed"
        fi
    fi

    # extra 字段里可能有逗号, 用 ; 替换以免破坏 CSV
    local safe_extra="${extra//,/;}"
    [[ "$safe_extra" == "$" ]] && safe_extra=""

    echo "$id,$hook,$in_len,$out_len,$rps,$n,$concur,$safe_extra,$status,$duration,$n_success,$n_failed,$ttft_mean,$ttft_p99,$tpot_mean,$tpot_p99,$out_tps,$total_tps,$ts" \
        >> "$SUMMARY_CSV"
}