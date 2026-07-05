#!/usr/bin/env bash
# bench_driver.sh — 主驱动: 串行跑 experiments.txt 里所有实验, 失败即停, 支持 resume
#
# 用法:
#   ./bench_driver.sh                  从头跑 (或从 .bench_state 续跑)
#   ./bench_driver.sh --resume         显式续跑 (跟无参一样, 但更清晰)
#   ./bench_driver.sh --from-exp B3    从指定 ID 开始, 忽略 state
#   ./bench_driver.sh --only E1       只跑指定 ID 这一组, 跑完即停
#   ./bench_driver.sh --reset          清空 state 和 results, 从头跑
#   ./bench_driver.sh --dry-run        只打印计划, 不真跑
#   ./bench_driver.sh --list           列实验清单看一眼

set -euo pipefail
cd "$(dirname "$0")"

# 加载函数库
# shellcheck source=lib_bench.sh
source ./lib_bench.sh

EXP_FILE="${EXP_FILE:-./experiments.txt}"
STATE_FILE="$ROOT/.bench_state"
SUMMARY_CSV="$ROOT/summary.csv"

# ─── 参数解析 ───────────────────────────────────────────────
MODE="resume"
FROM_EXP=""
DRY_RUN=0
LIST_ONLY=0
ONLY_EXP=""        # --only <ID>: 只跑这一组, 不往后续跑

while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)     MODE="resume" ;;
        --from-exp)   FROM_EXP="$2"; shift ;;
        --only)       ONLY_EXP="$2"; shift ;;
        --reset)      MODE="reset" ;;
        --dry-run)    DRY_RUN=1 ;;
        --list)       LIST_ONLY=1 ;;
        --help|-h)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            log_err "未知参数: $1"
            exit 2
            ;;
    esac
    shift
done

# ─── 读 experiments.txt ─────────────────────────────────────
declare -a EXP_IDS EXP_HOOK EXP_IN EXP_OUT EXP_RPS EXP_N EXP_CONCUR EXP_EXTRA

while IFS=$'\t' read -r id hook in_len out_len rps n concur extra; do
    # 跳过空行和注释
    [[ -z "$id" || "$id" =~ ^# ]] && continue
    EXP_IDS+=("$id")
    EXP_HOOK+=("$hook")
    EXP_IN+=("$in_len")
    EXP_OUT+=("$out_len")
    EXP_RPS+=("$rps")
    EXP_N+=("$n")
    EXP_CONCUR+=("$concur")
    EXP_EXTRA+=("$extra")
done < "$EXP_FILE"

N_EXP=${#EXP_IDS[@]}
log_info "已加载 $N_EXP 个实验定义自 $EXP_FILE"

# ─── --list ───────────────────────────────────────────────
if [[ $LIST_ONLY -eq 1 ]]; then
    echo
    printf "%-5s %-12s %-6s %-6s %-5s %-5s %-7s %s\n" \
        ID HOOK IN OUT RPS N CONCUR EXTRA
    for i in "${!EXP_IDS[@]}"; do
        printf "%-5s %-12s %-6s %-6s %-5s %-5s %-7s %s\n" \
            "${EXP_IDS[i]}" "${EXP_HOOK[i]}" "${EXP_IN[i]}" "${EXP_OUT[i]}" \
            "${EXP_RPS[i]}" "${EXP_N[i]}" "${EXP_CONCUR[i]}" "${EXP_EXTRA[i]}"
    done
    exit 0
fi

# ─── --reset ──────────────────────────────────────────────
if [[ "$MODE" == "reset" ]]; then
    log_warn "--reset: 删除 state 和 results"
    rm -f "$STATE_FILE" "$SUMMARY_CSV"
    rm -rf "$ROOT/results"
    mkdir -p "$ROOT/results"
fi

# ─── 找起点 ──────────────────────────────────────────────────
start_idx=0
if [[ -n "$FROM_EXP" ]]; then
    # 显式指定起点
    for i in "${!EXP_IDS[@]}"; do
        if [[ "${EXP_IDS[i]}" == "$FROM_EXP" ]]; then
            start_idx=$i
            break
        fi
    done
    if [[ "${EXP_IDS[start_idx]}" != "$FROM_EXP" ]]; then
        log_err "找不到实验 ID: $FROM_EXP"
        exit 2
    fi
    log_info "从 $FROM_EXP (索引 $start_idx) 开始"
elif [[ -f "$STATE_FILE" ]]; then
    # 从 state 续跑
    local_next=$(grep '^NEXT=' "$STATE_FILE" | tail -1 | cut -d= -f2)
    if [[ -n "$local_next" ]]; then
        for i in "${!EXP_IDS[@]}"; do
            if [[ "${EXP_IDS[i]}" == "$local_next" ]]; then
                start_idx=$i
                break
            fi
        done
        log_info "续跑: 从 $local_next (索引 $start_idx) 开始"
    fi
fi

# ─── --only: 覆盖起点, 并把范围锁成单组 ────────────────────
end_idx=$((N_EXP - 1))
if [[ -n "$ONLY_EXP" ]]; then
    only_idx=-1
    for i in "${!EXP_IDS[@]}"; do
        if [[ "${EXP_IDS[i]}" == "$ONLY_EXP" ]]; then
            only_idx=$i
            break
        fi
    done
    if [[ $only_idx -lt 0 ]]; then
        log_err "找不到实验 ID: $ONLY_EXP"
        exit 2
    fi
    start_idx=$only_idx
    end_idx=$only_idx
    log_info "--only: 仅跑 $ONLY_EXP (索引 $only_idx), 跑完即停"
fi

# ─── --dry-run ────────────────────────────────────────────
if [[ $DRY_RUN -eq 1 ]]; then
    log_step "DRY-RUN: 将依次执行下列实验"
    for i in $(seq $start_idx $end_idx); do
        echo "  ${EXP_IDS[i]}  hook=${EXP_HOOK[i]}  in=${EXP_IN[i]} out=${EXP_OUT[i]} rps=${EXP_RPS[i]} n=${EXP_N[i]} concur=${EXP_CONCUR[i]} extra=${EXP_EXTRA[i]}"
    done
    exit 0
fi

# ─── 信号处理: Ctrl-C 时干净退出 ───────────────────────────
cleanup_on_exit() {
    log_warn "收到中断信号, 清理..."
    stop_gpu_monitor || true
    stop_server || true
    kill_lingering || true
    # 记录当前位置便于续跑
    if [[ -n "${CURRENT_EXP_ID:-}" ]]; then
        echo "NEXT=$CURRENT_EXP_ID" > "$STATE_FILE"
        echo "REASON=interrupted_$(date +%Y%m%d_%H%M%S)" >> "$STATE_FILE"
        log_info "已写入 state, 下次 ./bench_driver.sh 会从 $CURRENT_EXP_ID 续跑"
    fi
    exit 130
}
trap cleanup_on_exit INT TERM

# ─── 初始化 summary.csv ──────────────────────────────────────
if [[ ! -f "$SUMMARY_CSV" ]]; then
    echo "exp_id,hook,in_len,out_len,rps,n_prompts,concurrency,server_extra,status,bench_duration_s,success_reqs,failed_reqs,ttft_mean_ms,ttft_p99_ms,tpot_mean_ms,tpot_p99_ms,output_tok_per_s,total_tok_per_s,timestamp" \
        > "$SUMMARY_CSV"
fi

# ─── 主循环 ──────────────────────────────────────────────────
log_step "开始批量实验, 共 $((N_EXP - start_idx)) 组待跑"
clear_proxy

START_TS=$(date +%s)

for i in $(seq $start_idx $end_idx); do
    id="${EXP_IDS[i]}"
    hook="${EXP_HOOK[i]}"
    in_len="${EXP_IN[i]}"
    out_len="${EXP_OUT[i]}"
    rps="${EXP_RPS[i]}"
    n="${EXP_N[i]}"
    concur="${EXP_CONCUR[i]}"
    extra="${EXP_EXTRA[i]}"
    CURRENT_EXP_ID="$id"

    log_step "[$((i+1))/$N_EXP] $id  hook=$hook  in=$in_len out=$out_len rps=$rps n=$n"

    # 实验结果目录 — 如果是重跑, 先清空确保干净
    tag="${id}_${hook}_in${in_len}o${out_len}rps${rps}"
    out_dir="$ROOT/results/$tag"
    if [[ -d "$out_dir" ]]; then
        log_info "$id: 检测到旧结果, 清理 $out_dir"
        rm -rf "$out_dir"
    fi
    mkdir -p "$out_dir"

    # 顺便把 summary.csv 里这个 id 的旧行删掉 (header 保留)
    if [[ -f "$SUMMARY_CSV" ]]; then
        local_tmp=$(mktemp)
        awk -F',' -v id="$id" 'NR==1 || $1 != id' "$SUMMARY_CSV" > "$local_tmp"
        mv "$local_tmp" "$SUMMARY_CSV"
    fi

    # 0. 清残留
    kill_lingering

    # 1. 启 server
    if ! start_server "$hook" "$extra" "$out_dir"; then
        log_err "$id: start_server 失败"
        echo "NEXT=$id" > "$STATE_FILE"
        echo "REASON=start_server_failed" >> "$STATE_FILE"
        exit 1
    fi

    # 2. 等 ready
    if ! wait_server_ready 180; then
        log_err "$id: server 没起来"
        # 检查日志
        check_server_log "$SERVER_LOG" || true
        stop_server || true
        echo "NEXT=$id" > "$STATE_FILE"
        echo "REASON=server_not_ready" >> "$STATE_FILE"
        echo "FAILED" > "$out_dir/status.txt"
        exit 1
    fi

    # 3. 启 GPU monitor
    start_gpu_monitor "$out_dir/gpu_monitor.csv"

    # 4. 跑 bench
    bench_ok=1
    if ! run_bench "$in_len" "$out_len" "$rps" "$n" "$concur" \
                   "$out_dir/bench.json" "$out_dir/bench.log"; then
        bench_ok=0
    fi

    # 5. dump hook stats (即使 bench 失败也 dump, 看到底吃了多少)
    dump_hook_stats "$hook"

    # 6. 停 GPU monitor
    stop_gpu_monitor

    # 7. 检查 server log
    log_safe=1
    if ! check_server_log "$SERVER_LOG"; then
        log_safe=0
    fi

    # 8. 停 server（monitor 模式多给时间，让 NVBit 写完退出汇总）
    if [[ "$hook" == "monitor" ]]; then
        stop_server 35
    else
        stop_server
    fi

    # 9. 判定本组结果
    if [[ $bench_ok -eq 1 && $log_safe -eq 1 ]]; then
        echo "OK" > "$out_dir/status.txt"
        log_ok "$id 完成"
        # 追加 summary
        append_to_summary "$id" "$hook" "$in_len" "$out_len" "$rps" "$n" "$concur" "$extra" \
                          "OK" "$out_dir"
    else
        # 失败 = 写 state + 退出, 让用户去 debug
        local_reason="unknown"
        [[ $bench_ok -eq 0 ]] && local_reason="bench_failed"
        [[ $log_safe -eq 0 ]] && local_reason="server_oom_or_crash"
        echo "FAILED:$local_reason" > "$out_dir/status.txt"
        echo "NEXT=$id" > "$STATE_FILE"
        echo "REASON=$local_reason" >> "$STATE_FILE"
        echo "TS=$(date +%Y-%m-%d_%H:%M:%S)" >> "$STATE_FILE"

        append_to_summary "$id" "$hook" "$in_len" "$out_len" "$rps" "$n" "$concur" "$extra" \
                          "FAILED:$local_reason" "$out_dir"

        log_err "═══════════════════════════════════════"
        log_err "实验 $id 失败 ($local_reason)"
        log_err "已写入 state, 修好后 ./bench_driver.sh 续跑"
        log_err "结果目录: $out_dir"
        log_err "═══════════════════════════════════════"
        exit 1
    fi

    # 组间间隔, 让 GPU 真冷却
    sleep 3
done

# ─── --only: 单组跑完即停, 不动 state ───────────────────────
if [[ -n "$ONLY_EXP" ]]; then
    log_step "--only $ONLY_EXP 完成 (未修改续跑 state)"
    log_ok "结果目录: $ROOT/results/"
    exit 0
fi

# ─── 全部成功 ───────────────────────────────────────────────
END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
ELAPSED_MIN=$((ELAPSED / 60))

rm -f "$STATE_FILE"
log_step "全部完成!  耗时 ${ELAPSED_MIN} 分钟 (${ELAPSED} 秒)"
log_ok "汇总: $SUMMARY_CSV"
log_ok "结果目录: $ROOT/results/"