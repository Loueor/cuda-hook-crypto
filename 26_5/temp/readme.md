# 先快速解决下载问题

```bash
mkdir -p ~/vllm_bench
cd ~/vllm_bench

wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json \
    -O sharegpt.json

# 看看大小, 应该 ~370MB
ls -lh sharegpt.json
```

如果 HuggingFace 不稳, 备选源:
```bash
wget https://huggingface.co/datasets/Aeala/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json \
    -O sharegpt.json
```

**还要顺便拿 `backend_request_func.py`** (benchmark_serving.py 会 import 它):
```bash
ls /home/guanghui/LLM_test/backend_request_func.py
# 如果没有, 从 GitHub 拉
wget https://raw.githubusercontent.com/vllm-project/vllm/v0.17.1/benchmarks/backend_request_func.py \
    -O /home/guanghui/LLM_test/backend_request_func.py
```

---

# 关键认知: 参数是**两边**设置的, 不是 benchmark_serving 一个脚本

```
┌─────────────────────────────────────────────────────┐
│  组 A (cpu_offload_gb, swap_space, ...)             │
│  组 B (max_num_seqs, gpu_mem_util, ...)             │  ← 服务端 (启动 API server 时设)
│  ─ 改这些要 ★ 重启 server ★                          │
├─────────────────────────────────────────────────────┤
│  组 C (并发数, 请求速率, prompt 数, 数据集...)        │  ← 客户端 (benchmark_serving.py 参数)
│  ─ 改这些只需要 ★ 重跑 benchmark_serving.py ★        │
│  ─ 同一个 server 可以跑很多次不同 workload           │
└─────────────────────────────────────────────────────┘
```

所以**回答你的核心问题**: `benchmark_serving.py` 自己**只控制组 C**. 组 A、B 是 OpenAI API server 的启动参数, 必须重启 server.

---

# 3 种情形的具体跑法

## 情形 1: 变 A (推荐先做这个)

**变量**: `cpu_offload_gb` ∈ [0, 4, 8]  
**固定 B**: 工业典型配置 (下面列)  
**固定 C**: 200 个请求, request_rate=8 (中等负载)

需要**重启 server 3 次** (offload=0, 4, 8), 每次跑 baseline + copy_only = 6 个 server 启动周期.

**Server 启动 (例如 offload=4 + copy_only)**:
```bash
HOOK_ENABLE_CUBIN=0 \
HOOK_ENABLE_COPY=1 \
HOOK_ENCRYPT_COPY=1 \
HOOK_LOG_LEVEL=warn \
HOOK_LOG_FILE=~/LLM_test/26_5/logs/server_copy_offload4.log \
LD_PRELOAD=~/LLM_test/24_5/libhook_sm_89.so \
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --dtype float16 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --block-size 16 \
    --cpu-offload-gb 4 \
    --swap-space 4 \
    --port 8000
```

**对应 client (统一)**:
```bash
python3 benchmark_serving.py \
    --backend vllm \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --dataset-name sharegpt \
    --dataset-path ~/vllm_bench/sharegpt.json \
    --num-prompts 200 \
    --request-rate 8 \
    --save-result \
    --result-filename ~/LLM_test/26_5/results/E1_copy_offload4.json
```

## 情形 2: 变 B (调度参数)

**变量**: 挑 1-2 个有意义的, 不要全变. 推荐:
- `max_num_seqs` ∈ [64, 256, 1024]  (并发上限)
- 或者 `enforce_eager` ∈ [True, False] (eager vs graph)
**固定 A**: cpu_offload_gb=0 (默认)  
**固定 C**: 同情形 1

**Server 启动 (max_num_seqs=64 + baseline)**:
```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq --dtype float16 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 64 \                    # ← 变这个
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --port 8000
```

(注意没 `LD_PRELOAD` 就是 baseline; 加上就是 copy_only)

## 情形 3: 变 C (workload)

**好消息**: 这个**不用重启 server**, 只要把 server 启动一次, 然后多次跑 `benchmark_serving.py` 改 args.

**变量**: 
- `--request-rate` ∈ [1, 4, 8, 16, 32, inf] (inf = burst)
- 或 `--num-prompts` ∈ [100, 500, 1000]

**固定 A、B**: 工业典型配置

**示例 — 同一个 server, 跑 4 次不同 rate**:
```bash
for rate in 1 4 16 inf; do
    python3 benchmark_serving.py \
        --backend vllm \
        --model Qwen/Qwen2.5-7B-Instruct-AWQ \
        --dataset-name sharegpt \
        --dataset-path ~/vllm_bench/sharegpt.json \
        --num-prompts 200 \
        --request-rate $rate \
        --save-result \
        --result-filename ~/LLM_test/26_5/results/E3_rate${rate}.json
    sleep 5
done
```

---

# 工业典型配置的完整 CLI 参数

把这套作为**所有 3 个情形的"固定基线"** (除了你正在变的那个参数):

```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --dtype float16 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --block-size 16 \
    --swap-space 4 \
    --port 8000
    # 不加 --enforce-eager → 默认走 CUDA graph (工业典型)
    # 不加 --cpu-offload-gb → 默认 0
    # 不加 --enable-prefix-caching → 默认关
    # --kv-cache-dtype auto (默认)
```

注: vLLM 不同版本 CLI 参数名可能略变 (下划线 vs 短横), 用 `python3 -m vllm.entrypoints.openai.api_server --help | grep -E "(offload|swap|prefix|seqs|tokens)"` 确认.

---

# 关键问题: 工作流怎么管理?

每次重启 server 要等几十秒 model 加载, 中间还要确保上一个 server 干净退出. 手动跑这一套**容易出错**.

写个**master driver sh** 来管:

```bash
#!/usr/bin/env bash
# bench_driver.sh - 自动跑情形 1 全矩阵 (变 cpu_offload_gb, baseline vs copy_only)
set -e

RESULTS_DIR=~/LLM_test/26_5/results
LOG_DIR=~/LLM_test/26_5/logs
HOOK_SO=~/LLM_test/24_5/libhook_sm_89.so
BENCH_DIR=~/LLM_test  # benchmark_serving.py 所在目录
DATA=~/vllm_bench/sharegpt.json

mkdir -p $RESULTS_DIR $LOG_DIR

start_server() {
    local mode="$1"      # "baseline" or "copy_only"
    local offload="$2"   # cpu_offload_gb 值
    local logfile="$3"

    # 清掉残留
    pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
    sleep 3

    local env_prefix=""
    if [[ "$mode" == "copy_only" ]]; then
        env_prefix="LD_PRELOAD=$HOOK_SO HOOK_ENABLE_CUBIN=0 HOOK_ENABLE_COPY=1 HOOK_ENCRYPT_COPY=1 HOOK_LOG_LEVEL=warn HOOK_LOG_FILE=$LOG_DIR/server_${mode}_off${offload}.log"
    fi

    echo "▶ 启 server: mode=$mode offload=$offload"
    eval "$env_prefix python3 -m vllm.entrypoints.openai.api_server \
        --model Qwen/Qwen2.5-7B-Instruct-AWQ \
        --quantization awq --dtype float16 \
        --gpu-memory-utilization 0.9 \
        --max-num-seqs 256 \
        --max-num-batched-tokens 8192 \
        --enable-chunked-prefill \
        --cpu-offload-gb $offload \
        --port 8000 > $logfile 2>&1 &"

    # 等 server ready
    echo "  等 server 起来 (最多 120s)..."
    for i in $(seq 1 120); do
        if curl -s http://localhost:8000/v1/models > /dev/null 2>&1; then
            echo "  ✓ server ready ($i s)"
            return 0
        fi
        sleep 1
    done
    echo "  ✗ server 启动超时"
    return 1
}

run_bench() {
    local tag="$1"
    echo "▶ 跑 benchmark: $tag"
    cd $BENCH_DIR
    python3 benchmark_serving.py \
        --backend vllm \
        --model Qwen/Qwen2.5-7B-Instruct-AWQ \
        --dataset-name sharegpt \
        --dataset-path $DATA \
        --num-prompts 200 \
        --request-rate 8 \
        --save-result \
        --result-filename $RESULTS_DIR/${tag}.json
    echo ""
}

# ─── 情形 1: 变 cpu_offload_gb ───────────────────
for offload in 0 4 8; do
    for mode in baseline copy_only; do
        TAG="E1_${mode}_off${offload}"
        start_server "$mode" "$offload" "$LOG_DIR/server_${TAG}.log" || continue
        run_bench "$TAG"
    done
done

# 清理
pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
echo "✓ all done"
```

跑法:
```bash
chmod +x bench_driver.sh
./bench_driver.sh 2>&1 | tee ~/LLM_test/26_5/bench_driver.log
```

预计跑完时间: 6 次 × (load 30s + bench 3-5 min) ≈ **40 分钟**.

---

# 最后建议你的工作顺序

**今天就做**:
1. 先 `mkdir -p ~/vllm_bench` + 下 ShareGPT 数据
2. 试跑**最小验证组**: offload=0 一次 baseline + 一次 copy_only, 看通路通了
3. 没问题再跑全 6 组 (driver 自动化)

**明天/后天**:
- 看情形 1 的 6 组数, 决定要不要继续情形 2/3
- 大概率结论: copy_only 在 offload=0 时几乎透明 (符合预期), 在 offload=4/8 时有明显 overhead — 这就是核心数据

**报告写作时**:
- 一张表横轴 offload_gb, 纵轴 [TTFT, TPOT, throughput] × [baseline, copy_only, overhead %]
- 一张 overhead vs offload_gb 曲线图
- 就够了, 不用情形 2/3

要不要我现在就帮你把这个 `bench_driver.sh` 完整写出来 (含错误处理 + 进度显示 + 结果汇总), 你可以直接 chmod + 跑?