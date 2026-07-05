# tun 1



# 立刻执行: 2 个终端的完整流程

## Terminal 1 — 启 vLLM API server (baseline, 不开 hook)

```bash
cd ~/LLM_test/26_5
mkdir -p logs results

TF_CPP_MIN_LOG_LEVEL=3 \
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --dtype float16 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 128 \
    --max-num-batched-tokens 2048 \
    --enable-chunked-prefill \
    --port 8000 \
    2>&1 | tee logs/server_v3.log
```

**等到看到这一行**:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```
**才继续下一步**. 大概 1-2 分钟 (要加载 5GB 模型).

## Terminal 2 — 跑 baseline benchmark

**新开一个 SSH 窗口**, 跑:

```bash
mkdir -p ~/LLM_test/26_5/results

TF_CPP_MIN_LOG_LEVEL=3 \
vllm bench serve \
    --backend vllm \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --dataset-name random \
    --random-input-len 512 \
    --random-output-len 512 \
    --num-prompts 400 \
    --request-rate 8 \
    --max-concurrency 100 \
    --save-result \
    --result-filename ~/LLM_test/26_5/results/baseline.json
```

大概 25-40 秒跑完, 跑完会输出一个表格 (TTFT/TPOT/throughput 各项数字).

**把这个表格贴上来**, 我看一眼数字合不合理.

## run 1

对, 大部分用默认. 让我说清楚每个参数**为什么这么选**, 以及**没列的那些都默认什么**.

# 我列的参数 — 每个都有目的

| 参数 | 我设的值 | 为什么 |
|---|---|---|
| `--model` | Qwen2.5-7B-Instruct-AWQ | 你测试用的模型 |
| `--quantization awq` | awq | AWQ 模型必须显式声明 |
| `--dtype float16` | float16 | 跟 stage 2 一致, 4080 SUPER 没 BF16 优势 |
| `--gpu-memory-utilization 0.9` | 0.9 | 工业典型, 留 10% 给 system overhead |
| `--max-num-seqs 256` | 256 | 工业典型并发上限 |
| `--max-num-batched-tokens 8192` | 8192 | 工业典型, 平衡延迟和吞吐 |
| `--enable-chunked-prefill` | on | 工业默认 on (避免长 prompt 阻塞) |
| `--block-size 16` | 16 | KV cache 块粒度, 工业典型 |
| `--swap-space 4` | 4 GB | CPU swap 容量, 工业典型小值 |
| `--port 8000` | 8000 | OpenAI API 端口 |

# 没列的参数 — 它们的默认值 + 影响

| 参数 | 默认值 | 该不该改 |
|---|---|---|
| `--enforce-eager` | **False** (走 CUDA graph) | 不改, 工业默认 graph |
| `--cpu-offload-gb` | **0** | 现在不改, 后续做"情形 1"时变它 |
| `--enable-prefix-caching` | **False** | 先关掉, 简化分析. 工业上其实常开, 后续可以加 |
| `--kv-cache-dtype` | auto (跟模型 dtype 一致) | 不改 |
| `--tensor-parallel-size` | 1 | 你单 GPU, 不能改 |
| `--pipeline-parallel-size` | 1 | 同上 |
| `--max-model-len` | 模型 config 里读 (Qwen2.5 应该是 32768) | 不改 |
| `--max-num-prefill-tokens` | None | 由 chunked-prefill 控制 |
| `--scheduling-policy` | "fcfs" (先到先服务) | 工业默认 |
| `--trust-remote-code` | False | 不改 (本地模型不需要) |
| `--disable-log-requests` | False (会打日志) | 工业上可以加, 但你测试时打日志方便看 |

# 我刻意没列的 "易踩坑" 选项

| 选项 | 风险 | 备注 |
|---|---|---|
| `--enforce-eager` | 用 eager 会**显著降低工业代表性** | 不要加 |
| `--enable-prefix-caching` | random 数据集每条 prompt 不同, **prefix cache 几乎不命中**, 加了浪费 | 先不加 |
| `--cpu-offload-gb` | 这个是后续要变的实验变量, 不在 baseline 里加 | 阶段 2 才用 |

---

# 完整版 — 如果你想"显式声明所有重要参数"

有些工程师喜欢把默认值也写出来 (clarity 优先, 避免不同 vLLM 版本默认值漂移). 那就这样:

```bash
TF_CPP_MIN_LOG_LEVEL=3 \
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --dtype float16 \
    \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 8192 \
    --block-size 16 \
    --swap-space 4 \
    \
    --enable-chunked-prefill \
    --kv-cache-dtype auto \
    --cpu-offload-gb 0 \
    \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --trust-remote-code \
    \
    --host 0.0.0.0 \
    --port 8000 \
    2>&1 | tee logs/server_baseline.log
```

加了:
- `--kv-cache-dtype auto` (显式)
- `--cpu-offload-gb 0` (显式表明"没开 offload")
- `--tensor-parallel-size 1` 等并行设置
- `--trust-remote-code` (Qwen 可能用到)
- `--host 0.0.0.0` (默认就是, 显式声明)

**功能上跟简短版完全一样**, 但实验日志里能直接看到"所有关键参数是什么". 工业界做正经测试时这种写法常见.

---

# 我建议先用简短版

理由:
1. **能少几行少几行** — 跑通是第一目标, 优雅是第二目标
2. **后续做参数扫描时**, 你会逐渐把变化的参数显式加出来, 自然演化成完整版
3. **CLI 兼容性更好** — 新版 vLLM 可能改一些默认值, 但不会改名

跑通之后, 我们整理一个**"完整工业 baseline 配置"** 的标准模板, 后续所有实验都拿它当起点改一两个参数. 那才是正经做法.

---

**现在的具体动作**: 跑那条简短版 (你刚贴的), 等 server 起来 (~1 min), Terminal 2 跑 bench, 拿到第一组数据. 数据出来再讨论参数细化.