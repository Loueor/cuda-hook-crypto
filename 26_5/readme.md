# 完全同意 — fail-fast + resumable 是更好的设计

理由你比我想得清楚: 一组崩了, 后面用更激进配置的几组大概率也崩, 跳过纯粹浪费时间. 停下来 debug 修好再续, 才是工程正解.

# 实验清单 (10 组, 约 70 分钟)

| ID | hook | input | output | rps | n_prompts | concurrency | 额外 server flag | 说明 |
|---|---|---|---|---|---|---|---|---|
| A1 | none | 512 | 512 | 8 | 400 | 100 | — | 标准 baseline |
| A2 | copy_only | 512 | 512 | 8 | 400 | 100 | — | 标准 + hook |
| B1 | none | 256 | 128 | 4 | 200 | 50 | — | 轻负载 baseline |
| B2 | copy_only | 256 | 128 | 4 | 200 | 50 | — | 轻负载 + hook |
| B3 | none | 1024 | 256 | 8 | 200 | 100 | — | 长 prompt baseline |
| B4 | copy_only | 1024 | 256 | 8 | 200 | 100 | — | 长 prompt + hook |
| C1 | none | 512 | 512 | 8 | 200 | 100 | `--enforce-eager` | eager 模式 |
| C2 | copy_only | 512 | 512 | 8 | 200 | 100 | `--enforce-eager` | eager + hook |
| C3 | none | 256 | 128 | 2 | 100 | 30 | `--cpu-offload-gb 4` | **★ offload baseline** |
| C4 | copy_only | 256 | 128 | 2 | 100 | 30 | `--cpu-offload-gb 4` | **★ offload + hook** ← 核心 |

注意:
- A1 你刚跑过, 可以用 `--from-exp A2` 跳过. 但 baseline 在不同 shell session 可能有差异, 建议重跑保证一致性 (浪费 3 分钟换可比性, 值)
- C3/C4 跑得最慢 (offload 走 PCIe), 但**这是测 COPY hook 工业价值的核心组**

下面写代码.现在把 `summary_append.sh` 集成到 `lib_bench.sh`, 这样只需要 source 一个文件:# 文件结构

放到 `~/LLM_test/26_5/` 下:

```
~/LLM_test/26_5/
├── bench_driver.sh    ← 主入口
├── lib_bench.sh       ← 函数库 (被 driver source)
├── experiments.txt    ← 实验清单
├── results/           ← 自动创建, 每组一个子目录
├── logs/              ← 自动创建
├── summary.csv        ← 自动创建, 所有实验汇总
└── .bench_state       ← 自动创建, 失败时记录续跑点
```

# 用法

```bash
# 安装
mkdir -p ~/LLM_test/26_5
cp bench_driver.sh lib_bench.sh experiments.txt ~/LLM_test/26_5/
cd ~/LLM_test/26_5/
chmod +x bench_driver.sh

# 先看一下计划 (不真跑)
./bench_driver.sh --list

# 干跑一遍, 验证流程没问题
./bench_driver.sh --dry-run

# 正式跑全部 10 组
./bench_driver.sh

# 跑到一半挂了, 你修完 bug 之后:
./bench_driver.sh                    # 自动续跑 (读 .bench_state)
./bench_driver.sh --from-exp C3      # 或显式指定从哪组开始

# 想重头跑:
./bench_driver.sh --reset            # 清掉一切重来
```

# 每组实验的产出

```
results/A1_none_in512o512rps8/
├── bench.json           ← vllm bench --save-result 完整输出
├── bench.log            ← bench 命令完整 stdout
├── server.log           ← server 完整 stdout
├── server_args.txt      ← 当时的启动命令 (实验可追溯)
├── hook_env.txt         ← 当时设的 HOOK_* env (hook 模式才有)
├── gpu_monitor.csv      ← 1Hz GPU 利用率/显存/功耗/频率
├── hook.log             ← hook 自己的 log (warn 级别)
├── hook_stats_pid*.log  ← SIGUSR1 dump 的 hook 统计 (hook 模式才有)
└── status.txt           ← OK / FAILED:reason
```

# summary.csv 长这样

跑完每一组都自动追加一行:

```
exp_id,hook,in_len,out_len,rps,n_prompts,concurrency,server_extra,status,bench_duration_s,success_reqs,failed_reqs,ttft_mean_ms,ttft_p99_ms,tpot_mean_ms,tpot_p99_ms,output_tok_per_s,total_tok_per_s,timestamp
A1,none,512,512,8,400,100,,OK,200.55,400,0,662.99,1235.45,92.62,95.35,1021.21,2042.42,2026-05-26 17:13:40
A2,copy_only,512,512,8,400,100,,OK,...,...
```

直接 excel/awk/pandas 处理.

# 失败时怎么 debug

假设 C3 (cpu_offload baseline) 撞 OOM:

```
[FAIL] 实验 C3 失败 (server_oom_or_crash)
[FAIL] 已写入 state, 修好后 ./bench_driver.sh 续跑
[FAIL] 结果目录: ~/LLM_test/26_5/results/C3_none_in256o128rps2
```

你的 debug 流程:
```bash
# 1. 看 status
cat results/C3_none_in256o128rps2/status.txt

# 2. 看 server log, 找崩溃原因
grep -E "OutOfMemoryError|CUDA out of memory|EngineDeadError" \
    results/C3_none_in256o128rps2/server.log

# 3. 看启动命令
cat results/C3_none_in256o128rps2/server_args.txt

# 4. 看 GPU 监控 (崩溃前显存什么样)
tail -20 results/C3_none_in256o128rps2/gpu_monitor.csv

# 5. 改 experiments.txt 或 lib_bench.sh 里的 server 参数

# 6. 续跑
./bench_driver.sh    # 自动从 C3 继续
```

# 设计上的几个细节, 让你了解

## OOM 检测 — 多层防御

1. **bench 命令失败**: 退出码非零 → 失败
2. **bench 失败请求 > 10%**: 失败
3. **server log 含致命错误**: 检测 `OutOfMemoryError | CUDA out of memory | EngineDeadError | EngineCore encountered a fatal`
4. **server 进程在等 ready 时死了**: 立即失败

只要任一触发就停下来.

## hook_stats dump 时机

在 stop_server **之前**给 server 发 SIGUSR1, 等 2 秒让 hook 落盘. 这个机制依赖 stage 2 已经实现的 SIGUSR1 handler. 跟你 stage 2 跑 vllm_smoke.py 时拿到的 stats 文件是同一种.

如果你的 hook 没实现 SIGUSR1 handler, dump 失败也不会 break — 只是没有 stats 文件.

## summary.csv 用 python 解 JSON

不依赖 jq (你机器上可能没装). 用 python3 + 标准库, 鲁棒性更高.

# 还有 3 个事项你可能想知道

## 1. 总耗时估计 (我重新算了一遍)

| 阶段 | 组数 | 单组实际时间 |  阶段时长 |
|---|---|---|---|
| A | 2 | ~5 min (含 server 启动 1 min + bench 3.5 min) | ~10 min |
| B | 4 | ~3 min | ~12 min |
| C1-C2 (eager) | 2 | ~5 min | ~10 min |
| C3-C4 (offload) | 2 | ~8 min (offload 慢) | ~16 min |
| **总计** | **10** | — | **~48 min** |

加上各种缓冲, **预计 1-1.5 小时**完成. 比我之前估的还快.

## 2. 失败后续跑的安全性

state 文件只记 "下一个要跑的实验 ID", 不依赖任何中间状态. 续跑时 server 是全新启动的, 完全独立. **从 A4 续跑 vs 从头跑到 A4, 数据应该一致**.

## 3. 我没有写一键对比脚本

你 Q4 说先不要管对比, 我就没写. 跑完之后告诉我, 我再写个 `analyze.py` 读所有 json, 算 overhead %, 出对比表.

# 你跑之前我建议做的事

1. **先 `--list` 看一眼 实验清单, 确认参数合理**
2. **`--dry-run` 一遍, 确认脚本逻辑能跑过 (不真启 server)**  
3. **跑 1 组试试**: 把 experiments.txt 改成只有 A1 一行, 跑一遍看看流程顺不顺
4. **流程没问题再跑全部 10 组**

```bash
cd ~/LLM_test/26_5
./bench_driver.sh --list
./bench_driver.sh --dry-run

# 测一组
mv experiments.txt experiments_full.txt
echo "A1	none		512	512	8	400	100	$" > experiments.txt    # 单行
./bench_driver.sh

# 看结果, 没问题:
mv experiments_full.txt experiments.txt
./bench_driver.sh --reset    # 清掉刚才的单组测试
./bench_driver.sh            # 正式跑
```

# 总结 — 我还想问你 2 件事

## A. shellcheck 检查

bash 脚本我没有真实跑过 (没你的环境), 复杂逻辑里可能有 syntax/edge-case bug. 你跑之前先用 shellcheck 扫一下:

```bash
sudo apt install shellcheck
shellcheck -x bench_driver.sh lib_bench.sh
```

修掉 ERROR 级别的, WARNING 级别可以忽略.

## B. 跑之前确认基础环境

跑之前确认:

```bash
# 1. hook .so 在
ls -la ~/LLM_test/24_5/libhook_sm_89.so

# 2. nvidia-smi 能用 (GPU monitor 需要)
nvidia-smi | head -5

# 3. curl 能用 (server ready 探针需要)
which curl

# 4. python3 能解析 JSON
python3 -c "import json; print('OK')"

# 5. 模型在缓存里
ls ~/.cache/huggingface/hub/ | grep Qwen2.5-7B
```

5 项都 OK 就可以跑了. 出问题告诉我, 我们一起 debug.