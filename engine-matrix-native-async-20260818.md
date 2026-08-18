# Native-like Async 多模型/多引擎/CUDA Graph 回归（2026-08-18）

## 配置

- GPU：RTX 4080 SUPER 16 GiB，Driver 595.84。
- Hook：CUDA 13 noreg，SHA-256 `89684be60312565db8b50345e810d0c9fdcf48f548085bbdf5efa47fe2f7f8f8`。
- vLLM 0.26.0、SGLang 0.5.16、Torch 2.11.0+cu130。
- 模型：`R1-Distill-Qwen-7B-AWQ` 和 `Llama-3.1-8B-AWQ`。
- 每组：15 次顺序请求（最多 32 new tokens）、1457-token 长 prompt（最多 256 new tokens）、4 个并发请求（最多 48 new tokens）。
- eager/Graph 各一组；vLLM Graph 使用 `FULL_AND_PIECEWISE`，SGLang Graph decode 日志必须显示 `cuda graph: True`。
- `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` 仅为回归配置；copy/cubin 加密开启，UVA shadow 关闭，不启用明文 dump。
- AWQ 单次最大 HtoD staging 约 1.08--1.13 GB。首次矩阵显式设置 pinned pool soft/hard/max-cached-single 为 512/2048/128 MiB；随后程序默认值已修正为同一配置，并在不设置任何 `HOOK_POOL_*` 环境变量时完整重跑八组。超大 slot 为 transient，完成后释放。

## 正确性和保护统计

所有八组均为：15 次顺序请求成功、长请求成功、4 并发成功；`encrypt/decrypt/auth=0`、`plaintext_fallback=0`、`poisoned=0`、`quarantined=0`、`native async failed=0`，且 submitted 与 completed 完全相等。

| 引擎 | 模型 | 模式 | HtoD | DtoH | Async submitted/completed | Graph launch / instantiate |
| --- | --- | --- | --- | --- | --- | --- |
| vLLM | R1-Qwen-7B-AWQ | eager | 2686 / 5.19 GiB | 1592 / 11.72 KiB | 4278 / 4278 | 0 / 0 |
| vLLM | R1-Qwen-7B-AWQ | Graph | 2710 / 5.19 GiB | 1592 / 11.72 KiB | 4302 / 4302 | 797 / 119 |
| vLLM | Llama-3.1-8B-AWQ | eager | 3493 / 5.56 GiB | 1848 / 234.01 MiB | 5341 / 5341 | 0 / 0 |
| vLLM | Llama-3.1-8B-AWQ | Graph | 3517 / 5.56 GiB | 1848 / 234.01 MiB | 5365 / 5365 | 801 / 135 |
| SGLang | R1-Qwen-7B-AWQ | eager | 2641 / 5.19 GiB | 2499 / 18.65 KiB | 5140 / 5140 | 0 / 0 |
| SGLang | R1-Qwen-7B-AWQ | Graph | 1852 / 5.19 GiB | 922 / 8.32 KiB | 2774 / 2774 | 793 / 3 |
| SGLang | Llama-3.1-8B-AWQ | eager | 2649 / 5.33 GiB | 2499 / 18.65 KiB | 5148 / 5148 | 0 / 0 |
| SGLang | Llama-3.1-8B-AWQ | Graph | 1867 / 5.33 GiB | 927 / 8.36 KiB | 2794 / 2794 | 793 / 36 |

Graph 组不只是配置成功：vLLM 日志完成 PIECEWISE/FULL capture，SGLang decode 日志持续显示 `cuda graph: True`，Hook 同时观测到非零 `cuGraphLaunch`。

## 性能观察与对照

这不是严格 benchmark，但同一客户端工作负载可用于发现明显异常。Llama-3 的 vLLM Graph/eager 总时间为约 7.0/7.3 秒；SGLang 四组约 36.4--37.4 秒。R1-Qwen 的 vLLM Graph 为约 52.6 秒，eager 为约 7.7 秒。额外无 Hook 对照仍为 Graph 52.1 秒、eager 7.0 秒，因此该 7 倍差异来自 vLLM 0.26 + R1-Qwen-AWQ Graph 组合本身，不是 Hook 引入；Hook 相对同模式约为 eager +10%、Graph +0.9%，不可据此替代正式多轮 benchmark。

## 失败试跑和边界

旧默认 pool hard budget 1024 MiB 时，约 1.09 GB 的 AWQ embedding 权重 HtoD 被 fail-closed 拒绝，返回 OOM；默认值现已改为 2048 MiB并通过无环境覆盖矩阵。Llama-3 在 `gpu_memory_utilization=0.78` 时又因 KV cache 真实显存 OOM；降至 0.65 后 eager/Graph 均通过。两类失败均无明文回退。

本轮证明当前 linear copy 保护、native-like Async completion 和普通 graph launch/instantiate hook 能与上述框架 Graph replay 共存；它不等于 CUDA Graph memcpy node 已进入保护。Graph node 内嵌 memcpy、HOST-backed VMM direct access、外部 descriptor 和任意 `cuCtxCreate` context 的密码资源仍是既有边界。

原始结果位于：

- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-results-20260818`
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-baseline-20260818`
- harness：`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix`

## 默认容量修复后的复验

修复后使用新产物 SHA-256 `2432acbfe81460e07d9efeaba60be639b58363d91081ab845cf22eec1378dbf1`，删除 harness 中所有 `HOOK_POOL_*` 覆盖，再次执行同一八组矩阵。八组结果与上表的 copy 数量基本一致，全部成功；pool `exhausted=0`，每组 `trims=2`，async submitted=completed。复验目录：

- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-default-pool-20260818`
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-pool-negative-20260818`（显式 hard=1024 MiB 的预期失败）
# 2026-08-19 Graph direct-UVA 五项修改后的回归

使用新产物 SHA-256
`7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a`，对
`R1-Distill-Qwen-7B-AWQ` Graph 模式再次运行完整客户端工作负载：

| 引擎 | 15 顺序/长 prompt/4 并发 | Graph instantiate/launch | async submitted/completed | failure/fallback |
| --- | --- | --- | --- | --- |
| vLLM 0.26 | 全部成功 | 119/797 | 4302/4302 | 0 |
| SGLang 0.5.16 | 全部成功 | 3/793 | 2774/2774 | 0 |

新增的 stream/event/context completion hook、context destroy cleanup 和 multi-exec support 没有
破坏框架 Graph 生命周期。结果位于
`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/five-items-regression-20260819/`。
本轮框架 workload 仍未命中 Graph direct-UVA；2--4 shadow slot 由专项 probe 验证。
