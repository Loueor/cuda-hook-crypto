# CUDA Hook / UVA / Graph 当前转接入口

最后核对：2026-08-19 04:20 CST

> 本文件是新对话的唯一入口，不替代详细设计文档。新代理必须先完整读完本文件，再按下述
> 顺序读取权威原文；不得只根据本文件的摘要直接修改代码。

## 1. 连接与工作边界

```text
SSH: guanghui@10.16.29.50
当前开发源码:
  /home/guanghui/cuda13-migration/hook-observe-dev-20260804/source
实际 Git 工作树:
  /home/guanghui/LLM_test/cuda-hook-crypto-git-20260818
Git 分支:
  cuda13-uva-native-async-20260818
```

开始时先进行只读分析。除非用户明确要求修改，否则不要改代码、构建、commit 或 push。
开发源码是当前运行/实验依据；Git 工作树用于整理提交，两者修改后必须显式同步和核对，
不能假设目录内容天然相同。

## 2. 必读文档顺序

必须完整阅读：

1. `/home/guanghui/LLM_test/AGENTS.md`
2. `/home/guanghui/LLM_test/DOCS.md`
3. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/UVA-current.md`
4. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/graph-memcpy-protection-20260818.md`
5. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/engine-matrix-native-async-20260818.md`
6. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/graph-uva-async-context-multiexec-20260819.md`
7. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/api-throughput-20260819.md`
8. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/delete.md`
9. `/home/guanghui/LLM_test/cuda13.md`

需要理解 Hook 总体代码结构、构建目标或环境变量时，再完整阅读：

10. `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/readme.md`

`UVA-report.md` 是历史实验日志，只用于补充早期演进背景。它与当前源码或
`UVA-current.md` 冲突时，以当前开发源码和 `UVA-current.md` 为准。

## 3. 当前任务范围

用户只保护经过 PCIe 链路传播的数据，当前关注：

- 显式 `cuMemcpy*`/Graph memcpy 的 HOST↔DEVICE 传输；
- mapped pinned 被 GPU kernel 直接 load/store；
- HOST/HOST_NUMA-backed VMM 被 GPU kernel 直接 load/store；
- Managed allocation 因迁移或 host residency 产生的 PCIe 传播；
- CUDA Graph 是否把以上路径封装到 replay 内。

不要把纯 DEVICE-backed VMM 上的 GPU 内部读写误称为 PCIe 数据传输。VMM 是地址和
physical backing 管理机制，本身不等于 copy，也不必然经过 PCIe。

## 4. 当前 Graph PCIe 覆盖状态

| Graph 中的 PCIe 路径 | 当前状态 |
| --- | --- |
| Graph HtoD/DtoH memcpy node | 已保护或 fail-closed |
| Graph kernel 直接访问 mapped pinned | 已扫描/provenance；保护开启时 fail-closed；透明 shadow 待实现 |
| Graph kernel 直接访问 HOST-backed VMM | 已扫描/provenance；保护开启时 fail-closed；透明 shadow 待实现 |
| Graph kernel 使用 Managed 指针 | 已扫描/provenance；保护开启时 fail-closed；迁移语义/透明保护待实现 |

关键边界：`Graph PCIe memcpy node=0` 只能排除显式 memcpy node，不能排除 Graph kernel
通过 pointer 参数直接访问 host backing。普通 `cuLaunchKernel*` scanner 不会在
`cuGraphLaunch` 内部逐 kernel 重入。

当前 `hook_graph_copy_prepare()` 会在 `cuGraphInstantiate*` 递归遍历 kernel/child graph，
读取参数并复用普通 UVA scanner 的参数布局 cache、observation registry 和 Driver pointer
attribute fallback。命中会写 `[UVA-GRAPH-KERNEL-ARG]`/JSONL provenance，并以 exec 为键
保存计划，在首次 replay 记录 backtrace。仅 reserve、尚未 map 的 VMM 地址不算有效命中。

`cuGraphKernelNodeSetParams{,_v2}`、`cuGraphExecKernelNodeSetParams{,_v2}` 和
`cuGraphExecUpdate{,_v2}` 已进入重新扫描/计划替换。`HOOK_UVA_ENCRYPT=1` 时只要发现
mapped/Managed/HOST-VMM direct pointer，就在 instantiate/update 生效前返回 801；当前没有
透明 Graph-UVA shadow，因此这里的“覆盖”是 observe-or-reject，不是透明加密。

真实框架从 CUDA Runtime 进入 Driver Graph API 时可能已有外层 `g_in_hook=1`。现已使用独立
Graph TLS recursion guard 并保存/恢复外层状态；否则 direct Driver probe 会通过，而
vLLM/SGLang 的 Runtime-originated Graph 会静默跳过生命周期扫描。

## 5. 已完成的 Graph memcpy 保护

- Graph instantiate 时遍历 memcpy node。
- 支持的一维 linear root HtoD/leaf DtoH 转成 private device staging 上的 DtoD node。
- 每次 replay 重新读取 host 数据并生成 fresh nonce；不复用 capture 时的密文/nonce。
- HtoD 认证成功后才提交 Graph；DtoH 认证成功后才写应用 host buffer。
- 支持 `cuGraphExecMemcpyNodeSetParams` 的受约束更新。
- 不支持但可能跨 PCIe 的形态 fail-closed；不明文 fallback。
- protected exec 并发重叠 launch 当前返回 `CUDA_ERROR_NOT_READY`。

详细支持/拒绝形状、probe 和真实模型结果见
`graph-memcpy-protection-20260818.md`。

## 6. 真实模型已有证据

R1-Distill-Qwen-7B-AWQ Graph 回归：

```text
vLLM 0.26:
  Graph instantiate = 119
  Graph launch      = 797
  Graph PCIe memcpy node = 0

SGLang 0.5.16:
  Graph instantiate = 3
  Graph launch      = 793
  Graph PCIe memcpy node = 0
```

两组均完成 15 次顺序请求、长 prompt 和 4 并发。新 Graph-UVA 回归的 worker 统计：

```text
vLLM:  Graph kernel nodes=2891, pointer candidates=8729, unscannable=0
SGLang: Graph kernel nodes=1468, pointer candidates=2451, unscannable=0
两者 mapped=0, managed=0, host_vmm=0, reservation=0
```

因此可以把结论收紧为：这个 R1-Distill-Qwen-7B-AWQ workload 的 Graph 内没有三类直接 UVA
参数；约 5.19 GiB HtoD 发生在 Graph 外并由普通 copy 保护。此前 vLLM 普通 launch scanner
的 156 个 mapped pinned 参数命中仍不等于 Graph node 命中。

此前 vLLM 普通 launch scanner 的 156 个 mapped pinned 参数命中不等于 Graph node 命中。

## 7. 下一阶段实施顺序

1. **已完成：只读观测**：instantiate 递归扫描、参数布局 cache、registry/attribute fallback。
2. **已完成主体：provenance**：graph/exec/node/kernel/arg/pointer/allocation/offset/backing/首次
   replay backtrace 已记录；module hash 当前为 `unknown`，creator backtrace 仍取 allocation
   registry 既有字段，后续需要把二者做成强校验身份。
3. **已完成：更新生命周期**：node-set、exec-set、exec-update 重新扫描并替换观察计划。
4. **已完成：先 fail-closed**：保护模式下未支持的 Graph direct UVA 返回 801，无明文回退。
5. **已完成 mapped pinned Graph-native shadow**：每次 replay 的 fresh nonce、CPU AES-GCM、
   ciphertext HtoD、GPU verify/decrypt、克隆应用 Graph(`T+offset`)、GPU encrypt、ciphertext
   DtoH 和认证提交均在新顶层 Graph 内。UNKNOWN 按 RW 全量认证写回。
6. **HOST VMM 仍待创建期虚拟化**：其 CUDA VA 不可由 CPU 解引用；用 DtoH 建 shadow 会先
   泄漏明文 PCIe。本轮与 Managed、child direct-UVA、混合 Graph 一样保持 801 fail-closed。
7. **已验证**：3 replay 最新 host 数据、输入/输出 tag mismatch=999 且目标不变、重叠
   launch=600、node-set 后 instantiate 成功、exec-set/exec-update 引入 UVA=801。
8. **Managed 后置**：先观测/拒绝；CPU/GPU ownership、residency、migration、dirty 和
   write-back 语义定义清楚后再透明转换。
9. **2026-08-19 已完成**：多个 allocation/offset、multi-stream、in-flight stream destroy、
   custom-context destroy/recreate，以及 2--4 个 native exec/shadow slot。
10. **仍需验证/实现**：child Graph direct-UVA、primary-context reset/release、多 GPU、真实异步
    Driver error quarantine/recovery、Graph-native 性能，以及 HOST VMM creation-time virtualization。

### Protected Graph 并发边界

同一 Graph-native protected logical exec 当前预建 2--4 套独立
`CUgraphExec/T/cipher/nonce/tag/status/write-back`，默认 4；前 N 个重叠 launch 分配不同 slot，
第 N+1 个返回 600。普通无 protected plan 的纯 GPU Graph 不受此限制。slot 隔离不消除应用
对同一 mapped allocation 的并发写竞争。UNKNOWN 仍按 RW；不能因观察上“像只读”就放宽。

认证结果已经在 stream/event/context 的 synchronize/query 边界传播；CPU pre-encrypt 失败由
`host_pre_ok` 参与 conditional gate，应用 clone 不执行。crypto CUDA handle 已按 context 隔离，
custom context 销毁并复用同一数值 handle 的两周期 probe 通过。

最新构建 SHA-256：`7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a`。
Llama-3.1-8B-AWQ 的 vLLM/SGLang Graph 回归均完成 15 顺序、长 prompt、4 并发；显式
`HOOK_UVA_LAUNCH_SCAN=1` 时分别扫描 2215/2030 个 Graph kernel node、11253/3826 个
8-byte pointer candidate，三类 direct-UVA 命中仍均为 0。结果目录：
`graph-native-scan2-regression-20260818`。

## 8. 当前构建与 Git 状态

当前开发构建：

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/
  build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
SHA-256:
  7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a
```

Git 分支仍为 `cuda13-uva-native-async-20260818`。本轮五项修改、三个新 probe 和专题文档已
整理为一个提交并推送；具体提交号以远端工作树中的 `git log -1 --oneline` 为准，工作树应
保持 clean。主要内容包括：

```text
hook_main/hook_kernels_driver_host.cpp
hook_main/hook_graph_native.h
hook_copy/hook_copy.c
hook_copy/hook_graph_copy.[ch]
hook_cubin/hook_cubin_launch.c
tools/graph_uva_{advanced,boundary,context_cycle}_probe.c
graph-uva-async-context-multiexec-20260819.md
```

## 9. 2026-08-19 API 吞吐实验

完成 no-hook、Hook-loaded/protection-off、protected 三档对照；4 KiB/1 MiB/16 MiB/64 MiB，
三轮 median。64 MiB protected 吞吐：HtoD 3.782、DtoH 2.707 GiB/s；HtoD async batch4
4.719 GiB/s；Graph memcpy HtoD/DtoH 3.732/2.556 GiB/s；Graph direct mapped-UVA RW
1.598 GiB/s；普通 launch mapped-UVA RW 1.356 GiB/s。大块 protection-off 与 no-hook 基本
一致。完整方法和全部结果见 `api-throughput-20260819.md`，原始 CSV 位于开发树同级
`../api-throughput-20260819/`。

实验发现两个待修复的正确性问题：

1. `HOOK_PASSTHROUGH=1` 与 `HOOK_UVA_ENCRYPT=1` 的优先级不一致：allocation 仍 shadow，但
   Graph lifecycle 被跳过；
2. 普通 launch mapped-UVA 参数替换会原地修改应用 `kernelParams[i]`，post-launch 未恢复；复用
   同一参数存储时后续 launch 可能绕过 registry 命中并继续使用旧 temp pointer。

第二项是当前最高优先级，必须先恢复参数并增加连续复用回归，再继续做普通 mapped-UVA 性能
优化。2D/3D 当前按 row/slice 生成独立 AEAD，小记录 slowdown 可达 454--586x，也应做连续
layout coalescing。

## 10. 2026-08-19 copy 优化与参数恢复

普通 mapped-UVA launch 参数替换现已记录 `slot + original`，真实 launch 返回后先恢复应用
参数，再做 write-back。专用 probe 复用同一参数存储连续 50 次，得到
`PARAM_RESTORE verified=1 iterations=50 alias_stable=1`。

copy 热路径已完成：

- 连续 2D/3D row/slice 合并为一个 AEAD transaction，非连续 pitch 保持逐 row fallback；
- CPU AES-GCM 使用 per-thread `EVP_CIPHER_CTX`，线程退出析构；
- DtoH `host_commit` 拆为 copy/scrub；成功时私有 staging 延迟到 trim/context/process
  teardown 前整块清零，失败仍立即清零；
- 同步 HtoD 实现可选 two-slot、8 MiB/chunk pipeline；16/64 MiB 阈值可配置。

64 MiB 三轮 median：HtoD 3.782→4.808 GiB/s（+27.1%，pipeline 开）；DtoH
2.710→3.230 GiB/s（+19.2%）；所有 case `verified=1`。连续 2D/3D 已实际命中单一 64 MiB
transaction。pipeline tag mismatch 返回 999，auth failure=1，plaintext fallback=0。

pipeline 目前默认关闭，需 `HOOK_HTOD_PIPELINE=1` 显式启用。当前 AEAD 尚未以 AAD 绑定
copy ID、chunk offset/length、destination，不能把实验性吞吐优化误称为已覆盖块重排/replay。
下一安全任务是 metadata AAD/anti-replay，完成后再决定是否默认开启。

真实 vLLM 0.26 + Llama-2-7b 8 prompt 回归通过：678 HtoD/12.55 GiB，native async
submitted=completed=764，crypto failure/fallback/poison/quarantine=0。该负载是 Async copy，
同步 pipeline 命中 0，验证的是公共 EVP/pool/scrub 修改没有破坏推理。

权威开发树当前构建 SHA-256 为
`ce612860def380db662b6c1de2df8a335ab09a9ffc0cd1474e317b9b0097eb06`；Git 工作树因嵌入
cubin 构建批次不同，artifact SHA 为
`96c41f300e51956dc285e546c40c9de04d4793ea5c74d5af7eab2bce0f931786`。两边均完成 clean
build，C/C++ 源码一致；nvcc 生成的嵌入 cubin 批次不同，因此 ELF SHA 不同。
详细数据见 `api-throughput-20260819.md` 第 8 节。

## 11. 冻结事项

CUDA 13 原生停滞问题暂时冻结。当前结论是 Hook 自身 nvcc host stub/fatbin 注册链与应用
共用 `libcudart.so.13` 注册状态发生冲突。noreg 使用嵌入 cubin + Driver API 规避该链。

不要继续追这个问题，也不要把它与 UVA/Graph PCIe 修改混在一起。当前实验统一使用 noreg
开发构建。`CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` 是当前回归配置；不要把它与 production
auto 配置的完整性覆盖和性能直接等同。

## 12. GitHub README 与性能图

项目首页已重构为标准 `README.md`：先给出项目定位、保护模型、三档性能结果、快速构建、
覆盖矩阵和已知限制，再导航到专题文档。原 542 行详细说明保留为
`docs/implementation-reference.md`，不再承担 GitHub 首页职责。

新增 `tools/plot_api_throughput.py`，从
`results/api-throughput-20260819-summary.csv` 确定性生成 64 MiB 三档对比图；图中覆盖线性/
通用 copy、2D/3D、Graph memcpy 和 direct mapped-UVA，共 23 类路径。SVG 用于 README 无损
展示，PNG 用于外部文档。图表只做数据呈现，没有修改生产 Hook 或构建 SHA。

根据后续审阅，README 主图已改为同时表达 payload size 与 stage 构成：上半部分比较
4 KiB/1 MiB/16 MiB/64 MiB 的 no-hook、protection-off、protected HtoD/DtoH 吞吐；下半部分
使用 100% stacked bar 展示 HtoD/DtoH 各阶段占比变化，并在柱顶给出 instrumented stage
sum。新增 `results/api-stage-timing-20260819.csv` 保存 51--52 样本/大小的实测 stage 数据，
`api-throughput-64mib.svg` 保留为 23 类 API 的次级横向图。stage profile 与端到端吞吐是
两个独立 run，不能用 stage sum 替代 API latency。

## 13. 本文件维护规则

任何代理完成以下任一事项后，必须在结束当前任务前更新本文件：

- 修改 PCIe/copy/UVA/Managed/VMM/Graph/cubin/CUKEX 的实现或安全语义；
- 产生新的构建、SHA-256、commit、branch 或未提交修改；
- 完成新的 probe、vLLM/SGLang/模型/性能实验；
- 发现既有结论错误、覆盖面扩大或出现新缺口；
- 改变下一阶段优先级、权威源码路径或文档入口。

更新时至少维护：顶部时间、当前覆盖矩阵、最近证据、下一步、构建 SHA、Git 状态和冻结
事项。详细数据仍写入对应专题文档，本文件只保留可转接的最新摘要与准确导航。

仅回答概念问题、且没有改变代码/实验/结论时，不需要制造无意义的时间戳更新。

新对话的推荐第一句：

```text
请 SSH 连接 guanghui@10.16.29.50，完整阅读
/home/guanghui/LLM_test/CURRENT-HANDOFF.md，严格按其中顺序继续只读阅读；
先汇报你理解的当前状态和下一步，在我授权前不要修改、commit 或 push。
```
