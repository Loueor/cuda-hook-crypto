# CUDA Graph memcpy PCIe 保护与回归（2026-08-18）

## 结论

CUDA 13 noreg 开发版现在会在 Graph instantiate 时遍历 memcpy node。可安全保持语义的
一维 linear root HtoD 和 leaf DtoH 会改写为 private device staging 上的 DtoD node，
并在每次 host `cuGraphLaunch` 前后提交现有 authenticated async-copy transaction。
无法安全变换的 PCIe Graph 形态明确 fail-closed，不会明文透传。

这解决了两个旧缺口：Graph replay 不再绕过普通 copy wrapper；stream capture 不再把
capture 时生成的一份 ciphertext/nonce 固定到所有 replay。当前同一开发版还加入 Graph
kernel UVA 参数扫描和 provenance：观察模式记录 mapped/Managed/HOST-VMM direct pointer，
保护模式在透明 shadow 尚未实现时 fail-closed。

## 安全语义

- HtoD：每次 replay 读取当次 host 数据、生成新 nonce、传输密文并在 GPU 认证解密。
  Hook 在认证成功前不提交 Graph，因此 tag mismatch 不会让 Graph 消费 ciphertext。
- DtoH：Graph 只把明文复制到私有 device staging；随后 GPU 加密、密文过 PCIe、CPU
  认证。认证成功才写应用 host buffer。
- 参数更新：`cuGraphExecMemcpyNodeSetParams` 只能保持原方向和支持形状；增大时扩展
  staging，更新失败回滚。
- 生命周期：protected exec 持有 staging；destroy 时若仍在 flight，先确认 launch stream
  完成再释放。一个 exec 的重叠 launch 当前返回 `CUDA_ERROR_NOT_READY`。

## 当前功能边界

“覆盖”在这里指 protect-or-reject，不表示所有 Graph memcpy 形状都透明运行。当前透明
支持 root HtoD / leaf DtoH 的一维 linear HOST↔DEVICE。下列情况返回
`CUDA_ERROR_NOT_SUPPORTED`：middle HtoD、带下游依赖的 DtoH、host↔array、多维 PCIe、
child graph 内 PCIe copy、device-launch Graph，以及 protected exec 的
`cuGraphExecUpdate`。D2D/H2H 节点保持原样。

## Graph 中全部 PCIe 路径的当前覆盖

Graph memcpy node 与 Graph kernel 直接解引用 host-visible UVA 地址是两条不同路径。
后者不调用 `cuMemcpy*`，也不产生 memcpy node，而是由 kernel 的 load/store 经 PCIe
直接访问 host backing。因此 `Graph PCIe memcpy node=0` 不能用来排除直接指针路径。

| Graph 中的 PCIe 路径 | 当前状态 | 当前能够证明的内容 |
| --- | --- | --- |
| Graph HtoD/DtoH memcpy node | 已保护或 fail-closed | 支持的一维 root HtoD/leaf DtoH 进入认证加密事务；不支持形态明确拒绝 |
| Graph kernel 直接访问 mapped pinned | 已扫描/provenance；保护模式 fail-closed | direct probe 实际执行成功；透明 replay shadow/write-back 尚未实现 |
| Graph kernel 直接访问 HOST-backed VMM | 已扫描/provenance；保护模式 fail-closed | HOST_NUMA VMM direct probe 实际经 kernel 读写成功；透明 replay shadow/write-back 尚未实现 |
| Graph kernel 使用 Managed 指针 | 已扫描/provenance；保护模式 fail-closed | direct probe 成功；是否经 PCIe 取决于当时 residency/migration，不能仅凭 kind 断言 |

当前 Graph lifecycle 在 instantiate 阶段额外使用 `cuGraphKernelNodeGetParams{,_v2}`，复用
UVA 参数布局 cache 和 registry/attribute fallback，建立 Graph kernel argument provenance。
另一方面，
`cuGraphLaunch` 只收到 `CUgraphExec`，Driver 会在内部启动节点，不会逐节点再次经过 Hook 的
`cuLaunchKernel`/`cuLaunchKernelEx` wrapper。由此，普通 launch 的 mapped/Managed/VMM
命中统计不能自动代表 Graph node 内的参数统计。

最新真实 vLLM/SGLang 回归同时扫描了 Graph kernel 参数：vLLM 扫描 2891 个 kernel node、
8729 个 pointer candidate；SGLang 扫描 1468 个 node、2451 个 candidate；均为
`unscannable=0`，mapped/Managed/HOST-VMM 命中均为 0。因此可排除本次 workload 的 Graph
direct-UVA 参数，但不能外推到其他模型/版本。此前 vLLM 的 156 个 mapped 命中来自普通
launch scanner，仍不能归因到 Graph node。

## Graph kernel 直接指针路径实现与剩余方案

阶段 1（扫描/provenance）、阶段 2（保护模式 fail-closed）以及 node/exec set、exec update
生命周期已实现并通过 probe。阶段 3 的透明 shadow 尚未实现，以下保留其安全设计约束。

### 阶段 1：只读观测与完整 provenance

1. 在 `cuGraphInstantiate*` 建立 `CUgraphExec` 保护/观测计划时，遍历 kernel node；对 child
   graph 递归遍历并保存完整 node path。
2. 对每个 kernel node 调用 `cuGraphKernelNodeGetParams`，复用普通 launch scanner 已缓存的
   `cuFuncGetParamInfo`/`cuKernelGetParamInfo` 参数布局，扫描到 Driver 表示参数结束，而不是
   使用固定参数上限作为正常结束条件。
3. 对 8-byte pointer candidate 先查 UVA observation registry，再以
   `cuPointerGetAttribute(s)` 补充分类。只把 `vmm_mapping` 作为有效 VMM storage；仅 reserve、
   尚未 map 的地址单独记为 suspicious reservation，不计为有效命中。
4. 每次命中记录：graph/exec/node、kernel name、module/cubin hash、参数序号、pointer、
   allocation/mapping ID、offset、size、mapped/Managed/VMM kind、VMM backing location、
   creator backtrace ID 和首次 replay backtrace ID。
5. 同步覆盖 `cuGraphKernelNodeSetParams`、`cuGraphExecKernelNodeSetParams` 和
   `cuGraphExecUpdate`。参数或拓扑改变后必须重新分析并原子替换计划，不能继续使用旧结论。
6. `cuGraphLaunch(exec, stream)` 根据 instantiate 时以 exec 为键保存的计划记录 replay；不能
   指望在 launch 时从 `CUgraphExec` 临时恢复所有原始 node 参数。

建议新增独立日志/统计，避免与 Graph memcpy node 混淆：

```text
[UVA-GRAPH-KERNEL-ARG]
exec=... graph=... node=... kernel=... arg=...
ptr=... id=... kind=mapped_pinned|managed|vmm_mapping
offset=... size=... backing=HOST|HOST_NUMA|DEVICE direct_pcie=0|1|unknown
```

`direct_pcie=1` 只用于物理 backing 明确在 HOST/HOST_NUMA 且 GPU 被授予访问权限的
mapped pinned/HOST VMM。Managed 的物理驻留会变化，不能仅凭 pointer kind 永久标成
PCIe；应记录 `unknown/migration-capable`，后续结合 residency/migration 证据判断。

### 阶段 2：保护开启时先做到 fail-closed

在 `HOOK_UVA_ENCRYPT=1` 时，如果 instantiate/update 发现 Graph kernel 直接使用上述
host-visible pointer，而该形态尚不能安全转换，应拒绝 instantiate/update 或 launch，不能
继续让 Graph 通过原始地址明文访问 PCIe。observe-only 模式只记录，不改变应用行为。

这个阶段应先于透明转换落地，因为它能立即关闭“Graph 绕过普通 launch scanner”的静默
明文通道。错误必须进入独立的 graph-UVA reject 统计，不能计为 plaintext fallback。

### 阶段 3：Graph 专用 shadow 参数转换

对 mapped pinned 和确认 host-backed 的 VMM mapping，可建立每个 protected exec 持有的
Graph-UVA plan：

```text
每次 replay 前：
  application host-visible range
    -> CPU AES-GCM（fresh nonce）
    -> ciphertext PCIe HtoD
    -> GPU 认证解密到 private device T

Graph kernel node：
  原 host-visible pointer + offset
    -> 改写为 T + offset

每次 replay 后（参数可能写）：
  T -> GPU AES-GCM -> ciphertext PCIe DtoH
    -> CPU 认证成功后才提交 application-visible range
```

- `T`、host/device staging、event 和参数替换计划必须由 exec 持有，直到所有相关 replay
  completion 已确认；不能在 capture/instantiate 后立即归还普通 pool。
- 每次 replay 都读取当次 host 内容并使用 fresh nonce，不能把 capture 时的 ciphertext/tag
  固定进 Graph。
- 同一 exec 并发 replay 必须拥有隔离的 operation generation/slot，或者像当前 Graph copy
  第一版一样返回 `CUDA_ERROR_NOT_READY`；不能共享正在被另一个 replay 使用的 `T`。
- pointer offset 和同一 allocation 的 alias 必须保持一致；多个参数命中同一 allocation 时
  复用同一个 `T`，而不是生成相互不一致的副本。
- 在没有可信 READ 规则时按 `UNKNOWN=RW`，Graph 完成后保守地认证写回。只有精确匹配
  module/cubin hash + kernel + arg 的策略才能跳过只读参数的 write-back。

Managed 不能简单等同于固定 HOST backing：它可能在 CPU/GPU 间迁移，也允许两侧改变同一
allocation。第一版应只观测并在保护开启时 fail-closed；只有定义清楚 CPU/GPU ownership、
迁移边界和 dirty/write-back 语义后，才复用或扩展普通 Managed shadow 方案。

### 阶段 4：验证矩阵

- 专用 probe：mapped pinned host pointer/device alias、HOST/HOST_NUMA-backed VMM、Managed；
  分别测试只读、写入和内部 offset 参数。
- Graph 建立方式：direct add、stream capture、child graph；每次 replay 修改 host 数据，验证
  读取的是最新内容且 nonce/tag 不复用。
- 更新与生命周期：node set params、exec set params、exec update、exec destroy、同 exec
  并发 replay、多 stream 和异常 completion。
- 负向测试：CPU/GPU tag mismatch、reservation-only pointer、不支持的 VMM location/access、
  参数更新后改变 kind/size；全部要求 fail-closed 且应用目标不接收未认证数据。
- 真实模型：重新运行 vLLM/SGLang eager/Graph，分别报告 Graph memcpy node 与 Graph kernel
  direct-pointer 命中。只有 direct-pointer 统计为 0，才能说该 workload 的 Graph 没有走
  mapped pinned/HOST VMM kernel-direct PCIe 路径。

## Probe 结果

结果目录：`/tmp/graph-copy-final-probes/`。

| Probe | 结果 |
| --- | --- |
| direct AddMemcpyNode 1 MiB | 3 replay + 参数更新全部一致；4 HtoD/4 DtoH protected |
| stream capture 1 MiB | 3 replay 全部一致；3 HtoD/3 DtoH protected |
| HtoD tag mismatch | `cuGraphLaunch=999`，Graph 未提交，应用 dst 未改变 |
| DtoH tag mismatch | launch 成功、sync=999，应用 dst 未改变 |
| middle HtoD | instantiate=801 |
| protected exec update | update=801 |

所有正向 probe 均为 `encrypt/decrypt/auth failed=0`、`plaintext_fallback=0`。

Graph-UVA direct-pointer probe：

| Probe | observe-only | `HOOK_UVA_ENCRYPT=1` |
| --- | --- | --- |
| mapped pinned | kernel 将 host-visible value 从 41 写为 42；记录 `direct_pcie=1` | Graph-native persistent shadow；3 replay 分别得到 42/52/62 |
| Managed | value=42；记录 `direct_pcie=unknown` | instantiate=801 |
| HOST_NUMA-backed VMM | value=42；记录 `kind=vmm_mapping`, `host_visible=1`, `direct_pcie=1` | instantiate=801 |

`cuGraphKernelNodeSetParams`、`cuGraphExecKernelNodeSetParams`、`cuGraphExecUpdate` 三个更新
probe 在 observe-only 模式均重新识别 mapped 参数并得到 value=42。保护模式下，原 Graph
的 node-set 后续会在 instantiate 时建立 native plan；已经实例化的 exec-set/exec-update
因为尚不能原子重建 persistent plan，返回 801。reservation-only 不计为有效 VMM allocation。专用源码为
`tools/graph_uva_direct_probe.c` 和 `tools/graph_uva_update_probe.c`。

### Graph-native mapped pinned 实现（2026-08-18）

实例化时 Hook 克隆应用 Graph，按 allocation ID 合并命中的 mapped pinned 参数，为每个
allocation 持久保存 host ciphertext/nonce/tag、private device shadow `T`、GPU crypto scratch
与认证状态，并将克隆 Graph 中的参数改写为 `T+offset`。实际实例化的是一个新的顶层 Graph：

```text
host pre-node: 读取最新应用 host buffer，fresh nonce，CPU AES-GCM
  -> ciphertext/nonce/tag HtoD nodes
  -> GPU verify + decrypt to T
  -> conditional gate（认证失败时不执行应用 body）
  -> cloned application Graph(T+offset)
  -> GPU AES-GCM encrypt
  -> ciphertext/tag/ready DtoH nodes
  -> host post-node: 认证成功后才提交到应用 host buffer
```

密码学操作和跨 PCIe ciphertext copy 都是 Graph node；不再放在 `cuGraphLaunch` 外部的同步
pre/post transaction 中。persistent 只表示 exec 生命周期内资源地址稳定，不表示复用 nonce
或密文；每次 replay 都重新读取 host 数据并生成新 nonce。同一 protected exec 的重叠 launch
返回 600。输入或输出 tag 注入篡改时，sync 返回 999，应用 buffer 保持原值。

当前透明范围只包含 registry 可证明的、direct-depth mapped pinned / registered allocation。
Managed 仍缺少 migration/ownership 语义。HOST-backed VMM 的 CUDA VA 不能由 CPU 直接解引用；
若用 `cuMemcpyDtoH` 建 shadow 会先产生一次明文 PCIe，因此必须先做 `cuMemCreate/cuMemMap`
创建期虚拟化，本轮继续 801 fail-closed。child Graph direct-UVA、与 protected memcpy node 混合
的 Graph、以及已实例化 exec 的拓扑/参数整体更新也继续 fail-closed。

新增负向/生命周期结果：输入 tag mismatch=999、输出 tag mismatch=999、buffer 未改变；重叠
launch=600；exec-set/exec-update 引入 mapped pointer=801；direct/capture Graph memcpy 旧 probe
仍分别通过 3 replay（direct 还通过参数更新）。

### protected Graph 的重叠 launch：当前设计和优化方向

普通纯 GPU Graph 不会因为本模块而统一禁止重叠。只有建立了 protected copy plan 或
Graph-native mapped shadow plan 的同一个 `CUgraphExec` 才受保护状态机约束。普通 Graph
能否安全并发仍由应用自己的 device buffer 读写关系、stream 依赖和 CUDA Graph 规则决定。

当前 Graph-native plan 为每个 exec 持久保存一套共享资源：private device shadow `T`、
`cipher_in/cipher_out`、nonce/tag、认证状态和 host write-back staging。若同一 exec 的 replay A
尚未完成，replay B 就会覆盖同一套资源，可能形成密文与 tag 错配、`T` 数据竞争、错误结果
写回甚至非法访问。因此当前在第二次 `cuGraphLaunch` 提交前返回
`CUDA_ERROR_NOT_READY(600)`；这是主动 fail-closed，不是等待程序实际崩溃。

即使业务 kernel 实际只读，当前仍按 `UNKNOWN=RW` 处理并拒绝同一 protected exec 重叠，
因为 Hook 尚不能仅凭参数类型证明只读，而且每次 replay 的 CPU 输入也可能不同。只有同时
证明 kernel 对该 allocation 为 READ-only、host 版本在所有 in-flight replay 期间不改变、
Graph 其余输出不存在竞争，才可以安全共享一个 immutable `T`。

通用并发优化不应让多个 replay 共享当前 plan，而应采用 per-replay 独占资源：

```text
logical protected graph
  -> exec copy 0 + shadow/staging slot 0
  -> exec copy 1 + shadow/staging slot 1
  -> exec copy 2 + shadow/staging slot 2
```

每次 launch 从池中取得一个空闲 exec/slot，完成事件确认 GPU/DMA 不再访问后归还。因为已
实例化 Graph node 的 pointer 基本固定，优先方案是预先构造多个 `CUgraphExec` 副本，各自
绑定独立 `T/cipher/nonce/tag/status`；不能只切换 staging slot 而保留指向旧 slot 的 Graph
参数。后续应提供 `grow` 和 `fail` 两种耗尽策略、per-context 所有权、generation 防 ABA、
异常 completion quarantine，以及并发压力和 tag-mixup 负向测试。

可选的 READ-only 快速路径必须依赖可信策略表，身份至少绑定 module hash、kernel name、
参数序号和 allocation kind；身份不匹配或没有静态/源码证据时退回 `UNKNOWN=RW`。该优化
只减少不必要的 output encrypt/DtoH/write-back，不能在 CPU 输入版本发生变化时复用旧 `T`。

## 模型回归

目录：
`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/graph-copy-model-regression-20260818`。

| 引擎 | Workload | Graph 统计 | Graph PCIe memcpy |
| --- | --- | --- | --- |
| vLLM 0.26 | 15 顺序 + 长 prompt + 4 并发 | instantiate=119, launch=797 | 0 |
| SGLang 0.5.16 | 15 顺序 + 长 prompt + 4 并发 | instantiate=3, launch=793 | 0 |

两组均成功，crypto/auth failure、plaintext fallback、context poison 均为 0。当前两个推理
引擎的 Graph 仍只封装 GPU 运算；约 5.19 GiB HtoD 发生在 Graph 外，由普通 copy hook
保护。因此真实模型验证兼容性，Graph memcpy 密码学正确性由专用 probe 验证。

新 Graph-UVA Runtime-path 回归目录：
`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/graph-uva-model-regression-20260818`。
统一 stats 的 worker 快照如下：

| 引擎 | Graph kernel nodes | 8-byte pointer candidates | unscannable | mapped / Managed / HOST-VMM |
| --- | ---: | ---: | ---: | --- |
| vLLM | 2891 | 8729 | 0 | 0 / 0 / 0 |
| SGLang | 1468 | 2451 | 0 | 0 / 0 / 0 |

实现时发现并修复一个真实框架特有缺陷：Runtime-originated Driver Graph 调用进入 wrapper 时
可能已有外层 `g_in_hook=1`，旧逻辑会直接透传。现在使用独立 Graph TLS recursion guard，
并保存/恢复外层 guard。direct Driver probe 无法暴露这个缺陷，必须以真实 Runtime Graph
worker 的非零 `nodes_scanned` 作为覆盖证据。Graph-UVA counters 已加入统一 SIGUSR1 stats，
避免 worker 被框架终止时仅依赖 `atexit` 丢失统计。

## 构建

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/
  build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
SHA-256: df9010f01508619d64f6cec459d7d1f6abd1f4c440d4e5b8bb6ae97bfd30b2a6
```

ELF 检查仍不含 `__cudaRegister*`、`.nvFatBinSegment` 或 `.nv_fatbin`；稳定库未覆盖。
# 2026-08-19 补充：Graph direct-UVA multi-exec

Graph memcpy node 的既有保护语义不变。Graph kernel 直接使用 mapped pinned 的 native shadow
现已从单 exec 扩展为 2--4 个隔离 exec/slot，并补齐 host-pre gate、异步认证错误边界和
per-context crypto resources。详细实现与 probe 见
`graph-uva-async-context-multiexec-20260819.md`。这项扩展不代表 HOST-backed VMM 或 Managed
已经透明保护，也不消除应用并发写同一 allocation 的数据竞争。
