# UVA / Managed / VMM 当前设计与实验结论

状态日期：2026-08-18

本文是 UVA 子系统的当前规范。`UVA-report.md` 是按时间累积的历史实验日志；两者冲突时，以本文和当前开发源码为准。

当前实现位置：

- 稳定目录：`/home/guanghui/LLM_test/cuda-hook-crypto-main/hook_uva`
- 当前开发副本：`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/hook_uva`
- launch 集成：`hook_cubin/hook_cubin_launch.c`

稳定 `.so` 尚未被当前 CUDA 13/UVA 开发构建覆盖。

## 2026-08-18 CUDA Graph kernel UVA 扫描与 fail-closed

当前开发版已把 Graph kernel 参数接入 UVA observation registry，而不再只处理 Graph
memcpy node。`cuGraphInstantiate*` 会递归扫描 kernel/child graph，复用
`cuFuncGetParamInfo`/`cuKernelGetParamInfo` 参数布局 cache；8-byte pointer candidate 依次
查询 allocation registry 和 Driver pointer attributes。只有 `vmm_mapping` 算有效 VMM
storage，reservation-only 单独记录。

命中会记录 graph/exec/node/parent/depth、kernel name、arg index、candidate、allocation ID、
offset/size、kind、host visibility/backing location、direct-PCIe 分类和首次 replay backtrace。
`cuGraphKernelNodeSetParams{,_v2}`、`cuGraphExecKernelNodeSetParams{,_v2}`、
`cuGraphExecUpdate{,_v2}` 会重新分析并替换观察计划。module hash 当前仍为 `unknown`，这是
provenance 下一项，而不是已经完成的强身份校验。

保护语义已分层：`HOOK_UVA_ENCRYPT=1` 对可由 registry 证明的 direct-depth mapped pinned
建立 Graph-native persistent shadow；Managed、HOST-backed VMM、child direct-UVA 和尚未
支持的混合/更新形态返回 801，不让原始地址静默明文运行。细节见本文末尾的
“CUDA Graph-native mapped pinned shadow”。

direct probe 实际执行结果：mapped pinned、Managed、HOST_NUMA VMM 均由 Graph kernel 把
值从 41 改为 42；mapped 与 HOST VMM 记录 `direct_pcie=1`，Managed 因 residency 可变记录
unknown。保护模式下 mapped pinned 已透明执行；Managed 与 HOST VMM 仍为 801。
node-set、exec-set、exec-update 在观察模式均正确更新并执行，保护模式均在生效前返回 801。

真实 Runtime Graph 路径曾因外层 `g_in_hook=1` 直接透传，现改用独立 Graph TLS recursion
guard 并保存/恢复外层状态。最终 R1-Distill-Qwen-7B-AWQ 回归：vLLM 扫描 2891 个 Graph
kernel node/8729 个 pointer candidate，SGLang 扫描 1468/2451；均 `unscannable=0`，
mapped/Managed/HOST-VMM 命中全为 0。两组 15 顺序、长 prompt、4 并发均通过，crypto
failure 与 plaintext fallback 为 0。

当前 noreg 开发构建：

```text
build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
SHA-256: cc01e6f83257e30e33851f4abee9598355430a887e5dc30be60363920f347a0f
```

## 2026-08-18 CUDA Graph memcpy PCIe 保护

CUDA Graph 的 memcpy node 会在 `cuGraphLaunch` 内部执行，普通 `cuMemcpy*`
wrapper 不会在每次 replay 再被调用。当前开发副本新增
`hook_copy/hook_graph_copy.c`，在 Graph instantiate 时遍历 memcpy node，并对可安全
保持依赖语义的一维 linear HOST↔DEVICE 节点建立保护计划：

```text
root HtoD:
  每次 cuGraphLaunch 前 protected HtoD(host → private device staging)
  → HtoD 认证成功后才提交 Graph
  → Graph 内原 HtoD 改为 DtoD(staging → application device dst)

leaf DtoH:
  Graph 内原 DtoH 改为 DtoD(application device src → private staging)
  → Graph 后 protected DtoH(staging → host authentication staging)
  → CPU 认证成功才提交 application dst
```

- stream capture 期间普通 Async copy 只捕获应用原 memcpy；不在 capture 时提前加密，
  避免 replay 复用旧 ciphertext/nonce。实例化扫描统一处理 direct node 和 captured node。
- 每次 replay 重新读取 host 源数据并派生新 nonce；`cuGraphExecMemcpyNodeSetParams`
  会同步更新 host/device endpoint、大小和内部 staging。
- HtoD tag mismatch 在 Graph 提交前返回 CUDA error；DtoH tag mismatch 在同步边界返回
  error，且两种情况下应用 DtoH 目标均保持不变。无明文 fallback。
- 为保证当前实现是 fail-closed coverage，而不是静默绕过：非 root HtoD、非 leaf DtoH、
  host↔array、多维 PCIe copy、child-graph 内 PCIe copy、device-launch Graph、受保护
  exec 的 `cuGraphExecUpdate` 目前返回 `CUDA_ERROR_NOT_SUPPORTED`。同一 protected exec
  未完成时的并发 launch 返回 `CUDA_ERROR_NOT_READY`。
- `[GRAPH COPY]` summary 独立统计 direct add/set、protected exec/launch、HtoD/DtoH 和
  fail-closed reject。普通 Graph kernel/cubin 解密统计仍属于 `[CUBIN]`，两者不混淆。

专用 probe：

- direct `cuGraphAddMemcpyNode`：1 MiB，3 次修改源数据的 replay，以及一次
  `cuGraphExecMemcpyNodeSetParams` 更新，全部逐字节一致；HtoD/DtoH 各 4 次。
- stream capture：1 MiB，3 次修改源数据的 replay 全部一致；HtoD/DtoH 各 3 次。
- HtoD/DtoH tag mismatch：分别在 launch/stream-sync 边界返回 999，应用目标保持哨兵值。
- 依赖语义不能保持的 middle HtoD 和 protected `cuGraphExecUpdate` 均返回 801。

真实 Graph 模式回归（R1-Distill-Qwen-7B-AWQ）：

- vLLM：15 次顺序 + 长 prompt + 4 并发通过；119 次 Graph instantiate、797 次
  Graph launch，Graph PCIe memcpy node 命中 0。
- SGLang：同一 workload 通过；3 次 Graph instantiate、793 次 Graph launch，Graph
  PCIe memcpy node 命中 0。
- 两个引擎约 5.19 GiB HtoD 仍发生在 Graph 外，继续由普通 copy 加密链路保护；因此
  模型回归证明新增逻辑与真实 Graph 共存，但 Graph memcpy 的正向密码学证据来自 probe。

最终 noreg 构建：

```text
build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
SHA-256: cc01e6f83257e30e33851f4abee9598355430a887e5dc30be60363920f347a0f
```

详细报告见 `graph-memcpy-protection-20260818.md`。

### Graph kernel 直接指针的透明保护仍是独立 PCIe 覆盖缺口

Graph memcpy node 与 Graph kernel 直接解引用 host-visible UVA pointer 不是同一条路径。
后者可能完全不调用 `cuMemcpy*`：kernel 参数直接保存 mapped pinned alias 或
HOST-backed VMM VA，replay 时由 GPU load/store 经 PCIe 访问 host backing。Managed
pointer 也可能因 residency/migration 产生 PCIe 数据传播。因此
`Graph PCIe memcpy node=0` 不能排除这些路径。

| Graph 中的 PCIe 路径 | 当前状态 |
| --- | --- |
| Graph HtoD/DtoH memcpy node | 已保护或 fail-closed |
| Graph kernel 直接访问 mapped pinned | 已扫描/provenance；保护模式 fail-closed；透明 shadow 待实现 |
| Graph kernel 直接访问 HOST-backed VMM | 已扫描/provenance；保护模式 fail-closed；透明 shadow 待实现 |
| Graph kernel 使用 Managed 指针 | 已扫描/provenance；保护模式 fail-closed；迁移语义待实现 |

当前 instantiate 已把 `cuGraphKernelNodeGetParams{,_v2}` 参数交给专用 Graph-UVA scanner。
Graph replay 仍不会逐 kernel 重新进入普通 `cuLaunchKernel*` hook，所以普通 launch 和
Graph node 统计必须分开。最新模型回归的 Graph direct-pointer 已实测为 0；vLLM 既有 156
个 mapped pinned 命中仍属于普通 launch，不能直接归入 Graph。

改进顺序如下：

1. 已完成 instantiate 递归扫描、参数布局 cache、registry/attribute fallback 和主要 provenance。
2. 已完成 node-set、exec-set、exec-update 的重新分析/观察计划替换。
3. 已完成 `HOOK_UVA_ENCRYPT=1` 下的 fail-closed，observe-only 不改变应用行为。
4. 下一项是为 mapped pinned/HOST VMM 建立 Graph 专用 shadow plan：每次 replay 前使用 fresh nonce
   加密上传到 private device `T`，把 kernel 参数改成 `T+offset`；按 `UNKNOWN=RW` 在 replay
   后认证写回。exec 持有 staging/operation generation，直到 completion 已确认。
5. Managed 第一版保持观测/拒绝；在 CPU/GPU ownership、迁移和 dirty/write-back 语义明确
   后再做透明转换。
6. 用 direct/capture/child、read/write/offset、set/update、并发、多 stream 和 tag mismatch
   probe 验证，再重跑 vLLM/SGLang Graph，分别报告 memcpy-node 与 direct-pointer 命中。

完整保护流程、日志字段和验证矩阵见 `graph-memcpy-protection-20260818.md` 的
“Graph 中全部 PCIe 路径的当前覆盖”和“Graph kernel 直接指针路径改进方案”。

## 2026-08-17 PCIe fail-closed 加固

本轮只修改 CUDA 13/UVA 开发副本，没有覆盖稳定源码或稳定 `.so`。

当前不可变开发产物：

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/
  libhook_sm_89_cuda13_noreg_failclosed_20260817.so
SHA-256: 3c671e1578665e76073a60a888c2e0ec025360767bc9926198973c49a15df430
```

对应构建清单为同目录的 `build-manifest-failclosed-20260817.txt`。

### Copy 路径已完成

- 一维 base `cuMemcpyHtoD/DtoH` 及 Async 加密路径改为 fail-closed：host/GPU
  staging、CPU/GPU 加密、GPU 解密、stream 同步或认证任一步失败，立即向应用返回
  CUDA error，不再降级为明文 copy。
- DtoH 先把 PCIe 密文写入 Hook 私有 host staging；只有 CPU AES-GCM 认证通过后才
  copy 到应用目标。认证失败时应用目标保持不变。
- 新增独立统计：`encrypt_failed`、`decrypt_failed`、`auth_failed`、
  `plaintext_fallback`、`direction_unknown`，以及 PTDS/PTSZ/2D/3D 观察计数。
- 通用 `cuMemcpy/Async` 的方向属性查询失败时，在加密 fail-closed 模式下返回错误，
  不再把 unknown 当作 other 明文透传。
- pinned ring 改为 per-thread + per-CUDA-context；slot 的 event create/record/sync 都
  检查返回值，线程退出时切换到所属 context 并确认 GPU 完成后才释放；无法证明完成的
  slot 会被隔离而不是冒险释放。
- DtoH 同步和 Async 认证 staging 不再每次 `cuMemHostAlloc/cuMemFreeHost`，统一从
  TLS 持有、按 CUDA context 分组的 pinned pool 获取；按 2 MiB 向上扩容并复用。
  summary 新增 `pinned staging pool: acquires/reuses/grows`。当前 pool 是
  per-thread + per-context，并非多个线程共享的全局 context pool。
- 启动日志新增 `[COPY-PROTECTION-STATUS]`，明确 base 一维 copy 是否满足当前保护前提。
- PTDS/PTSZ 与 `cuMemcpy2D/3D{Async}` 当前只统计调用并透传，尚未加密；日志和 summary
  明确标为 observe-only，不能据此声称 Copy API 全覆盖。

### mapped pinned 已完成

- `cuMemHostAlloc(DEVICEMAP)` 的应用可见 shadow 现在也由真实
  `cuMemHostAlloc` 创建，保留原 flags 和 CUDA pinned 属性；Hook 另外创建一块 mapped
  pinned ciphertext backing。应用通过 Hook 的 `cuMemHostGetDevicePointer` 只会得到
  隐藏 backing 的 GPU alias，不会得到 shadow 自身的 alias。
- shadow/backing/alias/registry 建立失败不再返回未保护的 mapped allocation；
  `cuMemHostRegister` 在保护建立失败时回滚原 registration；flags=0 的惰性
  `GetDevicePointer` 升级失败时返回错误并清空输出 alias。
- launch 前 shadow swap、key、tmp device allocation、DtoD 或 GPU decrypt 任一步失败，
  拒绝 kernel launch，不再让 kernel 使用原始 mapped alias。
- 每个 shadow allocation 增加 launch mutex。不同线程/stream 对同一 allocation 的
  加密、kernel、write-back 现在串行化；free/unregister 先从 registry 摘除，再等待当前
  launch 完成，避免 backing/nonce/tag/shadow 的并发覆盖。
- post-launch cleanup 现在返回 `CUresult`，并由 base/PTSZ 的
  `cuLaunchKernel/cuLaunchKernelEx` 传播。真实 launch 成功后，GPU encrypt、ciphertext
  write-back、stream synchronize、CPU authentication 或 backing re-encrypt 任一步失败，
  launch hook 返回该错误；应用 shadow 不接收未认证内容。
- cleanup 无论是否成功提交应用 kernel，释放 `T` 前都会等待 pre-launch/launch/write-back
  所在 stream。无法确认 completion 时不把 `T` 放回 pool，避免 GPU use-after-free。
- Driver `cuPointerGetAttribute(s)` 查询 shadow 的 `DEVICE_POINTER` 时改写为隐藏 ciphertext
  backing alias。Runtime `cudaHostGetDevicePointer/cudaPointerGetAttributes` 已通过 libcudart
  的 Driver dispatch probe 验证命中同一保护结果；没有新增 Runtime wrapper 或 fatbin 注册链。
- 参数 scanner 不再固定只看前 32 个参数，而是调用 `cuFuncGetParamInfo`，失败时回退
  `cuKernelGetParamInfo`，直到 Driver 表示参数结束。默认防御上限为 256，可用
  `HOOK_UVA_MAX_PARAMS=1..4096` 调整；上限处仍存在参数时，加密模式 fail-closed。
- 新增 `HOOK_UVA_ACCESS_POLICY=off|audit|enforce` 骨架，默认 `off`。当前没有加载任何
  可信规则，所以三种模式下 `UNKNOWN` 都按 RW 全量写回；`audit` 只记录，`enforce` 只有
  将来精确匹配 module/cubin hash + kernel + arg 的 READ 规则时才允许跳过 write-back。

### 当前仍保留的边界

- HtoDAsync 为了能在 API 返回时报告 decrypt/tag 错误，当前也会等待 stream；
  DtoHAsync 原本就需要等待后在 CPU 认证。完整非阻塞化需要 pending-operation registry，
  并联动拦截 stream/event synchronize/query，尚未实现。
- scanner 只替换直接 kernel 参数中的 alias。descriptor、device struct 二级指针、
  设备侧持久化指针、Graph 内嵌参数、IPC/外部接口不是完整覆盖。
- 当前不知道任意 kernel 参数是只读还是可写，所以仍保守地全量加密写回并同步。
  后续必须通过 kernel 元数据/人工策略或 CUPTI/SASS 访存分析建立可信 read/write range，
  才能安全跳过只读写回。
- DtoH pool 已消除每次认证 copy 的 host pinned allocate/free，但 HtoD/DtoH Async 仍同步化；
  pending-operation registry、真正的 completion worker/callback 尚未实现。
- interval index 与 HtoD 分块流水线尚未实现。先分别测 scanner/range lookup CPU 开销，
  以及 CPU encrypt、PCIe copy、GPU decrypt 的时间和重叠空洞；没有瓶颈证据前不增加复杂度。

### 本轮回归证据

- `pinned_shadow_probe`：`flags=0x2`、`memory_type=HOST(1)`，应用 host pointer 与返回的
  device alias 不同，分配/alias/free registry 全部闭合。
- `copy_observe_probe`：PTDS=1、2D=1、3D=1，仍为 observe-only；
  `plaintext_fallback=0`。
- `pointer_alias_probe`：Driver 单属性与批量属性查询均等于隐藏 backing alias，
  `alias_rewrites=2`；Runtime probe 的 `cudaHostGetDevicePointer` 与
  `cudaPointerGetAttributes.devicePointer` 同样相等，`alias_rewrites=1`。
- `param40_probe`：`many_params` 的第 40 个参数（arg=39）成功命中 pinned mapping；将
  `HOOK_UVA_MAX_PARAMS=32` 故意压低时明确记录 cap exceeded。
- `off/audit/enforce` 配置解析通过；当前规则数为 0，`writeback_skipped=0`。
- CUDA 13 `sm_89` noreg 构建通过；ELF 动态符号中没有 `__cudaRegister*`。
- DtoH pool 的编译、生命周期和统计路径已验证；完整加密 DtoH 正向运行仍受已冻结的
  CUDA 13/CUKEX 初始化边界影响，因此本轮不把它写成端到端密码学回归通过。

## 1. 术语和覆盖范围

本文关注三类可能绕过普通 `cuMemcpy` 观测的路径：

1. mapped pinned host memory
   - `cuMemHostAlloc` 或 `cuMemHostRegister` 得到 host pinned 区间。
   - `cuMemHostGetDevicePointer` 建立 device alias 后，kernel 可 zero-copy 直接访问 host memory。
   - 普通 pinned 仅作为 async copy 源/目标时，仍由 `hook_copy` 保护，不算 zero-copy 命中。
2. Managed / Unified Memory
   - `cuMemAllocManaged` 返回统一虚拟地址，driver 可按需迁页或 prefetch。
   - 数据移动不一定经过显式 copy API。
3. CUDA VMM
   - `cuMemCreate` 创建物理 allocation handle，`cuMemAddressReserve/Map/SetAccess` 建立 VA 映射。
   - VMM 可以是 DEVICE、HOST 或 HOST NUMA；不能把所有 VMM 都当成 host 数据路径。

## 2. 当前架构

### 2.1 独立 allocation/mapping 区间表

`hook_uva_observe.c` 的 registry 默认开启，并且独立于 `HOOK_UVA_ENCRYPT`。记录：

- allocation ID、kind、base、size、flags；
- pinned host base 与 device alias；
- Managed 区间；
- VMM reservation、handle、mapping 和 access 生命周期；
- `CUmemAllocationProp` 中的 allocation type、location type/id、requested handle types；
- allocation free、unmap、address free、release。

普通 `flags=0` pinned 在之后调用 `cuMemHostGetDevicePointer` 时会被标记为 mapped。只检查 `CU_MEMHOSTALLOC_DEVICEMAP` 会漏掉 vLLM 0.26 的真实路径。

### 2.2 API caller 追溯

设置：

```bash
HOOK_UVA_BACKTRACE=1
HOOK_UVA_BACKTRACE_MAX=8
```

每类 UVA API 的前 N 次调用会用 `backtrace()` 输出 native stack。它用于回答“谁分配/注册/映射了内存”，不记录 Python 源码栈。

当前限制：stack 只即时写日志，没有按 allocation ID 持久化；没有自动符号化被 strip 的私有地址。

### 2.3 kernel 参数关联

launch scanner：

- CUDA 13 优先回退到 `cuKernelGetParamInfo`；旧接口为 `cuFuncGetParamInfo`。
- 扫描到 Driver 返回参数结束；默认安全上限 256。只把参数大小为 8 字节的值作为候选指针。
- 候选值先查询 allocation 区间表，支持 allocation 内部 offset 和 device alias。
- 未命中表时回退到 `cuPointerGetAttribute` 判断 Managed、HOST、UNIFIED。

命中记录格式：

```text
[UVA-LAUNCH-MAP] function=<CUfunction> arg=<index> ptr=<candidate>
                 id=<allocation_id> kind=<kind> offset=<offset>
                 size=<allocation_size> mapped=<0|1>
                 location_type=<type> location_id=<id>
```

这回答“哪个 kernel handle 的第几个参数使用了哪块 allocation”。当前尚未把 function handle 固化为 kernel 名字，也没有记录 launch caller backtrace。

### 2.4 可选数据采样

只有显式设置 `HOOK_UVA_DUMP_DIR` 才写文件。支持：

- mapped pinned；
- Managed；
- host-visible VMM，通过 Driver copy snapshot；
- `cuMemHostRegister(MAPPED)`。

普通 pinned copy 和 DEVICE VMM 不 dump。文件权限为 `0600`，元数据写入 `manifest.jsonl`。可用 `HOOK_UVA_DUMP_MAX_BYTES`、`HOOK_UVA_DUMP_MAX_FILES` 和 `HOOK_UVA_DUMP_ONCE` 限制数据量。

### 2.5 保护路径

保护默认关闭，由 `HOOK_UVA_ENCRYPT=1` 开启：

```text
应用可见 A（host shadow 明文）
        ↓ CPU 加密
隐藏 backing R（密文；Managed 或 mapped pinned）
        ↓ DtoD + GPU 解密
临时 device buffer T（kernel 执行期明文）
        ↓ kernel
GPU 加密写回 R
        ↓ stream 同步后 CPU 验证解密
更新 A，再把 R 恢复为密文
```

当前覆盖：

- Managed shadow；
- `cuMemHostAlloc(MAPPED)`；
- `cuMemHostRegister(MAPPED)`；
- `flags=0` pinned 在 GetDevicePointer 时惰性升级；
- 同一 allocation 的多个 kernel 参数别名复用；
- allocation 内部 offset；
- GPU write-back；
- power-of-two 临时 device buffer pool。

`HOOK_UVA_PAGE_TRACK=1` 只对 Hook 自己通过 page-isolated `mmap` 创建的 shadow 使用 `mprotect` dirty tracking。它用于避免 shadow 未改动时重复加密，不会直接保护外部 torch/malloc pinned 区间。

### 2.6 STRICT 路径

- `HOOK_UVA_STRICT=1`：同时拒绝 GetDevicePointer 和 Managed allocation。
- `HOOK_UVA_STRICT_GETDEVPTR=1`：只拒绝 zero-copy alias。
- `HOOK_UVA_STRICT_MANAGED=1`：只拒绝 Managed allocation。
- `HOOK_UVA_LAUNCH_STRICT=1`：kernel 参数命中相关 UVA 路径时拒绝 launch。

STRICT 是拒绝使用；shadow 是允许应用继续运行并在边界加密。二者不应同时作为同一路径的默认策略。

## 3. 当前真实引擎结果

### 3.1 vLLM 0.26.0 / CUDA 13

observe eager：

- `cuMemHostAlloc`：880 次，9,583,660 B；
- `cuMemHostGetDevicePointer`：101 次；
- 扫描 6000 次 launch；
- 85 次 launch 命中 mapped allocation；
- 156 个 mapped kernel 参数命中；
- Managed 和 VMM 命中为 0。

来源链：

```text
PyTorch empty/caching host allocator
  → cudaHostAlloc / cuMemHostAlloc(flags=0)
  → vLLM get_cuda_view_from_cpu_tensor(torch::stable::Tensor&)
  → cudaHostGetDevicePointer / cuMemHostGetDevicePointer
  → kernel 参数命中 mapped allocation
```

这证明 allocation-time 只看 `DEVICEMAP` 不足，必须保留 GetDevicePointer 的 alias/link 观测和惰性保护升级。

### 3.2 SGLang 0.5.16 / CUDA 13

observe eager：

- `cuMemHostAlloc`：10 次，33,620,084 B；
- 扫描 9603 次 launch；
- mapped、Managed、VMM kernel 参数命中均为 0。

这些 pinned allocation 当前只是普通 pinned/copy 路径，不应被误报成 zero-copy。

## 4. 主动 probe 结果

- mapped pinned：allocation、device alias、kernel arg 关联和 4096 B pre-launch dump 通过。
- Managed：allocation、kernel arg 关联和 4096 B pre-launch dump 通过。
- DEVICE VMM：`location_type=1`、`host_visible=0`，生命周期和 kernel arg 关联通过，不 dump。
- HOST VMM：`location_type=2`、`host_visible=1`，Driver snapshot 和 4096 B dump 通过。
- `cuMemHostRegister(MAPPED)`：allocation、alias、kernel arg 关联和 dump 通过。
- write-back：Managed、显式 mapped、lazy mapped、HostRegister 路径通过。
- page tracking：`write_faults=1`、`clean_backing_reuses=1`、`writeback_ok=6`、`writeback_failed=0`。

probe 数据只能证明机制；因为真实 vLLM/SGLang 尚未使用 Managed/VMM，不能把 probe caller 归因到框架。

## 5. 当前 provenance 能力和缺口

| 问题 | 当前状态 |
| --- | --- |
| 谁调用 allocation/mapping API | 已在 JSONL 中持久化 `creator_backtrace_id`；回溯表同时保存 raw frame 和 native symbol |
| 指针属于哪类 allocation | allocation registry 可回答 |
| flags=0 pinned 后来是否 mapped | GetDevicePointer alias link 可回答 |
| 哪个 launch 的哪个参数使用它 | `launch_use` 保存 allocation ID、offset、function handle、kernel 名、参数序号和 stream |
| VMM 是 HOST 还是 DEVICE | `CUmemAllocationProp.location` 可回答 |
| kernel 的符号名 | 已优先用 `cuFuncGetName`，回退 `cuKernelGetName`；无法解析时才记 unknown |
| launch 是哪条 native/Python 路径触发 | 每个 allocation 第一次命中时保存 `first_launch_backtrace_id`；可到 native caller，尚不能直接还原 Python 对象 |
| 数据由哪个 CPU buffer/哪次写入产生 | 尚未形成 provenance 链 |
| 数据内容 | 仅在显式 dump 模式下采样；普通日志不含明文 |

### 5.1 阶段 1：allocation → mapping → launch provenance（已完成）

阶段 1 是纯观察功能，默认关闭。只有显式设置以下目录时才写 provenance，并自动启用 launch 参数扫描：

```bash
HOOK_UVA_PROVENANCE_DIR=/path/to/private-output
HOOK_UVA_PROVENANCE_BT_MAX=16   # 1..24，默认 16
```

每个进程写一个权限为 `0600` 的 `hook-provenance-pid<PID>.jsonl`。主要事件为：

```text
process_start
backtrace(backtrace_id, raw_frames, symbols)
allocation(allocation_id, kind, base, size, creator_backtrace_id, ...)
alias(allocation_id, host_base, device_alias, ...)
launch_use(allocation_id, kernel_name, function, arg_index,
           candidate, offset, stream, first_use,
           first_launch_backtrace_id)
free / VMM reserve-create-map-unmap-release
```

回溯按内容去重；`creator_backtrace_id` 在 allocation 建立时保存，`first_launch_backtrace_id` 只在该 allocation 第一次被 kernel 参数命中时抓取。日志不保存 buffer 明文，也不计算内容 hash。

vLLM 0.26.0 eager 验证：

- 当前“仅阶段 1”构建的 warmup 记录了 876 个 allocation、101 个 alias 和 66 个 `launch_use`；876/876 allocation 都有 creator backtrace；
- 66 个命中覆盖 51 个 allocation、17 个 function handle、14 个 kernel 名；unknown kernel 为 0；51/51 个首次使用 allocation 都有首次 launch backtrace；
- 已完成请求的参考日志记录 879 个 allocation、101 个 alias、156 个 `launch_use`、65 个实际使用 allocation；同样是 17 个 handle、14 个 kernel 名、unknown 为 0；
- 参考日志目录：`provenance-vllm-final2-20260805`。该目录曾包含后续阶段实验字段；阶段 1 结论只使用 Hook JSONL 的 allocation、alias、backtrace 和 launch_use 字段。

当前仅阶段 1 构建：

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/
  libhook_sm_89_cuda13_noreg.so
SHA-256: 7807212eb8012d9ccc81bbd625404696dd5bccfeb44e6e4ef66f0f485df9b048
```

阶段 1 不等价于完整业务 provenance。它把链条补到“native 创建者 → allocation/alias → 具名 kernel/参数 → 首次 native launch caller”，但还不知道 Python/C++ 业务对象名称、CPU/GPU 写入来源、写入区间和 kernel 读写方向。

后续阶段的观测优先级（当前未启用）：

1. 为 vLLM buffer 增加稳定的业务语义标签，关联 Python/C++ 创建者；
2. 只对 mapped/Managed/HOST VMM 记录写入来源、offset、size 和 keyed hash，不记录普通 copy 明文；
3. 区分 CPU write、GPU write-submit 与同步后可确认的 write-back，并补多 stream/CUDA Graph 实验。

## 6. 数据和复现入口

- 引擎观测：`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe`
- 参数关联：`probe-kernel-param-20260805-002921`
- HOST VMM：`vmm-host-20260805-003034`
- write-back：`writeback-20260805-005637`
- 页面跟踪：`page-track-20260805-012653`、`page-track2-20260805-012957`
- 阶段 1 当前构建 warmup：`provenance-stage1-success-20260805`
- 阶段 1 完整请求参考：`provenance-vllm-final2-20260805`

含 `.bin` 的 dumps 目录可能保存明文测试数据。完整数据目录和清理规则见工作区根目录 `DOCS.md` 与 `delete.md`。
# 2026-08-13：copy 与 ordinary-device provenance

当前 CUDA 13 开发副本已把 copy 端点关联扩展到普通 device allocation。新增观察类型 `UVA_OBS_DEVICE`，只参与 provenance，不进入 mapped/Managed/VMM shadow 或加密策略。

Driver API 覆盖：`cuMemAlloc{,_v2}`、`cuMemAllocAsync`、`cuMemAllocFromPoolAsync`、`cuMemFree{,_v2}`、`cuMemFreeAsync`。同步 free 成功后移除 active allocation；异步 free 记录 `state=free_pending` 和 stream，避免在 API 返回时错误地认为显存已经释放。当前没有在后续 stream completion 时收割 pending 墓碑，因此 summary 中单列 `device_free_pending`。

每个 `device_allocation` 记录 allocation ID、base、size、creation API、stream、`observed_via=driver` 和 creator backtrace。copy 事件记录 API、方向、src/dst registry kind、allocation ID、offset、bytes、stream、返回值和 caller backtrace。registry 未命中时使用 `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_MEMORY_TYPE)` 补充 Driver 分类；普通 pageable host 指针返回 `CUDA_ERROR_INVALID_VALUE` 是正常情况，可结合 HtoD/DtoH API 语义判断所在侧。

`HOOK_UVA_SCAN_DEVICE=1` 可把普通 device kernel 参数写成 `launch_use`；默认关闭，避免普通 tensor 参数产生海量 provenance。copy 关联不依赖该开关。

没有新增 `cudaMalloc*` Runtime 符号拦截。CUDA 13 当前冻结问题与 libcudart host stub/注册状态相关，开发副本只从底层 Driver `cuMemAlloc*` 路径观察 Runtime allocator，避免重新引入 Runtime 双层 hook。provenance 明确标记 `observed_via=driver`；如果未来加入 Runtime 层，必须按 base/size 去重。

Llama-2-7B、vLLM 0.26、`enable_cumem_allocator=True`、8 prompts、`max_num_seqs=4` 回归结果：764 个 copy 事件全部成功；`untracked→VMM` 584 次、13,476,832,476 B，`pinned→VMM` 2 次、16,016 B，合计约 12.55 GiB 写入 VMM；`pinned→device` 92 次、2,172 B；`device→pinned` 86 次、2,400 B。捕获 12 条 `cuMemAlloc_v2` allocation 事件（12 个 ID，241,304,576 B），6 条同步 free；运行结束 active ordinary device 为 6，pending 为 0。原 copy 实验的 `pinned→untracked 92` 与 `untracked→pinned 86` 已被完整解释为普通 device 端点。

实验目录：`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-chat-hf-cumem-deviceprov-20260813-20260813-184213`。日志：`/home/guanghui/LLM_test/vllm-llama2-cumem-deviceprov-20260813.log`。
# 2026-08-14：VMM no-copy 直接指针使用与时间线分析

使用同一版 copy/device provenance Hook 对两种 VMM allocator 做受控实验：Llama-2-7B FP16、vLLM 0.26、8 prompts、`max_num_seqs=4`、eager。A 组启用 vLLM `enable_cumem_allocator=True` 且不启用 expandable segments；B 组启用 PyTorch `PYTORCH_ALLOC_CONF=expandable_segments:True` 且不启用 vLLM CuMemAllocator。

“no-copy VMM mapping”的严格定义是：mapping 被 launch scanner 观察到作为 kernel 参数，但当前 copy provenance 没有观察到以该 allocation 为端点的 `cuMemcpy*`。这不等于没有数据移动；GPU kernel 的 load/store、GPU tensor copy kernel、库内部 kernel 都可直接产生或传播数据。当前 copy 归属仍以端点起始地址 lookup 为主，跨多个 expandable mapping 的 copy 需要后续改成区间相交统计，因此 expandable 组的 no-copy 数量是观察下界/分类结果，不应解释为绝对无 copy。

vLLM CuMemAllocator 组：166 个 VMM mapping，41 个被 kernel 直接命中，132 个观察到 copy；其中 34 个被 kernel 使用但没有观察到 copy，总大小 1,365,245,952 B。组成是 40 MiB × 32、20 MiB × 1、2 MiB × 1。32 个 40 MiB mapping 与 Llama 的 32 层对应：每个先由 `FillFunctor<char>` GPU kernel 初始化一次，随后由 `reshape_and_cache_flash_kernel` 使用 68 次；总计 Fill 32 次、cache kernel 2176 次。这是逐层 KV cache 的强证据，数据由 GPU QKV/GEMM 输出经 kernel load/store 写入 VMM-backed cache，不经过 HtoD copy或 PCIe。

2 MiB no-copy mapping 先由 `FillFunctor<int>` 初始化，随后由 `_bincount_kernel`、`_penalties_kernel` 和 `_post_update_kernel` 使用，推断为 token 计数、penalty 与 sampling 更新状态。20 MiB mapping 被 `CatArrayBatchedCopy_vectorized` 使用；它虽然名称含 copy，但属于 GPU kernel，通过指针 load/store 将多个 GPU tensor 拼接到 VMM output，不是 `cuMemcpy*` copy-engine API。

PyTorch expandable 组：719 个 VMM mapping，49 个被 kernel 命中，228 个观察到 copy；44 个被 kernel 使用但没有观察到 copy，总大小 903,872,512 B，组成 20 MiB × 43、2 MiB × 1。相关 kernel 包括 Fill、RoPE、fused add + RMSNorm、SiLU/act-and-mul、reshape-and-cache、cuBLASLt split-K reduce、SoftMax、gather 和 sampling kernel，说明 expandable VMM 还承载 activation、workspace、KV cache、sampling 状态和临时输出。20 MiB 是 allocator mapping 粒度，不等价于单个逻辑 tensor 大小。

两类数据来源应分开理解：静态模型权重通常是“CPU 文件/tensor → `cuMemcpyHtoDAsync` → DEVICE-backed VMM → embedding/GEMM”；动态推理数据通常是“GPU kernel A 写 VMM → kernel B 读/改 VMM”，例如 `Fill → reshape_and_cache → attention`、`Fill → bincount → penalties → post_update`、`GEMM → RMSNorm → RoPE/SiLU`。

本轮两个真实 vLLM allocator 的 VMM `cuMemCreate` location 均为 DEVICE，因此上述 no-copy 操作发生在 GPU 显存中，不涉及 CPU↔GPU PCIe 传输。但 VMM API 本身支持 `CU_MEM_LOCATION_TYPE_HOST/HOST_NUMA` physical backing：GPU 对这类 mapping 的 kernel load/store 会访问系统内存，在 RTX 4080 SUPER 这种独显系统上通常经过 PCIe，属于 zero-copy/remote host-memory access，即使没有 `cuMemcpy*` API。已有 `vmm_host_probe` 已验证 HOST backing 的 create/map/access/kernel 路径；这与本轮真实 vLLM 的 DEVICE backing 结果必须分开。

当前 provenance 的 `time_ns` 可以合并 allocation/reserve/create/map/access、copy、launch_use、free/unmap/release，形成 CPU submission timeline。异步 copy/launch 的 `time_ns` 只表示 host 提交时间，不表示 GPU start/end。若需要真实 GPU execution timeline，应使用 CUPTI activity 或 CUDA event，并与 Hook allocation ID、kernel 参数、copy provenance 合并；完整时间线还应为所有应用 kernel 记录独立 `kernel_launch` 基础事件，并把 copy 端点升级为 range-overlap。

实验目录：CuMemAllocator 组 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-chat-hf-cumem-deviceprov-20260813-20260813-184213`；expandable 组 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-chat-hf-expandable-timeline-20260814-20260814-013600`。分析脚本 `/tmp/analyze_vmm_timeline.py`，摘要 `/tmp/cumem-vmm-analysis.txt` 与 `/tmp/expand-vmm-analysis.txt`。

# 2026-08-17：launch scanner 与加密 HtoD 性能基准

本轮只使用 CUDA 13 noreg、Driver API 和 primary context，不涉及已经冻结的 nvcc host stub/fatbin 注册冲突。新增诊断开关 `HOOK_COPY_TIMING=1`，汇总同步 base `cuMemcpyHtoD_v2` 的 CUKEX 初始化、host staging、CPU AES-GCM、PCIe copy、GPU decrypt/auth 五段时间；`HOOK_COPY_TIMING_VERBOSE=1` 额外打印逐调用记录。两个开关默认关闭，不改变保护策略。

launch scanner probe 使用 40 个 8-byte 参数，唯一非零 candidate 位于 arg 39，且故意不命中 registry，因此每次 launch 都会执行完整参数元数据扫描和一次最坏情况 range miss。20,000 次 launch 的中位结果：

| active tracked ranges | 每次 submit |
|---:|---:|
| 0 | 4.122 us |
| 100 | 4.413 us |
| 1,000 | 7.152 us（一次 11.145 us 调度离群值） |
| 5,000 | 19.340 us |

无 Hook 原生基线约 0.963 us/launch。由此可分开看出：扫描 40 个参数及 pointer fallback 的固定成本约 3.16 us；线性 registry miss 约再增加 3 ns/range/candidate。几百个 active range 时 interval index 的收益有限；达到约 1,000--5,000 个 range 或每个 kernel 有多个非零 pointer candidate 时，线性 lookup 已值得替换。真正实施前应同时缓存每个 `CUfunction` 的 8-byte 参数序号，否则 interval tree 不能消除参数元数据查询的固定成本。

同步 HtoD matrix 使用 4 KiB、1 MiB、16 MiB 和 64 MiB。原生平均耗时分别为 0.0033、0.0889、1.478 和 6.243 ms；最终 CUDA 13.0 受保护路径分别为 0.1485、约 0.82 ms 稳态（matrix 首个 1 MiB GHASH pool warmup 为 6.41 ms）、7.962 和 37.282 ms。64 MiB 两次调用的平均阶段时间约为：host staging 16.50 ms、CPU AES-GCM 6.67 ms、PCIe 密文 copy 6.75 ms、GPU decrypt/auth 6.15 ms。所有 16 个调用均 `encrypt_failed=decrypt_failed=auth_failed=plaintext_fallback=0`。

首次受保护 copy 的 CUKEX 初始化约 134.05 秒，是一次性成本，不能混入稳态带宽；但它本身是当前部署启动延迟的严重问题。小传输由 GPU auth/decrypt 固定 launch/sync 成本主导，不适合分块。16--64 MiB 的各阶段已足够大，理论上存在流水重叠空间；不过当前 64 MiB 最大单项其实是每次 `malloc + memcpy` 的 host staging/页面成本。因此顺序应是先为同步 HtoD 建立可复用的 per-context pinned staging，再用大传输测试分块 AEAD 流水线。分块必须为每块使用唯一 nonce/tag 并保持 sync API 返回前全部认证完成，不能简单切片复用同一条 GCM record。

probe 还确认一个测试边界：noreg decrypt module 和 key material 当前在 device primary context 中初始化。若独立 Driver probe 使用 `cuCtxCreate` 的非 primary context，后续 decrypt kernel 会因资源属于另一个 context 而返回内部错误；改为 `cuDevicePrimaryCtxRetain` 后通过。PyTorch/vLLM 通常使用 primary context，但 Hook 若声称支持任意 Driver context，仍需把 decrypt resources 改成 per-context 管理。

本轮结论是：应排入 `CUfunction` 参数描述缓存和在高 allocation 场景使用 interval index；HtoD 分块流水线暂不直接实现，先解决可复用 pinned staging 并复测。基准程序为 `/tmp/scanner_bench`、`/tmp/htod_timing_probe` 和 `/tmp/htod_matrix_probe`，最终 CUDA 13 原始输出为 `/tmp/scanner_repeat_*.err`、`/tmp/htod_matrix_cuda13.stdout`、`/tmp/htod_matrix_cuda13.stderr`。

本轮最终开发产物为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_failclosed_timing_cuda13_20260817.so`，SHA-256 为 `164c0fc5404b55ba5f5027208e55b7fd0379914a0970632fb37f3607baa61e09`，大小 2,486,912 B。它由 `/usr/local/cuda-13.0` 构建，ELF 中不存在 `__cudaRegisterFunction`、`__cudaRegisterFatBinary` 或 `__cudaGetKernel`。稳定库没有覆盖。

## 2026-08-17：50 次双向矩阵与 scanner 索引优化

在同一 primary-context 进程中先用 4 KiB HtoD/DtoH 各一次完成 CUKEX 和双向资源预热；约 133.29 秒的 CUKEX 初始化单独统计，完全排除在比较循环外。随后每个大小再做一次 size-specific pool/GHASH warmup，再分别测量 50 次同步 HtoD 和 50 次同步 DtoH。每档最后对整个返回 buffer 做 `memcmp`，四档均通过。

| 大小 | 原生 HtoD | 保护 HtoD | 原生 DtoH | 保护 DtoH |
|---:|---:|---:|---:|---:|
| 4 KiB | 0.003431 ms | 0.138460 ms | 0.004134 ms | 0.157295 ms |
| 1 MiB | 0.079737 ms | 0.809231 ms | 0.110607 ms | 0.671944 ms |
| 16 MiB | 1.165077 ms | 5.257499 ms | 1.616653 ms | 5.814781 ms |
| 64 MiB | 6.011255 ms | 37.807940 ms | 6.535949 ms | 26.223392 ms |

每个方向的 measured loop 恰好是 50 次；Hook bucket 中 4 KiB 的 `n=52` 包含一次 process warmup、一次 size warmup和 50 次 measured，其他档的 `n=51` 包含一次 size warmup和 50 次 measured。64 MiB HtoD bucket 平均阶段为 host staging 15.889 ms、CPU AES-GCM 8.008 ms、PCIe 6.794 ms、GPU decrypt/auth 5.819 ms；DtoH 为 GPU staging 1.023 ms、GPU encrypt/auth 6.181 ms、host pool 0.994 ms、PCIe 2.596 ms、CPU decrypt/auth 7.170 ms、host commit/zero 8.531 ms。所有 410 次受保护 copy 的 `encrypt_failed=decrypt_failed=auth_failed=plaintext_fallback=0`。

同步 DtoH 现在也有 `HOOK_COPY_TIMING=1` 分阶段统计，并在 GPU encrypt 后检查默认 stream synchronize 的具体 CUDA error，再进行密文 DtoH 和 CPU 认证解密。应用目标 buffer 只在认证成功后写入。

launch scanner 完成两项优化：

1. observation registry 维护一个懒重建的排序 interval index。每项保存 exclusive end 和 prefix maximum end，lookup 为二分定位加重叠区间扫描；reservation 与 mapping 可重叠，但普通 lookup 永远优先返回实际 mapping。allocation/alias/map/free/unmap 会标记 dirty，下次 lookup 在 registry lock 内重建；内存分配失败时回退原线性表，保持正确性。
2. 每个 `CUfunction + kernel_name` 缓存参数布局，只保存 size 等于 pointer width 的参数序号。scanner 后续不再逐 launch 调用 40 次 `cuFuncGetParamInfo/cuKernelGetParamInfo`。任何 module/library load 都整体失效缓存，避免 function handle 被新 module 重用；scanner 把序号复制到栈上后释放 cache lock，避免并发 invalidation 产生悬空 entry。

同一个 40 参数、arg 39 candidate、完整 registry miss probe，20,000 launch 三次中位数变为：0/100/1,000/5,000 ranges 分别为 2.601/2.618/2.638/2.664 us/launch；优化前为 4.122/4.413/7.152/19.340 us。5000 ranges 提升约 7.26 倍，且 allocation 数量的线性增长基本消失。cache 统计为一次 miss、20,099 次 hit；interval index 一次 rebuild、40,200 次 lookup、0 fallback。

正确性回归包括：arg 39 mapped 命中；`HOOK_UVA_MAX_PARAMS=32` 明确报告 truncation；pinned allocation 首次 launch 命中、free 后用旧 candidate 再 launch 不命中且 index 重建；重叠 VMM reservation/mapping 返回 `kind=vmm_mapping` 而不是 reservation。CUDA 13 noreg host-stub/fatbin 冻结问题未继续追踪。

本轮最新开发产物为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_interval_cache_matrix50_20260817.so`，大小 2,500,048 B，SHA-256 为 `19cc3583a143be2016fbe529c2f1fb09b8ca553d81394a3484b91819e805884f`。由 `/usr/local/cuda-13.0` 构建，ELF 中没有 nvcc Runtime registration symbols；稳定库未覆盖。

## 2026-08-17：context-owned multi-slot copy staging pool

原实现的 DtoH/HtoDAsync host staging 是“每线程、每 context、固定 4 slot”的 ring；命中忙 slot 时会在 acquire 内同步等待。同步 HtoD 每次 `malloc/free`，DtoH device staging 每次 `cuMemAlloc/cuMemFree`。本轮将它们改为两类 context-owned 动态 multi-slot pool：host pinned ciphertext/auth staging 和 device encryption staging。slot 只在一次 copy operation 期间被借用，不永久绑定线程或 stream；多线程共享同一 `CUcontext` 的 pool。

acquire 在 mutex 内做 best-fit FREE slot 查找、状态切换和 budget 预留，实际 host/device allocation、CPU AES、CUDA copy/kernel 与 stream synchronize 均不持有 pool mutex。每个 slot 记录 capacity、generation、`last_used_sequence`、IN_USE/FREE 和 transient 状态。generation 为后续 deferred completion registry 预留；当前 copy 路径仍在返回前完成同步认证，没有把它宣称为已完成 native-like deferred async。

配置为：

- `HOOK_POOL_EXHAUST_POLICY=grow|fail`，默认 `grow`。`grow` 在 hard budget 内按并发度增加 slot；`fail` 允许冷 context 惰性创建第一个 slot，之后无可复用 slot 时立即 fail-closed，主要用于容量诊断。不提供 bounded-wait 模式。
- `HOOK_POOL_SOFT_BUDGET_MB=512`、`HOOK_POOL_HARD_BUDGET_MB=2048`、`HOOK_POOL_MAX_CACHED_SINGLE_MB=128`。同一组数值分别约束每 context 的 host pool 和 device pool，不把 pinned RAM 与 VRAM 相加成一个资源域。hard budget 是按需分配上限，不是启动预留；超过 128 MiB 的 slot 为 transient，完成后立即释放。

release 后只在 allocated capacity 超过 soft budget 时裁剪 FREE slot，根据 `last_used_sequence` 优先回收最早归还者；没有闲置时间阈值、后台 timer 或定时线程。单 slot 超过 max-cached-single 时作为 transient，归还即释放。hard budget 约束 `allocated + allocation-in-progress reservation`；超限或真实 allocation 失败返回 CUDA OOM，不回退明文。无法证明 stream 已完成的错误路径将 slot 隔离为 IN_USE，宁可有界泄漏也不提前复用/释放可能仍被 GPU 使用的 memory。

四档双向 matrix 使用 `soft=32 MiB`/`hard=256 MiB`/`max_cached_single=32 MiB` 故意触发 64 MiB transient 回收。4 KiB、1 MiB、16 MiB、64 MiB 每档 HtoD/DtoH 各 50 次，410 次全部通过 full-buffer `memcmp`；`encrypt_failed=decrypt_failed=auth_failed=plaintext_fallback=0`。host pool 统计 `acquires=410 reuses=305 grows=105 releases=410 trims=102 exhausted=0`，device pool 为 `acquires=205 reuses=151 grows=54 releases=205 trims=51 exhausted=0`。大量 grow/trim 是压力配置的预期行为，不是默认性能数据。

并发回归在同一 primary context 下使用 4 线程、4 个 non-blocking stream，每线程 20 轮 4 MiB `HtoDAsync -> DtoHAsync`，逐轮 full-buffer 比较，结果 `failures=0`。host/device pool 均增长到 5 slots（含预热 slot），分别复用 157/76 次，无 exhausted/密码学失败/明文回退。

`HOOK_POOL_EXHAUST_POLICY=fail` 的独立回归先用 4 KiB 建立唯一 slot，完成 50 次双向复用并验证正确；第一个 1 MiB HtoD 请求因禁止增长返回 `CUDA_ERROR_OUT_OF_MEMORY (2)`。统计为 host `grows=1 reuses=103 exhausted=1`，`plaintext_fallback=0`。该进程返回码 2 是预期的 fail-closed 测试结果，不是回归崩溃。

尚未完成的边界：真正 native-like async 仍需 pending-operation registry 与 synchronize/query hook；当前 noreg CUKEX key/module 仍只完整支持 primary context，不等于任意 `cuCtxCreate` context 的密码资源管理已完成；pool 暂未拦截 `cuCtxDestroy`/`cuDevicePrimaryCtxRelease` 做精确 context-destroy metadata teardown，host FREE slots 在 Hook process-exit cleanup 释放，device allocation 在 CUDA context/process 销毁时由 Driver 回收。

本轮带版本名的开发产物是 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_context_pool_20260817.so`，大小 2,500,656 B，SHA-256 `1b870e3a70b40ed812c81d257bae1524091f3fb8499d4cf046b2099bac0a8d6d`。它由 CUDA 13.0 noreg 路径构建，ELF 中没有 `__cudaRegisterFunction`、`__cudaRegisterFatBinary` 或 `__cudaGetKernel`。稳定库未覆盖，其 SHA-256 仍为 `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。

## 2026-08-18：context first-error fail-stop 与 vLLM 加密回归

单纯将 sync 失败的 slot 留在 IN_USE 只能防止二次内存破坏，但如果后续 copy 仍允许 pool grow，最终 hard-budget OOM 会掩盖第一个 CUDA 根因。现在每个 `CUcontext` 保存唯一 first-error record：`failure_id`、原始/normalize 后 CUDA error、API、失败阶段、stream、bytes、host slot ID/generation、device slot pointer/generation/capacity、thread ID 和 native backtrace。

GPU encrypt/decrypt launch 失败、stream synchronize 失败、GCM tag mismatch 以及非 OOM 的 device staging/context 错误会原子地把 context 标记为 POISONED；只有第一错误写入 `[COPY-CONTEXT-POISON]` 和 `[COPY-CONTEXT-POISON-BT]`。同一 context 后续受保护 copy 在 CUKEX init、pool acquire 和 CUDA submit 之前执行 `[COPY-FAIL-FAST]`，返回保存的 first CUDA error，不再 grow。pool hard-budget 超限、`cuMemHostAlloc/cuMemAlloc` OOM 仍只拒绝当前请求，不 poison 本身健康的 context。无法证明 GPU/DMA 完成的关联 slot 保持 IN_USE，并独立统计 host/device quarantined 数量。

为可重复验证首错语义，增加默认关闭的测试开关 `HOOK_COPY_TEST_INJECT_AUTH_FAIL_ONCE=1`，只会翻转第一次 HtoD GCM tag 的一个 bit。probe 第一次 HtoD 在 GPU 认证后返回 999，生成 `failure_id=1 stage=gcm_authentication host_slot_id=1 generation=1` 及 backtrace；第二次 HtoD 未提交 GPU 工作就返回同一 999。汇总 `poisoned=1 fail_fast=1 auth_failed=1 plaintext_fallback=0`。无注入的 4 线程/4 stream/20 轮/4 MiB 双向 Async 回归仍为 `failures=0`，`poisoned=fail_fast=quarantined=0`。

真实 vLLM 回归使用 vLLM 0.26.0、Torch 2.11.0+cu130、CUDA 13.0、RTX 4080 SUPER、Llama-2-7B-chat-hf FP16、`enable_cumem_allocator=True`、eager、8 prompts、`max_num_seqs=4`、`max_model_len=512`、每 prompt 生成 16 tokens。显式设置 `HOOK_ENABLE_COPY=1` 和 `HOOK_ENCRYPT_COPY=1`；不复用会强制 `HOOK_ENCRYPT_COPY=0` 的 observe-only wrapper。进程返回 0，`OUTPUT_COUNT=8`，8 条输出全部生成。

vLLM 主进程的 copy 汇总：HtoD 678 次、12.55 GiB encrypted；DtoH 86 次、2.34 KiB encrypted；passthrough=0；PTDS/PTSZ/2D/3D observe-only 命中都为 0。`encrypt_failed=decrypt_failed=auth_failed=plaintext_fallback=0`，`poisoned=fail_fast=quarantined_host=quarantined_device=0`。host pool `acquires=764 reuses=759 grows=5 releases=764 trims=2 exhausted=0 peak=352333824 B/4 slots`；device pool `acquires=86 reuses=85 grows=1 releases=86 trims=0 exhausted=0 peak=4096 B/1 slot`。这与旧实验的 250 MiB 超大 transient、86 MiB/32 MiB 高频 HtoD 尺寸结构一致：250 MiB 不长期缓存，常用 slot 复用。DtoH payload 很小，device staging 只需一个 4 KiB slot。

同一 vLLM 运行记录 166 个 CuMemAllocator VMM reservation/mapping，VMM physical location 为 DEVICE；launch scanner `scanned=12252 hit=208`，Managed 参数仍为 0。这些 DEVICE-backed VMM kernel 直接指针操作不是 PCIe copy 保护对象；12.55 GiB HtoD 显式 copy 则已进入本轮 AES-GCM 保护路径。实验目录为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-context-pool-encrypted-20260818-000416`。

最新开发产物为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_context_failstop_vllm_20260818.so`，大小 2,505,256 B，SHA-256 `7cef87147ab3e9ce5f6169a32455d9401c7e41441160514d1bae83aa0e463b82`。ELF 中没有 nvcc Runtime registration symbols；稳定库未覆盖。

## 2026-08-18：protected-copy provenance 与默认 pool 性能复测

此前成功的受保护 copy 只进入 `[COPY]` 汇总计数和总字节，没有逐调用写入 provenance JSONL，因此 allocation/copy/kernel 时间线会遗漏真正已加密的 HtoD/DtoH。现在 `uva_obs_note_copy_ex` 在以下四条保护路径成功返回前记录原始应用调用：`cuMemcpyHtoD_v2`、`cuMemcpyDtoH_v2`、`cuMemcpyHtoDAsync_v2`、`cuMemcpyDtoHAsync_v2`。copy 事件新增 `protected` 和 `protection_result` 字段；认证成功时分别为 `true` 和 `authenticated`。事件仍使用应用原始 src/dst、bytes、stream 和最终 CUDA result，内部 AES staging copy 因 Hook 重入保护而不重复记录。

独立 1 MiB probe 顺序执行同步 HtoD、同步 DtoH、Async HtoD 和 Async DtoH，并对两个 round trip 做 full-buffer 比较。结果 `verified=1`。JSONL 结构化检查恰好得到 4 条 copy：四个 API 各 1 条，方向 HtoD/DtoH 各 2 条，`protected=true`、`protection_result=authenticated`、`result=0`，没有内部 DtoD 或 staging copy 事件。测试目录为 `/tmp/protected-prov`，程序为 `/tmp/protected_provenance_probe`。provenance/registry 可用 `HOOK_UVA_TRACK=0` 完全关闭；性能测试采用该设置，避免 backtrace、JSONL 和 stderr 观察开销污染结果。

默认 pool 配置（grow、soft 256 MiB、hard 1024 MiB、max cached single 128 MiB）重新执行 4 KiB、1 MiB、16 MiB、64 MiB 双向矩阵，每档每方向 50 次，CUKEX 一次性初始化和每档首次扩容均在 measured loop 外。全部 full-buffer 比较通过，410 次 copy 没有密码学失败、明文回退、context poison、fail-fast、quarantine 或 pool exhausted。

| 大小 | 修改前 HtoD | 默认 pool HtoD | 变化 | 修改前 DtoH | 默认 pool DtoH | 变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 0.138460 ms | 0.138623 ms | -0.12% | 0.157295 ms | 0.136315 ms | +13.34% |
| 1 MiB | 0.809231 ms | 0.844854 ms | -4.40% | 0.671944 ms | 0.670493 ms | +0.22% |
| 16 MiB | 5.257499 ms | 5.495637 ms | -4.53% | 5.814781 ms | 4.898888 ms | +15.75% |
| 64 MiB | 37.807940 ms | 23.853645 ms | +36.91% | 26.223392 ms | 23.338642 ms | +11.00% |

表中正数表示提升，负数表示回退。默认配置下 host pool 为 `acquires=410 reuses=406 grows=4 releases=410 trims=0 peak=84,938,752 B/4 slots`；device pool 为 `acquires=205 reuses=201 grows=4 releases=205 trims=0 peak=84,938,752 B/4 slots`。四个 slot 对应四档预热后保留的 best-fit capacity，不是每次 copy 新分配。

64 MiB HtoD 的 host staging bucket 从修改前约 15.889 ms 降到 4.501 ms，说明移除热路径 `malloc/free` 并复用 pinned buffer 是 36.91% 总体提升的主要来源。DtoH 的 GPU staging 从约 1.023 ms 降到 0.008 ms，四档均未变慢，其中 16 MiB 和 64 MiB 分别提升 15.75% 和 11.00%。但 1 MiB/16 MiB HtoD 单轮结果回退约 4.4%，不能声称 pool 对所有尺寸都有统一收益；这些尺寸的主要剩余成本是 CPU AES、PCIe 和 GPU decrypt/auth，pool metadata 已不是主要瓶颈。64 MiB HtoD/DtoH 当前分别约 2.620/2.678 GiB/s；是否实施分块流水线仍应在更多重复轮次和真实 vLLM size distribution 上单独评估。

本轮开发产物为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_protected_provenance_poolperf_20260818.so`，大小 2,505,360 B，SHA-256 `068e280958fc9af7e0c51cc9b1236f95068bd99e56ec0e10173aae697134b5a8`。由 CUDA 13.0 noreg 路径构建，ELF 中不存在 `__cudaRegisterFunction`、`__cudaRegisterFatBinary` 或 `__cudaGetKernel`。稳定库没有覆盖，SHA-256 仍为 `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。

## 2026-08-18：CUKEX 初始化、阶段差异与当前工程状态

### CUKEX 的 `1×1` 不是两分钟延迟来源

`hook_cuda_init` 包含两个不同层次的工作，不能把它们都理解成一个 `<<<1,1>>>` kernel：

1. `cukex_derive_key` 先加载 main/check cubin，解析并镜像四个代码/常量段，运行完整性 checksum，再进行 2048-bit DH/HMAC/KDF 握手；
2. 密钥派生完成后，`gpu_init_keymat<<<1,1>>>` 才把 16-byte AES key 展开成 round key 和 GHASH material。第二步很小，不是启动瓶颈。

完整性 checksum 的每条轨迹固定执行 100,000 轮生成状态机。auto 模式用 occupancy API 选择大量 GPU 线程以形成高覆盖，同时 CPU reference 还要重演全部线程轨迹，生成与 GPU reduction 对应的独立 checksum。当前约 133--134 秒的一次性延迟来自这条完整原语，代码结构和输出表明 CPU reference 是主要嫌疑，但尚未加入 setup/mirror/GPU-reference/CPU-reference/handshake 的独立墙钟字段，因此在得到分段测量前不把 134 秒全部归因于单一函数。

新增对照只设置 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1`，同一个 1 MiB 双向 sync/async probe 返回 0、full-buffer 比较通过；首次 HtoD 记录的 init 为 196.070 ms，整个进程墙钟 0.41 s。周期效率模型同时报告 `cycle perf=0.0%`（measured 192,118,682 cycles，optimal 18,525，80 SM）。`cycle perf` 是占用率/峰值周期估计，不直接等于安全覆盖率；低覆盖判断来自算法本身只剩一条 100,000 轮内存轨迹。因此 `1×1` 是诊断配置，不能替代 auto/high-occupancy 的多条独立轨迹覆盖。

### 1 MiB 与 16 MiB HtoD 阶段对比

旧/new bucket 都是 `n=51`，包含一次 size warmup 和 50 次 measured copy；外层 API 均值只包含 50 次 measured。因此阶段均值与 API 均值不能逐纳秒相加，下面用于定位趋势而不是宣称严格闭合。

| 1 MiB HtoD 阶段 | 修改前 | 默认 pool | 差值（new-old） |
|---|---:|---:|---:|
| host acquire + plaintext copy | 0.025065 ms | 0.020244 ms | -0.004821 ms |
| CPU AES-GCM encrypt | 0.093037 ms | 0.093320 ms | +0.000283 ms |
| ciphertext HtoD | 0.034781 ms | 0.454505 ms | +0.419724 ms |
| GPU decrypt/auth + sync | 0.715617 ms | 0.280641 ms | -0.434976 ms |
| 四阶段合计 | 0.868500 ms | 0.848710 ms | -0.019790 ms |
| measured API 均值 | 0.809231 ms | 0.844854 ms | +0.035623 ms |

1 MiB 中 PCIe 阶段增加约 0.420 ms、GPU decrypt/auth 减少约 0.435 ms，基本互相抵消；AES 没有变慢。剩余约 0.036 ms 的 API 回退小于现有 bucket/warmup 口径差，单轮结果不能证明 pool 引入了稳定的 4.4% 算法回退，需要同进程多轮、重置统计后再判断。

| 16 MiB HtoD 阶段 | 修改前 | 默认 pool | 差值（new-old） |
|---|---:|---:|---:|
| host acquire + plaintext copy | 0.786201 ms | 0.699382 ms | -0.086819 ms |
| CPU AES-GCM encrypt | 1.639126 ms | 1.629839 ms | -0.009287 ms |
| ciphertext HtoD | 1.358103 ms | 0.769113 ms | -0.588990 ms |
| GPU decrypt/auth + sync | 1.546749 ms | 1.535298 ms | -0.011451 ms |
| 四阶段合计 | 5.330179 ms | 4.633632 ms | -0.696547 ms |
| measured API 均值 | 5.257499 ms | 5.495637 ms | +0.238138 ms |

16 MiB 的四个已统计阶段实际合计快约 0.697 ms。新 API 均值却比四阶段合计多约 0.862 ms，主要对应认证完成后的 `memset(tmp, 0, n)`：复用的 pinned slot 不能像旧 `free(tmp)` 一样直接交回 allocator，归还 pool 前要清除残留 ciphertext。当前 HtoD bucket 没有独立统计 cleanup/release，因此此前把回退笼统归因于 AES/PCIe/GPU 不准确。64 MiB 新路径同样有约 3.965 ms 的 API-minus-four-stage 缺口，量级也符合全量 slot 清零。

下一版性能计时应补 `pool_acquire`、`plaintext_copy`、`slot_zero`、`pool_release` 和 end-to-end total，并允许 size warmup 后重置 bucket；随后在同一已初始化进程内做多轮、轮换尺寸顺序，避免用一次进程和混入 warmup 的 bucket 解释 1--4% 差异。

### 当前已完成与仍需解决

已完成的主干包括：显式 HtoD/DtoH sync/async AES-GCM fail-closed、认证成功后才向应用提交 DtoH、first-error context fail-stop、context-owned multi-slot host/device staging pool、protected-copy JSONL provenance、ordinary device/VMM/mapped/Managed registry、pointer-attribute alias 补充、完整 kernel 参数扫描、`CUfunction` 参数缓存和 interval index，以及真实 vLLM CuMemAllocator 加密回归。

仍不能宣称“所有 PCIe 数据路径完全覆盖”。按优先级保留以下工作：

1. **P0：CUKEX 正式配置启动延迟。** 增加 init 子阶段计时，优化 CPU reference 算法/并行策略，不能用低覆盖 `1×1` 直接替代。
2. **P0：真正 native-like async。** 当前 Async API 在返回前完成认证/同步；需要 pending-operation registry、event completion 和 synchronize/query 错误上报边界。
3. **P0：任意 CUDA context。** 当前密码 module/key 只完整验证 primary context；需要真正 per-context crypto resource manager。
4. **P0：PCIe API 覆盖面。** `_ptds/_ptsz`、2D/3D、部分通用/Runtime copy 目前以观察统计为主；vLLM 本轮命中为 0 不等于其他应用不会使用。
5. **P0：HOST-backed VMM direct access。** HOST VMM kernel load/store 可以绕过 `cuMemcpy*` 经 PCIe 直接访问系统内存；当前有 probe 观测，但尚未进入完整 shadow 加密路径。
6. **P1：mapped pointer graph 透明性。** CUDA Graph、descriptor、二级指针、设备侧持久保存 alias 仍可能绕过直接 kernel 参数替换。
7. **P1：pool/context 生命周期。** 补 `cuCtxDestroy`/primary-context release 的精确回收，以及对 quarantined slot 的 event 复查恢复机制。
8. **P1：性能度量闭环。** 补 cleanup/total 计时和同进程多轮统计；之后再决定 HtoD 分块流水线。当前数据只支持“大块存在流水化空间”，不支持立即实现。
9. **P2：mapped read/write 策略。** kernel 读写白名单只能作为默认关闭的 audit/enforce 优化，未知 kernel 必须保持 RW，不能靠名称猜测跳过 write-back。

### CUDA 13 推荐构建结构

Makefile 新增 `noreg-verify` 和 `noreg-release`。推荐命令是：

```bash
make CUDA_HOME=/usr/local/cuda-13.0 GPU_ARCH=sm_89 noreg-release
```

它保留根目录兼容产物，同时检查 ELF 不含 nvcc Runtime registration symbols，并发布到 `build/sm_89/cuda13-noreg/`，其中包含 `.so`、`SHA256SUMS` 和 `BUILD-INFO.txt`。`make clean` 不删除发布目录；只有显式 `make GPU_ARCH=sm_89 clean-release` 才清理该目录。该结构与稳定库完全分离。

## 2026-08-18：HtoD out-of-place AES 与 copy API 覆盖收口

### 三代实现与性能基线不能混用

本轮重新用完全相同的 probe、硬件、primary context 和 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` 比较三代库。这里的 `1×1` 是按当前实验约定使用的快速测试配置；生产部署仍以 auto 为目标，不能把下面绝对延迟外推为 auto 的正式性能。

三代 HtoD 成功路径分别是：

1. **A：旧版、pool 之前。** 每次 `malloc` pageable staging，`memcpy(app src → staging)`，在 staging 上原地 AES-GCM，加密后 HtoD，再由 GPU 解密认证，最后 `free`。旧版成功路径**没有显式全量清零**；释放时 staging 已经是密文，不是应用明文。
2. **B：中间 pool 版。** 从 context-owned pinned pool 借 slot，先把明文复制进 slot，再原地 AES-GCM，HtoD/GPU 解密认证；成功后对整个 slot 做 `memset(0, n)` 再归还。全量清零是这一版引入的。旧的四阶段 timing bucket 没有包含成功路径 `memset`，因此仅把四个 bucket 相加会低估实际 API 时间。
3. **C：当前 out-of-place 版。** 从 pinned pool 借 slot，OpenSSL AES-GCM 直接读取应用 src、把密文写进 slot；然后 HtoD/GPU 解密认证，成功后直接归还。slot 在成功路径只含认证密文，不再需要“明文 staging copy”和“成功路径全量清零”；密码学/CUDA 失败路径仍清除可安全回收的 slot，并保持 fail-closed。

详细测量方法：probe 使用 Driver primary context；建立一个 64 MiB device allocation，应用 src/dst 为 `posix_memalign` 的 pageable host buffer；先用 4 KiB 双向 copy 完成 CUKEX 预热，该初始化不计入稳态比较；每个 size 再做一次双向 warmup 和 full-buffer 校验，也不计时。随后每个 round 对每个 size 连续执行 50 次同步 HtoD、再执行 50 次同步 DtoH，用 `CLOCK_MONOTONIC_RAW` 包围应用看到的 copy API；每档结束做整个 buffer 的 `memcmp`。共三轮，size 顺序轮换为升序、降序和 `1 MiB/64 MiB/4 KiB/16 MiB`，取三轮均值的中位数。性能轮关闭 provenance、registry、详细日志和 timing；阶段定位另用 timing-on 单轮，不能和外层中位数逐纳秒相加。

三轮中位数如下，单位 ms/call：

| 大小 | A 旧版 HtoD | B pool+原地AES+清零 HtoD | C 当前 out-of-place HtoD | A 旧版 DtoH | B pool DtoH | C 当前 DtoH |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 0.128999 | 0.133447 | 0.127335 | 0.137844 | 0.129663 | 0.128262 |
| 1 MiB | 0.762594 | 0.803315 | 0.800269 | 0.629625 | 0.627472 | 0.629369 |
| 16 MiB | 5.374393 | 5.605830 | 5.246523 | 5.725665 | 5.022256 | 5.080555 |
| 64 MiB | 36.696504 | 24.052356 | 16.552162 | 25.251747 | 23.707479 | 23.555049 |

用 C 对 B 才能隔离本轮 HtoD out-of-place 优化：4 KiB/1 MiB/16 MiB/64 MiB 分别提升约 4.58%/0.38%/6.41%/31.18%。64 MiB 收益最大，是因为同时消除了 64 MiB 明文复制和 64 MiB 成功清零；OpenSSL out-of-place AES 本身在本机并不总比原地 AES 快。用 C 对 A 是“pool + 当前优化”的综合结果：HtoD 为 +1.29%/-4.94%/+2.38%/+54.89%。因此 1 MiB 相对最旧版仍慢约 4.9%，不能宣称所有 size 都提升。

timing-on 单轮进一步显示当前 HtoD 的 1/16/64 MiB 平均 CPU AES 为 0.220/3.180/8.115 ms，PCIe copy 为 0.371/0.782/2.845 ms，GPU decrypt/auth 为 0.273/1.515/5.696 ms。中间 B 版相应 CPU AES 为 0.099/1.690/6.839 ms；out-of-place OpenSSL 在 1 MiB 和 16 MiB 上的额外成本会抵消部分 copy/zero 收益。阶段 bucket、轮次抖动和 API 中位数的样本集合不同，因此这些数只用于定位，不作为严格加和模型。DtoH 路径本轮没有算法变化；C 对 B 的小幅差异属于重复轮次波动。C 对 A 的 DtoH 改善来自此前完成的 host/device pool 与 staging 复用，不应归功于 HtoD out-of-place AES。

原始三轮结果位于 `/tmp/rounds-old.out`、`/tmp/rounds-pool.out` 和 `/tmp/rounds-current.out`；probe 为 `/tmp/roundtrip_matrix50_rounds_probe`。这组结果解释了此前“一会快、一会慢”：早先先拿 A 对 B 评价 pool，后来又讨论 C 对 B 的 out-of-place 改动，且 B 的 timing bucket漏掉了成功清零。现在三条基线已明确分开。

### 新增保护的 copy surface

当前 Driver dispatch 已把下列入口纳入保护，而不是仅做 observe-only 计数：

- 定向 linear copy 的 base、`_ptds`、`_ptsz` 同步/异步 HtoD、DtoH；
- 通用 `cuMemcpy`、`cuMemcpyAsync` 及 `_ptds/_ptsz`，通过 pointer attribute 判断方向后分发到同一保护实现；pageable host pointer 的 attribute 查询失败时，只有对端被可靠识别为 DEVICE/UNIFIED 才把失败端视为普通 host；两端都不明确仍 fail-closed；
- `cuMemcpy2D*`、`cuMemcpy3D*` 的 host↔linear DEVICE/UNIFIED 路径，以 row 为独立 AEAD record 保护，每 row 使用唯一 nonce/tag；DtoD/非 host 路径透传并记录；
- Runtime `cudaMemcpy*`/`cudaMemcpy2D*` 通过 libcudart 向 Driver 查询到的上述 variant 被覆盖。没有额外导出普通 Runtime wrapper，避免扩大已冻结的 CUDA 13 libcudart 注册/重入交互面。

目前 host↔CUDA array 的 2D/3D 方向尚无安全 staging/认证实现，在保护模式明确返回 `CUDA_ERROR_NOT_SUPPORTED (801)`，不会明文透传。row-by-row 2D/3D 目前仍继承同步认证语义，正确性优先，性能尚未优化为整面或分块流水。

最终 Driver surface probe 在 `1×1` 下输出 `verified=1 generic=1 copy2d=1 copy3d=1 array_fail_closed=801`；共保护 HtoD/DtoH 各 46 次、132.21 KiB，direction unknown、crypto failure、plaintext fallback、context poison/quarantine 均为 0。普通 Runtime probe 输出 `verified=1 sync=1 async=1 copy2d=1`，HtoD/DtoH 各 24 次、2.01 MiB。使用 nvcc per-thread default stream 构建的同一 probe 也全部通过，并记录 `ptds=4 ptsz=4 copy2D=4`。探针为 `/tmp/copy_surface_probe`、`/tmp/runtime_copy_surface_probe_legacy` 和 `/tmp/runtime_copy_surface_probe_perthread`。

### 仍未解决的两个 P0

**真正的 native-like async 尚未完成。** 当前 Async wrapper 为了在本次 API 返回前给出认证结果，仍会等待 stream 完成，因此语义是“异步入口、同步认证”。下一步需要 per-context pending-operation registry，记录 operation、stream、completion event、host/device slot generation、nonce/tag 和提交状态；slot 保持 IN_FLIGHT，直到 event 证明完成。还必须 hook `cuStreamSynchronize/Query`、`cuEventSynchronize/Query`、`cuCtxSynchronize` 等合法观察边界，把首次密码学/CUDA 异步错误归因并上报。DtoH 只能在认证成功后由 completion worker 或 synchronize hook 把 staging 提交到应用 dst。应用在同步前读取 Async DtoH 目标本来就违反 CUDA 合约，但 Hook 仍需保证同步完成前不提交未经认证内容。

**任意 CUDA context 尚未完成。** 当前完整回归仍是 primary context。设计上应将 `g_initialized/g_init_ctx/module/function/key/rk/hdata/hcombine/stream/event` 等全局密码资源收敛为 `CUcontext → crypto_context` 表；每项包含 context/device、初始化状态与条件变量、模块和 function handles、GPU key/GHASH material、内部 stream/event pool、pending 引用计数和 first-error。初始化时在全局表锁内只发布 INITING 元数据，实际 CUKEX/module allocation 在锁外完成；所有 GPU crypto API 显式接收对应 resource，禁止 module/function/device pointer 跨 context 复用。`cuCtxDestroy`/`cuDevicePrimaryCtxRelease` 将资源标为 RETIRING，等待 pending event 完成后再释放。测试必须覆盖 primary context、至少两个 `cuCtxCreate` context、同线程交替 push/pop、两线程并发以及带 pending operation 的销毁。当前 CUKEX 内部仍含 libcudart 调用，改造时还需确认其 context 绑定，必要时改成纯 Driver 初始化或严格 context guard。

HOST-backed VMM direct PCIe load/store 仍只观察，不在本轮保护范围；按当前任务要求暂不实现。

本轮最终开发产物为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_outofplace_copy_surface_20260818.so`，大小 2,522,200 B，SHA-256 为 `2b95e3abd8c2bdd885ab45d0121bf2f5b8309277d505aca797c853466368dfd3`。同一文件已由 `noreg-release` 发布到 `build/sm_89/cuda13-noreg/`，ELF 不含 `__cudaRegisterFunction`、`__cudaRegisterFatBinary` 或 `__cudaGetKernel`。稳定库未覆盖，其 SHA-256 仍为 `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。

最终产物又以真实 vLLM 0.26.0、Torch 2.11.0+cu130、Llama-2-7B-chat-hf、CuMemAllocator、8 prompts、`max_num_seqs=4` 做了一次 `1×1` 快速端到端回归。进程 `RUN_COMPLETE=1`、`OUTPUT_COUNT=8`。主进程保护 HtoD 678 次/12.55 GiB、DtoH 86 次/2.34 KiB；密码学失败、明文回退、context poison/quarantine、direction unknown 均为 0。PTDS/PTSZ/2D/3D 在该 vLLM workload 中仍为 0；这只说明本 workload 没使用，不改变独立 surface probe 已验证覆盖。launch scanner 为 `scanned=12252 hit=208`，Managed 为 0；VMM reservations/mappings 为 166/165。运行目录为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-context-pool-encrypted-20260818-014147`。日志里的 `cycle perf=0.0%` 是 `1×1` 完整性覆盖诊断告警，符合测试配置，不是 copy 加密失败。

## 2026-08-18：native-like Async copy 完成

此前 `cuMemcpyHtoDAsync*`/`cuMemcpyDtoHAsync*` 虽然入口名为 Async，但 Hook 为了在原 API 返回前得到认证结果，内部调用 `cuStreamSynchronize`，因此实际上同步化。本轮改为真正的 deferred-completion 状态机：Async API 只完成 CPU HtoD 加密与 CUDA work submission，随后立即返回；host/device slot 保持 IN_FLIGHT，由 per-context pending-operation registry 保存 operation ID、context、stream key、PTSZ submit thread、内部 completion event、host/device slot generation、应用 src/dst、bytes、API 名和认证状态。

每个 Async operation 在应用 stream 上按顺序提交 GPU copy/crypto，然后加入一个内部 `cuLaunchHostFunc` completion callback，最后记录 disable-timing event。callback 不调用任何 CUDA API：HtoD 读取 pinned status byte；DtoH 在 pinned ciphertext staging 上执行 CPU AES-GCM 认证解密，只有成功才 `memcpy` 到应用 dst，失败则保持应用 dst 原值。callback 返回后 stream 才能继续，因此应用在同 stream 随后记录的 event、host function 或 GPU work 都位于认证/commit 之后。pool slot 不在 callback 中释放，因为 CUDA host function 禁止调用 CUDA API；slot 只在后续合法 observation boundary 或下一次 copy 的 opportunistic event-query reap 中回收。

完成/错误边界现在覆盖：`cuStreamSynchronize`、`cuStreamQuery` 及 PTSZ；`cuEventRecord`/`cuEventRecordWithFlags` 及 PTSZ 建立 event→stream/pending-watermark fence；`cuEventSynchronize`、`cuEventQuery`；`cuCtxSynchronize`。边界先调用真实 Driver API；若真实完成成功，再按 context/stream/watermark finalization pending operation，销毁内部 event、归还 generation 匹配的 slot并写 protected-copy provenance。异步认证失败不能回头修改已经返回成功的 Async API，因此在首次合法 synchronize/query 边界返回 CUDA error 999，同时记录 first-error context poison；后续受保护 copy fail-fast。这与 CUDA 异步错误只能在后续 observation boundary 上报的模型一致。

HtoD 还增加 GPU `kernel_ctr_xor_if_ok`。GHASH verify 先写 device-side status；只有 status=1 时才执行 CTR 解密。tag mismatch 时目标保持 ciphertext，防止 Async API 返回后同 stream 的应用 kernel 在 CPU 获得认证结果前使用未经认证明文。DtoH tag mismatch 时 callback 不提交应用 dst。pinned pool 每个 slot 额外保留 64 B pinned metadata 区，nonce/tag/status 的 Async HtoD/DtoH 不再依赖 pageable C struct 字段。

dispatch 同时修复两项工程问题：注册表容量由 64 增至 128，避免新增 completion hooks 挤掉原有 launch/graph hooks；同步/event helper 分离 raw Driver pointer 与可由多版本 `cuGetProcAddress` 更新的 dispatch storage，避免 CUDA 2.0/13.0 查询覆盖 Hook 内部 CUKEX 使用的函数地址。CUDA 13 nvcc host-stub/fatbin 冻结问题没有重新展开。

功能回归统一使用 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1`：

- 64 MiB success probe：stream synchronize、event synchronize、context synchronize、stream query 四种边界均 `verified=1`。DtoHAsync API submission 约 0.125--0.137 ms，后续认证/等待约 24.1--28.0 ms，证明等待已移出 Async API。
- HtoD tag 注入：Async API 返回 0，stream synchronize 返回 999；使用 bypass-only raw DtoH 检查 GPU 目标与原明文不同，`ciphertext_retained=1`，证明条件 CTR 没有解密。
- DtoH tag 注入：Async API 返回 0，event synchronize 返回 999，64 MiB 应用目标逐字节仍为 `0xa5`，`dst_unchanged=1`。
- 4 线程/4 non-blocking stream、每线程 20 轮、4 MiB 双向 Async：160 个 pending operation 全部完成，`failures=0`，inflight peak=8，密码学失败/明文回退/quarantine=0。
- Runtime legacy 与 nvcc per-thread-default-stream 的 sync/async/2D probe 均通过；后者继续记录 PTDS=4、PTSZ=4。

真实 vLLM 0.26.0/Torch 2.11.0+cu130/Llama-2-7B-chat-hf/CuMemAllocator/8 prompts 回归目录为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-context-pool-encrypted-20260818-030958`。`RUN_COMPLETE=1`、`OUTPUT_COUNT=8`；HtoD 678 次/12.55 GiB、DtoH 86 次/2.34 KiB，恰好 764 个 Async operation 全部 completed，failed=0、inflight peak=7；密码学失败、明文回退、context poison/quarantine 均为 0。host pool 为 acquires=764/reuses=755/grows=9/releases=764，device pool为 86/79/7/86，说明真实框架的 synchronize/query 边界能够完整回收 pending slot。

当前仍需保持边界表述：native-like Async 已覆盖本 Hook 当前保护的 linear/generic/PTDS/PTSZ/row-wise 2D/3D copy 入口及上述完成边界；CUDA Graph memcpy node、外部 descriptor 和 HOST-backed VMM direct access 不因此自动进入保护。任意 `cuCtxCreate` context 的密码 module/key 仍需独立的 per-context crypto resource manager，本轮没有把 primary-context 限制伪装成已解决。

本轮最终开发产物为 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg_native_async_20260818.so`，大小 2,540,624 B，SHA-256 `89684be60312565db8b50345e810d0c9fdcf48f548085bbdf5efa47fe2f7f8f8`。`noreg-release` 中同名根产物/发布产物 hash 一致，ELF 不含 nvcc Runtime registration symbols。稳定库未覆盖，其 SHA-256 仍为 `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。

## 2026-08-18：多模型、双引擎与 CUDA Graph 长回归

使用同一 native-like Async noreg 库，完成 `R1-Distill-Qwen-7B-AWQ`、`Llama-3.1-8B-AWQ` × vLLM 0.26.0、SGLang 0.5.16 × eager、CUDA Graph 的八组矩阵。每组执行 15 次顺序推理、1457-token 长 prompt/最多 256 new tokens，以及 4 并发请求。八组全部成功；每组 `native async submitted == completed`，failed、encrypt/decrypt/auth failure、plaintext fallback、context poison 和 quarantine 均为 0。

Graph 证据不是只看配置：vLLM 完成 FULL/PIECEWISE capture，两个模型分别记录 797/801 次 `cuGraphLaunch`；SGLang decode 明确显示 `cuda graph: True`，两组均记录 793 次 `cuGraphLaunch`。各组 copy 数量、字节、pool 和 graph instantiate 详见同目录 `engine-matrix-native-async-20260818.md`。

AWQ 模型出现约 1.09 GB 单次 HtoD，旧默认 1024 MiB pinned pool hard budget下 Hook 正确 fail-closed。后续已把程序默认 soft/hard 改为 512/2048 MiB，并在不设置任何 `HOOK_POOL_*` 环境变量时重跑完整八组矩阵；超大 transient slot 完成即释放。Llama-3 仍需将引擎 GPU memory fraction 从 0.78 降至 0.65，避免 KV cache 的真实显存 OOM；这是引擎显存配置，不是认证错误。

额外无 Hook 对照证明 vLLM R1-Qwen Graph 相对 eager 的约 7 倍变慢在 baseline 同样存在；不是 Hook 引入。边界仍不变：本轮验证普通 graph capture/replay 与 Hook 共存，不表示 CUDA Graph memcpy node 已被保护。

## 2026-08-18：修复 AWQ 超大 copy 的默认 pool 容量

多模型矩阵暴露旧默认 `HOOK_POOL_HARD_BUDGET_MB=1024` 无法容纳 R1-Qwen AWQ 的 1,089,994,752 B 单次 HtoD；rounded pinned allocation 为 1,090,519,104 B。现在 host pinned pool 与 device staging pool 的默认 soft/hard 同步改为 512/2048 MiB，max-cached-single 保持 128 MiB。2 GiB 只是每 context、每资源域的按需并发上限，不会预分配；约 1.09 GB 的 slot 仍为 transient，并在 event/同步边界证明完成后立即 trim。

容量拒绝日志现在包含 request、rounded allocation、allocated、reserved、hard 和 policy。显式强制 `HOOK_POOL_HARD_BUDGET_MB=1024` 的负向回归返回预期 OOM，日志为 `request=1089994752 rounded_alloc=1090519104 allocated=4160 reserved=0 hard=1073741824`，`plaintext_fallback=0`，证明环境覆盖和 fail-closed 仍有效。

新默认下重新执行两模型 × vLLM/SGLang × eager/Graph 八组完整 workload，`command.txt` 无任何 `HOOK_POOL_*` 覆盖。八组均完成 15 次顺序、1457-token 长 prompt/最多 256 new tokens 和 4 并发；async submitted=completed、failed=0、pool exhausted=0、密码学失败/明文回退/poison/quarantine=0。每组 pinned pool `trims=2`，最大 peak 为 1,126,183,168 B，证明超大 staging 未长期缓存。

独立回归同时通过：四种 64 MiB async completion boundary、Runtime PTDS/PTSZ/2D、4线程/4 stream/160 pending operation，以及 tag mismatch poison/fail-fast。发布产物和完整矩阵见 `build-manifest-pool-default-2g-20260818.txt` 与 `engine-matrix-native-async-20260818.md`。
## 2026-08-18：CUDA Graph-native mapped pinned shadow

`HOOK_UVA_ENCRYPT=1` 下，Graph kernel 直接使用 mapped pinned pointer 不再统一拒绝。Hook 在
instantiate 时创建 persistent shadow plan，克隆应用 Graph 并把命中参数改写为 private
device shadow `T+offset`。每次 replay 的 fresh nonce、CPU AES-GCM、密文 HtoD、GPU
认证解密、应用 kernel、GPU 加密、密文 DtoH 和 host 认证提交都位于实际执行的顶层 Graph。
输入认证失败由 conditional node 跳过应用 body；输出认证失败不写应用 buffer，并在后续
stream synchronize/query 返回 999。同一 exec 重叠 replay 返回 600。

Probe：3 次 replay 在每次修改 host 输入后得到 42/52/62；输入、输出 tag mismatch 均返回
999 且 host 值保持 41；node-set 后 instantiate 透明保护成功，exec-set/exec-update 因不能
原子重建 plan 返回 801。Managed 与 HOST_NUMA-backed VMM 仍为 801。后者必须在
`cuMemCreate/cuMemMap` 创建期虚拟化，否则建立 shadow 本身需要明文 DtoH PCIe copy。

当前构建：`build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so`，SHA-256
`df9010f01508619d64f6cec459d7d1f6abd1f4c440d4e5b8bb6ae97bfd30b2a6`；noreg ELF 检查通过。

### Graph-native 并发语义

当前每个 protected `CUgraphExec` 只有一套 persistent shadow/staging。第一次 replay 未完成
时再次 launch 同一 exec，会在提交前返回 600，防止两个 replay 竞争 `T`、ciphertext、
nonce/tag、认证状态和 write-back buffer。没有 protected plan 的普通纯 GPU Graph 不受这条
限制；其并发正确性仍由应用自己的读写依赖决定。

当前对未知 kernel 参数采用 `UNKNOWN=RW`，所以即使 kernel 实际只读也不会自动放宽。
未来分两级优化：可信 READ-only 策略允许版本稳定时共享 immutable shadow；通用并发使用
多个预实例化 exec，每个绑定独立 per-replay shadow slot，并通过 completion event、generation、
per-context manager 和 quarantine 管理生命周期。不能只从 pool 借不同 buffer，因为 Graph
node 中记录的 pointer 仍指向实例化时绑定的旧 slot。
# 2026-08-19 Graph direct-UVA 异步/context/multi-exec 更新

最新实现已补齐 Graph-native mapped-pinned shadow 的五项闭环：认证失败可经 stream、event、
context synchronize/query 返回；确定性的 `host_pre_ok` conditional gate；按 `CUcontext` 独立的
crypto module/key/stream/pool；multi-allocation/offset/multi-stream/异常销毁测试；以及默认 4、
可配置 2--4 个独立 native exec/shadow slot。slot 耗尽返回 600，不复用 in-flight staging。

新发布 noreg SHA-256：
`7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a`。
完整设计、测试矩阵、真实 vLLM/SGLang 回归和剩余边界见
`graph-uva-async-context-multiexec-20260819.md`。后文较早的“单一 persistent slot / overlap 一律
600 / 任意 custom context 尚不支持”等描述均属于更新前状态，以本节和专题文档为准。
# 2026-08-19 吞吐实验与新缺陷

完整 API throughput 对照见 `api-throughput-20260819.md`。实验确认普通 launch mapped-UVA
存在参数恢复缺陷：pre-launch 将应用 `kernelParams[i]` 原地替换为 temp，post-launch 没有恢复
原 alias；复用同一参数存储时后续 launch 可能绕过保护。另有 `HOOK_PASSTHROUGH=1` 与
`HOOK_UVA_ENCRYPT=1` 优先级不一致问题。这两项尚未在本轮性能测试中修改，必须先修复并回归。

# 2026-08-19 mapped 参数恢复与 copy 热路径优化

普通 launch 的 mapped-UVA 参数恢复缺陷已修复。launch context 现在记录每个被替换参数槽及其
原值；真实 launch 返回后先按逆序恢复应用 `kernelParams`，再进行同步 write-back。扫描或
swap 中途失败时也释放 restore 记录。专用 probe 使用同一参数存储连续 launch 50 次，不在
应用侧重写 alias，结果 `alias_stable=1`，50 次 kernel 修改全部写回。

copy 路径新增：连续 2D/3D coalescing、per-thread OpenSSL EVP context 复用、DtoH host copy/
scrub 分项计时与私有 staging 的 eviction-time secure scrub，以及可选 two-slot HtoD chunk
pipeline。完整性能与安全开关说明见 `api-throughput-20260819.md` 第 8 节。pipeline 在 metadata
AAD/anti-replay 完成前默认关闭；HOST-backed VMM direct PCIe shadow 仍未因此获得保护。

最新验证构建：`build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so`，SHA-256
`ce612860def380db662b6c1de2df8a335ab09a9ffc0cd1474e317b9b0097eb06`。Git 工作树因嵌入
cubin 构建批次不同，当前 artifact SHA 为
`96c41f300e51956dc285e546c40c9de04d4793ea5c74d5af7eab2bce0f931786`；两边均为 clean
build，C/C++ 源码一致。
