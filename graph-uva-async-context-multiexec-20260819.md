# Graph direct-UVA：异步错误、context 资源与 multi-exec（2026-08-19）

## 本轮结论

本轮完成五项工作：

1. Graph direct-UVA 认证结果可经 stream、event、context 的 synchronize/query 边界返回；
2. CPU pre-encrypt 增加确定性的 `host_pre_ok` gate，失败时应用 Graph kernel 不执行；
3. GPU AES/GCM module、函数、key material、stream 与 staging pool 改为按 `CUcontext` 管理；
4. 增加 multi-allocation、allocation 内 offset、multi-stream、in-flight destroy、context 重建 probe；
5. 同一 protected logical exec 预建 2--4 个相互隔离的 native Graph exec/shadow slot。

发布产物：

```text
build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
SHA-256: 7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a
```

`nm -D` 未发现 `__cudaRegister*`，没有重新引入已冻结的 nvcc host-stub/fatbin 注册链。

## 1. 异步认证错误传播

Graph post host node 只能在 replay 末尾得到认证结果；`cuGraphLaunch` 返回时结果通常尚未产生。
Hook 以 logical exec、实际 selected exec、stream/PTSZ 语义保存 completion 状态，并在以下边界
消费结果：

- `cuStreamSynchronize` / `cuStreamQuery`；
- `cuEventSynchronize` / `cuEventQuery`（event record 保存 stream fence）；
- `cuCtxSynchronize`；
- `cuStreamDestroy` 和 `cuCtxDestroy{,_v2}` 的安全销毁边界。

即使 `HOOK_ENABLE_COPY=0`，只要 Graph lifecycle/UVA 扫描开启，上述边界也注册到 Driver
dispatch；否则经 `cuGetProcAddress` 取得的同步 API 会绕过认证错误传播。认证失败统一返回
`CUDA_ERROR_UNKNOWN(999)`；失败的 write-back 不提交到应用 host buffer。

## 2. `host_pre_ok` conditional gate

每个 shadow allocation 有独立 host-pinned `pre_ok` 字节。pre host node 先清零，只有 CPU
AES-GCM 成功产生 ciphertext/tag 后才写 1。Graph 将它 HtoD 到 status 区；conditional gate
同时要求全部 GPU decrypt/auth 和全部 host pre-encrypt 成功。任一项失败，应用 Graph clone
不执行。

测试开关 `HOOK_TEST_GRAPH_UVA_HOST_PRE_FAIL_ONCE=1` 可确定性注入一次失败；五类完成边界均
得到 999，原 host 值保持不变。

## 3. per-context crypto resource manager

每个 `CUcontext` 独立保存：

```text
decrypt cubin module + CUfunction 集
expanded key / GHASH material
decrypt stream
64-slot nonce/tag/patch event pool
device staging pool
```

进程只共享 CPU 侧派生密钥；所有 CUDA handle 都属于其 context。TLS 只缓存当前 context 对象，
切换 context 时重新查 manager。`cuCtxDestroy{,_v2}` 会先同步并完成 pending/auth，再释放 Graph
plans、pinned pool、device staging、module/key/stream。metadata 留 dead tombstone，避免其他线程
TLS 悬空造成 use-after-free。

context cycle probe 在同一进程连续创建、销毁两次 custom context，Driver 两次复用了同一个
context 数值地址，两个周期仍分别得到 101、102，证明没有误用第一次的 module/key handle。

## 4. 2--4 个 multi-exec shadow slot

`HOOK_GRAPH_EXEC_POOL_SIZE=N`，N 可为 2、3、4，默认 4。instantiate 时为同一个应用 Graph
建立 N 套完全独立的 transformed Graph、`CUgraphExec`、device shadow、cipher、nonce/tag、
status 与 crypto scratch。slot 0 使用返回应用的 logical exec，其余由 Hook 内部 instantiate。

launch hook 选择空闲 slot，并调用真实 `cuGraphLaunch(selected_exec, stream)`。没有空闲 slot 时
返回 `CUDA_ERROR_NOT_READY(600)`，绝不复用仍在运行的 staging。

slot 隔离只消除 Hook 私有 staging 的交叉覆盖，不改变应用数据竞争语义。多个 replay 同时写
同一个原始 mapped allocation 时，最终 host 值可能反映 1--N 次增量；这与原 CUDA 并发写同一
地址一样是竞态，Hook 不承诺把它串行化。

## 5. Probe 结果

统一使用 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` 回归配置。

| Probe | 结果 |
| --- | --- |
| 正常 pinned Graph，3 replay | 42、52、62，全部正确 |
| input/output tag mismatch | sync=999，host=41 |
| host pre failure | 五种 sync/query 边界均=999，host=41 |
| 2/3/4-slot | 分别允许 2/3/4 个 launch，下一个=600 |
| two allocations + offsets | offset 16/128 均正确 shadow/rewrite/write-back |
| primary/custom context | 均通过 |
| in-flight stream destroy | 安全完成并销毁，通过 |
| custom context handle reuse | 同一数值 handle 两周期均通过 |

## 6. 真实框架回归

`R1-Distill-Qwen-7B-AWQ` Graph 模式，每组执行 15 次顺序、长 prompt、4 并发：

| 引擎 | success | Graph instantiate/launch | copy async | crypto/auth/fallback |
| --- | --- | --- | --- | --- |
| vLLM 0.26 | true | 119 / 797 | 4302/4302 | 0/0/0 |
| SGLang 0.5.16 | true | 3 / 793 | 2774/2774 | 0/0/0 |

结果目录：

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/five-items-regression-20260819/
```

真实 workload 仍没有 Graph direct-UVA 命中，因此 multi-exec shadow 的密码学与并发由专用
probe 覆盖；模型回归证明新增边界/销毁 hook 与框架 Graph 生命周期兼容。

## 剩余边界

- HOST-backed VMM、Managed、child-Graph direct UVA 仍保持 fail-closed，未透明 shadow；
- Graph memcpy plan 与 direct-UVA plan 混合仍拒绝；
- `cuGraphExecUpdate` 对受保护 native plan 仍需原子重建整个 slot pool；
- 同一 allocation 的重叠写是应用数据竞争；若要确定性需 allocation-level conflict policy；
- primary context release/reset、多 GPU、真实异步 CUDA error 下的 quarantine/recovery 仍需压力测试；
- 2--4 套完整 Graph/shadow 会线性增加显存与 pinned host memory，后续可做 lazy growth/budget。
