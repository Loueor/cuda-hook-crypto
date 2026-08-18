# CUDA Hook API 吞吐与延迟对比（2026-08-19）

## 配置与口径

- GPU：RTX 4080 SUPER 16 GiB；Driver 595.84。
- Hook：CUDA 13 noreg，SHA-256
  `7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a`。
- 三档：不加载 Hook；加载 Hook 但对应保护关闭；完整保护。
- copy/Graph/UVA：4 KiB、1 MiB、16 MiB、64 MiB；每个普通 case 50 次，2D/3D 20 次；
  每项 3 个 round，表中为 median。
- CUKEX 与 size-specific warm-up 均不计时；回归使用
  `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1`。
- async serial 每次 submit 后 synchronize；batch4 每组提交 4 次后 synchronize，吞吐按 4 份
  logical bytes 计算。
- 2D/3D case 将总量分成 16 个 row/slice，反映当前实现按行产生 16 个 protected transaction。
- 未锁定 GPU clocks；三个 round 一致性良好，因此结果用于实现对比，不作为硬件峰值认证。

原始结果、全部 92 个聚合行与 CSV：

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/api-throughput-20260819/
  summary.txt
  summary.csv
```

所有有效 case `verified=1`；`encrypt/decrypt/auth=0`，`plaintext_fallback=0`。

## 1. 1D copy 尺寸趋势

| API | bytes | no-hook GiB/s | protected GiB/s | slowdown |
| --- | ---: | ---: | ---: | ---: |
| `cuMemcpyHtoD` | 4 KiB | 1.051 | 0.030 | 35.42x |
|  | 1 MiB | 20.537 | 1.207 | 17.02x |
|  | 16 MiB | 22.238 | 3.000 | 7.41x |
|  | 64 MiB | 22.331 | 3.782 | 5.91x |
| `cuMemcpyDtoH` | 4 KiB | 1.129 | 0.029 | 38.50x |
|  | 1 MiB | 22.381 | 1.550 | 14.44x |
|  | 16 MiB | 24.332 | 3.125 | 7.79x |
|  | 64 MiB | 24.475 | 2.707 | 9.04x |

64 MiB 时，加载 Hook 但关闭保护的吞吐为 HtoD 22.334、DtoH 24.473 GiB/s，与 no-hook
差异小于 0.1%。因此大块 copy 的主要成本来自认证加密流水线，不是符号 dispatch。

## 2. 64 MiB API 横向比较

| API | no-hook | protected | slowdown |
| --- | ---: | ---: | ---: |
| HtoD sync | 22.331 | 3.782 GiB/s | 5.91x |
| HtoD async serial | 22.331 | 3.789 GiB/s | 5.89x |
| HtoD async batch4 | 22.348 | 4.719 GiB/s | 4.74x |
| DtoH sync | 24.475 | 2.707 GiB/s | 9.04x |
| DtoH async serial | 24.469 | 2.594 GiB/s | 9.43x |
| DtoH async batch4 | 24.519 | 2.633 GiB/s | 9.31x |
| generic `cuMemcpy` HtoD | 22.331 | 3.782 GiB/s | 5.90x |
| generic `cuMemcpy` DtoH | 24.477 | 2.711 GiB/s | 9.03x |
| generic async HtoD batch4 | 22.335 | 4.731 GiB/s | 4.72x |
| generic async DtoH batch4 | 24.517 | 2.493 GiB/s | 9.84x |

HtoD batch4 比 protected serial 约快 24.5%，说明 HtoD 有可利用的流水化空间。DtoH batch4
没有同等收益，瓶颈仍在 GPU encrypt、CPU auth/decrypt 和最终 host commit。

## 3. 2D/3D

64 MiB、16 个 row/slice：

| API | no-hook GiB/s | protected GiB/s |
| --- | ---: | ---: |
| 2D HtoD sync / async | 22.330 / 22.331 | 2.542 / 2.983 |
| 2D DtoH sync / async | 24.441 / 24.454 | 3.001 / 3.023 |
| 3D HtoD sync / async | 22.328 / 22.331 | 2.546 / 2.973 |
| 3D DtoH sync / async | 24.409 / 24.450 | 2.933 / 3.002 |

小记录最差：4 KiB 被拆为 16 个 transaction 后，protected 约 0.002 GiB/s，slowdown 可达
454--586x。当前按 row 做完整 AEAD 的设计必须优化为“先验证 layout，再将连续 row 合并为较大
transaction”；否则窄行 tensor 的固定成本过高。

## 4. CUDA Graph

| API，64 MiB | no-hook GiB/s | protected GiB/s | slowdown |
| --- | ---: | ---: | ---: |
| Graph memcpy HtoD | 22.346 | 3.732 | 5.99x |
| Graph memcpy DtoH | 24.498 | 2.556 | 9.58x |
| Graph memcpy roundtrip（按 2N） | 23.370 | 3.139 | 7.45x |
| Graph direct mapped-UVA RW | 16.049 | 1.598 | 10.04x |
| 普通 launch mapped-UVA RW | 16.063 | 1.356 | 11.85x |

Graph memcpy 与普通 protected copy 基本同量级，说明 persistent Graph plan 没引入额外数量级。
Graph direct-UVA 需要每次 replay 完成 host encrypt、HtoD、GPU verify/decrypt、应用 kernel、GPU
encrypt、DtoH、CPU auth/commit，因此约为原生 mapped direct access 的十分之一。

## 5. 不同大小的 stage timing 与占比

以下数据来自单独的 instrumented protected run，每个大小 51--52 个样本。它与端到端吞吐
实验使用相同实现，但 stage 计时本身会引入测量开销，因此表中 `sum` 是各阶段测量值之和，
不能替代前述端到端 API latency。占比是在同一大小的 stage sum 内归一化得到，不是根据
吞吐量推算。

### HtoD

| 大小 | host stage | CPU encrypt | PCIe ciphertext | GPU decrypt/auth | stage sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 0.023751 ms (14.9%) | 0.002930 ms (1.8%) | 0.006431 ms (4.0%) | 0.126037 ms (79.2%) | 0.159149 ms |
| 1 MiB | 0.000103 ms (0.0%) | 0.214234 ms (25.2%) | 0.367645 ms (43.2%) | 0.268392 ms (31.6%) | 0.850374 ms |
| 16 MiB | 0.055730 ms (1.0%) | 3.042430 ms (56.5%) | 0.761821 ms (14.2%) | 1.521301 ms (28.3%) | 5.381282 ms |
| 64 MiB | 0.222322 ms (1.3%) | 8.018935 ms (47.8%) | 2.834217 ms (16.9%) | 5.699432 ms (34.0%) | 16.774906 ms |

4 KiB 主要是 GPU kernel launch/认证解密的固定成本；1 MiB 时 PCIe 在 instrumented sum 中
占 43.2%；16--64 MiB 后 CPU AES-GCM 成为最大阶段。HtoD 下一优化点是 CPU encrypt、PCIe
copy 与 GPU decrypt/auth 的流水化重叠。

### DtoH

| 大小 | GPU stage | GPU encrypt/auth | host pool | PCIe ciphertext | CPU decrypt/auth | host commit | stage sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 0.001942 ms (1.5%) | 0.122431 ms (94.0%) | 0.000047 ms (0.0%) | 0.003755 ms (2.9%) | 0.001954 ms (1.5%) | 0.000157 ms (0.1%) | 0.130286 ms |
| 1 MiB | 0.002650 ms (0.4%) | 0.431155 ms (68.2%) | 0.000081 ms (0.0%) | 0.056732 ms (9.0%) | 0.105044 ms (16.6%) | 0.036151 ms (5.7%) | 0.631813 ms |
| 16 MiB | 0.014411 ms (0.3%) | 1.484896 ms (28.8%) | 0.000105 ms (0.0%) | 1.026308 ms (19.9%) | 1.637518 ms (31.7%) | 0.995047 ms (19.3%) | 5.158285 ms |
| 64 MiB | 0.016357 ms (0.1%) | 5.781011 ms (24.7%) | 0.000222 ms (0.0%) | 2.698137 ms (11.5%) | 6.836418 ms (29.2%) | 8.069835 ms (34.5%) | 23.401980 ms |

DtoH 的瓶颈随大小发生明显迁移：4 KiB 几乎完全由 GPU encrypt/auth 固定成本控制；16 MiB
时 GPU encrypt、PCIe、CPU decrypt 和 commit 已经共同占据主要时间；64 MiB 时 host commit
成为最大单项，其次是 CPU auth/decrypt 和 GPU encrypt。这里需要先优化认证成功后的 host
commit，再评估更深的跨阶段流水化。

## 6. completion API 空路径延迟

| API | no-hook | Hook active | 增量 |
| --- | ---: | ---: | ---: |
| empty stream synchronize | 0.072 us | 0.155 us | 0.083 us |
| ready stream query | 0.055 us | 0.138 us | 0.083 us |
| event record+synchronize | 0.142 us | 0.261 us | 0.119 us |
| event record+query | 0.131 us | 0.248 us | 0.117 us |
| empty context synchronize | 0.120 us | 0.140 us | 0.020 us |
| stream create+destroy | 1.189 us | 1.365 us | 0.176 us |

相对百分比看起来较大，但绝对增量为 20--176 ns。passthrough 与 active 几乎相同，说明这里
主要是 interposition/TLS/registry 入口固定成本，空 pending-plan 扫描的增量很小。

## 7. 测试发现的两个正确性问题

1. `HOOK_PASSTHROUGH=1` 与 `HOOK_UVA_ENCRYPT=1` 同时设置时，mapped allocation 仍会 shadow，
   但 Graph lifecycle 被 passthrough 跳过，形成错误组合。中间基线必须使用
   `HOOK_UVA_ENCRYPT=0`；生产代码应统一 passthrough 优先级。
2. 普通 `cuLaunchKernel` scanner 会原地修改应用 `kernelParams[i]` 为 temp pointer，post-launch
   未恢复。如果应用复用同一参数存储，只有第一次 launch 命中保护，后续会直接使用旧 temp。
   benchmark 通过每次 launch 前恢复原 alias 才得到有效吞吐；生产 Hook 必须恢复原参数值。

第二项属于安全/正确性缺陷，不只是性能问题，应优先修复并增加“复用同一个 kernelParams
storage 连续 launch”回归。

## 8. 2026-08-19 优化回归

本节是上述首轮数据之后的实现更新；旧表保留为优化前基线。

完成的修改：

- 普通 mapped-UVA launch 在真实 `cuLaunchKernel*` 返回后、write-back 之前恢复应用
  `kernelParams` 原值；同一参数槽连续 50 次复用均保持原 alias，输出累计修改正确。
- 连续 2D/3D layout 合并为一个 AEAD transaction；有 pitch/gap 的 layout 仍逐 row
  fail-closed 保护，不把 padding 误当 payload。
- CPU AES-GCM 的 `EVP_CIPHER_CTX` 改为 per-thread 复用，并在线程退出时释放。
- DtoH 将 `host commit` 拆为 `host_copy` 和 `host_scrub`。64 MiB 的优化前实测分别为
  4.186 ms 与 3.629 ms。成功路径不再立即清零私有 slot；slot 标记为含敏感明文，并在
  trim、context teardown 或进程退出、归还 CUDA allocator 前整块清零。错误路径仍立即清零。
- 增加两 slot、8 MiB/chunk 的同步 HtoD pipeline。每块使用 fresh nonce，CPU 加密下一块时
  GPU 复制/认证当前块；slot 必须在 completion event 后才能复用。

优化前与优化后（均为三轮 median、`verified=1`）：

| API | 大小 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: | ---: |
| `cuMemcpyHtoD` | 16 MiB | 2.969 GiB/s | 3.402 GiB/s | +14.6% |
| `cuMemcpyHtoD` | 64 MiB | 3.782 GiB/s | 4.808 GiB/s | +27.1% |
| `cuMemcpyDtoH` | 16 MiB | 3.131 GiB/s | 3.338 GiB/s | +6.6% |
| `cuMemcpyDtoH` | 64 MiB | 2.710 GiB/s | 3.230 GiB/s | +19.2% |
| `cuMemcpy2D` HtoD（连续） | 64 MiB | 3.760 GiB/s | 4.748 GiB/s | +26.3% |
| `cuMemcpy3D` HtoD（连续） | 64 MiB | 3.758 GiB/s | 4.755 GiB/s | +26.5% |

优化后 64 MiB DtoH 分项为：GPU encrypt/auth 5.790 ms、PCIe 2.562 ms、CPU
decrypt/auth 6.847 ms、host copy 4.233 ms、立即 scrub 约 0.000011 ms。删除的是成功路径
重复清零，不是认证、应用提交或释放前的安全擦除。

HtoD pipeline 当前是显式实验开关：

```bash
export HOOK_HTOD_PIPELINE=1
export HOOK_HTOD_PIPELINE_CHUNK_MIB=8
export HOOK_HTOD_PIPELINE_THRESHOLD_MIB=16
```

默认关闭。原因是当前 AEAD record 尚未用 AAD 绑定 copy ID、chunk offset/length 和目标地址；
虽然独立 tag 能检测块内篡改，强主动攻击者对完整 `(ciphertext, nonce, tag)` 块的重排尚未被
元数据认证排除。先补 metadata AAD/anti-replay，再评估默认启用。故障注入已验证 pipeline
tag mismatch 返回 999、`auth_failed=1`、`plaintext_fallback=0`。

真实 vLLM 0.26 / Llama-2-7b 回归完成 8 prompt；678 次 HtoD 共 12.55 GiB、764 个 native
async transaction 全部 completed，密码学失败、fallback、poison、quarantine 均为 0。该负载
的大块权重 copy 使用 Async 路径，所以同步 HtoD pipeline 命中为 0；它验证了 EVP 复用、
延迟 scrub 和其他公共 pool 修改没有破坏真实推理。
