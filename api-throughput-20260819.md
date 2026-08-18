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

## 5. 64 MiB stage timing

| HtoD stage | ms |
| --- | ---: |
| host stage | 0.222 |
| CPU encrypt | 8.019 |
| PCIe ciphertext copy | 2.834 |
| GPU decrypt/auth | 5.699 |

| DtoH stage | ms |
| --- | ---: |
| GPU stage | 0.016 |
| GPU encrypt/auth | 5.781 |
| PCIe ciphertext copy | 2.698 |
| CPU decrypt/auth | 6.836 |
| host commit | 8.070 |

HtoD 下一优化点是 CPU encrypt 与 GPU decrypt/auth 的 overlap；DtoH 最大单项是 host commit，
其次为 CPU auth/decrypt 和 GPU encrypt。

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
