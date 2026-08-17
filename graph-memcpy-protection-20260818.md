# CUDA Graph memcpy PCIe 保护与回归（2026-08-18）

## 结论

CUDA 13 noreg 开发版现在会在 Graph instantiate 时遍历 memcpy node。可安全保持语义的
一维 linear root HtoD 和 leaf DtoH 会改写为 private device staging 上的 DtoD node，
并在每次 host `cuGraphLaunch` 前后提交现有 authenticated async-copy transaction。
无法安全变换的 PCIe Graph 形态明确 fail-closed，不会明文透传。

这解决了两个旧缺口：Graph replay 不再绕过普通 copy wrapper；stream capture 不再把
capture 时生成的一份 ciphertext/nonce 固定到所有 replay。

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

## 构建

```text
/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/
  build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so
SHA-256: b5718061c29477222ed4357b1f4a33e2f7752f65bbc627f399e3edbcf45d890d
```

ELF 检查仍不含 `__cudaRegister*`、`.nvFatBinSegment` 或 `.nv_fatbin`；稳定库未覆盖。
