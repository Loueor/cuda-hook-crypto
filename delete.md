# 环境删改记录

## 2026-08-03

### 项目文档改名

- 将 `/home/guanghui/LLM_test/CLAUDE.md` 改名为 `/home/guanghui/LLM_test/AGENTS.md`。
- 只修改文件名，文件内容未修改。

### 创建后已删除的新环境

本次曾为新版推理框架测试创建以下两个独立 Python 虚拟环境，随后按要求全部删除：

- `/home/guanghui/vllm_new_env`
  - 曾安装 `vLLM 0.26.0+cu129`、`Torch 2.11.0+cu129`。
  - 在 NVIDIA Driver `570.133.07` 上完成过 Torch CUDA 基础运算、vLLM 导入及 `vllm._C_stable_libtorch` 导入测试。
  - 未进行完整模型启动测试。
- `/home/guanghui/sglang_new_env`
  - 只创建了空虚拟环境。
  - `SGLang 0.5.10.post1` 因依赖解析失败而未安装成功。

### uv 与缓存清理

- 用户级 `uv` 曾从 `0.9.13` 临时升级到 `0.12.1`，清理时已恢复为原版本 `0.9.13`。
- 删除本次安装创建的 uv 展开缓存：`/home/guanghui/.cache/uv/archive-v0`。
- 清理后 `/home/guanghui/.cache/uv` 约剩 `42 MB`。
- 本次共释放约 `12 GB` 磁盘空间（文件系统已用空间约从 `619 GB` 回落到 `607 GB`）。

### 明确保留且未修改的内容

- 保留原环境 `/home/guanghui/sglang_env`，验证版本仍为：
  - `Torch 2.6.0+cu124`
  - `SGLang 0.4.6.post5`
  - `vLLM 0.8.4`
- 未修改 NVIDIA Driver `570.133.07`。
- 未修改 `/usr/local/cuda-12.6`、其他 CUDA Toolkit、模型缓存及其他项目环境。
- 暂缓 CUDA 13 / 新版 SGLang 环境部署；如以后部署，需要先重新评估并升级到支持 CUDA 13 的 R580 或更新驱动，升级驱动需要重启主机。

## 2026-08-04 至 2026-08-05

### 明确保留的 CUDA 13 资源

- 保留 NVIDIA Driver `595.84`，`nvidia-smi` 显示最高 CUDA `13.2`。
- 保留 `/usr/local/cuda-12.6` 与 `/usr/local/cuda-13.0`；系统默认 `/usr/local/cuda` 仍指向 12.6。
- 保留新版环境：
  - `/home/guanghui/vllm_cuda13_env`：vLLM `0.26.0`、Torch `2.11.0+cu130`。
  - `/home/guanghui/sglang_cuda13_env`：SGLang `0.5.16`、sglang-kernel `0.4.5`、Torch `2.11.0+cu130`。
- 本轮没有删除上述驱动、Toolkit、Python 环境、模型缓存或旧 `/home/guanghui/sglang_env`。

### Hook 开发副本与稳定库

- 新建开发副本：`/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source`。
- 未覆盖稳定项目 `/home/guanghui/LLM_test/cuda-hook-crypto-main`。
- 稳定库 `/home/guanghui/LLM_test/cuda-hook-crypto-main/libhook_sm_89.so` 的 SHA-256 仍为：
  `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。
- 开发副本保留两类构建：
  - `libhook_sm_89_cuda13.so`：原生 CUDA 13 构建；观测/copy 可用，但 cubin 加密会停在首次解密，暂不推荐 full 模式。
  - `libhook_sm_89_cuda12compat_page.so`：同一新源码链接 CUDA 12.6 runtime；在 CUDA 13 推理环境中 full eager/graph 全部通过，是当前推荐测试产物。

### 开发副本新增/修改内容

- 新增独立 allocation/mapping 区间表，不依赖 `HOOK_UVA_ENCRYPT`。
- 记录 pinned flags，区分普通 pinned、显式 DEVICEMAP 与后续 `GetDevicePointer` 形成的惰性 mapped。
- 解析 `CUmemAllocationProp`，识别 DEVICE、HOST 与 HOST NUMA VMM。
- 补齐 VMM `AddressReserve/Create/Map/SetAccess/Unmap/AddressFree/Release` 生命周期。
- CUDA 13 的 kernel 参数解析增加 `cuKernelGetParamInfo` 回退；旧 `cuFuncGetParamInfo` 对 CUDA 13 `CUkernel` 返回 400。
- kernel 参数可关联回 allocation range；保留 `HOOK_UVA_BACKTRACE`。
- 可选 `HOOK_UVA_DUMP_DIR` 将 mapped/managed/HOST VMM 明文写入独立 `0600` 二进制文件和 `manifest.jsonl`；普通 copy 和 DEVICE VMM 不 dump。
- shadow 补齐 GPU 写回：GPU 上加密 T，密文写回 R，CPU 验证解密到 A，再把 R 恢复为密文。
- 补齐 `cuMemHostRegister`、flags=0 HostAlloc 的惰性 mapped shadow；支持内部指针 offset 与同一 allocation 多参数别名复用。
- 新增实验开关 `HOOK_UVA_PAGE_TRACK=1`：只对 Hook 自己创建的 page-isolated mmap shadow 使用 `mprotect` 写跟踪；外部 torch/malloc pinned 区间不直接页保护。

### 测试结果与可清理产物

- UVA/VMM 探针：mapped pinned、managed、HostRegister、DEVICE VMM、HOST VMM 全部通过；HOST VMM raw dump 验证成功，DEVICE VMM 没有误 dump。
- write-back 探针：managed、flags=0 lazy mapped、DEVICEMAP、HostRegister 全部通过。
- 页面跟踪探针：`write_faults=1`、`clean_backing_reuses=1`、`writeback_ok=6`、`writeback_failed=0`。
- vLLM `0.26.0` 与 SGLang `0.5.16` 的 observe、copy+UVA、full、eager、CUDA Graph 回归均返回非空正确结果；vLLM 每轮观察到 156 次 mapped pinned kernel 参数命中，SGLang 当前 workload 为 0。
- 测试报告、日志和可选明文样本位于：
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/`。
- 其中 `probe-kernel-param-*/*dumps/*.bin`、`vmm-host-*/*dumps/*.bin`、`engine-observe/*/dumps/*.bin` 可能含测试明文；目前按“保留测试资源”要求未删除，后续确认不需要时可单独清理。
- 当前没有残留 GPU 计算进程。

### CUDA 13 原生编译严格对照（2026-08-05）

- 新建可清理对照副本：
  `/home/guanghui/cuda13-migration/hook-native13-control-20260805`。
- 对照副本来自未修改的稳定源码；只在副本 Makefile 中将 CUDA 路径参数化，
  用 `/usr/local/cuda-13.0` 重新生成 cubin/CUKEX cubin 并链接 `libcudart.so.13`。
- 对照库：`libhook_sm_89_stable_source_cuda13.so`，SHA-256：
  `d18db5e64335af0bec3670fcb5a81749b06cdab93d7453872ccff8f7e011503e`。
- 同一 vLLM full 测试同样停在首次 cubin 解密点，120 秒超时后已终止；
  这排除了新增 UVA/shadow/page 源码执行顺序是该停滞的必要条件，问题指向
  原有 cubin/CUKEX 路径与 CUDA 13 原生生成物或运行时的兼容交互。
- 测试日志位于：
  `/home/guanghui/cuda13-migration/hook-native13-control-results`。
- 当前没有残留 GPU 计算进程。以上对照目录和日志目前保留，后续可整体删除。

### checksum cp1 / 显式 SM 的 CUDA 13 对照（2026-08-05）

- 新建可清理对照副本：
  `/home/guanghui/cuda13-migration/checksum-cp1-cuda13-20260805`，原始
  `/home/guanghui/sage/checksum_main` 与 `/home/guanghui/sage/cukex` 未修改。
- CUDA 13 的 `cuCtxCreate` 已映射到四参数 v4 API；仅在对照副本 launcher 中
  显式声明并调用驱动仍导出的 `cuCtxCreate_v2`，保持原三参数语义。
- 主 cubin、launcher 和外部 CUKEX cubin 均以 CUDA 13 / SM89 构建；
  `run_cp1`、`run_cp1_simple`、`run_cp1_verify`、`run_cp1_verify_simple` 全部通过，
  完整配置为 grid=160、block=768、约 98% perf，CPU/GPU checksum 一致。
- 将 Hook 原生 CUDA 13 实际使用的 CUKEX cubin（SHA-256
  `63960b00f42f09189bf3b379369b098114773d741b8495aedf86c4a098b078ea`）
  代入 cp1，同样解析四段成功；显式 SM89 的 CPU/GPU 校验通过。
- `checksum_main/main/Makefile` 与 Hook 稳定 Makefile 的 `sass_compiler.py`
  调用没有显式传 SM，属于真实的构建可维护性缺陷；但旧 compiler/opcode 模块
  实际硬编码 SM86。用新版 compiler 分别显式指定 SM86、SM89 后，三份生成 bin
  SHA-256 均为
  `62442697e8296e297f0e3419dea2d738e62149250342e86031cc1cf5ef2b8cbd`，
  因而该缺陷不是本次 SM89 首次 cubin 解密停滞的原因。
- 独立 `/home/guanghui/sage/cukex` demo 的 handshake 在 CUDA 12.6 与 CUDA 13
  重编译下都报 illegal memory access；该源码与 Hook 内嵌 CUKEX 多个文件不同，
  不能用来区分 CUDA 13 回归。
- 当前没有残留 GPU 计算进程。对照目录和生成物目前保留，后续可整体删除。

### sass_compiler 三处同步（2026-08-05）

- 以 `/home/guanghui/sage/checksum/sass_compiler.py` 为最新版来源，同步到：
  - `/home/guanghui/sage/checksum_main/sass_compiler.py`；
  - `/home/guanghui/LLM_test/cuda-hook-crypto-main/Integrity_verification/sass_compiler.py`；
  - `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/Integrity_verification/sass_compiler.py`。
- `checksum_main` 脚本与最新版逐字节相同，SHA-256 为
  `14622ba52ec9a292177a6206f52c290116dc8c6c3d6749122ffc6895139c9eda`。
- 两个 Hook 目标保留最新版全部编码逻辑，只将 import 适配为同目录
  `opcode_discovery.py`；两者 SHA-256 均为
  `c514625b3af3d5f1a6ffc74daa7de986bb3a85b0bb0170664222fb979731214e`。
- 三个 Makefile 均显式传递 SM89：`checksum_main` 使用 `SM=$(CAP)`，Hook
  使用从 `GPU_ARCH=sm_89` 提取的 `IV_SM=89`。
- `checksum_main` 的两个生成规则补充 `../sass_compiler.py` 文件依赖，避免脚本
  更新后沿用旧 bin。
- 三处实际重建成功；当前 checksum bin 和 patched cubin 字节未改变，
  `checksum_main run_cp1_verify_simple` 返回 `VERIFY: PASS`。
- 未重建或覆盖稳定 Hook `.so`；其 SHA-256 仍为
  `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。
- 更新前文件保存在可清理目录：
  `/home/guanghui/cuda13-migration/sass-sync-backup-20260805`。
- `hook-native13-control-20260805` 作为严格原始源码对照未同步修改。

### 全 CUDA 13 CUKEX 逻辑链诊断（2026-08-05）

- 在 `/home/guanghui/cuda13-migration/checksum-cp1-cuda13-20260805/cukex`
  用 CUDA 13.0、SM89、`-lineinfo` 重编译独立 Sage CUKEX，并使用 CUDA 13
  compute-sanitizer 复现 illegal memory access。
- 根因定位为 host/device 第 6 个 kernel 参数 ABI 不一致：device
  `cukex_kernel` 已要求 `const uint8_t *entropy_pool`，但 Sage host 的
  `CukexChannel::launch_kernel` 和 `handshake.cpp` 仍传旧 `uint64_t rng_seed`；
  seed 数值被 GPU 当作地址，在 `dh_dev.cuh:71` 读取 `entropy[i]` 时越界。
- compute-sanitizer 首个错误位于 `cukex_compute_keypair` → `handle_init`，
  后续 stream error 719 均为该非法访问的连锁结果；它不是 CUDA 13 编译器错误。
- 实际 Hook CUKEX 源码已同步为 TRNG entropy-pool 接口。使用
  `libhook_sm_89_cuda13_after_sass_sync.so`（SHA-256
  `9179dcdf6b67df104f265158f0385406596f198b218bb0cbebb5d50c3d50c12b`）
  运行全 CUDA 13 vLLM copy 模式：integrity、TRNG、CUKEX handshake、Host/GPU
  AES key 自校验及推理全部通过。
- 同一库的 full 模式仍在 CUKEX 成功之后、首次模型 kernel
  `decrypt-on-stream` 停住，证明该剩余问题属于 cubin AES-GCM 解密/stream
  编排，不属于 CUKEX。
- 测试日志位于：
  `/home/guanghui/cuda13-migration/hook-cuda13-cukex-chain-results` 与
  `/home/guanghui/cuda13-migration/hook-cuda13-full-after-sass-results`。
- 超时测试进程已终止，当前没有残留 GPU 计算进程。原始
  `/home/guanghui/sage/cukex` 源码未修改。

### CUDA 13 原生 Hook 首次解密死锁定位（2026-08-05）

- 仅在开发副本加入可选诊断日志，未修改稳定项目：
  - `hook_cubin/hook_cubin_launch.c`；
  - `hook_main/hook_kernels.cu`；
  - 开关为 `HOOK_CUBIN_DECRYPT_TRACE=1`，默认关闭。
- 修改前文件备份位于可清理目录：
  `/home/guanghui/cuda13-migration/decrypt-trace-backup-20260805`。
- 纯 CUDA 13.0 / SM89 诊断构建保留在开发源码目录：
  - `libhook_sm_89_cuda13_decrypt_trace.so`，SHA-256
    `181585fb7787afc103e00e5ada9c18533fcf0069d847a229fc1041d7cd35e6a7`；
  - `libhook_sm_89_cuda13_decrypt_trace2.so`，SHA-256
    `a3b099e86f669bd9748d42e634ddea1eb087cce4ce42aea6f797abeab06bc7d4`；
  - `libhook_sm_89_cuda13_decrypt_trace3.so`，SHA-256
    `5cc2dca6366c1dcc39e390ce91f2bc00323a468abf79c8be46a29594ad78de94`。
- vLLM full 日志证明 integrity、TRNG、CUKEX 派生均成功；三次 slot
  `cudaMalloc`、64 个 event、slot wait、nonce/tag upload 也全部返回成功。
- 最后停点是首次 1664 字节 cubin 段的
  `kernel_gcm_singlewarp_verify`。其 `cudaFuncGetAttributes` 只打印
  `begin`、不打印 `end`；同时没有进入内部 `HOOK_cuLaunchKernel`。
  因此死锁发生在 CUDA 13 Runtime 首次解析/懒加载 Hook 自己的解密 kernel，
  尚未提交真实 Driver launch，更不是 GPU 上执行了错误 SASS。
- 触发结构为：应用 Runtime 调 Driver launch → 进入我们的 Driver hook → Hook
  在该回调里再次调用 CUDA Runtime。CUDA 13 的外层 Runtime 路径仍持有内部锁，
  内层首次 kernel 解析再次等待该锁，构成同线程 Runtime 重入死锁。
- `CUDA_MODULE_LOADING=EAGER` 对照不能直接作为绕过方案：它使 vLLM 更早在尚无
  current CUDA context 的 `cuLibraryLoadData` 阶段进入 Hook，随后
  `hook_cuda_init` 的 `cuCtxGetDevice` 失败并主动 abort；这暴露的是另一处初始化
  时序假设，不是原 full 测试的解密停点。
- 诊断日志目录（均可后续清理）：
  - `/home/guanghui/cuda13-migration/hook-cuda13-decrypt-trace-results`；
  - `/home/guanghui/cuda13-migration/hook-cuda13-decrypt-stack-results`；
  - `/home/guanghui/cuda13-migration/hook-cuda13-driver-trace-results`；
  - `/home/guanghui/cuda13-migration/hook-cuda13-eager-results`；
  - `/home/guanghui/cuda13-migration/hook-cuda13-funcattr-results`。
- 超时测试已全部终止，`nvidia-smi` 无残留计算进程。稳定库 SHA-256 仍应保持
  `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。

### CUDA 13 Driver-only 解密实验与诊断修正（2026-08-05）

- 在开发副本新增嵌入式 `decrypt_kernels.cubin`，并将 cubin AES-GCM 解密的
  allocation、copy、event、GHASH、CTR、反插桩提交改为 Driver API；开发构建未覆盖
  稳定库。
- 原先停住的 `cudaFuncGetAttributes/kernel_gcm_singlewarp_verify` 点已消失：Driver
  GHASH、CTR、decrypt stream sync、解密后的 PyTorch FillFunctor launch 与 app stream
  sync 均返回 `rc=0`，证明这些 GPU kernel 能实际执行，不是 CUDA 13 SASS 错误。
- 修复开发副本中 `HOOK_SYNC_AFTER_DECRYPT=1` 从未置 1 的诊断开关解析错误；旧代码
  只在值为 `0` 时赋 0。新增的同步日志仅用于诊断。
- 固定 Driver 工作线程实验仍未让原生 CUDA 13 full 服务继续；更严格的
  `HOOK_ENCRYPT_VLLM_ONLY=1` 对照中，第一个 PyTorch FillFunctor 没有加密、没有解密，
  真实 `cuLaunchKernel` 返回 0 后外层 Runtime 仍未继续。因此“同线程 Runtime 重入”
  只是原先第一个可见停点，不是完整根因，工作线程不是最终修复。
- ELF/未定义符号对照发现关键差异：CUDA12-compatible Hook 依赖
  `libcudart.so.12`，其 nvcc host stub 使用 `cudaLaunchKernel`；原生 CUDA 13 Hook 与
  vLLM 共用 `libcudart.so.13`，host stub 新增 `__cudaGetKernel` 并使用
  `__cudaLaunchKernel`。这说明下一步应隔离/移除 Hook 自身的 CUDA Runtime fatbin
  注册和 host stub，而不是继续修改 AES/stream 排序。
- 可清理备份与日志：
  - `/home/guanghui/cuda13-migration/driver-decrypt-backup-20260805`；
  - `/home/guanghui/cuda13-migration/hook-cuda13-driver-decrypt-*`；
  - `/home/guanghui/cuda13-migration/hook-cuda13-driver-worker-*`。
- 当前开发工作线程由 `HOOK_CUBIN_DECRYPT_WORKER=1` 显式开启，默认关闭；不得作为
  稳定版本使用。

### 移除 CUDA 13 Runtime host 注册链并完成回归（2026-08-05）

- 仅在开发副本新增 `hook_main/hook_kernels_driver_host.cpp` 和 Makefile 的 `noreg`
  目标；CUDA kernel 仍由 nvcc 生成独立 `decrypt_kernels.cubin`，但共享库的 host
  orchestration 由 g++ 编译并通过 Driver API 加载、解析和提交，不再把 Hook 自身的
  kernel 注册进应用所用的 `libcudart.so.13` 状态。
- 纯 Driver host 层已覆盖 CUKEX 后的 GPU key 初始化、cubin GHASH verify/CTR 解密、
  copy/UVA 所需的 CTR 加密与 GHASH tag、staging D2D 分配/复制/释放。首次对照发现并
  补齐了 `hook_gpu_staging_dup/free`；此前服务退出是动态链接缺符号，不是 GPU 错误。
- 构建产物：
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg.so`，
  SHA-256：`cedab29a36d36a2666cfa20e2abbd309b9a2be7c577950c97a865a94595a8ea4`。
- ELF 检查确认该库不含 `__cudaRegister*`、`__cudaGetKernel`、`__cudaLaunchKernel`、
  `__cudaInitModule`，也不含 `.nvFatBinSegment` 或 `.nv_fatbin`。CUKEX host 代码仍链接
  少量 `libcudart.so.13` 普通 API；移除的是 Hook kernel 的 host stub/fatbin 注册链，
  不是声称整个共享库完全不依赖 libcudart。
- CUDA 13 / SM89、copy 加密与 cubin 加密同时开启的 full eager 实测：
  - vLLM `0.26.0` 成功启动并完成真实推理，输出
    `Paris. It is located in the northern`；1724 次 HtoD（5.41 GiB）和 1018 次
    DtoH（218.83 MiB）被加密，加载 81 个 module，加密 8188 个 kernel
    （169.47 MiB `.text`），首次解密 88 个 meta，应用 launch 6000 次。
  - SGLang `0.5.16` 成功启动并完成真实推理，输出
    `Paris. Which of the following options correctly`；817 次 HtoD（5.19 GiB）和
    69 次 DtoH（472 B）被加密，加载 56 个 module，加密 6344 个 kernel
    （120.31 MiB `.text`），首次解密 62 个 meta，应用 launch 9603 次。
  - 两轮日志均无 `GCM tag mismatch`。测试日志和 response 位于
    `/home/guanghui/cuda13-migration/hook-cuda13-noreg-full2-results`。
- 结论：原生 CUDA 13 的旧停滞不是 SASS、CUKEX、GHASH/CTR 或单纯 stream 排序问题；
  关键冲突是 Hook 自身 nvcc host stub/fatbin 注册链与 vLLM/SGLang 共用
  `libcudart.so.13` 注册状态。移除该链后两套引擎的 full 推理均通过。
- 日志中的 `cycle perf <90%` 是现有 integrity 基准在 `CUKEX_GRID_SIZE=1`、
  `CUKEX_BLOCK_SIZE=1` 诊断配置下的性能阈值告警；密钥派生、自校验和实际推理均通过，
  不代表本次加解密失败。
- 稳定项目和稳定库未覆盖；其 SHA-256 仍为
  `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。
  回归结束后无残留 GPU 计算进程。上述 noreg 构建与测试目录当前保留，后续可清理。

### 文档结构整理（2026-08-05）

- 新增根目录 `DOCS.md`，统一说明文档阅读顺序、稳定/开发边界、实验数据目录和明文 dump 清理注意事项。
- 新增 `cuda-hook-crypto-main/UVA-current.md`，作为 mapped pinned、Managed、VMM 当前设计和最新实验结论的唯一入口；开发副本保留同步副本。
- `UVA-report.md` 明确改为历史实验日志，保留早期 dry-run、STRICT、C2 演进内容，并在顶部指向当前规范；未删除历史数据。
- 更新 `AGENTS.md`：将过期的“UVA 只观察不加密”和“三条链路”修正为当前四条链路及 UVA registry、来源追溯、shadow/write-back、页面跟踪状态。
- 更新 Hook `readme.md`：补充 `hook_uva` 文件结构、当前状态和文档导航。
- 更新 `cuda13.md`：补充 CUDA 13 Hook host 注册链根因、noreg full eager 通过范围和 CUDA Graph 尚未回归的边界。
- 本次只整理 Markdown 文档，未修改代码、构建产物、环境或测试数据，也未删除包含明文的 `.bin` 样本。

### UVA provenance 阶段 1（2026-08-05）

- 当前开发代码只保留阶段 1：allocation/mapping 事件、`creator_backtrace_id`、kernel 名、参数序号和每个 allocation 的首次 launch backtrace。
- 当前阶段 1 noreg 构建：
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/libhook_sm_89_cuda13_noreg.so`，
  SHA-256 为 `7807212eb8012d9ccc81bbd625404696dd5bccfeb44e6e4ef66f0f485df9b048`。
- vLLM 的 `buffer_utils.py` 已从
  `/home/guanghui/cuda13-migration/uva-provenance-backup-20260805/vllm/buffer_utils.py`
  恢复；当前环境没有阶段 2 的语义标签或写入拦截。
- 阶段 2/3 的临时工具已移出活动源码，保存在可清理目录：
  `/home/guanghui/cuda13-migration/provenance-stage23-historical-tools-20260805`。
- 阶段 2/3 历史实验目录仍保留在
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/provenance-vllm-*-20260805`；
  它们不是当前实现，可在不再需要历史证据时整体清理。
- 阶段 1 当前构建的 warmup 证据目录为：
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/provenance-stage1-success-20260805`。
  另有数个 readiness 边界实验目录 `provenance-stage1-*-20260805`，均未完成 HTTP 请求，可清理。
- 稳定项目及稳定库未覆盖；稳定库 SHA-256 仍为
  `17f4719e2b5a31b20e8ddd70791608160334bf8dbbabd630e85d8ce34d3b765b`。
- 本轮没有继续 CUDA 13 原生停滞诊断，也没有把该问题与 UVA provenance 修改混在一起。
# 2026-08-13 ordinary-device/copy provenance

- 修改开发副本 `hook_uva/hook_uva_observe.{c,h}`、`hook_uva/hook_uva.c`、`hook_copy/hook_copy.c`：增加 copy provenance、普通 device allocation/free registry、pointer-attribute fallback 和可选 device launch scan。未覆盖稳定库。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/device-alloc-probe-20260813-183849`：同步/异步 device allocation 生命周期 probe；不含明文 dump，可删除。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/vmm-regression-deviceobs-20260813-183930`：HOST VMM 回归；不含明文 dump，可删除。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-chat-hf-cumem-deviceprov-20260813-20260813-184213`：vLLM CuMemAllocator + copy/device provenance 主结果；JSONL 含地址、native backtrace、kernel 名和 allocation 元数据，但没有 `.bin` 明文 dump；论文数据确认后可删除。
- `/home/guanghui/LLM_test/vllm-llama2-cumem-deviceprov-20260813.log`：上述回归日志；可删除。
- 开发实验库 `source/libhook_sm_89_deviceprov.so`、`source/libhook_sm_89_copyprov.so`：可重建，不是稳定产物；确认不再复现实验后可删除。
# 2026-08-14 VMM no-copy/timeline 实验

- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-chat-hf-expandable-timeline-20260814-20260814-013600`：PyTorch expandable segments + copy/device provenance；不含 `.bin` 明文 dump，包含地址、kernel 名和 native backtrace，论文数据确认后可删除。
- `/home/guanghui/LLM_test/vllm-llama2-expandable-timeline-20260814.log`：上述实验日志，可删除。
- `/home/guanghui/LLM_test/run_expandable_deviceprov.sh`：可重建的一次性实验 wrapper，可删除。
- `/tmp/analyze_vmm_timeline.py`、`/tmp/cumem-vmm-analysis.txt`、`/tmp/expand-vmm-analysis.txt`：可重建分析脚本和摘要，重启或确认记录后可删除。
- 本轮复用 2026-08-13 CuMemAllocator 主实验，没有新增明文 snapshot。结论已写入 `UVA-current.md`。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/timeline-reports-20260814`：CuMemAllocator/expandable 的 CSV、JSONL、Markdown 时间表，共约 24 MiB；不含明文 dump，包含地址、kernel 名和 provenance，论文数据确认后可删除或重建。
- `/home/guanghui/LLM_test/HOST-VMM-cases-20260814.md`：HOST-backed VMM 开源实现调查结论，应保留。
# 2026-08-17 PCIe fail-closed 加固

- 开发源码修改位置：
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source`。
- 本轮没有创建独立的修改前源码备份；回退依据为此前开发产物/实验记录和本轮
  `build-manifest-failclosed-20260817.txt`。不要把一个不存在的
  `failclosed-backup-20260817` 当作恢复点。
- 新构建以 `libhook_sm_89_cuda13_noreg.so` 为基础，并另存带日期的不可变副本和
  build manifest；均可由源码重建，不是稳定库。
- `/tmp/failclosed-writeback*.log`、`/tmp/failclosed-hook*.log` 是 probe 日志，
  不含 UVA dump `.bin`，可删除。
- `/tmp/pinned_shadow_probe*`、`/tmp/copy_observe_probe*`、
  `/tmp/pinned-shadow-hook.log`、`/tmp/copy-observe-hook.log` 是本轮回归探针、二进制和日志；
  不含 UVA 明文 dump，可删除。
- `/tmp/pointer_alias_probe*`、`/tmp/runtime_pointer_alias_probe*`、
  `/tmp/param40_probe*`、`/tmp/*pointer-alias-hook.log`、`/tmp/param*-hook.log`、
  `/tmp/policy-*-hook.log`、`/tmp/regress-*.log` 是 alias、参数上限、策略模式与回归探针；
  不含明文 dump，可删除。
- 本轮没有覆盖 `/home/guanghui/LLM_test/cuda-hook-crypto-main/libhook_sm_89.so`。

# 2026-08-17 scanner/HtoD timing 基准

- `/tmp/scanner_bench{,.c}`、`/tmp/scanner_*.err`、`/tmp/scans_*.err`、`/tmp/scanner_repeat_*.err`：launch scanner allocation-scaling probe 和日志；不含明文 dump，可重建后删除。
- `/tmp/htod_timing_probe{,.c}`、`/tmp/htod_matrix_probe{,.c}`、`/tmp/htod_matrix*.stdout`、`/tmp/htod_matrix*.stderr`、`/tmp/htod_cuda13_smoke.*`：同步 HtoD 分阶段计时 probe 和结果。probe 的 host buffer 是合成字节序列，日志只含大小和耗时，不保存 payload，可重建后删除。
- `/home/guanghui/hook_4011955.log` 是错误使用非-primary Driver context 的失败 probe；`/home/guanghui/hook_4012704.log` 是 primary-context 成功 probe。两者不含明文，可删除。
- `HOOK_COPY_TIMING` 和 `HOOK_COPY_TIMING_VERBOSE` 只用于诊断且默认关闭。带 timing 名称的开发库可重建，不是稳定库。
- 稳定库 `/home/guanghui/LLM_test/cuda-hook-crypto-main/libhook_sm_89.so` 未覆盖。

# 2026-08-17 matrix50/interval-cache 回归

- `/tmp/roundtrip_matrix50_probe{,.c}`、`/tmp/roundtrip50_native.*`、`/tmp/roundtrip50_protected.*`：四档 HtoD/DtoH 各 50 次的基准和日志。payload 是合成数据，日志不保存 payload，可重建后删除。
- `/tmp/interval_lifecycle_probe{,.c}`、`/tmp/interval_lifecycle.*`：pinned allocation free 后 stale candidate 不再命中的索引生命周期测试，可删除。
- `/tmp/vmm_interval_probe{,.c}`、`/tmp/vmm_interval.*`：重叠 VMM reservation/mapping 分类回归，可删除。
- `/tmp/cache_*.stdout`、`/tmp/cache_*.stderr`、`/tmp/scanner_index_*.err`、`/tmp/build_interval_cache.log`、`/tmp/build_matrix50.log`：参数缓存、interval index、cap 和构建日志，可删除。
- 本轮没有覆盖稳定库，也没有产生 UVA `.bin` 明文 dump。

# 2026-08-17 multi-slot staging pool 回归

- `/tmp/pool_matrix.stdout`、`/tmp/pool_matrix.stderr`：soft/max-cached 压低到 32 MiB 的四档双向 50 次 pool grow/reuse/trim 回归；只含耗时、容量和统计，不保存 payload，可删除。
- `/tmp/pool_concurrency_probe{,.c}`、`/tmp/pool_concurrency.stdout`、`/tmp/pool_concurrency.stderr`：4 线程/4 stream/4 MiB 双向 Async 并发回归；payload 是进程内合成字节，日志不保存 payload，可重建后删除。
- `/tmp/pool_fail.stdout`、`/tmp/pool_fail.stderr`：`HOOK_POOL_EXHAUST_POLICY=fail` 的预期 OOM/fail-closed 回归，不保存 payload，可删除。
- 开发源码位于 `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source`；本轮新增 context-owned host/device staging pool，带版本名的 noreg 库可由源码重建，不是稳定库。
- 稳定库 `/home/guanghui/LLM_test/cuda-hook-crypto-main/libhook_sm_89.so` 没有覆盖；CUDA 13 nvcc host-stub/fatbin 冲突仍保持冻结。

# 2026-08-18 context fail-stop / vLLM encrypted regression

- `/tmp/context_poison_probe{,.c}`、`/tmp/context_poison.stdout`、`/tmp/context_poison.stderr`：一次 tag bit-flip 注入、first-error record 和第二次 copy fail-fast 回归；日志只有错误、slot metadata 和 backtrace，不保存 payload，可删除。
- `/tmp/poison_concurrency.stdout`、`/tmp/poison_concurrency.stderr`：无注入 4 线程/4 stream 成功路径回归，不保存 payload，可删除。
- `/tmp/analyze_vllm_pool_copy_sizes.sh`：可重建的一次性分析脚本，可删除。
- `/home/guanghui/LLM_test/run_vllm_context_pool_regression.sh`：本轮明确启用 `HOOK_ENCRYPT_COPY=1` 的可重复 vLLM wrapper，建议保留。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-context-pool-encrypted-20260818-000416`：vLLM 0.26/Llama-2-7B/CuMemAllocator/8 prompts 端到端加密回归，约 7.2 MiB；含地址、kernel 名、backtrace 和 provenance，不含 payload `.bin`。论文数据确认后可删除。
- `source/libhook_sm_89_cuda13_noreg_context_failstop_vllm_20260818.so`：带版本名的开发产物，可由源码重建，不是稳定库。

# 2026-08-18 protected-copy provenance / 默认 pool 性能复测

- `/tmp/protected_provenance_probe{,.c}`、`/tmp/protected-provenance.{out,err}`：同步/异步双向 protected-copy provenance 正确性探针和日志；payload 是进程内合成数据，日志不保存 payload，可删除。
- `/tmp/protected-prov`：probe 的 JSONL，包含应用 src/dst 地址、allocation ID、native backtrace、API、方向、大小和认证结果，不含 buffer payload；结论固化后可删除。
- `/tmp/pool-default-matrix50.{out,err}`：默认 pool 配置的四档双向 50 次性能结果和阶段统计；不保存 payload，可删除。
- `source/libhook_sm_89_cuda13_noreg_protected_provenance_poolperf_20260818.so`：带版本名的 noreg 开发产物，可由源码重建，不是稳定库。
- 本轮未覆盖稳定库，也未产生 UVA `.bin` 明文 dump；性能测试用 `HOOK_UVA_TRACK=0` 关闭 provenance/backtrace/观察输出。

# 2026-08-18 CUKEX 1×1 对照 / noreg release 结构

- `/tmp/cukex-1x1.{out,err}`：`CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` 诊断对照；记录 init 约 196 ms、wall 0.41 s 和 `cycle perf=0.0%`，不含 payload，可删除。该配置不是正式完整性覆盖配置。
- `source/build/sm_89/cuda13-noreg/`：`make ... noreg-release` 生成的开发发布目录，包含可重建 `.so`、`SHA256SUMS` 和 `BUILD-INFO.txt`。`make clean` 故意保留它；确认不需要后用明确的 `make GPU_ARCH=sm_89 clean-release` 清理。
- Makefile/readme/UVA-current 已明确 CUDA 13 推荐入口是 `noreg-release`，普通 `all` 保留为历史/非 CUDA 13 路径。稳定库仍不属于该目录，也不会被 build target 覆盖。

# 2026-08-18 out-of-place HtoD / copy surface 回归

- `/tmp/roundtrip_matrix50_rounds_probe{,.c}`、`/tmp/rounds-old.out`、`/tmp/rounds-pool.out`、`/tmp/rounds-current.out`：A/B/C 三代 HtoD/DtoH、三轮、每档每方向 50 次基准；payload 为进程内合成数据，输出只含耗时，可在结论固化后删除。
- `/tmp/outofplace-matrix50.*`、`/tmp/outofplace-concurrency.*`：out-of-place AES 分阶段和 4 线程/4 stream 回归日志；不保存 payload，可删除。
- `/tmp/copy_surface_probe{,.c}`、`/tmp/copy-surface-final.{out,err}`：Driver generic/2D/3D/array fail-closed 回归，可删除。
- `/tmp/runtime_copy_surface_probe{,.cu}`、`/tmp/runtime_copy_surface_probe_legacy`、`/tmp/runtime_copy_surface_probe_perthread`、`/tmp/runtime-current.{out,err}`：Runtime legacy/per-thread default stream 的 sync/async/PTDS/PTSZ/2D 回归，可删除。
- 本轮所有性能和功能探针使用 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1`；这是测试配置。稳定库未覆盖，HOST-backed VMM direct PCIe 保护未实现。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-context-pool-encrypted-20260818-014147`：最终 out-of-place/copy-surface 产物的 vLLM 8-prompt `1×1` 回归；含地址、kernel/backtrace/provenance，不含 payload dump，结论固化后可删除。

# 2026-08-18 native-like Async 回归

- `/tmp/async_semantics_probe{,.c}`、`/tmp/async-{stream,event,context,query}.*`：64 MiB Async submission 与四类 completion boundary probe；payload 为进程内合成数据，日志不保存内容，可删除。
- `/tmp/async-hfail*`、`/tmp/async-dfail*`：HtoD/DtoH tag mismatch 注入。HtoD raw bypass 只用于确认 device 目标保留密文；DtoH 检查应用目标仍为哨兵值。日志不保存 payload，可删除。
- `/tmp/async-concurrency.*`：4 线程/4 stream/160 pending operation 回归，可删除。
- `/tmp/async-build*.log`、`/tmp/async-v*.{out,err}`、`/tmp/async-ptds.*`：迭代构建、Runtime legacy/PTDS/PTSZ 回归日志，可删除。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-observe/vllm-llama2-context-pool-encrypted-20260818-030958`：native-like Async 最终 vLLM 回归；含 provenance/address/backtrace，不含 payload dump，论文结论固化后可删除。

# 2026-08-18 多模型/双引擎/CUDA Graph 回归

- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix/`：可复用的 server/client harness；源码，无敏感 payload，保留。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-results-20260818/`：两模型 × vLLM/SGLang × eager/Graph 的 15 次顺序、长 prompt、4 并发结果；保存合成 prompt 的模型输出前缀、server/hook 日志和 stats，不含 UVA 明文 dump。结论固化后可删除。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-baseline-20260818/`：无 Hook 的 vLLM R1-Qwen eager/Graph 性能归因对照；不含敏感数据，结论固化后可删除。
- `engine-matrix-native-async-20260818.md`：矩阵汇总与边界，保留。

# 2026-08-18 默认 pool 2 GiB 修复

- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-default-pool-20260818/`：移除全部 `HOOK_POOL_*` 覆盖后的两模型 × 双引擎 × eager/Graph 八组复验；不含 UVA 明文 dump，结论固化后可删除。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/engine-matrix-pool-negative-20260818/`：显式 hard=1024 MiB 的预期 fail-closed 负向测试；不含 payload dump，可删除。
- `/tmp/pool-default-{stream,event,context,query,runtime,concurrency,poison}.{out,err}`：async completion、Runtime、并发和 tag mismatch 回归日志；不含保存的 payload，可删除。
- `libhook_sm_89_cuda13_noreg_pool_default_2g_20260818.so`、`build-manifest-pool-default-2g-20260818.txt`：本轮版本化发布产物与构建清单，保留。

# 2026-08-18 CUDA Graph memcpy PCIe 保护

- `/tmp/graph-copy-final-probes/`：direct/capture replay、HtoD/DtoH tag mismatch 和
  fail-closed negative probe 日志；payload 只存在于 probe 进程内，日志不保存数据，可重建后删除。
- `/tmp/graph_memcpy_probe*`、`/tmp/graph_capture_memcpy_probe*`、
  `/tmp/graph_memcpy_fault_probe*`、`/tmp/graph_memcpy_negative_probe*`：可重建的 probe
  源码/二进制，可删除。仓库内 `tools/graph_*probe.c` 是保留的复现源码。
- `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/graph-copy-model-regression-20260818/`：
  vLLM/SGLang Graph 模式模型回归；包含合成 prompt 输出、hook stats、地址/kernel 元数据，
  不含 UVA payload `.bin`，结论固化后可删除。
- `build-manifest-graph-copy-20260818.txt` 和
  `graph-memcpy-protection-20260818.md`：最终构建/实验结论，保留。
- 稳定库 `/home/guanghui/LLM_test/cuda-hook-crypto-main/libhook_sm_89.so` 未覆盖；
  CUDA 13 host-stub/fatbin 冲突仍冻结。

# 2026-08-18 Graph kernel direct-pointer PCIe 覆盖文档补充

- 更新 `graph-memcpy-protection-20260818.md`：区分 Graph memcpy node 与 Graph kernel
  直接访问 mapped pinned/HOST-backed VMM/Managed，增加当前覆盖矩阵、分阶段保护方案和
  probe/真实模型验证矩阵。
- 更新 `UVA-current.md`：明确 `Graph PCIe memcpy node=0` 不能排除 kernel-direct PCIe，
  当前 Graph kernel 参数尚未进入 UVA scanner/protection。
- 本次仅修改 Markdown，没有修改源码、重新构建 `.so` 或生成新的 payload/实验目录；现有
  noreg 构建 SHA-256 保持不变。

# 2026-08-18 Graph kernel UVA 扫描/fail-closed 实现与回归

- 修改当前开发源码与 Git 工作树：Graph instantiate 递归扫描 kernel 参数，新增
  `[UVA-GRAPH-KERNEL-ARG]`/JSONL provenance、first-replay backtrace、Graph-UVA 统一 stats。
- 覆盖 `cuGraphKernelNodeSetParams{,_v2}`、`cuGraphExecKernelNodeSetParams{,_v2}`、
  `cuGraphExecUpdate{,_v2}` 的重新扫描/观察计划替换；保护模式对尚无透明 shadow 的
  mapped/Managed/HOST-VMM direct pointer 返回 801，无明文 fallback。
- 修复真实 CUDA Runtime Graph 进入 Driver wrapper 时因外层 `g_in_hook=1` 跳过生命周期的
  缺陷，改为独立 Graph TLS recursion guard，并保存/恢复外层状态。
- 新增 `tools/graph_uva_direct_probe.c`、`tools/graph_uva_update_probe.c`。mapped、Managed、
  HOST_NUMA VMM direct probe 和 node-set/exec-set/exec-update 正向验证均通过；保护模式负向
  验证全部按预期返回 801。
- 真实 R1-Distill-Qwen-7B-AWQ Graph 回归：vLLM 15 顺序 + 长 prompt + 4 并发通过，扫描
  2891 个 Graph kernel node/8729 个 pointer candidate；SGLang 同一 workload 通过，扫描
  1468/2451；两者 `unscannable=0`，mapped/Managed/HOST-VMM 命中均为 0。
- 当前开发发布产物：
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/source/build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so`，
  SHA-256 `cc01e6f83257e30e33851f4abee9598355430a887e5dc30be60363920f347a0f`；
  ELF 仍无 nvcc Runtime registration symbols，稳定库未覆盖。
- `/tmp` 下 probe 可执行文件、stdout/stderr 和临时 runner 脚本均为可重建实验产物；未自动
  删除。模型回归证据保留在
  `/home/guanghui/cuda13-migration/hook-observe-dev-20260804/graph-uva-model-regression-20260818`。
- 新增 Git 跟踪候选 `CURRENT-HANDOFF.md`，并在
  `/home/guanghui/LLM_test/CURRENT-HANDOFF.md` 建立指向它的符号链接，作为新对话唯一转接
  入口；文件不含 payload、token 或私钥，应长期保留并随实质性变更更新。
