# Extended implementation reference

> [!IMPORTANT]
> This document preserves the detailed implementation notes and full environment-variable
> reference from the former project README. For current status and public navigation, start
> with [`README.md`](../README.md); for UVA/Graph correctness boundaries, the current-state
> documents linked there take precedence.

> 文档导航：工作区入口见 `../DOCS.md`；UVA 当前设计见 `UVA-current.md`；`UVA-report.md` 保留历史实验过程。涉及 mapped pinned、Managed、VMM、shadow、write-back 时不要只依据历史报告的早期章节。

> CUDA 13 noreg 开发版已覆盖 CUDA Graph 内的一维 linear PCIe memcpy node：安全的
> root HtoD/leaf DtoH 进入 staging + authenticated-copy 路径，其余当前无法保持依赖
> 语义的 PCIe Graph 形态 fail-closed。direct/capture replay、参数更新、双向认证失败及
> vLLM/SGLang Graph 回归见 `graph-memcpy-protection-20260818.md`。

## 文件结构

```bash
├── aes/                          # AES-GCM-128 加解密实现（设备端）
│   └── aes_gcm_128/
│       ├── device_aes_gcm.cu
│       └── device_aes_gcm.cuh
│
├── cukex/                        # 密钥协商核心模块
│   ├── device/                   # 设备端内核代码
│   │   ├── cukex_kernel.cu       # 主内核入口
│   │   └── modules/              # 加密原语模块
│   │       ├── auth_dev.cuh      # 认证
│   │       ├── codec_dev.cuh     # 编解码
│   │       ├── dh_dev.cuh        # Diffie-Hellman
│   │       ├── hash_dev.cuh      # 哈希
│   │       ├── kdf_dev.cuh       # 密钥派生
│   │       └── rng_dev.cuh       # 随机数生成
│   ├── host/                     # 主机端控制逻辑
│   │   ├── handshake.cpp/h       # 握手协议
│   │   ├── channel.cpp/h         # 安全通道
│   │   ├── auth_host.cpp/h       # 主机认证
│   │   ├── codec_host.cpp/h      # 主机编解码
│   │   ├── crypto_host.cpp/h     # 主机加密
│   │   └── host_common.h         # 公共定义
│   ├── include/                  # 公共头文件
│   │   ├── cukex_config.h
│   │   ├── cukex_protocol.h
│   │   └── cukex_wire.h
│   └── third_party/              # 第三方依赖
│       ├── cgbn/                 # 大整数运算库 (CGBN)
│       │   ├── cgbn.h            # 主头文件
│       │   ├── cgbn_cuda.h       # CUDA 后端
│       │   ├── cgbn_cpu.h        # CPU 后端
│       │   ├── cgbn_mpz.h        # GMP 兼容层
│       │   ├── cgbn.cu           # 主实现
│       │   ├── arith/            # 算术运算
│       │   ├── core/             # 核心算法（乘法、除法、Montgomery等）
│       │   └── impl_cuda.cu      # CUDA 底层实现
│       └── sha256/               # SHA-256 实现
│           ├── sha256.cu
│           └── sha256.cuh
│
├── hook_cubin/                   # Cubin 加载拦截模块
│   ├── hook_cubin_load.c/h       # Cubin 加载
│   ├── hook_cubin_launch.c/h     # Kernel 启动
│   ├── hook_cubin_parser.c/h     # Cubin 解析
│   ├── hook_cubin_patch.c/h      # Cubin 补丁
│   ├── hook_cubin_meta.c/h       # 元数据管理
│   ├── hook_cubin_jit.c/h        # JIT 编译
│   └── hook_fatbin_decompress.c/h # Fatbin 解压缩
│
├── hook_copy/                    # 数据拷贝拦截模块
│   ├── hook_copy.c
│   └── hook_copy.h
│
├── hook_uva/                     # UVA / Managed / VMM 观测与保护
│   ├── hook_uva.c/h              # API hook、launch scanner、shadow/write-back
│   ├── hook_uva_observe.c/h      # allocation/mapping registry 与可选 dump
│   └── hook_uva_page.c/h         # page-isolated shadow dirty tracking
│
├── hook_main/                    # 主框架 & 工具入口
│   ├── hook_main.c               # 主入口
│   ├── hook_dispatch.c/h         # 调度分发
│   ├── hook_common.c/h           # 公共工具函数
│   ├── hook_dbg.c/h              # 调试辅助
│   ├── hook_cukex_primitive.cpp  # CUKEX 原语绑定
│   ├── hook_kernels.cu           # 测试/辅助内核
│   └── hook.ld                   # 链接脚本
│
├── Integrity_verification/       # 完整性验证工具集
│   ├── integrity.cpp/h           # 主验证逻辑
│   ├── opcode_discovery.py       # 操作码发现
│   ├── instr_gen_addshift.py     # 指令生成
│   ├── sass_compiler.py          # SASS 编译器
│   ├── dumper.cu                 # 内核 dumper
│   ├── patch_cubin.sh            # Cubin 补丁脚本
│   └── __pycache__/              # Python 缓存
│
├── Makefile                      # 主构建文件
└── README.md                     # 项目说明
```

### 目录概览

| 模块 | 路径 | 职责 |
| --- | --- | --- |
| 主干实现 | `hook_main/` | 工具主入口与核心逻辑：调度、内核、调试、原语封装 |
| 数据 copy 拦截 | `hook_copy/` | 数据 copy 链路的拦截代码 |
| cubin 加载拦截 | `hook_cubin/` | cubin 加载链路的拦截：解析、加载、JIT、patch、启动、fatbin 解压 |
| UVA/UM/VMM | `hook_uva/` | mapped/Managed/VMM 生命周期、caller 追溯、kernel 参数关联和可选 shadow 保护 |
| 密钥协商 | `cukex/` | 密钥协商（handshake / KDF / DH / 认证）的 host 与 device 逻辑 |
| 加解密算法 | `aes/` | 加解密链路使用的 AES-GCM-128 算法 |
| 完整性验证 | `Integrity_verification/` | 完整性验证逻辑：opcode 发现、SASS 编译、cubin patch |

### UVA 当前状态

- 默认观测 registry 独立于 `HOOK_UVA_ENCRYPT`，不会因关闭保护而丢失 allocation/mapping 生命周期。
- `HOOK_UVA_BACKTRACE=1` 记录各 UVA API 的 native caller；launch scanner 将指针参数关联到 allocation ID、kind 和 offset。
- `HOOK_UVA_ENCRYPT=1` 才启用 shadow、GPU decrypt、kernel 参数替换和 write-back；`HOOK_UVA_PAGE_TRACK=1` 是额外的 dirty tracking 优化。
- 明文 dump 默认关闭，只在显式设置 `HOOK_UVA_DUMP_DIR` 时写入独立文件。
- 最新真实 workload：vLLM 0.26 有 156 个 mapped pinned 参数命中；SGLang 0.5.16 的 mapped、Managed、VMM 命中均为 0。完整数字和已知缺口见 `UVA-current.md`。





## 编译

CUDA 13 当前推荐使用纯 Driver host 的 noreg 构建。不要把普通 `all` 目标生成的
nvcc host-stub/fatbin 注册链与已冻结的 CUDA 13 Runtime 冲突问题混在一起：

```bash
make CUDA_HOME=/usr/local/cuda-13.0 GPU_ARCH=sm_89 noreg-release
```

该目标先生成兼容旧脚本的根目录产物
`libhook_sm_89_cuda13_noreg.so`，检查 ELF 中不存在
`__cudaRegisterFunction`、`__cudaRegisterFatBinary` 和 `__cudaGetKernel`，然后发布到：

```text
build/sm_89/cuda13-noreg/
├── libhook_sm_89_cuda13_noreg.so
├── SHA256SUMS
└── BUILD-INFO.txt
```

`make clean` 只清理编译中间产物，不删除上述已发布文件；如需清理必须显式运行
`make GPU_ARCH=sm_89 clean-release`。稳定库
`/home/guanghui/LLM_test/cuda-hook-crypto-main/libhook_sm_89.so` 不属于该构建目录，
任何开发目标都不会覆盖它。

普通 `make all`/`libhook_sm_xx.so` 仍保留给非 CUDA 13 路径和历史实验，当前不是
CUDA 13 vLLM 回归的推荐入口。

### 使用

通过 `LD_PRELOAD` 将本库注入目标 CUDA 应用：

```bash
LD_PRELOAD=./libhook_sm_xx.so <用户程序>
```

### 环境变量参考

本工具的行为完全由环境变量控制。下表汇总所有受支持的变量，按功能分组。

约定：
- **布尔（严格）**：`env_bool` 解析，`1` / `true` / `yes` / `on`（大小写不敏感）为真，其余为假。
- **布尔（宽松）**：`env_flag_loose` 解析，**存在且首字符非 `0`** 即为真（注意 `off` / `false` 也会被判为真）。诊断类开关多用此规则。
- **仅显示**：该变量由对应模块内部自行 `getenv` 生效，`load_config` 不落地；SUMMARY 中打印仅为回显原始值，方便核对。


#### 主控开关

| 变量 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `HOOK_PASSTHROUGH` | 布尔（严格） | `false` |  总开关。开启后所有拦截透传，等价于不注入。部分诊断开关需与之配合。 |
| `HOOK_INERT` | 首字符 `1` | off |  加载 `.so` 但不注册任何 hook，仅用于验证注入链路是否成功。 |

#### 模块开关

| 变量 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `HOOK_ENABLE_COPY` | 布尔（严格） | `true` |  是否拦截数据 copy 链路（cuMemcpy 系列）。 |
| `HOOK_ENABLE_CUBIN` | 布尔（严格） | `true` |  是否拦截 cubin 加载链路（cuModuleLoad / cuLibraryLoad 系列）。 |
| `HOOK_ENCRYPT_COPY` | 布尔（严格） | `true` |  copy 链路是否实际执行 GCM 加解密（拦截与否由 ENABLE 决定）。 |
| `HOOK_ENCRYPT_CUBIN` | 布尔（严格） | `true` |  cubin 链路是否实际执行 GCM 加解密。 |
| `HOOK_ENCRYPT_VLLM_ONLY` | 布尔（严格） | `false` |  仅加密 `_ZN4vllm` 前缀的 kernel；`0` = 全部加密。 |
| `HOOK_TARGET_SM` | 整数 | `0` |  目标 SM 架构（如 `89`）；`0` = 不过滤。 |

#### 日志

| 变量 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `HOOK_LOG_LEVEL` | 枚举 | `WARN` |  日志等级：`ERROR` / `WARN` / `INFO` / `DEBUG`。 |
| `HOOK_LOG_MODULES` | 位掩码 | 全部 |  模块位 mask：`COMMON=0x01`、`COPY=0x02`、`CUBIN=0x04`、`ALL=0x07`。 |
| `HOOK_LOG_FILE` | 字符串 | 每进程文件 |  `stderr` / `-` = 仅 stderr；`auto` = per-thread 文件；`<path>` = 指定文件；未设 = `./hook_<pid>.log`。 |
| `HOOK_STATS_DIR` | 路径 | `./` |  SIGUSR1 触发的 stats dump 输出目录；空 = 当前工作目录。 |
| `HOOK_POOL_SOFT_BUDGET_MB` | MiB | `512` | 每个 CUDA context 的 host pinned pool 与 device staging pool 软上限；完成释放时若超过此值，优先 trim 空闲 slot。 |
| `HOOK_POOL_HARD_BUDGET_MB` | MiB | `2048` | 每个资源域的并发已分配+预留硬上限；不是启动时预分配。超过后 fail-closed。 |
| `HOOK_POOL_MAX_CACHED_SINGLE_MB` | MiB | `128` | 大于此值的 slot 标为 transient，确认操作完成后立即释放，不长期缓存。 |
| `HOOK_POOL_EXHAUST_POLICY` | `grow` / `fail` | `grow` | `grow` 在 hard budget 内按需增加 slot；`fail` 除冷启动首 slot 外不增长，用于容量诊断。 |

#### Dispatch / dlsym 行为开关

> 由 dispatch 模块内部各自 `getenv`，多数仅在首次命中时打一行日志。均为**仅显示**性质进入 SUMMARY。判定规则：首字符 `1` 生效。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HOOK_NO_REG_REPLACE` | off |  需配合 `HOOK_PASSTHROUGH=1`；跳过注册表符号替换。 |
| `HOOK_NO_CGPA_REPLACE` | off |  不替换 `cuGetProcAddress` 自身；会漏掉后续 libcuda 内部派发。 |
| `HOOK_DLSYM_PASSTHRU` | off |  `dlsym` 完全透明，全不拦截；排障用。 |
| `HOOK_DLSYM_PT_CGPA` | off |  仅让 `cuGetProcAddress*` 经 `dlsym` 透传。 |
| `HOOK_DLSYM_MINIMAL` | off |  dlsym 最小拦截模式；未在已提供源码中引用，可能已废弃。 |

#### cubin 诊断 / 修正

> 诊断用途，多数很慢，仅调试时开启。

| 变量 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `HOOK_FIX_GPU_TEXT` | 布尔（宽松） | off |  load 后修复 driver 改写的 `.text`；慢，仅调试。 |
| `HOOK_DIFF_LOAD_NOENCRYPT` | 布尔（宽松） | off |  不加密，load 后比对明文。**旧名 `HOOK_DIFF_RELOC`**，仍兼容。 |
| `HOOK_DIFF_RELOC` | 布尔（宽松） | off |  `HOOK_DIFF_LOAD_NOENCRYPT` 的旧名别名，两者任一生效即算数。 |
| `HOOK_DIFF_BEFORE_LAUNCH_NOENCRYPT` | 布尔（宽松） | off |  不加密，launch 前比对明文。 |
| `HOOK_DEBUG_DIFF` | 布尔（宽松） | off |  launch 时 dump + diff GPU 字节；很慢，仅调试。 |
| `HOOK_SYNC_AFTER_DECRYPT` | 首字符 `1` | off |  解密后强制同步；未在已提供源码中出现，推测由 cubin launch 读取。 |

#### DUMP 系列（离线反汇编 / 逐字节比对）

> 存储原始字符串值，实际生效判定在各模块内部完成。

| 变量 | 说明 |
| --- | --- |
| `HOOK_DUMP_KERNEL_MATCH` |  精确全名匹配；需与 `HOOK_DUMP_DIR` 同时非空才生效，生效则 load 时把整份明文 fatbin 写盘。 |
| `HOOK_DUMP_DIR` |  上述 dump 的输出目录；空 = 不生效。 |
| `HOOK_DUMP_FUNC` |  精确全名（支持 `HOOK_DUMP_FUNC_<i>` 多条，`i` 从 0 递增）；配合 `HOOK_DUMP_OFF_<i>` / `HOOK_DUMP_LEN_<i>` 做 GPU `.text` 与 host 逐 16B diff。 |
| `HOOK_DUMP_OFF` |  dump 偏移（原始字符串，不在 `load_config` 解析）。 |
| `HOOK_DUMP_LEN` |  dump 长度（原始字符串，不在 `load_config` 解析）。 |
| `HOOK_DUMP_WHEN` |  `launch` = 首次 launch 抓 after（默认）；`load` = load 阶段抓。 |
| `HOOK_DUMP_V2_PATH` |  dump v2 路径；默认空。 |

#### CUKEX（密钥协商 / 完整性校验）

> 由 cukex 模块读取；SUMMARY 中为回显。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `CUKEX_GRID_SIZE` | `-1`（自动） |  原语完整性校验的 GPU grid 维度。 |
| `CUKEX_BLOCK_SIZE` | `-1`（自动） |  原语完整性校验的 GPU block 维度。 |
| `CUKEX_VERIFY_KEY` | off |  完整性计算结束后CPU侧和GPU交换结果检验是否正确 |
| `CUKEX_HS_LOG` | off |  打印握手 / 密钥协商过程日志；|

`CUKEX_GRID_SIZE=1`、`CUKEX_BLOCK_SIZE=1` 仅用于诊断。它只执行一条 checksum
轨迹，虽然能把本机一次初始化从约 134 秒降到约 0.2 秒，但完整性覆盖模型会报告
`cycle perf` 接近 0%，而且独立内存轨迹数量也大幅减少，不可当作正式保护配置。
`cycle perf` 是占用率/周期效率估计，不是覆盖率本身；低覆盖结论来自算法只剩一条
轨迹。这里的 grid/block 控制的是完整性
checksum kernel；`hook_cuda_init` 最后用于展开 16 字节 AES key material 的
`gpu_init_keymat<<<1,1>>>` 是另一个很小的 kernel，不是两分钟延迟的来源。

auto 配置的主要启动成本来自 CPU reference checksum：GPU 的每条校验轨迹包含固定
100,000 轮状态机，CPU 还要重演全部并行轨迹以得到独立参考 checksum。该工作只在
进程第一次受保护 copy 时执行一次，但目前仍是生产启动延迟，需要单独优化。


## 功能实现

### 主要逻辑

本工具是一个对 CUDA 应用**透明**的用户态拦截库，无需重新编译或修改应用即可生效。其拦截能力基于 glibc 的动态链接设施（`dlsym` / `dlfcn`）与 `LD_PRELOAD` 机制实现。

工作原理是：借助 `LD_PRELOAD`，本库导出的 `dlsym`、`cuGetProcAddress`、`cuGetProcAddress_v2` 等符号会**优先于** libc / libcuda 的同名函数被解析到。无论应用是通过 `dlsym` 直接查询，还是经由 libcuda 内部的 `cuGetProcAddress` 派发来获取 CUDA Driver API 函数指针，都会被路由到本库维护的符号注册表；命中注册表的符号会被替换为对应的 hook 函数，从而让应用在无感知的情况下调用到经过改写的 API。

### 密钥模型

加解密所需的密钥以**进程为单位**建立，采用惰性初始化：仅在进程内第一次触发加解密逻辑时，才检查并建立密钥。之所以以进程为粒度，是因为同一进程内的多个线程共享同一个 CUDA Context，因此让全进程复用同一个基础密钥、并由其统一派生，既满足了同一 Context 下密文互通的需求，也避免了跨线程的密钥协调开销。

为保证多线程并发下的安全，密钥的一次性初始化由互斥锁保护（只初始化一次），而每次加解密调用所需的 nonce 则通过「每进程随机前缀 + 全局原子递增计数器」派生，确保同一密钥下各次调用的 nonce 在全进程范围内唯一、不重复。

### 拦截链路

基于建立的密钥，本工具拦截以下两类 CPU–GPU 数据交换路径，实现 GPU 侧与 CPU 侧之间的密文安全通信：

- **数据 copy 链路（cuMemcpy 系列）**：拦截 HtoD / DtoH 传输，在数据跨越 CPU–GPU 边界时完成加解密。
- **cubin 加载链路（cuModuleLoad / cuLibraryLoad 系列）**：拦截 kernel 二进制的加载，对 kernel 代码进行加解密，并在 launch 前后配合完成解密与还原。



## 完整性验证+密钥派生原语

该部分将GPU侧cubin加载的代码的完整性与密钥派生绑定为不可分割的原语。为后续的copy/cubin链路加解密提供密钥。如果，关键代码段被修改会导致派生出的密钥不正确，从而使进程终止。
```
应用首次触发 GPU 加解密
        │
        ▼

    hook_cuda_init()  
        │
        ▼
  ├─ cukex_derive_key()     [hook_cukex_primitive.cpp]  ← 原语主体
  │     ├─ 步骤1: run_integrity_checksum_with_modules()  [integrity.cpp]
  │     └─ 步骤2: cukex_establish_session()              [cukex/host]

        │
        ▼

 gpu_init_keymat<<<1,1>>>  在 GPU 上展开轮密钥 + H 幂
```
### 完整性验证设计

完整性验证过程占满GPU， 同一进程只运行一次，不同进程排队运行，触发采用惰性触发。

该过程的核心步骤如下：

1. 对完整性验证cubin 和 密钥协商cubin 解析ELF 布局（`.text` 节、符号、常量段）。通过get_func_addr 函数解析代码段目标函数在GPU上的实际位置.

2. 完整性验证程序被设计为一次执行可以检测四个显存区域,这里设计为检测完整性验证cubin (cuda_src_ptx_patched.cubin)的代码段, 密钥协商cubin (cukex_kernel.cubin) 的代码段和两个常量段

3. CPU侧以随机种子初始化 `State`, 在 GPU 上启动 `checksum_kernel` 计算校验和；grid/block 维度可由 `CUKEX_GRID_SIZE` / `CUKEX_BLOCK_SIZE` 覆盖，未设则自动选（`cuOccupancyMaxPotentialBlockSize`）。

4. CPU侧Verifer通过主 cubin 提供的 `copy_gpu_mem` kernel 把各段 dump 回 host，交给 CPU 参考实现 `checksum_kernel_reference()` 算出对照值。

5. 该过程计算出三种数据:GPU 上的 checksum（独立 4 字节显存，host 全程不读其内容，作为握手的 GPU 侧输入）、CPU 参考 checksum（host 侧握手输入）、以及 GPU 段计时+周期数(预留度量)。注意 CPU 与 GPU 两个 checksum **不互相比对**——它们分别作为握手两侧的输入，由握手协议隐式校验一致性。

#### 进程和线程设计

原语占满 GPU，且「一台机器同一时刻只应有一个进程在跑它」，因此有三层不同粒度的互斥：

- **进程间互斥 —— `flock(/tmp/cukex_primitive.lock)`**：全机同一时刻只允许一个进程跑原语。后到的进程在此阻塞等待，前一个跑完后各自派生各自独立的密钥。打开或加锁失败按不可恢复处理，直接 abort。这一层在 `hook_cukex_primitive.cpp` 内。
- **进程内单次 —— `g_init_mutex` + `g_initialized`（双检锁）**：在 `hook_cuda_init` 里。多线程并发首次调用时，只有一个线程真正跑原语，其余等待后直接复用缓存结果；已初始化的快速路径无锁返回。
- **防递归 —— thread-local `g_in_hook = 1`**：原语内部自己会调用 `cuModuleLoadData` / `cudaMalloc` / `cuMemcpy` / `cuLaunchKernel`，这些又都是本库 hook 的目标。进入原语前把线程局部的 `g_in_hook` 置 1，本库的 load / copy / launch hook 就把这些调用识别为「自己人」而 passthrough，既不加密也不递归重入；退出时恢复原值。


### 密钥派生

密钥派生的核心逻辑是 host↔device 的四步 Diffie-Hellman 握手：host 侧（CPU，OpenSSL 大数运算）与 device 侧（GPU，CGBN 大数运算）各自独立生成密钥对、交换公钥、各自算出同一个共享密钥，再各自派生出同值的 AES-128 主密钥。完整性校验和（checksum）被编织进握手的哈希链与 HMAC，使得 cubin 一旦被篡改，双方就派生不出一致的密钥。

#### 代码对应

| host | CPU（`handshake.cpp` 等） | OpenSSL BIGNUM | OpenSSL（SHA256/HMAC/DH/RAND） | 发起 4 步请求、验证每步应答 |
| device | GPU（`cukex_kernel.cu`） | CGBN | 设备端 SHA256/HMAC/DH 实现 | 生成 device 密钥对、逐步应答 |


设备和主机侧的通信采用`CukexCommQueue`（`cukex_wire.h`）——一块 host/device 共享的内存.host 写 `DeviceData` 段、device 写 `HostData` 段，靠一个 `status` 字段（`SLOT_HOST_REQ` / `SLOT_DEVICE_RSP`）做握手同步。消息编码是三层结构：TLV（type-length-value）→ CommMessage（带 15 字节头）→ 具体 step 请求（`codec_host.cpp`）。

#### 四步握手逻辑

1. STEP1  协商公共参数.

- **CPU → GPU**：prime、prime_hash、generator。
- **GPU → CPU**：generator_hash、随机 `Dn0`（GPU 用熵池里的 nonce 生成）。

host 侧（`auth_host.cpp`）：
- `Hn1 = host_pub`（DH 公钥本身）
- `Hn2 = SHA256(Hn1)`
- `Hn3 = SHA256(Hn2)`


2. STEP2  第一道 checksum 校验点

- **CPU → GPU**：`H(Dn0)` + 自己链条最深的 `Hn3`。
- **GPU → CPU**：`mac = HMAC(checksum, Dn3)` + device 链的下一环。

CPU 用自己持有的 checksum 重算 `HMAC(checksum, Dn3)` 并比对——**若 CPU 与 GPU 的 checksum 不一致（即 cubin 被篡改导致 GPU 端 checksum 变化），握手中止**。

3. STEP3  交付 device 公钥

- **CPU → GPU**：`Hn2`。
- **GPU → CPU**：`Dn2` + `mac = HMAC(Dn1, device_pub)` + device 公钥。


GPU 先校验 CPU 链连贯（`SHA256(Hn2)==Hn3`）才应答；CPU 收到后验证 `SHA256(Dn2)==Dn3`，存下 device 公钥与该 HMAC 待下一步校验。

4. STEP4  密钥交换完成

- **CPU → GPU**：`Hn1`（即 CPU 公钥本身）。
- **GPU → CPU**：device_nonce + `confirm_mac`。

CPU 侧用 checksum + device_nonce 重算 `Dn1_re`，验 `SHA256²(Dn1_re) == Dn3`；用 `Dn1_re` 验上一步存下的 `HMAC(Dn1, device_pub)`；计算共享密钥 `shared = device_pub^host_priv mod p`（`host_dh_compute_shared`），再 `aes128_key = SHA256(shared) 前 16 字节`（`host_derive_aes128_key`）。

GPU侧对称逻辑：收到 CPU 公钥后算 `shared = host_pub^priv mod p`，派生同样的 `aes128_key`，把 priv/pub/aes_key 写进 caller 提供的三块 GPU buffer，并额外算出确认 MAC，回复后 kernel 退出。

`confirm_mac = HMAC(K_confirm, checksum)`，其中 `K_confirm = SHA256(shared ‖ 0x01)` 是一个独立的确认子密钥（非主 AES 密钥）。CPU 用**自己独立算出的 shared** 复算 `K_confirm` 与该 MAC 并比对。一致，就证明 CPU 与 GPU 各自独立计算的 shared 完全相同——即双方派生的 AES-128 主密钥必然一致。

## copy 链路逻辑


### 拦截API



| 方向 | 同步 | 异步 |
| --- | --- | --- |
| HtoD | `cuMemcpyHtoD_v2` (+`_ptds`) | `cuMemcpyHtoDAsync_v2` (+`_ptsz`) |
| DtoH | `cuMemcpyDtoH_v2` (+`_ptds`) | `cuMemcpyDtoHAsync_v2` (+`_ptsz`) |
| 通用 | `cuMemcpy` (+`_ptds`) | `cuMemcpyAsync` (+`_ptsz`) |


#### HtoD：CPU 加密 → GPU 解密

```
应用 src (明文, CPU)
   │  malloc tmp; memcpy(src→tmp)
   ▼
CPU: AES-GCM 加密 tmp (in-place) ── 产出 tag
   │  real_cuMemcpyHtoD(dst ← tmp)   密文过总线
   ▼
GPU dst (密文)
   │  hook_gpu_gcm_decrypt_stream(dst, nonce, tag)  在 GPU 上原地解密
   ▼
GPU dst (明文) ── cuStreamSynchronize(NULL) 等解密完成 → 返回应用
```

异步 `cuMemcpyHtoDAsync_v2`：密后的密文写进 pinned slot、发起异步 H2D、再在**同一条应用流**上排入 GPU 解密 kernel，然后 `cuEventRecord` 记一个 event 标记该 slot 何时可回收，函数**立即返回**，不阻塞应用。真正的完成由应用后续在该流上的操作或同步点保证。


##### CPU 侧 pinned ring buffer

该buffer 是线程局部的。每线程 4 个 slot 轮转。每个 slot 含一块 `cuMemHostAlloc` 的 pinned 内存、一个 `CUevent`、以及该次的 nonce/tag。用 pinned 内存是因为异步 H2D 要求源是页锁定内存才能真正异步、不被驱动同步化。ring 轮转到某 slot 时，先 `cuEventSynchronize` 等它上一轮的传输/解密读完再复用，避免覆盖仍在用的数据；容量不够则按 2MB 对齐重新分配。分配失败时回退到普通 `malloc` + 强制同步的慢路径。
 

#### DtoH：GPU 加密 → CPU 解密

```
GPU src (明文)
   │  hook_gpu_staging_dup: cudaMalloc + D2D 复制一份 staging
   ▼
GPU staging (明文副本) ── 不动应用原 src
   │  hook_gpu_gcm_encrypt_stream(staging, nonce) ── GPU 上原地加密, 产出 tag
   ▼
GPU staging (密文)
   │  real_cuMemcpyDtoH(dst ← staging)  密文过总线
   ▼
CPU dst (密文)
   │  CPU: AES-GCM 解密 dst (in-place), 验 tag
   ▼
CPU dst (明文) → 返回应用；staging_free
```

解密的最后一步在 CPU 上、要读回传的数据，CPU 必须等 GPU→CPU 的传输落地。由于DtoH性能影响较小，这里采用同步的设计。


##### GPU 侧 staging buffer
`hook_gpu_staging_dup` 每次 `cudaMalloc` 一块和源等大的显存，用 D2D（可带流）把应用的 GPU 源明文复制过来，只对这份副本加密，用完 `hook_gpu_staging_free`（`cudaFree`）。之所以要副本而非原地加密，是为了不破坏应用的 GPU 源 buffer。

##### GPU 侧 nonce/tag slot 池
在 `hook_kernels.cu` 里，per-thread 惰性分配的 slot 池存放每次 GCM 的 nonce/tag 的 device 端拷贝，配合 event 做 slot 复用保护。


## cubin链路

Cubin 链路是整套工具中最复杂的部分。它拦截 kernel 二进制（cubin/fatbin）的加载，在数据落到 GPU 之前对每个 kernel 的机器码（SASS `.text`）做 AES-GCM 加密；等到 kernel 第一次真正被 launch 时，再在 GPU 上原地解密还原。这样 kernel 的可执行代码在显存里以密文形态停留，只有临 launch 前一刻才短暂解密。

### 支持识别的类ELF文件类型

1. fatbin wrapper（magic `0xBA55ED50`）、

2. 裸 cubin ELF（`EM_CUDA`）、

3. PTX 文本、 

4. driver 私有的 `__fatBinC_Wrapper_t`（magic `0x466243b1`，需透明 deref 解出真正指针）。

### 两种情况

1. 压缩文件。 `hook_fatbin_decompress_select` 按 `target_sm` 选出 arch ≤ 目标里最高的 entry，若被压缩则解压（自动识别 zstd（CUDA 12.4+）或旧的 LZ4-block 格式）成裸 cubin，再进加密管线。

2. 某些 fatbin 只带 PTX 没有对应 SASS，若直接 passthrough 让 driver 自己 JIT，那部分代码就没被加密（覆盖漏洞）。这里抢在 driver 前面，用 driver 的 `cuLink*` 把 PTX 编成当前卡的 SASS cubin（`hook_cubin_jit.c`），编出来的 cubin 再进加密管线。

### ELF解析与加解密

`hook_cubin_parse_fatbin` 扫描所有 `EM_CUDA` ELF，对每个 `.text.<name>` 段抽出：kernel 全名、`.text` 在 buffer 里的偏移与大小、已排序合并的 **reloc 区间**、以及 **callgraph**（该 kernel 通过 reloc 调到哪些 callee）。reloc 区间和 callee 列表都按实际数量动态分配，无固定上限。

然后malloc 一份可写buffer，对每个命中目标 SM 的 kernel 的 `.text` 就地加密。加密的关键在于**跳过 reloc 区间**：一个 `.text` 被 N 个 reloc 洞切成 N+1 个"连续明文段"，对每段独立做 AES-128-GCM（每段独立 nonce。nonce 由 hook_derive_nonce 生成：4 字节每进程随机前缀（RAND_bytes 启动时一次性生成）+ 8 字节全局原子递增计数器（g_nonce_counter，2⁶⁴ 空间，永不回绕）；该计数器与前缀和 copy 链路共用，保证同一把密钥下两条链路的 nonce 全局不重复。传入的 SASS_NONCE_PREFIX（"SASSNONC"）常量因 ABI 兼容保留，不再决定唯一性。。

#### 反插装

driver 在 load 时会扫描每条 SASS 指令，若某条 16 字节指令满足特定位模式（`byte[0]==0x92 && (byte[1]&0x0f)==0x09 && (byte[9]&0x70)==0x30`）就把它替换掉（driver 自己的插桩）。而 AES-GCM 密文是伪随机的，每个 16 字节块约有 1/32768 概率恰好长成这个触发态，一旦被 driver 改写，launch 时解密就会 tag 失配。解法：加密（算完 tag）后扫描密文，把触发态的块做**可逆变形**（清 bit6，`110→010`，不再触发），记下这些块在段内的偏移；解密时（GHASH 之前）照偏移把 bit6 置回（`010→110`）还原成真密文，GHASH 才能得到一致 tag。

### Metadata 表

`hook_cubin_meta.c` 用三张表把"解析结果"和"运行时句柄"关联起来，因为 load 时还拿不到 launch 需要的 CUfunction：

| 表 | 键 → 值 | 何时填 | 何时查 |
| --- | --- | --- | --- |
| pending_table | (module/library, kernel_name) → meta | load 时 | GetFunction 时 |
| func_table | CUfunction → meta | GetFunction 拿到句柄后 | launch 时 |
| khandle_table | CUkernel → meta | cuLibraryGetKernel（CUDA 12） | 升级为 CUfunction 后转入 func_table |

`kernel_meta_t` 里还有一个关键字段 `gpu_addr`——kernel 在 GPU 显存里 `.text` 的物理起始地址，通过一个 **cuGetExportTable trick** 获得：driver 内部有张 ToolsModule export table，偏移 `0x138` 处放着一个 `(CUfunction) → GPU 地址` 的函数指针。


### 异步解密支持

#### 普通launch情况

解密直接排进**调用方的应用流**（`stream`）。解密全部 enqueue 后，在解密流上 `cuEventRecord(done_evt)`。每个 launch 入口（包括缓存命中的）在真正 launch 前，对**自己的 launch 流**做 `cuStreamWaitEvent(launch_stream, done_evt)`。

#### Graph Launch的支持

CUDA graph 打乱了"launch 时解密"的设计：graph capture 期间的 launch 只是被录制、不真正执行，真正执行在 `cuGraphLaunch` 时。若把解密录进 graph，replay 时会在已是明文的 `.text` 上二次解密而崩溃。处理办法：

- **capture 期间**的 launch → 不在此解密，`capture_defer` 计数后 passthrough，留给 graph instantiate。
- **cuGraphInstantiate** 时 → `graph_decrypt_all_kernels`：遍历 graph 的所有 kernel node，拿 func → meta，做一次 OOB解密——用专用解密流 + host sync。

### 全链路简图

```
┌───────────────────────── LOAD 阶段（CPU 侧加密）─────────────────────────┐
 cuModuleLoadData(fatbin)
      │  identify → unwrap
      ├─ 压缩? ── decompress(zstd/LZ4) ─┐
      ├─ 仅PTX? ─ cuLink JIT → SASS ────┤
      └─ 裸SASS ────────────────────────┴─► parse: 每 kernel 的 .text + reloc + callgraph
             │  深拷贝副本
             │  每 kernel .text 按 reloc 切段 → 每段独立 AES-GCM 加密
             │  反插桩: 变形触发态密文块, 记偏移
             │  建 kernel_meta_t (segs/nonce/tag/patched) → pending 表
             ▼
      real_cuModuleLoadData(加密副本)  ── driver 加载密文SASS+明文reloc
└──────────────────────────────────────────────────────────────────────────┘
                                   │
┌──────────────────────── LAUNCH 阶段（GPU 侧解密）─────────────────────────┐
 cuModuleGetFunction → 绑定 CUfunction→meta (func 表), 解析 gpu_addr
 cuLaunchKernel(func)
      │  func 表查 meta;  无 → passthrough;  已解密 → 等 done_evt 后 launch
      └─ 首次: decrypt_closure(BFS root+callees)
             │  每段 hook_gpu_gcm_decrypt_stream(反插桩还原→GHASH→CTR解密)
             │  排在【应用流】上; cuEventRecord(done_evt)
             ▼
      cuStreamWaitEvent(launch流, done_evt) ── GPU侧依赖, host不阻塞 ─► 真 launch
 [CUDA graph 例外: capture 时 defer → instantiate 时 OOB 解密(专用流+host sync)]
└──────────────────────────────────────────────────────────────────────────┘
```
### 与其他链路的关系

cubin 链路的 GPU 解密与 copy 链路**共用** `hook_kernels.cu` 里的 per-thread nonce/tag slot 池和专用解密流；两者最终都调 `hook_gpu_gcm_*_stream`。cubin 额外用到 slot 池里的 patched 偏移字段做反插桩还原（copy 不涉及）。密钥同样来自 CUKEX 原语派生的那份（首次 load/launch 触发 `hook_cuda_init`），全链路一把密钥。

## 2026-08-18 CUDA 13 noreg copy 路径现状

CUDA 13 开发版以 `make CUDA_HOME=/usr/local/cuda-13.0 GPU_ARCH=sm_89 noreg-release` 为推荐构建入口。实验统一设置 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` 以缩短回归；生产目标仍是 auto，二者的完整性轨迹覆盖和初始化时间不可等同。

HtoD 当前从应用 src 直接执行 out-of-place AES-GCM，把密文写入 context-owned pinned slot，然后密文 HtoD 并在 GPU 认证解密。成功路径不再复制一份 host 明文，也不再全量清零只含密文的 slot；失败路径仍 fail-closed 并在可安全回收时清除 slot。DtoH 使用 context-owned device staging 和 pinned authentication staging，认证成功后才提交到应用目标。

受保护入口包括定向 linear base/PTDS/PTSZ、通用 `cuMemcpy*`、以及 host↔linear DEVICE/UNIFIED 的 2D/3D variant。Runtime `cudaMemcpy*` 通过 libcudart 查询 Driver variant 间接覆盖，不直接导出 Runtime wrapper。host↔CUDA array 目前返回 `CUDA_ERROR_NOT_SUPPORTED`，未知通用 copy 方向 fail-closed。native-like async 已完成；任意 `cuCtxCreate` context 的 per-context 密码资源仍未完成，HOST-backed VMM direct PCIe access 仍为观察模式。

### Native-like Async completion

Async copy 现已不在原 API 返回前调用 stream synchronize。HtoD CPU AES 后提交密文 copy、GPU verify 和条件 CTR；tag mismatch 时 GPU 目标保持密文。DtoH 在 stream 内提交 GPU staging/encrypt、密文 DtoH 和 CPU host-function 认证，只有认证成功才提交应用 dst。每项操作由 pending registry 与内部 completion event 持有 slot，随后在 stream/event/context synchronize/query 或下一次 copy 的 non-blocking reap 中回收；异步认证错误在该合法完成边界返回并 poison context。

测试仍统一使用 `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1`；production 目标为 auto。任意 `cuCtxCreate` context 的密码资源管理仍未完成，不能把 copy pending registry 的 per-context key 等同于 per-context CUKEX/module/key。
