# vLLM + CUDA Hook 测试套件 README

> 状态: Phase 7 cubin 加解密集成已通过 vLLM 实测 (token 跟 baseline 完全匹配). 工作重心**暂时切到 COPY 链路测试**, cubin 后续优化项见文末"未来工作"段.
>
> 最后更新: 2026-05-26

---

# 设计思路

7 + 2 个 stage 是一条**逐步加变量**的链, 每一步只多引入一个不确定因素, 这样如果某个 stage 失败, 我们能立刻知道是哪个新变量出的问题. 顺序设计如下:

无 hook → 装但不动 → 真 hook + 简单场景 → 真 hook + 复杂场景 → 真 hook + graph → 真 hook + graph + 复杂场景 → 真 hook + graph + 复杂场景 + 异步 → **(配置变体)** copy-only 各种组合.

# 总览

## 主链路 (stage 0-6) — 完整 hook 的渐进式测试

| Stage | hook 状态 | engine | 模式 | prompts | tokens | iter | 主要新增变量 |
|---|---|---|---|---|---|---|---|
| 0 | 无 | sync `LLM` | eager | 1 | 16 | 1 | (基线) |
| 1 | passthrough | sync `LLM` | eager | 1 | 16 | 1 | .so 注入 |
| 2 | 完整 | sync `LLM` | eager | 1 | 16 | 1 | 真加密/解密 |
| 3 | 完整 | sync `LLM` | eager | 4 | 128 | 3 | 多 iter 稳定性 + leak |
| 4 | 完整 | sync `LLM` | **graph** | 1 | 16 | 1 | CUDA graphs |
| 5 | 完整 | sync `LLM` | graph | 4 | 128 | 3 | graph + 多 iter |
| 6 | 完整 | **AsyncEngine** | graph | 4 | 128 | 3 | 异步 + 并发 |

## 配置变体 (stage 7+) — 拆解 hook 子模块

这一组的目的是**单独测某个 hook 子模块的影响** (e.g. 只开 copy 不开 cubin), 借用主链路某个 stage 的 python 测试逻辑.

| Stage | hook 配置 | 借用 PY_STAGE | 测试场景 | 用途 |
|---|---|---|---|---|
| 7 | copy-only (cubin passthrough) | 2 | eager smoke | 验证 copy 单独 work, 跟主链路对比 |
| 8 | copy-only (cubin passthrough) | 6 | async + graph bench | copy-only 在工业场景下的性能 |

可继续扩展:
```
stage 9  = copy-only × graph smoke (PY_STAGE=4)
stage 10 = encrypt_cubin=0 但 enable_cubin=1 × eager smoke (PY_STAGE=2)
stage 11 = ENCRYPT_VLLM_ONLY=0 × graph smoke → 复现 cutlass TAG MISMATCH bug
...
```

加新 stage 模板: `STAGE` 数字管 hook 配置, `PY_STAGE` 数字复用主链路的测试场景, 不用动 vllm_smoke.py.

---

# Stage 0 — 无 hook baseline

**配置**: 不设 LD_PRELOAD, 用 sync `LLM`, `enforce_eager=True`, 1 个 prompt (`你好，请介绍一下你自己。`), `max_tokens=16`, 1 iteration.

**目的**: 拿到一个"绝对正确"的输出作为参照系. 因为 `temperature=0` + `ignore_eos=True`, 输出是完全确定的, 同模型/同参数下每次都应一字不差.

**期望看到**: vLLM 正常加载模型 → 生成 16 个 token → 把 token_ids 和 text 写到 `smoke_baseline.json`. py log 里能看到 vLLM 版本号 (后面排查时需要).

**这步失败说明**: vLLM 环境/模型权重/CUDA driver 自己就有问题, 跟我们 hook 完全无关. 必须先修 vLLM 环境再继续, 否则后面都是空谈.

---

# Stage 1 — passthrough hook

**配置**: `LD_PRELOAD=libhook_sm_89.so` + `HOOK_PASSTHROUGH=1`, 其他跟 stage 0 一样.

**目的**: 验证 .so 注入本身不破坏 vLLM. passthrough 模式下, hook 的 dispatch 链路、ctor/dtor、动态库链接全部激活, 但 `cuMemcpy*`/`cuModuleLoadData`/`cuLaunchKernel` 都直接转发到原 driver, 不做任何加密解密. 等于"装上去但不动手".

**期望看到**: 输出 token_ids 跟 stage 0 **完全一致**. hook log 里 `kernels encrypted = 0`, `decrypt FIRST = 0` (因为 passthrough), 但 `cuGetProc calls` 和 `dispatch symbols replaced` 应该有数字 — 这证明 hook 确实装上了, 不是没生效.

**这步失败说明**: 跟加密逻辑无关的基础问题. 比如 ctor 启动时机跟 vLLM init 冲突, 或者我们漏 hook 了某个 cudart 缓存路径 (像 Phase 3 那个 self-replacement 坑). 这是最容易诊断的失败, 因为我们啥都没做就崩了, 排除了加密/解密的复杂性.

---

# Stage 2 — hook + eager, 小负载冒烟 ✅ **已通过 (2026-05-26)**

**配置**: `LD_PRELOAD` (无 PASSTHROUGH) + `HOOK_ENCRYPT_VLLM_ONLY=1`, sync `LLM`, eager, 1 prompt × 16 tokens.

**目的**: 第一次让 hook 真做加密解密. 这是核心功能的首次真实验证, 也是最容易出问题的一步.

**期望看到**: 输出 token_ids 跟 baseline 一致. hook log 里 `kernels encrypted` 应该是几十到几千 (取决于 vLLM/PyTorch 加载了多少 cubin), `decrypt FIRST triggers > 0`, `launch no-meta = 0` (没有漏 hook 的 launch 路径), `passthrough loads = 0` (所有 cubin 格式都认识).

**实际结果** (2026-05-26 通过): 
- token_ids 跟 baseline **完全匹配** (16 tok)
- 输出语义正确: `' 我是一个基于人工智能的模型，被训练来回答各种问题、提供'`
- 性能: **68.5 tok/s** (跟 baseline 量级一致)
- 211 个 vllm kernel 加密装载, 7 个被实际 launch 时解密, 4519 次 cache hit
- `launch no-meta = 3862` (这是 scope filter 跳过的 cutlass/cub kernel, 走 plaintext passthrough — 预期内)

**这步失败的常见情况** (历史记录):
- 启动直接崩 → 大概率是 `cuGetExportTable` 偏移在 vLLM 加载的某个 driver 内部模块上不一样, 看 hook log 找 `ToolsModule probe FAILED`
- 跑到一半 illegal memory access → 解密失败但 launch 用了密文, 看 hook log 找 `decrypt FAIL` 或 `no gpu_addr`
- 输出乱码 → 部分 kernel 漏解密, 重点看 `launch no-meta` 数字, 非零就是漏 hook 路径
- AWQ 模型的 fatbin 格式不认识 → `passthrough loads > 0` 就是这个信号, V2 wrapper 路径有兼容问题

---

# Stage 3 — hook + eager, 全负载 benchmark

**配置**: `LD_PRELOAD`, sync `LLM`, eager, 4 prompts × 128 tokens × 3 iter.

**目的**: 在 stage 2 单点功能 OK 的基础上, 测稳定性和内存泄漏. 4 prompt 触发 vLLM 的并发 batch 处理 (跟 1 prompt 走的代码路径不同), 128 tokens 让同一 kernel 被 launch 几十上百次 (验证 `launch cache hits` 路径, 即第二次 launch 不重新解密).

**期望看到**: 3 iter 之间 GPU/RSS 内存**平稳** (允许小幅波动, 但不应单调上涨). `launch cache hits` 应该远大于 `decrypt FIRST` (大部分 launch 走 cache). 输出跟 baseline 一致 (在 prompt 数能对齐的前提下).

**这步失败的常见情况**:
- 内存单调上涨 → meta leak 或加密副本 leak. TODO list 里写了 `cuModuleUnload` 没拦, 如果 vLLM 触发 unload 然后 reload, meta 会重复累积
- 第二/三 iter 突然崩 → cache 路径有 bug, 第一次解密 OK 但状态没保对, cache hit 时取到坏数据
- 性能大幅低于 stage 2 → 解密被反复触发 (cache miss), 看 cache hits 比例

---

# Stage 4 — hook + graph, 小负载冒烟

**配置**: `LD_PRELOAD`, sync `LLM`, `enforce_eager=False` (开 graph), 1 prompt × 16 tokens.

**目的**: graph 路径第一次真测. **这是 Phase 6 风险最高的部分** — 我们 e2e 测试里 `graphs instantiated = 0`, graph hook 路径从未在真实负载下验证过, 只通过单元测试覆盖.

**期望看到**: hook log 里 `graphs instantiated > 0` (vLLM 通常会 capture 多个 graph 用于不同 batch size), `decrypt OOB (graph) > 0` (capture 期间 launch 走 OOB 解密路径), `capture defers` 可能 > 0 (capture 期间没法立即解密, 推迟到 graph build 时处理).

**这步失败的常见情况**:
- crash → graph 入口 hook 某条路径有 bug, 或 capture 期间访问了未解密 kernel
- 输出乱码但能跑完 → graph 里某些 kernel 漏解密, 看 `launch no-meta`
- 加 `--allow-divergence` 后 token 不一致但语义看起来对 → 大概率是 graph 数值差异 (vLLM 把 ops 融合后浮点累加顺序不同), **这不是 hook bug, 可接受**, 继续

---

# Stage 5 — hook + graph, 全负载

**配置**: `LD_PRELOAD`, sync `LLM`, graph, 4 prompts × 128 tokens × 3 iter.

**目的**: graph 路径稳定性 + leak 测试. 跟 stage 3 同样的思路, 但走 graph 路径.

**期望看到**: 多 iter 间 `graphs instantiated` **不应该爆涨** (vLLM 应该复用已 capture 的 graph). 内存平稳. cache hits 比例高.

**这步失败的常见情况**:
- `graphs instantiated` 持续增加 → graph capture leak, 或我们的 closure 表 `MAX_CLOSURE_NODES=256` 溢出 (大模型可能要扩)
- 第二 iter 比第一 iter 慢很多 → graph 复用没生效, 每次 launch 都重 capture, 可能我们 hook 干扰了 vLLM 的 capture 状态判断
- iter 3 内存比 iter 1 大很多 → 见 stage 3 同类问题

---

# Stage 6 — hook + AsyncEngine + graph (工业目标)

**配置**: `LD_PRELOAD`, **AsyncLLMEngine** (异步), graph, 4 prompts × 128 tokens × 3 iter, 4 个协程并发提交请求.

**目的**: 模拟真实工业场景. 这是终点 — AsyncEngine 处理多并发请求 + CUDA graph 模式 = 实际 vLLM 部署的标准配置.

**期望看到**: 4 个 prompt 真并发跑 (不是串行), 输出跟 baseline 一致 (或加 `--allow-divergence` 后语义正确). 内存平稳. hook log 数字跟 stage 5 类似.

**这步失败的常见情况**:
- 启动时 worker 进程 crash → AsyncEngine 在某些 vLLM 版本下会 fork worker subprocess (即使单 GPU). 子进程的 LD_PRELOAD 行为我们没验证过, 子进程 hook ctor 可能异常. 如果发生, 看 `smoke_logs/` 是否有多个 hook log 文件
- race condition / 死锁 → 多协程同时 launch 触发 hook 内部 race. 我们 `g_in_hook` 是 thread_local 没问题, 但三张表 (pending/func/khandle) 是全局共享, 加锁路径在高并发下可能漏 lock 或死锁
- AsyncEngine 用了 stage 0-5 没走过的 launch path → 看 `launch no-meta` 是否突然出现非零数字

---

# Stage 7 — copy-only × eager smoke

**配置**: `LD_PRELOAD`, `HOOK_ENABLE_CUBIN=0` (cubin 整条路径 passthrough), `HOOK_ENABLE_COPY=1` + `HOOK_ENCRYPT_COPY=1`, PY_STAGE=2.

**目的**: **隔离 copy 链路的影响**. cubin 不动, 只让 copy 路径真做加密 (HtoD/DtoH 经过 hook + GCM). 用来:
- 验证 copy 单独工作不出错
- 跟 stage 2 (cubin + copy 都开) 对比, 算出 cubin 链路的纯开销
- 调试 copy 路径时缩小变量空间

**期望看到**: 
- token_ids 跟 baseline 完全匹配 (cubin 没动 = baseline + copy 加密)
- hook stats 里 `[CUBIN] modules loaded = 0` (cubin hook 完全跳过)
- `[COPY] HtoD = ~5 GB encrypted` (跟 stage 2 量级一致)

---

# Stage 8 — copy-only × async + graph bench

**配置**: 同 stage 7 的 hook 配置, 但 PY_STAGE=6 (AsyncEngine + graph + 4 prompts × 128 tokens × 3 iter).

**目的**: copy-only 配置在**真实工业场景**下的性能数据. 适合做"加密 5GB weight 在 async 推理下的开销"这种正经测量.

**期望看到**: 跑得通 + 拿到稳定 tok/s 数字. 跟 stage 6 (full hook) 对比, 差值就是 cubin 链路的纯开销.

**注意**: graph 模式可能触发跟 baseline 的浮点差异, 需要 `--allow-divergence`:
```bash
./run_smoke.sh 8 --allow-divergence
```

---

# 几个跨 stage 的判断规则

**baseline 比对的强弱级别**:
- stage 1, 2, 3, 7 (eager 模式) **必须** 完全匹配 baseline. 不匹配就是 bug.
- stage 4, 5, 6, 8 (graph 模式) 大概率匹配, 如果不匹配, 加 `--allow-divergence` 区分: 是 hook bug (输出乱码、长度差很多) 还是 graph 浮点差异 (个别 token 不同但语义相近).

**内存监控的临界**:
- 3 iter 之间 GPU 内存波动 < 100 MB → OK
- 单调上涨且 iter 间增量 > 100 MB → 大概率 leak

**Hook log 关键指标**:
| 指标 | 健康值 (full hook) | 健康值 (copy-only stage 7/8) |
|---|---|---|
| `launch no-meta` | scope filter 时大量非零 OK (cutlass passthrough), 全开时应为 0 | cubin 整条跳过, 无所谓这个数 |
| `passthrough loads` | 应为 0 (cubin 格式不认识 → V2 wrapper 问题) | N/A (cubin 链路跳过) |
| `launch cache hits` | 应 ≫ `decrypt FIRST` (说明 cache 起效) | N/A |
| `decrypt FAIL` / `no gpu_addr` | 必须为 0 (否则就跑了密文) | N/A |
| `[CUBIN] modules loaded` | 几十 (vllm + 其它 cubin) | **0** (用来确认 cubin 真没动) |
| `[COPY] HtoD bytes` | ~5 GB (模型权重) | 同 |

---

# 跑法

```bash
# 准备
cd ~/LLM_test/simple_hook/
make clean && make GPU_ARCH=sm_89
cp libhook_sm_89.so ~/LLM_test/24_5/

# 跑各 stage (先 0 拿 baseline, 然后想测哪个跑哪个)
cd ~/LLM_test/24_5/
./run_smoke.sh 0                       # baseline, 必须先跑
./run_smoke.sh 2                       # 完整 hook eager 冒烟
./run_smoke.sh 7                       # copy-only eager 冒烟
./run_smoke.sh 8 --allow-divergence    # copy-only async+graph bench
./run_smoke.sh 6 --allow-divergence    # 工业目标 (完整 hook + async+graph)
```

跑完 stage 0 把 py log 贴过来, 我先确认 baseline 长什么样、vLLM 版本是多少. 不要 stage 0 没看就直接跑 stage 1.

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Phase 7 vLLM 集成 — 实战调试记录 (2026-05-26)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

> **结论先行**: Phase 7 (vLLM 集成 stage 2) 已通过. token 跟 baseline 完全匹配, 68.5 tok/s.
> 过程中发现 4 个独立 bug, 全部已修. 本节记录调试过程, 便于以后回来继续工作时快速回忆上下文.

## 实战环境

- 机器: RTX 4080 SUPER (sm_89)
- 模型: Qwen/Qwen2.5-7B-Instruct-AWQ
- vLLM: 0.17.1
- 测试入口: `./run_smoke.sh 2`

## 修复的 4 个独立 bug

### Bug 1: cutlass kernel TAG MISMATCH (parser 漏 fixup)

**症状**: 加密了 ~1000 个 cutlass kernel, launch 时 GCM tag 不匹配, 解密失败, GPU 上跑出非法指令 → 异步报错在 sampler 阶段 (`cudaErrorIllegalInstruction`).

**根因**: cutlass kernel 的 SASS 里有 driver 装载时 patch 的字节 (一条 16B SASS 指令), 不在标准 ELF reloc section 里, 我们的 parser 没识别 → 错误地把那段也加密了 → driver patch 后字节变化 → GCM tag 校验失败.

通过 `hook_dbg.{h,c}` (dump-diff 工具) 定位: diff 恰好 16 字节, 单 cluster, 完全连续 = 一整条 SASS 指令.

**修复**: **scope filter** (`HOOK_ENCRYPT_VLLM_ONLY=1`). 在 `hook_cubin_load.c::encrypt_fatbin_image` 加:

```c
if (g_hook_cfg.encrypt_vllm_only &&
    strncmp(parsed[i].name, "_ZN4vllm", 8) != 0) {
    LOG_D("encrypt_fatbin: scope-filter skip non-vllm kernel '%s'", parsed[i].name);
    n_skipped_scope++;
    continue;
}
```

`_ZN4vllm` 8 字节前缀覆盖 vllm:: 所有命名空间 (包括 vllm::awq::). 非 vllm kernel (cutlass / cub / Triton 等) 在 fatbin 副本里保留明文, driver 装载后正常 plaintext 执行 → 跟项目原始意图 (只保护 vllm kernel) 一致.

跑通后统计: 1042 个 kernel 被 scope filter 跳过, 211 个 vllm kernel 真加密, 0 TAG MISMATCH.

### Bug 2: gcc/cc1 子进程崩 (libhook 抢 SIGSEGV handler)

**症状**: vLLM 调 Triton, Triton subprocess 调 gcc 编译 `cuda_utils.c`, gcc 子进程 SIGSEGV, vLLM 启动失败.

**根因**: `LD_PRELOAD` 被子进程继承, libhook 在 gcc/cc1 进程里也加载 ctor, 装了 SIGSEGV handler 覆盖了 gcc 自己的 handler. gcc-11 用 libsigsegv 检测栈溢出/GC, 故意触发 SIGSEGV 然后自己 handler 吸收 — 现在被我们截胡, 进程直接死.

**修复**: 在 `hook_main.c` 的 ctor 最前面加 `is_compile_subprocess()` 检测, 是 gcc/cc1/ld/as 之类的 build 工具链就直接 return, 不装任何 handler. 同时 dtor 也加对应的 `g_lib_active` flag.

```c
static int is_compile_subprocess(void)
{
    FILE* f = fopen("/proc/self/comm", "r");
    if (!f) return 0;
    char name[32] = {0};
    if (!fgets(name, sizeof(name), f)) { fclose(f); return 0; }
    fclose(f);
    size_t n = strlen(name);
    if (n > 0 && name[n - 1] == '\n') name[n - 1] = '\0';

    static const char* skip[] = {
        "gcc", "g++", "cc", "c++",
        "cc1", "cc1plus",
        "ld", "ld.bfd", "ld.gold", "ld.lld", "collect2",
        "as", "ar", "ranlib", "nm", "objdump", "objcopy", "strip",
        "ptxas", "fatbinary", "nvlink", "cudafe++", "cicc",
        "make", "cmake", "ninja",
        NULL,
    };
    for (int i = 0; skip[i]; ++i) {
        if (strcmp(name, skip[i]) == 0) return 1;
    }
    return 0;
}
```

**TODO** (扫尾): 把 `file` 命令也加进 skip list. dmesg 里看到 vLLM/transformers 调 `/usr/bin/file` 探测文件类型时也崩了, 虽然没影响主流程但污染日志.

### Bug 3: `hook_dump_summary_to` format string 错位

**症状**: vllm_smoke.py 调 `kill(pid, SIGUSR1)` 触发观测性 dump, 我们的 SIGUSR1 handler 调 `hook_dump_summary_to` → fprintf → strlen → SIGSEGV at 0xdaf8e. sigfatal_handler 又调 dump 再次崩同样的地方.

**根因**: 加 `encrypt_vllm_only` 字段到 SUMMARY 时, format string 中间多了个逗号:

```c
"    target_sm          = %d\n",                  // ← 这个逗号是 bug
"    encrypt_vllm_only  = %d\n",                  // 变成独立实参了
```

C 里相邻字符串字面量会拼接, 但逗号会断开. 这样 format string 提前结束, 后面的 `"    encrypt_vllm_only..."` 成了第一个变参. pid 的 %d 读了字符串地址截成 int = -1123982521 (= 0xBD2DC447). reason 的 %s 读到了 `getpid()` 返回的 int 896910 (= 0xDAF8E), 把它当 `char*` 去 strlen → 崩在 0xDAF8E.

**修复**: 删掉那个逗号. 一字符改动.

**TODO** (技术债): `fprintf` 不是 async-signal-safe, 在 SIGUSR1 / SIGSEGV handler 里调它本身就是错的. 当前能 work 只是侥幸 (新 FILE* 没跟 stderr 抢 lock). 正经修法: 用 `write(2)` + 预格式化, 或 self-pipe + 后台线程模式. 见末尾"未来工作"段.

### Bug 4: 之前 (Phase 5/6) 已修, 这里只为完整性记录

- A 方案 dual-key 注册 (`cuLibraryGetModule` 内部 mod / lib 双重 pending_add)
- `cuLibraryGetUnifiedFunction` hook (CUDA 12.3+, vLLM AWQ extension 走这条)
- CACHED module/library 检测 (避免重复加密同一 fatbin)

这三个是 Phase 5/6 跨进的, README 主体已有.

## 调试基础设施 (留给未来用)

跑这次定位 4 个 bug 用到的工具, 都还在代码里, 后续继续工作时直接用:

1. **`HOOK_DEBUG_DIFF=1` + `hook_dbg.{h,c}`** — load 时 snapshot 加密字节, launch 解密前 dump GPU 字节对比. 找 parser 漏的 reloc/fixup 用. 见 `hook_dbg.c` 的 cluster 输出.
2. **`HOOK_STATS_DIR` + SIGUSR1** — vllm_smoke.py 在关键节点 (load 完, 每 iter 完, exit 前) 发 SIGUSR1, 强制 hook dump stats 到 `${HOOK_STATS_DIR}/hook_stats_pid${pid}.log`. 用来看 worker subprocess 的 stats (它 SIGKILL 退出, dtor 不跑).
3. **systemd-coredump + gdb batch** — 复杂崩溃定位. 关键命令:
   ```bash
   sudo coredumpctl dump <PID> -o /tmp/core
   gdb -batch -ex "set solib-search-path <libhook 目录>" \
       -ex "bt" -ex "bt full" -ex "thread apply all bt" \
       /usr/bin/python3 /tmp/core 2>&1 | tee /tmp/bt.txt
   ```
4. **`HOOK_PASSTHROUGH=1` stage 1** — 排除 hook 注入本身, 当宿主进程怪异 crash 时第一步用.

---

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 未来工作 — Cubin 路径 (现暂停, 留待回来继续)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

> **当前状态**: cubin 加解密 stage 2 已通过. 工作重心暂时切到 COPY 链路测试.
> 以下是回头继续 cubin 工作时的待办清单, 按优先级排.

## 高优先级 — 未真跑过的场景

### 1. 跑 stage 3-6 (eager bench / graph / async)

stage 2 只是单点冒烟, 真正的稳定性 / 性能 / leak 测试在 stage 3+. 优先跑顺序:

```
stage 3 (eager bench, 4×128×3)         → 检查 leak + cache 路径
stage 4 (graph smoke, 1×16)            → graph 路径首次真测
stage 5 (graph bench, 4×128×3)         → graph 稳定性
stage 6 (async+graph, 工业目标)        → 终极场景
```

预计可能遇到的新 bug:
- stage 3: meta leak (vLLM 触发 cuModuleUnload, 我们没 hook → 表里 stale meta 累积)
- stage 4: graph capture 期间走 OOB 解密路径, 该路径在 e2e 单元测试里覆盖率低
- stage 5: `MAX_CLOSURE_NODES=256` 可能溢出 (vLLM 闭包大)
- stage 6: AsyncEngine fork worker subprocess, hook ctor 在子进程行为未验证 (类似 gcc bug 那种)

### 2. cutlass 支持 (扩 parser, 不要 scope filter)

当前 scope filter 是绕过, 不是修. 长期想真支持 cutlass kernel 加密, 需要扩 parser:

- 拿到崩的 cutlass cubin (从 `HOOK_DUMP_V2_PATH` 或 vllm 缓存挖)
- `cuobjdump --dump-elf <cubin>` 看所有 section
- 重点看 `.nv_info` / `.nv_info.<kernel_name>` 里的 EIATTR_* 条目 (我们 dump-diff 显示 cutlass 是单条 SASS 指令的 driver-time fixup, 大概率是这类机制)
- 扩 `hook_cubin_parser.c` 的 reloc skip 范围, 加上识别 `.nv_info` 类 fixup

工作量预估: 1+ 周. 当前 scope filter 已经覆盖项目核心需求, 这是优化项不是 blocker.

### 3. cuModuleUnload / cuLibraryUnload hook

当前没拦, vLLM 触发 unload → 表里 meta 变 stale → 后续可能误用. stage 3+ 跑出 leak 的话, 这是第一嫌疑.

## 中优先级 — 工程化

### 4. `dump_summary_to` 改成 async-signal-safe

Bug 3 表面修了 (删逗号), 但根本问题没解决: SIGUSR1 / SIGSEGV handler 调 `fprintf` 是错的. 任何 host 进程同时也在 `fprintf` 时, 锁会撞.

正经修法 (任选其一):
- A) handler 里只 `write(2)` 一段预格式化字符串 (固定模板, 没 `%s` 用 `itoa` 之类的 signal-safe 转数)
- B) self-pipe 模式: handler 写一个 byte 到 pipe, 后台线程 select pipe 读到就调 dump
- C) handler 只设个 flag, 下一次 hook 入口 (cuLaunch 之类) 进来时主线程自己 dump

工作量: 0.5 - 1 天.

### 5. `file` 命令加进 `is_compile_subprocess` skip list

```c
// hook_main.c
static const char* skip[] = {
    ...
    "file",       // ★ vllm/transformers 用 subprocess 调它探文件类型
    ...
};
```

1 分钟改动. 不影响主流程, 但 dmesg 干净点.

### 6. GCM tag 校验加 `host_ok_out`

当前 `hook_gpu_gcm_decrypt_stream` 调用时 `host_ok_out` 传 NULL. 解密 tag 失败时没人知道, kernel 直接跑乱码. 应该传非 NULL, 失败时 abort 或 logged error.

### 7. 三张表换 hash map

当前 `MAX_KERNELS_PER_FATBIN = 8192` 接近上限 (vLLM 跨多个 cubin 累积). 线性数组 + mutex 性能在高并发下也吃紧 (stage 6 async 路径可能撞).

工作量: 2-3 天 (要小心 ABA 问题).

## 低优先级 — 长期

### 8. AES key 接 KMS

当前 `FIXED_KEY` 在 `hook_kernels.cu`, 完全 hardcoded. 生产部署必须接 KMS / TEE / 类似机制.

### 9. 多 GPU 测试

当前所有测试都是单 GPU. `meta->gpu_addr` 假设单 GPU, 多 GPU 下可能拿错地址.

### 10. dump-diff side-table 释放

`hook_dbg.c` 里 snapshot 表 leak (key 是 `kernel_meta_t*` 指针, meta free 后 snapshot 留下来). debug-only 接受, 但有强迫症想修就改成 weak ref.

## 安全模型缺陷 (设计层面, 不是 bug)

这些是 threat model 上的根本限制, 不属于"修复"范畴, 但回到 cubin 工作时要记得:

- 解密后到 launch 完成期间, SASS 在 GPU 上是明文
- GPU 解密 kernel 本身的 SASS 是明文
- func_handle / gpu_addr 在我们进程内存里, root attacker 可 ptrace 读

这些是项目假设的攻击窗口范围内的事 (设计为 "时间窗口式保护"), 不打算修.

---

# 回来继续工作的入口点 (Quick Resume)

如果几个月后回来继续 cubin 工作, 按这个清单走:

1. `git log` 看最后状态 (期望: scope filter + gcc bailout + dump_summary 修了)
2. 跑 `./run_smoke.sh 2` 确认 stage 2 还能通过 (跟 baseline 匹配)
3. 跑 `./run_smoke.sh 3` 进入新工作 — 通常 stage 3 leak 是第一个真问题
4. 看本 README "未来工作" 段决定下一步

不要直接跳到 cutlass parser 扩展 (优先级 2). 先把 stage 3-6 跑通再说.

---

*Last updated: 2026-05-26 — Phase 7 cubin 集成完成 (stage 2). 工作重心切到 COPY 链路.*



```bash

HOOK_DUMP_DIR=$HOME/LLM_test/24_5/dumps \
HOOK_DUMP_KERNEL_MATCH=cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x128_32x3_tn_align8 \
./run_smoke.sh 2

HOOK_DUMP_DIR=$HOME/LLM_test/24_5/dumps \
HOOK_DUMP_KERNEL_MATCH=_topk_topp_kernel \
./run_smoke.sh 2
```

 HOOK_DUMP_KERNEL_MATCH=_topk_topp_kernel