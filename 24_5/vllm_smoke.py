#!/usr/bin/env python3
"""
vLLM + CUDA hook 分阶段冒烟测试.

每个 stage 单独跑, env vars (LD_PRELOAD / HOOK_*) 由 run_smoke.sh 设置.

stage 0: 无 hook + sync + eager + 1 prompt × 16 tok           → baseline
stage 1: passthrough hook + sync + eager + 同上                → .so 不破坏
stage 2: hook + sync + eager + 1 prompt × 16 tok               → 真 hook 冒烟
stage 3: hook + sync + eager + 4 prompts × 128 tok × 3 iter    → eager 稳定
stage 4: hook + sync + graph + 1 prompt × 16 tok               → graph 冒烟
stage 5: hook + sync + graph + 4 prompts × 128 tok × 3 iter    → graph 稳定
stage 6: hook + async + graph + 4 prompts × 128 tok × 3 iter   → 工业目标

baseline 比对: temperature=0 + ignore_eos=True → 输出完全确定.
  - eager stage 跟 baseline 不一致 → 真 bug
  - graph stage 不一致 → 加 --allow-divergence 区分浮点差异

SIGUSR1 stats dump (2026-05-25 加):
  关键节点 (load 完, 每 iter 完, exit 前) 给所有子进程发 SIGUSR1,
  触发 hook 把 stats 写到 ${HOOK_STATS_DIR}/hook_stats_pid${pid}.log.
  解决 vLLM V1 worker SIGKILL 退出, dtor 不跑, SUMMARY 看不到的问题.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

PROMPT_POOL = [
    "你好，请介绍一下你自己。",
    "如何评价 Qwen 2.5 系列模型？",
    "写一个 Python 脚本来计算两个矩阵的乘积。",
    "解释一下大模型推理中 CUDA Hook 的作用。",
]

STAGES = {
    0: dict(hook="none",        engine="sync",  graph=False, n_prompts=1, max_tokens=16,  n_iter=1, desc="无 hook baseline"),
    1: dict(hook="passthrough", engine="sync",  graph=False, n_prompts=1, max_tokens=16,  n_iter=1, desc="passthrough hook"),
    2: dict(hook="on",          engine="sync",  graph=False, n_prompts=1, max_tokens=16,  n_iter=1, desc="hook + eager 冒烟"),
    3: dict(hook="on",          engine="sync",  graph=False, n_prompts=4, max_tokens=128, n_iter=3, desc="hook + eager benchmark"),
    4: dict(hook="on",          engine="sync",  graph=True,  n_prompts=1, max_tokens=16,  n_iter=1, desc="hook + graph 冒烟"),
    5: dict(hook="on",          engine="sync",  graph=True,  n_prompts=4, max_tokens=128, n_iter=3, desc="hook + graph benchmark"),
    6: dict(hook="on",          engine="async", graph=True,  n_prompts=4, max_tokens=128, n_iter=3, desc="工业目标: async + graph"),
}

BASELINE_FILE = "smoke_baseline.json"
RESULT_FILE = "smoke_results.jsonl"


def banner(msg):
    print(f"\n{'=' * 70}\n  {msg}\n{'=' * 70}", flush=True)


def mem_gpu_mb():
    try:
        import torch
        return torch.cuda.memory_allocated() / 1024 / 1024
    except Exception:
        return -1.0


def mem_rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024
    except Exception:
        try:
            for line in open("/proc/self/status"):
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
        except Exception:
            pass
        return -1.0


# ─────────────────────────────────────────────────────────────────
# SIGUSR1 snapshot: 给所有进程发信号, 强制 hook dump stats 到文件
# ─────────────────────────────────────────────────────────────────
def snapshot_all_hooks(reason: str, settle_sec: float = 0.8):
    """给主进程 + 所有子进程 (递归) 发 SIGUSR1.

    hook 的 SIGUSR1 handler 会把当前 stats append 到
    ${HOOK_STATS_DIR}/hook_stats_pid${pid}.log

    stage 0 没加载 hook → Python 默认 SIGUSR1 是 terminate → 会杀死自己.
    所以只有 LD_PRELOAD 设了 (即 hook 加载了) 才发信号.
    """
    if not os.environ.get("LD_PRELOAD"):
        print(f"  [snapshot:{reason}] 没加载 hook, 跳过 SIGUSR1", flush=True)
        return

    targets = [os.getpid()]
    try:
        import psutil
        me = psutil.Process()
        for child in me.children(recursive=True):
            targets.append(child.pid)
    except ImportError:
        print(f"  [snapshot:{reason}] psutil 没装, 只 dump 主进程", flush=True)

    sent = 0
    failed = 0
    for pid in targets:
        try:
            os.kill(pid, signal.SIGUSR1)
            sent += 1
        except (ProcessLookupError, PermissionError):
            failed += 1

    print(f"  [snapshot:{reason}] 发 SIGUSR1 给 {sent}/{len(targets)} 个进程"
          f" (failed={failed}), 等 {settle_sec}s 落盘", flush=True)
    time.sleep(settle_sec)


def common_engine_args(model, graph):
    return dict(
        model=model,
        quantization="awq",
        dtype="float16",
        enforce_eager=not graph,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        max_model_len=8192,
    )


def print_outputs(outs, prompts):
    iter_data = []
    for i, o in enumerate(outs):
        tids = list(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        iter_data.append({"prompt": prompts[i], "token_ids": tids, "text": txt})
        print(f"  p[{i}] {len(tids)} tok  first8={tids[:8]}  text={txt[:60]!r}")
    return iter_data


def run_sync(model, prompts, max_tokens, graph, n_iter):
    from vllm import LLM, SamplingParams

    banner(f"loading sync LLM (enforce_eager={not graph})")
    t0 = time.perf_counter()
    llm = LLM(**common_engine_args(model, graph))
    print(f"  load {time.perf_counter() - t0:.1f}s  GPU={mem_gpu_mb():.0f}MB  RSS={mem_rss_mb():.0f}MB")

    snapshot_all_hooks("after_load")

    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    results = []
    for it in range(n_iter):
        banner(f"iter {it + 1}/{n_iter}: {len(prompts)} prompt × {max_tokens} tok (sync)")
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        elapsed = time.perf_counter() - t0
        iter_data = print_outputs(outs, prompts)
        total = sum(len(d["token_ids"]) for d in iter_data)
        print(f"  iter {it + 1}: {elapsed:.2f}s  {total / elapsed:.1f} tok/s"
              f"  GPU={mem_gpu_mb():.0f}MB  RSS={mem_rss_mb():.0f}MB")
        results.append(dict(iter=it, elapsed=elapsed, total_tokens=total, outputs=iter_data))
        snapshot_all_hooks(f"after_iter_{it + 1}")

    return results


async def run_async(model, prompts, max_tokens, graph, n_iter):
    import asyncio
    import uuid
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    banner(f"loading AsyncLLMEngine (enforce_eager={not graph})")
    t0 = time.perf_counter()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**common_engine_args(model, graph)))
    print(f"  load {time.perf_counter() - t0:.1f}s")

    snapshot_all_hooks("after_load")

    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)

    async def one(prompt, rid):
        last = None
        async for ro in engine.generate(prompt=prompt, sampling_params=sp, request_id=rid):
            last = ro
            if ro.finished:
                break
        return last

    results = []
    for it in range(n_iter):
        banner(f"iter {it + 1}/{n_iter}: {len(prompts)} prompt × {max_tokens} tok (async)")
        t0 = time.perf_counter()
        tasks = [one(p, f"req-{uuid.uuid4().hex[:8]}-{i}") for i, p in enumerate(prompts)]
        outs = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0
        iter_data = print_outputs(outs, prompts)
        total = sum(len(d["token_ids"]) for d in iter_data)
        print(f"  iter {it + 1}: {elapsed:.2f}s  {total / elapsed:.1f} tok/s")
        results.append(dict(iter=it, elapsed=elapsed, total_tokens=total, outputs=iter_data))
        snapshot_all_hooks(f"after_iter_{it + 1}")

    return results


def compare_to_baseline(results, baseline):
    """对比第一个 iter 的 token_ids 跟 baseline."""
    iter0 = results[0]["outputs"]
    n = min(len(iter0), len(baseline))
    all_match = True
    for i in range(n):
        a = iter0[i]["token_ids"]
        b = baseline[i]["token_ids"]
        if a == b:
            print(f"  ✓ p[{i}] token_ids 完全匹配 baseline ({len(a)} tok)")
            continue
        all_match = False
        m = min(len(a), len(b))
        diff_at = next((j for j in range(m) if a[j] != b[j]), m)
        print(f"  ✗ p[{i}] 跟 baseline 不一致!")
        print(f"      baseline len={len(b)}  hooked len={len(a)}  first_diff_at={diff_at}")
        print(f"      baseline near diff: {b[max(0, diff_at - 2):diff_at + 5]}")
        print(f"      hooked   near diff: {a[max(0, diff_at - 2):diff_at + 5]}")
        print(f"      baseline text: {baseline[i]['text'][:80]!r}")
        print(f"      hooked   text: {iter0[i]['text'][:80]!r}")
    return all_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=list(STAGES))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--allow-divergence", action="store_true",
                    help="输出跟 baseline 不一致时不 exit 1, 仅警告 (graph stage 可能用得到)")
    args = ap.parse_args()

    cfg = STAGES[args.stage]
    banner(f"STAGE {args.stage}: {cfg['desc']}")
    print(f"  cfg              = {cfg}")
    print(f"  LD_PRELOAD       = {os.environ.get('LD_PRELOAD', '(none)')}")
    print(f"  HOOK_PASSTHROUGH = {os.environ.get('HOOK_PASSTHROUGH', '(unset)')}")
    print(f"  HOOK_LOG_FILE    = {os.environ.get('HOOK_LOG_FILE', '(stderr)')}")
    print(f"  HOOK_LOG_LEVEL   = {os.environ.get('HOOK_LOG_LEVEL', '(unset)')}")
    print(f"  HOOK_STATS_DIR   = {os.environ.get('HOOK_STATS_DIR', '/tmp')}")
    print(f"  model            = {args.model}")

    try:
        import vllm
        print(f"  vLLM version     = {vllm.__version__}")
    except Exception as e:
        print(f"  vLLM 导入失败: {e}")
        sys.exit(2)

    prompts = PROMPT_POOL[:cfg["n_prompts"]]

    if cfg["engine"] == "sync":
        results = run_sync(args.model, prompts, cfg["max_tokens"], cfg["graph"], cfg["n_iter"])
    else:
        import asyncio
        results = asyncio.run(run_async(args.model, prompts, cfg["max_tokens"], cfg["graph"], cfg["n_iter"]))

    # 最后一次 snapshot (子进程很快就要被杀, settle 时间长一点)
    snapshot_all_hooks("before_exit", settle_sec=1.5)

    if args.stage == 0:
        Path(BASELINE_FILE).write_text(
            json.dumps(results[0]["outputs"], ensure_ascii=False, indent=2)
        )
        banner(f"STAGE 0 baseline 已保存 → {BASELINE_FILE}")
        for i, b in enumerate(results[0]["outputs"]):
            print(f"  p[{i}] = {b['text'][:80]!r}")
    else:
        if not Path(BASELINE_FILE).exists():
            print(f"\n  ✗ baseline 文件 '{BASELINE_FILE}' 不存在, 请先跑 stage 0")
            sys.exit(1)
        baseline = json.loads(Path(BASELINE_FILE).read_text())
        banner(f"对比 stage {args.stage} 输出 vs baseline")
        match = compare_to_baseline(results, baseline)
        if not match:
            if args.allow_divergence:
                print("\n  ⚠ 输出跟 baseline 不一致, 但 --allow-divergence 已设, 不 exit")
            else:
                print("\n  ✗ STAGE FAIL: 输出跟 baseline 不一致")
                print("    (如果是 graph stage 4-6, 可加 --allow-divergence 区分是 hook bug 还是 graph 数值差异)")
                sys.exit(1)
        else:
            print("\n  ✓ 所有 prompt 输出匹配 baseline")

    with open(RESULT_FILE, "a") as f:
        f.write(json.dumps({
            "stage": args.stage,
            "desc": cfg["desc"],
            "iters": [dict(iter=r["iter"], elapsed=r["elapsed"], total_tokens=r["total_tokens"]) for r in results],
        }, ensure_ascii=False) + "\n")

    banner(f"STAGE {args.stage} PASSED")


if __name__ == "__main__":
    main()