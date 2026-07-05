#!/usr/bin/env python3
"""
生成 server 冒烟测试用的 baseline (offline, 无 hook, cuda graph).

用法:
    # 直接用裸 python 跑, 不要经过任何带 LD_PRELOAD 的 wrapper.
    python gen_server_baseline.py

行为:
    - offline LLM(...), cuda graph 模式 (enforce_eager=False), 跟 server 对齐.
    - 4 条 prompt × 7600 tok, temperature=0 + ignore_eos=True → 输出完全确定.
    - 每条存 token_ids + text 到 server_baseline.json.

注意:
    - 必须无 hook 跑 (不设 LD_PRELOAD). 这份 baseline 代表"没有 hook 时的正确输出".
    - temperature=0 强制贪心, 7600 tok 后半段大概率重复, 属正常, 不影响确定性比对.
"""

import json
import time
from pathlib import Path

# server 测试用的 4 条 prompt (跟 vllm_smoke.py 的 PROMPT_POOL 保持一致)
PROMPT_POOL = [
    "你好，请介绍一下你自己。",
    "如何评价 Qwen 2.5 系列模型？",
    "写一个 Python 脚本来计算两个矩阵的乘积。",
    "解释一下大模型推理中 CUDA Hook 的作用。",
]

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
MAX_TOKENS = 1024
BASELINE_FILE = "server_baseline.json"


def main():
    from vllm import LLM, SamplingParams

    print("=" * 70)
    print("  生成 server baseline (offline, 无 hook, cuda graph)")
    print("=" * 70)
    print(f"  model       = {MODEL}")
    print(f"  n_prompts   = {len(PROMPT_POOL)}")
    print(f"  max_tokens  = {MAX_TOKENS}")
    print(f"  输出文件     = {BASELINE_FILE}")
    print()

    # 引擎参数跟 vllm_smoke.py common_engine_args 一致,
    # 但 enforce_eager=False → cuda graph, 跟 server 对齐.
    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL,
        quantization="awq",
        dtype="float16",
        enforce_eager=False,              # ★ cuda graph, 跟 server 一致
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        max_model_len=8192,
    )
    print(f"  模型加载耗时 {time.perf_counter() - t0:.1f}s")
    print()

    sp = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0, ignore_eos=True)

    print(f"▶ 开始生成 ({len(PROMPT_POOL)} prompt × {MAX_TOKENS} tok, 可能要几分钟) ...")
    t0 = time.perf_counter()
    outs = llm.generate(PROMPT_POOL, sp)
    elapsed = time.perf_counter() - t0

    baseline = []
    total = 0
    for i, o in enumerate(outs):
        tids = list(o.outputs[0].token_ids)
        txt = o.outputs[0].text
        total += len(tids)
        baseline.append({"prompt": PROMPT_POOL[i], "token_ids": tids, "text": txt})
        print(f"  p[{i}] {len(tids)} tok  first8={tids[:8]}  text[:50]={txt[:50]!r}")

    print()
    print(f"  生成耗时 {elapsed:.1f}s  共 {total} tok  ({total / elapsed:.1f} tok/s)")

    Path(BASELINE_FILE).write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2)
    )
    print()
    print(f"✓ baseline 已保存 → {BASELINE_FILE}  ({len(baseline)} 条)")


if __name__ == "__main__":
    main()