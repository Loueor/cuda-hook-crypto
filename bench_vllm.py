"""
vLLM benchmark for comparing LD_PRELOAD hook libraries.

Async-streaming version. Drives each request through AsyncLLMEngine.generate()
and timestamps each new token on the client side. This sidesteps the v1 engine
quirk where RequestOutput.metrics is almost always None -- TTFT and per-token
ITL are now measured directly by the client iterating the async generator.

Key design points:
- Loads the model ONCE per label, then sweeps the full (batch_size x max_tokens)
  grid in-process. Saves ~30s per cell vs. the old "one Python process per cell"
  layout. Mirrors the llama-server sweep design (one server per label,
  many cells per server) for symmetry.
- Disables prefix caching so identical/similar prompts don't hide hook overhead.
- Uses a fixed pool of diverse prompts (deterministic across runs for comparability).
- ignore_eos=True forces full max_tokens generation -> consistent token counts across runs.
- Per-request TTFT / E2E / per-token ITL come from client-side perf_counter timestamps.
- Best-effort: also pulls RequestMetrics for queue_time if v0 populates it.
- Multiple iterations -> mean + stdev to see noise vs real signal.
- Appends one JSON line per iteration to a shared output file for easy aggregation.
"""

import os, sys, time, json, argparse, statistics, random, asyncio, uuid
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

# Diverse prompt pool. Same set is used across all runs to keep workload identical
# between baseline / CTR / GCM, but within a batch the prompts differ.
PROMPT_POOL = [
    "Write a short Python function to reverse a list.",
    "Explain the concept of binary search to a beginner.",
    "What are the key differences between TCP and UDP?",
    "Describe the process of photosynthesis in two paragraphs.",
    "Write a haiku about autumn leaves falling in a quiet park.",
    "List five concrete tips for improving code readability.",
    "Explain what a hash table is and how collisions are handled.",
    "Compare object-oriented programming with functional programming.",
    "Describe the architecture of a typical three-tier web application.",
    "Write a SQL query to find duplicate emails in a users table.",
    "Explain the CAP theorem and give a real-world example.",
    "What is the difference between concurrency and parallelism?",
    "Write a recursive function to compute the nth Fibonacci number.",
    "Describe how garbage collection works in modern languages like Go.",
    "Explain dependency injection and why it helps testability.",
    "Write a regex pattern to validate a basic email address.",
]


def get_prompts(batch_size, seed=42):
    """Deterministic prompt selection so every run sees identical workload."""
    rng = random.Random(seed)
    pool = PROMPT_POOL.copy()
    rng.shuffle(pool)
    return [pool[i % len(pool)] for i in range(batch_size)]


def parse_int_list(s):
    """Parse '2,4,8,16' into [2,4,8,16]."""
    return [int(x.strip()) for x in s.split(",") if x.strip()]


async def run_one_request(engine, prompt, sampling_params, request_id):
    """
    Drive a single streaming request and return per-request timings.

    vLLM streaming yields RequestOutput where outputs[0].token_ids is the
    *cumulative* list of generated tokens, so the first transition from 0 -> >=1
    marks TTFT. Each subsequent increment marks another token -- we record a
    timestamp per new token so we can compute a real ITL distribution.
    """
    t_submit = time.perf_counter()
    t_first_token = None
    t_finish = None
    token_timestamps = []           # wall time of each new token observed
    last_num_tokens = 0
    final_output = None

    async for ro in engine.generate(
        prompt=prompt,
        sampling_params=sampling_params,
        request_id=request_id,
    ):
        now = time.perf_counter()
        n = len(ro.outputs[0].token_ids)
        # vLLM usually emits one token per yield, but can emit several at once;
        # handle both by attributing 'now' to each newly observed token.
        if n > last_num_tokens:
            for _ in range(n - last_num_tokens):
                token_timestamps.append(now)
            if t_first_token is None:
                t_first_token = token_timestamps[0]
            last_num_tokens = n
        final_output = ro
        if ro.finished:
            t_finish = now
            break

    if t_finish is None:
        t_finish = time.perf_counter()
    if t_first_token is None:
        t_first_token = t_finish    # degenerate: nothing generated

    # Best-effort RequestMetrics. v1 returns None here almost always; v0 returns
    # a populated object. We only use it for queue_time -- TTFT/E2E come from
    # the client-side timestamps above regardless of which engine populates it.
    metrics = getattr(final_output, "metrics", None)
    queue_time = None
    metrics_available = False
    if metrics is not None:
        first_sched   = getattr(metrics, "first_scheduled_time", None)
        arrival       = getattr(metrics, "arrival_time", None)
        finished_time = getattr(metrics, "finished_time", None)
        first_tok     = getattr(metrics, "first_token_time", None)
        if any(x is not None for x in (first_sched, finished_time, first_tok)):
            metrics_available = True
        if first_sched is not None and arrival is not None:
            queue_time = first_sched - arrival

    itls = [
        token_timestamps[i] - token_timestamps[i - 1]
        for i in range(1, len(token_timestamps))
    ]

    return {
        "ttft_s": t_first_token - t_submit,
        "e2e_s": t_finish - t_submit,
        "decode_s": t_finish - t_first_token,
        "num_output_tokens": last_num_tokens,
        "itls_s": itls,
        "queue_time_s": queue_time,
        "metrics_available": metrics_available,
    }


async def run_iteration(engine, prompts, sampling_params):
    """Launch all batch_size requests concurrently and collect per-request timings."""
    t0 = time.perf_counter()
    tasks = [
        asyncio.create_task(run_one_request(
            engine, p, sampling_params,
            request_id=f"req-{uuid.uuid4().hex[:12]}-{i}",
        ))
        for i, p in enumerate(prompts)
    ]
    results = await asyncio.gather(*tasks)
    t1 = time.perf_counter()
    return results, t1 - t0


async def run_one_cell(engine, batch_size, max_tokens, iterations,
                       label, output_path):
    """
    Run one (batch_size, max_tokens) cell: warmup + N measured iterations,
    append JSONL rows, return the per-iteration result list.
    """
    print(f"=== cell: label={label}  batch_size={batch_size}  "
          f"max_tokens={max_tokens}  iters={iterations}", flush=True)

    prompts = get_prompts(batch_size)
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        ignore_eos=True,            # force full max_tokens for consistency
    )

    # Per-cell warmup: even with the model already loaded, the first run at
    # a new (batch, max_tokens) shape can hit allocator growth and shape
    # specialization. Excluding it from timing keeps the measured iterations
    # comparable across cells.
    print(">>> warmup ...", flush=True)
    await run_iteration(engine, prompts, sampling_params)

    iter_results = []
    for i in range(iterations):
        results, elapsed = await run_iteration(engine, prompts, sampling_params)

        ttfts       = [r["ttft_s"] for r in results]
        e2es        = [r["e2e_s"] for r in results]
        n_tokens    = [r["num_output_tokens"] for r in results]
        queue_times = [r["queue_time_s"] for r in results if r["queue_time_s"] is not None]
        all_itls    = [x for r in results for x in r["itls_s"]]
        metrics_avail = any(r["metrics_available"] for r in results)
        total_out   = sum(n_tokens)

        def _stat(xs, fn, default=None):
            return fn(xs) if xs else default

        result = {
            "label": label,
            "batch_size": batch_size,
            "max_tokens": max_tokens,
            "iteration": i,
            "elapsed_s": elapsed,
            "total_output_tokens": total_out,
            "throughput_tok_s": total_out / elapsed if elapsed > 0 else 0.0,
            "metrics_available": metrics_avail,
            "e2e_latency_mean_s": _stat(e2es,  statistics.mean),
            "e2e_latency_p50_s":  _stat(e2es,  statistics.median),
            "e2e_latency_max_s":  _stat(e2es,  max),
            "ttft_mean_s":        _stat(ttfts, statistics.mean),
            "ttft_p50_s":         _stat(ttfts, statistics.median),
            "ttft_max_s":         _stat(ttfts, max),
            "itl_mean_s":         _stat(all_itls, statistics.mean),
            "itl_p50_s":          _stat(all_itls, statistics.median),
            "queue_time_mean_s":  _stat(queue_times, statistics.mean),
        }
        iter_results.append(result)

        # Sanity check: warn if any request stopped short of max_tokens.
        # vLLM should respect ignore_eos=True, but flagging this catches
        # silent regressions in the engine or hook interaction.
        if n_tokens and min(n_tokens) < max_tokens:
            short = [n for n in n_tokens if n < max_tokens]
            print(f"  WARN: {len(short)}/{len(n_tokens)} requests produced "
                  f"fewer than max_tokens={max_tokens} tokens "
                  f"(min={min(n_tokens)}, max={max(n_tokens)})", flush=True)

        def _fmt(x, fmt=".3f"):
            return f"{x:{fmt}}" if x is not None else "n/a"

        print(f"  iter {i}: elapsed={elapsed:.3f}s  "
              f"thr={result['throughput_tok_s']:.2f} tok/s  "
              f"e2e_mean={_fmt(result['e2e_latency_mean_s'])}s  "
              f"ttft_mean={_fmt(result['ttft_mean_s'])}s  "
              f"itl_mean={_fmt(result['itl_mean_s'], '.4f')}s", flush=True)

    # Append (one JSON line per iteration) for downstream aggregation.
    # Flush after each cell so partial results survive a mid-sweep crash.
    with open(output_path, "a") as f:
        for r in iter_results:
            f.write(json.dumps(r) + "\n")

    thr  = [r["throughput_tok_s"]   for r in iter_results]
    ttft = [r["ttft_mean_s"]        for r in iter_results if r["ttft_mean_s"]        is not None]
    e2e  = [r["e2e_latency_mean_s"] for r in iter_results if r["e2e_latency_mean_s"] is not None]
    print(f">>> SUMMARY label={label} b={batch_size} mt={max_tokens}")
    print(f"    throughput  mean={statistics.mean(thr):.2f} tok/s "
          f"stdev={statistics.stdev(thr) if len(thr) > 1 else 0:.2f}")
    if ttft:
        ttft_ms = [x * 1000 for x in ttft]
        print(f"    ttft        mean={statistics.mean(ttft_ms):.2f} ms "
              f"stdev={statistics.stdev(ttft_ms) if len(ttft_ms) > 1 else 0:.2f}")
    if e2e:
        print(f"    e2e latency mean={statistics.mean(e2e):.3f}s "
              f"stdev={statistics.stdev(e2e) if len(e2e) > 1 else 0:.3f}")
    print("", flush=True)

    return iter_results


async def main_async(args):
    batch_sizes      = parse_int_list(args.batch_sizes)
    max_tokens_list  = parse_int_list(args.max_tokens_list)

    print(f">>> label={args.label}  model={args.model}", flush=True)
    print(f">>> sweep: batch_sizes={batch_sizes}  max_tokens={max_tokens_list}  "
          f"iters={args.iterations}", flush=True)

    # Build engine once and reuse it for every cell. LD_PRELOAD hooks are
    # process-scoped, so the entire sweep for this label runs under the same
    # hook state — exactly the comparison we want.
    engine_args = AsyncEngineArgs(
        model=args.model,
        quantization=args.quantization if args.quantization else None,
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_mem,
        dtype=args.dtype,
        enable_prefix_caching=False,    # critical: don't let cache hide hook cost
        disable_log_stats=True,         # quiet stdout for tee'd logs
    )
    print(">>> loading model (once for the whole sweep) ...", flush=True)
    engine = AsyncLLMEngine.from_engine_args(engine_args)

    # Sweep loop: for each (batch, max_tokens) cell, run warmup + iterations.
    total_cells = len(batch_sizes) * len(max_tokens_list)
    cell_idx = 0
    for batch in batch_sizes:
        for mt in max_tokens_list:
            cell_idx += 1
            print(f"### [{cell_idx}/{total_cells}]", flush=True)
            await run_one_cell(
                engine,
                batch_size=batch,
                max_tokens=mt,
                iterations=args.iterations,
                label=args.label,
                output_path=args.output,
            )

    print(">>> all cells done.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    # Sweep dimensions — comma-separated lists, no spaces.
    parser.add_argument("--batch-sizes", default="2,4,8,16,32,64",
                        help="Comma-separated list, e.g. '2,4,8,16,32,64'")
    parser.add_argument("--max-tokens-list", default="256,512",
                        help="Comma-separated list, e.g. '256,512'")
    parser.add_argument("--iterations", type=int, default=3,
                        help="Number of measured runs per cell (excluding warmup)")
    # Single-cell convenience flags — used by sanity-check invocations like
    # 'python3 bench_vllm.py --batch-size 64 --max-tokens 512 --iterations 1'.
    # They override the sweep lists when passed.
    parser.add_argument("--batch-size", type=int, default=None,
                        help="If set, run only this batch size (overrides --batch-sizes)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="If set, run only this max_tokens (overrides --max-tokens-list)")
    # Engine config.
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    parser.add_argument("--quantization", default="awq",
                        help="vLLM quantization mode; '' to disable for fp16/bf16 models")
    parser.add_argument("--dtype", default="float16",
                        help="float16 for AWQ, bfloat16 for full-precision Qwen")
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    # Run identity / output.
    parser.add_argument("--label", default="baseline",
                        help="Tag for this run, e.g. baseline/ctr/gcm")
    parser.add_argument("--output", default="results.jsonl")
    args = parser.parse_args()

    # Single-cell shortcut: if user passed --batch-size / --max-tokens, collapse
    # the sweep to that one cell. Lets the same script serve both sanity checks
    # and full sweeps without two entry points.
    if args.batch_size is not None:
        args.batch_sizes = str(args.batch_size)
    if args.max_tokens is not None:
        args.max_tokens_list = str(args.max_tokens)

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()