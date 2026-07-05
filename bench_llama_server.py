"""
llama-server client benchmark — measures client-observed TTFT / ITL / E2E
via the OpenAI-compatible streaming /v1/completions endpoint.

Designed to be apples-to-apples with bench_vllm.py:
- IDENTICAL PROMPT_POOL and deterministic prompt selection (seed=42)
- IDENTICAL async fan-out: batch_size concurrent requests
- IDENTICAL client-side timestamp methodology: TTFT = first non-empty SSE chunk,
  ITL = inter-chunk gaps, E2E = submit -> terminal chunk
- IDENTICAL JSONL output schema (drop the same row into the same aggregator)

Prerequisite: llama-server running with enough parallel slots, e.g.

    ./llama.cpp/build/bin/llama-server \\
        -m qwen2.5-1.5b-instruct-q4_k_m.gguf \\
        -ngl 99 -c 16384 -np 16 --cont-batching \\
        --host 127.0.0.1 --port 8080

For hook comparison, restart the server between labels with the matching
LD_PRELOAD, then run this script with the matching --label:

    HOOK_PASSTHROUGH=1 LD_PRELOAD=./libhook_simple_ctr_sm_89.so \\
        ./llama.cpp/build/bin/llama-server ...

A small helper run_llama_server_experiments.sh that automates the
restart-and-bench loop is straightforward to write on top of this script.
"""

import os, sys, time, json, argparse, statistics, random, asyncio
import aiohttp

# IDENTICAL to bench_vllm.py — keep these two lists in sync forever.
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
    """Deterministic prompt selection — same logic as bench_vllm.py."""
    rng = random.Random(seed)
    pool = PROMPT_POOL.copy()
    rng.shuffle(pool)
    return [pool[i % len(pool)] for i in range(batch_size)]


async def run_one_request(session, url, prompt, max_tokens):
    """
    Stream a single completion via SSE. Returns per-request timings.

    Note on chunk shape: llama-server with stream=true sends one delta per
    SSE event via /v1/completions, where choices[0].text is the *delta*
    (not cumulative). This is the opposite of vLLM's AsyncLLMEngine, which
    yields cumulative token_ids. Either way the timing logic is the same:
    record perf_counter() each time we observe a non-empty delta, and the
    first such timestamp is TTFT.
    """
    payload = {
        "prompt": prompt,
        # Both keys: OpenAI standard "max_tokens" and llama.cpp native
        # "n_predict". Different llama.cpp builds prefer different ones;
        # sending both is harmless and guarantees the cap is respected.
        "max_tokens": max_tokens,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,             # llama.cpp extension; matches vLLM bench
        "cache_prompt": False,          # critical: don't reuse prefix cache
        "stream_options": {"include_usage": True},
    }

    t_submit = time.perf_counter()
    t_first_token = None
    t_finish = None
    token_timestamps = []               # one per non-empty delta chunk
    completion_tokens = 0               # from the final usage chunk (if present)
    n_chunks_with_text = 0              # fallback token count

    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status}: {body[:200]}")

        # SSE parsing: read line-by-line. Events look like
        #   data: {"choices":[{"text":"...","finish_reason":null}], ...}\n\n
        # terminated by
        #   data: [DONE]\n\n
        while True:
            line_bytes = await resp.content.readline()
            if not line_bytes:
                break                   # connection closed
            line = line_bytes.decode("utf-8").strip()
            if not line:
                continue                # blank separator between SSE events
            if not line.startswith("data:"):
                continue
            data = line[5:].lstrip()
            if data == "[DONE]":
                t_finish = time.perf_counter()
                break

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()

            # /v1/completions: delta text in choices[0].text
            choices = chunk.get("choices") or []
            delta_text = ""
            finish_reason = None
            if choices:
                delta_text = choices[0].get("text") or ""
                finish_reason = choices[0].get("finish_reason")

            if delta_text:
                if t_first_token is None:
                    t_first_token = now
                token_timestamps.append(now)
                n_chunks_with_text += 1

            # Final chunk with stream_options.include_usage=true carries usage.
            usage = chunk.get("usage")
            if usage and usage.get("completion_tokens") is not None:
                completion_tokens = usage["completion_tokens"]

            if finish_reason is not None:
                # Don't break yet — there may be a usage-only chunk and the
                # [DONE] terminator still to read. We do record t_finish here
                # so it's the moment generation actually ended on the server.
                if t_finish is None:
                    t_finish = now

    if t_finish is None:
        t_finish = time.perf_counter()
    if t_first_token is None:
        t_first_token = t_finish        # degenerate: nothing generated

    # Prefer server-reported token count; fall back to chunk count (llama-server
    # typically streams one token per chunk, so this is usually exact anyway).
    num_output_tokens = completion_tokens or n_chunks_with_text

    itls = [
        token_timestamps[i] - token_timestamps[i - 1]
        for i in range(1, len(token_timestamps))
    ]

    return {
        "ttft_s": t_first_token - t_submit,
        "e2e_s": t_finish - t_submit,
        "decode_s": t_finish - t_first_token,
        "num_output_tokens": num_output_tokens,
        "itls_s": itls,
        "queue_time_s": None,           # server doesn't expose this in OAI mode
        "metrics_available": False,     # for schema parity with vLLM JSONL
    }


async def run_iteration(session, url, prompts, max_tokens):
    """Fan out batch_size concurrent requests; collect per-request timings."""
    t0 = time.perf_counter()
    tasks = [
        asyncio.create_task(run_one_request(session, url, p, max_tokens))
        for p in prompts
    ]
    results = await asyncio.gather(*tasks)
    t1 = time.perf_counter()
    return results, t1 - t0


async def main_async(args):
    print(f">>> label={args.label}  batch_size={args.batch_size}  "
          f"max_tokens={args.max_tokens}  iters={args.iterations}  "
          f"server={args.server}", flush=True)

    completions_url = f"{args.server.rstrip('/')}/v1/completions"
    health_url      = f"{args.server.rstrip('/')}/health"

    prompts = get_prompts(args.batch_size)

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=max(args.batch_size * 2, 32))

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # Quick health check so we fail fast if the server isn't up.
        try:
            async with session.get(health_url) as r:
                if r.status != 200:
                    print(f"WARN: health check returned {r.status}", flush=True)
        except Exception as e:
            print(f"ERROR: cannot reach {health_url}: {e}", file=sys.stderr)
            sys.exit(1)

        # Warmup (excluded from timing) -- absorbs first-request slot setup,
        # KV cache allocation, and any one-time CUDA kernel launches.
        print(">>> warmup ...", flush=True)
        await run_iteration(session, completions_url, prompts, args.max_tokens)

        iter_results = []
        for i in range(args.iterations):
            results, elapsed = await run_iteration(
                session, completions_url, prompts, args.max_tokens
            )

            ttfts    = [r["ttft_s"] for r in results]
            e2es     = [r["e2e_s"] for r in results]
            n_tokens = [r["num_output_tokens"] for r in results]
            all_itls = [x for r in results for x in r["itls_s"]]
            total_out = sum(n_tokens)

            # SANITY CHECK: warn if the server isn't honoring max_tokens.
            # Real causes seen in the wild:
            #  - older llama-server builds ignore "max_tokens", only honor "n_predict"
            #  - "ignore_eos" not supported -> model stops at EOS early
            #  - per-slot ctx (n_ctx_seq) too small -> generation truncated
            # Any of these silently corrupt throughput / TTFT comparisons,
            # so we surface it loudly here rather than letting bad data into the JSONL.
            if n_tokens and min(n_tokens) < args.max_tokens:
                short = [n for n in n_tokens if n < args.max_tokens]
                print(f"  WARN: {len(short)}/{len(n_tokens)} requests produced "
                      f"fewer than max_tokens={args.max_tokens} tokens "
                      f"(min={min(n_tokens)}, max={max(n_tokens)}). "
                      f"Server may be ignoring ignore_eos / max_tokens.",
                      flush=True)

            def _stat(xs, fn, default=None):
                return fn(xs) if xs else default

            result = {
                "label": args.label,
                "batch_size": args.batch_size,
                "max_tokens": args.max_tokens,
                "iteration": i,
                "elapsed_s": elapsed,
                "total_output_tokens": total_out,
                "throughput_tok_s": total_out / elapsed if elapsed > 0 else 0.0,
                "metrics_available": False,
                "e2e_latency_mean_s": _stat(e2es, statistics.mean),
                "e2e_latency_p50_s":  _stat(e2es, statistics.median),
                "e2e_latency_max_s":  _stat(e2es, max),
                "ttft_mean_s":        _stat(ttfts, statistics.mean),
                "ttft_p50_s":         _stat(ttfts, statistics.median),
                "ttft_max_s":         _stat(ttfts, max),
                "itl_mean_s":         _stat(all_itls, statistics.mean),
                "itl_p50_s":          _stat(all_itls, statistics.median),
                "queue_time_mean_s":  None,
            }
            iter_results.append(result)

            def _fmt(x, fmt=".3f"):
                return f"{x:{fmt}}" if x is not None else "n/a"

            print(f"  iter {i}: elapsed={elapsed:.3f}s  "
                  f"thr={result['throughput_tok_s']:.2f} tok/s  "
                  f"e2e_mean={_fmt(result['e2e_latency_mean_s'])}s  "
                  f"ttft_mean={_fmt(result['ttft_mean_s'])}s  "
                  f"itl_mean={_fmt(result['itl_mean_s'], '.4f')}s", flush=True)

        # Append (one JSON line per iteration) for downstream aggregation.
        with open(args.output, "a") as f:
            for r in iter_results:
                f.write(json.dumps(r) + "\n")

        thr  = [r["throughput_tok_s"]   for r in iter_results]
        ttft = [r["ttft_mean_s"]        for r in iter_results if r["ttft_mean_s"]        is not None]
        e2e  = [r["e2e_latency_mean_s"] for r in iter_results if r["e2e_latency_mean_s"] is not None]
        print(f">>> SUMMARY label={args.label} b={args.batch_size} mt={args.max_tokens}")
        print(f"    throughput  mean={statistics.mean(thr):.2f} tok/s "
              f"stdev={statistics.stdev(thr) if len(thr) > 1 else 0:.2f}")
        if ttft:
            ttft_ms = [x * 1000 for x in ttft]
            print(f"    ttft        mean={statistics.mean(ttft_ms):.2f} ms "
                  f"stdev={statistics.stdev(ttft_ms) if len(ttft_ms) > 1 else 0:.2f}")
        if e2e:
            print(f"    e2e latency mean={statistics.mean(e2e):.3f}s "
                  f"stdev={statistics.stdev(e2e) if len(e2e) > 1 else 0:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://127.0.0.1:8080",
                        help="llama-server base URL")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=3,
                        help="Number of measured runs (excluding warmup)")
    parser.add_argument("--label", default="baseline",
                        help="Tag for this run, e.g. baseline/ctr/gcm")
    parser.add_argument("--output", default="results_llama.jsonl")
    parser.add_argument("--timeout", type=float, default=300,
                        help="Per-request timeout in seconds")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()