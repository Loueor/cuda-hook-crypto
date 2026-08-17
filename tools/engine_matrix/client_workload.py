#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request


def post_json(url, payload, timeout=600):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data, time.monotonic() - started


def extract_text(engine, response):
    if engine == "vllm":
        return response["choices"][0]["text"]
    text = response.get("text", "")
    if isinstance(text, list):
        return text[0]
    return text


def request(engine, port, prompt, max_tokens):
    if engine == "vllm":
        url = f"http://127.0.0.1:{port}/v1/completions"
        payload = {
            "model": "hook-test",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    else:
        url = f"http://127.0.0.1:{port}/generate"
        payload = {
            "text": prompt,
            "sampling_params": {
                "max_new_tokens": max_tokens,
                "temperature": 0.0,
            },
        }
    response, elapsed = post_json(url, payload)
    text = extract_text(engine, response)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"empty model output: {response!r}")
    return {"elapsed_s": elapsed, "chars": len(text), "prefix": text[:160]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prompts = [
        f"Request {i}: Explain one practical CUDA memory-management concept "
        "in two concise sentences." for i in range(15)
    ]
    result = {
        "engine": args.engine,
        "sequential": [],
        "long": None,
        "concurrent": [],
        "success": False,
    }

    for index, prompt in enumerate(prompts):
        item = request(args.engine, args.port, prompt, 32)
        item["index"] = index
        result["sequential"].append(item)

    long_prompt = (
        "CUDA virtual memory, pinned mapped memory, managed memory, PCIe "
        "transport, authenticated encryption, inference scheduling, and "
        "CUDA Graph replay must be analyzed together. " * 50
    ) + "Provide a structured technical summary."
    result["long"] = request(args.engine, args.port, long_prompt, 256)

    concurrent_prompts = [
        f"Concurrent request {i}: define CUDA Graph replay briefly."
        for i in range(4)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(request, args.engine, args.port, prompt, 48)
            for prompt in concurrent_prompts
        ]
        result["concurrent"] = [future.result() for future in futures]

    result["success"] = True
    result["sequential_count"] = len(result["sequential"])
    result["concurrent_count"] = len(result["concurrent"])
    result["total_elapsed_s"] = (
        sum(item["elapsed_s"] for item in result["sequential"])
        + result["long"]["elapsed_s"]
        + max(item["elapsed_s"] for item in result["concurrent"])
    )
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({
        "success": result["success"],
        "sequential_count": result["sequential_count"],
        "concurrent_count": result["concurrent_count"],
        "long_chars": result["long"]["chars"],
        "total_elapsed_s": round(result["total_elapsed_s"], 3),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
