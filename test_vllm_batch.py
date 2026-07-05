import os, sys, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from vllm import LLM, SamplingParams

batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 1
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 128

print(f">>> batch_size={batch_size}, max_tokens={max_tokens}", flush=True)

llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    enforce_eager=True,
    gpu_memory_utilization=0.5,
    dtype="bfloat16",
)

prompts = ["Write a short Python function to reverse a list."] * batch_size
sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)

# 预热（避免第一次初始化开销混进计时）
_ = llm.generate(prompts, sampling_params)

t0 = time.perf_counter()
outputs = llm.generate(prompts, sampling_params)
t1 = time.perf_counter()

elapsed = t1 - t0
total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
print(f">>> RESULT: batch={batch_size} max_tokens={max_tokens}")
print(f">>> elapsed={elapsed:.3f}s, total_output_tokens={total_output_tokens}")
print(f">>> throughput={total_output_tokens/elapsed:.2f} tok/s")
print(f">>> first output: {outputs[0].outputs[0].text[:80]}...")
