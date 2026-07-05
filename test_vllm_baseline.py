import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    enforce_eager=True,
    gpu_memory_utilization=0.5,
    dtype="bfloat16",
)

prompts = ["hi"]
sampling_params = SamplingParams(max_tokens=32, temperature=0.0)
outputs = llm.generate(prompts, sampling_params)
for o in outputs:
    print("PROMPT:", o.prompt)
    print("OUTPUT:", o.outputs[0].text)
