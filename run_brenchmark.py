import os
import subprocess
import re
import json

# ================= 配置部分 =================
# 1. 告诉系统：访问本机 127.0.0.1 时不要走任何代理
os.environ["no_proxy"] = "localhost,127.0.0.1"

# 测试的并发量梯度 (RPS: Request Per Second)
# 你可以根据需要修改这个列表，比如逐渐加压测试系统的极限
request_rates = list(range(1, 21))

# 文件路径配置
raw_output_file = "benchmark_output.txt"
json_output_file = "benchmark_metrics.json"

# 清空或创建日志文件
with open(raw_output_file, "w") as f:
    f.write("=== vLLM Benchmark Logs ===\n")

# ================= 压测执行 =================
for rate in request_rates:
    print(f"\n🚀 正在测试并发量 (Request Rate): {rate} ...")
    
    # 构造命令行参数
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--model", "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "--dataset-name", "sharegpt",
        "--dataset-path", "ShareGPT_V3_unfiltered_cleaned_split.json",
        "--request-rate", str(rate),
        "--num-prompts", "50"
    ]
    
    # 执行命令，捕获标准输出和标准错误
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # 将完整的原始输出追加到 txt 文件中
    with open(raw_output_file, "a") as f:
        f.write(f"\n\n{'='*20} Benchmark Run: Request Rate = {rate} {'='*20}\n")
        f.write(result.stdout)
        if result.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(result.stderr)
            
    print(f"✅ 并发量 {rate} 测试完成！")

# ================= 数据提取 =================
print("\n📊 正在从输出文件中解析关键指标...")

with open(raw_output_file, "r") as f:
    log_content = f.read()

# 使用正则表达式提取指标（对应 vLLM 的输出格式）
rate_pattern = r"Request rate configured \(RPS\):\s+([\d\.]+)"
tps_pattern = r"Output token throughput \(tok/s\):\s+([\d\.]+)"
ttft_pattern = r"Mean TTFT \(ms\):\s+([\d\.]+)"

# 匹配所有出现的值
extracted_rates = re.findall(rate_pattern, log_content)
extracted_tps = re.findall(tps_pattern, log_content)
extracted_ttft = re.findall(ttft_pattern, log_content)

# 组合成结构化数据
metrics = []
# 确保取最短的列表长度，防止某次失败导致数据错位
min_len = min(len(extracted_rates), len(extracted_tps), len(extracted_ttft))

for i in range(min_len):
    metrics.append({
        "request_rate_rps": float(extracted_rates[i]),
        "tps_tok_per_sec": float(extracted_tps[i]),
        "mean_ttft_ms": float(extracted_ttft[i])
    })

# 保存为 JSON 文件
with open(json_output_file, "w") as f:
    json.dump(metrics, f, indent=4)

print(f"💾 提取成功！结构化数据已保存到 {json_output_file}")
print(json.dumps(metrics, indent=2))

# ================= 终端图表绘制 (可选) =================
try:
    import termplotlib as tpl
    if metrics:
        x_rates = [m["request_rate_rps"] for m in metrics]
        y_tps = [m["tps_tok_per_sec"] for m in metrics]
        y_ttft = [m["mean_ttft_ms"] for m in metrics]

        print("\n📈 --- TPS (生成速度, 越高越好) vs 并发量 ---")
        fig1 = tpl.figure()
        fig1.plot(x_rates, y_tps, label="TPS (tok/s)", width=60, height=15)
        fig1.show()

        print("\n📉 --- TTFT (首字延迟, 越低越好) vs 并发量 ---")
        fig2 = tpl.figure()
        fig2.plot(x_rates, y_ttft, label="Mean TTFT (ms)", width=60, height=15)
        fig2.show()
        
except ImportError:
    print("\n💡 提示: 如果你想直接在终端看到趋势图，可以运行:")
    print("pip install termplotlib gnuplot")