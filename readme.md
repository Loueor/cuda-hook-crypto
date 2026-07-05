```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --gpu-memory-utilization 0.9 \
    --max-model-len 4096 \
    --port 8000

python3 -m vllm.entrypoints.openai.api_server \
--model Qwen/Qwen2.5-3B-Instruct-AWQ \
--quantization awq \
--gpu-memory-utilization 0.4 \
--max-model-len 4096 \
--port 8000
```
LD_PRELOAD=/home/guanghui/LLM_test/libhook_simple.so python3 -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --gpu-memory-utilization 0.6 \
    --max-model-len 4096 \
    --port 8000 \
    --enable-prefix-caching False

```bash
# 1. 告诉系统：访问本机 127.0.0.1 时不要走任何代理
export no_proxy="localhost,127.0.0.1"

# 2. 重新运行压测（注意这里多加了一行 --endpoint 参数）
vllm bench serve \
    --backend vllm \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --dataset-name sharegpt \
    --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
    --request-rate 10 \
    --num-prompts 100
```


tip: install termplotlib and gnuplot to plot the metrics
============ Serving Benchmark Result ============
Successful requests:                     100       
Failed requests:                         0         
Request rate configured (RPS):           10.00     
Benchmark duration (s):                  61.51     
Total input tokens:                      23260     
Total generated tokens:                  21613     
Request throughput (req/s):              1.63      
Output token throughput (tok/s):         351.39    
Peak output token throughput (tok/s):    958.00    
Peak concurrent requests:                86.00     
Total token throughput (tok/s):          729.56    
---------------Time to First Token----------------
Mean TTFT (ms):                          831.00    
Median TTFT (ms):                        410.37    
P99 TTFT (ms):                           3196.68   
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          95.81     
Median TPOT (ms):                        78.04     
P99 TPOT (ms):                           228.90    
---------------Inter-token Latency----------------
Mean ITL (ms):                           75.67     
Median ITL (ms):                         68.66     
P99 ITL (ms):                            232.86    
==================================================




# 编译 llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make GGML_CUDA=1 -j

# 下载 gguf 模型(直接搜)
wget https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf

# Baseline
./llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 20 -p 512 -n 128

# Hooked
LD_PRELOAD=./libhook_simple_ctr.so ./llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 20 -p 512 -n 128





    # 装 llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make GGML_CUDA=1 -j

# 下个 7B GGUF(选 Q4_K_M 量化,~4.5 GB)
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF \
    qwen2.5-7b-instruct-q4_k_m.gguf --local-dir .

# Baseline
./llama-bench -m qwen2.5-7b-instruct-q4_k_m.gguf \
    -ngl 28 -p 512 -n 128

# Hooked  
LD_PRELOAD=/path/to/libhook_simple_ctr.so \
    ./llama-bench -m qwen2.5-7b-instruct-q4_k_m.gguf \
    -ngl 28 -p 512 -n 128




cd llama.cpp

# 注意:llama.cpp 现在推荐用 cmake,不是 make
# 老的 Makefile 在某些版本被废弃了,用 make GGML_CUDA=1 可能报警告
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)

# 编译完成后,二进制在 build/bin/
ls build/bin/llama-bench

# 跑 baseline
cd ~/LLM_test
./llama.cpp/build/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -ngl 28 -p 512 -n 128





# 1. 确认 nvcc 12.6 路径存在
ls -la /usr/local/cuda-12.6/bin/nvcc
# 应该看到这个文件

# 2. 改 PATH 并清缓存
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH
hash -r
which nvcc        # 验证:必须是 /usr/local/cuda-12.6/bin/nvcc
nvcc --version    # 验证:必须显示 release 12.6

# 3. 进 llama.cpp 清掉 build
cd ~/LLM_test/llama.cpp
rm -rf build

# 4. 配置 cmake,显式指定 nvcc 路径 + GPU 架构
cmake -B build -DGGML_CUDA=ON \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=89

# 5. 编译
cmake --build build --config Release -j$(nproc)




LD_PRELOAD=/home/guanghui/LLM_test/libhook_simple_ctr_sm_89.so \
    ./llama.cpp/build/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -ngl 99 \
    -p 512 \
    -n 128


LD_PRELOAD=/home/guanghui/LLM_test/libhook_simple_ctr_sm_89.so ./run_runtime




gdb --args ./llama.cpp/build/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -ngl 99 -p 512 -n 128


    set environment LD_PRELOAD=/home/guanghui/LLM_test/libhook_simple_ctr_sm_89.so


    run

    bt



./llama.cpp/build/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -ngl 99 \
    -p 128,512,2048 \
    -n 64,128,256 \
    -r 5


guanghui@yusi-Z790-D:~/LLM_test$ ./llama.cpp/build/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -ngl 99 \
    -p 128,512,2048 \
    -n 64,128,256 \
    -r 5
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 15932 MiB):
  Device 0: NVIDIA GeForce RTX 4080 SUPER, compute capability 8.9, VMM: yes, VRAM: 15932 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           pp128 |   14761.66 ± 2060.69 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           pp512 |    26106.27 ± 801.57 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |          pp2048 |    22580.76 ± 356.29 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |            tg64 |        427.71 ± 1.45 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           tg128 |        428.41 ± 0.43 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           tg256 |        428.70 ± 0.22 |

build: 9725a313b (8931)


LD_PRELOAD=/home/guanghui/LLM_test/libhook_simple_ctr_sm_89.so \
./llama.cpp/build/bin/llama-bench \
    -m qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -ngl 99 \
    -p 128,512,2048 \
    -n 64,128,256 \
    -r 5


  Device 0: NVIDIA GeForce RTX 4080 SUPER, compute capability 8.9, VMM: yes, VRAM: 15932 MiB
| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           pp128 |   14018.05 ± 1855.82 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           pp512 |    24597.54 ± 646.88 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |          pp2048 |     20772.12 ± 22.91 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |            tg64 |        389.44 ± 2.97 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           tg128 |        394.27 ± 0.85 |
| qwen2 1.5B Q4_K - Medium       |   1.04 GiB |     1.78 B | CUDA       |  99 |           tg256 |        394.74 ± 0.63 |