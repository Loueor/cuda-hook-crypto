#!/usr/bin/env python3
# repro_logspace.py
# 触发日志里那个 RangeFactories.cu 的 fatbin 加载.
# logspace / arange / linspace 都在同一个 .cu, 整个 fatbin 一次加载 78 个 kernel,
# 日志里 .text+0x6f0 fixed=1 的那个 logspace kernel 就在其中 —— 所以这一句就够复现.
import torch
torch.logspace(0, 10, steps=100, device="cuda")
torch.cuda.synchronize()
print("done")