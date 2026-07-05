#!/usr/bin/env python3
# repro_fill.py
# 触发 torch FillFunctor 的那个 fatbin 加载 (= document 3 里 fixed=1 的那个,
# 1907272 字节 / 147 kernel). 整个 fatbin 是一次性加载的, 所以任何一个 fill
# 都会把全部 147 个 kernel (含日志里 fixed=1 的 float8/complex/uint16 变体)
# 加载并被 FIX/DIFF 检查到. 这里多填几个 dtype, 顺便也覆盖 launch 路径.
import torch

torch.full((16,), 1.0, device="cuda")                               # float
torch.full((16,), 1.0, dtype=torch.double, device="cuda")           # double
torch.full((16,), 1 + 2j, dtype=torch.complex128, device="cuda")    # complex<double> (日志 fixed=1)

# 这几个旧版 torch 可能没有; 没有也没关系, 加载阶段已经覆盖到它们了
for dt in ("uint16", "float8_e4m3fn", "float8_e5m2"):
    try:
        torch.full((16,), 1, dtype=getattr(torch, dt), device="cuda")
    except Exception as e:
        print(f"  {dt} 跳过: {e}")

torch.cuda.synchronize()
print("done")