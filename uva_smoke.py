#!/usr/bin/env python3
"""UVA hook smoke test — 直接用 ctypes 调 driver API, 触发 hook_uva 计数.

不依赖 pytorch / vllm. 覆盖 3 类 UVA 路径:
  1. cuMemHostAlloc            (zero-copy pinned alloc)
  2. cuMemHostRegister_v2      (pin 已有 host buffer)
  3. cuMemAllocManaged         (unified memory)

不触发 cukex/加密 (UVA hook 只 passthrough + 计数).
"""
import ctypes
import sys

cuda = ctypes.CDLL("libcuda.so.1")

def check(fn, *args):
    r = fn(*args)
    if r != 0:
        print(f"[SMOKE] {fn.__name__} FAILED rc={r}", file=sys.stderr)
        sys.exit(1)
    return r

# Init driver + context
check(cuda.cuInit, 0)
dev = ctypes.c_int()
check(cuda.cuDeviceGet, ctypes.byref(dev), 0)
ctx = ctypes.c_void_p()
check(cuda.cuCtxCreate_v2, ctypes.byref(ctx), 0, dev)
print(f"[SMOKE] ctx created on device 0", file=sys.stderr)

# 1. cuMemHostAlloc — 分配 pinned host memory
for i in range(3):
    p = ctypes.c_void_p()
    check(cuda.cuMemHostAlloc, ctypes.byref(p), 8192, 0)
    print(f"[SMOKE] cuMemHostAlloc #{i} ok, p={hex(p.value or 0)}", file=sys.stderr)
    check(cuda.cuMemFreeHost, p)

# 2. cuMemHostRegister — pin 已存在的 host buffer (pytorch pin_memory 路径)
buf = ctypes.create_string_buffer(16384)
check(cuda.cuMemHostRegister_v2, buf, 16384, 0)
print(f"[SMOKE] cuMemHostRegister_v2 ok, len=16384", file=sys.stderr)
check(cuda.cuMemHostUnregister, buf)

# 3. cuMemAllocManaged — 统一内存
CU_MEM_ATTACH_GLOBAL = 1
dptr = ctypes.c_void_p()
check(cuda.cuMemAllocManaged, ctypes.byref(dptr), 4096, CU_MEM_ATTACH_GLOBAL)
print(f"[SMOKE] cuMemAllocManaged ok, dptr={hex(dptr.value or 0)}", file=sys.stderr)
check(cuda.cuMemFree_v2, dptr)

# 清理
check(cuda.cuCtxDestroy_v2, ctx)
print("[SMOKE] all UVA calls done", file=sys.stderr)
