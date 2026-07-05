#!/usr/bin/env python3
# repro_fill_cubin.py
# 不经过 torch, 直接用 CUDA Driver API 加载【dump 出来的 cubin】, 并 launch
# FillFunctor 的 float + Float8_e4m3fn 两个 kernel (后者就是 +0x4e0 出问题那个).
# 把 torch 从链路里拿掉 —— 看 driver 是否照样改密文.
#
# 用法 (复用现有 repro_fill.sh 的 4 个模式, 只换 PY):
#     # 1) 先正常跑一遍 torch 版, 产出 dump:
#     ./repro_fill.sh
#     # 2) 再用这个加载器跑同样 4 模式:
#     CUBIN=./dump_pidXXXX_FillFunctor.fatbin PY=repro_fill_cubin.py ./repro_fill.sh
#
# ★★ 有效性前提 (务必先确认) ★★
#   这个 run 的日志必须出现和 torch run 一样的两行:
#       parse_fatbin: N kernel(s) found ...
#       encrypt_fatbin: N kernels parsed ...
#   如果【没有】这两行 -> hook 的加密路径根本没被触发 (最可能: dump 是 bare cubin,
#   而 hook 只认 fatbin magic 0x466243b1). 这种情况结果【无意义】, 先换加载路径,
#   不能据此下 "torch 的问题" 的结论.
import ctypes, glob, os, sys

cu = ctypes.CDLL("libcuda.so.1")

def ename(err):
    s = ctypes.c_char_p()
    cu.cuGetErrorName(int(err), ctypes.byref(s))
    return (s.value or b"?").decode()

def chk(r, what, fatal=False):
    if r != 0:
        print(f"  [warn] {what} -> {r} ({ename(r)})")
        if fatal: sys.exit(1)
    return r

# ---- 选 cubin ----
path = os.environ.get("CUBIN") or (sys.argv[1] if len(sys.argv) > 1 else "")
if not path:
    cands = sorted(glob.glob("dump_pid*FillFunctor*.fatbin") +
                   glob.glob("*/dump_pid*FillFunctor*.fatbin"),
                   key=os.path.getmtime, reverse=True)
    path = cands[0] if cands else ""
if not path or not os.path.isfile(path):
    print(f"✗ 找不到 cubin (设环境变量 CUBIN=路径). got='{path}'"); sys.exit(1)
data = open(path, "rb").read()
print(f"加载 cubin: {path}  ({len(data)} 字节)  magic={data[:4].hex()}")

# ---- argtypes (避免 64-bit 截断) ----
cu.cuGetErrorName.argtypes   = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
cu.cuDeviceGet.argtypes      = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cu.cuCtxCreate_v2.argtypes   = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
cu.cuMemAlloc_v2.argtypes    = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t]
cu.cuLaunchKernel.argtypes   = [ctypes.c_void_p,
                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_void_p,
                                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]

chk(cu.cuInit(0), "cuInit", fatal=True)
dev = ctypes.c_int(0)
chk(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet", fatal=True)
ctx = ctypes.c_void_p()
chk(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate", fatal=True)

buf = ctypes.create_string_buffer(data, len(data))
mod = ctypes.c_void_p()
chk(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
    "cuModuleLoadData", fatal=True)
print("  module loaded.")

# (短名, mangled 名, 填充值的 ctype, 值)
KERNELS = [
    ("FillFunctor<float>",
     b"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIfEESt5arrayIPcLm1EEEEviT0_T1_",
     ctypes.c_float, 1.0),
    ("FillFunctor<Float8_e4m3fn>",            # <-- +0x4e0 出问题那个
     b"_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_11FillFunctorIN3c1013Float8_e4m3fnEEESt5arrayIPcLm1EEEEviT0_T1_",
     ctypes.c_uint8, 1),
]

for short, mangled, vty, vval in KERNELS:
    func = ctypes.c_void_p()
    r = cu.cuModuleGetFunction(ctypes.byref(func), mod, mangled)
    if r != 0:
        print(f"  [skip] {short}: cuModuleGetFunction -> {ename(r)}")
        continue
    dptr = ctypes.c_ulonglong(0)
    chk(cu.cuMemAlloc_v2(ctypes.byref(dptr), 256), "cuMemAlloc")
    N   = ctypes.c_int(16)        # 元素个数
    val = vty(vval)               # 填充值 (大小要和 scalar_t 一致)
    p   = ctypes.c_ulonglong(dptr.value)
    arr = (ctypes.c_void_p * 3)(
        ctypes.cast(ctypes.byref(N),   ctypes.c_void_p),
        ctypes.cast(ctypes.byref(val), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(p),   ctypes.c_void_p),
    )
    print(f"  launch {short} ...")
    chk(cu.cuLaunchKernel(func, 1,1,1, 128,1,1, 0, None, arr, None),
        f"cuLaunchKernel {short}")
    # 即便 launch 因参数 ABI 不完全对而报错也没关系:
    # hook 的 diff / FIX 在真正 launch 之前就做了, 日志已经写出来了.
    chk(cu.cuCtxSynchronize(), f"sync {short}")

print("done")