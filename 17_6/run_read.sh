#!/usr/bin/env bash
# run_read.sh — 不挂 hook, 用 print kernel 读 patched cubin 的 .text+0x20/0x30/0x40.
set -uo pipefail
PATCHED=${PATCHED:-probe_kernel_patched.cubin}
[[ -f "$PATCHED" ]] || { echo "✗ 没找到 $PATCHED (先跑 patch_cubin.py 生成)"; exit 1; }

echo "════════ 编译 read_kernel.cubin ════════"
nvcc -arch=sm_89 -cubin read_kernel.cu -o read_kernel.cubin || exit 1
echo "✓ read_kernel.cubin"

echo "════════ 编译 read_text (不挂 hook) ════════"
gcc read_text.c -o read_text -I/usr/local/cuda/include -lcuda -L/usr/local/cuda/lib64/stubs 2>/tmp/b.log \
  || gcc read_text.c -o read_text -lcuda 2>>/tmp/b.log \
  || { echo "✗ 编译失败"; cat /tmp/b.log; exit 1; }
echo "✓ read_text"

echo "════════ 运行 (纯 driver, 无 LD_PRELOAD) ════════"
./read_text "$PATCHED" read_kernel.cubin

echo ""
echo "════════ 判读 ════════"
echo "  · 0x20/0x30/0x40 读出 47 79 00 00 .. -> 不挂hook也被换成BRA = 焊死: driver 干的."
echo "  · 读出 92 39 0e ea .. (探针)         -> 没被改, 那之前的改写是 hook."
echo "  · 读出全 0 / 乱值                     -> device 读 code 段没成功, 换办法."