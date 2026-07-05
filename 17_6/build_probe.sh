#!/usr/bin/env bash
# build_probe.sh
# 第1+2步: 编译 probe_kernel.cu -> sm_89 cubin, 然后看 SASS,
# 确认 0x20/0x30/0x40 三个偏移都落在真实指令上 (不是 padding/NOP).
set -uo pipefail

CU=${CU:-probe_kernel.cu}
CUBIN=${CUBIN:-probe_kernel.cubin}
[[ -f "$CU" ]] || { echo "✗ 没找到 $CU"; exit 1; }

echo "════════ 编译 -> sm_89 cubin ════════"
nvcc -arch=sm_89 -cubin "$CU" -o "$CUBIN" || { echo "✗ nvcc 编译失败"; exit 1; }
echo "✓ 编译出 $CUBIN ($(stat -c%s "$CUBIN") 字节)"

echo ""
echo "════════ SASS (看 0x20/0x30/0x40 是什么指令) ════════"
cuobjdump -sass "$CUBIN"

echo ""
echo "════════ 重点确认 ════════"
echo "  看上面 SASS 里 probe_kernel 这个 function 的:"
echo "   /*0020*/ /*0030*/ /*0040*/ 这三条是不是真实指令 (不是 NOP/padding)."
echo "   是真实指令 -> 可以 patch 它们做实验."
echo "   若已经是 NOP/EXIT 后的填充 -> 这个 kernel 太短, 要加点代码或换偏移."
echo ""
echo "  另外: 记下 probe_kernel 的 .text 在文件里的位置, 下一步 patch 要用:"
echo "    cuobjdump --dump-elf $CUBIN | grep -iA3 'probe_kernel\\|.text'"