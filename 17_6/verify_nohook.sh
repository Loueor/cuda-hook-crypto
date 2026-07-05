#!/usr/bin/env bash
# verify_nohook.sh
# 焊死实验: 完全不挂 hook, 纯 driver+cuda-gdb, 加载被 patch 过的 cubin, launch,
# 在 kernel 入口停住, 读 device memory 上 0x20/0x30/0x40, 看是不是被换成 BRA.
#
# 不挂 hook 还被换成 BRA -> 板上钉钉是 driver/runtime, 跟 hook 无关.
# 不挂 hook 保持探针字节        -> 是 hook 干的, 不是 driver.
set -uo pipefail

CUBIN_IN=${CUBIN_IN:-probe_kernel.cubin}
CUBIN_PATCHED=${CUBIN_PATCHED:-probe_kernel_patched.cubin}
[[ -f "$CUBIN_IN" ]] || { echo "✗ 没找到 $CUBIN_IN (先跑 build_probe.sh)"; exit 1; }

echo "════════ 第1步: patch cubin (.text+0x20/0x30/0x40 写探针) ════════"
python3 patch_cubin.py "$CUBIN_IN" "$CUBIN_PATCHED" probe_kernel || exit 1

echo ""
echo "════════ 第2步: 编译 launch_probe (不挂 hook) ════════"
gcc launch_probe.c -o launch_probe -I/usr/local/cuda/include -lcuda \
    -L/usr/local/cuda/lib64/stubs 2>/tmp/b.log || gcc launch_probe.c -o launch_probe -lcuda 2>>/tmp/b.log \
    || { echo "✗ 编译失败"; cat /tmp/b.log; exit 1; }
echo "✓ 编译出 launch_probe"

echo ""
echo "════════ 第3步: cuda-gdb 读 device 上的 0x20/0x30/0x40 ════════"
echo "  (完全不挂 hook; 在 probe_kernel 入口断点停住, 从 device memory 读字节)"

# cuda-gdb 脚本: 入口断点 -> 设 disassemble_from device_memory -> 读三处字节
cat > /tmp/gdb_cmds.txt << 'GDBEOF'
set pagination off
set cuda break_on_launch application
run probe_kernel_patched.cubin
# 到 launch 入口后, 反汇编 device 上的代码
set cuda disassemble_from device_memory
echo \n==== device 上 probe_kernel 反汇编 (看 0x20/0x30/0x40) ====\n
x/8i $pc
echo \n==== device 上 0x20/0x30/0x40 原始字节 ====\n
echo (注意: $pc 是 kernel 入口=0x0, +0x20/0x30/0x40 即三个被 patch 点)\n
x/4xw $pc+0x20
x/4xw $pc+0x30
x/4xw $pc+0x40
continue
quit
GDBEOF

cuda-gdb -batch -x /tmp/gdb_cmds.txt ./launch_probe 2>&1 | tee verify_nohook.log

echo ""
echo "════════ 判读 ════════"
echo "  · 0x20/0x30/0x40 若反汇编成 BRA / 字节是 47 79... -> driver 改的 (不挂hook也改) = 焊死是driver."
echo "  · 若还是探针字节 92 39... -> 不是 driver, 是之前 hook 干的."
echo "  · 若 x/ 读出来全 0 或报错 -> device memory 时机不对, 需调断点位置 (见下方备注)."