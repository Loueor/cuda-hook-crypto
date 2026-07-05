#!/usr/bin/env python3
# =============================================================================
# analyze_after.py — 收集日志里所有 "after (ciphertext):" 的 16 字节,
#                    逐 bit 看哪些位置恒定不变。
#
# 输入行格式 (空格分隔的 16 个小端字节):
#     after (ciphertext): 92 19 5a ba 66 b7 b9 df f4 b6 7a ca 89 ab 75 e5
#
# 用法:
#     ./analyze_after.py hook_stage2.log
#     cat hook_stage2.log | ./analyze_after.py
#
# bit 编号约定:
#   - 字节按日志里出现的顺序 byte[0..15] (= 小端, 与 ELF/GPU 内存一致)
#   - 每个字节内, bit0 = 最低位 (LSB), bit7 = 最高位 (MSB)
#   - 全局 bit index = byte_index * 8 + bit_in_byte   (0..127)
# =============================================================================
import sys
import re

PAT = re.compile(r'after\s*\(ciphertext\)\s*:\s*([0-9a-fA-F ]+)')


def parse_lines(text):
    """从文本里抓所有 after 行, 返回 list[bytes] (每条应为 16 字节)。"""
    samples = []
    bad = 0
    for line in text.splitlines():
        m = PAT.search(line)
        if not m:
            continue
        toks = m.group(1).split()
        try:
            data = bytes(int(t, 16) for t in toks)
        except ValueError:
            bad += 1
            continue
        samples.append(data)
    return samples, bad


def analyze(samples):
    """逐 bit 统计。返回 (nbits, ones_count[], total)。
       ones_count[i] = 第 i 个 bit 在多少个样本里为 1。"""
    if not samples:
        return 0, [], 0
    nbytes = max(len(s) for s in samples)
    nbits = nbytes * 8
    ones = [0] * nbits
    total = len(samples)
    for s in samples:
        for bi in range(len(s)):
            byte = s[bi]
            for k in range(8):              # k=0 -> LSB
                if (byte >> k) & 1:
                    ones[bi * 8 + k] += 1
    return nbits, ones, total


def fmt_byte_grid(ones, total, nbits):
    """按字节分组打印每个 bit 的 1-占比, 标出恒定位。"""
    lines = []
    const0, const1, varbits = [], [], []
    for i in range(nbits):
        c = ones[i]
        if c == 0:
            const0.append(i)
        elif c == total:
            const1.append(i)
        else:
            varbits.append(i)

    lines.append("=== 每个 bit 的统计 (按字节分组; bit0=LSB) ===")
    lines.append("byte  bit7 bit6 bit5 bit4 bit3 bit2 bit1 bit0   (值=该bit为1的样本数/总数)")
    nbytes = nbits // 8
    for b in range(nbytes):
        cells = []
        for k in range(7, -1, -1):          # 高位在前显示
            i = b * 8 + k
            c = ones[i]
            if c == 0:
                cells.append("  0 ")        # 恒 0
            elif c == total:
                cells.append("  1 ")        # 恒 1
            else:
                cells.append("%3d " % c)    # 可变, 显示 1 的个数
        lines.append("[%2d]  %s" % (b, " ".join(cells)))
    return "\n".join(lines), const0, const1, varbits


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", errors="replace") as f:
            text = f.read()
    else:
        text = sys.stdin.read()

    samples, bad = parse_lines(text)
    if not samples:
        print("没有解析到任何 'after (ciphertext):' 行。")
        sys.exit(1)

    # 长度一致性检查
    lens = {}
    for s in samples:
        lens[len(s)] = lens.get(len(s), 0) + 1
    print("收集到 %d 条 after 样本 (解析失败 %d 条)。" % (len(samples), bad))
    if len(lens) != 1 or 16 not in lens:
        print("  [警告] 字节长度分布非全 16: %s" % dict(lens))
    print()

    nbits, ones, total = analyze(samples)
    grid, const0, const1, varbits = fmt_byte_grid(ones, total, nbits)
    print(grid)
    print()

    print("=== 汇总 ===")
    print("总 bit 数      : %d" % nbits)
    print("恒为 0 的 bit  : %d 个" % len(const0))
    print("恒为 1 的 bit  : %d 个" % len(const1))
    print("可变的 bit     : %d 个" % len(varbits))
    const_all = sorted(const0 + const1)
    print()
    print("恒定不变的 bit 位置 (global index, 0..127): ")
    print("  " + (", ".join(map(str, const_all)) if const_all else "(无)"))
    if const0:
        print("  其中恒 0: " + ", ".join(map(str, const0)))
    if const1:
        print("  其中恒 1: " + ", ".join(map(str, const1)))

    # 也给出"恒定 mask": 哪些 bit 恒定(1)、哪些可变(0), 以及恒定位的固定值
    mask_const = 0
    val_fixed = 0
    for i in range(nbits):
        if ones[i] == 0:
            mask_const |= (1 << i)          # 恒定
        elif ones[i] == total:
            mask_const |= (1 << i)
            val_fixed  |= (1 << i)
    print()
    print("恒定位 mask (bit=1 表示该位恒定), 按 byte[0..15] 小端排列:")
    print("  " + " ".join("%02x" % ((mask_const >> (b*8)) & 0xff) for b in range(nbits//8)))
    print("恒定位的固定值 (仅恒定位有效):")
    print("  " + " ".join("%02x" % ((val_fixed >> (b*8)) & 0xff) for b in range(nbits//8)))


if __name__ == "__main__":
    main()