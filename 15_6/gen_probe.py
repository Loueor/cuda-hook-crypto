#!/usr/bin/env python3
# gen_probe.py —— 生成"锁定指定 bit、其余随机"的 16 字节探针.
# 用法: gen_probe.py <group> <seed>
#   group: g1 / g2 / g3 / g4
#   输出: 一行 16 个十六进制字节 (空格分隔), 小端
#
# 固定指纹 (来自 302 条真实密文统计):
#   opcode  = bit 0-11  = 0x992
#   ctrlbit = bit 76,77,78 = 1,1,0
#
# 四组定义:
#   g1: 完整指纹  opcode=0x992 + bit76-78=110 + 其余随机   (复刻真实密文形态)
#   g2: 只锁 opcode=0x992,  bit76-78 也随机, 其余随机      (去掉ctrl约束看触发变不变)
#   g3: opcode=合法 BRA 0x947, 其余随机                    (对照组,预期不触发)
#   g4: opcode 随机(不固定), 只锁 bit76-78=110, 其余随机     (跟g2对称: 光锁ctrl放开opcode)
import sys, random

def set_bits(val, positions_values):
    """positions_values: list of (bitpos, bitval)"""
    for pos, bv in positions_values:
        if bv: val |= (1 << pos)
        else:  val &= ~(1 << pos)
    return val

def opcode_bits(opcode):
    """返回 bit 0-11 的 (pos,val) 列表"""
    return [(i, (opcode >> i) & 1) for i in range(12)]

def make(group, seed):
    rng = random.Random(seed)
    v = rng.getrandbits(128)   # 全随机底
    fixed = []
    if group == "g1":
        fixed += opcode_bits(0x992)
        fixed += [(76,1),(77,1),(78,0)]
    elif group == "g2":
        fixed += opcode_bits(0x992)
        # bit76-78 不锁, 随机
    elif group == "g3":
        fixed += opcode_bits(0x947)   # 合法 BRA opcode
        fixed += [(76,1),(77,1),(78,0)]  # ctrl 保持同样, 只换 opcode 做对照
    elif group == "g4":
        # opcode 不固定(随机), 只锁 bit76-78=110, 其余随机
        fixed += [(76,1),(77,1),(78,0)]
    else:
        sys.exit(f"unknown group {group}")
    v = set_bits(v, fixed)
    b = v.to_bytes(16, "little")
    return " ".join(f"{x:02x}" for x in b)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(f"用法: {sys.argv[0]} <g1|g2|g3|g4> <seed>")
    print(make(sys.argv[1], int(sys.argv[2])))