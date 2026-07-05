#!/usr/bin/env python3
# patch_cubin.py
# 自动定位 cubin 里 probe_kernel 的 .text section 文件偏移, 在 .text+0x20/0x30/0x40
# 三处写入同一个探针 (默认非法 opcode=0x992 那条), 存成 patched cubin.
#
# 用法: python3 patch_cubin.py <in.cubin> <out.cubin> [func_name]
#   func_name 默认 probe_kernel; section 名一般是 .text.<func_name>
#
# 不依赖 pyelftools, 手动解析 ELF64 section header (cubin 是标准 ELF64).

import sys, struct

PROBE = bytes.fromhex("92390eea834316f1413535a235ed4817")  # 16 字节探针
OFFSETS = [0x20, 0x30, 0x40]   # 函数内偏移, 三条都改

def find_section_fileoff(data, want_names):
    # ELF64 header
    assert data[:4] == b"\x7fELF", "不是 ELF"
    e_shoff   = struct.unpack_from("<Q", data, 0x28)[0]   # section header table 文件偏移
    e_shentsize = struct.unpack_from("<H", data, 0x3a)[0]
    e_shnum   = struct.unpack_from("<H", data, 0x3c)[0]
    e_shstrndx= struct.unpack_from("<H", data, 0x3e)[0]
    # 先读 section header string table
    def sh(i):
        base = e_shoff + i*e_shentsize
        name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", data, base)
        return {"name_off":name, "type":typ, "off":off, "size":size, "base":base}
    shstr = sh(e_shstrndx)
    strtab = data[shstr["off"]: shstr["off"]+shstr["size"]]
    def secname(noff):
        end = strtab.find(b"\x00", noff)
        return strtab[noff:end].decode("latin1")
    found = []
    for i in range(e_shnum):
        s = sh(i)
        nm = secname(s["name_off"])
        if nm in want_names:
            found.append((nm, s["off"], s["size"]))
    return found

def main():
    if len(sys.argv) < 3:
        sys.exit(f"用法: {sys.argv[0]} <in.cubin> <out.cubin> [func_name]")
    inp, outp = sys.argv[1], sys.argv[2]
    func = sys.argv[3] if len(sys.argv) > 3 else "probe_kernel"

    data = bytearray(open(inp, "rb").read())
    want = [f".text.{func}", f".text"]   # 优先 .text.<func>, 退而求其次 .text
    secs = find_section_fileoff(data, want)
    if not secs:
        sys.exit(f"✗ 没找到 .text.{func} 或 .text section")

    # 选 .text.<func> 优先
    sec = None
    for nm, off, size in secs:
        if nm == f".text.{func}":
            sec = (nm, off, size); break
    if sec is None:
        sec = secs[0]
    nm, file_off, size = sec
    print(f"✓ section {nm}: 文件偏移 0x{file_off:x}, 大小 0x{size:x} ({size} 字节)")

    for foff in OFFSETS:
        if foff + 16 > size:
            print(f"  ⚠ 函数内偏移 0x{foff:x} + 16 超出 section 大小, 跳过")
            continue
        abs_off = file_off + foff
        old = bytes(data[abs_off:abs_off+16])
        data[abs_off:abs_off+16] = PROBE
        print(f"  patch .text+0x{foff:02x} (文件 0x{abs_off:x}):")
        print(f"      旧: {old.hex(' ')}")
        print(f"      新: {PROBE.hex(' ')}")

    open(outp, "wb").write(data)
    print(f"✓ 写出 {outp} ({len(data)} 字节)")

if __name__ == "__main__":
    main()