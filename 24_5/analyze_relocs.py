#!/usr/bin/env python3
"""
Reloc diagnostic for dumped CUDA cubin ELFs.

native parser: parse_elf_native() -- self-contained ELF64 reader (mirrors
hook_cubin_parser.c). Lists every section WITH file offset/addr/size, finds
reloc sections (standard REL/RELA AND NVIDIA-private .nv.rel.action), decodes
reloc entries, parses program headers, and -- given the observed DIFF offsets --
checks whether each DIFF offset lands inside the target .text or spills into a
neighbouring section (e.g. a .nv.constant* bank).
"""
import os
import re
import struct
import subprocess

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "LLM_test/24_5/dumps/analysis")

HEX_LINE = re.compile(r'^\s*(0x[0-9a-fA-F]+\s*)+$')
COLLAPSE_THRESHOLD = 24
BYTES_PER_LINE = 16

# (path, label, diff_offsets, target_text_name_substring)
KERNELS = [
    (os.path.join(HOME, "LLM_test/24_5/dumps/"
                  "dump_pid1308807__ZN7cutlass7Kernel2I66cutlass_80_tensorop_f16_"
                  "s16816gemm_relu_f16_256x128_32x3_tn_align8EEvNT_6ParamsE.fatbin"),
     "cutlass", ["0x4350"], "256x128_32x3_tn_align8"),
    (os.path.join(HOME, "LLM_test/24_5/dumps/dump_pid1313214__topk_topp_kernel.fatbin"),
     "topk", ["0x2750", "0xc4d0"], "_topk_topp_kernel"),
]

EM_CUDA = 190
SHT_NAMES = {0: "NULL", 1: "PROGBITS", 2: "SYMTAB", 3: "STRTAB", 4: "RELA",
             5: "HASH", 6: "DYNAMIC", 7: "NOTE", 8: "NOBITS", 9: "REL",
             10: "SHLIB", 11: "DYNSYM"}
PT_NAMES = {0: "NULL", 1: "LOAD", 2: "DYNAMIC", 3: "INTERP", 4: "NOTE",
            5: "SHLIB", 6: "PHDR", 7: "TLS"}


def sht_name(t):
    if t in SHT_NAMES:
        return SHT_NAMES[t]
    if 0x70000000 <= t <= 0x7fffffff:
        return "LOPROC+0x%x" % (t - 0x70000000)
    if 0x60000000 <= t <= 0x6fffffff:
        return "LOOS+0x%x" % (t - 0x60000000)
    return "0x%x" % t


def pt_name(t):
    if t in PT_NAMES:
        return PT_NAMES[t]
    if 0x70000000 <= t <= 0x7fffffff:
        return "LOPROC+0x%x" % (t - 0x70000000)
    return "0x%x" % t


def _cstr(data, off):
    end = data.find(b"\x00", off)
    if end < 0:
        end = len(data)
    return data[off:end].decode("utf-8", "replace")


def _category(name):
    return re.sub(r'_Z[\w.$@]*$', '*', name)


def _is_text(s):
    return s["name"] == ".text" or s["name"].startswith(".text.")


def parse_elf_native(path, diff_offsets=None, text_substr=None):
    """Self-contained ELF64 parse. Returns (summary_text, full_text)."""
    with open(path, "rb") as f:
        data = f.read()
    full, summ = [], []

    n_magic = data.count(b"\x7fELF")
    base = 0
    if data[:4] != b"\x7fELF":
        idx = data.find(b"\x7fELF")
        if idx < 0:
            return ("[no ELF magic in file]", "[no ELF magic in file]")
        base = idx
    e = data[base:]
    if len(e) < 64 or e[4] != 2:
        return ("[not ELFCLASS64]", "[not ELFCLASS64]")

    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
     e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx
     ) = struct.unpack_from("<HHIQQQIHHHHHH", e, 16)

    is_cuda = (e_machine == EM_CUDA)
    sm = e_flags & 0xff
    full.append("ELF @ file offset 0x%x  e_type=%d" % (base, e_type))
    full.append("  e_machine=%d%s  e_flags=0x%x%s  e_shnum=%d  e_phnum=%d"
                % (e_machine, " (EM_CUDA)" if is_cuda else "", e_flags,
                   ("  sm_%d" % sm) if is_cuda else "", e_shnum, e_phnum))

    # ---- sections ----
    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(e):
            break
        (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
         sh_link, sh_info, sh_addralign, sh_entsize
         ) = struct.unpack_from("<IIQQQQIIQQ", e, off)
        shdrs.append(dict(idx=i, name_off=sh_name, type=sh_type, flags=sh_flags,
                          addr=sh_addr, offset=sh_offset, size=sh_size,
                          link=sh_link, info=sh_info, entsize=sh_entsize))
    shstr_off = shdrs[e_shstrndx]["offset"] if e_shstrndx < len(shdrs) else 0
    for s in shdrs:
        s["name"] = _cstr(e, shstr_off + s["name_off"]) if shstr_off else "?"

    full.append("")
    full.append("Sections (%d):" % len(shdrs))
    full.append("  [idx] type            off        addr       size       lnk inf name")
    for s in shdrs:
        full.append("  [%3d] %-15s 0x%-8x 0x%-8x 0x%-8x %3d %3d %s"
                    % (s["idx"], sht_name(s["type"]), s["offset"], s["addr"],
                       s["size"], s["link"], s["info"], s["name"]))

    # ---- reloc sections ----
    def is_reloc(s):
        return (s["type"] in (4, 9)
                or s["name"].startswith(".rel")
                or ".nv.rel" in s["name"])

    relocs = [s for s in shdrs if is_reloc(s)]
    std_text_reloc_entries = 0
    full.append("")
    full.append("Relocation-related sections (%d):" % len(relocs))
    for s in relocs:
        kind = "STANDARD" if s["type"] in (4, 9) else "NVIDIA-private"
        if s["type"] in (4, 9):
            tgt_name = (shdrs[s["info"]]["name"] if s["info"] < len(shdrs) else "?")
            is_rela = (s["type"] == 4)
            esz = 24 if is_rela else 16
            cnt = s["size"] // esz if esz else 0
            full.append("  %-22s %-14s size=0x%-6x entries=%-4d -> [%d] %s"
                        % (s["name"], kind, s["size"], cnt, s["info"], tgt_name))
            offs = []
            for r in range(min(cnt, 24)):
                ro, ri = struct.unpack_from("<QQ", e, s["offset"] + r * esz)
                offs.append("0x%x(t=0x%x,sym=%d)" % (ro, ri & 0xffffffff, ri >> 32))
            if offs:
                full.append("        entries (r_offset into %s): %s%s"
                            % (tgt_name, ", ".join(offs),
                               " ..." if cnt > 24 else ""))
            if tgt_name.startswith(".text."):
                std_text_reloc_entries += cnt
        else:
            full.append("  %-22s %-14s size=0x%-6x type=%s"
                        % (s["name"], kind, s["size"], sht_name(s["type"])))

    # ---- program headers ----
    full.append("")
    full.append("Program headers (%d):" % e_phnum)
    if e_phnum:
        full.append("  [idx] type            offset     vaddr      filesz     "
                    "memsz      flg align")
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 56 > len(e):
                break
            (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz,
             p_align) = struct.unpack_from("<IIQQQQQQ", e, off)
            full.append("  [%3d] %-15s 0x%-8x 0x%-8x 0x%-8x 0x%-8x %3d 0x%x"
                        % (i, pt_name(p_type), p_offset, p_vaddr, p_filesz,
                           p_memsz, p_flags, p_align))
    else:
        full.append("  (none -- e_phnum == 0)")

    # ---- DIFF offset location check ----
    dchk = []
    if diff_offsets:
        tgt = None
        for s in shdrs:
            if _is_text(s) and (not text_substr or text_substr in s["name"]):
                tgt = s
                break
        dchk.append("DIFF-offset location check (target .text by '%s'):"
                    % (text_substr or "<first .text>"))
        if not tgt:
            dchk.append("  [!] no .text* section matched '%s'" % text_substr)
        else:
            t0, tsz = tgt["offset"], tgt["size"]
            dchk.append("  target .text: %s" % tgt["name"])
            dchk.append("    file[0x%x .. 0x%x)  vaddr=0x%x  size=0x%x"
                        % (t0, t0 + tsz, tgt["addr"], tsz))
            for s in shdrs:
                if ".nv.constant" in s["name"]:
                    dchk.append("    cbank %-30s file[0x%x .. 0x%x) vaddr=0x%x size=0x%x"
                                % (s["name"], s["offset"], s["offset"] + s["size"],
                                   s["addr"], s["size"]))
            for off in diff_offsets:
                v = int(off, 16)
                inside = v < tsz
                abs_fo = t0 + v
                host = "?"
                for s in shdrs:
                    if s["size"] and s["offset"] <= abs_fo < s["offset"] + s["size"]:
                        host = s["name"]
                        break
                # also: does it match a cbank vaddr+r_offset? (informational)
                dchk.append("  DIFF %-8s within .text? %-3s  abs file off 0x%x -> section: %s"
                            % (off, "YES" if inside else "NO!", abs_fo, host))
        full.append("")
        full.extend(dchk)

    # ---- summary ----
    hist = {}
    for s in shdrs:
        c = _category(s["name"])
        hist[c] = hist.get(c, 0) + 1
    std_rel = [s for s in relocs if s["type"] in (4, 9)]
    nv_rel = [s for s in relocs if s not in std_rel]

    summ.append("sections=%d  program_headers=%d  %s"
                % (len(shdrs), e_phnum,
                   ("EM_CUDA sm_%d" % sm) if is_cuda else ("machine=%d" % e_machine)))
    summ.append("reloc sections: %d standard, %d NVIDIA-private"
                % (len(std_rel), len(nv_rel)))
    for s in std_rel:
        tgt = shdrs[s["info"]]["name"] if s["info"] < len(shdrs) else "?"
        esz = 24 if s["type"] == 4 else 16
        summ.append("    [std] %-22s -> %-16s (%d entries)"
                    % (s["name"], tgt, s["size"] // esz if esz else 0))
    for s in nv_rel:
        summ.append("    [nv ] %-22s type=%s size=0x%x"
                    % (s["name"], sht_name(s["type"]), s["size"]))
    summ.append("standard relocs targeting a .text.* section: %d entries"
                % std_text_reloc_entries)
    if dchk:
        summ.extend(dchk)
    return ("\n".join(summ), "\n".join(full))


# ----------------------------- external tools -----------------------------
def run(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        return p.stdout
    except FileNotFoundError:
        return "[ERROR] command not found: %s\n" % cmd[0]


def strip_code_dumps(text):
    out, buf = [], []

    def flush():
        if len(buf) > COLLAPSE_THRESHOLD:
            out.append("        [... %d code-byte lines (~%d bytes) omitted ...]"
                       % (len(buf), len(buf) * BYTES_PER_LINE))
        else:
            out.extend(buf)
        buf.clear()

    for line in text.splitlines():
        if HEX_LINE.match(line):
            buf.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out) + "\n"


def write(label, name, text):
    path = os.path.join(OUT, "%s_%s.txt" % (label, name))
    with open(path, "w") as f:
        f.write(text)
    return path


def analyze(F, label, offsets, text_substr):
    print("==================== %s ====================" % label)
    print(run(["file", F]).strip())
    try:
        summ, full = parse_elf_native(F, offsets, text_substr)
        write(label, "native_elf", full)
        print("--- native ELF parse ---")
        print(summ)
    except Exception as ex:
        print("[native parse failed] %r" % ex)

    elf_raw = run(["cuobjdump", "-elf", F])
    write(label, "cuobjdump_elf", strip_code_dumps(elf_raw))
    write(label, "cuobjdump_sass", run(["cuobjdump", "-sass", F]))
    write(label, "readelf_r", run(["readelf", "-r", F]))
    write(label, "readelf_S", run(["readelf", "-S", F]))
    write(label, "nvdisasm", run(["nvdisasm", "-c", F]))
    print()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for F, label, offs, substr in KERNELS:
        if not os.path.exists(F):
            print("[SKIP] not found: %s" % F)
            continue
        analyze(F, label, offs, substr)
    print("All txt outputs in: %s" % OUT)