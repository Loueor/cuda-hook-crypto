#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析 hook_stage2.log。

日志由若干「小节(section)」组成,每节以一行 cuLibraryLoadData 开头,
到 DIFF MATCH 附近结束。本脚本按节解析，提取每节的关键信息并汇总统计。

用法:
    python3 analyze_hook_log.py /path/to/hook_stage2.log
    python3 analyze_hook_log.py /path/to/hook_stage2.log --csv out.csv

每节提取:
    - api        : cuLibraryLoadData 这个会变的词
    - code       : code=0x...
    - type       : type=...
    - magic      : magic=0x...
    - from       : from=...（来源 .so）
    - fbdec      : 下一行的 FBDEC 信息（plain / decompressed，含 arch、压缩前后大小）
    - parser     : parse_fatbin 的 best_sm / target_sm / elf 数 / max_sm
    - kernels    : 本节 kernel 数（registered）
    - library    : library=0x...（库句柄）
    - mod        : mod=0x...（模块句柄）
    - fix 列表   : 每个 FIX 的 name / scanned / fixed / pokefail
    - any_fixed  : 本节是否存在 fixed>0
"""

import sys
import re
import argparse
import csv

# ---- 正则 ----
RE_LOAD = re.compile(
    r'(cuLibraryLoadData):\s*'
    r'code=(?P<code>0x[0-9a-fA-F]+)\s+'
    r'type=(?P<type>\S+)\s+'
    r'magic=(?P<magic>0x[0-9a-fA-F]+)\s+'
    r'from=(?P<from>\S+)'
)
RE_FBDEC_PLAIN = re.compile(
    r'FBDEC:\s*best ELF arch=(?P<arch>\d+)\s+entry@(?P<entry>0x[0-9a-fA-F]+)\s+is plain'
)
RE_FBDEC_DECOMP = re.compile(
    r'FBDEC:\s*decompressed ELF arch=(?P<arch>\d+)\s+entry@(?P<entry>0x[0-9a-fA-F]+):\s*'
    r'(?P<comp>\d+)\s*\(compressed\)\s*→\s*(?P<bare>\d+)'
)
RE_PARSER_SEL = re.compile(
    r'parse_fatbin:\s*selected best_sm=(?P<best>\d+)\s*'
    r'\(target_sm=(?P<target>\d+),\s*(?P<elf>\d+)\s+ELF\(s\) in fatbin,\s*max_sm=(?P<max>\d+)\)'
)
RE_PARSER_FOUND = re.compile(r'parse_fatbin:\s*(?P<n>\d+)\s+kernel\(s\) found in (?P<bytes>\d+) bytes')
RE_REGISTERED = re.compile(r'→\s*(?P<n>\d+)\s+kernels registered for library=(?P<lib>0x[0-9a-fA-F]+)')
RE_DUAL = re.compile(r'dual-registered\s+(?P<n>\d+)\s+kernels under mod=(?P<mod>0x[0-9a-fA-F]+)')
RE_FIX = re.compile(
    r"FIX\s+'(?P<name>[^']+)':\s*scanned=(?P<scanned>\d+)\s+fixed=(?P<fixed>\d+)\s+pokefail=(?P<pokefail>\d+)"
)


def new_section():
    return {
        "api": None, "code": None, "type": None, "magic": None, "from": None,
        "fbdec": None, "parser_sel": None, "kernels_found": None,
        "library": None, "mod": None, "fixes": [],
    }


def parse(path):
    sections = []
    cur = None
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = RE_LOAD.search(line)
            if m:  # 新节开始
                if cur is not None:
                    sections.append(cur)
                cur = new_section()
                cur["api"] = m.group(1)
                cur["code"] = m.group("code")
                cur["type"] = m.group("type")
                cur["magic"] = m.group("magic")
                cur["from"] = m.group("from")
                continue
            if cur is None:
                continue  # 还没遇到第一个节头，跳过

            m = RE_FBDEC_PLAIN.search(line)
            if m:
                cur["fbdec"] = {"mode": "plain", "arch": m.group("arch"),
                                "entry": m.group("entry"), "comp": None, "bare": None}
                continue
            m = RE_FBDEC_DECOMP.search(line)
            if m:
                cur["fbdec"] = {"mode": "decompressed", "arch": m.group("arch"),
                                "entry": m.group("entry"), "comp": int(m.group("comp")),
                                "bare": int(m.group("bare"))}
                continue
            m = RE_PARSER_SEL.search(line)
            if m:
                cur["parser_sel"] = {"best_sm": m.group("best"), "target_sm": m.group("target"),
                                     "elf": int(m.group("elf")), "max_sm": m.group("max")}
                continue
            m = RE_PARSER_FOUND.search(line)
            if m:
                cur["kernels_found"] = int(m.group("n"))
                continue
            m = RE_REGISTERED.search(line)
            if m:
                cur["library"] = m.group("lib")
                continue
            m = RE_DUAL.search(line)
            if m:
                cur["mod"] = m.group("mod")
                continue
            m = RE_FIX.search(line)
            if m:
                cur["fixes"].append({
                    "name": m.group("name"),
                    "scanned": int(m.group("scanned")),
                    "fixed": int(m.group("fixed")),
                    "pokefail": int(m.group("pokefail")),
                })
                continue
        if cur is not None:
            sections.append(cur)
    return sections


def short(s, n=70):
    if s is None:
        return "-"
    return s if len(s) <= n else "…" + s[-(n - 1):]


def report(sections):
    print("=" * 100)
    print(f"共解析到 {len(sections)} 个小节(section)\n")

    sec_with_fixed = 0
    total_kernels = 0
    total_fix_lines = 0
    total_fixed = 0
    from_counter = {}
    type_counter = {}

    for i, s in enumerate(sections, 1):
        fixes = s["fixes"]
        any_fixed = any(fx["fixed"] > 0 for fx in fixes)
        sum_fixed = sum(fx["fixed"] for fx in fixes)
        if any_fixed:
            sec_with_fixed += 1
        total_kernels += (s["kernels_found"] or 0)
        total_fix_lines += len(fixes)
        total_fixed += sum_fixed
        from_counter[s["from"]] = from_counter.get(s["from"], 0) + 1
        type_counter[s["type"]] = type_counter.get(s["type"], 0) + 1

        fb = s["fbdec"]
        if fb is None:
            fb_str = "-"
        elif fb["mode"] == "plain":
            fb_str = f"plain arch={fb['arch']}"
        else:
            fb_str = f"decompressed arch={fb['arch']} {fb['comp']}→{fb['bare']}B"
        ps = s["parser_sel"]
        ps_str = (f"best_sm={ps['best_sm']} target={ps['target_sm']} elf={ps['elf']} max={ps['max_sm']}"
                  if ps else "-")

        print(f"[节 {i}] api={s['api']}")
        print(f"    type   = {s['type']}")
        print(f"    from   = {short(s['from'])}")
        print(f"    code   = {s['code']}   magic={s['magic']}")
        print(f"    句柄   : library={s['library']}  mod={s['mod']}")
        print(f"    FBDEC  : {fb_str}")
        print(f"    PARSER : {ps_str}")
        print(f"    kernels: found={s['kernels_found']}  FIX行数={len(fixes)}")
        flag = "★ 有 fixed>0" if any_fixed else "fixed 全为 0"
        print(f"    FIX    : {flag}  (本节 fixed 合计={sum_fixed})")
        for fx in fixes:
            if fx["fixed"] > 0:
                print(f"        >> fixed={fx['fixed']:<4} scanned={fx['scanned']:<5} {short(fx['name'],60)}")
        print()

    print("=" * 100)
    print("汇总:")
    print(f"  小节总数            : {len(sections)}")
    print(f"  存在 fixed>0 的小节 : {sec_with_fixed}")
    print(f"  kernel 总数(found)  : {total_kernels}")
    print(f"  FIX 行总数          : {total_fix_lines}")
    print(f"  fixed 总数          : {total_fixed}")
    print(f"  涉及来源(from)数    : {len(from_counter)}")
    for frm, c in sorted(from_counter.items(), key=lambda x: -x[1]):
        print(f"      {c:>4} × {short(frm)}")
    print(f"  type 分布:")
    for t, c in sorted(type_counter.items(), key=lambda x: -x[1]):
        print(f"      {c:>4} × {t}")
    print("=" * 100)

    # ---- 按 from / type 分组统计 fixed>0 的情况 ----
    # 口径：每条 FIX 行(=一个kernel)只要 fixed>0 就计一行
    def group_stats(key_fn):
        g = {}
        for s in sections:
            k = key_fn(s)
            d = g.setdefault(k, {"sections": 0, "sec_with_fixed": 0,
                                 "fixline_gt0": 0, "sum_fixed": 0})
            d["sections"] += 1
            sum_fixed = sum(fx["fixed"] for fx in s["fixes"])
            d["sum_fixed"] += sum_fixed
            if any(fx["fixed"] > 0 for fx in s["fixes"]):
                d["sec_with_fixed"] += 1
            d["fixline_gt0"] += sum(1 for fx in s["fixes"] if fx["fixed"] > 0)
        return g

    def print_group(title, g):
        print(f"\n{title}（仅列出存在 fixed>0 的分组）")
        print(f"  {'节数':>6} {'有fixed节数':>12} {'fixed>0行数':>12} {'fixed累计':>10}  键")
        rows = [(k, d) for k, d in g.items() if d["fixline_gt0"] > 0]
        if not rows:
            print("  （无 fixed>0 的分组）")
            return
        for k, d in sorted(rows, key=lambda x: -x[1]["fixline_gt0"]):
            print(f"  {d['sections']:>6} {d['sec_with_fixed']:>12} "
                  f"{d['fixline_gt0']:>12} {d['sum_fixed']:>10}  {short(k)}")

    print("\n" + "=" * 100)
    print("分组统计：fixed > 0 的情况（按 FIX 行计数）")
    print_group("【按 from 分组】", group_stats(lambda s: s["from"]))
    print_group("【按 type 分组】", group_stats(lambda s: s["type"]))
    print("=" * 100)


def to_csv(sections, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "api", "type", "from", "code", "magic",
                    "library", "mod", "fbdec_mode", "fbdec_arch",
                    "best_sm", "target_sm", "kernels_found",
                    "fix_lines", "any_fixed", "sum_fixed"])
        for i, s in enumerate(sections, 1):
            fb = s["fbdec"] or {}
            ps = s["parser_sel"] or {}
            sum_fixed = sum(fx["fixed"] for fx in s["fixes"])
            any_fixed = any(fx["fixed"] > 0 for fx in s["fixes"])
            w.writerow([i, s["api"], s["type"], s["from"], s["code"], s["magic"],
                        s["library"], s["mod"], fb.get("mode"), fb.get("arch"),
                        ps.get("best_sm"), ps.get("target_sm"), s["kernels_found"],
                        len(s["fixes"]), int(any_fixed), sum_fixed])
    print(f"已写出 CSV: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logfile")
    ap.add_argument("--csv", default=None, help="可选：导出每节汇总到 CSV")
    args = ap.parse_args()
    sections = parse(args.logfile)
    report(sections)
    if args.csv:
        to_csv(sections, args.csv)


if __name__ == "__main__":
    main()