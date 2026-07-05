#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_fix_logs.py
===================
对比多个 hook 日志里 FIX (HOOK_FIX_GPU_TEXT) / DIFF (HOOK_DIFF_RELOC) 的结果,
检查同一个 kernel 在多次运行之间是否得到一致的"被 driver 改动"指纹.

★ 关键 (v2 修正): 一个 kernel 在一次运行里可能被 load 多次, 而且多次 load 的 FIX
   结果可以合理地不同 —— 例如第一次 fixed=1、第二次 fixed=0 (多半是 driver 模块去重 +
   FIX 第一次已写回, 第二次读到的就是已修好的内存). 这是稳定模式, 不是抖动.
   所以本脚本按【每次 load 一条记录】组成的多重集 (multiset) 来比:
       run A 的 load 记录多重集  ==  run B 的多重集   →   一致
   只要每次运行产出同样的 "load 结果集合", 就算一致, 哪怕单次运行内部多次 load 互不相同.

每次 load 一条记录 = (FIX 汇总 {fixed/scanned/...}, 该次 restored 的偏移集合).
判定 driver relocation 是否确定: 看跨运行这个多重集是否一致.

用法:
    python3 compare_fix_logs.py                          # 默认 glob smoke_logs/hook_stage2*.log
    python3 compare_fix_logs.py smoke_logs/hook_stage2*.log
    python3 compare_fix_logs.py a.log b.log c.log
    python3 compare_fix_logs.py --only-changed ...       # 只看 driver 真改过的 kernel
    python3 compare_fix_logs.py --demangle ...           # 名字用 c++filt 反编 (若装了)
    python3 compare_fix_logs.py --show-consistent ...    # 默认不打印一致的; 加这个才列出来
    python3 compare_fix_logs.py --no-check ...            # 跳过 'fixed 数 vs restored 行数' 结构自检
    python3 compare_fix_logs.py --out result.txt ...     # 输出同时存到 result.txt
"""

import sys
import re
import glob
import os
import shutil
import subprocess
from collections import defaultdict, Counter

RE_FIX_SUM = re.compile(
    r"FIX '([^']+)': scanned=(\d+) fixed=(\d+) pokefail=(\d+) \((\d+) segs, (\d+) B\)")
RE_FIX_OFF = re.compile(
    r"FIX '([^']+)': restored \.text\+0x([0-9a-fA-F]+)")
RE_DIFF_SUM = re.compile(
    r"DIFF '([^']+)': scanned=(\d+) changed=(\d+) \(known=(\d+) missed=(\d+)\)")
RE_DIFF_OFF = re.compile(
    r"DIFF '([^']+)' \.text\+0x([0-9a-fA-F]+) ")


class _Tee:
    """同时写多个流 (屏幕 + 文件)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _extract_out(argv):
    """取出 --out <file> / --out=<file> / -o <file>, 返回 (out_path, 剩余 argv)."""
    out = None
    rest = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--out", "-o"):
            if i + 1 < len(argv):
                out = argv[i + 1]
                i += 2
                continue
            i += 1
            continue
        if a.startswith("--out="):
            out = a.split("=", 1)[1]
            i += 1
            continue
        rest.append(a)
        i += 1
    return out, rest


def parse_file(path):
    """
    返回 {kernel_name: [load_record, ...]}, 按出现顺序.
    load_record = (summary_tuple, frozenset(offsets))
      summary_tuple = ('fix',  scanned, fixed,   pokefail, segs, bytes)
                   或 ('diff', scanned, changed, known,    missed)
    一个 summary 行 = 一次 load 的结束; 它之前为该 kernel 累积的 restored/detail 偏移归这次 load.
    """
    records = defaultdict(list)
    pend = defaultdict(set)   # name -> 本次 load 累积的偏移
    with open(path, "r", errors="replace") as f:
        for line in f:
            if "FIX '" in line:
                m = RE_FIX_OFF.search(line)
                if m:
                    pend[m.group(1)].add(int(m.group(2), 16))
                    continue
                m = RE_FIX_SUM.search(line)
                if m:
                    n = m.group(1)
                    summ = ("fix", int(m.group(2)), int(m.group(3)),
                            int(m.group(4)), int(m.group(5)), int(m.group(6)))
                    records[n].append((summ, frozenset(pend[n])))
                    pend[n] = set()
                    continue
            if "DIFF '" in line:
                m = RE_DIFF_OFF.search(line)
                if m:
                    pend[m.group(1)].add(int(m.group(2), 16))
                    continue
                m = RE_DIFF_SUM.search(line)
                if m:
                    n = m.group(1)
                    summ = ("diff", int(m.group(2)), int(m.group(3)),
                            int(m.group(4)), int(m.group(5)))
                    records[n].append((summ, frozenset(pend[n])))
                    pend[n] = set()
                    continue
    # EOF: pend 里还剩的 = 有 restored 行但后面没等到 summary (孤立行)
    orphans = [(n, len(offs)) for n, offs in pend.items() if offs]
    return records, orphans


def multiset(records):
    """某文件里某 kernel 的 load 记录列表 → 可哈希多重集 (用于跨文件分组比较)."""
    return frozenset(Counter(records).items())


def rec_changed(records):
    """这些 load 里 driver 是否改过 (fix:fixed>0 / diff:changed>0)."""
    return any(summ[2] > 0 for summ, _ in records)


def fixed_signature(records):
    """各次 load 的 fixed/changed 数, 排序成元组 (忽略偏移, 用于判断'改动数'是否变)."""
    return tuple(sorted(summ[2] for summ, _ in records))


def fmt_offs(offs):
    if not offs:
        return ""
    o = sorted(offs)
    s = ",".join("0x%x" % x for x in o[:12])
    if len(o) > 12:
        s += ",…(+%d)" % (len(o) - 12)
    return " @" + s


def fmt_load(summ, offs):
    if summ[0] == "fix":
        return "fixed=%d%s" % (summ[2], fmt_offs(offs))
    return "changed=%d(missed=%d)%s" % (summ[2], summ[4], fmt_offs(offs))


def fmt_multiset(records):
    """显示成: 'N 次 load: [fixed=1 @0x4cd0] + [fixed=0]' (按内容排序, ×K 表示重复)."""
    c = Counter(records)
    parts = []
    for (summ, offs), cnt in sorted(c.items(), key=lambda kv: fmt_load(*kv[0])):
        tag = (" ×%d" % cnt) if cnt > 1 else ""
        parts.append("[%s]%s" % (fmt_load(summ, offs), tag))
    return "%d 次 load: %s" % (len(records), " + ".join(parts))


def build_demangle_map(names, enabled):
    if not enabled:
        return {n: n for n in names}
    cxxfilt = shutil.which("c++filt")
    if not cxxfilt:
        sys.stderr.write("(--demangle: 没找到 c++filt, 用原始名字)\n")
        return {n: n for n in names}
    names = list(names)
    try:
        p = subprocess.run([cxxfilt], input="\n".join(names),
                           capture_output=True, text=True, timeout=30)
        outs = p.stdout.splitlines()
        if len(outs) == len(names):
            return dict(zip(names, outs))
    except Exception as e:
        sys.stderr.write("(--demangle 失败: %s)\n" % e)
    return {n: n for n in names}


def resolve_files(args):
    files = []
    for a in args:
        g = sorted(glob.glob(a))
        if g:
            files.extend(g)
        elif os.path.exists(a):
            files.append(a)
    seen, uniq = set(), []
    for f in files:
        rf = os.path.realpath(f)
        if rf not in seen:
            seen.add(rf)
            uniq.append(f)
    return uniq


def _run(argv):
    flags = set(a for a in argv if a.startswith("--"))
    args = [a for a in argv if not a.startswith("--")]
    only_changed = "--only-changed" in flags
    do_demangle = "--demangle" in flags
    show_consistent = ("--show-consistent" in flags) or ("--show-stable" in flags)
    do_check = "--no-check" not in flags

    if not args:
        args = ["smoke_logs/hook_stage2*.log", "hook_stage2*.log"]
    files = resolve_files(args)
    if len(files) < 2:
        print("需要至少 2 个日志文件来对比. 实际找到 %d 个:" % len(files))
        for f in files:
            print("   ", f)
        print("\n示例: python3 %s smoke_logs/hook_stage2*.log"
              % os.path.basename(sys.argv[0]))
        return 1

    print("对比 %d 个日志文件:" % len(files))
    per_file = {}
    orphans_by_file = {}
    for f in files:
        recs, orph = parse_file(f)
        per_file[f] = recs
        orphans_by_file[f] = orph
        n_changed = sum(1 for r in recs.values() if rec_changed(r))
        n_off = sum(len(offs) for r in recs.values() for _, offs in r)
        n_loads = sum(len(r) for r in recs.values())
        print("  %-44s  kernels=%-5d  loads=%-5d  改过的=%-3d  改动偏移数=%d"
              % (os.path.basename(f), len(recs), n_loads, n_changed, n_off))
    print()

    # ──── 结构自检: 每个 fixed=N 是否正好对应 N 个 restored 行 ────
    #   (FIX 每成功写回一条就打一行 restored 并 fixed++; 写回失败计 pokefail.
    #    所以 fixed=N ⟺ N 行 restored. 这里逐次 load 核对, 并查孤立 restored 行.)
    if do_check:
        print("──── 结构自检: 每个 fixed=N 是否正好对应 N 个 restored 行 ────")
        tot_loads = tot_fix = 0
        mismatches = []
        for f in files:
            for name, recs in per_file[f].items():
                for idx, (summ, offs) in enumerate(recs, 1):
                    tot_loads += 1
                    expected = summ[2]          # fix:fixed / diff:changed
                    if expected > 0:
                        tot_fix += 1
                    if len(offs) != expected:
                        kind = "fixed" if summ[0] == "fix" else "changed"
                        mismatches.append((f, name, idx, kind, expected, len(offs)))
        orphan_list = [(f, n, c) for f in files
                       for (n, c) in orphans_by_file.get(f, [])]
        if not mismatches and not orphan_list:
            print("  ✓ %d 文件共 %d 次 load (fixed>0 的 %d 次) 全部相符: "
                  "fixed=N 恰好 N 行 restored, 无孤立 restored 行."
                  % (len(files), tot_loads, tot_fix))
        else:
            if mismatches:
                print("  ✗ %d 处 fixed 数 ≠ restored 行数:" % len(mismatches))
                for f, name, idx, kind, exp, cnt in mismatches[:40]:
                    print("     %-30s '%s' load#%d: %s=%d 但 restored=%d"
                          % (os.path.basename(f), name, idx, kind, exp, cnt))
                if len(mismatches) > 40:
                    print("     … 还有 %d 处" % (len(mismatches) - 40))
            if orphan_list:
                print("  ✗ %d 处孤立 restored 行 (有 restored 但后面没 summary):"
                      % len(orphan_list))
                for f, name, c in orphan_list[:40]:
                    print("     %-30s '%s': %d 行" % (os.path.basename(f), name, c))
        print()

    all_names = set()
    for recs in per_file.values():
        all_names.update(recs.keys())
    if not all_names:
        print("没有解析到任何 FIX/DIFF 行. 确认日志是 stage 2 (HOOK_FIX_GPU_TEXT=1) 且 info 级别.")
        return 1

    dm = build_demangle_map(all_names, do_demangle)

    consistent, inconsistent, partial = [], [], []
    nfiles = len(files)
    for name in all_names:
        present = [f for f in files if name in per_file[f]]
        fps = defaultdict(list)
        for f in present:
            fps[multiset(per_file[f][name])].append(f)
        has_change = any(rec_changed(per_file[f][name]) for f in present)
        if only_changed and not has_change:
            continue
        rec = (name, present, dict(fps), has_change)
        if len(present) < nfiles:
            partial.append(rec)
        elif len(fps) == 1:          # 所有文件的 load 多重集都一样 → 一致
            consistent.append(rec)
        else:
            inconsistent.append(rec)

    # 给不一致的 kernel 再分类
    def incon_kind(name, present):
        sigs, scans, any_change = set(), set(), False
        for f in present:
            recs = per_file[f][name]
            sigs.add(fixed_signature(recs))
            for summ, _ in recs:
                scans.add(summ[1])
                if summ[2] > 0:
                    any_change = True
        size_varies = (len(scans) > 1)
        if len(sigs) > 1:
            return "COUNT", size_varies    # 改动数跨运行变化 (最危险, 含 0↔N)
        if any_change:
            return "OFFSET", size_varies   # 改动数相同, 偏移不同
        return "META", size_varies         # driver 没改, 仅大小/段不同

    KIND_LABEL = {
        "COUNT":  "★ 改动数跨运行变化 (含 fixed 0↔N) —— 最危险, 加密会时好时坏",
        "OFFSET": "改动数相同, 但偏移不同",
        "META":   "driver 没改过, 仅 .text 大小/段不同 (同名 kernel 的不同编译实例)",
    }
    KIND_ORDER = {"COUNT": 0, "OFFSET": 1, "META": 2}

    incon_info     = [(r, incon_kind(r[0], r[1])) for r in inconsistent]
    counts_changed = [r for (r, (k, _)) in incon_info if k == "COUNT"]
    incon_changed  = [r for r in inconsistent if r[3]]
    cons_changed   = [r for r in consistent if r[3]]
    cons_unchanged = [r for r in consistent if not r[3]]
    total = len(consistent) + len(inconsistent) + len(partial)

    print("=" * 72)
    print("结果 (共 %d 个 kernel; 已按【每次 load】多重集跨运行对比):" % total)
    print("  一致 · driver 从不碰 (每次 fixed=0)        : %d" % len(cons_unchanged))
    print("  一致 · 每次运行的 load 结果集合都相同      : %d" % len(cons_changed))
    print("  不一致                                    : %d  (其中改动数跨运行变化 %d 个)"
          % (len(inconsistent), len(counts_changed)))
    print("  仅部分文件出现                            : %d" % len(partial))
    print("=" * 72)

    if inconsistent:
        print("\n★★★ 不一致的 kernel ★★★")
        for r, (kind, size_varies) in sorted(
                incon_info, key=lambda x: (KIND_ORDER[x[1][0]], x[0][0])):
            name, present, fps, has_change = r
            note = "   [.text 大小也变了 → 很可能根本是不同 cubin]" if size_varies else ""
            print("\n● %s" % dm.get(name, name))
            print("    类型: %s%s" % (KIND_LABEL[kind], note))
            for ms, fs in fps.items():
                recs = per_file[fs[0]][name]   # 同组 multiset 相同, 取任一文件显示
                print("    变体: %s" % fmt_multiset(recs))
                print("          出现于 %d/%d: %s"
                      % (len(fs), nfiles,
                         ", ".join(os.path.basename(f) for f in fs)))
    else:
        print("\n✓ 没有任何不一致 —— 每次运行产出的 load 结果集合都相同.")

    if show_consistent:
        if cons_changed:
            print("\n── 一致 且 driver 改过的 kernel (%d 个; 稳定的 reloc) ──"
                  % len(cons_changed))
            for name, present, fps, has_change in sorted(cons_changed, key=lambda r: r[0]):
                print("  %s" % dm.get(name, name))
                print("     %s" % fmt_multiset(per_file[present[0]][name]))
        if cons_unchanged:
            print("\n── 一致 且 driver 从不碰 (每次 fixed=0) 的 kernel (%d 个) ──"
                  % len(cons_unchanged))
            for name, *_ in sorted(cons_unchanged, key=lambda r: r[0]):
                print("  %s" % dm.get(name, name))

    if partial:
        print("\n── 仅在部分文件出现的 kernel (%d 个; 多半那次没走到该代码路径) ──"
              % len(partial))
        for name, present, fps, has_change in sorted(
                partial, key=lambda r: (-len(r[1]), r[0]))[:60]:
            mark = " [driver 改过]" if has_change else ""
            print("  %d/%d  %s%s" % (len(present), nfiles, dm.get(name, name), mark))
        if len(partial) > 60:
            print("  … 还有 %d 个" % (len(partial) - 60))

    meta_only = [r for (r, (k, _)) in incon_info if k == "META"]
    print("\n" + "=" * 72)
    if not incon_changed:
        print("✓ 判定: 所有 driver 改过的 kernel, 每次运行产出的 load 结果集合都一致")
        print("        → 在你这套环境里 driver relocation 是确定性的, reloc 偏移可缓存/学习 (方案 C 可行).")
        if meta_only:
            print("  注: 有 %d 个 kernel 仅 .text 大小/段不同、driver 没碰, "
                  "是同名 kernel 的不同编译实例, 不影响 reloc 结论." % len(meta_only))
    else:
        print("✗ 判定: 有 %d 个 driver 改过的 kernel 跨运行不一致 (见上面 ★)" % len(incon_changed))
        if counts_changed:
            print("        其中 %d 个是改动数跨运行变化 (同一 kernel 跨运行被改的次数不同) —— 最危险." % len(counts_changed))
        print("        → relocation 不完全确定, 逐个看 ★ 部分.")
    print("=" * 72)
    return 0


def main(argv):
    out_path, argv = _extract_out(argv)
    if out_path is None:
        out_path = "compare_fix_result.txt"
    try:
        fh = open(out_path, "w", encoding="utf-8")
    except Exception as e:
        sys.stderr.write("打不开输出文件 %s: %s (只打到屏幕)\n" % (out_path, e))
        return _run(argv)
    real_stdout = sys.stdout
    sys.stdout = _Tee(real_stdout, fh)
    try:
        rc = _run(argv)
    finally:
        sys.stdout = real_stdout
        fh.close()
    print("\n结果已保存到: %s" % out_path)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))