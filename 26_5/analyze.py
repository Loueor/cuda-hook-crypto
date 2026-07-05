#!/usr/bin/env python3
"""
analyze.py — 解析 results/ 下所有实验, 出汇总表 / 配对对比表 / monitor(API) 表 / 趋势图.

适配实验表:
  A(2) / B(B1~B34, in轴+out轴各9点, 含 640/768/896/1152 细网格) / C(4) / D / E(E1~E9, NVBit monitor)

用法 (在 ~/LLM_test/26_5/ 目录下):
    python3 analyze.py                  # 全部: full + overhead + monitor + 趋势图, CSV+HTML
    python3 analyze.py --results-dir DIR
    python3 analyze.py --pairs-only     # 只看 baseline vs copy_only 对比
    python3 analyze.py --full-only      # 只生成完整汇总表
    python3 analyze.py --monitor-only   # 只生成 monitor(E 组) API 表
    python3 analyze.py --no-html        # 不生成 HTML, 只 CSV + 终端 (PNG 仍会出)
    python3 analyze.py --no-plots       # 不画趋势图

输出:
    analysis_full_table.csv       每个实验一行, 所有指标
    analysis_overhead_table.csv   每对(none vs copy_only/monitor)每指标一行: baseline/hooked/Δ差值/Δ%
    analysis_monitor_table.csv    E 组每实验一行: API 调用次数 + HtoD/DtoH 字节 + 显存
    analysis_hook_table.csv       copy_only 每实验一行: DISPATCH + COPY 统计
    analysis_plot_<metric>.png    每个指标一张 2x2 趋势图
    analysis_report.html          上述所有表 + 趋势图(浏览器打开, overhead 红绿标注)
"""

import argparse
import base64
import csv
import html as html_mod
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# matplotlib 可选: 没装就跳过画图, 不让整个分析崩
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
    _MPL_ERR = ""
except Exception as _e:  # pragma: no cover
    _HAS_MPL = False
    _MPL_ERR = str(_e)

# ──────────────────────────────────────────────────────────────
# 配对配置: (label, baseline_id, hooked_id, description)
# 已对齐当前 experiments.txt 的 B1~B34(含细网格) / C / D / E
# Input/Output 轴均按长度升序排列, 中心点(B1/B2, in=out=512)同时是两条轴的 512 点
# ──────────────────────────────────────────────────────────────
PAIRS = [
    ("A",           "A1",  "A2",  "工业 baseline (concur=100, in=512/out=512)"),
    ("B_center",    "B1",  "B2",  "B 中心 (concur=50, in=512/out=512)"),
    # ── Input 轴 (固定 out=512), 按 in 升序 ──
    ("B_in_128",    "B3",  "B4",  "Input=128 (out=512)"),
    ("B_in_256",    "B5",  "B6",  "Input=256 (out=512)"),
    ("B_in_640",    "B19", "B20", "Input=640 (out=512)"),
    ("B_in_768",    "B21", "B22", "Input=768 (out=512)"),
    ("B_in_896",    "B23", "B24", "Input=896 (out=512)"),
    ("B_in_1024",   "B7",  "B8",  "Input=1024 (out=512)"),
    ("B_in_1152",   "B25", "B26", "Input=1152 (out=512)"),
    ("B_in_2048",   "B9",  "B10", "Input=2048 (out=512)"),
    # ── Output 轴 (固定 in=512), 按 out 升序 ──
    ("B_out_128",   "B11", "B12", "Output=128 (in=512)"),
    ("B_out_256",   "B13", "B14", "Output=256 (in=512)"),
    ("B_out_640",   "B27", "B28", "Output=640 (in=512)"),
    ("B_out_768",   "B29", "B30", "Output=768 (in=512)"),
    ("B_out_896",   "B31", "B32", "Output=896 (in=512)"),
    ("B_out_1024",  "B15", "B16", "Output=1024 (in=512)"),
    ("B_out_1152",  "B33", "B34", "Output=1152 (in=512)"),
    ("B_out_2048",  "B17", "B18", "Output=2048 (in=512)"),
    # ── C ──
    ("C_eager",     "C1",  "C2",  "Eager 模式 (--enforce-eager)"),
    ("C_offload",   "C3",  "C4",  "CPU offload (--cpu-offload-gb 4)"),
    # ── D ──
    ("D_swap",      "D1",  "D2",  "KV swap (in/out=2048, concur=200, max-num-seqs=256)"),
    # ── E: monitor(NVBit) vs none, baseline 复用 B 同负载的 none(concur=50/rps=8/n=400) ──
    #    "hooked"列实际是 monitor。注意 E 没有细网格, 仅 128/256/512/1024/2048
    ("E_center",    "B1",  "E1", "monitor vs none, in=512/out=512 (concur=50)"),
    ("E_in_128",    "B3",  "E2", "monitor vs none, in=128 (out=512)"),
    ("E_in_256",    "B5",  "E3", "monitor vs none, in=256 (out=512)"),
    ("E_in_1024",   "B7",  "E4", "monitor vs none, in=1024 (out=512)"),
    ("E_in_2048",   "B9",  "E5", "monitor vs none, in=2048 (out=512)"),
    ("E_out_128",   "B11", "E6", "monitor vs none, out=128 (in=512)"),
    ("E_out_256",   "B13", "E7", "monitor vs none, out=256 (in=512)"),
    ("E_out_1024",  "B15", "E8", "monitor vs none, out=1024 (in=512)"),
    ("E_out_2048",  "B17", "E9", "monitor vs none, out=2048 (in=512)"),
]

# E 组 monitor 实验(用于 API/字节统计表): (monitor_exp_id, description)
MONITOR_EXPS = [
    ("E1", "in=512/out=512 (中心)"),
    ("E2", "in=128/out=512"),
    ("E3", "in=256/out=512"),
    ("E4", "in=1024/out=512"),
    ("E5", "in=2048/out=512"),
    ("E6", "in=512/out=128"),
    ("E7", "in=512/out=256"),
    ("E8", "in=512/out=1024"),
    ("E9", "in=512/out=2048"),
]

# 预期的全局服务器参数(对应 lib_bench.sh 的 std_args)，用于和实际 server_args.txt 对比。
EXPECTED_SERVER_ARGS = {
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "quantization": "awq",
    "dtype": "float16",
    "gpu-memory-utilization": "0.70",
    "max-num-seqs": "128",
    "max-num-batched-tokens": "4096",
    "enable-chunked-prefill": "(flag)",
    "port": "8000",
}

# vllm bench json 里要提取的字段
METRICS = [
    "duration", "completed", "failed",
    "max_concurrent_requests", "max_output_tokens_per_s",
    "total_input_tokens", "total_output_tokens",
    "request_throughput", "output_throughput", "total_token_throughput",
    "mean_ttft_ms",  "median_ttft_ms",  "p99_ttft_ms",
    "mean_tpot_ms",  "median_tpot_ms",  "p99_tpot_ms",
    "mean_itl_ms",   "median_itl_ms",   "p99_itl_ms",
]

# overhead 表 / 趋势图展示哪些指标: (metric, direction, label, unit)
# 延迟类有 mean+p99; 吞吐类是整次运行的聚合值(vllm bench 不产出 p99 吞吐)
OVERHEAD_METRICS = [
    ("mean_ttft_ms",       "lower_better",  "首 token 延迟 (均值)", "ms"),
    ("p99_ttft_ms",        "lower_better",  "首 token 延迟 (P99)",  "ms"),
    ("mean_tpot_ms",       "lower_better",  "每 token 延迟 (均值)", "ms"),
    ("p99_tpot_ms",        "lower_better",  "每 token 延迟 (P99)",  "ms"),
    ("output_throughput",  "higher_better", "Output 吞吐 (tok/s)",  "tok/s"),
    ("request_throughput", "higher_better", "请求吞吐 (req/s)",     "req/s"),
]


# ──────────────────────────────────────────────────────────────
# 配置文件解析: experiments.txt / server_args.txt / hook_env.txt
# ──────────────────────────────────────────────────────────────
def parse_experiments_txt(results_dir: Path):
    """找 experiments.txt(在 results_dir 或其父目录), 解析成 {exp_id: dict}。"""
    cand = [results_dir / "experiments.txt",
            results_dir.parent / "experiments.txt"]
    path = next((p for p in cand if p.exists()), None)
    if path is None:
        return {}, None
    exps = {}
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        exp_id, hook, in_len, out_len, rps, n, concur = parts[:7]
        extra = parts[7] if len(parts) >= 8 else "$"
        if extra == "$":
            extra = ""
        exps[exp_id.strip()] = {
            "hook": hook.strip(), "in": in_len.strip(), "out": out_len.strip(),
            "rps": rps.strip(), "n": n.strip(), "concur": concur.strip(),
            "server_extra": extra.strip(),
        }
    return exps, path


def parse_server_args(path: Path):
    """解析 server_args.txt -> {arg_key: value}，提取所有 --xxx [yyy]。"""
    if not path.exists():
        return {}
    txt = open(path, errors="replace").read()
    args = {}
    for t in re.findall(r"--[\w-]+(?:\s+[^\s\\]+)?", txt):
        bits = t.split(None, 1)
        key = bits[0].lstrip("-")
        args[key] = bits[1] if len(bits) > 1 else "(flag)"
    return args


def parse_hook_env(path: Path):
    """解析 hook_env.txt -> {KEY: VALUE}（none 模式为空文件 -> {}）。"""
    if not path.exists():
        return {}
    env = {}
    for line in open(path, errors="replace"):
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


def find_exp_dir(results_dir: Path, exp_id: str):
    """exp_id 'A1' → results/A1_*  (用前缀+下划线精确匹配, 避免 B1 命中 B11)"""
    matches = [m for m in results_dir.glob(f"{exp_id}_*") if m.is_dir()]
    if not matches:
        return None
    if len(matches) > 1:
        print(f"⚠ {exp_id} 命中多个目录, 取第一个: {[m.name for m in matches]}",
              file=sys.stderr)
    return matches[0]


def load_bench_json(results_dir: Path, exp_id: str):
    d = find_exp_dir(results_dir, exp_id)
    if d is None:
        return None
    f = d / "bench.json"
    if not f.exists():
        return None
    try:
        with open(f) as fp:
            return json.load(fp)
    except Exception as e:
        print(f"⚠ {exp_id}: bench.json 解析失败 - {e}", file=sys.stderr)
        return None


def load_gpu_stats(results_dir: Path, exp_id: str):
    """从 gpu_monitor.csv 算峰值显存 + 平均/峰值利用率"""
    d = find_exp_dir(results_dir, exp_id)
    if d is None:
        return {}
    f = d / "gpu_monitor.csv"
    if not f.exists():
        return {}
    mem_used, util = [], []
    try:
        with open(f) as fp:
            for row in csv.DictReader(fp):
                try:
                    mem_used.append(int(row["mem_used_mb"]))
                    util.append(int(row["gpu_util_pct"]))
                except (KeyError, ValueError):
                    continue
    except Exception:
        return {}
    if not mem_used:
        return {}
    return {
        "gpu_peak_mem_mb":  max(mem_used),
        "gpu_avg_util_pct": round(sum(util) / len(util), 1),
        "gpu_peak_util_pct": max(util) if util else "",
    }


def load_status(results_dir: Path, exp_id: str) -> str:
    d = find_exp_dir(results_dir, exp_id)
    if d is None:
        return "MISSING"
    f = d / "status.txt"
    return f.read_text().strip() if f.exists() else "?"


def _human_bytes(b):
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    v = float(b); i = 0
    while v >= 1024 and i < len(units) - 1:
        v /= 1024; i += 1
    return f"{b} B" if i == 0 else f"{v:.2f} {units[i]}"


def _human_bytes_si(b):
    """十进制单位(GB=1000^3)，与 libhook 日志原文口径一致。"""
    units = ["B", "KB", "MB", "GB", "TB"]
    v = float(b); i = 0
    while v >= 1000 and i < len(units) - 1:
        v /= 1000; i += 1
    return f"{b} B" if i == 0 else f"{v:.2f} {units[i]}"


# ──────────────────────────────────────────────────────────────
# monitor (NVBit) 解析: results/<tag>/monitor_logs/cuda_api.pid*.summary.log
# ──────────────────────────────────────────────────────────────
_BYTES_RE = re.compile(r"HtoD=(\d+).*?DtoH=(\d+)")

def load_monitor_stats(results_dir: Path, exp_id: str):
    d = find_exp_dir(results_dir, exp_id)
    if d is None:
        return {}
    mdir = d / "monitor_logs"
    if not mdir.is_dir():
        return {}
    summaries = list(mdir.glob("cuda_api.pid*.summary.log"))
    if not summaries:
        return {}

    api_counts = {}          # API 名 -> 总调用次数
    htod_bytes = dtoh_bytes = 0
    n_proc = 0
    for sf in summaries:
        n_proc += 1
        try:
            with open(sf, errors="replace") as fp:
                for line in fp:
                    mb = _BYTES_RE.search(line)
                    if mb and "memcpy total bytes" in line:
                        htod_bytes += int(mb.group(1))
                        dtoh_bytes += int(mb.group(2))
                        continue
                    parts = line.split()
                    if (len(parts) >= 3 and parts[-1].isdigit()
                            and parts[-2].isdigit()):
                        api_counts[parts[0]] = api_counts.get(parts[0], 0) + int(parts[-1])
        except Exception as e:
            print(f"⚠ {exp_id} monitor summary 解析问题: {e}", file=sys.stderr)

    total_calls = sum(api_counts.values())
    top = sorted(api_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    top_str = "; ".join(f"{k}={v}" for k, v in top)
    return {
        "n_processes":   n_proc,
        "total_api_calls": total_calls,
        "n_launch":      api_counts.get("cuLaunchKernel", 0)
                         + api_counts.get("cuLaunchKernel_ptsz", 0),
        "htod_bytes":    htod_bytes,
        "htod_human":    _human_bytes(htod_bytes),
        "dtoh_bytes":    dtoh_bytes,
        "dtoh_human":    _human_bytes(dtoh_bytes),
        "top5_apis":     top_str,
        "_api_counts":   api_counts,
    }


# ──────────────────────────────────────────────────────────────
# copy_only (libhook) 解析: results/<tag>/hook_stats_pid*.log
# 单位按 1024 进制解析(日志已统一为 GiB/MiB/KiB)。
# ──────────────────────────────────────────────────────────────
_HK_COPY_RE = re.compile(
    r"(HtoD|DtoH)\s*:\s*(\d+)\s*calls,\s*([\d.]+)\s*(B|KiB|MiB|GiB|TiB|KB|MB|GB|TB)\s+encrypted",
    re.I)

def _hk_grab_int(label, s):
    m = re.search(rf"{re.escape(label)}\s*:\s*(\d+)", s)
    return int(m.group(1)) if m else 0

def _size_to_bytes_decimal(val, unit):
    u = unit.upper().replace("I", "")   # KIB->KB, MIB->MB, GIB->GB
    mult = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
    return int(round(float(val) * mult.get(u, 1)))

def load_hook_stats(results_dir: Path, exp_id: str):
    d = find_exp_dir(results_dir, exp_id)
    if d is None:
        return {}
    files = list(d.glob("hook_stats_pid*.log"))
    if not files:
        return {}
    agg = {"symbols_registered": 0, "dlsym_calls": 0, "cugetproc_calls": 0,
           "symbols_replaced": 0,
           "htod_calls": 0, "htod_bytes": 0, "dtoh_calls": 0, "dtoh_bytes": 0,
           "n_processes": 0}
    for sf in files:
        try:
            txt = open(sf, errors="replace").read()
        except Exception as e:
            print(f"⚠ {exp_id} hook_stats 读取失败 {sf.name}: {e}", file=sys.stderr)
            continue
        agg["n_processes"] += 1
        agg["symbols_registered"] += _hk_grab_int("symbols registered", txt)
        agg["dlsym_calls"]        += _hk_grab_int("dlsym calls", txt)
        agg["cugetproc_calls"]    += _hk_grab_int("cuGetProc calls", txt)
        agg["symbols_replaced"]   += _hk_grab_int("symbols replaced", txt)
        for m in _HK_COPY_RE.finditer(txt):
            direction, ncalls, val, unit = m.groups()
            nbytes = _size_to_bytes_decimal(val, unit)
            if direction.lower() == "htod":
                agg["htod_calls"] += int(ncalls); agg["htod_bytes"] += nbytes
            else:
                agg["dtoh_calls"] += int(ncalls); agg["dtoh_bytes"] += nbytes
    agg["htod_human"] = _human_bytes(agg["htod_bytes"])
    agg["dtoh_human"] = _human_bytes(agg["dtoh_bytes"])
    return agg


# ──────────────────────────────────────────────────────────────
# 输出 1: 完整汇总表
# ──────────────────────────────────────────────────────────────
def collect_full_rows(results_dir: Path):
    rows = []
    for d in sorted(results_dir.glob("*"), key=lambda p: p.name):
        if not d.is_dir():
            continue
        tag = d.name
        exp_id = tag.split("_")[0]
        row = {"exp_id": exp_id, "tag": tag,
               "status": load_status(results_dir, exp_id)}
        bench = load_bench_json(results_dir, exp_id)
        if bench:
            for m in METRICS:
                v = bench.get(m, "")
                row[m] = round(v, 4) if isinstance(v, float) else v
        row.update(load_gpu_stats(results_dir, exp_id))
        mon = load_monitor_stats(results_dir, exp_id)
        if mon:
            row["total_api_calls"] = mon["total_api_calls"]
            row["htod_bytes"] = mon["htod_bytes"]
            row["dtoh_bytes"] = mon["dtoh_bytes"]
        rows.append(row)
    return rows


def write_full_table(results_dir: Path, out_csv: Path):
    rows = collect_full_rows(results_dir)
    fieldnames = ["exp_id", "tag", "status"] + METRICS + [
        "gpu_peak_mem_mb", "gpu_avg_util_pct", "gpu_peak_util_pct",
        "total_api_calls", "htod_bytes", "dtoh_bytes",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"✓ 完整汇总: {out_csv}  ({len(rows)} 实验)")
    return rows


# ──────────────────────────────────────────────────────────────
# 输出 2: 配对 overhead 表 (baseline / hooked / Δ差值 / Δ%)
# ──────────────────────────────────────────────────────────────
def collect_overhead_rows(results_dir: Path):
    rows = []
    for pair_label, base_id, hook_id, desc in PAIRS:
        base = load_bench_json(results_dir, base_id)
        hook = load_bench_json(results_dir, hook_id)
        if base is None or hook is None:
            missing = [x for x, v in ((base_id, base), (hook_id, hook)) if v is None]
            rows.append({"pair": pair_label, "description": desc,
                         "baseline_exp": base_id, "copy_only_exp": hook_id,
                         "metric": "(缺数据)", "missing": ",".join(missing)})
            continue
        for metric, direction, mlabel, unit in OVERHEAD_METRICS:
            b, h = base.get(metric), hook.get(metric)
            if not isinstance(b, (int, float)) or not isinstance(h, (int, float)) or b == 0:
                delta_pct = None
            else:
                delta_pct = (h - b) / b * 100
            rows.append({
                "pair": pair_label, "description": desc,
                "baseline_exp": base_id, "copy_only_exp": hook_id,
                "metric": metric, "metric_label": mlabel, "direction": direction,
                "metric_unit": unit,
                "baseline": b, "copy_only": h,
                "delta_abs": round(h - b, 4) if delta_pct is not None else "",
                "delta_pct": round(delta_pct, 4) if delta_pct is not None else "",
            })
    return rows


def write_overhead_table(results_dir: Path, out_csv: Path):
    rows = collect_overhead_rows(results_dir)
    LINE, DLINE = "─" * 100, "═" * 100
    print("\n" + DLINE)
    print("  hook overhead 配对对比表 (none vs copy_only / monitor)")
    print(DLINE)
    fmt = "{:<12} {:<22} {:>12} {:>12} {:>13} {:>10}"
    print(fmt.format("pair", "metric", "baseline", "hooked", "Δ差值", "Δ%"))
    print(LINE)
    cur = None
    for r in rows:
        if r["metric"] == "(缺数据)":
            print(f"{r['pair']:<12} {r['description'][:22]:<22} 缺数据: {r['missing']}")
            print(LINE); cur = None; continue
        if cur != r["pair"]:
            if cur is not None:
                print(LINE)
            cur = r["pair"]
            label = r["pair"]
        else:
            label = ""
        b, h = r["baseline"], r["copy_only"]
        da, dp = r["delta_abs"], r["delta_pct"]
        b_str = f"{b:.2f}" if isinstance(b, (int, float)) else str(b)
        h_str = f"{h:.2f}" if isinstance(h, (int, float)) else str(h)
        da_str = f"{da:+.2f}" if isinstance(da, (int, float)) else "N/A"
        dp_str = f"{dp:+.2f}%" if dp != "" else "N/A"
        print(fmt.format(label, r["metric_label"][:22], b_str, h_str, da_str, dp_str))
    print(LINE)
    print("\n  解读: 延迟类 Δ>0=变慢=overhead; 吞吐类 Δ<0=降低=overhead; |Δ%|<5% 近似透明")
    print("  Δ差值单位: 延迟=ms, output=tok/s, request=req/s\n")

    out_fields = ["pair", "description", "baseline_exp", "copy_only_exp",
                  "metric", "metric_label", "direction", "metric_unit",
                  "baseline", "copy_only", "delta_abs", "delta_pct", "missing"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"✓ overhead 对比: {out_csv}  ({len(rows)} 行)")
    return rows


# ──────────────────────────────────────────────────────────────
# 输出 3: monitor (E 组) API 表
# ──────────────────────────────────────────────────────────────
def collect_monitor_rows(results_dir: Path):
    rows = []
    for exp_id, desc in MONITOR_EXPS:
        mon = load_monitor_stats(results_dir, exp_id)
        gpu = load_gpu_stats(results_dir, exp_id)
        status = load_status(results_dir, exp_id)
        row = {"exp_id": exp_id, "description": desc, "status": status}
        if mon:
            row.update({
                "n_processes": mon["n_processes"],
                "total_api_calls": mon["total_api_calls"],
                "n_launch": mon["n_launch"],
                "htod_bytes": mon["htod_bytes"], "htod_human": mon["htod_human"],
                "dtoh_bytes": mon["dtoh_bytes"], "dtoh_human": mon["dtoh_human"],
                "top5_apis": mon["top5_apis"],
            })
        else:
            row["note"] = "无 monitor_logs 数据"
        rows.append(row)
    return rows


def write_monitor_table(results_dir: Path, out_csv: Path):
    rows = collect_monitor_rows(results_dir)
    LINE, DLINE = "─" * 96, "═" * 96
    print("\n" + DLINE)
    print("  NVBit monitor (E 组) API 调用 + 传输字节")
    print(DLINE)
    fmt = "{:<5} {:<18} {:>10} {:>10} {:>14} {:>14}"
    print(fmt.format("exp", "workload", "API次数", "launch", "HtoD", "DtoH"))
    print(LINE)
    for r in rows:
        if "total_api_calls" not in r:
            print(f"{r['exp_id']:<5} {r['description'][:18]:<18}  {r.get('note','无数据')}")
            continue
        print(fmt.format(r["exp_id"], r["description"][:18],
                         r["total_api_calls"], r["n_launch"],
                         r["htod_human"], r["dtoh_human"]))
    print(LINE + "\n")

    out_fields = ["exp_id", "description", "status", "n_processes",
                  "total_api_calls", "n_launch",
                  "htod_bytes", "htod_human", "dtoh_bytes", "dtoh_human",
                  "top5_apis", "note"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"✓ monitor 表: {out_csv}  ({len(rows)} 行)")
    return rows


# ──────────────────────────────────────────────────────────────
# 输出 3.5: copy_only (libhook) DISPATCH + COPY 统计表
# ──────────────────────────────────────────────────────────────
def collect_hook_rows(results_dir: Path):
    rows = []
    for d in sorted(results_dir.glob("*_copy_only_*"), key=lambda p: p.name):
        if not d.is_dir():
            continue
        tag = d.name
        exp_id = tag.split("_")[0]
        hk = load_hook_stats(results_dir, exp_id)
        row = {"exp_id": exp_id, "tag": tag,
               "status": load_status(results_dir, exp_id)}
        if hk:
            row.update(hk)
        else:
            row["note"] = "无 hook_stats_pid*.log"
        rows.append(row)
    return rows


def write_hook_table(results_dir: Path, out_csv: Path):
    rows = collect_hook_rows(results_dir)
    LINE, DLINE = "─" * 110, "═" * 110
    print("\n" + DLINE)
    print("  copy_only (libhook) DISPATCH + COPY 统计")
    print(DLINE)
    fmt = "{:<5} {:>5} {:>7} {:>9} {:>9} {:>11} {:>11} {:>11} {:>11}"
    print(fmt.format("exp", "proc", "symReg", "dlsym", "cuGetP",
                     "symRepl", "HtoD次", "HtoD量", "DtoH次"))
    print(LINE)
    for r in rows:
        if "htod_calls" not in r:
            print(f"{r['exp_id']:<5} {r.get('note','无数据')}")
            continue
        print(fmt.format(
            r["exp_id"], r["n_processes"], r["symbols_registered"],
            r["dlsym_calls"], r["cugetproc_calls"], r["symbols_replaced"],
            r["htod_calls"], r["htod_human"], r["dtoh_calls"]))
    print(LINE + "\n")

    out_fields = ["exp_id", "tag", "status", "n_processes",
                  "symbols_registered", "dlsym_calls", "cugetproc_calls",
                  "symbols_replaced",
                  "htod_calls", "htod_bytes", "htod_human",
                  "dtoh_calls", "dtoh_bytes", "dtoh_human", "note"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"✓ copy_only hook 表: {out_csv}  ({len(rows)} 行)")
    return rows


# ──────────────────────────────────────────────────────────────
# 趋势图: 每个指标一张 2x2 (输入×Δ%, 输入×Δ差值, 输出×Δ%, 输出×Δ差值)
#   copy_only(B*) 与 monitor(E*) 各一条线, 共用 in=out=512 中心点
#   用英文标签以避免 matplotlib 中文字体缺失问题
# ──────────────────────────────────────────────────────────────
def _pair_axis_length(pair_label):
    """返回 (hook_type, axis, length) 或 None(非长度扫描点)。
    hook_type ∈ {'copy_only','monitor'}; axis ∈ {'input','output','center'}。
    center(in=out=512) 同时算 input 与 output 两条线的 512 点。"""
    if pair_label in ("B_center", "E_center"):
        hook = "copy_only" if pair_label[0] == "B" else "monitor"
        return (hook, "center", 512)
    m = re.match(r"^(B|E)_(in|out)_(\d+)$", pair_label)
    if not m:
        return None
    hook = "copy_only" if m.group(1) == "B" else "monitor"
    axis = "input" if m.group(2) == "in" else "output"
    return (hook, axis, int(m.group(3)))


def make_overhead_plots(overhead_rows, out_dir: Path, fname_prefix="analysis_plot"):
    if not _HAS_MPL:
        print(f"⚠ 未安装 matplotlib，跳过趋势图（{_MPL_ERR}）。"
              f"装上后重跑: pip install matplotlib --break-system-packages",
              file=sys.stderr)
        return {}

    # data[metric][hook][axis] = list of (length, delta_pct, delta_abs)
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in overhead_rows:
        if r.get("metric") in (None, "(缺数据)"):
            continue
        info = _pair_axis_length(r["pair"])
        if info is None:
            continue
        hook, axis, length = info
        dpct, dabs = r.get("delta_pct", ""), r.get("delta_abs", "")
        if dpct == "" or dabs == "":
            continue
        metric = r["metric"]
        for ax_name in (["input", "output"] if axis == "center" else [axis]):
            data[metric][hook][ax_name].append((length, float(dpct), float(dabs)))

    metric_titles = {
        "mean_ttft_ms": "Mean TTFT", "p99_ttft_ms": "P99 TTFT",
        "mean_tpot_ms": "Mean TPOT", "p99_tpot_ms": "P99 TPOT",
        "output_throughput": "Output throughput",
        "request_throughput": "Request throughput",
    }
    hook_color  = {"copy_only": "#c0392b", "monitor": "#2471a3"}
    hook_marker = {"copy_only": "o",       "monitor": "s"}
    plot_hooks  = ("copy_only", "monitor")   # 各自单独出一张图; 没跑的 hook 自动跳过

    # out[metric] = [ {hook, b64, path, title}, ... ]  每个 hook 一张
    out = {}
    for metric, _dir, _lbl, unit in OVERHEAD_METRICS:
        if metric not in data:
            continue
        mtitle = metric_titles.get(metric, metric)
        for hook in plot_hooks:
            # 该 hook 对该指标有没有数据(没跑 monitor 时就跳过, 不画空图)
            if not any(data[metric][hook].get(ax) for ax in ("input", "output")):
                continue
            fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
            fig.suptitle(f"{mtitle} — {hook}: overhead vs sequence length",
                         fontsize=13, fontweight="bold")
            sub = [(0, 0, "input", "pct"), (0, 1, "input", "abs"),
                   (1, 0, "output", "pct"), (1, 1, "output", "abs")]
            for r_, c_, axis, kind in sub:
                ax = axs[r_][c_]
                pts = sorted(data[metric][hook].get(axis, []))
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] if kind == "pct" else p[2] for p in pts]
                    ax.plot(xs, ys, marker=hook_marker[hook], color=hook_color[hook],
                            label=hook, linewidth=1.6, markersize=5)
                    ax.set_xscale("log", base=2)
                    xt = sorted({p[0] for p in pts})
                    ax.set_xticks(xt)
                    ax.set_xticklabels([str(x) for x in xt], rotation=45, fontsize=8)
                    ax.legend(fontsize=8)
                ax.axhline(0, color="#888", linewidth=0.8, linestyle="--")
                axis_name = "Input" if axis == "input" else "Output"
                ax.set_xlabel(f"{axis_name} length (tokens)", fontsize=9)
                ax.set_ylabel("Overhead Δ%" if kind == "pct" else f"Δ abs ({unit})",
                              fontsize=9)
                ax.set_title(f"{axis_name} axis — Δ{'%' if kind == 'pct' else ' abs'}",
                             fontsize=10)
                ax.grid(True, which="both", alpha=0.25)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            png_path = out_dir / f"{fname_prefix}_{metric}_{hook}.png"
            fig.savefig(png_path, dpi=110)
            plt.close(fig)
            b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
            out.setdefault(metric, []).append({
                "hook": hook, "b64": b64, "path": str(png_path),
                "title": f"{mtitle} — {hook}",
            })
            print(f"✓ 趋势图: {png_path}")
    return out


# ──────────────────────────────────────────────────────────────
# 配置信息汇总: 工况表 + 服务器参数(实际 vs 预期) + hook 环境变量
# ──────────────────────────────────────────────────────────────
def collect_config_info(results_dir: Path):
    exps, exp_path = parse_experiments_txt(results_dir)

    per_exp = {}
    for d in sorted(results_dir.glob("*"), key=lambda p: p.name):
        if not d.is_dir():
            continue
        exp_id = d.name.split("_")[0]
        if exp_id in per_exp:
            continue
        per_exp[exp_id] = {
            "tag": d.name,
            "args": parse_server_args(d / "server_args.txt"),
            "env": parse_hook_env(d / "hook_env.txt"),
        }

    rep_id = None
    if "A1" in per_exp and per_exp["A1"]["args"]:
        rep_id = "A1"
    else:
        rep_id = next((k for k, v in per_exp.items() if v["args"]), None)
    rep_args = per_exp[rep_id]["args"] if rep_id else {}

    args_vs_expected = []
    keys = list(dict.fromkeys(list(EXPECTED_SERVER_ARGS) + list(rep_args)))
    for k in keys:
        exp_v = EXPECTED_SERVER_ARGS.get(k, "(未预期)")
        act_v = rep_args.get(k, "(缺)")
        args_vs_expected.append((k, exp_v, act_v, exp_v == act_v))

    arg_diffs = []
    for eid, info in per_exp.items():
        if not info["args"] or eid == rep_id:
            continue
        diffs = []
        allk = set(rep_args) | set(info["args"])
        for k in allk:
            rv = rep_args.get(k, "(缺)")
            tv = info["args"].get(k, "(缺)")
            if rv != tv:
                diffs.append((k, rv, tv))
        if diffs:
            arg_diffs.append((eid, diffs))

    extra_map = {eid: e.get("server_extra", "") for eid, e in exps.items()}

    env_by_mode = {}
    for eid, e in exps.items():
        mode = e.get("hook", "")
        if mode in env_by_mode:
            continue
        info = per_exp.get(eid)
        if info is not None:
            env_by_mode[mode] = info["env"]

    return {
        "exps": exps,
        "exp_path": str(exp_path) if exp_path else None,
        "rep_id": rep_id,
        "rep_args": rep_args,
        "args_vs_expected": args_vs_expected,
        "arg_diffs": arg_diffs,
        "extra_map": extra_map,
        "env_by_mode": env_by_mode,
        "per_exp": per_exp,
    }


# ──────────────────────────────────────────────────────────────
# 输出 4: HTML 报告 (浏览器打开, overhead 红绿标注 + 趋势图)
# ──────────────────────────────────────────────────────────────
def _esc(x):
    return html_mod.escape(str(x))

def write_html(out_html: Path, full_rows, overhead_rows, monitor_rows, hook_rows,
               config_info=None, plots=None):
    css = """
    body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
         margin:24px;color:#1a1a1a;background:#fafafa}
    h1{font-size:22px} h2{font-size:18px;margin-top:32px;border-bottom:2px solid #ddd;padding-bottom:6px}
    h3{font-size:15px;margin:18px 0 4px;color:#333}
    table{border-collapse:collapse;width:100%;margin:12px 0;background:#fff;font-size:13px}
    th,td{border:1px solid #e0e0e0;padding:6px 10px;text-align:right}
    th{background:#f0f0f0;text-align:center;position:sticky;top:0}
    td.l,th.l{text-align:left}
    tr:nth-child(even){background:#fafafa}
    .bad{background:#ffe5e5;color:#b30000;font-weight:600}
    .good{background:#e5ffe9;color:#0a7a2a;font-weight:600}
    .warn{background:#fff6e0}
    .muted{color:#999}
    .pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px}
    .ok{background:#e5ffe9;color:#0a7a2a}.fail{background:#ffe5e5;color:#b30000}
    img.plot{max-width:100%;border:1px solid #e0e0e0;background:#fff;margin:6px 0}
    """
    parts = ["<html><head><meta charset='utf-8'><style>", css,
             "</style></head><body>", "<h1>vLLM hook / monitor 分析报告</h1>"]

    # ──── 第 0 节: 实验配置总表 ────
    if config_info:
        exps = config_info["exps"]
        parts.append("<h2>0. 实验配置总表</h2>")
        src = config_info.get("exp_path")
        if src:
            parts.append(f"<p class='muted'>工况来源: {_esc(src)}</p>")
        else:
            parts.append("<p class='muted'>未找到 experiments.txt（已跳过工况表）</p>")

        if exps:
            parts.append("<h3>0.1 各实验工况 (experiments.txt)</h3>")
            parts.append("<table><tr>"
                         "<th class='l'>id</th><th class='l'>hook</th>"
                         "<th>in</th><th>out</th><th>rps</th><th>n</th><th>concur</th>"
                         "<th class='l'>server_extra (覆盖项)</th></tr>")
            def _exp_sort_key(k):
                m = re.match(r"([A-Za-z]+)(\d+)", k)
                return (m.group(1), int(m.group(2))) if m else (k, 0)
            for eid in sorted(exps, key=_exp_sort_key):
                e = exps[eid]
                extra = e.get("server_extra", "")
                extra_html = _esc(extra) if extra else "<span class='muted'>—</span>"
                hook = e.get("hook", "")
                hook_cls = "fail" if hook == "monitor" else "ok" if hook == "copy_only" else ""
                parts.append(
                    "<tr>"
                    f"<td class='l'>{_esc(eid)}</td>"
                    f"<td class='l'>{_esc(hook)}</td>"
                    f"<td>{_esc(e.get('in',''))}</td>"
                    f"<td>{_esc(e.get('out',''))}</td>"
                    f"<td>{_esc(e.get('rps',''))}</td>"
                    f"<td>{_esc(e.get('n',''))}</td>"
                    f"<td>{_esc(e.get('concur',''))}</td>"
                    f"<td class='l'>{extra_html}</td>"
                    "</tr>")
            parts.append("</table>")

        ave = config_info.get("args_vs_expected", [])
        rep_id = config_info.get("rep_id")
        if ave:
            parts.append("<h3>0.2 全局服务器参数 (实际 vs 预期)</h3>")
            parts.append(f"<p class='muted'>实际值取自代表性实验 "
                         f"<b>{_esc(rep_id)}</b> 的 server_args.txt；"
                         f"预期值来自 lib_bench.sh 的 std_args。"
                         f"红=不一致(可能脚本被改过或该实验有覆盖)。</p>")
            parts.append("<table><tr><th class='l'>参数</th>"
                         "<th class='l'>预期</th><th class='l'>实际</th><th>一致?</th></tr>")
            for k, ev, av, ok in ave:
                cls = "" if ok else "bad"
                mark = "✓" if ok else "✗"
                parts.append(
                    "<tr>"
                    f"<td class='l'>--{_esc(k)}</td>"
                    f"<td class='l'>{_esc(ev)}</td>"
                    f"<td class='l'>{_esc(av)}</td>"
                    f"<td class='{cls}'>{mark}</td>"
                    "</tr>")
            parts.append("</table>")
        else:
            parts.append("<h3>0.2 全局服务器参数</h3>"
                         "<p class='muted'>未找到任何 server_args.txt。</p>")

        diffs = config_info.get("arg_diffs", [])
        if diffs:
            parts.append("<h3>0.3 ⚠ 实验间 server_args 不一致</h3>")
            parts.append(f"<p class='muted'>以下实验的 server_args 与代表性实验 "
                         f"{_esc(rep_id)} 不同(多为 C/D 组的预期覆盖；若非预期需排查)。</p>")
            parts.append("<table><tr><th class='l'>实验</th><th class='l'>参数</th>"
                         f"<th class='l'>{_esc(rep_id)} 值</th><th class='l'>该实验值</th></tr>")
            for eid, dl in diffs:
                for k, rv, tv in dl:
                    parts.append(
                        "<tr>"
                        f"<td class='l'>{_esc(eid)}</td>"
                        f"<td class='l'>--{_esc(k)}</td>"
                        f"<td class='l muted'>{_esc(rv)}</td>"
                        f"<td class='l warn'>{_esc(tv)}</td>"
                        "</tr>")
            parts.append("</table>")

        env_by_mode = config_info.get("env_by_mode", {})
        if env_by_mode:
            parts.append("<h3>0.4 各 hook 模式环境变量</h3>")
            for mode in ("none", "copy_only", "passthrough", "monitor"):
                if mode not in env_by_mode:
                    continue
                env = env_by_mode[mode]
                if not env:
                    parts.append(f"<p><b>{_esc(mode)}</b>: "
                                 f"<span class='muted'>无环境变量(baseline)</span></p>")
                    continue
                parts.append(f"<p><b>{_esc(mode)}</b>:</p>")
                parts.append("<table><tr><th class='l'>KEY</th><th class='l'>VALUE</th></tr>")
                for k, v in env.items():
                    parts.append(f"<tr><td class='l'>{_esc(k)}</td>"
                                 f"<td class='l'>{_esc(v)}</td></tr>")
                parts.append("</table>")

    # ---- 第 1 节: overhead 表，按【指标】分组 ----
    parts.append("<h2>1. hook overhead (none vs copy_only / monitor) — 按指标分组</h2>")
    parts.append("<p class='muted'>每个指标一张表，行从 A 排到 E。每行给出 baseline、hooked、"
                 "<b>Δ 绝对差值</b>(hooked−baseline)、Δ%。"
                 "红=有 overhead(延迟变大或吞吐降低), 绿=反而更好, 无色=|Δ%|&lt;5% 近似透明。</p>")

    pair_order, pair_desc, pair_missing, by_pair_metric = [], {}, {}, {}
    for r in overhead_rows:
        p = r["pair"]
        if p not in pair_desc:
            pair_order.append(p)
            pair_desc[p] = r["description"]
        if r.get("metric") == "(缺数据)":
            pair_missing[p] = r.get("missing", "")
        else:
            by_pair_metric[(p, r["metric"])] = r

    for metric, direction, mlabel, unit in OVERHEAD_METRICS:
        arrow = "越小越好" if direction == "lower_better" else "越大越好"
        parts.append(f"<h3>{_esc(mlabel)} <span class='muted'>({arrow})</span></h3>")
        parts.append("<table><tr><th class='l'>pair</th><th class='l'>工况</th>"
                     "<th>baseline</th><th>hooked<br><span class='muted'>copy/monitor</span></th>"
                     f"<th>Δ 差值<br><span class='muted'>({_esc(unit)})</span></th><th>Δ%</th></tr>")
        for p in pair_order:
            if p in pair_missing and (p, metric) not in by_pair_metric:
                parts.append(f"<tr><td class='l'>{_esc(p)}</td>"
                             f"<td class='l'>{_esc(pair_desc[p])}</td>"
                             f"<td class='l muted' colspan='4'>缺数据: {_esc(pair_missing[p])}</td></tr>")
                continue
            r = by_pair_metric.get((p, metric))
            if r is None:
                continue
            dp, da = r["delta_pct"], r["delta_abs"]
            cls = ""
            if dp != "":
                worse = (dp > 0) if direction == "lower_better" else (dp < 0)
                if abs(dp) < 5: cls = ""
                elif worse:     cls = "bad"
                else:           cls = "good"
            dp_str = f"{dp:+.2f}%" if dp != "" else "N/A"
            da_str = f"{da:+.2f}" if isinstance(da, (int, float)) else "N/A"
            b, h = r["baseline"], r["copy_only"]
            b_str = f"{b:.2f}" if isinstance(b, (int, float)) else _esc(b)
            h_str = f"{h:.2f}" if isinstance(h, (int, float)) else _esc(h)
            parts.append(f"<tr><td class='l'>{_esc(p)}</td>"
                         f"<td class='l'>{_esc(pair_desc[p])}</td>"
                         f"<td>{b_str}</td><td>{h_str}</td>"
                         f"<td class='{cls}'>{da_str}</td>"
                         f"<td class='{cls}'>{dp_str}</td></tr>")
        parts.append("</table>")

    # ---- 第 2 节: 趋势图 ----
    parts.append("<h2>2. 趋势图：序列长度 vs overhead</h2>")
    if plots:
        parts.append("<p class='muted'>每个指标分 <b style='color:#c0392b'>copy_only</b> 与 "
                     "<b style='color:#2471a3'>monitor</b> 两组各画一张(2×2)："
                     "左列=Δ%，右列=Δ 绝对差值；上行=输入长度轴(out=512)，下行=输出长度轴(in=512)。"
                     "延迟类 Δ&gt;0=变慢；吞吐类 Δ&lt;0=降低。x 轴 log2。"
                     "（没跑 monitor(E 组)时只显示 copy_only。）</p>")
        for metric, _d, _l, _u in OVERHEAD_METRICS:
            if metric not in plots:
                continue
            for pl in plots[metric]:
                parts.append(f"<h3>{_esc(pl['title'])}</h3>")
                parts.append(f"<img class='plot' src='data:image/png;base64,{pl['b64']}' "
                             f"alt='{_esc(pl['title'])}'>")
    else:
        parts.append("<p class='muted'>无趋势图（未安装 matplotlib 或用了 --no-plots）。</p>")

    # ---- 第 3 节: monitor 表 ----
    parts.append("<h2>3. NVBit monitor (E 组) API 调用 + 传输字节</h2>")
    parts.append("<table><tr><th class='l'>exp</th><th class='l'>工况</th><th>状态</th>"
                 "<th>API 次数</th><th>launch</th><th>HtoD</th><th>DtoH</th>"
                 "<th class='l'>Top APIs</th></tr>")
    for r in monitor_rows:
        st = r.get("status","?")
        st_cls = "ok" if st == "OK" else "fail"
        if "total_api_calls" not in r:
            parts.append(f"<tr><td class='l'>{_esc(r['exp_id'])}</td>"
                         f"<td class='l'>{_esc(r['description'])}</td>"
                         f"<td><span class='pill {st_cls}'>{_esc(st)}</span></td>"
                         f"<td class='l muted' colspan='5'>{_esc(r.get('note','无数据'))}</td></tr>")
            continue
        parts.append(f"<tr><td class='l'>{_esc(r['exp_id'])}</td>"
                     f"<td class='l'>{_esc(r['description'])}</td>"
                     f"<td><span class='pill {st_cls}'>{_esc(st)}</span></td>"
                     f"<td>{_esc(r['total_api_calls'])}</td>"
                     f"<td>{_esc(r['n_launch'])}</td>"
                     f"<td>{_esc(r['htod_human'])}</td>"
                     f"<td>{_esc(r['dtoh_human'])}</td>"
                     f"<td class='l muted'>{_esc(r['top5_apis'])}</td></tr>")
    parts.append("</table>")

    # ---- 第 4 节: copy_only (libhook) DISPATCH + COPY 表 ----
    parts.append("<h2>4. copy_only (libhook) DISPATCH + COPY 统计</h2>")
    parts.append("<p class='muted'>每个 copy_only 实验跨进程累加: DISPATCH(符号注册/dlsym/cuGetProcAddress/替换) "
                 "与 COPY(HtoD/DtoH 调用数与加密字节)。</p>")
    parts.append("<table><tr><th class='l'>exp</th><th>状态</th><th>进程数</th>"
                 "<th>symbols<br>registered</th><th>dlsym<br>calls</th>"
                 "<th>cuGetProc<br>calls</th><th>symbols<br>replaced</th>"
                 "<th>HtoD 次数</th><th>HtoD 加密量</th>"
                 "<th>DtoH 次数</th><th>DtoH 加密量</th></tr>")
    for r in hook_rows:
        st = r.get("status", "?")
        st_cls = "ok" if st == "OK" else "fail"
        if "htod_calls" not in r:
            parts.append(f"<tr><td class='l'>{_esc(r['exp_id'])}</td>"
                         f"<td><span class='pill {st_cls}'>{_esc(st)}</span></td>"
                         f"<td class='l muted' colspan='9'>{_esc(r.get('note','无数据'))}</td></tr>")
            continue
        parts.append(f"<tr><td class='l'>{_esc(r['exp_id'])}</td>"
                     f"<td><span class='pill {st_cls}'>{_esc(st)}</span></td>"
                     f"<td>{_esc(r['n_processes'])}</td>"
                     f"<td>{_esc(r['symbols_registered'])}</td>"
                     f"<td>{_esc(r['dlsym_calls'])}</td>"
                     f"<td>{_esc(r['cugetproc_calls'])}</td>"
                     f"<td>{_esc(r['symbols_replaced'])}</td>"
                     f"<td>{_esc(r['htod_calls'])}</td>"
                     f"<td>{_esc(r['htod_human'])}</td>"
                     f"<td>{_esc(r['dtoh_calls'])}</td>"
                     f"<td>{_esc(r['dtoh_human'])}</td></tr>")
    parts.append("</table>")

    # ---- 第 5 节: full 表 ----
    parts.append("<h2>5. 完整汇总 (所有实验)</h2>")
    show_cols = ["exp_id","status","duration","completed","failed",
                 "max_concurrent_requests",
                 "request_throughput","output_throughput",
                 "mean_ttft_ms","p99_ttft_ms","mean_tpot_ms","p99_tpot_ms",
                 "gpu_peak_mem_mb","gpu_avg_util_pct"]
    parts.append("<table><tr>" + "".join(
        f"<th class='l'>{_esc(c)}</th>" if c in ("exp_id","status") else f"<th>{_esc(c)}</th>"
        for c in show_cols) + "</tr>")
    for r in full_rows:
        st = str(r.get("status",""))
        row_cls = "fail" if st.startswith("FAILED") or st in ("MISSING","?") else ""
        tds = []
        for c in show_cols:
            v = r.get(c, "")
            if c == "exp_id":
                tds.append(f"<td class='l'>{_esc(v)}</td>")
            elif c == "status":
                sc = "ok" if v == "OK" else "fail"
                tds.append(f"<td class='l'><span class='pill {sc}'>{_esc(v)}</span></td>")
            else:
                tds.append(f"<td>{_esc(v)}</td>")
        parts.append("<tr>" + "".join(tds) + "</tr>")
    parts.append("</table>")

    parts.append("</body></html>")
    out_html.write_text("\n".join(parts), encoding="utf-8")
    print(f"✓ HTML 报告: {out_html}  (浏览器打开)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--full-only", action="store_true")
    ap.add_argument("--pairs-only", action="store_true")
    ap.add_argument("--monitor-only", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    results_dir = Path(args.results_dir).expanduser().resolve()
    if not results_dir.exists():
        print(f"✗ 找不到目录: {results_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"分析目录: {results_dir}\n")

    sel = (args.full_only, args.pairs_only, args.monitor_only)
    do_full = args.full_only or not any(sel)
    do_pairs = args.pairs_only or not any(sel)
    do_mon = args.monitor_only or not any(sel)
    do_hook = args.pairs_only or not any(sel)

    full_rows = collect_full_rows(results_dir)
    overhead_rows, monitor_rows, hook_rows = [], [], []

    if do_full:
        write_full_table(results_dir, Path("analysis_full_table.csv"))
    if do_pairs:
        overhead_rows = write_overhead_table(results_dir, Path("analysis_overhead_table.csv"))
    if do_hook:
        hook_rows = write_hook_table(results_dir, Path("analysis_hook_table.csv"))
    if do_mon:
        monitor_rows = write_monitor_table(results_dir, Path("analysis_monitor_table.csv"))

    # 趋势图 (即使 --no-html 也会产 PNG, 除非 --no-plots)
    plots = {}
    if not args.no_plots:
        rows_for_plots = overhead_rows or collect_overhead_rows(results_dir)
        plots = make_overhead_plots(rows_for_plots, Path("."))

    if not args.no_html:
        if not overhead_rows:
            overhead_rows = collect_overhead_rows(results_dir)
        if not monitor_rows:
            monitor_rows = collect_monitor_rows(results_dir)
        if not hook_rows:
            hook_rows = collect_hook_rows(results_dir)
        config_info = collect_config_info(results_dir)
        write_html(Path("analysis_report.html"), full_rows, overhead_rows,
                   monitor_rows, hook_rows, config_info, plots=plots)


if __name__ == "__main__":
    main()