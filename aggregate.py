"""Aggregate results.jsonl into a comparison table.

Usage:
    python3 aggregate.py results_<ts>.jsonl
    python3 aggregate.py results_<ts>.jsonl --csv summary.csv
    python3 aggregate.py results_vllm_20260504_221436.jsonl --csv vllm.csv
    python3 aggregate.py results_llama_server_20260504_213113.jsonl --csv llama.csv
CSV columns (consumed by plot_results.py):
    label, batch, max_tokens, n,
    thr_mean, thr_std, e2e_mean, ttft_mean, itl_mean
"""

import json, argparse, statistics
from collections import defaultdict


# Field order for both pretty-print and CSV. Keep in sync with plot_results.py.
CSV_FIELDS = [
    "label", "batch", "max_tokens", "n",
    "thr_mean", "thr_std",
    "e2e_mean", "ttft_mean", "itl_mean",
]


def _safe_mean(xs):
    """Mean of a list, skipping None entries. Returns 0.0 if all None/empty.

    Note: filtering with `if x is not None` rather than `if x` so that a
    legitimate 0.0 measurement isn't silently dropped.
    """
    vals = [x for x in xs if x is not None]
    return statistics.mean(vals) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("--csv", default=None, help="Optional CSV output path")
    args = ap.parse_args()

    # Group rows by (label, batch, max_tokens) — each group has one entry per
    # iteration of that cell.
    groups = defaultdict(list)
    with open(args.infile) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["label"], r["batch_size"], r["max_tokens"])
            groups[key].append(r)

    # Aggregate iterations within each cell.
    rows = []
    for (label, b, mt), rs in groups.items():
        thr  = [r["throughput_tok_s"]      for r in rs]
        e2e  = [r.get("e2e_latency_mean_s") for r in rs]
        ttft = [r.get("ttft_mean_s")       for r in rs]
        itl  = [r.get("itl_mean_s")        for r in rs]
        rows.append({
            "label":      label,
            "batch":      b,
            "max_tokens": mt,
            "n":          len(rs),
            "thr_mean":   statistics.mean(thr),
            "thr_std":    statistics.stdev(thr) if len(thr) > 1 else 0.0,
            "e2e_mean":   _safe_mean(e2e),
            "ttft_mean":  _safe_mean(ttft),
            "itl_mean":   _safe_mean(itl),
        })

    # Baseline lookup for relative overhead.
    baseline = {(r["batch"], r["max_tokens"]): r
                for r in rows if r["label"] == "baseline"}

    # Sort for readable output: cluster by (batch, max_tokens), then label
    # so baseline / ctr / gcm appear next to each other.
    label_order = {"baseline": 0, "ctr": 1, "gcm": 2}
    rows.sort(key=lambda r: (r["batch"], r["max_tokens"],
                             label_order.get(r["label"], 99)))

    # Pretty print
    hdr = (f"{'label':<10} {'batch':>5} {'max_tok':>7} {'n':>3} "
           f"{'tok/s':>9} {'±std':>7} "
           f"{'e2e(s)':>8} {'ttft(ms)':>9} {'itl(ms)':>9} "
           f"{'thr Δ':>8} {'lat Δ':>8} {'itl Δ':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        base = baseline.get((r["batch"], r["max_tokens"]))
        # Convert to ms for the print column (csv stays in seconds).
        ttft_ms = r["ttft_mean"] * 1000.0
        itl_ms  = r["itl_mean"]  * 1000.0

        if base and r["label"] != "baseline":
            thr_rel = ((r["thr_mean"] / base["thr_mean"] - 1) * 100
                       if base["thr_mean"]  > 0 else 0.0)
            lat_rel = ((r["e2e_mean"] / base["e2e_mean"] - 1) * 100
                       if base["e2e_mean"]  > 0 else 0.0)
            itl_rel = ((r["itl_mean"] / base["itl_mean"] - 1) * 100
                       if base["itl_mean"]  > 0 else 0.0)
            thr_str = f"{thr_rel:+.1f}%"
            lat_str = f"{lat_rel:+.1f}%"
            itl_str = f"{itl_rel:+.1f}%"
        else:
            thr_str = lat_str = itl_str = "-"

        print(f"{r['label']:<10} {r['batch']:>5} {r['max_tokens']:>7} {r['n']:>3} "
              f"{r['thr_mean']:>9.2f} {r['thr_std']:>7.2f} "
              f"{r['e2e_mean']:>8.3f} {ttft_ms:>9.2f} {itl_ms:>9.3f} "
              f"{thr_str:>8} {lat_str:>8} {itl_str:>8}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            # Pin field order explicitly — plot_results.py reads by name but
            # external tools (Excel, awk) appreciate stable column order.
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in CSV_FIELDS})
        print(f"\nCSV written to {args.csv}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()