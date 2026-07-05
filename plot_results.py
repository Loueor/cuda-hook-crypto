"""
Plotting script for hook-overhead paper.

Inputs:
    vllm.csv, llama.csv  (same schema, produced by aggregate.py)
    columns: label, batch, max_tokens, n,
             thr_mean, thr_std, e2e_mean, ttft_mean, itl_mean

Outputs (under ./figs/):
    fig1_throughput_vs_batch.{pdf,png}
    fig2_ttft_vs_batch.{pdf,png}
    fig3_e2e_vs_batch.{pdf,png}
    fig4_itl_vs_batch.{pdf,png}
    fig5_overhead_vs_batch.{pdf,png}
    fig6_overhead_summary.{pdf,png}

Layout for fig1-fig5: two side-by-side panels (vLLM | llama.cpp).
Each panel shows 3 hook labels × 2 max_tokens = 6 lines.
Color encodes hook label, line style encodes max_tokens.
Legend is placed independently at the top of each figure.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# -------------------- config --------------------

VLLM_CSV  = "vllm.csv"
LLAMA_CSV = "llama.csv"
OUT_DIR   = "figs"

LABELS  = ["baseline", "ctr", "gcm"]
COLORS  = {"baseline": "#1f77b4", "ctr": "#d62728", "gcm": "#2ca02c"}
MARKERS = {"baseline": "o",       "ctr": "s",       "gcm": "^"}

# Line style encodes max_tokens: solid for short outputs, dashed for long.
# Update this dict if your sweep uses different max_tokens values.
LINESTYLES = {256: "-", 512: "--"}

# -------------------- matplotlib style --------------------

plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":          10,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
    "legend.fontsize":     9,
    "xtick.labelsize":     9,
    "ytick.labelsize":     9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
    "lines.linewidth":    1.6,
    "lines.markersize":   5,
    "savefig.dpi":        200,
    "savefig.bbox":       "tight",
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
})

# -------------------- data --------------------

def load():
    v = pd.read_csv(VLLM_CSV);  v["framework"] = "vLLM"
    l = pd.read_csv(LLAMA_CSV); l["framework"] = "llama.cpp"
    return v, l

# -------------------- helpers --------------------

def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {OUT_DIR}/{name}.pdf  +  .png")

def _plot_six_lines(ax, df, x_col, y_col, yerr_col=None, y_scale=1.0):
    """
    Plot 3 labels × 2 max_tokens = 6 lines on a single panel.
    Color = label, line style = max_tokens.
    """
    mts = sorted(df["max_tokens"].unique())
    for label in LABELS:
        for mt in mts:
            sub = df[(df["label"] == label) & (df["max_tokens"] == mt)] \
                  .sort_values(x_col)
            if sub.empty:
                continue
            x = sub[x_col].values
            y = sub[y_col].values * y_scale
            yerr = (sub[yerr_col].values * y_scale
                    if yerr_col and yerr_col in sub.columns else None)
            ax.errorbar(
                x, y, yerr=yerr,
                color=COLORS[label],
                linestyle=LINESTYLES.get(mt, "-"),
                marker=MARKERS[label],
                capsize=3, markeredgecolor="white", markeredgewidth=0.5,
                # No label here — the legend is built externally so we have
                # full control over its layout (see _build_top_legend).
            )

def _build_top_legend(fig, mts):
    """
    Compose a single legend at the top of the figure with two groups:
    (1) one entry per hook label (color), (2) one entry per max_tokens (line style).
    Avoids the 6-way explosion of label×max_tokens combinations.
    """
    handles = []
    # Color entries (hook labels)
    for lbl in LABELS:
        handles.append(Line2D(
            [0], [0],
            color=COLORS[lbl], marker=MARKERS[lbl], linestyle="-",
            markeredgecolor="white", markeredgewidth=0.5,
            label=lbl,
        ))
    # Line-style entries (max_tokens)
    for mt in sorted(mts):
        handles.append(Line2D(
            [0], [0],
            color="black", linestyle=LINESTYLES.get(mt, "-"),
            label=f"max_tokens={mt}",
        ))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(handles),
        frameon=False,
    )

def _two_panel_six_lines(title, ylabel, x_col, y_col, yerr_col,
                         x_log=True, y_scale=1.0, y_log=False, fname=""):
    """
    Build a (vLLM | llama.cpp) two-panel figure with 6 lines per panel.
    """
    v, l = load()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)

    for ax, df, fw_name in [(axes[0], v, "vLLM"), (axes[1], l, "llama.cpp")]:
        _plot_six_lines(ax, df, x_col, y_col, yerr_col=yerr_col, y_scale=y_scale)
        ax.set_title(fw_name)
        ax.set_xlabel(x_col.replace("_", " "))
        if x_log:
            ax.set_xscale("log", base=2)
            xs = sorted(df[x_col].unique())
            ax.set_xticks(xs)
            ax.set_xticklabels([str(int(x)) for x in xs])
        if y_log:
            ax.set_yscale("log")
        ax.margins(x=0.08)

    axes[0].set_ylabel(ylabel)

    # Independent legend at the top (uses union of max_tokens across both backends).
    mts = sorted(set(v["max_tokens"].unique()) | set(l["max_tokens"].unique()))
    _build_top_legend(fig, mts)

    fig.suptitle(title, y=1.13)
    fig.tight_layout()
    _save(fig, fname)

# -------------------- the main figures --------------------

def fig1_throughput_vs_batch():
    _two_panel_six_lines(
        title="Throughput vs. batch size",
        ylabel="Throughput (tokens/s)",
        x_col="batch", y_col="thr_mean", yerr_col="thr_std",
        fname="fig1_throughput_vs_batch",
    )

def fig2_ttft_vs_batch():
    _two_panel_six_lines(
        title="TTFT vs. batch size",
        ylabel="TTFT (ms)",
        x_col="batch", y_col="ttft_mean", yerr_col=None,
        y_scale=1000.0,    # s -> ms
        fname="fig2_ttft_vs_batch",
    )

def fig3_e2e_vs_batch():
    _two_panel_six_lines(
        title="E2E latency vs. batch size",
        ylabel="E2E latency (s)",
        x_col="batch", y_col="e2e_mean", yerr_col=None,
        fname="fig3_e2e_vs_batch",
    )

def fig4_itl_vs_batch():
    """
    Inter-token latency: directly reflects per-token decode cost,
    which is where hook overhead lives on the critical path.
    Skips silently if the csv doesn't carry an itl_mean column.
    """
    v, l = load()
    if "itl_mean" not in v.columns or "itl_mean" not in l.columns:
        print("  (skipping fig4: itl_mean column missing from csv — "
              "rerun aggregate.py)")
        return
    _two_panel_six_lines(
        title="Inter-token latency (ITL) vs. batch size",
        ylabel="ITL (ms)",
        x_col="batch", y_col="itl_mean", yerr_col=None,
        y_scale=1000.0,
        fname="fig4_itl_vs_batch",
    )

# -------------------- overhead figures --------------------

def _overhead_table(df):
    """Compute (ctr, gcm) overhead vs baseline across the full grid."""
    base = df[df["label"] == "baseline"].set_index(["batch", "max_tokens"])
    rows = []
    for label in ["ctr", "gcm"]:
        sub = df[df["label"] == label]
        for _, r in sub.iterrows():
            key = (r["batch"], r["max_tokens"])
            if key not in base.index:
                continue
            b = base.loc[key]
            rows.append({
                "label":         label,
                "batch":         r["batch"],
                "max_tokens":    r["max_tokens"],
                "thr_drop_pct":  (b["thr_mean"]  - r["thr_mean"])  / b["thr_mean"]  * 100,
                "ttft_inc_pct":  (r["ttft_mean"] - b["ttft_mean"]) / b["ttft_mean"] * 100,
            })
    return pd.DataFrame(rows)

def _plot_overhead_lines(ax, ov, x_col, y_col):
    """Plot 2 hooks × 2 max_tokens = 4 overhead lines on one panel."""
    mts = sorted(ov["max_tokens"].unique())
    for label in ["ctr", "gcm"]:
        for mt in mts:
            sub = ov[(ov["label"] == label) & (ov["max_tokens"] == mt)] \
                  .sort_values(x_col)
            if sub.empty:
                continue
            ax.plot(
                sub[x_col].values, sub[y_col].values,
                color=COLORS[label],
                linestyle=LINESTYLES.get(mt, "-"),
                marker=MARKERS[label],
                markeredgecolor="white", markeredgewidth=0.5,
            )

def fig5_overhead_vs_batch():
    """
    Direct overhead curves: (baseline - hook) / baseline as a function of batch.
    Two metrics stacked (throughput drop, TTFT increase), two backend columns.
    Answers "how does the relative cost of the hook scale with batch size?"
    """
    v, l = load()
    ov_v = _overhead_table(v)
    ov_l = _overhead_table(l)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4),
                             sharex="col", sharey="row")

    panels = [
        (axes[0, 0], ov_v, "thr_drop_pct", "vLLM",      "Throughput drop (%)"),
        (axes[0, 1], ov_l, "thr_drop_pct", "llama.cpp", ""),
        (axes[1, 0], ov_v, "ttft_inc_pct", "",          "TTFT increase (%)"),
        (axes[1, 1], ov_l, "ttft_inc_pct", "",          ""),
    ]
    for ax, ov, metric, title, ylabel in panels:
        _plot_overhead_lines(ax, ov, "batch", metric)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        if title:
            ax.set_title(title)
        if ylabel:
            ax.set_ylabel(ylabel)

    # x-axis on log2 with explicit ticks (only need to set on bottom row)
    xs = sorted(ov_v["batch"].unique())
    for ax in axes[1, :]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(x)) for x in xs])
        ax.set_xlabel("batch")

    # Legend: hook colors + max_tokens line styles. Reuse helper but with
    # only ctr/gcm in the color portion (no baseline — overhead is relative).
    handles = []
    for lbl in ["ctr", "gcm"]:
        handles.append(Line2D(
            [0], [0], color=COLORS[lbl], marker=MARKERS[lbl], linestyle="-",
            markeredgecolor="white", markeredgewidth=0.5, label=lbl,
        ))
    mts = sorted(set(ov_v["max_tokens"].unique()) | set(ov_l["max_tokens"].unique()))
    for mt in mts:
        handles.append(Line2D(
            [0], [0], color="black", linestyle=LINESTYLES.get(mt, "-"),
            label=f"max_tokens={mt}",
        ))
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 1.02), ncol=len(handles), frameon=False)

    fig.suptitle("Hook overhead vs. batch size", y=1.07)
    fig.tight_layout()
    _save(fig, "fig5_overhead_vs_batch")

def fig6_overhead_summary():
    """
    Box-and-whisker summary across the full sweep — same as the original
    headline figure. Each point = one (batch, max_tokens) cell.
    """
    v, l = load()
    ov_v = _overhead_table(v)
    ov_l = _overhead_table(l)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), sharex="col")
    rng = np.random.default_rng(0)

    panels = [
        (axes[0, 0], ov_v, "thr_drop_pct", "vLLM",      "Throughput drop (%)"),
        (axes[0, 1], ov_l, "thr_drop_pct", "llama.cpp", ""),
        (axes[1, 0], ov_v, "ttft_inc_pct", "",          "TTFT increase (%)"),
        (axes[1, 1], ov_l, "ttft_inc_pct", "",          ""),
    ]
    for ax, ov, metric, title, ylabel in panels:
        positions, data = [], []
        for i, lbl in enumerate(["ctr", "gcm"]):
            vals = ov[ov["label"] == lbl][metric].values
            data.append(vals)
            positions.append(i + 1)
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                np.full_like(vals, i + 1, dtype=float) + jitter, vals,
                color=COLORS[lbl], s=22, alpha=0.65,
                edgecolor="white", linewidth=0.4, zorder=3,
            )
        bp = ax.boxplot(
            data, positions=positions, widths=0.55, showfliers=False,
            patch_artist=True, zorder=2,
        )
        for box, lbl in zip(bp["boxes"], ["ctr", "gcm"]):
            box.set(facecolor=COLORS[lbl], alpha=0.18, edgecolor=COLORS[lbl])
        for med in bp["medians"]:
            med.set(color="black", linewidth=1.2)

        ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["ctr", "gcm"])
        if title:
            ax.set_title(title)
        if ylabel:
            ax.set_ylabel(ylabel)

    fig.suptitle(
        "Hook overhead across the full sweep "
        "(each point = one (batch, max_tokens) cell)",
        y=1.00,
    )
    fig.tight_layout()
    _save(fig, "fig6_overhead_summary")

# -------------------- main --------------------

if __name__ == "__main__":
    fig1_throughput_vs_batch()
    fig2_ttft_vs_batch()
    fig3_e2e_vs_batch()
    fig4_itl_vs_batch()
    fig5_overhead_vs_batch()
    fig6_overhead_summary()
    print("done.")