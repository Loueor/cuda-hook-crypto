#!/usr/bin/env python3
"""Render the README throughput figure from the tracked benchmark CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODES = (
    ("nohook_GiB_s", "No Hook", "#355C8A"),
    ("passthrough_GiB_s", "Hook / Protection Off", "#59A89C"),
    ("protected_GiB_s", "Hook / AES-GCM On", "#E98562"),
)

PANELS = (
    (
        "Linear and generic copy APIs",
        (
            ("cuMemcpyHtoD", "H2D\nsync"),
            ("cuMemcpyDtoH", "D2H\nsync"),
            ("cuMemcpyHtoDAsync_serial", "H2D async\nserial"),
            ("cuMemcpyDtoHAsync_serial", "D2H async\nserial"),
            ("cuMemcpyHtoDAsync_batch4", "H2D async\nbatch 4"),
            ("cuMemcpyDtoHAsync_batch4", "D2H async\nbatch 4"),
            ("cuMemcpy_HtoD", "generic\nH2D"),
            ("cuMemcpy_DtoH", "generic\nD2H"),
            ("cuMemcpyAsync_HtoD_batch4", "generic async\nH2D ×4"),
            ("cuMemcpyAsync_DtoH_batch4", "generic async\nD2H ×4"),
        ),
    ),
    (
        "Pitched 2D and 3D copy APIs",
        (
            ("cuMemcpy2D_HtoD", "2D H2D\nsync"),
            ("cuMemcpy2D_DtoH", "2D D2H\nsync"),
            ("cuMemcpy2DAsync_HtoD", "2D H2D\nasync"),
            ("cuMemcpy2DAsync_DtoH", "2D D2H\nasync"),
            ("cuMemcpy3D_HtoD", "3D H2D\nsync"),
            ("cuMemcpy3D_DtoH", "3D D2H\nsync"),
            ("cuMemcpy3DAsync_HtoD", "3D H2D\nasync"),
            ("cuMemcpy3DAsync_DtoH", "3D D2H\nasync"),
        ),
    ),
    (
        "CUDA Graph memcpy paths",
        (
            ("GraphMemcpy_HtoD", "Graph\nH2D"),
            ("GraphMemcpy_DtoH", "Graph\nD2H"),
            ("GraphMemcpy_roundtrip", "Graph\nround trip"),
        ),
    ),
    (
        "Direct mapped-UVA kernel access",
        (
            ("GraphDirectMappedUVA_RW", "Graph\ndirect UVA"),
            ("DirectLaunchMappedUVA_RW", "Kernel launch\ndirect UVA"),
        ),
    ),
)


def read_rows(csv_path: Path, payload_bytes: int) -> dict[str, dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = {
            row["api"]: row
            for row in csv.DictReader(handle)
            if int(row["bytes"]) == payload_bytes
        }
    required = {api for _, items in PANELS for api, _ in items}
    missing = sorted(required - rows.keys())
    if missing:
        raise SystemExit(f"missing benchmark rows: {', '.join(missing)}")
    unverified = sorted(api for api in required if rows[api]["verified"] != "1")
    if unverified:
        raise SystemExit(f"refusing to plot unverified rows: {', '.join(unverified)}")
    return rows


def add_panel(ax, title: str, items, rows, panel_letter: str) -> None:
    x = np.arange(len(items), dtype=float)
    width = 0.235

    for mode_index, (column, label, color) in enumerate(MODES):
        values = [float(rows[api][column]) for api, _ in items]
        offsets = x + (mode_index - 1) * width
        bars = ax.bar(
            offsets,
            values,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
        )
        if column == "protected_GiB_s":
            for bar, value in zip(bars, values):
                ax.annotate(
                    f"{value:.1f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#9B4B32",
                    fontweight="semibold",
                )

    ax.set_title(f"{panel_letter}  {title}", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x, [label for _, label in items])
    ax.tick_params(axis="x", labelsize=8.3, length=0, pad=7)
    ax.tick_params(axis="y", labelsize=8.5, colors="#52606D")
    ax.set_ylabel("Throughput (GiB/s)", fontsize=9.5, color="#364152")
    ax.grid(axis="y", color="#D9E2EC", linewidth=0.75, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.set_ylim(0, 28.5 if len(items) > 2 else 19.0)
    ax.set_facecolor("#FBFCFE")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bytes", type=int, default=64 * 1024 * 1024)
    args = parser.parse_args()

    rows = read_rows(args.csv, args.bytes)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlecolor": "#172B4D",
            "text.color": "#243B53",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "svg.hashsalt": "cuda-hook-crypto-throughput-20260819",
        }
    )
    fig = plt.figure(figsize=(17, 11), constrained_layout=False)
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.55, 1.0),
        height_ratios=(1.0, 0.84),
        left=0.06,
        right=0.98,
        bottom=0.095,
        top=0.84,
        wspace=0.18,
        hspace=0.42,
    )
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]

    for ax, (title, items), letter in zip(axes, PANELS, "ABCD"):
        add_panel(ax, title, items, rows, letter)

    fig.suptitle(
        "CUDA API Throughput Under Three Hook Modes",
        x=0.06,
        y=0.955,
        ha="left",
        fontsize=23,
        fontweight="bold",
        color="#102A43",
    )
    fig.text(
        0.06,
        0.912,
        "64 MiB payload  ·  median of 3 rounds  ·  RTX 4080 SUPER  ·  higher is better",
        ha="left",
        fontsize=11.5,
        color="#627D98",
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in MODES]
    labels = [label for _, label, _ in MODES]
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.955),
        ncol=3,
        frameon=False,
        fontsize=10,
        handlelength=1.25,
        columnspacing=1.6,
    )
    fig.text(
        0.06,
        0.035,
        "Protected-bar labels show measured GiB/s. All plotted cases passed correctness verification; plaintext fallback = 0.",
        ha="left",
        fontsize=9.2,
        color="#627D98",
    )
    fig.text(
        0.98,
        0.035,
        "Source: results/api-throughput-20260819-summary.csv",
        ha="right",
        fontsize=9.2,
        color="#829AB1",
    )

    base = args.output_dir / "api-throughput-64mib"
    metadata = {"Date": None}
    svg_path = base.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight", metadata=metadata)
    # Matplotlib writes harmless spaces after SVG path commands. Strip them so
    # `git diff --check` stays useful for the rest of the repository.
    svg_text = svg_path.read_text(encoding="utf-8")
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    fig.savefig(base.with_suffix(".png"), dpi=220, bbox_inches="tight", metadata=metadata)


if __name__ == "__main__":
    main()
