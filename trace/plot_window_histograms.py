"""
Per-window histograms, two separate graphs for every 10-minute window:

  trace/window_NNN.png  REAL trace: active containers per memory tier
                        (Low / Medium / High), from qps.csv + GPU memory tiers.
  final/window_NNN.png  FINAL synthetic workload (job_workloads/block_NNN.json):
                        active jobs per model, bars colored by tier, models
                        grouped Low -> Medium -> High by static memory.

Both use a fixed y-axis across all windows so windows are comparable.
Bars are split into continuing (solid) and new (hatched) jobs.

Also writes one overview grid per set (all windows as small multiples):
  trace_all_windows.png, final_all_windows.png
and the same overviews split into readable pages (--page-size windows each):
  pages/trace/trace_wAAA-BBB.png, pages/final/final_wAAA-BBB.png
and trace-vs-final side by side for the same windows (one row per window):
  compare/compare_wAAA-BBB.png
"""

import argparse
import glob
import json
import os
import sys

OCTO_DIR = os.path.dirname(os.path.abspath(__file__))
TRACE_DIR = os.path.dirname(OCTO_DIR)
sys.path.insert(0, TRACE_DIR)
sys.path.insert(0, OCTO_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from categorize_containers_memory import CATEGORIES, build_dataset
from generate_job_workload import WINDOW_SECONDS, extract_real_jobs
from generate_model_workload import load_models

# Reference categorical palette, slots 1-3 (pre-validated for CVD separation).
TIER_COLORS = {"Low": "#2a78d6", "Medium": "#eb6834", "High": "#1baf7a"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3df"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def draw_bars(ax, labels, cont, new, colors, ymax, label_values=True):
    x = np.arange(len(labels))
    ax.bar(x, cont, width=0.7, color=colors, edgecolor="white", linewidth=1)
    ax.bar(x, new, bottom=cont, width=0.7, color=colors, alpha=0.45,
           hatch="///", edgecolor="white", linewidth=1)
    if label_values:
        for xi, c, n in zip(x, cont, new):
            ax.text(xi, c + n + ymax * 0.015, str(int(c + n)), ha="center",
                    va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, ymax)
    style_axes(ax)


def legend_handles(tiers):
    h = [Patch(facecolor=TIER_COLORS[t], label=t) for t in tiers]
    h += [Patch(facecolor="#9a9994", label="continuing"),
          Patch(facecolor="#9a9994", alpha=0.45, hatch="///", edgecolor="white", label="new")]
    return h


def real_trace_counts():
    cwd = os.getcwd()
    os.chdir(TRACE_DIR)
    try:
        _, _, _, active = build_dataset(WINDOW_SECONDS)
    finally:
        os.chdir(cwd)
    real = extract_real_jobs(active, WINDOW_SECONDS)
    horizon = int(active["time_window"].max() // WINDOW_SECONDS) + 1
    counts = {c: (np.zeros(horizon, int), np.zeros(horizon, int)) for c in CATEGORIES}  # (cont, new)
    for _, j in real.iterrows():
        cont, new = counts[j["category"]]
        s, d = j["start_w"], j["duration_w"]
        new[s] += 1
        cont[s + 1:min(s + d, horizon)] += 1
    return horizon, counts


def final_counts(workload_dir, model_names):
    files = sorted(glob.glob(os.path.join(workload_dir, "block_*.json")))
    rows = []
    for f in files:
        b = json.load(open(f))
        cont = {m: 0 for m in model_names}
        new = {m: 0 for m in model_names}
        for e in b["models"]:
            (new if e["status"] == "new" else cont)[e["name"]] += 1
        rows.append((b["window_index"], cont, new))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workload-dir", default=os.path.join(OCTO_DIR, "job_workloads"))
    p.add_argument("--models-file", default=os.path.join(OCTO_DIR, "models_octo.json"))
    p.add_argument("--out-dir", default=os.path.join(OCTO_DIR, "window_histograms"))
    p.add_argument("--page-size", type=int, default=12,
                   help="windows per page in window_histograms/pages/ (default 12)")
    p.add_argument("--compare-page-size", type=int, default=6,
                   help="windows per trace-vs-final compare page (default 6)")
    args = p.parse_args()

    for sub in ("trace", "final"):
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)

    models = load_models(args.models_file).sort_values("static_memory_gb")
    model_names = models["name"].tolist()
    model_tier = dict(zip(models["name"], models["category"].astype(str)))
    model_colors = [TIER_COLORS[model_tier[m]] for m in model_names]

    # ---- trace ----------------------------------------------------------
    horizon, tc = real_trace_counts()
    trace_ymax = max((tc[c][0] + tc[c][1]).max() for c in CATEGORIES) * 1.12
    tier_colors = [TIER_COLORS[c] for c in CATEGORIES]
    for w in range(horizon):
        cont = [tc[c][0][w] for c in CATEGORIES]
        new = [tc[c][1][w] for c in CATEGORIES]
        fig, ax = plt.subplots(figsize=(5, 3.6))
        draw_bars(ax, CATEGORIES, cont, new, tier_colors, trace_ymax)
        ax.set_ylabel("Active containers", color=MUTED)
        ax.set_title(f"Trace - window {w:03d} ({w * 10}-{w * 10 + 10} min), "
                     f"total {sum(cont) + sum(new)}", fontsize=10, color=INK, loc="left")
        ax.legend(handles=legend_handles(CATEGORIES), fontsize=8, frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "trace", f"window_{w:03d}.png"), dpi=110)
        plt.close(fig)

    # ---- final ----------------------------------------------------------
    fr = final_counts(args.workload_dir, model_names)
    short = {m: m.replace("stochastic_depth_101", "stoch_depth101").replace("-125m", "").replace("-160m", "")
             for m in model_names}

    def draw_final(ax, i, labels=False):
        """Same Low/Medium/High bars and y-axis as the trace; each tier bar is
        stacked by model (continuing solid, new hatched), white gaps between models."""
        _, c, n = fr[i]
        for x, tier in enumerate(CATEGORIES):
            bottom = 0
            for m in model_names:
                if model_tier[m] != tier:
                    continue
                seg_bottom = bottom
                for val, extra in ((c[m], {}), (n[m], {"alpha": 0.45, "hatch": "///"})):
                    if val:
                        ax.bar(x, val, bottom=bottom, width=0.7, color=TIER_COLORS[tier],
                               edgecolor="white", linewidth=1, **extra)
                        bottom += val
                seg = bottom - seg_bottom
                if seg:
                    # thicker white line marks the boundary between models
                    ax.plot([x - 0.35, x + 0.35], [bottom, bottom], color="white", lw=2.5)
                    if labels and seg >= trace_ymax * 0.05:
                        ax.text(x, seg_bottom + seg / 2, f"{short[m]} {seg}", ha="center",
                                va="center", fontsize=7.5, color=INK,
                                bbox={"boxstyle": "round,pad=0.15", "fc": "white",
                                      "ec": "none", "alpha": 0.8})
            if labels:
                ax.text(x, bottom + trace_ymax * 0.015, str(int(bottom)), ha="center",
                        va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(CATEGORIES)))
        ax.set_xticklabels(CATEGORIES)
        ax.set_ylim(0, trace_ymax)
        style_axes(ax)

    for w, c, n in fr:
        cont = [c[m] for m in model_names]
        new = [n[m] for m in model_names]
        fig, ax = plt.subplots(figsize=(5, 3.6))
        draw_final(ax, w, True)
        ax.set_ylabel("Active jobs", color=MUTED)
        tier_tot = {t: sum(c[m] + n[m] for m in model_names if model_tier[m] == t) for t in CATEGORIES}
        ax.set_title(f"Final workload - window {w:03d}, total {sum(cont) + sum(new)}  "
                     f"(Low {tier_tot['Low']} / Med {tier_tot['Medium']} / High {tier_tot['High']})",
                     fontsize=10, color=INK, loc="left")
        ax.legend(handles=legend_handles(CATEGORIES), fontsize=8, frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "final", f"window_{w:03d}.png"), dpi=110)
        plt.close(fig)

    # ---- overview grids -------------------------------------------------
    def grid(name, n, draw):
        cols = 12
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.35), sharey=True)
        for i, ax in enumerate(axes.flat):
            if i >= n:
                ax.axis("off")
                continue
            draw(ax, i)
            ax.set_xticks([])
            ax.set_title(f"w{i:03d}", fontsize=7, color=MUTED, pad=2)
            ax.tick_params(labelsize=6)
        fig.legend(handles=legend_handles(CATEGORIES), loc="upper center", ncol=5,
                   frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(os.path.join(args.out_dir, name), dpi=100)
        plt.close(fig)

    def draw_trace(ax, w, labels=False):
        draw_bars(ax, CATEGORIES, [tc[c][0][w] for c in CATEGORIES],
                  [tc[c][1][w] for c in CATEGORIES], tier_colors, trace_ymax, labels)

    grid("trace_all_windows.png", horizon, draw_trace)
    grid("final_all_windows.png", len(fr), draw_final)

    # ---- paged overviews: page_size windows per image, readable size ---
    def pages(prefix, n, draw, ylabel, rotate):
        page_dir = os.path.join(args.out_dir, "pages", prefix)
        os.makedirs(page_dir, exist_ok=True)
        cols = 4
        rows = int(np.ceil(args.page_size / cols))
        for start in range(0, n, args.page_size):
            stop = min(start + args.page_size, n)
            fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.3), sharey=True)
            for k, ax in enumerate(axes.flat):
                w = start + k
                if w >= stop:
                    ax.axis("off")
                    continue
                draw(ax, w, True)
                if rotate:
                    ax.tick_params(axis="x", labelrotation=40, labelsize=8)
                    for lbl in ax.get_xticklabels():
                        lbl.set_ha("right")
                total = int(sum(p.get_height() for p in ax.patches))
                ax.set_title(f"window {w:03d}  ({w * 10}-{w * 10 + 10} min)  total {total}",
                             fontsize=10, color=INK, loc="left")
                if k % cols == 0:
                    ax.set_ylabel(ylabel, color=MUTED)
            fig.legend(handles=legend_handles(CATEGORIES), loc="upper center", ncol=5,
                       frameon=False, fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(os.path.join(page_dir, f"{prefix}_w{start:03d}-{stop - 1:03d}.png"), dpi=100)
            plt.close(fig)

    pages("trace", horizon, draw_trace, "Active containers", False)
    pages("final", len(fr), draw_final, "Active jobs", False)

    # ---- compare pages: one row per window, trace (left) | final (right) ---
    compare_dir = os.path.join(args.out_dir, "compare")
    os.makedirs(compare_dir, exist_ok=True)
    n = min(horizon, len(fr))
    per = args.compare_page_size
    for start in range(0, n, per):
        stop = min(start + per, n)
        rows = stop - start
        fig, axes = plt.subplots(rows, 2, figsize=(11, rows * 3.0 + 0.6),
                                 gridspec_kw={"width_ratios": [1, 1]}, squeeze=False)
        for r, w in enumerate(range(start, stop)):
            ax_t, ax_f = axes[r]
            draw_trace(ax_t, w, True)
            draw_final(ax_f, w, True)
            total = sum(tc[c][0][w] + tc[c][1][w] for c in CATEGORIES)
            ax_t.set_title(f"window {w:03d} ({w * 10}-{w * 10 + 10} min) - TRACE, total {total}",
                           fontsize=10, color=INK, loc="left")
            ax_f.set_title(f"window {w:03d} - FINAL (your models), total {total}",
                           fontsize=10, color=INK, loc="left")
            ax_t.set_ylabel("Active containers", color=MUTED, fontsize=9)
            ax_f.set_ylabel("Active jobs", color=MUTED, fontsize=9)
        fig.legend(handles=legend_handles(CATEGORIES), loc="upper center", ncol=5,
                   frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (rows * 3.0 + 0.6)))
        fig.savefig(os.path.join(compare_dir, f"compare_w{start:03d}-{stop - 1:03d}.png"), dpi=100)
        plt.close(fig)

    # Consistency check: per-tier totals must match between trace and final.
    mismatch = sum(
        1 for w, c, n in fr
        for t in CATEGORIES
        if sum(c[m] + n[m] for m in model_names if model_tier[m] == t) != tc[t][0][w] + tc[t][1][w]
    )
    print(f"Wrote {horizon} trace + {len(fr)} final histograms to {args.out_dir}/ "
          f"(tier totals mismatch in {mismatch} window-tier cells)")


if __name__ == "__main__":
    main()
