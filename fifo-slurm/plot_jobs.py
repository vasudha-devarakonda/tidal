
import argparse
import csv
import glob
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b0b0b0"
GPU_COLORS = ["#257de0", "#00b894", "#6a4ce2", "#f2a600"]  # GPU 0..3
REF_SECONDS = 39.51   # job 26 alone (resnet50_26.out, 2026-11-25)
TEXT, TEXT2 = "#191919", "#666666"


def latest_run_dir():
    runs = sorted(d for d in glob.glob(os.path.join(HERE, "runs", "*"))
                  if os.path.exists(os.path.join(d, "jobs.csv")))
    if not runs:
        raise SystemExit("No runs/*/jobs.csv found - run run_parallel.sh first.")
    return runs[-1]


def ts(s):
    return datetime.fromisoformat(s.replace("T", " "))


def training_time(out_file):
    """Seconds of training reported by resnet50_random.py, or None."""
    if out_file is None or not os.path.exists(out_file):
        return None
    m = re.search(r"Total training time:\s*([\d.]+)", open(out_file).read())
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default=None)
    ap.add_argument("--ref", default=os.path.join(HERE, "resnet50_26.out"))
    ap.add_argument("--ref-seconds", type=float, default=REF_SECONDS,
                    help="reference training time if the --ref file is gone")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run_dir = a.run_dir or latest_run_dir()
    out_png = a.out or os.path.join(run_dir, "jobs_timeline.png")

    jobs = list(csv.DictReader(open(os.path.join(run_dir, "jobs.csv"))))
    jobs = [j for j in jobs if j["start"] and j["end"]]
    has_gpu = all(j.get("gpu", "") != "" for j in jobs)
    jobs.sort(key=lambda j: (int(j["gpu"]) if has_gpu else 0, int(j["jobid"])))
    color = lambda j: GPU_COLORS[int(j["gpu"]) % 4] if has_gpu else BLUE
    queue = list(csv.DictReader(open(os.path.join(run_dir, "queue_log.csv"))))

    ref_id = re.search(r"_(\d+)\.out$", os.path.basename(a.ref))
    ref_id = ref_id.group(1) if ref_id else "26"
    ref_train = training_time(a.ref) or a.ref_seconds

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13, 12), gridspec_kw={"height_ratios": [3, 1.4, 2]})
    for ax in (ax1, ax2, ax3):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TEXT2)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)

    # ---- 1. timeline ----
    t0 = min(ts(j["submit"]) for j in jobs)
    for i, j in enumerate(jobs):
        sub, st, en = ts(j["submit"]), ts(j["start"]), ts(j["end"])
        if st > sub:
            ax1.barh(i, st - sub, left=sub, height=0.6, color=GRAY,
                     edgecolor="white", lw=2)
        ax1.barh(i, en - st, left=st, height=0.6, color=color(j),
                 edgecolor="white", lw=2)
        ax1.text(en, i, f"  wait {j['wait_s']}s, run {j['run_s']}s",
                 va="center", fontsize=8, color=TEXT2)
    # reference row: how long one job takes alone, drawn from submit time
    from datetime import timedelta
    ri = len(jobs)
    ax1.barh(ri, timedelta(seconds=ref_train), left=min(ts(j["submit"]) for j in jobs),
             height=0.6, color=ORANGE, edgecolor="white", lw=2)
    ax1.text(min(ts(j["submit"]) for j in jobs) + timedelta(seconds=ref_train), ri,
             f"  {ref_train:.1f}s training", va="center", fontsize=8, color=TEXT2)
    labels = [f"job {j['jobid']}" + (f"  (GPU {j['gpu']})" if has_gpu else "") for j in jobs]
    ax1.set_yticks(range(len(jobs) + 1), labels + [f"job {ref_id} alone (ref)"])
    ax1.invert_yaxis()
    ax1.axvline(t0, color=TEXT2, ls=":", lw=1)
    ax1.text(t0, -0.8, " all submitted", fontsize=8, color=TEXT2)
    handles = [Patch(color=GRAY, label="waiting in queue (PENDING)")]
    if has_gpu:
        for g in sorted({int(j["gpu"]) for j in jobs}):
            n = sum(int(j["gpu"]) == g for j in jobs)
            handles.append(Patch(color=GPU_COLORS[g % 4], label=f"running on GPU {g} ({n} jobs)"))
    else:
        handles.append(Patch(color=BLUE, label="running on a GPU"))
    handles.append(Patch(color=ORANGE, label="1 job alone (reference)"))
    ax1.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    ax1.set_title(f"Slurm job timeline - {os.path.basename(run_dir)} "
                  f"({len(jobs)} jobs" + (f", {jobs[0]['shards']} GB shards" if jobs and jobs[0].get("shards") else "") + ", 4x A16)", loc="left", color=TEXT)

    # ---- 2. queue counts ----
    qt = [datetime.fromisoformat(r["time"]) for r in queue]
    ax2.step(qt, [int(r["pending"]) for r in queue], where="post",
             color=GRAY, lw=2, label="pending")
    ax2.step(qt, [int(r["running"]) for r in queue], where="post",
             color=BLUE, lw=2, label="running")
    ax2.set_ylabel("jobs", color=TEXT2)
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper right", frameon=False, fontsize=9)
    ax2.set_title("Jobs in queue over time", loc="left", color=TEXT)
    # leave room on the right for the "wait/run" labels
    from datetime import timedelta as _td
    _end = max(ts(j["end"]) for j in jobs)
    ax1.set_xlim(right=_end + _td(seconds=0.18 * (_end - t0).total_seconds()))
    ax2.set_xlim(ax1.get_xlim())
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))

    # ---- 3. training time vs reference ----
    names = [j["jobid"] for j in jobs]
    def out_path(n):
        for d in (run_dir, HERE):
            f = os.path.join(d, f"resnet50_{n}.out")
            if os.path.exists(f):
                return f
    tt = [training_time(out_path(n)) or 0 for n in names]
    bars = ax3.bar(range(len(names)), tt, color=[color(j) for j in jobs], width=0.6)
    ax3.set_xticks(range(len(names)), names)
    ax3.bar_label(bars, fmt="%.1fs", fontsize=8, color=TEXT2)
    if ref_train:
        ax3.axhline(ref_train, color=ORANGE, ls="--", lw=2,
                    label=f"job {ref_id} alone (reference): {ref_train:.1f}s")
        ax3.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    ax3.set_xlabel("job id" + (" (grouped by GPU)" if has_gpu else ""), color=TEXT2)
    ax3.set_ylabel("training time (s)", color=TEXT2)
    ax3.grid(axis="x", visible=False)
    ax3.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax3.set_title("Training time per job vs one job running alone",
                  loc="left", color=TEXT)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
