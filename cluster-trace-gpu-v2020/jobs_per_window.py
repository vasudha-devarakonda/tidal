#!/usr/bin/env python3
"""Number of jobs per time window from the Alibaba PAI GPU trace (v2020).

Reads data/pai_job_table.tar.gz directly and counts how many jobs start
(start_time) in each window. Jobs with no start_time (Waiting) are skipped.

Settings:
    -window SECONDS   window size in seconds (default 300 = 5 min)
    -normalize        also give each window's share of ALL jobs in the trace
                      (count / total jobs over the entire timeline; the column
                      sums to 1) and plot that instead of raw counts
    -count tasks      count tasks instead of jobs (what analysis.ipynb Figure 3
                      plots); use with -window 3600 to reproduce Figure 3
    -divide N         divide the counts by N: same curve, values N times smaller
                      (CSV gets the exact value and a rounded whole-job column)
    -xaxis windows    x-axis counts windows (0, 1, 2, ...; e.g. 5-min steps with
                      -window 300) instead of hours
    -days N           how many days to plot, from the same Sunday the notebook
                      uses (default 7 = one week; -1 = whole trace). The CSV
                      always covers the whole trace.

Usage (from cluster-trace-gpu-v2020/):
    python jobs_per_window.py                         # 5-min windows, raw counts
    python jobs_per_window.py -window 60              # 1-minute windows
    python jobs_per_window.py -window 60 -normalize   # 1-minute windows, normalized
    python jobs_per_window.py -window 3600 -count tasks   # = analysis.ipynb Figure 3

Output (name holds every setting):
    <jobs|tasks>_window<W>s[_norm][_div<N>]_<D>days_from-<date>_x<hours|windows>.csv / .png
    e.g. tasks_window300s_div5_1days_from-1970-01-25_xwindows.png
    CSV columns: window_start_s, num_<unit>[, _norm][, _div<N>, _div<N>_int]
    (the CSV covers the whole trace; days/xaxis only change the plot)
"""
import argparse
import os
import tarfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
JOB_TABLE = os.path.join(HERE, "data", "pai_job_table.tar.gz")
COLUMNS = ["job_name", "inst_id", "user", "status", "start_time", "end_time"]

ap = argparse.ArgumentParser()
ap.add_argument("-window", type=float, default=300, help="window size in seconds (default 300 = 5 min)")
ap.add_argument("-normalize", action="store_true", help="fraction of all jobs: count / total jobs in the trace")
ap.add_argument("-count", choices=["jobs", "tasks"], default="jobs",
                help="count jobs (job table) or tasks (task table, like analysis.ipynb Figure 3)")
ap.add_argument("-divide", type=float, default=None,
                help="divide counts by this number (same curve, smaller values), e.g. 10")
ap.add_argument("-xaxis", choices=["hours", "windows"], default="hours",
                help="x-axis in hours (like Figure 3) or in window numbers (0, 1, 2, ... one per window)")
ap.add_argument("-days", type=int, default=7, help="days to plot from the week start (default 7 like the notebook; -1 = all)")
args = ap.parse_args()
W = args.window

def read_table(name, cols):
    path = os.path.join(HERE, "data", f"{name}.tar.gz")
    names = open(os.path.join(HERE, "data", f"{name}.header")).read().strip().split(",")
    with tarfile.open(path, "r:gz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".csv"))
        return pd.read_csv(tar.extractfile(member), header=None, names=names, usecols=cols)


if args.count == "jobs":
    start = read_table("pai_job_table", ["start_time"]).start_time.dropna().to_numpy()
else:
    # same as analysis.ipynb Figure 3: task start_time, tasks joined to the job table,
    # start_time == 0 treated as missing
    jobs = read_table("pai_job_table", ["job_name"])
    tasks = read_table("pai_task_table", ["job_name", "start_time"])
    tasks = tasks[tasks.job_name.isin(jobs.job_name)]
    start = tasks.start_time.replace(0, np.nan).dropna().to_numpy()
UNIT = args.count            # "jobs" or "tasks"

# windows are aligned to the notebook's week start, so window k (from week start)
# covers [week0 + k*W, week0 + (k+1)*W)
week0 = pd.Timestamp("1970-01-25 00:00", tz="Asia/Shanghai").timestamp()   # a Sunday
t0 = week0 - np.ceil((week0 - start.min()) / W) * W
idx = np.floor((start - t0) / W).astype(np.int64)
counts = np.bincount(idx)
window_start = t0 + np.arange(len(counts)) * W

out = pd.DataFrame({"window_start_s": window_start, f"num_{UNIT}": counts})
values, ylabel = counts, f"jobs per {W:g}s window"
if args.normalize:
    norm = counts / counts.sum()
    out[f"num_{UNIT}_norm"] = norm
    values, ylabel = norm, f"fraction of all jobs per {W:g}s window"
if args.divide:
    scaled = counts / args.divide
    out[f"num_{UNIT}_div{args.divide:g}"] = scaled.round(4)                    # exact, same shape
    out[f"num_{UNIT}_div{args.divide:g}_int"] = np.rint(scaled).astype(int)    # whole jobs to submit
    values = scaled

# file name = every setting: <count>_window<W>s[_norm][_div<N>]_<days>_from-<date>_x<axis>
start_date = pd.Timestamp(week0, unit="s", tz="UTC").tz_convert("Asia/Shanghai").strftime("%Y-%m-%d")
tag = (f"{UNIT}_window{W:g}s"
       + ("_norm" if args.normalize else "")
       + (f"_div{args.divide:g}" if args.divide else "")
       + (f"_{args.days}days" if args.days > 0 else "_alldays")
       + f"_from-{start_date}"
       + f"_x{args.xaxis}")
csv_path = os.path.join(HERE, f"{tag}.csv")
out.to_csv(csv_path, index=False)

print(f"window size: {W:g}s | normalize: {args.normalize}")
print(f"{UNIT} counted: {len(start):,} over {len(counts):,} windows")
print(f"{UNIT} per window: mean {counts.mean():.4f}, max {counts.max()}")
if args.normalize:
    print(f"normalized = count / {counts.sum():,} total {UNIT} (column sums to {norm.sum():.6f})")
if args.divide:
    print(f"divided by {args.divide:g}: max {scaled.max():.1f}, mean {scaled.mean():.2f} "
          f"(rounded total {np.rint(scaled).sum():,.0f} {UNIT})")
print(f"saved {csv_path}")

# ---- plot: same style as analysis.ipynb "Figure 3: Task submission patterns" ----
# x = hours from the beginning of a week (Sun. to Sat.), Asia/Shanghai time,
# week 0 starts at the same hour as the notebook (hourofyear offset -600).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"font.size": 16, "lines.linewidth": 2.5})

hours = (window_start - week0) / 3600
num_days = args.days if args.days > 0 else int(np.ceil(hours.max() / 24))
show = (hours >= 0) & (hours <= 24 * num_days)

plt.figure(figsize=(12, 3), dpi=120)
lw = 2.5 if W >= 600 else (1.0 if W >= 60 else 0.4)
if args.xaxis == "windows":
    win = np.rint((window_start - week0) / W).astype(int)          # window number from week start
    n_win = int(round(24 * 3600 * num_days / W))
    plt.plot(win[show], values[show], color="tomato", lw=lw)
    wlabel = f"{W / 60:g}-min" if W % 60 == 0 else f"{W:g}s"
    plt.xlabel(f"{wlabel} windows from the beginning of the "
               + ("day" if num_days == 1 else "week (Sun. to Sat.)" if num_days <= 7 else "first Sunday"))
else:
    plt.plot(hours[show], values[show], color="tomato", lw=lw)
    plt.xlabel("Hours from the beginning of a week (Sun. to Sat.)" if num_days <= 7
               else "Hours from the first Sunday")
per = "" if (W == 3600 and not args.normalize) or args.xaxis == "windows" else f" / {W:g}s"
if args.divide:
    plt.ylabel(f"{UNIT.capitalize()} ÷ {args.divide:g}" + per)
else:
    plt.ylabel(("Frac. of " if args.normalize else "Num. of ") + UNIT.capitalize() + per)
plt.grid(alpha=0.8, linestyle="-.")
plt.ylim(0, )
if args.xaxis == "windows":
    plt.xlim(0, n_win)
    step = max(1, int(round(n_win / 12)))                 # ~12 labelled ticks
    per_hour = 3600 / W
    if per_hour >= 1 and float(per_hour).is_integer():    # snap to whole hours if possible
        step = max(int(per_hour), int(per_hour) * max(1, round(step / per_hour)))
    _ = plt.xticks(np.arange(0, n_win + 1, step))
    if n_win <= 400:
        plt.gca().set_xticks(np.arange(0, n_win + 1), minor=True)   # small tick every window
else:
    plt.xlim(0, 24 * num_days)
    step = 24 if num_days <= 14 else 24 * 7
    _ = plt.xticks(np.arange(0, 24 * num_days + 1, step))
# day labels on top: "Day 1 (Sun)", "Day 2 (Mon)", ... centred over each day,
# with a line at every day boundary
ax = plt.gca()
per_day = (24 * 3600 / W) if args.xaxis == "windows" else 24       # x-units in one day
names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
label_every = 1 if num_days <= 14 else 7
for d in range(num_days):
    if d > 0:
        ax.axvline(d * per_day, color="grey", lw=1, ls="--", alpha=0.7)
    if d % label_every == 0:
        ax.text((d + 0.5) * per_day, 1.02, f"Day {d + 1} ({names[d % 7]})",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=13)

png_path = csv_path[:-4] + ".png"
plt.savefig(png_path, bbox_inches="tight")
print(f"plot: first {num_days} day(s) from week start -> saved {png_path}")
