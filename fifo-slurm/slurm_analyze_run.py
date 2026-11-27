# afte rthe runs are completed this file will analyse the submitted, queueing and pending (as per slurm), the gpu_memory 

#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import statistics
from collections import defaultdict
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b0b0b0"
TEXT2, GRID = "#666666", "#e6e6e6"


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ts(s):
    try:
        return datetime.fromisoformat(s).timestamp() if s else None
    except ValueError:
        return None


def read_csv(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y" if ygrid else "x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, out, name):
    path = os.path.join(out, f"{name}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


class Run:
    def __init__(self, run_dir):
        self.dir = run_dir
        self.settings = json.load(open(os.path.join(run_dir, "replay_settings.json")))
        self.jobs = read_csv(os.path.join(run_dir, "jobs.csv"))
        self.queue = read_csv(os.path.join(run_dir, "queue_log.csv"))
        self.gpu = read_csv(os.path.join(run_dir, "gpu_mem_log.csv"))
        sched = self.settings["schedule"]
        files = sorted(glob.glob(os.path.join(sched, "window_*.json")))[:self.settings["windows"]]
        self.windows = [json.load(open(f)) for f in files]
        summ = os.path.join(sched, "summary.json")
        self.divide = json.load(open(summ))["settings"]["divide"] if os.path.exists(summ) else None
        subs = [ts(j["submit"]) for j in self.jobs if ts(j["submit"])]
        self.t0 = min(subs) if subs else 0
        for j in self.jobs:
            j["_sub"], j["_st"], j["_en"] = ts(j["submit"]), ts(j["start"]), ts(j["end"])
            rs, ex = num(j["run_s"]), num(j["expected_runtime_s"])
            j["slowdown"] = round(rs / ex, 2) if rs and ex and j["state"] == "COMPLETED" else ""
        self.n_gpu = len({c.split("_")[0] for c in (self.gpu[0].keys() if self.gpu else []) if c.startswith("gpu")})

    def minutes(self, rows):
        return [num(r["elapsed_s"]) / 60 for r in rows]


def plot_submitted(r, out):
    W = r.windows[0]["window_size_s"] / r.settings.get("speedup", 1.0)
    n = len(r.windows)
    sub = [0] * n
    for j in r.jobs:
        if j["_sub"]:
            k = int((j["_sub"] - r.t0) // W)
            if 0 <= k < n:
                sub[k] += 1
    x = list(range(n))
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * n + 4), 4))
    ax.bar(x, sub, width=0.7, color=BLUE, edgecolor="white", lw=2, label="jobs submitted to Slurm")
    if r.divide:
        trace = [w["trace_tasks"] / r.divide for w in r.windows]
        ax.plot(x, trace, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2,
                label=f"trace tasks ÷ {r.divide:g}")
    step = max(1, n // 20)
    ax.set_xticks(x[::step], [f"{k}\n{int(k * r.windows[0]['window_size_s'] // 60)}m" for k in x[::step]])
    ax.set_xlabel("5-min window", color=TEXT2)
    ax.set_ylabel("jobs", color=TEXT2)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    style(ax)
    save(fig, out, "submitted")
    with open(os.path.join(out, "submitted.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_index", "trace_tasks", "planned_jobs", "submitted_jobs"])
        for k in x:
            w.writerow([k, r.windows[k]["trace_tasks"], r.windows[k]["num_jobs"], sub[k]])


def plot_queue(r, out):
    t = r.minutes(r.queue)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.step(t, [int(q["pending"]) for q in r.queue], where="post", color=GRAY, lw=2, label="pending")
    ax.step(t, [int(q["running"]) for q in r.queue], where="post", color=BLUE, lw=2, label="running")
    ax.set_xlabel("minutes since start", color=TEXT2)
    ax.set_ylabel("jobs", color=TEXT2)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    style(ax)
    save(fig, out, "queue")


def plot_gpu_mem(r, out):
    if not r.gpu:
        return
    t = r.minutes(r.gpu)
    fig, axes = plt.subplots(r.n_gpu, 1, figsize=(10, 2.2 * r.n_gpu), sharex=True)
    for g, ax in enumerate(axes):
        ax.plot(t, [num(x[f"gpu{g}_total_mb"]) for x in r.gpu], color=TEXT2, ls="--", lw=1.5, label="upper limit (total)")
        ax.plot(t, [num(x[f"gpu{g}_used_mb"]) for x in r.gpu], color=BLUE, lw=2, label="used")
        ax.set_ylabel(f"GPU {g} (MB)", color=TEXT2)
        ax.set_ylim(bottom=0)
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.35), ncol=2, frameon=False, fontsize=9)
    axes[-1].set_xlabel("minutes since start", color=TEXT2)
    save(fig, out, "gpu_mem")


def plot_gpu_jobs(r, out):
    js = [j for j in r.jobs if j["_st"] and j["gpu"] not in ("", None)]
    if not js:
        return
    gpus = list(range(max(r.n_gpu, max(int(j["gpu"]) for j in js) + 1)))
    end = max(j["_en"] or j["_st"] for j in js)
    events = sorted({r.t0, end} | {j["_st"] for j in js} | {j["_en"] for j in js if j["_en"]})
    counts = {g: [] for g in gpus}
    for t in events:
        for g in gpus:
            counts[g].append(sum(1 for j in js if int(j["gpu"]) == g and j["_st"] <= t < (j["_en"] or end + 1)))
    mins = [(t - r.t0) / 60 for t in events]
    total = [sum(counts[g][i] for g in gpus) for i in range(len(events))]
    with open(os.path.join(out, "gpu_jobs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "minutes_since_start"] + [f"gpu{g}_running_jobs" for g in gpus] + ["total_running_jobs"])
        for i, t in enumerate(events):
            w.writerow([datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S"), round(mins[i], 2)]
                       + [counts[g][i] for g in gpus] + [total[i]])
    top = max(max(c) for c in counts.values())
    fig, axes = plt.subplots(len(gpus) + 1, 1, figsize=(10, 2 * (len(gpus) + 1)), sharex=True)
    for g, ax in zip(gpus, axes):
        ax.step(mins, counts[g], where="post", color=BLUE, lw=2)
        ax.set_ylabel(f"GPU {g} jobs", color=TEXT2)
        ax.set_ylim(0, top + 1)
        style(ax)
    axes[-1].step(mins, total, where="post", color=ORANGE, lw=2)
    axes[-1].set_ylabel("total jobs", color=TEXT2)
    axes[-1].set_ylim(0, max(total) + 2)
    style(axes[-1])
    axes[-1].set_xlabel("minutes since start", color=TEXT2)
    save(fig, out, "gpu_jobs")


def write_tables(r, out):
    keys = ["slurm_id", "name", "job_type", "model", "batch_size", "shards", "window_index", "gpu", "state",
            "submit", "start", "end", "wait_s", "run_s", "expected_runtime_s", "slowdown"]
    with open(os.path.join(out, "jobs_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(r.jobs)

    def stats(v):
        v = sorted(v)
        if not v:
            return {}
        return {"n": len(v), "mean": round(statistics.mean(v), 2), "median": round(statistics.median(v), 2),
                "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 2), "max": round(v[-1], 2)}

    states = defaultdict(int)
    for j in r.jobs:
        states[j["state"]] += 1
    ends = [j["_en"] for j in r.jobs if j["_en"]]
    per_gpu = defaultdict(int)
    for j in r.jobs:
        if j["gpu"] not in ("", None):
            per_gpu[f"gpu{j['gpu']}"] += 1
    by_type = defaultdict(list)
    for j in r.jobs:
        if j["slowdown"] != "":
            by_type[j["job_type"]].append(j["slowdown"])
    summary = {
        "run": os.path.basename(os.path.normpath(r.dir)),
        "settings": r.settings,
        "jobs": len(r.jobs),
        "states": dict(states),
        "makespan_min": round((max(ends) - r.t0) / 60, 1) if ends else None,
        "wait_s": stats([num(j["wait_s"]) for j in r.jobs if num(j["wait_s"]) is not None]),
        "run_s": stats([num(j["run_s"]) for j in r.jobs if num(j["run_s"]) is not None]),
        "slowdown": stats([j["slowdown"] for j in r.jobs if j["slowdown"] != ""]),
        "slowdown_by_type": {k: stats(v) for k, v in sorted(by_type.items())},
        "jobs_per_gpu": dict(sorted(per_gpu.items())),
        "max_pending": max((int(q["pending"]) for q in r.queue), default=None),
        "peak_gpu_used_mb": {f"gpu{g}": max(num(x[f"gpu{g}_used_mb"]) for x in r.gpu) for g in range(r.n_gpu)},
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  {os.path.join(out, 'jobs_summary.csv')}\n  {os.path.join(out, 'summary.json')}")
    return summary


def write_workload_summary(r, out):
    by = defaultdict(list)
    for j in r.jobs:
        by[(j["model"], int(j["batch_size"]))].append(j)

    def row(name, model, batch, js):
        subs = [j["_sub"] for j in js if j["_sub"]]
        ends = [j["_en"] for j in js if j["_en"]]
        alone = {num(j["expected_runtime_s"]) for j in js}
        return {"job_type": name, "model": model, "batch_size": batch, "jobs": len(js),
                "completed": sum(j["state"] == "COMPLETED" for j in js),
                "shards": "/".join(sorted({j["shards"] for j in js})),
                "runtime_alone_s": alone.pop() if len(alone) == 1 else "",
                "first_submit_min": round((min(subs) - r.t0) / 60, 1) if subs else "",
                "last_end_min": round((max(ends) - r.t0) / 60, 1) if ends else ""}

    rows = [row(f"{m}_{b}", m, b, by[(m, b)]) for m, b in sorted(by)]
    rows.append(row("ALL", "", "", r.jobs))
    path = os.path.join(out, "workload_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  {path}")


def find_runs(paths):
    found = {}
    for p in paths:
        p = p if os.path.isdir(p) else os.path.join(HERE, p)
        dirs = [p] if os.path.exists(os.path.join(p, "jobs.csv")) else \
            sorted(d for d in glob.glob(os.path.join(p, "*")) if os.path.exists(os.path.join(d, "jobs.csv")))
        if not dirs:
            print(f"skipping {p}: no jobs.csv in it or its subfolders")
        for d in dirs:
            name = os.path.basename(os.path.normpath(d))
            if name in found:
                print(f"skipping {d}: same run as {found[name]}")
                continue
            found[name] = d
    return [found[k] for k in sorted(found)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run folders, or runs/ and saved_runs/ to analyze every run inside")
    a = ap.parse_args()

    dirs = find_runs(a.paths)
    if not dirs:
        raise SystemExit("no runs found")
    for d in dirs:
        print(f"\n=== {d}")
        analyze(d)


def analyze(run_dir):
    out = os.path.join(run_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    r = Run(run_dir)

    print(f"saved in {out}:")
    s = write_tables(r, out)
    write_workload_summary(r, out)
    plot_submitted(r, out)
    plot_queue(r, out)
    plot_gpu_mem(r, out)
    plot_gpu_jobs(r, out)

    mk = s["makespan_min"]
    print(f"\nmakespan: {mk} min ({round(mk * 60) if mk else None} s)")
    w = s["wait_s"]
    print(f"jobs {s['jobs']} {s['states']} | makespan {s['makespan_min']} min | "
          f"wait median {w.get('median')}s, p95 {w.get('p95')}s, max {w.get('max')}s | "
          f"slowdown median {s['slowdown'].get('median')}x | jobs per GPU {s['jobs_per_gpu']}")
    return r


if __name__ == "__main__":
    main()
