"""Builds ~/tidal/analysis/compare_fifo_mm.ipynb (raw JSON; nbformat is not installed)."""
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/tidal/analysis/compare_fifo_mm.ipynb")
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# FIFO (Slurm shards) vs mm (USE_MM + orchestrator) on 4× A16

Both systems replay the same jobs from one schedule in `fifo-slurm/workloads/schedules/` (any folder in the
`generate_workload.py` format; the notebook reads which one from the runs): windows `window_000` up to
`window_<N-1>`, where N is the runs' `-max-windows`.
Window *k*'s jobs arrive at *k* × 300 s.

- **FIFO**: `fifo-slurm/replay_workload.py -max-windows N`. Each job asks Slurm for `shard:N` (~N GB) and waits in a
  FIFO queue until a GPU has N free shards.
- **mm**: `tidal-mm/replay_mm.py -max-windows N -mode 0` and `-mode 1`, with memory-aware admission.
  Arriving jobs wait in a strict FIFO queue. The head starts on a GPU (the one whose running jobs hold the fewest
  shards) as soon as every job there, itself included, would still get at least its mm floor. The floor is the job's
  fixed memory (weights, gradients, optimizer state) plus its transient peak, measured per job type
  (`tidal-mm/floors.json`). One orchestrator per GPU splits that GPU's memory among its jobs, and each job offloads
  activations to stay within its share:
  - `-m 0` gives every job an equal share.
  - `-m 1` gives shares in proportion to each job's floor + saved activations.

  The orchestrator is tidal-mm's build with an `add_client` race fixed (`tidal-mm/orchestrator/`).
  The first mm attempt, with no admission (every job started on arrival), is shown where it helps: most of its jobs
  ran out of GPU memory and an orchestrator crashed, so it stopped after 1 hour.

All three runs use the same training script, models and PyTorch build (the customized `pytorch_mm` env; FIFO was run with
`-python` pointing at it). The original FIFO run (stock PyTorch in the `rockamte` env) is shown
for reference only (the one with the same N). `mother_script.sh` runs FIFO and both mm modes and records
them in `mother_runs/<time>/runs.txt`; this notebook reads the newest such file (or `COMPARE_RUNS=<runs.txt>`).

**Metrics**
- **JCT** (job completion time) = end − arrival, where arrival is the job's window start.
- **Queue wait** = start − arrival. It is 0 under mm, by construction.
- **Run time** = end − start.
- **Slowdown** = run time ÷ the profiled solo runtime (`expected_runtime_s`). The profiles were taken with stock
  PyTorch, and the customized build is slower even when a job runs alone, so absolute slowdowns are inflated for both
  systems. Compare slowdowns between FIFO and mm, not against 1.0.
""")

code("""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TIDAL = os.path.expanduser("~/tidal")
DEFAULT_SCHEDULE = "tasks_window300s_div10_day1-Sun_1days_seed0"   # used only when no run says otherwise

def latest(pattern):
    runs = sorted(glob.glob(pattern))
    return runs[-1] if runs else None

# Edit these to pick other runs.
# Which runs to compare. By default, the ones the newest mother_script.sh session recorded in
# mother_runs/<time>/runs.txt ("fifo <dir>", "mm0 <dir>", "mm1 <dir>"); COMPARE_RUNS=<runs.txt>
# picks another session. Without any session, the newest run folders matching the names below.
def windows(d):
    try:
        return json.load(open(os.path.join(d, "replay_settings.json")))["windows"]
    except (OSError, KeyError, ValueError):
        return None

sessions = sorted(glob.glob(f"{TIDAL}/mother_runs/*/runs.txt"))
RUNS_TXT = os.environ.get("COMPARE_RUNS") or (sessions[-1] if sessions else None)
picked = {}
if RUNS_TXT and os.path.exists(RUNS_TXT):
    for line in open(RUNS_TXT):
        parts = line.split()
        if len(parts) == 2:
            picked[parts[0]] = parts[1]
    print("runs from", RUNS_TXT)
def settings(d):
    try:
        return json.load(open(os.path.join(d, "replay_settings.json")))
    except (OSError, ValueError, TypeError):
        return {}

def schedule_of(d):
    return os.path.basename(os.path.normpath(settings(d).get("schedule", ""))) or None

def base_schedule(name):
    # A static_hook schedule (make_static_hook_schedule.py: <base>_static_hook, or a variant
    # such as <base>_static_hook_50pct) has the same jobs as its base.
    return name.split("_static_hook")[0] if name and "_static_hook" in name else name

def newest(dirs):
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "replay_settings.json"))]
    return max(dirs, key=lambda d: os.path.getmtime(os.path.join(d, "replay_settings.json"))) if dirs else None

# The original FIFO runs (stock PyTorch, other user's env): a reference only, never the baseline.
ORIGINAL_FIFO = {f"{TIDAL}/fifo-slurm/runs/{DEFAULT_SCHEDULE}_20261126_161438",   # 10 windows
                 f"{TIDAL}/fifo-slurm/runs/{DEFAULT_SCHEDULE}_20261126_185952"}   # 50 windows
# The workload and window count come from the runs themselves (replay_settings.json), so
# any schedule in the generate_workload.py format works: from the session's runs, or else
# from the newest mm run. Runs a session does not list are filled in only with runs of the
# same schedule and window count.
anchor = (picked.get("fifo") or picked.get("mm0") or picked.get("mm1") or picked.get("fifo_static_hook")
          or newest(glob.glob(f"{TIDAL}/tidal-mm/runs/*_mm[01]_memory_*")))
SCHEDULE = base_schedule(schedule_of(anchor)) if anchor else DEFAULT_SCHEDULE
W = windows(anchor) if anchor else None
def same_workload(pattern):
    return [d for d in glob.glob(pattern) if schedule_of(d) == SCHEDULE and windows(d) == W]
MM0_RUN = picked.get("mm0") or newest(same_workload(f"{TIDAL}/tidal-mm/runs/*_mm0_memory_*"))
MM1_RUN = picked.get("mm1") or newest(same_workload(f"{TIDAL}/tidal-mm/runs/*_mm1_memory_*"))
# FIFO baseline: the session's own FIFO run, else the newest FIFO run of the same schedule
# and window count (not an original stock-PyTorch run).
FIFO_RUN = picked.get("fifo") or newest(
    [d for d in same_workload(f"{TIDAL}/fifo-slurm/runs/*") if d not in ORIGINAL_FIFO])
# FIFO with static_hook: every job trains its models/*_hooked.py copy, on the schedule's
# static_hook version (same jobs, the shards the hooked copies need).
FIFO_SH_RUN = picked.get("fifo_static_hook") or newest(
    [d for d in glob.glob(f"{TIDAL}/fifo-slurm/runs/*_static_hook*")
     if "_static_hook" in (schedule_of(d) or "") and base_schedule(schedule_of(d)) == SCHEDULE and windows(d) == W])
# Reference: the original FIFO run with the same schedule and number of windows, if any.
FIFO_ORIG = next((d for d in sorted(ORIGINAL_FIFO) if schedule_of(d) == SCHEDULE and windows(d) == W), None)
MM_NOADMIT = f"{TIDAL}/tidal-mm/runs/{DEFAULT_SCHEDULE}_mm1_20261127_122656"   # first attempt: no admission
if not (schedule_of(MM_NOADMIT) == SCHEDULE and windows(MM_NOADMIT) == W):
    MM_NOADMIT = None
print(f"schedule {SCHEDULE}, {W} windows")

RUNS = {"FIFO": FIFO_RUN, "FIFO static_hook": FIFO_SH_RUN, "mm -m 0": MM0_RUN, "mm -m 1": MM1_RUN,
        "FIFO (orig, stock torch)": FIFO_ORIG, "mm no admission (failed)": MM_NOADMIT}
RUNS = {k: v for k, v in RUNS.items() if v and os.path.exists(os.path.join(v, "jobs.csv"))}
COLORS = {"FIFO": "#f47230", "FIFO static_hook": "#c2185b", "mm -m 0": "#257de0", "mm -m 1": "#2bb673",
          "FIFO (orig, stock torch)": "#b0b0b0", "mm no admission (failed)": "#9b59b6"}
MAIN = [k for k in ("FIFO", "FIFO static_hook", "mm -m 0", "mm -m 1") if k in RUNS]   # the runs compared
MMS = [k for k in MAIN if k != "FIFO"]   # each compared with FIFO
OTHER = [k for k in RUNS if k not in MAIN]
for k, v in RUNS.items():
    print(f"{k:26s} {windows(v)} windows  {v}")
if len({windows(v) for k, v in RUNS.items() if k in MAIN}) > 1:
    print("WARNING: the compared runs replay different numbers of windows")
if len({base_schedule(schedule_of(v)) for k, v in RUNS.items() if k in MAIN}) > 1:
    print("WARNING: the compared runs replay different schedules")
if "FIFO" not in RUNS:
    print(f"WARNING: no FIFO run of {SCHEDULE} with {W} windows; mother_script.sh runs one as its first step")
""")

code("""
def load(run_dir):
    s = json.load(open(os.path.join(run_dir, "replay_settings.json")))
    j = pd.read_csv(os.path.join(run_dir, "jobs.csv"))
    for c in ("submit", "start", "end"):
        j[c] = (pd.to_datetime(j[c], errors="coerce") - pd.Timestamp("1970-01-01")).dt.total_seconds()
    t0 = j["submit"].min()
    sp = s.get("speedup", 1.0)
    j["arrival"] = t0 + j["planned_submit_s"] / sp
    j["jct_s"] = j["end"] - j["arrival"]
    j["wait_s"] = j["start"] - j["arrival"]
    j["run_s"] = j["end"] - j["start"]
    j["slowdown"] = j["run_s"] / j["expected_runtime_s"]
    for c in ("arrival", "submit", "start", "end"):
        j[c + "_min"] = (j[c] - t0) / 60
    q = pd.read_csv(os.path.join(run_dir, "queue_log.csv"))
    g = pd.read_csv(os.path.join(run_dir, "gpu_mem_log.csv"))
    return {"settings": s, "jobs": j, "queue": q, "gpu": g, "t0": t0, "dir": run_dir}

R = {k: load(v) for k, v in RUNS.items()}
for k, r in R.items():
    print(f"{k:26s} jobs {len(r['jobs'])}  states {r['jobs']['state'].value_counts().to_dict()}  "
          f"windows {r['settings']['windows']}")
""")

md("## Same workload?\nThe two runs must contain the same jobs (`workload_job_id`, type, window).")
code("""
ref = R[MAIN[0]]["jobs"].set_index("workload_job_id")[["job_type", "window_index"]].sort_index()
for k in MAIN[1:]:
    b = R[k]["jobs"].set_index("workload_job_id")[["job_type", "window_index"]].sort_index()
    same = ref.equals(b)
    print(f"{MAIN[0]} vs {k}: same jobs, types and windows: {same} ({len(ref)} vs {len(b)} jobs)")
    if not same:
        print("  only in", MAIN[0], sorted(set(ref.index) - set(b.index))[:20])
        print("  only in", k, sorted(set(b.index) - set(ref.index))[:20])
""")

md("## Summary")
code("""
def stats(x):
    x = x.dropna()
    return f"{x.mean():7.0f} / {x.median():7.0f} / {x.quantile(.95):7.0f} / {x.max():7.0f}" if len(x) else ""

rows = []
for k, r in R.items():
    j = r["jobs"]; ok = j[j["state"] == "COMPLETED"]
    rows.append({
        "run": k, "jobs": len(j), "completed": len(ok), "not completed": len(j) - len(ok),
        "makespan (min)": round((j["end"].max() - r["t0"]) / 60, 1),
        "JCT s (mean/med/p95/max)": stats(ok["jct_s"]),
        "queue wait s": stats(ok["wait_s"]),
        "run time s": stats(ok["run_s"]),
        "slowdown (median)": round(ok["slowdown"].median(), 2),
        "peak jobs running": int(r["queue"]["running"].max()) if "running" in r["queue"] else None,
    })
summary = pd.DataFrame(rows).set_index("run")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
summary
""")

code("""
if "FIFO" in R:
    f = R["FIFO"]["jobs"]
    mkf = (f["end"].max() - R["FIFO"]["t0"]) / 60
    for k in MMS:
        m = R[k]["jobs"]
        mk = (m["end"].max() - R[k]["t0"]) / 60
        print(f"== {k} vs FIFO\\n  makespan: FIFO {mkf:.1f} min, {k} {mk:.1f} min ({mk / mkf:.2f}x)")
        for c, name in (("jct_s", "JCT"), ("wait_s", "queue wait"), ("run_s", "run time")):
            print(f"  {name:10s} median FIFO {f[c].median():6.0f}s, {k} {m[c].median():6.0f}s | "
                  f"mean {f[c].mean():6.0f}s vs {m[c].mean():6.0f}s ({m[c].mean() / f[c].mean():.2f}x)")
""")

md("## Job completion time\nCDF of JCT (arrival to end) over all completed jobs.")
code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for k, r in R.items():
    ok = r["jobs"][r["jobs"]["state"] == "COMPLETED"]
    for ax, c, lab in zip(axes, ("jct_s", "wait_s", "run_s"), ("JCT (min)", "queue wait (min)", "run time (min)")):
        x = np.sort(ok[c].dropna() / 60)
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=COLORS[k], lw=2, label=k)
        ax.set_xlabel(lab); ax.set_ylabel("fraction of jobs"); ax.grid(alpha=.3)
axes[0].legend(frameon=False)
plt.tight_layout()
""")

md("## Per-job comparison\nThe same job (`workload_job_id`) under FIFO and under each mm run. Ratio > 1 means mm was slower.")
code("""
for k in (MMS if "FIFO" in R else []):
    pair = R["FIFO"]["jobs"][["workload_job_id", "job_type", "window_index", "jct_s", "wait_s", "run_s"]].merge(
        R[k]["jobs"][["workload_job_id", "jct_s", "run_s", "state"]], on="workload_job_id", suffixes=("", "_mm"))
    pair["jct_ratio"] = pair["jct_s_mm"] / pair["jct_s"]
    r = pair["jct_ratio"].dropna(); r = r[r > 0]
    print(f"{k}: jobs faster than FIFO {(r < 1).sum()} / {len(r)} | JCT ratio {k}/FIFO: median {r.median():.2f}, "
          f"geo-mean {np.exp(np.log(r).mean()):.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axes[0]
    lim = np.nanmax(pair[["jct_s", "jct_s_mm"]].values) / 60 * 1.05
    sc = ax.scatter(pair["jct_s"] / 60, pair["jct_s_mm"] / 60, c=pair["window_index"], cmap="viridis", s=14)
    ax.plot([0, lim], [0, lim], color="grey", ls="--", lw=1)
    ax.set_xlabel("FIFO JCT (min)"); ax.set_ylabel(f"{k} JCT (min)"); ax.grid(alpha=.3)
    plt.colorbar(sc, ax=ax, label="arrival window")
    ax = axes[1]
    ax.plot(pair["window_index"], pair["jct_ratio"], "o", ms=3, color=COLORS[k], alpha=.6)
    med = pair.groupby("window_index")["jct_ratio"].median()
    ax.plot(med.index, med.values, color="black", lw=1.5, label="median per window")
    ax.axhline(1, color="grey", ls="--", lw=1)
    ax.set_yscale("log"); ax.set_xlabel("arrival window"); ax.set_ylabel(f"JCT {k} / FIFO"); ax.grid(alpha=.3)
    ax.legend(frameon=False); fig.suptitle(k)
    plt.tight_layout()
""")

md("## By job type")
code("""
by = []
for k in MAIN:
    ok = R[k]["jobs"][R[k]["jobs"]["state"] == "COMPLETED"]
    g = ok.groupby("job_type").agg(n=("jct_s", "size"), jct_med=("jct_s", "median"),
                                   run_med=("run_s", "median"), slowdown_med=("slowdown", "median"))
    g.columns = pd.MultiIndex.from_product([[k], g.columns])
    by.append(g)
bytype = pd.concat(by, axis=1).round(1)
for k in (MMS if "FIFO" in R else []):
    bytype[(f"{k} / FIFO", "jct_med")] = (bytype[(k, "jct_med")] / bytype[("FIFO", "jct_med")]).round(2)
bytype
""")

code("""
if MAIN:
    t = bytype.index
    x = np.arange(len(t)); w = .8 / len(MAIN)
    fig, ax = plt.subplots(figsize=(13, 4))
    for i, k in enumerate(MAIN):
        ax.bar(x + (i - (len(MAIN) - 1) / 2) * w, bytype[(k, "jct_med")] / 60, w, color=COLORS[k], label=k)
    ax.set_xticks(x, t, rotation=30, ha="right"); ax.set_ylabel("median JCT (min)")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
""")

md("## Concurrency over time\nJobs holding a GPU (start to end) per GPU, and (dotted) jobs waiting in the queue.")
code("""
def running_series(j, n_gpu=4):
    j = j.dropna(subset=["start_min", "end_min"])
    ts = np.sort(np.unique(np.concatenate([j["start_min"], j["end_min"]])))
    per = {g: [((j["gpu"] == g) & (j["start_min"] <= t) & (j["end_min"] > t)).sum() for t in ts] for g in range(n_gpu)}
    return ts, per

fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)
for k in MAIN:
    ts, per = running_series(R[k]["jobs"])
    for g in range(4):
        axes[g].step(ts, per[g], where="post", color=COLORS[k], lw=1.5, label=k)
        axes[g].set_ylabel(f"GPU {g} jobs")
    axes[4].step(ts, np.sum([per[g] for g in range(4)], axis=0), where="post", color=COLORS[k], lw=1.5, label=k)
for k in MAIN:   # waiting in the queue
    q = R[k]["queue"]
    axes[4].plot(q["elapsed_s"] / 60, q["pending"], color=COLORS[k], ls=":", lw=1.5, label=f"{k} pending")
axes[4].set_ylabel("all GPUs"); axes[4].set_xlabel("minutes since first arrival")
for ax in axes: ax.grid(alpha=.3)
axes[0].legend(frameon=False, ncol=3); axes[4].legend(frameon=False, ncol=3)
plt.tight_layout()
""")

md("## Throughput\nCompleted jobs over time.")
code("""
fig, ax = plt.subplots(figsize=(11, 4))
for k, r in R.items():
    e = np.sort(r["jobs"].loc[r["jobs"]["state"] == "COMPLETED", "end_min"].dropna())
    ax.step(e, np.arange(1, len(e) + 1), where="post", color=COLORS[k], lw=2, label=k)
a = np.sort(R[MAIN[0]]["jobs"]["arrival_min"])
ax.step(a, np.arange(1, len(a) + 1), where="post", color="black", lw=1, ls="--", label="arrivals")
ax.set_xlabel("minutes since first arrival"); ax.set_ylabel("jobs"); ax.legend(frameon=False); ax.grid(alpha=.3)
plt.tight_layout()
""")

md("## GPU memory used (nvidia-smi)")
code("""
fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
for k in MAIN:
    g = R[k]["gpu"]
    for i in range(4):
        axes[i].plot(g["elapsed_s"] / 60, g[f"gpu{i}_used_mb"] / 1024, color=COLORS[k], lw=1.2, label=k)
        axes[i].set_ylabel(f"GPU {i} GB")
for i in range(4):
    axes[i].axhline(R[MAIN[0]]["gpu"][f"gpu{i}_total_mb"].iloc[0] / 1024, color="grey", ls="--", lw=1)
    axes[i].grid(alpha=.3)
axes[0].legend(frameon=False); axes[-1].set_xlabel("minutes since first arrival")
plt.tight_layout()
peak = pd.DataFrame({k: {f"gpu{i}": R[k]["gpu"][f"gpu{i}_used_mb"].max() for i in range(4)} for k in MAIN})
peak
""")

md("""
## mm internals
Per job, from its runtime iteration log (`iter/*.csv`):
- `limit_mib`: the memory limit the orchestrator gave the job (min–max over the run).
- `offload_gib` / `fetch_gib`: activation bytes copied GPU→CPU and CPU→GPU.
- `over_iters`: iterations whose peak reserved memory exceeded the limit.
- `gate_wait_s`: time from launch to the first training iteration (startup plus the orchestrator's start gate).
""")
code("""
for k in [k for k in MMS if k.startswith("mm")]:
    m = R[k]["jobs"].copy()
    print(f"== {k}")
    m["limit_min_mib"] = pd.to_numeric(m["limit_mib"].astype(str).str.split("-").str[0], errors="coerce")
    g = m.groupby("job_type").agg(n=("name", "size"), gate_wait_med=("gate_wait_s", "median"),
                                  limit_min_mib_med=("limit_min_mib", "median"),
                                  peak_reserved_mib_med=("peak_reserved_mib", "median"),
                                  offload_gib_sum=("offload_gib", "sum"), fetch_gib_sum=("fetch_gib", "sum"),
                                  over_iters_sum=("over_iters", "sum"))
    print(f"total offloaded {m['offload_gib'].sum():.0f} GiB, fetched {m['fetch_gib'].sum():.0f} GiB; "
          f"jobs that offloaded: {(m['offload_gib'] > 0).sum()} / {len(m)}; "
          f"not completed: {(m['state'] != 'COMPLETED').sum()} {m.loc[m['state'] != 'COMPLETED', 'state'].value_counts().to_dict()}")
    display(g.round(1))
""")
code("""
if [k for k in MMS if k.startswith("mm")]:
    fig, ax = plt.subplots(figsize=(11, 4))
    for k in [k for k in MMS if k.startswith("mm")]:
        ok = R[k]["jobs"][R[k]["jobs"]["state"] == "COMPLETED"]
        ax.scatter(ok["offload_gib"], ok["slowdown"], color=COLORS[k], s=14, alpha=.6, label=k)
    ax.set_xlabel("activations offloaded (GiB)"); ax.set_ylabel("slowdown (run / solo profile)"); ax.grid(alpha=.3)
    ax.legend(frameon=False)
    plt.tight_layout()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(nb, open(OUT, "w"), indent=1)
print("wrote", OUT)
