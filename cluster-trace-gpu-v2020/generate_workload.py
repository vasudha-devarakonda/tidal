import argparse
import glob
import json
import math
import os
import tarfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TIDAL = os.path.dirname(HERE)
PROFILES = os.path.join(TIDAL, "fifo-slurm", "workloads", "profiles")
DEFAULT_OUT = os.path.join(TIDAL, "fifo-slurm", "workloads", "schedules")
MODELS = ["resnet152", "inceptionv4", "googlenet", "patchdropout", "stochasticdepth101"]
BATCHES = [32, 64]
DAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
WEEK0 = pd.Timestamp("1970-01-25 00:00", tz="Asia/Shanghai").timestamp()   # same Sunday as Figure 3


def read_table(name, cols):
    names = open(os.path.join(HERE, "data", f"{name}.header")).read().strip().split(",")
    with tarfile.open(os.path.join(HERE, "data", f"{name}.tar.gz"), "r:gz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith(".csv"))
        return pd.read_csv(tar.extractfile(member), header=None, names=names, usecols=cols)


def task_start_times():
    """Task start times, same filtering as jobs_per_window.py -count tasks."""
    jobs = read_table("pai_job_table", ["job_name"])
    tasks = read_table("pai_task_table", ["job_name", "start_time"])
    tasks = tasks[tasks.job_name.isin(jobs.job_name)]
    return tasks.start_time.replace(0, np.nan).dropna().to_numpy()


def load_profiles():
    """(model, batch) -> profile row, newest profile CSV per batch size."""
    prof = {}
    for b in BATCHES:
        files = sorted(glob.glob(os.path.join(PROFILES, f"profile_*_b{b}_*.csv")))
        if not files:
            raise SystemExit(f"no profile CSV for batch {b} in {PROFILES}")
        df = pd.read_csv(files[-1])
        for _, r in df.iterrows():
            prof[(r.model, b)] = r
    missing = [(m, b) for m in MODELS for b in BATCHES if (m, b) not in prof]
    if missing:
        raise SystemExit(f"profiles missing for: {missing}")
    return prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-window", type=float, default=300)   # 5-min windows
    ap.add_argument("-divide", type=float, default=10)
    ap.add_argument("-day", type=int, default=1, choices=range(1, 8), help="1 = Sun ... 7 = Sat")
    ap.add_argument("-days", type=int, default=1)
    ap.add_argument("-seed", type=int, default=0)
    ap.add_argument("-epochs", type=int, default=2)
    ap.add_argument("-iters", type=int, default=500)
    ap.add_argument("-out-dir", default=DEFAULT_OUT)
    a = ap.parse_args()
    W = a.window
    rng = np.random.default_rng(a.seed)

    prof = load_profiles()
    job_types = [(m, b) for m in MODELS for b in BATCHES]            # the 10 job types

    start = task_start_times()
    t_begin = WEEK0 + (a.day - 1) * 86400
    n_win = int(round(a.days * 86400 / W))
    idx = np.floor((start - t_begin) / W).astype(np.int64)
    keep = (idx >= 0) & (idx < n_win)
    counts = np.bincount(idx[keep], minlength=n_win)
    n_jobs = np.rint(counts / a.divide).astype(int)

    tag = (f"tasks_window{W:g}s_div{a.divide:g}_day{a.day}-{DAY_NAMES[a.day - 1]}"
           f"_{a.days}days_seed{a.seed}")
    out = os.path.join(a.out_dir, tag)
    os.makedirs(out, exist_ok=True)

    rows, job_id = [], 0
    for k in range(n_win):
        n = int(n_jobs[k])
        picks = rng.integers(0, len(job_types), size=n)     # all jobs start together at window_start_s

        jobs = []
        for p in picks:
            m, b = job_types[p]
            r = prof[(m, b)]
            # expected runtime scales the profiled time to this job's iterations
            exp_rt = float(r.time_per_iter_s) * a.epochs * a.iters
            job = {
                "job_id": job_id,
                "job_type": f"{m}_{b}",                                  # model_batchsize
                "name": f"{m}_{b}_j{job_id}",
                "model": m,
                "batch_size": b,
                "shards": math.ceil(float(r.peak_mem_torch_gb) + 1),       # torch peak + 1 GB CUDA overhead
                "peak_mem_gb": float(r.peak_mem_torch_gb),
                "epochs": a.epochs,
                "iters_per_epoch": a.iters,
                "expected_runtime_s": round(exp_rt, 1),
                "command": f"python train.py -net {m} -b {b} -e {a.epochs} -iter-limit {a.iters} -no-eval",
            }
            jobs.append(job)
            rows.append({"window_index": k, **{x: job[x] for x in job if x != "command"}})
            job_id += 1

        block = {
            "window_index": k,
            "window_size_s": W,
            "window_start_s": k * W,                                   # from the start of the workload
            "trace_window_start_s": t_begin + k * W,                   # raw trace seconds
            "day": a.day + int(k * W // 86400),
            "trace_tasks": int(counts[k]),
            "num_jobs": n,
            "jobs": jobs,
        }
        with open(os.path.join(out, f"window_{k:03d}.json"), "w") as f:
            json.dump(block, f, indent=2)

    pd.DataFrame(rows).to_csv(os.path.join(out, "jobs.csv"), index=False)

    mix = pd.DataFrame(rows).groupby(["model", "batch_size"]).size() if rows else pd.Series(dtype=int)
    summary = {
        "settings": vars(a),
        "job_types": [f"{m}_{b}" for m, b in job_types],
        "num_windows": n_win,
        "total_trace_tasks": int(counts.sum()),
        "total_jobs": int(n_jobs.sum()),
        "jobs_per_window": {"min": int(n_jobs.min()), "mean": round(float(n_jobs.mean()), 2),
                            "max": int(n_jobs.max())},
        "job_type_counts": {f"{m}_{b}": int(v) for (m, b), v in mix.items()},
        "total_expected_gpu_seconds": round(sum(r["expected_runtime_s"] for r in rows), 1),
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---- figure: jobs per window for these windows (Figure 3 style) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 16, "lines.linewidth": 2.5})
    plt.figure(figsize=(12, 3), dpi=120)
    plt.plot(np.arange(n_win), n_jobs, color="tomato")
    wl = f"{W / 60:g}-min" if W % 60 == 0 else f"{W:g}s"
    plt.xlabel(f"{wl} windows from the start of {DAY_NAMES[a.day - 1]}")
    plt.ylabel(f"Jobs (tasks ÷ {a.divide:g})")
    plt.grid(alpha=0.8, linestyle="-.")
    plt.xlim(0, n_win)
    plt.ylim(0, )
    per_day = 86400 / W
    ax = plt.gca()
    for d in range(a.days):
        if d:
            ax.axvline(d * per_day, color="grey", lw=1, ls="--", alpha=0.7)
        ax.text((d + 0.5) * per_day, 1.02, f"Day {a.day + d} ({DAY_NAMES[(a.day - 1 + d) % 7]})",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=13)
    plt.savefig(os.path.join(out, "jobs_per_window.png"), bbox_inches="tight")

    print(f"windows: {n_win} x {W:g}s | jobs: {summary['total_jobs']:,} "
          f"(per window min {summary['jobs_per_window']['min']}, "
          f"mean {summary['jobs_per_window']['mean']}, max {summary['jobs_per_window']['max']})")
    print("job types:", summary["job_type_counts"])
    print(f"total expected GPU time: {summary['total_expected_gpu_seconds'] / 3600:.1f} h "
          f"(if each job ran alone on a GPU)")
    print(f"saved {n_win} window JSONs + jobs.csv + summary.json + jobs_per_window.png in\n  {out}")


if __name__ == "__main__":
    main()
