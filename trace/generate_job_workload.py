"""
Generate a synthetic JOB workload (new + continuing jobs per 10-minute window)
whose arrival pattern and job durations come from the real trace.

Definitions (all at 10-minute window granularity):
  * A container is "active" in a window if it has a Generative Requests QPS
    sample in that window (same rule as categorize_containers_memory.py).
  * A JOB (session) is a run of CONSECUTIVE active windows for one container.
    A container that goes quiet for a full window and comes back starts a new
    job. So a gap of up to 10 minutes keeps the job alive.
  * Active jobs in window w = NEW jobs starting in w + CONTINUING jobs that
    started earlier and haven't ended.  (Little's law: active = arrivals x
    duration -- this holds exactly on the real trace.)

Synthesis:
  1. Extract every real job: start window, duration (windows), memory category
     (container's GPU-memory tertile), its real RPS and latency profile.
  2. For each window w, the number of NEW synthetic jobs is
     round(real_new_jobs(w) * --arrival-scale)  (stochastic rounding).
     Each new job copies (category, duration, rps, latency) from a real job
     that started in that same window -- so the arrival burstiness, the
     per-window Low/Medium/High mix and the duration distribution all stay
     real. Duration is multiplied by --duration-scale (min 1 window).
     With both scales = 1 the output replays the real trace exactly.
  3. Each job is mapped to one of the static models in its memory category
     (models_static.json, tertile split by static_memory_gb -- same as
     generate_model_workload.py), round-robin within the category.
  4. Every job is its own service instance: a unique service_name
     (<model>_j<job_id>) and an rpc/frontend port pair held for the job's
     whole lifetime and returned to the pool when it ends.

To increase active jobs: raise --arrival-scale (more jobs start, same bursts)
and/or --duration-scale (jobs stay longer). Active jobs scale by roughly
arrival_scale x duration_scale.

Outputs (in --out-dir):
  block_NNN.json   one per 10-min window: {"window_index", "window_start_s",
                   "models": [... one entry per ACTIVE job ...]}
                   (same per-entry fields as generate_model_workload.py, plus
                   job_id and status = "new" | "continuing")
  jobs.csv         one row per synthetic job (start, end, duration, model, memory)
  windows.csv      per window: real vs synthetic active/new/continuing counts
                   and total static memory of active jobs
  active_jobs.png  real vs synthetic active jobs over time
"""

import argparse
import json
import os
import sys

# This script lives in octo/; the trace CSVs and helper modules live one level up.
OCTO_DIR = os.path.dirname(os.path.abspath(__file__))
TRACE_DIR = os.path.dirname(OCTO_DIR)
sys.path.insert(0, TRACE_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from categorize_containers_memory import CATEGORIES, build_dataset
from generate_model_workload import LATENCY_SCALE_FACTOR, RPS_SCALE_FACTOR, load_models

WINDOW_SECONDS = 600


def extract_real_jobs(active_containers, window_seconds):
    """Split each container's active windows into runs of consecutive windows."""
    df = active_containers.copy()
    df["w"] = (df["time_window"] // window_seconds).astype(int)
    jobs = []
    for container_ip, g in df.sort_values("w").groupby("container_ip"):
        windows = g["w"].to_numpy()
        breaks = np.where(np.diff(windows) > 1)[0]
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, len(windows) - 1]
        for s, e in zip(starts, ends):
            run = g.iloc[s:e + 1]
            jobs.append({
                "container_ip": container_ip,
                "category": str(run["category"].iloc[0]),
                "start_w": int(windows[s]),
                "duration_w": int(windows[e] - windows[s] + 1),
                "rps_scaled": float(run["rps_scaled"].mean()),
                "latency_mean": float(run["latency_mean"].iloc[0]),
            })
    return pd.DataFrame(jobs)


def count_active(starts, durations, horizon):
    """Per window: (active, new, continuing) given job starts and durations."""
    new = np.bincount(starts, minlength=horizon)[:horizon]
    delta = np.zeros(horizon + 1)
    np.add.at(delta, starts, 1)
    np.add.at(delta, np.minimum(starts + durations, horizon), -1)
    active = np.cumsum(delta)[:horizon].astype(int)
    return active, new, active - new


def stochastic_round(x, rng):
    base = int(np.floor(x))
    return base + int(rng.random() < (x - base))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-file", default=os.path.join(OCTO_DIR, "models_octo.json"))
    parser.add_argument("--out-dir", default=os.path.join(OCTO_DIR, "job_workloads"))
    parser.add_argument("--arrival-scale", type=float, default=1.0,
                        help="multiply the number of new jobs per window (default 1 = real)")
    parser.add_argument("--duration-scale", type=float, default=1.0,
                        help="multiply each job's duration (default 1 = real)")
    parser.add_argument("--port-gap", type=int, default=1000,
                        help="frontend_port = rpc_port + port_gap")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out_dir = os.path.abspath(args.out_dir)
    args.models_file = os.path.abspath(args.models_file)
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- real jobs from the trace -------------------------------------
    # build_dataset() opens the trace CSVs by relative name, so load from TRACE_DIR.
    cwd = os.getcwd()
    os.chdir(TRACE_DIR)
    try:
        _, _, _, active_containers = build_dataset(WINDOW_SECONDS)
    finally:
        os.chdir(cwd)
    real = extract_real_jobs(active_containers, WINDOW_SECONDS)
    horizon = int((active_containers["time_window"].max() // WINDOW_SECONDS) + 1)
    real_active, real_new, real_cont = count_active(
        real["start_w"].to_numpy(), real["duration_w"].to_numpy(), horizon)

    print(f"Real trace: {len(real)} jobs over {horizon} windows "
          f"({horizon * WINDOW_SECONDS / 3600:.1f} h)")
    print(f"  job duration (min): median={real['duration_w'].median() * 10:.0f} "
          f"mean={real['duration_w'].mean() * 10:.0f} max={real['duration_w'].max() * 10}")
    print(f"  active jobs/window: mean={real_active.mean():.1f} max={real_active.max()}")

    # ---- models and their categories -----------------------------------
    models_df = load_models(args.models_file)
    members = {c: models_df[models_df["category"] == c].to_dict("records") for c in CATEGORIES}
    cursor = {c: 0 for c in CATEGORIES}
    base_rpc = int(models_df["rpc_port"].astype(int).max()) + 1

    # ---- synthesize new jobs per window --------------------------------
    jobs = []
    for w in range(horizon):
        pool = real[real["start_w"] == w]
        if pool.empty:
            continue
        n = stochastic_round(len(pool) * args.arrival_scale, rng)
        if n == 0:
            continue
        if n == len(pool):
            picks = pool  # exact replay of this window's arrivals
        else:
            picks = pool.iloc[rng.choice(len(pool), size=n, replace=n > len(pool))]
        for _, src in picks.iterrows():
            cat = src["category"]
            # A category with no models falls back to the nearest one that has some.
            if not members[cat]:
                cat = next(c for c in CATEGORIES if members[c])
            model = members[cat][cursor[cat] % len(members[cat])]
            cursor[cat] += 1
            duration = max(1, int(round(src["duration_w"] * args.duration_scale)))
            jobs.append({
                "job_id": len(jobs),
                "model": model["name"],
                "category": cat,
                "start_w": w,
                "duration_w": duration,
                "end_w": min(w + duration, horizon) - 1,
                "memory_gb": float(model["static_memory_gb"]),
                "model_download": model["model_download"] if pd.notna(model["model_download"]) else None,
                "arrival_rate": round(src["rps_scaled"] * RPS_SCALE_FACTOR),
                "slo_latency_ms": None if pd.isna(src["latency_mean"])
                                  else round(src["latency_mean"] * LATENCY_SCALE_FACTOR),
                "source_container": src["container_ip"],
            })
    jobs_df = pd.DataFrame(jobs)

    # ---- per-window block files, with port pool -------------------------
    free_ports = []          # min-heap-ish: reuse lowest freed port first
    next_port = base_rpc
    port_of = {}
    by_start = jobs_df.groupby("start_w")
    by_end = jobs_df.groupby("end_w")
    active_ids = []
    rows = []
    for w in range(horizon):
        new_ids = by_start.get_group(w)["job_id"].tolist() if w in by_start.groups else []
        for jid in new_ids:
            if free_ports:
                free_ports.sort()
                port_of[jid] = free_ports.pop(0)
            else:
                port_of[jid] = next_port
                next_port += 1
        active_ids.extend(new_ids)
        new_set = set(new_ids)

        entries = []
        for jid in active_ids:
            j = jobs[jid]
            entries.append({
                "name": j["model"],
                "service_name": f"{j['model']}_j{jid}",
                "category": j["category"],
                "slo_latency_ms": j["slo_latency_ms"],
                "arrival_rate": j["arrival_rate"],
                "model_download": j["model_download"],
                "rpc_port": port_of[jid],
                "frontend_port": str(port_of[jid] + args.port_gap),
                "job_id": jid,
                "status": "new" if jid in new_set else "continuing",
            })
        with open(os.path.join(args.out_dir, f"block_{w:03d}.json"), "w") as f:
            json.dump({"window_index": w, "window_start_s": w * WINDOW_SECONDS,
                       "models": entries}, f, indent=2)

        rows.append({
            "window_index": w,
            "real_active": int(real_active[w]), "real_new": int(real_new[w]),
            "real_continuing": int(real_cont[w]),
            "synth_active": len(entries), "synth_new": len(new_ids),
            "synth_continuing": len(entries) - len(new_ids),
            "synth_memory_gb": round(sum(jobs[j]["memory_gb"] for j in active_ids), 4),
            **{f"synth_{c.lower()}": sum(1 for j in active_ids if jobs[j]["category"] == c)
               for c in CATEGORIES},
        })

        # Jobs whose last window is w end now; release their ports.
        ending = set(by_end.get_group(w)["job_id"]) if w in by_end.groups else set()
        for jid in ending:
            free_ports.append(port_of[jid])
        active_ids = [j for j in active_ids if j not in ending]

    windows_df = pd.DataFrame(rows)
    jobs_df["duration_min"] = jobs_df["duration_w"] * WINDOW_SECONDS // 60
    jobs_df.to_csv(os.path.join(args.out_dir, "jobs.csv"), index=False)
    windows_df.to_csv(os.path.join(args.out_dir, "windows.csv"), index=False)

    # ---- plot -----------------------------------------------------------
    hours = windows_df["window_index"] * WINDOW_SECONDS / 3600
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.stackplot(hours, windows_df["synth_continuing"], windows_df["synth_new"],
                 labels=["synthetic: continuing", "synthetic: new"],
                 colors=["#4C72B0", "#DD8452"], alpha=0.8, step="post")
    ax.step(hours, windows_df["real_active"], where="post", color="black",
            lw=1.2, label="real trace: active")
    ax.set_xlabel("Hours from trace start")
    ax.set_ylabel("Active jobs (10-min window)")
    ax.set_title(f"Active jobs: arrival_scale={args.arrival_scale}, "
                 f"duration_scale={args.duration_scale}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "active_jobs.png"), dpi=120)

    s = windows_df
    print(f"\nSynthetic (arrival x{args.arrival_scale}, duration x{args.duration_scale}): "
          f"{len(jobs_df)} jobs")
    print(f"  active jobs/window: mean={s['synth_active'].mean():.1f} "
          f"max={s['synth_active'].max()}  "
          f"(real mean={s['real_active'].mean():.1f} max={s['real_active'].max()})")
    print(f"  new/continuing share: {s['synth_new'].sum() / s['synth_active'].sum():.0%} / "
          f"{s['synth_continuing'].sum() / s['synth_active'].sum():.0%}")
    print(f"  static memory of active jobs (GB): mean={s['synth_memory_gb'].mean():.2f} "
          f"max={s['synth_memory_gb'].max():.2f}")
    print(f"  ports used: rpc {base_rpc}..{next_port - 1}, "
          f"frontend {base_rpc + args.port_gap}..{next_port - 1 + args.port_gap}")
    print(f"Wrote {horizon} block files + jobs.csv, windows.csv, active_jobs.png to {args.out_dir}/")


if __name__ == "__main__":
    main()
