#!/usr/bin/env python3
"""Make a static_hook version of a schedule: same jobs and arrivals, each job run
with its static_hook model copy (train.py -saved-tensor-hooks), its resources from
profile_static_hook.py.

For every job of every window_*.json, from the profile row of its job_type:
  peak_mem_gb         = the schedule's value x (hooked / unhooked torch peak)
  shards              = ceil(peak_mem_gb + 1 GB), generate_workload.py's rule
  expected_runtime_s  = the schedule's value x (hooked / unhooked time per iteration)
The schedule's values come from profiles taken with another PyTorch build (stock,
rockamte env) that differ a little from this build's, so only the measured ratios
are applied: the changes are the hooks' alone.
  saved_tensor_hooks  = true, offload_units = N: replay_workload.py passes
                        -saved-tensor-hooks -offload-units N to train.py
  command             gets the same flags
job_id, name, job_type, model, batch_size, epochs, iters_per_epoch and every window
field are unchanged, so runs of both schedules can be compared job by job.

    python make_static_hook_schedule.py SRC_SCHEDULE PROFILE_CSV [-o OUT]
default OUT: SRC_SCHEDULE + "_static_hook"
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
from datetime import datetime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("profile")
    ap.add_argument("-o", default=None)
    a = ap.parse_args()
    src = os.path.abspath(a.src.rstrip("/"))
    out = os.path.abspath(a.o or src + "_static_hook")
    prof = {r["job_type"]: r for r in csv.DictReader(open(a.profile)) if r["status"] == "ok"}

    files = sorted(glob.glob(os.path.join(src, "window_*.json")))
    types = {j["job_type"] for f in files for j in json.load(open(f))["jobs"]}
    missing = sorted(types - set(prof))
    if missing:
        raise SystemExit(f"{a.profile} has no profile for {missing}")
    os.makedirs(out, exist_ok=True)

    per_type = {}
    for t in sorted(types):
        p = prof[t]
        base = next(j for f in files for j in json.load(open(f))["jobs"] if j["job_type"] == t)
        mem_ratio = float(p["peak_mem_torch_gb_hooked"]) / float(p["peak_mem_torch_gb_orig"])
        peak = round(base["peak_mem_gb"] * mem_ratio, 4)
        per_type[t] = dict(
            offload_units=int(p["offload_units"].split("/")[0]), units_total=int(p["offload_units"].split("/")[1]),
            peak_mem_gb=peak, shards=math.ceil(peak + 1), mem_ratio=round(mem_ratio, 4),
            runtime_ratio=float(p["runtime_ratio"]),
            schedule_peak_mem_gb=base["peak_mem_gb"], schedule_shards=base["shards"])

    rows, total_rt, counts = [], 0.0, {}
    for f in files:
        w = json.load(open(f))
        for j in w["jobs"]:
            c = per_type[j["job_type"]]
            j["shards"] = c["shards"]
            j["peak_mem_gb"] = c["peak_mem_gb"]
            j["expected_runtime_s"] = round(j["expected_runtime_s"] * c["runtime_ratio"], 1)
            j["saved_tensor_hooks"] = True
            j["offload_units"] = c["offload_units"]
            if "-saved-tensor-hooks" not in j.get("command", ""):
                j["command"] = j.get("command", "") + f" -saved-tensor-hooks -offload-units {c['offload_units']}"
            rows.append({"window_index": w["window_index"], **{k: v for k, v in j.items() if k != "command"}})
            total_rt += j["expected_runtime_s"]
            counts[j["job_type"]] = counts.get(j["job_type"], 0) + 1
        json.dump(w, open(os.path.join(out, os.path.basename(f)), "w"), indent=2)

    with open(os.path.join(out, "jobs.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    summ = json.load(open(os.path.join(src, "summary.json")))
    summ["static_hook"] = dict(derived_from=src, profile=os.path.abspath(a.profile),
                               made=datetime.now().isoformat(timespec="seconds"), per_job_type=per_type)
    summ["total_expected_gpu_seconds"] = round(total_rt, 1)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    png = os.path.join(src, "jobs_per_window.png")
    if os.path.exists(png):
        shutil.copy(png, out)

    with open(os.path.join(out, "note.txt"), "w") as fh:
        fh.write(f"static_hook version of {os.path.basename(src)}: same {len(rows)} jobs and arrivals; each job runs\n"
                 f"its static_hook model copy (train.py -saved-tensor-hooks -offload-units N, models/*_hooked.py).\n"
                 f"Resources from {os.path.basename(a.profile)} (A16, custom PyTorch build, one job per GPU).\n\n")
        fh.write("job_type          units offloaded  peak GB (orig -> hooked)  shards (orig -> hooked)  runtime x\n")
        for t, c in per_type.items():
            fh.write(f"{t:17s} {c['offload_units']:>2}/{c['units_total']:<13} {c['schedule_peak_mem_gb']:5.2f} -> {c['peak_mem_gb']:5.2f}"
                     f"           {c['schedule_shards']:>2} -> {c['shards']:<2}                  {c['runtime_ratio']:.2f}\n")
    print(f"wrote {len(files)} windows, {len(rows)} jobs to {out}")
    for t, c in per_type.items():
        print(f"  {t:17s} units {c['offload_units']}/{c['units_total']}  peak {c['schedule_peak_mem_gb']:.2f} -> {c['peak_mem_gb']:.2f} GB"
              f" (x{c['mem_ratio']:.2f})  shards {c['schedule_shards']} -> {c['shards']}  runtime x{c['runtime_ratio']:.2f}")


if __name__ == "__main__":
    main()
