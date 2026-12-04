# python replay_workload.py -max-windows 50
#tasks_window300s_div10_day1-Sun_1days_seed0 - this is normalizing the trace by dividing teh numenr of jobs by 10 and randmly allocate all the workloads we have 5 + 5 to the numebr of jobs, we shoudl use the same schudle for all teh baselines 
#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = os.path.join(HERE, "workloads")
DEFAULT_PY = os.path.expanduser("~/miniconda3/envs/rockamte/bin/python")
DEFAULT_SCHEDULE = os.path.join(WORKLOADS, "schedules", "tasks_window300s_div10_day1-Sun_1days_seed0")


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def gpu_memory():
    out = sh(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
              "--format=csv,noheader,nounits"]).stdout
    gpus = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 5 and parts[0].isdigit():
            gpus[int(parts[0])] = (int(parts[1]), int(parts[2]), int(parts[3]), parts[4])
    return gpus


def ts(s):
    if not s or s in ("Unknown", "None", "N/A"):
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


class Tracker:
    FIELDS = ["slurm_id", "workload_job_id", "name", "job_type", "model", "batch_size",
              "shards", "window_index", "planned_submit_s", "submit", "start", "end",
              "wait_s", "run_s", "gpu", "state", "expected_runtime_s"]

    def __init__(self):
        self.jobs = {}

    def add(self, sid, job, window_index, planned):
        self.jobs[sid] = {"slurm_id": sid, "workload_job_id": job["job_id"], "name": job["name"],
                          "job_type": job["job_type"], "model": job["model"],
                          "batch_size": job["batch_size"], "shards": job["shards"],
                          "window_index": window_index, "planned_submit_s": planned,
                          "expected_runtime_s": job["expected_runtime_s"], "state": "SUBMITTED"}

    def poll(self):
        out = sh(["scontrol", "show", "job", "-o", "-d"]).stdout
        pending = running = shards_used = 0
        for line in out.splitlines():
            m = re.search(r"\bJobId=(\d+)", line)
            if not m or m.group(1) not in self.jobs:
                continue
            j = self.jobs[m.group(1)]
            f = dict(re.findall(r"(\w+)=(\S+)", line))
            j["state"] = f.get("JobState", j["state"])
            for key, slurm_key in (("submit", "SubmitTime"), ("start", "StartTime"), ("end", "EndTime")):
                if f.get(slurm_key) and f[slurm_key] != "Unknown":
                    j[key] = f[slurm_key]
            g = re.search(r"GRES=shard\S*?\(([^)]*)\)", line)
            if g:
                used = [i for i, c in enumerate(g.group(1).split(",")) if c.split("/")[0] not in ("0", "")]
                if used:
                    j["gpu"] = used[0]
            if j["state"] == "PENDING":
                pending += 1
            elif j["state"] in ("RUNNING", "COMPLETING"):
                running += 1
                shards_used += int(j["shards"])
        return pending, running, shards_used

    def active(self):
        return [s for s, j in self.jobs.items()
                if j["state"] in ("SUBMITTED", "PENDING", "RUNNING", "COMPLETING", "CONFIGURING")]

    def save(self, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            for j in self.jobs.values():
                s, st, en = ts(j.get("submit")), ts(j.get("start")), ts(j.get("end"))
                j["wait_s"] = round(st - s) if s and st else ""
                j["run_s"] = round(en - st) if st and en and j["state"] not in ("PENDING", "RUNNING") else ""
                w.writerow({k: j.get(k, "") for k in self.FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule", nargs="?", default=DEFAULT_SCHEDULE,
                    help="schedule folder with window_*.json (default: the div 10, 5-min Sunday workload)")
    ap.add_argument("-max-windows", type=int, default=10)
    ap.add_argument("-speedup", type=float, default=1.0)
    ap.add_argument("-poll", type=float, default=60)
    ap.add_argument("-mem", default="8G")
    ap.add_argument("-time", default="24:00:00", help="Slurm time limit per job")
    ap.add_argument("-python", default=DEFAULT_PY, help="python of the rockamte env")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.schedule, "window_*.json")))
    if not files:
        sys.exit(f"no window_*.json in {a.schedule}")
    windows = [json.load(open(f)) for f in files][:a.max_windows]
    n_jobs = sum(w["num_jobs"] for w in windows)

    name = os.path.basename(os.path.normpath(a.schedule))
    run_dir = os.path.join(HERE, "runs", f"{name}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(os.path.join(run_dir, "out"), exist_ok=True)
    jobs_csv, queue_csv = os.path.join(run_dir, "jobs.csv"), os.path.join(run_dir, "queue_log.csv")
    json.dump({"schedule": os.path.abspath(a.schedule), **vars(a), "windows": len(windows),
               "jobs": n_jobs}, open(os.path.join(run_dir, "replay_settings.json"), "w"), indent=2)

    span = windows[-1]["window_start_s"] / a.speedup
    print(f"schedule: {name}")
    print(f"windows: {len(windows)} | jobs: {n_jobs} | speedup {a.speedup:g}x | "
          f"last window submitted after {span / 60:.1f} min")
    print(f"run dir: {run_dir}\n")
    if sh(["squeue", "-h"]).stdout.strip():
        print("WARNING: other jobs are already in the queue - they will share the node.\n")

    tracker = Tracker()
    qf = open(queue_csv, "w", newline="")
    qw = csv.writer(qf)
    qw.writerow(["time", "elapsed_s", "pending", "running", "shards_in_use"])
    gpu_csv = os.path.join(run_dir, "gpu_mem_log.csv")
    gf = open(gpu_csv, "w", newline="")
    gw = csv.writer(gf)
    n_gpu = len(gpu_memory()) or 4
    gw.writerow(["time", "elapsed_s"]
                + [f"gpu{i}_{c}" for i in range(n_gpu)
                   for c in ("total_mb", "used_mb", "free_mb", "util_pct")])

    def poll_and_log():
        p, r, s = tracker.poll()
        now = time.time()
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        qw.writerow([stamp, round(now - t0, 1), p, r, s])
        qf.flush()
        g = gpu_memory()
        gw.writerow([stamp, round(now - t0, 1)]
                    + [g[i][k] if i in g else "" for i in range(n_gpu) for k in range(4)])
        gf.flush()
        return p, r, s

    t0 = time.time()
    try:
        for w in windows:
            due = t0 + w["window_start_s"] / a.speedup
            while time.time() < due:
                poll_and_log()
                time.sleep(min(a.poll, max(0, due - time.time())))

            for job in w["jobs"]:
                wrap = (f"cd {WORKLOADS} && {a.python} -u train.py -net {job['model']} "
                        f"-b {job['batch_size']} -e {job['epochs']} -iter-limit {job['iters_per_epoch']} "
                        f"-no-eval -filename {os.path.join(run_dir, 'train_rows.csv')}")
                if job.get("saved_tensor_hooks"):
                    # static_hook schedule (make_static_hook_schedule.py): the job's
                    # models/*_hooked.py copy, offloading its first offload_units units
                    wrap += " -saved-tensor-hooks"
                    if job.get("offload_units") is not None:
                        wrap += f" -offload-units {job['offload_units']}"
                r = sh(["sbatch", "--parsable", "--partition=gpu",
                        f"--job-name={job['name']}", f"--gres=shard:{job['shards']}",
                        "--cpus-per-task=1", f"--mem={a.mem}", f"--time={a.time}",
                        f"--output={os.path.join(run_dir, 'out', '%x_%j.out')}",
                        f"--wrap={wrap}"])
                if r.returncode != 0:
                    print(f"  sbatch failed for {job['name']}: {r.stderr.strip()}")
                    continue
                tracker.add(r.stdout.strip().split(";")[0], job, w["window_index"], w["window_start_s"])

            p, r_, s = poll_and_log()
            print(f"{datetime.now():%H:%M:%S}  window {w['window_index']:3d}: submitted {w['num_jobs']:3d} | "
                  f"pending {p:4d}  running {r_:3d}  shards {s:2d}/60", flush=True)
            tracker.save(jobs_csv)

        print("\nall windows submitted - waiting for jobs to finish ...")
        while tracker.active():
            p, r_, s = poll_and_log()
            print(f"{datetime.now():%H:%M:%S}  pending {p:4d}  running {r_:3d}  shards {s:2d}/60", flush=True)
            tracker.save(jobs_csv)
            time.sleep(a.poll)
            known = set(sh(["squeue", "-h", "-o", "%i"]).stdout.split())
            for sid in tracker.active():
                if sid not in known and tracker.jobs[sid]["state"] in ("RUNNING", "COMPLETING", "SUBMITTED"):
                    tracker.poll()
                    if tracker.jobs[sid]["state"] in ("RUNNING", "COMPLETING", "SUBMITTED"):
                        tracker.jobs[sid]["state"] = "COMPLETED?"
    except KeyboardInterrupt:
        ids = tracker.active()
        print(f"\nCtrl-C: cancelling {len(ids)} job(s) of this replay ...")
        if ids:
            sh(["scancel"] + ids)
        tracker.poll()
    finally:
        tracker.save(jobs_csv)
        qf.close()
        gf.close()

    done = [j for j in tracker.jobs.values() if j.get("wait_s") != ""]
    if done:
        waits = sorted(j["wait_s"] for j in done)
        print(f"\njobs with a start time: {len(done)} | queue wait: median {waits[len(waits) // 2]}s, "
              f"max {waits[-1]}s")
    print(f"saved {jobs_csv}\n      {queue_csv}\n      {gpu_csv}")


if __name__ == "__main__":
    main()
