#!/usr/bin/env python3
"""Replay the FIFO workload schedule under mm (USE_MM + memory orchestrator).

Same jobs, same arrival times as fifo-slurm/replay_workload.py: the window_*.json
files of a schedule folder are read, and at each window's start (window_start_s
seconds after the replay starts) that window's jobs are launched. The difference
is what happens next:

  FIFO (Slurm)  a job asks for `shard:N` (~N GB) and waits in the queue until a
                GPU has N free shards.
  mm            arriving jobs wait in a FIFO queue (-admission memory, default).
                The head starts on a GPU as soon as every job there, itself
                included, would still get at least its mm floor (fixed memory +
                peak, floors.json); then it shares the GPU, the GPU's orchestrator
                splits the memory among its jobs, and each job offloads
                activations to stay within its share. -admission none starts
                every job on arrival (the first 50-window run: most jobs ran out
                of memory).

One orchestrator runs per GPU (port base_port + gpu). Each job runs
tidal-mm/train_mm.py, which runs fifo-slurm/workloads/train.py unchanged with
USE_MM=1, on the GPU chosen by -placement.

Outputs, in runs/<schedule>_mm<mode>_<time>/, use the FIFO run's file formats so
fifo-slurm/slurm_analyze_run.py analyzes both:
  jobs.csv              one row per job (FIFO columns + mm columns, see FIELDS)
  queue_log.csv         time, elapsed_s, pending (launched, not training yet),
                        running (training), shards_in_use, per-GPU job counts
  gpu_mem_log.csv       nvidia-smi memory/utilization per GPU
  replay_settings.json  settings
  out/<name>_<id>.out   each job's stdout/stderr
  iter/<name>_<id>.csv  each job's runtime log, one line per iteration (OFFLOAD_ITER_LOG)
  orchestrator_gpu<N>.log
  train_rows.csv        train.py's per-job result rows

Examples:
  python replay_mm.py -mode 0                          # 50 windows (262 jobs), equal shares
  python replay_mm.py -mode 1                          # same, shares proportional to floor + activations
  python replay_mm.py -dry-run                         # print the plan only
  python replay_mm.py -max-windows 2 -speedup 10 -iter-limit 20   # smoke test, ~1 min
"""
import argparse
import csv
import glob
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
TIDAL = os.path.dirname(HERE)
HOME = os.path.expanduser("~")
DEFAULT_SCHEDULE = os.path.join(TIDAL, "fifo-slurm", "workloads", "schedules",
                                "tasks_window300s_div10_day1-Sun_1days_seed0")
DEFAULT_PY = os.path.join(HOME, "anaconda3", "envs", "pytorch_mm", "bin", "python")
DEFAULT_ORCH = os.path.join(HOME, "pytorch-2.3.0", "mm", "orchestrator")
DEFAULT_FLOORS = os.path.join(HERE, "floors.json")
DEFAULT_DATA = os.path.join(HOME, "pytorch-2.3.0", "experiments", "work", "data")
SHIM_DIR = os.path.join(HERE, "bin")      # nvidia-smi shim, see bin/nvidia-smi
MIB = 1024 * 1024

# Runtime-mode variables that must not leak into the jobs from the caller's shell.
CLEAR_ENV = ["USE_MAESTRO", "USE_OFFLOAD_LIST", "USE_EAGER_OFFLOAD", "USE_DYNAMIC_OFFLOAD",
             "USE_CHECKPOINT_LIST", "PYTORCH_CUDA_ALLOC_CONF", "WRITE_TENSOR_SAVE_TRACE",
             "WRITE_OPERATOR_TRACE", "DO_FULL_PROFILER_REPORT", "PYTORCH_MODEL_NAME",
             "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "USE_ANTMAN", "GPU_CONFIG_FILE"]


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def iso(t):
    return datetime.fromtimestamp(t).strftime("%Y-%m-%dT%H:%M:%S") if t else ""


def gpu_memory():
    out = sh(["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
              "--format=csv,noheader,nounits"]).stdout
    gpus = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 5 and parts[0].isdigit():
            gpus[int(parts[0])] = (int(parts[1]), int(parts[2]), int(parts[3]), parts[4])
    return gpus


def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def kill_group(proc, sig=signal.SIGTERM):
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def iter_stats(path):
    """Summary of a job's OFFLOAD_ITER_LOG (columns in engine.cpp write_iteration_log)."""
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    if not rows:
        return {}
    lim = [int(r["limit_bytes"]) // MIB for r in rows if int(r["limit_bytes"]) > 0]
    first = rows[0]
    return {
        "train_start_unix": float(first["time_s"]) - float(first["iter_s"]),
        "iters": len(rows),
        "limit_mib": (f"{min(lim)}" if min(lim) == max(lim) else f"{min(lim)}-{max(lim)}") if lim else "",
        "peak_reserved_mib": max(int(r["peak_reserved_bytes"]) for r in rows) // MIB,
        "offload_gib": round(sum(int(r["offloaded_bytes"]) for r in rows) / 2**30, 2),
        "fetch_gib": round(sum(int(r["fetched_bytes"]) for r in rows) / 2**30, 2),
        "over_iters": sum(1 for r in rows if int(r["limit_bytes"]) > 0
                          and int(r["peak_reserved_bytes"]) > int(r["limit_bytes"])),
    }


class Job:
    def __init__(self, jid, job, window, a, iter_scale):
        self.id, self.job, self.window = jid, job, window
        self.tag = f"{job['name']}_{jid}"
        self.out = self.iter_log = None   # set once the run folder exists
        self.iters = a.iter_limit if a.iter_limit else job["iters_per_epoch"]
        self.expected = round(job["expected_runtime_s"] * iter_scale, 1)
        self.proc = self.gpu = self.arrival = self.launch = self.end = self.rc = None
        self.floor = self.act = 0          # bytes, from floors.json (memory-aware admission)
        self.state = "WAITING"
        self.training = False

    def command(self, a, run_dir):
        j = self.job
        return [a.python, "-u", os.path.join(HERE, "train_mm.py"),
                "-net", j["model"], "-b", str(j["batch_size"]), "-e", str(j["epochs"]),
                "-iter-limit", str(self.iters), "-no-eval", "-data-dir", a.data_dir,
                "-filename", os.path.join(run_dir, "train_rows.csv")]

    def finish(self, rc):
        self.rc, self.end = rc, time.time()
        if rc == 0:
            self.state = "COMPLETED"
        else:
            text = open(self.out, errors="replace").read() if os.path.exists(self.out) else ""
            self.state = "OOM" if "out of memory" in text else f"FAILED({rc})"


FIELDS = ["slurm_id", "workload_job_id", "name", "job_type", "model", "batch_size",
          "shards", "window_index", "planned_submit_s", "submit", "start", "end",
          "wait_s", "run_s", "gpu", "state", "expected_runtime_s",
          # mm only
          "pid", "exit_code", "train_start", "gate_wait_s", "iters", "limit_mib",
          "peak_reserved_mib", "offload_gib", "fetch_gib", "over_iters"]


def save_jobs(path, jobs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for j in jobs:
            s = iter_stats(j.iter_log) if j.launch else {}
            ts0 = s.get("train_start_unix")
            w.writerow({
                "slurm_id": j.id, "workload_job_id": j.job["job_id"], "name": j.job["name"],
                "job_type": j.job["job_type"], "model": j.job["model"], "batch_size": j.job["batch_size"],
                "shards": j.job["shards"], "window_index": j.window["window_index"],
                "planned_submit_s": j.window["window_start_s"],
                # As in the FIFO run: submit = arrival (the job enters the queue), start =
                # its process starts (it leaves the queue), so wait_s is the queue wait
                # (0 with -admission none). gate_wait_s is the time from launch to the first
                # training iteration (startup + orchestrator gate).
                "submit": iso(j.arrival), "start": iso(j.launch), "end": iso(j.end),
                "wait_s": round(j.launch - j.arrival) if j.launch and j.arrival else "",
                "run_s": round(j.end - j.launch) if j.end and j.launch else "",
                "gpu": "" if j.gpu is None else j.gpu, "state": j.state,
                "expected_runtime_s": j.expected,
                "pid": j.proc.pid if j.proc else "", "exit_code": "" if j.rc is None else j.rc,
                "train_start": iso(ts0), "gate_wait_s": round(ts0 - j.launch, 1) if ts0 and j.launch else "",
                **{k: s.get(k, "") for k in ("iters", "limit_mib", "peak_reserved_mib",
                                             "offload_gib", "fetch_gib", "over_iters")},
            })


def fits(gpu_jobs, new, budget, a):
    """Memory-aware admission: would every job on this GPU, with `new` added, get at
    least its floor from the orchestrator? Shares are predicted with the
    orchestrator's own rules (adjust_max_gpu_bytes_locked in
    ~/pytorch-2.3.0/mm/orchestrator2.cpp) on an effective budget of admit_frac x the
    orchestrator's budget (the orchestrator sends 90% of each share), less ctx_mib
    per process for the CUDA context and other memory outside the limits.
      - mode 0: equal shares, eff / n.
      - mode 1: eff x w_i / sum(w), w = floor + saved activations (its ActivationMemory
        report). Until the new job reports, it weighs the mean of the others
        (a provisional share), so both weightings are checked."""
    js = gpu_jobs + [new]
    n = len(js)
    eff = a.admit_frac * budget - n * a.ctx_mib * MIB
    if eff <= 0:
        return False
    if a.mode == 0:
        return all(eff / n >= j.floor for j in js)
    weights = [{j: j.floor + j.act for j in js}]
    if gpu_jobs:
        provisional = dict(weights[0])
        provisional[new] = sum(j.floor + j.act for j in gpu_jobs) / len(gpu_jobs)
        weights.append(provisional)
    for w in weights:
        total = sum(w.values())
        if any(eff * w[j] / total < j.floor for j in js):
            return False
    return True


def orchestrator_budget(log_path):
    """The budget the orchestrator printed at startup ("Max GPU bytes: N")."""
    for line in open(log_path, errors="replace"):
        if line.startswith("Max GPU bytes:"):
            return int(line.split(":")[1])
    return None


def remaining_work(j):
    """Expected solo seconds this job still has to train: its profiled solo runtime
    (expected_runtime_s) times the fraction of its iterations not done yet, from its
    runtime iteration log (one line per iteration). A job that has not started training
    counts in full. Solo seconds, not wall time: the jobs on a GPU share it, so the
    sum over a GPU's jobs is the work that GPU still has to get through."""
    total = j.iters * j.job["epochs"]
    done = 0
    if j.iter_log and os.path.exists(j.iter_log):
        with open(j.iter_log) as f:
            done = max(0, sum(1 for _ in f) - 1)   # minus the header
    return j.expected * max(0.0, 1.0 - done / total) if total else j.expected


def pick_gpu(placement, gpus, active, rr):
    load = {g: [j for j in active if j.gpu == g] for g in gpus}
    if placement == "round-robin":
        return gpus[rr % len(gpus)]
    if placement == "jobs":
        return min(gpus, key=lambda g: (len(load[g]), g))
    if placement == "work":
        # least remaining work: the GPU whose running jobs still have the fewest expected
        # solo seconds to train (remaining_work), then fewest jobs, then lowest index.
        # Spreads long jobs out, so the GPUs drain at similar times.
        return min(gpus, key=lambda g: (sum(remaining_work(j) for j in load[g]), len(load[g]), g))
    # "shards": least memory asked for, like Slurm's LL_SHARED_GRES in the FIFO run
    return min(gpus, key=lambda g: (sum(j.job["shards"] for j in load[g]), len(load[g]), g))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("schedule", nargs="?", default=DEFAULT_SCHEDULE,
                    help="schedule folder with window_*.json (default: the FIFO run's schedule)")
    ap.add_argument("-max-windows", type=int, default=50,
                    help="windows to replay (default 50, as the FIFO run: replay_workload.py -max-windows 50)")
    ap.add_argument("-speedup", type=float, default=1.0, help="divide the arrival times by this")
    ap.add_argument("-poll", type=float, default=60, help="seconds between queue/GPU log lines (FIFO: 60)")
    ap.add_argument("-gpus", default="0,1,2,3", help="GPUs to use (nvidia-smi indices)")
    ap.add_argument("-placement", choices=["shards", "jobs", "work", "round-robin"], default="shards",
                    help="GPU for a new job, among those admission allows: least shards of running "
                         "jobs (default, as Slurm's LL_SHARED_GRES), fewest running jobs, least "
                         "remaining work (expected solo seconds left, from the iteration logs), "
                         "or round-robin")
    ap.add_argument("-admission", choices=["memory", "none"], default="memory",
                    help="memory (default): arriving jobs wait in a FIFO queue; the head starts on a GPU "
                         "only if every job there would still get at least its floor (see fits()). "
                         "none: every job starts on arrival")
    ap.add_argument("-floors", default=DEFAULT_FLOORS, help="per-type floors (measure_floors.py)")
    ap.add_argument("-admit-frac", type=float, default=0.9,
                    help="fraction of the orchestrator's budget admission may fill (default 0.9)")
    ap.add_argument("-ctx-mib", type=float, default=150,
                    help="MiB per job outside its limit (CUDA context etc.), default 150")
    ap.add_argument("-mode", type=int, choices=[0, 1, 2], default=1,
                    help="orchestrator -m: 0 equal shares, 1 proportional to each job's floor + "
                         "saved activations (default), 2 per-job percentages from -config")
    ap.add_argument("-config", help="orchestrator job config (-c), required for -mode 2")
    ap.add_argument("-min-gb", type=float, help="orchestrator -M: minimum GB per job (-mode 2 queues "
                                                 "jobs that would get less)")
    ap.add_argument("-orch-args", default="", help="extra orchestrator arguments, e.g. '-v'")
    ap.add_argument("-base-port", type=int, default=12400, help="orchestrator for GPU g listens on base+g")
    ap.add_argument("-iter-limit", type=int, default=0,
                    help="override iterations per epoch (smoke tests); expected_runtime_s is scaled")
    ap.add_argument("-python", default=DEFAULT_PY, help="python of the pytorch_mm env")
    ap.add_argument("-orchestrator", default=DEFAULT_ORCH)
    ap.add_argument("-data-dir", default=DEFAULT_DATA, help="folder with cifar-100-python/")
    ap.add_argument("-out-root", default=os.path.join(HERE, "runs"))
    ap.add_argument("-dry-run", action="store_true")
    a = ap.parse_args()

    gpus = [int(g) for g in a.gpus.split(",")]
    files = sorted(glob.glob(os.path.join(a.schedule, "window_*.json")))
    if not files:
        sys.exit(f"no window_*.json in {a.schedule}")
    windows = [json.load(open(f)) for f in files][:a.max_windows]
    n_jobs = sum(w["num_jobs"] for w in windows)
    if any(j.get("saved_tensor_hooks") for w in windows for j in w["jobs"]):
        print("WARNING: this is a static_hook schedule (make_static_hook_schedule.py): mm runs its jobs "
              "with their original models (mm offloads by itself); only shards/expected_runtime_s differ.")
    iters0 = windows[0]["jobs"][0]["iters_per_epoch"] if windows[0]["jobs"] else 500
    iter_scale = a.iter_limit / iters0 if a.iter_limit else 1.0
    span = windows[-1]["window_start_s"] / a.speedup

    jobs, jid = [], 0
    for w in windows:
        for job in w["jobs"]:
            jid += 1
            jobs.append(Job(jid, job, w, a, iter_scale))

    name = os.path.basename(os.path.normpath(a.schedule))
    print(f"schedule: {name}")
    print(f"windows: {len(windows)} | jobs: {n_jobs} | speedup {a.speedup:g}x | "
          f"last window launched after {span / 60:.1f} min")
    print(f"GPUs {gpus} | placement {a.placement} | orchestrator -m {a.mode}"
          + (f" -c {a.config}" if a.config else "") + (f" -M {a.min_gb:g}" if a.min_gb is not None else "")
          + f" | admission {a.admission}"
          + (f" (fill {a.admit_frac:g} of budget, {a.ctx_mib:g} MiB/job outside limits)"
             if a.admission == "memory" else ""))
    if a.admission == "memory":
        if a.mode == 2:
            sys.exit("-admission memory predicts -m 0/-m 1 shares; use -admission none with -mode 2")
        fl = json.load(open(a.floors))["types"]
        missing = sorted({j.job["job_type"] for j in jobs} - set(fl))
        if missing:
            sys.exit(f"{a.floors} has no floor for {missing} (run measure_floors.py)")
        for j in jobs:
            j.floor = fl[j.job["job_type"]]["floor_mib"] * MIB
            j.act = fl[j.job["job_type"]]["saved_activations_mib"] * MIB
    if a.dry_run:
        for w in windows:
            types = ", ".join(j["job_type"] for j in w["jobs"])
            print(f"  t={w['window_start_s'] / a.speedup:7.0f}s window {w['window_index']:3d}: "
                  f"{w['num_jobs']:2d} jobs  {types}")
        return

    # ---- checks ----
    if a.mode == 2 and not a.config:
        sys.exit("-mode 2 needs -config")
    for p, what in ((a.python, "-python"), (a.orchestrator, "-orchestrator"),
                    (os.path.join(a.data_dir, "cifar-100-python"), "-data-dir")):
        if not os.path.exists(p):
            sys.exit(f"{what}: {p} not found")
    for g in gpus:
        if port_open(a.base_port + g):
            sys.exit(f"port {a.base_port + g} already in use (another orchestrator? see stop_mm.sh)")
    busy = sh(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"]).stdout.strip()
    if busy:
        print(f"WARNING: GPUs already have processes - they will share the GPUs:\n{busy}\n")
    if shutil.which("squeue") and sh(["squeue", "-h"]).stdout.strip():
        print("WARNING: Slurm jobs are queued or running on this node (e.g. a FIFO replay).\n")

    run_dir = os.path.join(a.out_root, f"{name}_mm{a.mode}_{a.admission}_{datetime.now():%Y%m%d_%H%M%S}")
    for d in ("out", "iter"):
        os.makedirs(os.path.join(run_dir, d), exist_ok=True)
    for j in jobs:
        j.out = os.path.join(run_dir, "out", f"{j.tag}.out")
        j.iter_log = os.path.join(run_dir, "iter", f"{j.tag}.csv")
    json.dump({"schedule": os.path.abspath(a.schedule), **vars(a), "windows": len(windows),
               "jobs": n_jobs, "system": "mm"},
              open(os.path.join(run_dir, "replay_settings.json"), "w"), indent=2)
    print(f"run dir: {run_dir}\n")

    # ---- one orchestrator per GPU ----
    orchs = {}
    orch_cmd = [a.orchestrator, "-m", str(a.mode)]
    if a.config:
        orch_cmd += ["-c", os.path.abspath(a.config)]
    if a.min_gb is not None:
        orch_cmd += ["-M", f"{a.min_gb:g}"]
    orch_cmd += a.orch_args.split()
    stdbuf = ["stdbuf", "-oL", "-eL"] if shutil.which("stdbuf") else []

    def stop_all():
        for j in jobs:
            if j.proc and j.proc.poll() is None:
                kill_group(j.proc)
        for p in orchs.values():
            kill_group(p)

    try:
        for g in gpus:
            env = dict(os.environ, PATH=f"{SHIM_DIR}:{os.environ.get('PATH', '')}", MM_GPU_INDEX=str(g))
            log = open(os.path.join(run_dir, f"orchestrator_gpu{g}.log"), "w")
            orchs[g] = subprocess.Popen(stdbuf + orch_cmd + ["-p", str(a.base_port + g)], env=env,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + 30
        for g in gpus:
            while not port_open(a.base_port + g):
                if orchs[g].poll() is not None or time.time() > deadline:
                    sys.exit(f"orchestrator for GPU {g} did not start; see orchestrator_gpu{g}.log")
                time.sleep(0.2)
        budget = {}
        for g in gpus:
            budget[g] = orchestrator_budget(os.path.join(run_dir, f"orchestrator_gpu{g}.log"))
            if budget[g] is None:
                sys.exit(f"no 'Max GPU bytes' line in orchestrator_gpu{g}.log")
        print(f"orchestrators listening on ports {[a.base_port + g for g in gpus]}, budgets GiB "
              f"{[round(budget[g] / 2**30, 2) for g in gpus]}")

        # ---- logs ----
        jobs_csv = os.path.join(run_dir, "jobs.csv")
        qf = open(os.path.join(run_dir, "queue_log.csv"), "w", newline="")
        qw = csv.writer(qf)
        # pending: arrived, waiting to be admitted; running: launched (as Slurm's R);
        # training: launched and past its first iteration
        qw.writerow(["time", "elapsed_s", "pending", "running", "shards_in_use", "training"]
                    + [f"gpu{g}_jobs" for g in gpus])
        gf = open(os.path.join(run_dir, "gpu_mem_log.csv"), "w", newline="")
        gw = csv.writer(gf)
        n_gpu = len(gpu_memory()) or 4
        gw.writerow(["time", "elapsed_s"] + [f"gpu{i}_{c}" for i in range(n_gpu)
                                             for c in ("total_mb", "used_mb", "free_mb", "util_pct")])

        base_env = {k: v for k, v in os.environ.items() if k not in CLEAR_ENV}
        t0 = time.time()
        next_log = t0
        rr = 0
        pending_launch = list(jobs)   # not arrived yet
        queue = []                    # arrived, not launched (FIFO)

        def check_exits():
            for j in jobs:
                if j.proc and j.rc is None:
                    rc = j.proc.poll()
                    if rc is not None:
                        j.finish(rc)
                        print(f"{datetime.now():%H:%M:%S}  done   {j.tag:28s} gpu {j.gpu}  {j.state:10s} "
                              f"{j.end - j.launch:7.0f}s (alone {j.expected:.0f}s)", flush=True)
                if j.proc and j.rc is None and not j.training and os.path.exists(j.iter_log):
                    with open(j.iter_log) as f:   # header + at least one iteration row
                        j.training = sum(1 for _ in f) >= 2

        def log_line():
            active = [j for j in jobs if j.proc and j.rc is None]
            running = [j for j in active if j.training]
            now = time.time()
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            qw.writerow([stamp, round(now - t0, 1), len(queue), len(active),
                         sum(j.job["shards"] for j in active), len(running)]
                        + [sum(1 for j in active if j.gpu == g) for g in gpus])
            qf.flush()
            m = gpu_memory()
            gw.writerow([stamp, round(now - t0, 1)] + [m[i][k] if i in m else ""
                                                       for i in range(n_gpu) for k in range(4)])
            gf.flush()
            save_jobs(jobs_csv, jobs)
            used = " ".join(f"{m[g][1] / 1024:4.1f}" for g in gpus if g in m)
            print(f"{datetime.now():%H:%M:%S}  queued {len(queue):3d}  starting {len(active) - len(running):3d}  training "
                  f"{len(running):3d}  done {sum(j.rc is not None for j in jobs):3d}/{n_jobs}  "
                  f"jobs/GPU {[sum(1 for j in active if j.gpu == g) for g in gpus]}  GB used {used}",
                  flush=True)

        while pending_launch or queue or any(j.proc and j.rc is None for j in jobs):
            now = time.time()
            while pending_launch and now >= t0 + pending_launch[0].window["window_start_s"] / a.speedup:
                j = pending_launch.pop(0)
                j.arrival, j.state = t0 + j.window["window_start_s"] / a.speedup, "PENDING"
                queue.append(j)
            check_exits()
            while queue:   # strict FIFO, as Slurm's sched/builtin: only the head may start
                j = queue[0]
                active = [x for x in jobs if x.proc and x.rc is None]
                ok = gpus if a.admission == "none" else [
                    g for g in gpus
                    if fits([x for x in active if x.gpu == g], j, budget[g], a)
                    or not any(x.gpu == g for x in active)]   # an empty GPU always takes the head
                if not ok:
                    break
                queue.pop(0)
                j.gpu = pick_gpu(a.placement, ok, active, rr)
                rr += 1
                env = dict(base_env, USE_MM="1", MM_PORT=str(a.base_port + j.gpu),
                           CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(j.gpu),
                           OFFLOAD_ITER_LOG=j.iter_log, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
                with open(j.out, "w") as out:
                    j.proc = subprocess.Popen(j.command(a, run_dir), env=env, stdout=out,
                                              stderr=subprocess.STDOUT, cwd=run_dir, start_new_session=True)
                j.launch, j.state = time.time(), "RUNNING"
                print(f"{datetime.now():%H:%M:%S}  launch {j.tag:28s} gpu {j.gpu}  "
                      f"window {j.window['window_index']}  waited {j.launch - j.arrival:6.0f}s", flush=True)
            check_exits()
            if time.time() >= next_log:
                log_line()
                next_log += a.poll
            for g, p in orchs.items():
                if p.poll() is not None:
                    raise RuntimeError(f"orchestrator for GPU {g} exited ({p.returncode}); "
                                       f"see orchestrator_gpu{g}.log")
            time.sleep(1)
        log_line()
    except KeyboardInterrupt:
        print("\nCtrl-C: stopping jobs and orchestrators ...")
        for j in jobs:
            if j.proc and j.rc is None:
                kill_group(j.proc)
                j.proc.wait()
                j.finish(j.proc.returncode)
                j.state = "CANCELLED"
            elif j.state == "PENDING":
                j.state = "CANCELLED"
    finally:
        stop_all()
        save_jobs(os.path.join(run_dir, "jobs.csv"), jobs)

    done = [j for j in jobs if j.state == "COMPLETED"]
    bad = [j for j in jobs if j.launch and j.state != "COMPLETED"]
    print(f"\ncompleted {len(done)}/{n_jobs}" + (f" | not completed: {len(bad)} "
                                                 f"({', '.join(sorted({j.state for j in bad}))})" if bad else ""))
    if done:
        sl = sorted((j.end - j.launch) / j.expected for j in done)
        wt = sorted(j.launch - j.arrival for j in done)
        print(f"queue wait: median {wt[len(wt) // 2]:.0f}s, max {wt[-1]:.0f}s")
        print(f"slowdown (run / alone): median {sl[len(sl) // 2]:.2f}x, max {sl[-1]:.2f}x | "
              f"makespan {(max(j.end for j in done) - min(j.launch for j in jobs if j.launch)) / 60:.1f} min")
    print(f"saved {run_dir}\nanalyze: python {os.path.join(TIDAL, 'fifo-slurm', 'slurm_analyze_run.py')} {run_dir}")


if __name__ == "__main__":
    main()
