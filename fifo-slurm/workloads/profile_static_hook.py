#!/usr/bin/env python3
"""Profile the static_hook copies (models/*_hooked.py) against the originals.

Each job type runs train.py alone on a GPU twice, unhooked and with
-saved-tensor-hooks, in the same conditions (same build, OMP_NUM_THREADS=1, one job
per GPU, -e EPOCHS -iter-limit ITERS -no-eval). Reported per type:
  peak_mem_torch_gb   train.py's peak ("Peak GPU memory", the metric the original
                      profiles in profiles/profile_e2_i500_b*.csv use)
  time_per_iter_s     the last epoch's time / its iterations (warm)
and the ratio hooked / unhooked of time per iteration, which make_static_hook_schedule.py
applies to the schedule's expected_runtime_s (the original profiles were taken with
another PyTorch build, so only the ratio is carried over).

Writes profiles/profile_static_hook_<time>.csv.

    python profile_static_hook.py [-types resnet152_32,...] [-gpus 0,1,2,3] [-iters 150]
        [-offload-units resnet152=26,googlenet=7,patchdropout=7]   (default: each copy's default)
"""
import argparse
import ast
import csv
import math
import os
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = ["googlenet_32", "googlenet_64", "patchdropout_32", "patchdropout_64", "resnet152_32", "resnet152_64"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-types", default=",".join(TYPES))
    ap.add_argument("-gpus", default="0,1,2,3")
    ap.add_argument("-epochs", type=int, default=2)
    ap.add_argument("-iters", type=int, default=150, help="iterations per epoch")
    ap.add_argument("-python", default=sys.executable)
    ap.add_argument("-offload-units", default="",
                    help="units each hooked model offloads, e.g. resnet152=26,googlenet=7 "
                         "(default: the copy's DEFAULT_OFFLOAD_BLOCKS)")
    ap.add_argument("-tag", default="", help="added to the output names")
    a = ap.parse_args()

    units = dict(kv.split("=") for kv in a.offload_units.split(",") if kv)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{a.tag}" if a.tag else "")
    work = os.path.join(HERE, "profiles", f"static_hook_{stamp}")
    os.makedirs(work, exist_ok=True)
    runs = [(t, h) for t in a.types.split(",") for h in (False, True)]
    gpus = [int(g) for g in a.gpus.split(",")]
    free, active, done = list(gpus), {}, {}
    while runs or active:
        while runs and free:
            (t, h), g = runs.pop(0), free.pop(0)
            net, b = t.rsplit("_", 1)
            tag = f"{t}_{'hooked' if h else 'orig'}"
            rows = os.path.join(work, f"{tag}.csv")
            cmd = [a.python, "-u", os.path.join(HERE, "train.py"), "-net", net, "-b", b, "-e", str(a.epochs),
                   "-iter-limit", str(a.iters), "-no-eval", "-filename", rows] + (["-saved-tensor-hooks"] if h else [])
            if h and net in units:
                cmd += ["-offload-units", units[net]]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="1")
            env.pop("USE_MM", None)
            log = open(os.path.join(work, f"{tag}.log"), "w")
            active[tag] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=HERE), g, rows, t, h)
            print(f"{datetime.now():%H:%M:%S} start {tag} on GPU {g}", flush=True)
        for tag, (p, g, rows, t, h) in list(active.items()):
            if p.poll() is not None:
                del active[tag]
                free.append(g)
                if p.returncode != 0:
                    print(f"{tag} FAILED ({p.returncode}); see {work}/{tag}.log", flush=True)
                    continue
                r = next(csv.reader(open(rows)))
                epochs = [ast.literal_eval(x) for x in r[3:3 + a.epochs]]
                done[(t, h)] = dict(peak=float(r[-1]), tpi=epochs[-1][3] / a.iters)
                print(f"{datetime.now():%H:%M:%S} done  {tag}: peak {float(r[-1]):.2f} GB, "
                      f"{epochs[-1][3] / a.iters:.3f} s/iter", flush=True)
        time.sleep(2)

    out = os.path.join(HERE, "profiles", f"profile_static_hook_{stamp}.csv")
    fields = ["job_type", "model", "batch_size", "offload_units", "peak_mem_torch_gb_orig", "peak_mem_torch_gb_hooked",
              "shards_orig", "shards_hooked", "time_per_iter_s_orig", "time_per_iter_s_hooked", "runtime_ratio", "status"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in a.types.split(","):
            net, b = t.rsplit("_", 1)
            o, hk = done.get((t, False)), done.get((t, True))
            units = ""
            log = os.path.join(work, f"{t}_hooked.log")
            if os.path.exists(log):
                for line in open(log):
                    if line.startswith("static_hook:"):
                        units = line.split("offloading", 1)[1].split("units")[0].strip().replace(" of ", "/")
            if not (o and hk):
                w.writerow(dict(job_type=t, model=net, batch_size=b, status="failed"))
                continue
            w.writerow(dict(job_type=t, model=net, batch_size=b, offload_units=units,
                            peak_mem_torch_gb_orig=round(o["peak"], 4), peak_mem_torch_gb_hooked=round(hk["peak"], 4),
                            # generate_workload.py's rule: torch peak + 1 GB CUDA overhead, rounded up
                            shards_orig=math.ceil(o["peak"] + 1), shards_hooked=math.ceil(hk["peak"] + 1),
                            time_per_iter_s_orig=round(o["tpi"], 4), time_per_iter_s_hooked=round(hk["tpi"], 4),
                            runtime_ratio=round(hk["tpi"] / o["tpi"], 4), status="ok"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
