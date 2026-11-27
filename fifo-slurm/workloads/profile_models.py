import argparse
import csv
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ALL_NETS = ["resnet152", "inceptionv4", "googlenet", "patchdropout", "stochasticdepth101"]
FIELDS = ["model", "batch_size", "epochs", "iters_per_epoch", "total_iters",
          "total_training_time_s", "time_per_iter_s", "peak_mem_torch_gb",
          "peak_mem_nvsmi_gb", "shards_needed", "gpu", "status"]


def gpu_processes(gpu):
    """pids of compute processes on a physical GPU."""
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if l.strip()]


class MemSampler(threading.Thread):
    """Poll nvidia-smi for one pid's used memory (MiB) and keep the max."""
    def __init__(self, pid, interval=0.5):
        super().__init__(daemon=True)
        self.pid, self.interval, self.peak_mib = str(pid), interval, 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0] == self.pid and parts[1].isdigit():
                    self.peak_mib = max(self.peak_mib, int(parts[1]))
            self._halt.wait(self.interval)

    def stop(self):
        self._halt.set()


def grab(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def profile(net, args, stamp):
    log_path = os.path.join(HERE, "logs", f"{net}_b{args.b}_e{args.e}_i{args.iters}_{stamp}.log")
    cmd = [sys.executable, "-u", os.path.join(HERE, "train.py"), "-net", net,
           "-b", str(args.b), "-e", str(args.e), "-iter-limit", str(args.iters), "-no-eval",
           "-filename", os.path.join(HERE, "profiles", "train_rows.csv")]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))

    print(f"=== {datetime.now():%F %T}  {net}  ->  {os.path.relpath(log_path, HERE)}", flush=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        sampler = MemSampler(proc.pid)
        sampler.start()
        rc = proc.wait()
        sampler.stop()
        sampler.join()

    text = open(log_path).read()
    tt = grab(r"Total training time: ([\d.]+)", text)
    pt = grab(r"Peak GPU memory: ([\d.]+)", text)
    ipe = grab(r"Iterations per epoch: (\d+)", text, int)
    total = ipe * args.e if ipe else None
    nv = round(sampler.peak_mib / 1024, 2)
    status = "ok" if rc == 0 else ("OOM" if "out of memory" in text else f"failed({rc})")

    row = {
        "model": net, "batch_size": args.b, "epochs": args.e,
        "iters_per_epoch": ipe, "total_iters": total,
        "total_training_time_s": tt,
        "time_per_iter_s": round(tt / total, 4) if tt and total else None,
        "peak_mem_torch_gb": pt, "peak_mem_nvsmi_gb": nv,
        "shards_needed": math.ceil(pt) if pt else None,
        "gpu": args.gpu, "status": status,
    }
    print(f"    {status} | time {tt}s | peak torch {pt} GB | "
          f"peak nvidia-smi {nv} GB | shards (torch peak) {row['shards_needed']}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-e", type=int, default=2, help="epochs")
    ap.add_argument("-iters", type=int, default=500, help="iterations per epoch (-1 = full CIFAR-100, 781 at b=64)")
    ap.add_argument("-b", type=int, default=64, help="batch size")
    ap.add_argument("-gpu", type=int, default=0, help="physical GPU index to run on")
    ap.add_argument("-nets", nargs="+", default=ALL_NETS, choices=ALL_NETS)
    args = ap.parse_args()

    os.makedirs(os.path.join(HERE, "profiles"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(HERE, "profiles", f"profile_e{args.e}_i{args.iters}_b{args.b}_{stamp}.csv")

    busy = gpu_processes(args.gpu)
    if busy:
        print(f"WARNING: {len(busy)} process(es) already on GPU {args.gpu} "
              f"(pids {', '.join(busy)}) - timings will be off", flush=True)
    print(f"GPU {args.gpu} | epochs={args.e} | iters/epoch={args.iters if args.iters != -1 else 'full dataset'} | batch={args.b}", flush=True)
    print(f"Models: {' '.join(args.nets)}", flush=True)
    print(f"CSV: {os.path.relpath(csv_path, HERE)}", flush=True)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for net in args.nets:
            w.writerow(profile(net, args, stamp))
            f.flush()                       # row is on disk even if a later model crashes

    print()
    rows = list(csv.reader(open(csv_path)))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(wd) for c, wd in zip(r, widths)))
    print(f"\nDone: {csv_path}")


if __name__ == "__main__":
    main()
