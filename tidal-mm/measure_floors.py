#!/usr/bin/env python3
"""Per-job-type mm floors, for replay_mm.py's memory-aware admission (-admission memory).

The floor is the memory a job needs under mm even with every offloadable activation
on the CPU: its non-offloadable memory (weights, gradients, optimizer state) plus its
transient headroom (loss, backward and optimizer-step peak). Both come from the mm
runtime itself, in one or more earlier replay_mm.py runs:
  iter/<job>.csv   non_offloadable_bytes, headroom_bytes (iterations with stable == 1)
  out/<job>.out    "reporting floor X MiB (...) + saved activations Y MiB", the
                   ActivationMemory report the orchestrator's -m 1 weighs jobs by
For each type the maximum over all its jobs is kept.

Usage:
    python measure_floors.py runs/<run> [runs/<run> ...] [-o floors.json]
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from datetime import datetime

MIB = 2 ** 20
TAG = re.compile(r"_j\d+_\d+\.(csv|out)$")
REPORT = re.compile(r"reporting floor (\d+) MiB .*? \+ saved activations (\d+) MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "floors.json"))
    a = ap.parse_args()

    floor, act, jobs = defaultdict(int), defaultdict(int), defaultdict(int)
    for run in a.runs:
        for f in glob.glob(os.path.join(run, "iter", "*.csv")):
            t = TAG.sub("", os.path.basename(f))
            rows = [r for r in csv.DictReader(open(f)) if r.get("stable") == "1"]
            if rows:
                jobs[t] += 1
                fl = max(int(r["non_offloadable_bytes"]) + int(r["headroom_bytes"]) for r in rows) / MIB
                floor[t] = max(floor[t], round(fl))
        for f in glob.glob(os.path.join(run, "out", "*.out")):
            t = TAG.sub("", os.path.basename(f))
            for m in REPORT.finditer(open(f, errors="replace").read()):
                floor[t] = max(floor[t], int(m.group(1)))
                act[t] = max(act[t], int(m.group(2)))

    types = {t: {"floor_mib": floor[t], "saved_activations_mib": act[t], "jobs_measured": jobs[t]}
             for t in sorted(floor)}
    out = {"measured_from": [os.path.abspath(r) for r in a.runs],
           "written": datetime.now().isoformat(timespec="seconds"), "types": types}
    json.dump(out, open(a.o, "w"), indent=2)
    for t, v in types.items():
        print(f"{t:24s} floor {v['floor_mib']:5d} MiB  saved activations {v['saved_activations_mib']:5d} MiB  "
              f"({v['jobs_measured']} jobs)")
    print(f"wrote {a.o}")


if __name__ == "__main__":
    main()
