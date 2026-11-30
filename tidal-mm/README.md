# tidal-mm: the FIFO workload under mm

This replays the same jobs and arrival times as `fifo-slurm/replay_workload.py`, but uses mm (`USE_MM=1` plus the
memory orchestrator from `~/pytorch-2.3.0/mm`) instead of Slurm FIFO with GPU shards.

| | FIFO (`fifo-slurm`) | mm (`tidal-mm`) |
|---|---|---|
| Schedule | `fifo-slurm/workloads/schedules/tasks_window300s_div10_day1-Sun_1days_seed0` | same folder (default) |
| Arrivals | window *k*'s jobs submitted at *k* × 300 s | window *k*'s jobs launched at *k* × 300 s |
| Jobs | 10 types (5 models × batch 32/64), 2 epochs × 500 iters, CIFAR-100, `-no-eval` | same jobs, same `fifo-slurm/workloads/train.py` and `models/` (run through `train_mm.py`) |
| Admission | waits in Slurm's FIFO queue until a GPU has `shards` (~GB) free | waits in a FIFO queue until a GPU can give every job on it (the new one included) at least its mm floor (`-admission memory`, default; see below) |
| GPU choice | Slurm `LL_SHARED_GRES` (least-used GPU) | among GPUs that fit, the one whose running jobs hold the fewest shards (`-placement shards`) |
| Memory | each job is boxed by its shards | one orchestrator per GPU splits that GPU's memory among its jobs (`-m 1` by default, proportional to each job's floor + saved activations); each job offloads activations to stay within its share |
| CPU | `--cpus-per-task=1` | `OMP_NUM_THREADS=1` per job, with no CPU cap |

## Run

```bash
conda activate pytorch_mm          # the customized PyTorch (torch.initialize)
cd ~/tidal/tidal-mm
python replay_mm.py -dry-run       # print the plan
python replay_mm.py -mode 0        # 50 windows, 262 jobs, as `replay_workload.py -max-windows 50`; equal shares
python replay_mm.py -mode 1        # same jobs; shares proportional to floor + saved activations
python replay_mm.py -max-windows 10   # 86 jobs, as the 10-window FIFO run
python replay_mm.py -max-windows 2 -speedup 30 -iter-limit 20 -poll 10   # ~3-min smoke test
./stop_mm.sh                       # clean up after a killed run
```

Analyze with the FIFO analyzer; it reads the same files:

```bash
python ../fifo-slurm/slurm_analyze_run.py runs/<run folder>
```

Each run writes `runs/<schedule>_mm<mode>_<admission>_<time>/`, containing:
- `jobs.csv`: FIFO columns plus `gate_wait_s`, `limit_mib`, `offload_gib`, `fetch_gib`, `over_iters`, and others.
- `queue_log.csv`: `pending` counts jobs that are launched but not training yet.
- `gpu_mem_log.csv`, `replay_settings.json`.
- `out/`: job stdout. `iter/`: per-iteration runtime logs (`OFFLOAD_ITER_LOG`).
- `orchestrator_gpu<N>.log`.

How the columns compare with FIFO:
- `submit` is the job's arrival, and `start` is when it leaves the queue and its process starts (as in Slurm), so
  `wait_s` is the queue wait. It is 0 with `-admission none`.
- `run_s` is launch to exit, so slowdown = `run_s / expected_runtime_s` means the same thing in both experiments.

## Without changing `~/pytorch-2.3.0`

- **Port:** `torch.initialize` under `USE_MM` always connects to port 12345. `train_mm.py` wraps
  `torch.connect_to_orchestrator` so that each job reaches its own GPU's orchestrator on `MM_PORT` (12400 + GPU).
- **Which GPU the orchestrator reads:** the orchestrator reads `nvidia-smi --query-gpu` with no `-i`, which means
  GPU 0, and this driver's `nvidia-smi` ignores `CUDA_VISIBLE_DEVICES`. `bin/nvidia-smi` is a shim on each
  orchestrator's `PATH` that adds `-i <its GPU>`. With it, the orchestrator for GPU *N* sizes its budget, and waits
  for free memory, on GPU *N*.

## Options

| Option | Default | |
|---|---|---|
| `-max-windows` | 50 | Windows replayed: `window_000` up to `window_(N-1)` |
| `-speedup` | 1 | Divides the arrival times |
| `-gpus` | `0,1,2,3` | GPUs to use |
| `-placement` | `shards` | Also `jobs` (fewest jobs), `work` (least remaining work: the running jobs' profiled solo runtime × the fraction of iterations left, from `iter/`; ties to fewer jobs), or `round-robin` |
| `-mode` | 1 | Orchestrator `-m`: 0 equal shares, 1 proportional, 2 percentages from `-config` |
| `-min-gb` | – | Orchestrator `-M`. With `-mode 2`, jobs that would get less than this are queued |
| `-iter-limit` | – | Smoke tests only; `expected_runtime_s` is scaled to match |
| `-poll` | 60 | Seconds between log lines, as in the FIFO run |

## Memory-aware admission (`-admission memory`, default)

The first 50-window run (`runs/..._mm1_20261127_122656`) started every job on arrival. By 13:07 each GPU had 12–14
jobs, shares fell to 1–2 GB, 58 of 97 launched jobs ran out of GPU memory, and the GPU 3 orchestrator crashed on a race
(see below). So arriving jobs now wait in a strict FIFO queue, as under Slurm's `sched/builtin`: only the head may start.
It starts on a GPU if `fits()` in `replay_mm.py` holds there:
- **Effective budget:** `admit_frac` (0.9, the orchestrator's headroom) × the orchestrator's budget, less `ctx_mib`
  (150 MiB) per job for its CUDA context and other memory outside its limit.
- **`-m 0`:** every job's equal share of that budget must be at least its floor.
- **`-m 1`:** every job's proportional share (by floor + saved activations) must be at least its floor, both with the
  new job at its own weight and at the provisional weight it gets until it reports (the mean of the others).
- **Empty GPU:** an empty GPU always takes the head.

A job's **floor** is the memory it needs even with every offloadable activation on the CPU: non-offloadable memory
(weights, gradients, optimizer state) plus transient headroom. Both are measured per job type by the mm runtime and
written to `floors.json` by `measure_floors.py` (from the first run, all 10 types). With these floors a GPU takes at most
6 `patchdropout_64` jobs, 13 `resnet152_32` jobs, or 44 `googlenet_32` jobs.

## mm fixes (in `~/pytorch-2.3.0`)

The 10-window comparison (`mother_runs/20261128_002441`) lost 6 jobs under `-m 0` and 35 under `-m 1` to
out-of-memory errors. Allocated memory stayed within the limits; reserved memory and memory outside the limits did not.
These changes are in `~/pytorch-2.3.0`, and `replay_mm.py` uses `~/pytorch-2.3.0/mm/orchestrator` again:

1. **Headroom in every mode** (`mm/orchestrator2.cpp`, `kLimitFraction`, formerly `kMode2LimitFraction`): modes 0 and 1
   now send 90% of each share, as mode 2 did. Before, their limits added up to the whole budget (95% of the GPU), and
   the ~120–200 MiB per process outside the limits (CUDA context, library handles) filled the GPU.
2. **Return cache when a limit is cut** (`c10/core/ReservedMemoryLimit.*`, `c10/cuda/CUDACachingAllocator.cpp`): a lower
   limit now frees the allocator's cached free blocks at once, if it reserves more than the new limit. Before, a cut
   job kept its old cache for a whole iteration (up to +3.6 GiB for 20–25 s).
3. **Provisional shares in `-m 1`**: a job that has not reported yet weighs the mean of the reported jobs, instead of
   resetting every job to an equal split until it reports.
4. **Two-phase limit updates**: cuts are sent first. The orchestrator waits (up to 30 s) until each cut job's GPU
   memory (nvidia-smi) is within its new limit + 256 MiB, then sends the raises and the new job's limit.

The `add_client` race (a new client briefly had limit 0) is fixed there too.
