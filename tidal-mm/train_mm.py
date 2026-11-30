#!/usr/bin/env python3
"""Run fifo-slurm/workloads/train.py unchanged, under the mm runtime (USE_MM=1).

The FIFO baseline's training script, models and data pipeline are reused as-is,
so the only difference between the two experiments is how the GPU is shared.
This wrapper only does what USE_MM needs before that script runs:

  1. torch.cuda.init(): the customized runtime queries CUDA allocator stats when
     it creates autograd nodes and fails if CUDA is not initialized yet.
  2. torch.initialize("<net>_<batch>"): connects to the orchestrator and
     registers the job. Under USE_MM, initialize() uses only the name (not the
     model), so it can run before the model is built. The first forward pass
     then blocks until the orchestrator sends StartTraining.
  3. MM_PORT: torch.initialize() under USE_MM always connects to port 12345
     and ignores its `port` argument. With one orchestrator per GPU, each job
     must reach its own GPU's orchestrator, so connect_to_orchestrator() is
     wrapped to use MM_PORT. pytorch-2.3.0 itself is not modified.

Usage (replay_mm.py sets the environment):
    USE_MM=1 MM_PORT=12400 CUDA_VISIBLE_DEVICES=1 \
        python train_mm.py -net resnet152 -b 32 -e 2 -iter-limit 500 -no-eval
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIFO_TRAIN = os.path.join(os.path.dirname(HERE), "fifo-slurm", "workloads", "train.py")


def arg(name, default=None):
    argv = sys.argv[1:]
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


def main():
    import torch

    if not hasattr(torch, "initialize"):
        sys.exit("train_mm.py needs the customized PyTorch (pytorch-2.3.0, env pytorch_mm)")
    if os.environ.get("USE_MM") != "1":
        sys.exit("train_mm.py expects USE_MM=1")

    port = int(os.environ.get("MM_PORT", "12345"))
    original_connect = torch.connect_to_orchestrator

    def connect_to_orchestrator(model_name="", model_size=0, host="127.0.0.1", port=port):
        return original_connect(model_name=model_name, model_size=model_size, host=host, port=port)

    # torch.initialize() looks this name up in the torch module's globals.
    torch.connect_to_orchestrator = connect_to_orchestrator

    net, batch = arg("-net"), arg("-b", "64")
    if net is None:
        sys.exit("-net is required")
    torch.cuda.init()
    torch.initialize(f"{net}_{batch}", None)

    sys.argv = [FIFO_TRAIN] + sys.argv[1:]
    runpy.run_path(FIFO_TRAIN, run_name="__main__")


if __name__ == "__main__":
    main()
