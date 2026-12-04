import os
import sys
import argparse
import time
import socket
from datetime import datetime
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch
torch.manual_seed(seed=42)
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

DATA_DIR = os.path.join(HERE, "data")
CIFAR100_TRAIN_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
CIFAR100_TRAIN_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)
MILESTONES = [60, 120, 160]
NETS = ["resnet152", "inceptionv4", "googlenet", "patchdropout", "stochasticdepth101"]


HOOKED = {"resnet152": ("models.resnet_hooked", "resnet152"),
          "googlenet": ("models.googlenet_hooked", "googlenet"),
          "patchdropout": ("models.patchdropout_hooked", "patchdropout")}


def get_network(name, num_classes=100, hooked=False, offload_units=None):
    """hooked (static_hook): the copy in models/<net>_hooked.py, which offloads the
    saved activations of its first `offload_units` units (default: the copy's
    DEFAULT_OFFLOAD_BLOCKS) to CPU memory with saved_tensors_hooks. Same model,
    parameters and math as the original."""
    if hooked:
        if name not in HOOKED:
            raise SystemExit(f"-saved-tensor-hooks: no hooked copy of {name} (have {sorted(HOOKED)})")
        import importlib
        module, fn = HOOKED[name]
        return getattr(importlib.import_module(module), fn)(num_classes, offload_blocks=offload_units)
    if name == 'resnet152':
        from models.resnet import resnet152
        return resnet152(num_classes)
    if name == 'inceptionv4':
        from models.inceptionv4 import inceptionv4
        return inceptionv4(num_classes)
    if name == 'googlenet':
        from models.googlenet import googlenet
        return googlenet(num_classes)
    if name == 'patchdropout':
        from models.patchdropout import patchdropout
        return patchdropout(num_classes)
    if name == 'stochasticdepth101':
        from models.stochasticdepth import stochastic_depth_resnet101
        return stochastic_depth_resnet101(num_classes)
    return None


def get_training_dataloader(mean, std, batch_size=32, num_workers=0, shuffle=True, data_dir=DATA_DIR):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ds = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=False, transform=transform_train)
    return DataLoader(ds, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size,
                      drop_last=True, pin_memory=True), len(ds.classes)


def get_test_dataloader(mean, std, batch_size=32, num_workers=0, shuffle=False, data_dir=DATA_DIR):
    transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    ds = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=False, transform=transform_test)
    return DataLoader(ds, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size,
                      pin_memory=True), len(ds.classes)


class WarmUpLR(optim.lr_scheduler._LRScheduler):
    """warmup_training learning rate scheduler"""
    def __init__(self, optimizer, total_iters, last_epoch=-1):
        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [base_lr * self.last_epoch / (self.total_iters + 1e-8) for base_lr in self.base_lrs]


def train(epoch, training_loader):
    avg_mem_forward = 0
    avg_mem_backward = 0
    peak_mem = 0
    start = time.time()
    net.train()

    num_iters = min(len(training_loader), args.iter_limit) if args.iter_limit != -1 else len(training_loader)
    correct, seen, running_loss = 0, 0, 0.0

    for batch_index, (images, labels) in enumerate(training_loader):
        torch.cuda.reset_peak_memory_stats()
        labels = labels.cuda(non_blocking=True)
        images = images.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        outputs = net(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        avg_mem_forward += torch.cuda.memory_allocated()

        loss = loss_function(outputs, labels)
        if args.empty_cache:
            torch.cuda.empty_cache()
        loss.backward()
        optimizer.step()
        avg_mem_backward += torch.cuda.memory_allocated()
        peak_mem += torch.cuda.max_memory_allocated()

        running_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        seen += labels.numel()

        if epoch <= args.warm:
            warmup_scheduler.step()

        if (batch_index + 1) % 50 == 0:
            print(f"Epoch [{epoch}/{args.e}], Iteration [{batch_index + 1}/{num_iters}], "
                  f"Loss: {loss.item():.4f}, LR: {optimizer.param_groups[0]['lr']:.4f}", flush=True)

        if batch_index >= num_iters - 1:
            break

    torch.cuda.synchronize()
    n = batch_index + 1
    time_taken = time.time() - start
    global overall_peak
    overall_peak = max(overall_peak, peak_mem / n, torch.cuda.max_memory_allocated())
    # avg mem fwd (GB), avg mem bwd (GB), avg peak mem (GB), time_taken (s)
    data.append((round(avg_mem_forward / n / 1024**3, 4), round(avg_mem_backward / n / 1024**3, 4),
                 round(peak_mem / n / 1024**3, 4), round(time_taken, 2)))
    print(f"Epoch {epoch} completed | Average loss: {running_loss / n:.4f} | "
          f"Train acc: {100 * correct / seen:.2f}% | Time: {time_taken:.2f}s", flush=True)
    print(f"Epoch {epoch} memory | avg after fwd: {avg_mem_forward / n / 1024**3:.2f} GB | "
          f"avg after bwd: {avg_mem_backward / n / 1024**3:.2f} GB | "
          f"avg peak: {peak_mem / n / 1024**3:.2f} GB", flush=True)


@torch.no_grad()
def eval_training(epoch=0):
    start = time.time()
    net.eval()
    test_loss, correct = 0.0, 0
    for images, labels in cifar100_test_loader:
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        outputs = net(images)
        test_loss += loss_function(outputs, labels).item()
        correct += outputs.argmax(1).eq(labels).sum().item()

    n = len(cifar100_test_loader.dataset)
    loss, accuracy, time_consumed = test_loss / n, correct / n, time.time() - start
    print('Test set: Epoch: {}, Average loss: {:.4f}, Accuracy: {:.4f}, Time consumed:{:.2f}s'.format(
        epoch, loss, accuracy, time_consumed), flush=True)
    return loss, accuracy, time_consumed


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, required=True, choices=NETS, help='net type')
    parser.add_argument('-b', type=int, default=64, help='batch size for dataloader')
    parser.add_argument('-warm', type=int, default=1, help='warm up training phase')
    parser.add_argument('-lr', type=float, default=0.1, help='initial learning rate')
    parser.add_argument('-lr-decay', type=float, default=0.2, help='learning rate decay')
    parser.add_argument('-e', type=int, default=2, help='number of training epochs')
    parser.add_argument('-iter-limit', type=int, default=-1, help='iterations per epoch, -1 = full dataset')
    parser.add_argument('-workers', type=int, default=0, help='dataloader workers (slurm jobs get 1 CPU)')
    parser.add_argument('-empty-cache', action='store_true', default=False, help='empty cache before backward')
    parser.add_argument('-no-eval', action='store_true', default=False, help='skip evaluation after each epoch')
    parser.add_argument('-data-dir', type=str, default=DATA_DIR, help='CIFAR-100 location')
    parser.add_argument('-filename', type=str, default=os.path.join(HERE, "results.csv"),
                        help='CSV file to append results to')
    parser.add_argument('-saved-tensor-hooks', action='store_true', default=False,
                        help='static_hook: use models/<net>_hooked.py, which offloads the saved activations '
                             'of its first units to CPU memory (same model and math)')
    parser.add_argument('-offload-units', type=int, default=None,
                        help='with -saved-tensor-hooks: units to offload (default: the copy\'s default)')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    print("=" * 60, flush=True)
    print(f"Hostname: {socket.gethostname()}", flush=True)
    print(f"Slurm Job ID: {os.environ.get('SLURM_JOB_ID', 'Not set')}", flush=True)
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}", flush=True)
    print(f"Training GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("=" * 60, flush=True)

    data = [args.net, args.b, os.environ.get('SLURM_JOB_ID', '')]
    overall_peak = 0

    cifar100_training_loader, num_classes = get_training_dataloader(
        CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD, batch_size=args.b,
        num_workers=args.workers, shuffle=True, data_dir=args.data_dir)
    cifar100_test_loader, _ = get_test_dataloader(
        CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD, batch_size=args.b,
        num_workers=args.workers, shuffle=False, data_dir=args.data_dir)

    net = get_network(args.net, num_classes, hooked=args.saved_tensor_hooks, offload_units=args.offload_units)
    if args.saved_tensor_hooks:
        print(f"static_hook: {type(net).__module__}, offloading {net.offload_blocks} of "
              f"{len(net.units())} units", flush=True)
    if net is None:
        print("model not found")
        sys.exit(1)
    net = net.cuda()
    iters = min(len(cifar100_training_loader), args.iter_limit) if args.iter_limit != -1 \
        else len(cifar100_training_loader)

    print(f"Model: {args.net}", flush=True)
    print(f"Parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M", flush=True)
    print(f"Model parameters use {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MB of GPU memory", flush=True)
    print(f"Dataset: CIFAR-100 ({len(cifar100_training_loader.dataset)} train images, 32x32)", flush=True)
    print(f"Batch size: {args.b}", flush=True)
    print(f"Epochs: {args.e}", flush=True)
    print(f"Iterations per epoch: {iters}", flush=True)

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    train_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=MILESTONES, gamma=args.lr_decay)
    warmup_scheduler = WarmUpLR(optimizer, iters * args.warm)

    training_start_datetime = datetime.now()
    time_start_train = time.time()
    print(f"Training started at: {training_start_datetime:%Y-%m-%d %H:%M:%S}", flush=True)

    for epoch in range(1, args.e + 1):
        if epoch > args.warm:
            train_scheduler.step()
        train(epoch, cifar100_training_loader)
        if not args.no_eval:
            eval_training(epoch)

    torch.cuda.synchronize()
    time_train = time.time() - time_start_train
    data.append(round(time_train, 2))
    data.append(round(overall_peak / 1024**3, 4))

    print("=" * 60, flush=True)
    print("TRAINING COMPLETED", flush=True)
    print(f"Model: {args.net}", flush=True)
    print(f"Training started:  {training_start_datetime:%Y-%m-%d %H:%M:%S}", flush=True)
    print(f"Training finished: {datetime.now():%Y-%m-%d %H:%M:%S}", flush=True)
    print(f"Total training time: {time_train:.2f} seconds", flush=True)
    print(f"Peak GPU memory: {overall_peak / 1024**3:.2f} GB", flush=True)
    print("=" * 60, flush=True)

    # one row per run: net, batch, job id, (fwd GB, bwd GB, peak GB, s) per epoch, total s, peak GB
    with open(args.filename, mode='a', newline='') as file:
        csv.writer(file).writerow(data)
