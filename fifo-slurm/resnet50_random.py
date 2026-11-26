
import time
import os
import socket
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet50

# Configuration
BATCH_SIZE = 8
EPOCHS = 2
ITERATIONS_PER_EPOCH = 200
NUM_CLASSES = 1000
IMAGE_SIZE = 224

# GPU setup
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available!")

device = torch.device("cuda:0")

# Print job and GPU information
print("=" * 60, flush=True)
print(f"Hostname: {socket.gethostname()}", flush=True)
print(f"Slurm Job ID: {os.environ.get('SLURM_JOB_ID', 'Not set')}", flush=True)
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}", flush=True)
print(f"Number of visible GPUs: {torch.cuda.device_count()}", flush=True)

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"Visible GPU {i}: {props.name}", flush=True)
    print(f"GPU UUID: {getattr(props, 'uuid', 'Unavailable')}", flush=True)

print(f"Training device: {device}", flush=True)
print(f"Training GPU: {torch.cuda.get_device_name(device)}", flush=True)
print("=" * 60, flush=True)

# Initialize ResNet-50 with random weights
model = resnet50(weights=None, num_classes=NUM_CLASSES).to(device)
model.train()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)

print("Starting ResNet-50 training", flush=True)
print(f"Batch size: {BATCH_SIZE}", flush=True)
print(f"Epochs: {EPOCHS}", flush=True)
print(f"Iterations per epoch: {ITERATIONS_PER_EPOCH}", flush=True)

# Record training start time
training_start_datetime = datetime.now()
training_start = time.time()

print(
    f"Training started at: {training_start_datetime.strftime('%Y-%m-%d %H:%M:%S')}",
    flush=True
)

for epoch in range(EPOCHS):
    epoch_start = time.time()
    running_loss = 0.0

    for iteration in range(ITERATIONS_PER_EPOCH):

        # Generate random input images and labels on GPU
        inputs = torch.randn(
            BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE,
            device=device
        )

        labels = torch.randint(
            0, NUM_CLASSES, (BATCH_SIZE,),
            device=device
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (iteration + 1) % 50 == 0:
            print(
                f"Epoch [{epoch + 1}/{EPOCHS}], "
                f"Iteration [{iteration + 1}/{ITERATIONS_PER_EPOCH}], "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    torch.cuda.synchronize()
    epoch_time = time.time() - epoch_start

    print(
        f"Epoch {epoch + 1} completed | "
        f"Average loss: {running_loss / ITERATIONS_PER_EPOCH:.4f} | "
        f"Time: {epoch_time:.2f}s",
        flush=True
    )

# Synchronize GPU before recording finish time
torch.cuda.synchronize()

training_end = time.time()
training_end_datetime = datetime.now()
total_training_time = training_end - training_start

print("=" * 60, flush=True)
print("TRAINING COMPLETED", flush=True)
print(
    f"Training started:  {training_start_datetime.strftime('%Y-%m-%d %H:%M:%S')}",
    flush=True
)
print(
    f"Training finished: {training_end_datetime.strftime('%Y-%m-%d %H:%M:%S')}",
    flush=True
)
print(f"Total training time: {total_training_time:.2f} seconds", flush=True)
print(f"Total iterations: {EPOCHS * ITERATIONS_PER_EPOCH}", flush=True)
print(
    f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
    flush=True
)
print("=" * 60, flush=True)
