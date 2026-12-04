"""googlenet with saved-tensor offloading (saved_tensors_hooks): static_hook.

Copy of googlenet.py. Differences: GoogleNet takes `offload_blocks`; its forward
runs the network as a sequence of units (stem, max pools, inception modules,
head) and wraps the first `offload_blocks` units in a SavedTensorOffloader group
(../saved_tensor_offload.py). The model, its parameters and its math are those
of googlenet.py. Same design as
~/pytorch-2.3.0/experiments/cnn/models/googlenet_hooked.py.
"""
"""google net in pytorch



[1] Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed,
    Dragomir Anguelov, Dumitru Erhan, Vincent Vanhoucke, Andrew Rabinovich.

    Going Deeper with Convolutions
    https://arxiv.org/abs/1409.4842v1
"""

import torch
torch.manual_seed(seed=42)
import torch.nn as nn

import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from saved_tensor_offload import SavedTensorOffloader  # noqa: E402

# Units offloaded by default (of 14: stem, max pools, 9 inception modules,
# head): the RTX 6000 pair-experiment copy's (googlenet_hooked.py: 1 of 14).
DEFAULT_OFFLOAD_BLOCKS = 1

class CheckpointWrapper(torch.nn.Module):
    def __init__(self, module, signature=""):
        super().__init__()
        self.module = module
        self.signature = signature
        print(f"Checkpointing module {self.module.__class__.__name__}")

    def forward(self, *inputs):
        def forward_fn(*inputs):
            print(f"Executing {self.signature}")
            return self.module(*inputs)
        return torch.utils.checkpoint.checkpoint(forward_fn, *inputs, use_reentrant=True)

class Inception(nn.Module):
    def __init__(self, input_channels, n1x1, n3x3_reduce, n3x3, n5x5_reduce, n5x5, pool_proj):
        super().__init__()

        #1x1conv branch
        self.b1 = nn.Sequential(
            nn.Conv2d(input_channels, n1x1, kernel_size=1),
            nn.BatchNorm2d(n1x1),
            nn.ReLU(inplace=True)
        )

        #1x1conv -> 3x3conv branch
        self.b2 = nn.Sequential(
            nn.Conv2d(input_channels, n3x3_reduce, kernel_size=1),
            nn.BatchNorm2d(n3x3_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(n3x3_reduce, n3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n3x3),
            nn.ReLU(inplace=True)
        )

        #1x1conv -> 5x5conv branch
        #we use 2 3x3 conv filters stacked instead
        #of 1 5x5 filters to obtain the same receptive
        #field with fewer parameters
        self.b3 = nn.Sequential(
            nn.Conv2d(input_channels, n5x5_reduce, kernel_size=1),
            nn.BatchNorm2d(n5x5_reduce),
            nn.ReLU(inplace=True),
            nn.Conv2d(n5x5_reduce, n5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(n5x5, n5x5),
            nn.ReLU(inplace=True),
            nn.Conv2d(n5x5, n5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(n5x5),
            nn.ReLU(inplace=True)
        )

        #3x3pooling -> 1x1conv
        #same conv
        self.b4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(input_channels, pool_proj, kernel_size=1),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(inplace=True)
        )

        # #1x1conv branch
        # self.b1 = CheckpointWrapper(
        #     nn.Sequential(
        #         nn.Conv2d(input_channels, n1x1, kernel_size=1),
        #         nn.BatchNorm2d(n1x1),
        #         nn.ReLU(inplace=True)
        #     )
        #     , "seq_b1"
        # )

        # #1x1conv -> 3x3conv branch
        # self.b2 = CheckpointWrapper(
        #     nn.Sequential(
        #         nn.Conv2d(input_channels, n3x3_reduce, kernel_size=1),
        #         nn.BatchNorm2d(n3x3_reduce),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(n3x3_reduce, n3x3, kernel_size=3, padding=1),
        #         nn.BatchNorm2d(n3x3),
        #         nn.ReLU(inplace=True)
        #     )
        #     , "seq_b2"
        # )

        # #1x1conv -> 5x5conv branch
        # #we use 2 3x3 conv filters stacked instead
        # #of 1 5x5 filters to obtain the same receptive
        # #field with fewer parameters
        # self.b3 = CheckpointWrapper(
        #     nn.Sequential(
        #         nn.Conv2d(input_channels, n5x5_reduce, kernel_size=1),
        #         nn.BatchNorm2d(n5x5_reduce),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(n5x5_reduce, n5x5, kernel_size=3, padding=1),
        #         nn.BatchNorm2d(n5x5, n5x5),
        #         nn.ReLU(inplace=True),
        #         nn.Conv2d(n5x5, n5x5, kernel_size=3, padding=1),
        #         nn.BatchNorm2d(n5x5),
        #         nn.ReLU(inplace=True)
        #     )
        #     , "seq_b3"
        # )

        # #3x3pooling -> 1x1conv
        # #same conv
        # self.b4 = CheckpointWrapper(
        #     nn.Sequential(
        #         nn.MaxPool2d(3, stride=1, padding=1),
        #         nn.Conv2d(input_channels, pool_proj, kernel_size=1),
        #         nn.BatchNorm2d(pool_proj),
        #         nn.ReLU(inplace=True)
        #     )
        #     , "seq_b4"
        # )

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class GoogleNet(nn.Module):

    def __init__(self, num_class=100, offload_blocks=0):
        super().__init__()
        self.offload_blocks = offload_blocks
        self.offloader = SavedTensorOffloader()
        self._offload_tracked = None
        self.prelayer = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )

        #although we only use 1 conv layer as prelayer,
        #we still use name a3, b3.......
        self.a3 = Inception(192, 64, 96, 128, 16, 32, 32)
        self.b3 = Inception(256, 128, 128, 192, 32, 96, 64)

        ##"""In general, an Inception network is a network consisting of
        ##modules of the above type stacked upon each other, with occasional
        ##max-pooling layers with stride 2 to halve the resolution of the
        ##grid"""
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.a4 = Inception(480, 192, 96, 208, 16, 48, 64)
        self.b4 = Inception(512, 160, 112, 224, 24, 64, 64)
        self.c4 = Inception(512, 128, 128, 256, 24, 64, 64)
        self.d4 = Inception(512, 112, 144, 288, 32, 64, 64)
        self.e4 = Inception(528, 256, 160, 320, 32, 128, 128)

        self.a5 = Inception(832, 256, 160, 320, 32, 128, 128)
        self.b5 = Inception(832, 384, 192, 384, 48, 128, 128)

        #input feature size: 8*8*1024
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout2d(p=0.4)
        self.linear = nn.Linear(1024, num_class)

    def units(self):
        """Stem, max pools and inception modules in forward order, head."""
        return [self.prelayer, self.maxpool, self.a3, self.b3, self.maxpool,
                self.a4, self.b4, self.c4, self.d4, self.e4, self.maxpool,
                self.a5, self.b5, self._head]

    def _head(self, x):
        #"""It was found that a move from fully connected layers to
        #average pooling improved the top-1 accuracy by about 0.6%,
        #however the use of dropout remained essential even after
        #removing the fully connected layers."""
        x = self.avgpool(x)
        x = self.dropout(x)
        x = x.view(x.size()[0], -1)
        return self.linear(x)

    def forward(self, x):
        device = self.linear.weight.device
        if self._offload_tracked != device:  # parameter storages move with .to()
            self.offloader.track_params(self)
            self._offload_tracked = device
        for i, unit in enumerate(self.units()):
            ctx = self.offloader.group(i) if i < self.offload_blocks else contextlib.nullcontext()
            with ctx:
                x = unit(x)
        return x

def googlenet(num_classes=100, offload_blocks=None):
    return GoogleNet(num_class=num_classes,
                     offload_blocks=DEFAULT_OFFLOAD_BLOCKS if offload_blocks is None else offload_blocks)
