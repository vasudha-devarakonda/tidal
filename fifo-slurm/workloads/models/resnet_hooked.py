"""resnet in pytorch, with saved-tensor offloading (saved_tensors_hooks): static_hook.

Copy of resnet.py. Differences: ResNet takes `offload_blocks`; its forward runs
the stem, every residual block and the head as a sequence of units, and wraps
the first `offload_blocks` units in a SavedTensorOffloader group
(../saved_tensor_offload.py): what autograd saves there goes to pinned CPU
memory in the forward pass and comes back for backward. The model, its
parameters and its math are those of resnet.py. Same design as
~/pytorch-2.3.0/experiments/cnn/models/resnet_hooked.py.
"""

import torch
torch.manual_seed(seed=42)
import torch.nn as nn

import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from saved_tensor_offload import SavedTensorOffloader  # noqa: E402

# Units offloaded by default (stem = unit 0, blocks 1..50, head = 51 for
# resnet152): the fraction of the RTX 6000 pair-experiment copy
# (~/pytorch-2.3.0/experiments/cnn/models/resnet_hooked.py: 9 of 52 units).
DEFAULT_OFFLOAD_BLOCKS = {"resnet152": 9}
import torch.utils.checkpoint as checkpoint

class CheckpointWrapper(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        print(f"Checkpointing module {self.module.__class__.__name__}")

    def forward(self, *inputs):
        def forward_fn(*inputs):
            return self.module(*inputs)
        return torch.utils.checkpoint.checkpoint(forward_fn, *inputs, use_reentrant=True)

class BasicBlock(nn.Module):
    """Basic Block for resnet 18 and resnet 34

    """

    #BasicBlock and BottleNeck block
    #have different output size
    #we use class attribute expansion
    #to distinct
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        #residual function
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        )

        #shortcut
        self.shortcut = nn.Sequential()

        #the shortcut output dimension is not the same with residual function
        #use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=False)(self.residual_function(x) + self.shortcut(x))

class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers

    """
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, stride=stride, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels * BottleNeck.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * BottleNeck.expansion),
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * BottleNeck.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BottleNeck.expansion, stride=stride, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels * BottleNeck.expansion)
            )

    def forward(self, x):
        # return nn.ReLU(inplace=False)(self.residual_function(x) + self.shortcut(x))
        x1 = self.residual_function(x)
        # x1 = checkpoint.checkpoint(self.residual_function[0], x, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[1], x1, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[2], x1, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[3], x1, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[4], x1, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[5], x1, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[6], x1, use_reentrant=True)
        # x1 = checkpoint.checkpoint(self.residual_function[7], x1, use_reentrant=True)
        
        x2 = self.shortcut(x)
        # x2 = checkpoint.checkpoint(self.shortcut[0], x, use_reentrant=True)
        # x2 = checkpoint.checkpoint(self.shortcut[1], x2, use_reentrant=True)
        
        return nn.ReLU(inplace=False)(x1 + x2)

class ResNet(nn.Module):

    def __init__(self, block, num_block, num_classes=100, offload_blocks=0):
        super().__init__()
        self.offload_blocks = offload_blocks
        self.offloader = SavedTensorOffloader()
        self._offload_tracked = None

        self.in_channels = 64

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False))
        #we use a different inputsize than the original paper
        #so conv2_x's stride is 1
        self.conv2_x = self._make_layer(block, 64, num_block[0], 1)
        self.conv3_x = self._make_layer(block, 128, num_block[1], 2)
        self.conv4_x = self._make_layer(block, 256, num_block[2], 2)
        self.conv5_x = self._make_layer(block, 512, num_block[3], 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """make resnet layers(by layer i didnt mean this 'layer' was the
        same as a neuron netowork layer, ex. conv layer), one layer may
        contain more than one residual block

        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer

        Return:
            return a resnet layer
        """

        # we have num_block blocks per layer, the first block
        # could be 1 or 2, other blocks would always be 1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def units(self):
        """Stem, every residual block in order, head (avg pool + fc)."""
        return [self.conv1, *self.conv2_x, *self.conv3_x, *self.conv4_x, *self.conv5_x, self._head]

    def _head(self, output):
        output = self.avg_pool(output)
        output = output.view(output.size(0), -1)
        return self.fc(output)

    def forward(self, x):
        device = self.fc.weight.device
        if self._offload_tracked != device:  # parameter storages move with .to()
            self.offloader.track_params(self)
            self._offload_tracked = device
        output = x
        for i, unit in enumerate(self.units()):
            ctx = self.offloader.group(i) if i < self.offload_blocks else contextlib.nullcontext()
            with ctx:
                output = unit(output)
        return output


def _offload(name, offload_blocks):
    """offload_blocks if given, else the default for this network (0: none)."""
    if offload_blocks is not None:
        return offload_blocks
    return DEFAULT_OFFLOAD_BLOCKS.get(name) or 0

def resnet18(num_classes=100, offload_blocks=None):
    """ return a ResNet 18 object
    """
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes,
                  offload_blocks=_offload("resnet18", offload_blocks))

def resnet34(num_classes=100, offload_blocks=None):
    """ return a ResNet 34 object
    """
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes,
                  offload_blocks=_offload("resnet34", offload_blocks))

def resnet50(num_classes=100, offload_blocks=None):
    """ return a ResNet 50 object
    """
    return ResNet(BottleNeck, [3, 4, 6, 3], num_classes=num_classes,
                  offload_blocks=_offload("resnet50", offload_blocks))

def resnet101(num_classes=100, offload_blocks=None):
    """ return a ResNet 101 object
    """
    return ResNet(BottleNeck, [3, 4, 23, 3], num_classes=num_classes,
                  offload_blocks=_offload("resnet101", offload_blocks))

def resnet152(num_classes=100, offload_blocks=None):
    """ return a ResNet 152 object
    """
    return ResNet(BottleNeck, [3, 8, 36, 3], num_classes=num_classes,
                  offload_blocks=_offload("resnet152", offload_blocks))


