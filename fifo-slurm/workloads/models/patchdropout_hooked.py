"""ViT with PatchDropout, with saved-tensor offloading (saved_tensors_hooks): static_hook.

Copy of patchdropout.py. Differences: PatchDropoutViT takes `offload_blocks`;
its forward runs the network as a sequence of units and wraps the first
`offload_blocks` units in a SavedTensorOffloader group
(../saved_tensor_offload.py): what autograd saves there goes to pinned CPU
memory in the forward pass and comes back for backward.

Units (14): the embedding (patch embedding, position embedding, patch dropout,
class token), the 12 transformer encoder layers, the head (norm + linear on the
class token). The encoder's layers are called one by one, as
nn.TransformerEncoder does in training (no mask, no final norm), so the model,
its parameters (same names: encoder.layers.<i>.*) and its math are those of
patchdropout.py.

Default: 2 of 14 units (the embedding and the first layer), a fraction close to
the RTX 6000 pair-experiment copies' (resnet152 9 of 52, googlenet 1 of 14).
"""
import contextlib
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from saved_tensor_offload import SavedTensorOffloader  # noqa: E402

DEFAULT_OFFLOAD_BLOCKS = 2


class PatchDropoutViT(nn.Module):
    def __init__(self, num_classes=100, image_size=32, patch_size=4, dim=768,
                 depth=12, heads=12, mlp_ratio=4, keep_rate=0.5, dropout=0.0, offload_blocks=0):
        super().__init__()
        self.keep_rate = keep_rate
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * mlp_ratio, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.offload_blocks = offload_blocks
        self.offloader = SavedTensorOffloader()
        self._offload_tracked = None

    def patch_dropout(self, x):
        """x: (B, N, D) patch tokens -> (B, keep, D) random subset per sample."""
        B, N, D = x.shape
        keep = max(1, int(N * self.keep_rate))
        idx = torch.rand(B, N, device=x.device).argsort(dim=1)[:, :keep]
        return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))

    def _embed(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)        # (B, N, D)
        x = x + self.pos_embed[:, 1:]
        if self.training and self.keep_rate < 1:
            x = self.patch_dropout(x)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
        return torch.cat([cls, x], dim=1)

    def _head(self, x):
        return self.head(self.norm(x[:, 0]))

    def units(self):
        """Embedding, the encoder's layers in order, head."""
        return [self._embed, *self.encoder.layers, self._head]

    def forward(self, x):
        device = self.head.weight.device
        if self._offload_tracked != device:  # parameter storages move with .to()
            self.offloader.track_params(self)
            self._offload_tracked = device
        for i, unit in enumerate(self.units()):
            ctx = self.offloader.group(i) if i < self.offload_blocks else contextlib.nullcontext()
            with ctx:
                x = unit(x)
        return x


def patchdropout(num_classes=100, offload_blocks=None):
    return PatchDropoutViT(num_classes=num_classes,
                           offload_blocks=DEFAULT_OFFLOAD_BLOCKS if offload_blocks is None else offload_blocks)
