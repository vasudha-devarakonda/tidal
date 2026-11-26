"""ViT with PatchDropout for CIFAR (32x32 input).

PatchDropout (Liu et al., 2023): during training, keep only a random subset
of patch tokens (the class token is always kept). Evaluation uses all patches.

Default size is ViT-Base (768 dim, 12 layers, 12 heads) with 4x4 patches,
so a 32x32 image gives 64 patches; keep_rate=0.5 keeps 32 of them.
"""
import torch
import torch.nn as nn


class PatchDropoutViT(nn.Module):
    def __init__(self, num_classes=100, image_size=32, patch_size=4, dim=768,
                 depth=12, heads=12, mlp_ratio=4, keep_rate=0.5, dropout=0.0):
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

    def patch_dropout(self, x):
        """x: (B, N, D) patch tokens -> (B, keep, D) random subset per sample."""
        B, N, D = x.shape
        keep = max(1, int(N * self.keep_rate))
        idx = torch.rand(B, N, device=x.device).argsort(dim=1)[:, :keep]
        return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)        # (B, N, D)
        x = x + self.pos_embed[:, 1:]
        if self.training and self.keep_rate < 1:
            x = self.patch_dropout(x)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(x.shape[0], -1, -1)
        x = self.encoder(torch.cat([cls, x], dim=1))
        return self.head(self.norm(x[:, 0]))


def patchdropout(num_classes=100):
    return PatchDropoutViT(num_classes=num_classes)
