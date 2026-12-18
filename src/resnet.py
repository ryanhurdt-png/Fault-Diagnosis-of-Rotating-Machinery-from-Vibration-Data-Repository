"""1D residual networks (ResNet) for the professor's suggestion: compare against the plain CNN.

Same input (one z-scored 2048-sample window) and same first layer as src/cnn.py, then
residual blocks instead of plain conv blocks:

    stem:   Conv1d(1->C0, kernel 64, stride 8) -> BN -> ReLU -> MaxPool(2)      (C0 x 128)
    block:  out = ReLU( F(x) + S(x) )
            F(x) = BN(Conv3(ReLU(BN(Conv3(x, stride)))))   two 3-tap convolutions
            S(x) = x                    if the shape is unchanged (identity skip)
                 = BN(Conv1x1(x, stride)) if channels or length change (projection skip)
    head:   global average pool -> dropout -> linear

Why the skip helps (He et al. 2016): dy/dx = I + dF/dx, so the gradient always has a direct
path back to early layers, and a block only has to learn a correction F(x) to the identity.
skip=False gives the same network without skip connections ("plain"), to show what the skip does.

Variants (VARIANTS below):
    resnet_s  ~25k params: 3 residual blocks, about the CNN's size (22k; fair comparison)
    resnet_d  ~171k params: 8 residual blocks (4 stages x 2), 17 conv layers, ResNet-18-style
    plain_d   resnet_d without skip connections (same layers, same parameter count minus
              the projection convs)

Run  python -I src/resnet.py  to print parameter counts and output shapes.
"""
from __future__ import annotations

import torch
from torch import nn

WINDOW = 2048


class ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1, skip: bool = True):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.relu = nn.ReLU()
        self.skip = skip
        self.proj = None
        if skip and (stride != 1 or c_in != c_out):     # projection skip so shapes match
            self.proj = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        if self.skip:
            f = f + (x if self.proj is None else self.proj(x))
        return self.relu(f)


class ResNet1D(nn.Module):
    def __init__(self, n_classes: int = 10, stem: int = 16, stages: tuple = ((24, 2), (32, 2), (48, 2)),
                 blocks_per_stage: int = 1, skip: bool = True, dropout: float = 0.3):
        """stages: (channels, stride) per stage; each stage has `blocks_per_stage` blocks,
        the first one with the stage's stride."""
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, stem, 64, stride=8, padding=28, bias=False),
                                  nn.BatchNorm1d(stem), nn.ReLU(), nn.MaxPool1d(2))
        layers, c = [], stem
        for ch, stride in stages:
            for b in range(blocks_per_stage):
                layers.append(ResBlock1D(c, ch, stride if b == 0 else 1, skip))
                c = ch
        self.blocks = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.gap(self.blocks(self.stem(x))).squeeze(-1)
        return self.fc(self.drop(x))


VARIANTS = {
    "resnet_s": dict(stem=16, stages=((24, 2), (32, 2), (48, 2)), blocks_per_stage=1, skip=True),
    "resnet_d": dict(stem=32, stages=((32, 1), (48, 2), (64, 2), (80, 2)), blocks_per_stage=2, skip=True),
    "plain_d": dict(stem=32, stages=((32, 1), (48, 2), (64, 2), (80, 2)), blocks_per_stage=2, skip=False),
}
LABEL = {"resnet_s": "ResNet-S", "resnet_d": "ResNet-D", "plain_d": "Plain-D"}


def make(variant: str, n_classes: int) -> ResNet1D:
    return ResNet1D(n_classes, **VARIANTS[variant])


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    for v in VARIANTS:
        m = make(v, 10)
        h = m.stem(torch.zeros(1, 1, WINDOW))
        shapes = [tuple(h.shape[1:])]
        for blk in m.blocks:
            h = blk(h)
            shapes.append(tuple(h.shape[1:]))
        convs = sum(isinstance(x, nn.Conv1d) and x.kernel_size[0] > 1 for x in m.modules())
        print(f"{LABEL[v]:<9} {n_params(m):>7,} params (10 classes), {convs} conv layers (excl. 1x1), "
              f"stem -> {shapes[0]}, blocks -> {' '.join(f'{c}x{l}' for c, l in shapes[1:])}")
