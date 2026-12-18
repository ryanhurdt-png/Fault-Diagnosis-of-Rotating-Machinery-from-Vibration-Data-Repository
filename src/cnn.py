"""1D CNN for bearing fault diagnosis (step 2).

Input: one z-scored 2048-sample window (12 kHz, 0.17 s). Four conv blocks,
then global average pooling and one linear layer that votes on the class.

    block1: Conv1d(1->16, kernel 64, stride 8)  wide first filter = "tick detector"
    block2-4: Conv1d(k=3)                        patterns of ticks (rhythm)
    each block: conv -> batch-norm -> ReLU -> max-pool(2)
    gap: average over time -> one number per filter
    fc: 64 numbers -> class scores

Run  python -I src/cnn.py  to print the output shape after every layer.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn

WINDOW = 2048


def conv_block(c_in: int, c_out: int, kernel: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(OrderedDict(
        conv=nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=(kernel - stride) // 2 if stride > 1 else kernel // 2),
        bn=nn.BatchNorm1d(c_out),
        relu=nn.ReLU(),
        pool=nn.MaxPool1d(2),
    ))


class BearingCNN(nn.Module):
    def __init__(self, n_classes: int = 10, dropout: float = 0.3, width: float = 1.0):
        """width scales the number of filters in every block (1.0 = 16/32/64/64).
        Used only by the model-size study; everything else uses width 1."""
        super().__init__()
        c1, c2, c3, c4 = (max(2, round(c * width)) for c in (16, 32, 64, 64))
        self.block1 = conv_block(1, c1, kernel=64, stride=8)
        self.block2 = conv_block(c1, c2, kernel=3)
        self.block3 = conv_block(c2, c3, kernel=3)
        self.block4 = conv_block(c3, c4, kernel=3)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:          # (batch, 2048) -> (batch, 1, 2048)
            x = x.unsqueeze(1)
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = self.gap(x).squeeze(-1)  # (batch, 64)
        return self.fc(self.drop(x))


def layer_shapes(model: nn.Module | None = None) -> list[tuple[str, tuple[int, ...]]]:
    """(layer name, output shape without batch dim) for every leaf layer."""
    model = model or BearingCNN()
    shapes = [("input", (1, WINDOW))]
    hooks = [m.register_forward_hook(lambda m, i, o, n=name: shapes.append((n, tuple(o.shape[1:]))))
             for name, m in model.named_modules() if len(list(m.children())) == 0]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, WINDOW))
    for h in hooks:
        h.remove()
    return shapes


if __name__ == "__main__":
    for n_classes in (10, 4):
        m = BearingCNN(n_classes)
        print(f"BearingCNN(n_classes={n_classes}): {sum(p.numel() for p in m.parameters()):,} parameters")
    for name, shape in layer_shapes(BearingCNN(4)):
        print(f"  {name:<14} {' x '.join(map(str, shape))}")
