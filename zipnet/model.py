"""Network no. 1 (PyTorch, training only): a fully convolutional ResNet, so one set of weights runs on any
grid size. One forward pass per grid gives, for every cell, the probability that the path goes right and the
probability that it goes down. Plain 3x3 convolutions: 25 of them see 51 cells across, enough for 10x10
(dilated convolutions were 17x slower on our AMD GPU with MIOpen, so they were dropped)."""
import torch
import torch.nn as nn

from .features import C_IN


class Block(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(x + self.b2(self.c2(y)))


class PathNet(nn.Module):
    def __init__(self, ch=64, blocks=12, dilations=(1,)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(C_IN, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.body = nn.Sequential(*[Block(ch, dilations[i % len(dilations)]) for i in range(blocks)])
        self.head = nn.Conv2d(ch, 2, 1)
        self.config = {"ch": ch, "blocks": blocks, "dilations": list(dilations)}

    def forward(self, x):
        """(B, C_IN, H, W) -> logits (B, 2, H, W): path goes right, path goes down."""
        return self.head(self.body(self.stem(x)))
