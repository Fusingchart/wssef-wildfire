"""U-Net for next-step fire spread, and the losses that make it trainable.

Roughly 0.15% of cells are positive. Plain BCE reaches 99.85% accuracy by
predicting all zeros, so the loss is a weighted BCE (recall pressure) plus a
soft-Dice term (overlap pressure, and it does not care about the huge negative
class). The head bias is initialised to the base rate so training does not
begin by having to climb out of a confidently-wrong prior.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        g = max(1, min(groups, cout))
        while cout % g:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g, cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g, cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SpreadUNet(nn.Module):
    def __init__(self, in_ch: int = 17, base: int = 32, dropout: float = 0.1,
                 prior: float | None = 0.0015):
        super().__init__()
        self.e1, self.e2 = Block(in_ch, base), Block(base, base * 2)
        self.e3, self.e4 = Block(base * 2, base * 4), Block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bott = Block(base * 8, base * 16)
        self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.d4 = Block(base * 16, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.d3 = Block(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.d2 = Block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.d1 = Block(base * 2, base)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(base, 1, 1)
        if prior is not None:
            nn.init.constant_(self.head.bias, math.log(prior / (1 - prior)))

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.bott(self.pool(e4))
        d4 = self.d4(torch.cat([self.u4(b), e4], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(self.drop(d1))


def soft_dice(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (1 - num / den).mean()


class SpreadLoss(nn.Module):
    def __init__(self, pos_weight: float = 25.0, dice_weight: float = 0.5):
        super().__init__()
        self.pw = pos_weight
        self.dw = dice_weight

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(
            logits, target,
            pos_weight=torch.tensor(self.pw, device=logits.device))
        return (1 - self.dw) * bce + self.dw * soft_dice(logits, target)
