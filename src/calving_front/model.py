"""A compact U-Net (Ronneberger et al., 2015) for zone segmentation."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """U-Net with configurable width and depth.

    Input height and width must be divisible by ``2 ** depth``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.depth = depth
        chs = [base_channels * 2**i for i in range(depth + 1)]

        self.encoders = nn.ModuleList()
        prev = in_channels
        for c in chs[:-1]:
            self.encoders.append(ConvBlock(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(chs[-2], chs[-1], dropout)

        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c_high, c_low in zip(reversed(chs[1:]), reversed(chs[:-1])):
            self.upsamplers.append(nn.ConvTranspose2d(c_high, c_low, 2, stride=2))
            self.decoders.append(ConvBlock(c_low * 2, c_low))

        self.head = nn.Conv2d(chs[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)


def build_model(cfg: dict) -> UNet:
    m = cfg["model"]
    return UNet(
        in_channels=m["in_channels"],
        num_classes=m["num_classes"],
        base_channels=m["base_channels"],
        depth=m["depth"],
        dropout=m.get("dropout", 0.0),
    )
