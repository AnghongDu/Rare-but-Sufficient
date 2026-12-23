"""Segmentation readers for physically selected native feature maps."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _block(inputs: int, outputs: int, kernel: int = 3, stride: int = 1):
    groups = next(g for g in range(min(8, outputs), 0, -1) if outputs % g == 0)
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.GroupNorm(groups, outputs, eps=1e-5),
        nn.GELU(),
    )


class UNet(nn.Module):
    """Width-64 U-Net with a native-channel input stem."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.in_channels = in_channels
        self.stem = _block(in_channels, 64, kernel=1)
        self.encoder0 = nn.Sequential(_block(64, 64), _block(64, 64))
        self.down1 = _block(64, 128, stride=2)
        self.encoder1 = nn.Sequential(_block(128, 128), _block(128, 128))
        self.down2 = _block(128, 256, stride=2)
        self.bottleneck = nn.Sequential(_block(256, 256), _block(256, 256))
        self.decoder1 = nn.Sequential(_block(384, 128), _block(128, 128))
        self.decoder0 = nn.Sequential(_block(192, 64), _block(64, 64))
        self.output = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        skip0 = self.encoder0(self.stem(features))
        skip1 = self.encoder1(self.down1(skip0))
        value = self.bottleneck(self.down2(skip1))
        value = F.interpolate(value, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        value = self.decoder1(torch.cat((value, skip1), dim=1))
        value = F.interpolate(value, size=skip0.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.decoder0(torch.cat((value, skip0), dim=1)))


class PointwiseMLP(nn.Module):
    """Four width-400 layers applied independently at every spatial position."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.in_channels = in_channels
        layers = []
        width = in_channels
        for _ in range(4):
            layers += [nn.Linear(width, 400), nn.LayerNorm(400), nn.GELU(), nn.Dropout(0.1)]
            width = 400
        self.network = nn.Sequential(*layers, nn.Linear(width, num_classes))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        value = self.network(features.permute(0, 2, 3, 1).contiguous())
        return value.permute(0, 3, 1, 2).contiguous()


def build_reader(name: str, in_channels: int, num_classes: int) -> nn.Module:
    if in_channels < 1 or num_classes < 2:
        raise ValueError("A reader needs input channels and at least two classes.")
    if name == "unet":
        return UNet(in_channels, num_classes)
    if name == "mlp":
        return PointwiseMLP(in_channels, num_classes)
    raise ValueError(f"Unknown reader: {name}")
