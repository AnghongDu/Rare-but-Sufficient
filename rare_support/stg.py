"""Dense-STG proposals for the initial support of PA-BFE."""
from __future__ import annotations

import math

import torch
from torch import nn

from .models import build_reader


class StochasticGates(nn.Module):
    """One gate per native channel, shared across the batch and spatial grid."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((channels,), 0.5))

    def forward(self, features):
        values = self.alpha
        if self.training:
            values = values + 0.5 * torch.randn_like(values)
        return features * values.clamp(0, 1)[None, :, None, None]

    def expected_l0(self):
        return (0.5 * (1 + torch.erf(self.alpha / (0.5 * math.sqrt(2))))).sum()

    def support(self) -> list[int]:
        return (self.alpha.detach().clamp(0, 1) >= 0.5).nonzero().flatten().tolist()


class GateWrapper(nn.Module):
    def __init__(self, reader):
        super().__init__()
        self.gates = StochasticGates(reader.in_channels)
        self.reader = reader

    def forward(self, features):
        return self.reader(self.gates(features))


def propose(trainer, regularization: float) -> list[int]:
    """Train gates with the common reader loop and return native indices.

    The caller confirms this proposal with a fresh ungated reader before
    using it as the starting support for PA-BFE.
    """
    if not math.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")

    def factory(in_channels, num_classes):
        return GateWrapper(build_reader(trainer.config.reader, in_channels, num_classes))

    result = trainer.train(
        range(trainer.num_channels),
        model_factory=factory,
        penalty=lambda model: regularization * model.gates.expected_l0(),
    )
    return result.model.gates.support()
