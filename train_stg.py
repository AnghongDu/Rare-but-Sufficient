"""Train a Dense-STG selector on frozen features."""

import math

import numpy as np
import torch
from torch import nn

from models import UNet
from train import Trainer


class DenseSTG(nn.Module):
    def __init__(self, inputs, classes, seed, decoder=UNet):
        super().__init__()
        self.reader = decoder(inputs, classes)
        self.alpha = nn.Parameter(torch.full((inputs,), 0.5))
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def forward(self, x):
        gates = self.alpha
        if self.training:
            noise = torch.randn(gates.shape, generator=self.rng, device="cpu")
            gates = gates + 0.5 * noise.to(gates)
        return self.reader(x * gates.clamp(0, 1)[None, :, None, None])

    def expected_l0(self):
        return (0.5 * (1 + torch.erf((self.alpha / 0.5) / math.sqrt(2)))).sum()

    def support(self):
        return tuple(torch.where(self.alpha >= 0.5)[0].tolist())


def train_stg(trainer, *, decoder=UNet, regularization=1e-3, seed=1701, output_path=None):
    """Return the final model. The optional checkpoint stores best and final_gates."""
    torch.manual_seed(seed)
    inputs = len(trainer.mean)
    model = DenseSTG(inputs, len(trainer.weights), seed, decoder)
    best = trainer.fit(model, np.arange(inputs), seed,
                       penalty=lambda net: regularization * net.expected_l0())
    if output_path is not None:
        final_gates = model.alpha.detach().clamp(0, 1).cpu()
        torch.save({"best": best, "final_gates": final_gates, "decoder": decoder.__name__},
                   output_path)
    return model.eval()


if __name__ == "__main__":
    train_stg(Trainer(), output_path="stg.pt")
