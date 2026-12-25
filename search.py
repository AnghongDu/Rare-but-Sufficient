"""Patience-annealed backward feature elimination (PA-BFE)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from train import predict

Support = tuple[int, ...]


def _development_loss(trainer, model, indices, mean, knockout=None):
    """Pool weighted cross-entropy and soft Dice across the entire split."""
    weights = trainer.weights.cpu().double()
    ce = weight_sum = 0.0
    hits, predicted, actual = torch.zeros(3, len(weights) - 1, dtype=torch.float64)
    n = len(trainer.val[0])
    for start in range(0, n, 16):
        rows = np.arange(start, min(start + 16, n))
        logits, labels = predict(model, trainer.val, rows, indices, mean, knockout)
        flat = logits.movedim(1, -1).reshape(-1, len(weights)).cpu().double()
        labels = labels.flatten().cpu()
        log_p = flat.log_softmax(1)
        pixel_weights = weights[labels]
        ce -= (log_p.gather(1, labels[:, None]).squeeze(1) * pixel_weights).sum().item()
        weight_sum += pixel_weights.sum().item()
        probs = log_p.exp()[:, 1:]
        target = F.one_hot(labels, len(weights)).double()[:, 1:]
        hits += (probs * target).sum(0)
        predicted += probs.sum(0)
        actual += target.sum(0)
    dice = (2 * hits + 1e-6) / (predicted + actual + 1e-6)
    return ce / weight_sum + 1 - dice.mean().item()


@torch.inference_mode()
def rank_knockouts(trainer, model, candidate):
    """Use the current decoder and its input order. Break ties by native index."""
    model.eval()
    indices = np.asarray(list(candidate))
    mean = torch.from_numpy(trainer.mean[indices]).to(trainer.device)
    baseline = _development_loss(trainer, model, indices, mean)
    changes = [
        (_development_loss(trainer, model, indices, mean, pos) - baseline, channel)
        for pos, channel in enumerate(indices.tolist())
    ]
    return tuple(channel for _, channel in sorted(changes))


@dataclass(frozen=True)
class SearchResult:
    support: Support
    score: float
    candidate_checks: int
    failed_single_deletions: Support


def coarse_sizes(channels: int) -> tuple[int, ...]:
    sizes = []
    while channels >= 4:
        channels //= 2
        sizes.append(channels)
    return tuple(sizes)


def search(
    initial_support: Sequence[int],
    evaluate: Callable[[Support], float],
    rank: Callable[[Support], Sequence[int]],
    floor: float,
) -> SearchResult:
    """Run PA-BFE with externally supplied training and ranking callbacks.

    evaluate(support) returns fresh-decoder development Dice. rank(support)
    uses the accepted parent's decoder. The ACDC floor is Full Dice minus 0.02.
    """
    support = tuple(initial_support)
    if not support or len(set(support)) != len(support) or any(
        not isinstance(i, (int, np.integer)) or i < 0 for i in support
    ):
        raise ValueError("initial_support must contain distinct nonnegative channel indices")
    if not math.isfinite(floor):
        raise ValueError("floor must be finite")

    def score(candidate):
        value = float(evaluate(candidate))
        if not math.isfinite(value):
            raise ValueError("evaluate returned a nonfinite score")
        return value

    best = score(support)
    if best < floor:
        raise ValueError("initial support does not reach the development floor")

    checks = successes = 0
    size = 1
    patience = {1: 4}
    failed = []
    coarse = True
    while len(support) > 1:
        order = tuple(rank(support))
        if len(order) != len(support) or set(order) != set(support):
            raise ValueError("rank must return each current channel exactly once")

        def attempt(removed):
            nonlocal support, best, checks
            excluded = set(removed)
            candidate = tuple(i for i in support if i not in excluded)
            checks += 1
            value = score(candidate)
            if value < floor:
                return False
            support, best = candidate, value
            failed.clear()
            return True

        if coarse:
            if any(attempt(order[:k]) for k in coarse_sizes(len(support))):
                continue
            coarse = False

        # Stay in the local phase after exhausting the coarse schedule.
        while len(failed) < len(support):
            if size >= len(support):
                size, successes = len(support) - 1, 0
            expand = size + 1 < len(support) and successes >= patience.get(size, 2)
            width = size + 1 if expand else size
            removed = (next(i for i in order if i not in failed),) if width == 1 else order[:width]
            if attempt(removed):
                size = width
                successes = 1 if expand else successes + 1
                break
            successes = 0
            if width == 1:
                failed.append(removed[0])
            else:
                patience[width - 1] = 2 * patience.get(width - 1, 2)
                if not expand:
                    size = width // 2
        else:
            break
    return SearchResult(support, best, checks, tuple(failed))
