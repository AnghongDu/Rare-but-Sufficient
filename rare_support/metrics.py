"""Foreground Dice and weighted cross-entropy plus soft-Dice loss."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.nn import functional as F


def segmentation_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    foreground_classes: Sequence[int] | None = None,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """Pool foreground soft-Dice over the valid pixels in one mini-batch."""
    classes = tuple(foreground_classes or range(1, logits.shape[1]))
    flat_logits = logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1])
    flat_labels = labels.reshape(-1).long()
    if ignore_index is not None:
        valid = flat_labels != ignore_index
        flat_logits, flat_labels = flat_logits[valid], flat_labels[valid]
    if not flat_labels.numel():
        return logits.sum() * 0.0
    ce = F.cross_entropy(flat_logits, flat_labels, weight=weights)
    probability = flat_logits.softmax(dim=1)[:, classes]
    target = F.one_hot(flat_labels, logits.shape[1]).to(logits.dtype)[:, classes]
    intersection = (probability * target).sum(dim=0)
    denominator = probability.sum(dim=0) + target.sum(dim=0)
    return ce + 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()


class LossAccumulator:
    """Whole-split loss for knockout rankings, independent of inference batching."""

    def __init__(self, weights, foreground_classes, ignore_index=None):
        self.weights = torch.as_tensor(weights).detach().double().cpu()
        self.classes = tuple(foreground_classes)
        self.ignore_index = ignore_index
        self.ce_numerator = 0.0
        self.ce_denominator = 0.0
        self.intersection = torch.zeros(len(self.classes), dtype=torch.float64)
        self.probability_sum = torch.zeros_like(self.intersection)
        self.target_sum = torch.zeros_like(self.intersection)

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        count = logits.shape[1]
        flat_logits = logits.detach().double().permute(0, 2, 3, 1).reshape(-1, count).cpu()
        flat_labels = labels.detach().long().reshape(-1).cpu()
        if self.ignore_index is not None:
            valid = flat_labels != self.ignore_index
            flat_logits, flat_labels = flat_logits[valid], flat_labels[valid]
        if not flat_labels.numel():
            return
        log_probability = flat_logits.log_softmax(dim=1)
        sample_weights = self.weights[flat_labels]
        self.ce_numerator += float((-log_probability.gather(1, flat_labels[:, None]).squeeze(1) * sample_weights).sum())
        self.ce_denominator += float(sample_weights.sum())
        probability = log_probability.exp()[:, self.classes]
        target = F.one_hot(flat_labels, count).double()[:, self.classes]
        self.intersection += (probability * target).sum(dim=0)
        self.probability_sum += probability.sum(dim=0)
        self.target_sum += target.sum(dim=0)

    def value(self) -> float:
        if self.ce_denominator == 0:
            raise ValueError("The evaluation split contains no supervised pixels.")
        dice = (2.0 * self.intersection + 1e-6) / (self.probability_sum + self.target_sum + 1e-6)
        return self.ce_numerator / self.ce_denominator + 1.0 - float(dice.mean())


class DiceAccumulator:
    """Image-equal medical Dice or whole-split foreground-class Dice."""

    def __init__(self, foreground_classes, aggregation="image", ignore_index=None):
        self.classes = tuple(foreground_classes)
        if not self.classes or aggregation not in {"image", "pooled"}:
            raise ValueError("Choose foreground classes and image or pooled Dice.")
        self.aggregation = aggregation
        self.ignore_index = ignore_index
        if aggregation == "image":
            self.image_sum = 0.0
            self.image_count = 0
        else:
            self.intersection = np.zeros(len(self.classes), dtype=np.int64)
            self.denominator = np.zeros_like(self.intersection)

    def update(self, prediction, target):
        if prediction.shape != target.shape or prediction.ndim != 3:
            raise ValueError("Dice expects aligned [N,H,W] predictions and labels.")
        valid = np.ones(target.shape, dtype=bool) if self.ignore_index is None else target != self.ignore_index
        if self.aggregation == "pooled":
            pred, truth = prediction[valid], target[valid]
            n = max(self.classes) + 1
            indices = list(self.classes)
            hits = pred[pred == truth]
            self.intersection += np.bincount(hits, minlength=n)[indices]
            self.denominator += np.bincount(pred, minlength=n)[indices] + np.bincount(truth, minlength=n)[indices]
            return

        scores = np.zeros(len(target), dtype=np.float64)
        for class_id in self.classes:
            pred, truth = (prediction == class_id) & valid, (target == class_id) & valid
            intersection = (pred & truth).sum(axis=(1, 2))
            denominator = pred.sum(axis=(1, 2)) + truth.sum(axis=(1, 2))
            scores += np.divide(2.0 * intersection, denominator, out=np.ones(len(target)), where=denominator != 0)
        keep = valid.any(axis=(1, 2))
        self.image_sum += float((scores[keep] / len(self.classes)).sum())
        self.image_count += int(keep.sum())

    def value(self) -> float:
        if self.aggregation == "image":
            if not self.image_count:
                raise ValueError("The evaluation split contains no valid images.")
            return self.image_sum / self.image_count
        present = self.denominator > 0
        if not present.any():
            raise ValueError("The evaluation split contains no evaluated foreground.")
        return float(np.mean(2.0 * self.intersection[present] / self.denominator[present]))
