"""Fresh-reader training and development-loss knockout rankings."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import random
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import DiceAccumulator, LossAccumulator, segmentation_loss
from .models import build_reader


@dataclass
class TrainingConfig:
    num_classes: int
    reader: str = "unet"
    metric: str = "image"
    foreground_classes: tuple[int, ...] | None = None
    ignore_index: int | None = None
    steps: int = 20_000
    batch_size: int = 8
    validation_batch_size: int = 16
    eval_interval: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 200
    minimum_lr: float = 1e-6
    gradient_clip: float = 1.0
    seed: int = 17

    def __post_init__(self):
        if self.num_classes < 2 or min(self.steps, self.batch_size, self.validation_batch_size, self.eval_interval) < 1:
            raise ValueError("Set at least two classes and positive training/evaluation sizes.")
        if self.metric not in {"image", "pooled"}:
            raise ValueError("metric must be image or pooled")
        if self.learning_rate <= 0 or self.minimum_lr < 0 or self.weight_decay < 0 or self.warmup_steps < 0:
            raise ValueError("Use a positive learning rate and nonnegative schedule settings.")
        if self.foreground_classes is None:
            self.foreground_classes = tuple(c for c in range(1, self.num_classes) if c != self.ignore_index)
        else:
            self.foreground_classes = tuple(self.foreground_classes)
        if not self.foreground_classes or any(c < 1 or c >= self.num_classes or c == self.ignore_index for c in self.foreground_classes):
            raise ValueError("Foreground classes must be supervised output-class indices.")

    @property
    def loss_classes(self):
        # A test-metric category subset does not change training supervision.
        return tuple(c for c in range(1, self.num_classes) if c != self.ignore_index)


@dataclass
class TrainingResult:
    score: float
    model: torch.nn.Module
    channels: tuple[int, ...]
    best_step: int


def save_checkpoint(result: TrainingResult, path, config: TrainingConfig, mean, class_weights):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": {name: value.detach().cpu() for name, value in result.model.state_dict().items()},
                "channels": list(result.channels), "config": asdict(config),
                "mean": torch.as_tensor(mean).cpu(), "class_weights": torch.as_tensor(class_weights).cpu(),
                "best_step": result.best_step, "score": result.score}, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = TrainingConfig(**payload["config"])
    channels = tuple(payload["channels"])
    model = build_reader(config.reader, len(channels), config.num_classes).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    result = TrainingResult(payload["score"], model, channels, payload["best_step"])
    return result, config, payload["mean"]


def _batch(split, indices, channels, mean, device):
    # Gather only retained maps, including when sampling images with replacement.
    rows = indices if isinstance(indices, slice) else indices[:, None]
    features = split.features[rows, channels]
    value = torch.from_numpy(np.array(features, dtype=np.float32, copy=True)).to(device)
    value -= mean[list(channels)].to(device)[None, :, None, None]
    labels = torch.from_numpy(np.array(split.labels[indices], dtype=np.int64, copy=True)).to(device)
    return value, labels


def _align(logits, labels):
    if logits.shape[-2:] != labels.shape[-2:]:
        logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
    return logits


@torch.inference_mode()
def evaluate_model(model, channels, split, mean, config, device="cpu", *, knockout=None, weights=None):
    """Compute hard Dice for evaluation or whole-split loss for one knockout."""
    model.eval()
    if knockout is None:
        metric = DiceAccumulator(config.foreground_classes, config.metric, config.ignore_index)
    else:
        metric = LossAccumulator(weights, config.loss_classes, config.ignore_index)
    batch_size = config.validation_batch_size
    for start in range(0, len(split), batch_size):
        value, labels = _batch(split, slice(start, start + batch_size), channels, mean, device)
        if knockout is not None:
            value[:, knockout] = 0.0
        logits = _align(model(value), labels)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Evaluation logits are non-finite.")
        if knockout is None:
            metric.update(logits.argmax(dim=1).cpu().numpy(), labels.cpu().numpy())
        else:
            metric.update(logits, labels)
    return metric.value()


def learning_rate_scale(step: int, config: TrainingConfig) -> float:
    if step < config.warmup_steps:
        return float(step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
    ratio = config.minimum_lr / config.learning_rate
    return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


class Trainer:
    def __init__(self, train, val, config: TrainingConfig, device="cpu"):
        self.train_split, self.val_split, self.config = train, val, config
        self.device = torch.device(device)
        if train.role != "train" or val.role != "val":
            raise ValueError("Reader fitting requires training and development splits.")
        if train.features.shape[1:] != val.features.shape[1:]:
            raise ValueError("Training and development feature shapes differ.")
        self.num_channels = train.num_channels
        self.mean = torch.from_numpy(self._training_mean())
        self.class_weights = torch.from_numpy(self._training_class_weights())

    def _training_mean(self):
        total = np.zeros(self.num_channels, dtype=np.float64)
        for start in range(0, len(self.train_split.features), 8):
            batch = np.asarray(self.train_split.features[start:start + 8])
            total += batch.sum(axis=(0, 2, 3), dtype=np.float64)
        denominator = len(self.train_split.features) * math.prod(self.train_split.features.shape[-2:])
        return (total / denominator).astype(np.float32)

    def _training_class_weights(self):
        counts = np.zeros(self.config.num_classes, dtype=np.int64)
        for start in range(0, len(self.train_split.labels), 64):
            labels = np.asarray(self.train_split.labels[start:start + 64]).reshape(-1)
            if self.config.ignore_index is not None:
                labels = labels[labels != self.config.ignore_index]
            if labels.size and (labels.min() < 0 or labels.max() >= self.config.num_classes):
                raise ValueError("Training labels exceed the configured output classes.")
            counts += np.bincount(labels.astype(np.int64), minlength=self.config.num_classes)
        if not counts.sum():
            raise ValueError("Training labels contain no supervised pixels.")
        weights = 1.0 / np.sqrt(np.maximum(counts, 1))
        supervised = np.ones(self.config.num_classes, dtype=bool)
        if self.config.ignore_index is not None and 0 <= self.config.ignore_index < self.config.num_classes:
            supervised[self.config.ignore_index] = False
        weights /= weights[supervised].mean()
        weights[~supervised] = 0.0
        return weights.astype(np.float32)

    def _channels(self, channels: Sequence[int]) -> tuple[int, ...]:
        values = tuple(sorted(channels))
        if not values or len(set(values)) != len(values) or min(values) < 0 or max(values) >= self.num_channels:
            raise ValueError("Select unique native channel indices within the feature width.")
        return values

    def rank(self, model, channels) -> tuple[int, ...]:
        """The shared baseline cancels when ordering knockout losses."""
        channels = self._channels(channels)
        losses = [(evaluate_model(model, channels, self.val_split, self.mean, self.config,
                                  self.device, knockout=i, weights=self.class_weights), channel)
                  for i, channel in enumerate(channels)]
        return tuple(channel for _, channel in sorted(losses))

    def train(self, channels, output_path=None, *, model_factory=None, penalty=None) -> TrainingResult:
        config, channels = self.config, self._channels(channels)
        seed = config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = (build_reader(config.reader, len(channels), config.num_classes) if model_factory is None
                 else model_factory(len(channels), config.num_classes)).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, betas=(0.9, 0.999))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_scale(step, config))
        rng = np.random.default_rng(seed)
        weights = self.class_weights.to(self.device)
        best_score, best_state, best_step = -float("inf"), None, 0
        for step in range(1, config.steps + 1):
            indices = rng.integers(0, len(self.train_split.features), size=config.batch_size, dtype=np.int64)
            value, labels = _batch(self.train_split, indices, channels, self.mean, self.device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(_align(model(value), labels), labels, weights, config.loss_classes, config.ignore_index)
            if penalty is not None:
                loss = loss + penalty(model)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Training loss is non-finite at step {step}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if step % config.eval_interval == 0 or step == config.steps:
                score = evaluate_model(model, channels, self.val_split, self.mean, config, self.device)
                if score > best_score:
                    best_score, best_step = score, step
                    best_state = {name: tensor.detach().to("cpu", copy=True)
                                  for name, tensor in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        result = TrainingResult(best_score, model, channels, best_step)
        if output_path is not None:
            save_checkpoint(result, output_path, config, self.mean, self.class_weights)
        return result
