"""Train one fresh decoder on a supplied subset of frozen ACDC features.

data/acdc/{train,val} contain features.npy [N,C,H,W] and labels.npy [N,H,W].
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models import UNet


def segmentation_loss(logits, labels, weights):
    classes = logits.size(1)
    logits = logits.movedim(1, -1).reshape(-1, classes)
    labels = labels.flatten()
    ce = F.cross_entropy(logits, labels, weight=weights)
    foreground = tuple(range(1, classes))
    probs = logits.softmax(dim=1)[:, foreground]
    target = F.one_hot(labels, classes).float()[:, foreground]
    intersection = (probs * target).sum(0)
    dice = (2 * intersection + 1e-6) / (probs.sum(0) + target.sum(0) + 1e-6)
    return ce + 1 - dice.mean()


def load_split(folder):
    features = np.load(folder / "features.npy", mmap_mode="r")
    labels = np.load(folder / "labels.npy", mmap_mode="r")
    if not len(features) or len(features) != len(labels):
        raise ValueError(f"Expected matching nonempty features and masks in {folder}.")
    return features, labels


def predict(model, split, rows, indices, mean, knockout=None):
    features, labels = split
    x = torch.as_tensor(features[rows[:, None], indices], dtype=torch.float32, device=mean.device)
    y = torch.as_tensor(labels[rows], dtype=torch.long, device=mean.device)
    x = x - mean[None, :, None, None]
    if knockout is not None:
        x[:, knockout] = 0
    logits = model(x)
    if logits.shape[-2:] != y.shape[-2:]:
        logits = F.interpolate(logits, y.shape[-2:], mode="bilinear", align_corners=False)
    return logits, y


@torch.inference_mode()
def validation_dice(model, val, indices, mean):
    model.eval()
    total = 0.0
    n = len(val[0])
    for start in range(0, n, 16):
        rows = np.arange(start, min(start + 16, n))
        logits, labels = predict(model, val, rows, indices, mean)
        classes = torch.arange(1, logits.size(1), device=mean.device)[None, :, None, None]
        pred = logits.argmax(1, keepdim=True) == classes
        truth = labels[:, None] == classes
        hits = (pred & truth).sum((2, 3))
        size = pred.sum((2, 3)) + truth.sum((2, 3))
        dice = torch.where(size == 0, 1.0, 2 * hits.double() / size.clamp_min(1))
        total += dice.mean(1).sum().item()
    return total / n


class Trainer:
    """Reuse only the data and its training statistics across calls."""

    def __init__(self, data_dir="data/acdc", steps=20_000, batch_size=8, eval_interval=200):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.steps, self.batch_size, self.eval_interval = steps, batch_size, eval_interval
        self.training = load_split(Path(data_dir) / "train")
        self.val = load_split(Path(data_dir) / "val")
        features, labels = self.training
        if features.shape[1] != self.val[0].shape[1]:
            raise ValueError("Training and validation features must have the same width.")
        self.mean = features.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
        counts = np.bincount(labels.reshape(-1).astype(np.int64, copy=False), minlength=4)
        if len(counts) != 4 or self.val[1].min() < 0 or self.val[1].max() >= 4:
            raise ValueError("ACDC masks must contain class IDs 0 through 3.")
        weights = 1 / np.sqrt(np.maximum(counts, 1))
        self.weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=self.device)

    def lr_scale(self, step):
        if step < 200:
            return (step + 1) / 200
        progress = (step - 200) / max(1, self.steps - 200)
        return 0.001 + 0.999 * (1 + math.cos(math.pi * progress)) / 2

    def fit(self, model, indices, seed, penalty=None):
        """Return the best validation checkpoint and leave the model at its final step."""
        rng = np.random.default_rng(seed)
        center = torch.from_numpy(self.mean[indices]).to(self.device)
        model.to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, self.lr_scale)
        best = None
        for step in range(1, self.steps + 1):
            model.train()
            rows = rng.integers(len(self.training[0]), size=self.batch_size)
            optimizer.zero_grad(set_to_none=True)
            logits, y = predict(model, self.training, rows, indices, center)
            loss = segmentation_loss(logits, y, self.weights)
            if penalty is not None:
                loss = loss + penalty(model)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()

            if step % self.eval_interval == 0 or step == self.steps:
                score = validation_dice(model, self.val, indices, center)
                print(f"{type(model).__name__} {step}/{self.steps}  loss {loss.item():.5f}  "
                      f"val Dice {score:.6f}", flush=True)
                if best is None or score > best["dice"]:
                    state = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
                    best = dict(model=state, mean=center.cpu(), indices=indices.tolist(),
                                step=step, dice=score)
        return best

    def train_decoder(self, candidate, *, decoder=UNet, seed=17, output_path=None):
        """Fit one externally supplied candidate and return its best model and Dice."""
        indices = np.asarray(list(candidate))
        if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
                or indices.min() < 0 or indices.max() >= len(self.mean)
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("Expected distinct, valid feature indices.")
        torch.manual_seed(seed)
        model = decoder(len(indices), len(self.weights))
        best = self.fit(model, indices, seed)
        model.load_state_dict(best["model"])
        if output_path is not None:
            torch.save(dict(best, decoder=decoder.__name__), output_path)
        return model.eval(), best["dice"]

    def train_unet(self, candidate, *, seed=17, output_path=None):
        return self.train_decoder(candidate, decoder=UNet, seed=seed, output_path=output_path)
