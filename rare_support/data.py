"""Memory-mapped frozen feature maps and segmentation labels."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass
class FeatureSplit:
    features: np.ndarray
    labels: np.ndarray
    role: str = "train"
    records: list[dict] | None = None

    def __post_init__(self):
        if self.features.ndim != 4 or self.labels.ndim != 3:
            raise ValueError("Expected features [N,C,H,W] and labels [N,H,W].")
        if len(self.features) != len(self.labels) or not len(self.labels):
            raise ValueError("Features and labels need the same nonzero image count.")
        if min(self.features.shape[1:]) < 1:
            raise ValueError("Feature dimensions must be positive.")
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise ValueError("Segmentation labels must be integers.")
        if self.records is not None and len(self.records) != len(self.labels):
            raise ValueError("Records must align with the cached images.")

    @property
    def num_channels(self):
        return self.features.shape[1]

    def __len__(self):
        return len(self.labels)


def metadata(cache: str | Path) -> dict:
    path = Path(cache) / "dataset.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_split(cache: str | Path, role: str, *, feature_file="features.npy",
               label_file="labels.npy", layout="NCHW") -> FeatureSplit:
    folder = Path(cache) / role
    features = np.load(folder / feature_file, mmap_mode="r", allow_pickle=False)
    labels = np.load(folder / label_file, mmap_mode="r", allow_pickle=False)
    if layout == "NHWC":
        features = np.moveaxis(features, -1, 1)
    elif layout != "NCHW":
        raise ValueError("Feature layout must be NCHW or NHWC.")
    record_path = folder / "records.json"
    records = None
    if record_path.exists():
        records = json.loads(record_path.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = records["records"]
    return FeatureSplit(features, labels, role, records)


def split_options(info: dict) -> dict:
    return {key: info[key] for key in ("feature_file", "label_file", "layout") if key in info}


def check_disjoint(*splits: FeatureSplit):
    """Check patient membership when patient IDs accompany the cache."""
    seen = {}
    for split in splits:
        if split.records is None:
            continue
        patients = {str(r.get("patient_id", r.get("subject_id"))) for r in split.records
                    if r.get("patient_id", r.get("subject_id")) is not None}
        for role, previous in seen.items():
            if patients & previous:
                raise ValueError(f"Patient overlap between {role} and {split.role}.")
        seen[split.role] = patients


def load_development(cache: str | Path):
    """Load the training/development pair; the test split is never opened."""
    info = metadata(cache)
    options = split_options(info)
    train = load_split(cache, "train", **options)
    val = load_split(cache, "val", **options)
    if train.num_channels != val.num_channels:
        raise ValueError("Training and development features have different channel counts.")
    check_disjoint(train, val)
    return train, val, info
