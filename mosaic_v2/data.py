"""Read the trusted MultiBench feature release and keep aligned time steps."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import hashlib
import json
import pickle
import re

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit


MODALITIES = ("text", "audio", "vision")


@dataclass
class Split:
    features: tuple[np.ndarray, ...]
    steps: tuple[np.ndarray, ...]
    labels: np.ndarray
    ids: np.ndarray
    groups: np.ndarray
    reference: np.ndarray | None = None

    def take(self, ids):
        return Split(
            tuple(x[ids] for x in self.features), tuple(mask[ids] for mask in self.steps),
            self.labels[ids], self.ids[ids], self.groups[ids],
            self.reference[ids] if self.reference is not None else None,
        )

    def __len__(self):
        return len(self.labels)

    def batch(self, indices, device):
        def tensor(x):
            return torch.from_numpy(x[indices]).to(device)
        return Batch(
            tuple(tensor(x) for x in self.features), tuple(tensor(x) for x in self.steps),
            tensor(self.reference), tensor(self.labels),
        )


@dataclass
class Batch:
    features: tuple[torch.Tensor, ...]
    steps: tuple[torch.Tensor, ...]
    reference: torch.Tensor
    labels: torch.Tensor


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scalar_id(raw):
    values = np.asarray(raw).reshape(-1)
    if len(values) != 1:
        raise ValueError("Expected one identifier per clip.")
    value = values[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if value is None or not str(value).strip():
        raise ValueError("Empty source identifier.")
    return str(value).strip()


def source_video(clip):
    match = re.fullmatch(r"([A-Za-z0-9_-]{11})(?:[\[_:/ .-].*)?", clip)
    if match is None:
        raise ValueError(f"Expected a video-based clip ID, found {clip!r}.")
    return match.group(1)


def parse_split(payload, name, official):
    ids = np.array([scalar_id(x) for x in payload["id"]])
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate clip IDs in {name}.")
    groups = np.array([source_video(clip) for clip in ids])
    if official is not None and not set(groups).issubset(official[name]):
        raise ValueError(f"{name} contains videos outside the supplied official fold.")
    labels = np.asarray(payload["labels"]).reshape(len(ids), -1)[:, 0]
    if not np.isfinite(labels).all():
        raise ValueError(f"Non-finite sentiment labels in {name}.")
    values = tuple(np.asarray(payload[key]) for key in MODALITIES)
    if any(x.ndim != 3 or x.shape[:2] != values[0].shape[:2] or x.shape[0] != len(ids)
           for x in values):
        raise ValueError(f"Expected aligned [clip, step, feature] arrays in {name}.")
    speakers = next((key for key in ("speaker_id", "speaker_ids", "speaker") if key in payload), None)
    speaker_ids = {scalar_id(item) for item in payload[speakers]} if speakers else None
    text_steps = (np.isfinite(values[0]) & (values[0] != 0)).any(axis=-1)
    steps = (text_steps, *(text_steps & np.isfinite(x).any(axis=-1) for x in values[1:]))
    present = [(mask & (np.isfinite(x) & (x != 0)).any(axis=-1)).any(axis=-1)
               for x, mask in zip(values, steps)]
    keep = (labels != 0) & np.logical_and.reduce(present)
    if len(set((labels[keep] > 0).tolist())) != 2:
        raise ValueError(f"{name} needs both classes after eligibility filters.")
    cleaned = []
    for x, mask in zip(values, steps):
        selected = x[keep].astype(np.float32, copy=False)
        selected[~np.isfinite(selected)] = 0
        selected[~mask[keep]] = 0
        cleaned.append(selected)
    audit = {
        "supplied": len(ids), "retained": int(keep.sum()), "neutral": int((labels == 0).sum()),
        "missing_features_non_neutral": int(((labels != 0) & ~keep).sum()),
        "videos": len(set(groups)), "speaker_metadata": speakers,
    }
    parsed = Split(tuple(cleaned), tuple(mask[keep] for mask in steps),
                   (labels[keep] > 0).astype(np.int64), ids[keep], groups[keep])
    return parsed, audit, set(groups), speaker_ids


def pooled(values, steps):
    return (values * steps[..., None]).sum(axis=1) / np.maximum(steps.sum(axis=1, keepdims=True), 1)


def fit_normalization(fit):
    centers, scales = [], []
    for x, mask in zip(fit.features, fit.steps):
        valid = x[mask]
        center, scale = valid.mean(axis=0, dtype=np.float64), valid.std(axis=0, dtype=np.float64)
        centers.append(center.astype(np.float32))
        scales.append(np.where(scale > 1e-6, scale, 1.0).astype(np.float32))
    refs = pooled(fit.features[0], fit.steps[0])
    center, scale = refs.mean(0), refs.std(0)
    return centers, scales, center, np.where(scale > 1e-6, scale, 1.0)


def normalize(split, stats):
    centers, scales, ref_center, ref_scale = stats
    split.reference = ((pooled(split.features[0], split.steps[0]) - ref_center) / ref_scale).astype(np.float32)
    for x, valid, center, scale in zip(split.features, split.steps, centers, scales):
        x -= center
        x /= scale
        x[~valid] = 0
    return split


def load_prepared(path, folds=None, limit=None, calibration_seed=2027):
    official = json.loads(Path(folds).read_text()) if folds else None
    # Only load the trusted release selected by the researcher.
    with Path(path).open("rb") as handle:
        raw = pickle.load(handle)
    parsed = {name: parse_split(raw.pop(name), name, official) for name in ("train", "valid", "test")}
    del raw
    for lhs, rhs in combinations(parsed.values(), 2):
        if lhs[2] & rhs[2]:
            raise ValueError("Source video overlap across benchmark folds.")
        if lhs[3] is not None and rhs[3] is not None and lhs[3] & rhs[3]:
            raise ValueError("Speaker overlap across benchmark folds.")
    all_train = parsed["train"][0]
    indices = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=calibration_seed)
    fit_ids, cal_ids = next(indices.split(all_train.labels, groups=all_train.groups))
    splits = {
        "fit": all_train.take(fit_ids), "calibration": all_train.take(cal_ids),
        "valid": parsed["valid"][0], "test": parsed["test"][0],
    }
    audit = {name: info[1] for name, info in parsed.items()}
    del parsed, all_train
    if limit:
        rng = np.random.default_rng(calibration_seed)
        for name, cap in limit.items():
            split = splits[name]
            if len(split) > cap:
                chosen = np.sort(rng.choice(len(split), cap, replace=False))
                splits[name] = split.take(chosen)
    for name, split in splits.items():
        if len(np.unique(split.labels)) != 2:
            raise ValueError(f"Both classes required in {name}.")
    stats = fit_normalization(splits["fit"])
    normalized = {name: normalize(split, stats) for name, split in splits.items()}
    audit.update({"fit": len(splits["fit"]), "calibration": len(splits["calibration"]),
                  "evaluated_valid": len(splits["valid"]), "evaluated_test": len(splits["test"]),
                  "calibration_seed": calibration_seed, "official_video_lists_checked": folds is not None})
    return normalized, audit
