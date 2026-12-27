"""Transactional NPZ output utilities for preprocessing builders."""

import os
from pathlib import Path

import numpy as np

from utils.calibration import clip_names


def cache_identity(cache, clip=None, dataset=None, *, label, hand=None):
    """Check supplied identity fields while accepting unmarked release caches."""
    if "dataset" in cache:
        marker = np.asarray(cache["dataset"])
        if (marker.shape != () or marker.item() not in ("hot3d", "arctic")
                or (dataset is not None and marker.item() != dataset)):
            raise ValueError(f"{label}: dataset must be {dataset!r}" if dataset else
                             f"{label}: invalid dataset")
        dataset = marker.item()
    if clip is not None and "clip_id" in cache:
        marker = np.asarray(cache["clip_id"])
        if marker.shape != () or clip_names([marker.item()], "cache clip_id") != [clip]:
            raise ValueError(f"{label}: clip_id must identify {clip}")
    if hand is not None and "hand" in cache:
        marker = np.asarray(cache["hand"])
        if marker.shape != () or marker.item() != hand:
            raise ValueError(f"{label}: expected {hand} hand")
    return dataset


def binary_mask(values, shape, label):
    if values.shape != shape or values.dtype.kind not in "biuf" or not np.isin(values, (0, 1)).all():
        raise ValueError(f"{label}: expected a binary mask with shape {shape}")
    return values.astype(bool)


def atomic_savez_compressed(path: str, **arrays) -> None:
    """Write one NPZ transactionally so preemption never leaves a valid name."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".tmp-{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
