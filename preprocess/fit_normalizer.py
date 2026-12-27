"""Fit normalization statistics on training clips."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from data_loaders.clip_dataset import ClipMotionLoader
from preprocess.io_utils import binary_mask, cache_identity
from utils.calibration import training_splits
from utils.dataset_config import dataset_settings, validate_dataset_cache
from utils.validation import positive_int


TRANS_CHANNELS = np.asarray([51, 52, 53, 105, 106, 107])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("hot3d", "arctic"), required=True)
    parser.add_argument("--data_dir", required=True, help="Directory containing ground-truth clip caches")
    parser.add_argument("--wilor_dir", required=True, help="Matching WiLoR proposal caches")
    parser.add_argument("--vggt_dir", required=True, help="Matching VGGT-Omega camera cache")
    parser.add_argument("--split_file", required=True, help="Training splits.json from the assembled cache")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--mano_dir", default="data_loaders/mano_models")
    parser.add_argument("--anchor_conf_min", type=float, default=0.0)
    parser.add_argument("--anchor_flip_guard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trans_base_smooth_win", type=positive_int, default=9)
    args = parser.parse_args()
    if args.trans_base_smooth_win < 3 or args.trans_base_smooth_win % 2 == 0:
        parser.error("--trans_base_smooth_win must be odd and at least 3")
    if not 0 <= args.anchor_conf_min <= 1:
        parser.error("--anchor_conf_min must be in [0,1]")
    settings = dataset_settings(args.dataset)
    split_path = Path(args.split_file).resolve()
    try:
        partitions = training_splits(split_path, args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    clips = partitions["train"]
    paths = {"data_dir": Path(args.data_dir).resolve(), "wilor_dir": Path(args.wilor_dir).resolve()}
    paths["vggt_dir"] = Path(args.vggt_dir).resolve()
    for name, path in paths.items():
        if not path.is_dir():
            raise FileNotFoundError(f"{name} is not a directory: {path}")
    for partition, names in partitions.items():
        for clip in names:
            if partition == "train":
                frame_count = None
                for family, folder in paths.items():
                    path = folder / f"{clip}.npz"
                    validate_dataset_cache(path, args.dataset)
                    with np.load(path, allow_pickle=False) as cache:
                        cache_identity(cache, clip, args.dataset, label=path)
                        for key in {"data_dir": ("left_valid", "right_valid"),
                                    "wilor_dir": ("L_present", "R_present")}.get(family, ()):
                            if key in cache:
                                values = cache[key]
                                if frame_count is None:
                                    frame_count = values.size
                                binary_mask(values, (frame_count,), f"{path}: {key}")
                        if family == "vggt_dir" and "camera_extrinsics" in cache:
                            camera = cache["camera_extrinsics"]
                            if (camera.ndim != 3 or camera.shape[1:] not in ((3, 4), (4, 4))
                                    or not len(camera) or (frame_count is not None and len(camera) != frame_count)
                                    or camera.dtype.kind not in "iuf" or not np.isfinite(camera).all()):
                                raise ValueError(f"{path}: invalid camera_extrinsics shape or values")
            else:
                path = paths["data_dir"] / f"{clip}.npz"
                if path.exists():
                    validate_dataset_cache(path, args.dataset)
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Output already exists: {out_dir}; select a new output directory")
    loader = ClipMotionLoader(
        base_dir=str(paths["data_dir"]), wilor_dir=str(paths["wilor_dir"]),
        gravity_canonical=settings["gravity_canonical"], mano_dir=args.mano_dir,
        tcanon_hand_convention=settings["tcanon_hand_convention"],
        tcanon_mano_left=settings["tcanon_mano_left"],
        proposal_orient_flip=settings["proposal_orient_flip"],
        use_vggt_cam=True, vggt_cam_dir=str(paths["vggt_dir"]),
        vggt_apply_r_w2d=not settings["vggt_no_r_w2d"],
        trans_residual=True,
        trans_base_smooth_win=args.trans_base_smooth_win,
        anchor_conf_min=args.anchor_conf_min, anchor_flip_guard=args.anchor_flip_guard,
    )
    sums = np.zeros(108, dtype=np.float64)
    sums_sq = np.zeros(108, dtype=np.float64)
    counts = np.zeros(108, dtype=np.int64)
    max_roundtrip = 0.0
    for clip in clips:
        sample = loader(clip)
        values = sample["x"].double().numpy()
        hand_valid = sample["hand_valid"].numpy()
        if (values.ndim != 2 or values.shape[1] != 108 or len(values) == 0
                or hand_valid.shape != (len(values), 2)
                or not np.isin(hand_valid, [0, 1]).all()):
            raise ValueError(f"{clip}: invalid motion target or hand-valid shape/value")
        valid = np.repeat(hand_valid.astype(bool), 54, axis=1)
        if not np.isfinite(values[valid]).all():
            raise ValueError(f"{clip}: invalid motion targets")
        masked = np.where(valid, values, 0.0)
        sums += masked.sum(0)
        sums_sq += np.square(masked).sum(0)
        counts += valid.sum(0)
        restored = values[:, TRANS_CHANNELS].copy()
        base = sample["trans_base"].double().numpy()
        if base.shape != restored.shape:
            raise ValueError(f"{clip}: invalid translation anchor shape")
        restored += base
        raw = sample["gt_mano_world_raw"].double().numpy()
        if raw.shape != values.shape:
            raise ValueError(f"{clip}: invalid raw motion target shape")
        expected = raw[:, TRANS_CHANNELS]
        trans_valid = valid[:, TRANS_CHANNELS]
        if (expected.shape != restored.shape or not np.isfinite(restored[trans_valid]).all()
                or not np.isfinite(expected[trans_valid]).all()):
            raise ValueError(f"{clip}: invalid recomposed translation")
        if trans_valid.any():
            max_roundtrip = max(max_roundtrip, float(np.max(np.abs(restored[trans_valid] - expected[trans_valid]))))
    if np.any(counts == 0):
        raise ValueError("Every motion channel needs valid training frames")
    if max_roundtrip > 1e-6:
        raise ValueError(f"Translation recomposition error: {max_roundtrip} m")
    mean = sums / counts
    std = np.sqrt(np.maximum(sums_sq / counts - mean ** 2, 1e-8))
    mean, std = mean.astype(np.float32), std.astype(np.float32)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Fitted statistics must be finite with positive std")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
    try:
        torch.save(torch.from_numpy(mean), temporary / "mean.pt")
        torch.save(torch.from_numpy(std), temporary / "std.pt")
        metadata = {
            "dataset": args.dataset, "n_clips": len(clips), "training_clips": clips,
            "conventions": settings, "camera_source": "vggt",
            "valid_frames_per_channel": counts.tolist(),
            "trans_mode": "residual", "trans_base_smooth_win": args.trans_base_smooth_win,
            "anchor_conf_min": args.anchor_conf_min, "anchor_flip_guard": args.anchor_flip_guard,
            "max_roundtrip_m": max_roundtrip,
        }
        (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        if out_dir.exists():
            raise FileExistsError(f"Output appeared during normalization: {out_dir}")
        os.replace(temporary, out_dir)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"Fitted {len(clips)} {args.dataset} training clips -> {out_dir}; translation roundtrip {max_roundtrip:.3g} m")


if __name__ == "__main__":
    main()
