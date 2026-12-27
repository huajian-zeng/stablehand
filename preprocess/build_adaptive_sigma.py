"""Compute adaptive quality sigma from valid frames with detections."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from preprocess.io_utils import atomic_savez_compressed, binary_mask, cache_identity
from utils.calibration import read_clip_list
from utils.dataset_config import validate_dataset_cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("hot3d", "arctic"), required=True)
    parser.add_argument("--gt_dir", default="data/hot3d/clips_gt")
    parser.add_argument("--wilor_dir", default="data/hot3d/wilor_proposals")
    parser.add_argument("--quality_dir", default="data/hot3d/quality")
    parser.add_argument("--out_path", default="outputs/preprocess/adaptive_sigma.npz")
    parser.add_argument("--clips_file", required=True, help="Training clip list written by preprocess.assemble")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir)
    wilor_dir = Path(args.wilor_dir)
    quality_dir = Path(args.quality_dir)
    for flag, directory in (("--gt_dir", gt_dir),
                            ("--wilor_dir", wilor_dir),
                            ("--quality_dir", quality_dir)):
        if not directory.is_dir():
            raise FileNotFoundError(
                f"{flag} directory not found: {directory}; "
                "download the complete cache or pass the correct path")
    clips = read_clip_list(args.clips_file)
    for clip_name in clips:
        validate_dataset_cache(gt_dir / f"{clip_name}.npz", args.dataset)

    wrist_values = []
    finger_values = []
    for clip_name in clips:
        gt_path = gt_dir / f"{clip_name}.npz"
        proposal_path = wilor_dir / f"{clip_name}.npz"
        if not proposal_path.is_file():
            raise FileNotFoundError(proposal_path)
        with np.load(gt_path, allow_pickle=False) as gt, \
                np.load(proposal_path, allow_pickle=False) as proposal:
            cache_identity(gt, clip_name, args.dataset, label=gt_path)
            cache_identity(proposal, clip_name, args.dataset, label=proposal_path)
            length = gt["left_valid"].size
            if not length:
                raise ValueError(f"{gt_path}: expected at least one frame")
            if "indices" in proposal and not np.array_equal(proposal["indices"], np.arange(length)):
                raise ValueError(f"{proposal_path}: indices must match the GT frame order")
            for hand, side in (("left", "L"), ("right", "R")):
                quality_path = quality_dir / f"{clip_name}_{hand}.npz"
                if not quality_path.is_file():
                    raise FileNotFoundError(quality_path)
                mask = (binary_mask(gt[f"{hand}_valid"], (length,), f"{gt_path}: {hand}_valid")
                        & binary_mask(proposal[f"{side}_present"], (length,), f"{proposal_path}: {side}_present"))
                with np.load(quality_path, allow_pickle=False) as quality:
                    cache_identity(quality, clip_name, args.dataset, label=quality_path)
                    if "hand" in quality and (quality["hand"].shape != () or quality["hand"].item() != hand):
                        raise ValueError(f"{quality_path}: expected {hand} hand")
                    for key, samples in (("mpjpe_wrist_world", wrist_values),
                                         ("mpjpe_fingers_rot_aligned", finger_values)):
                        if key not in quality.files:
                            raise ValueError(f"{quality_path}: missing {key}")
                        values = quality[key]
                        if values.shape != (length,) or values.dtype.kind not in "iuf":
                            raise ValueError(f"{quality_path}: quality channels must have real shape ({length},)")
                        selected = values[mask].astype(np.float64)
                        if not np.isfinite(selected).all() or np.any(selected < 0):
                            raise ValueError(f"Invalid quality values in {quality_path}")
                        samples.append(selected)

    wrist = np.concatenate(wrist_values)
    fingers = np.concatenate(finger_values)
    if not len(wrist) or not len(fingers):
        raise RuntimeError("no finite valid+present quality values")
    wrist_percentiles = np.percentile(wrist, [50, 80, 90])
    finger_percentiles = np.percentile(fingers, [50, 80, 90])
    sigma_wrist = float(wrist_percentiles[1] / math.log(10.0))
    sigma_fingers = float(finger_percentiles[1] / math.log(10.0))

    stored_wrist, stored_fingers = np.float32(sigma_wrist), np.float32(sigma_fingers)
    if (not np.isfinite([stored_wrist, stored_fingers]).all()
            or min(stored_wrist, stored_fingers) <= 0
            or max(wrist_percentiles[-1], finger_percentiles[-1]) > np.finfo(np.float32).max):
        raise ValueError("Quality statistics must produce finite positive sigma values")

    atomic_savez_compressed(
        args.out_path,
        dataset=np.array(args.dataset),
        sigma_wrist=stored_wrist,
        sigma_fingers=stored_fingers,
        wrist_p50=np.float32(wrist_percentiles[0]),
        wrist_p80=np.float32(wrist_percentiles[1]),
        wrist_p90=np.float32(wrist_percentiles[2]),
        fingers_p50=np.float32(finger_percentiles[0]),
        fingers_p80=np.float32(finger_percentiles[1]),
        fingers_p90=np.float32(finger_percentiles[2]),
        n_frames=np.int64(len(wrist)),
        n_finger_frames=np.int64(len(fingers)),
        clip_count=np.int64(len(clips)),
        source_clips=np.asarray(clips),
        source_selection=np.array("clip_list"),
    )
    print(
        f"clips={len(clips)} frames={len(wrist)} "
        f"wrist p50/p80/p90={wrist_percentiles.round(3).tolist()} "
        f"sigma={sigma_wrist:.3f}; fingers "
        f"p50/p80/p90={finger_percentiles.round(3).tolist()} "
        f"sigma={sigma_fingers:.3f} -> {args.out_path}")


if __name__ == "__main__":
    main()
