"""Validate clip cache files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from preprocess.io_utils import binary_mask, cache_identity
from utils.calibration import clip_names, training_splits
from utils.validation import COLUMN_ROTATION_MARKER


REQUIRED_WILOR = {
    "L_present", "R_present", "L_poses", "R_poses",
    "L_t", "R_t", "L_q", "R_q", "L_beta", "R_beta",
    "L_cam_joints", "R_cam_joints", "indices",
}
REQUIRED_VISUAL = {"L_visual", "R_visual", "L_present", "R_present"}


def _names(directory: Path, pattern: str = "clip-*.npz") -> list[str]:
    return sorted(path.name for path in directory.glob(pattern))


def _percentile(values, q: float):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None


def _frame_error(name: str, field: str, invalid: np.ndarray, reason: str) -> str:
    """Keep diagnostics bounded while identifying the offending clip and frames."""
    frames = np.flatnonzero(invalid)
    return (f"{name}: {field} {reason}; frames={frames[:10].tolist()} "
            f"(count={len(frames)})")


def conditioning_errors(name: str, key: str, values: np.ndarray) -> list[str]:
    """Validate semantics after the caller has checked array shape and finiteness."""
    errors = []
    if key == "camera_extrinsics":
        matrices = values.astype(np.float64)
        rotation = matrices[:, :3, :3]
        # Float32 camera caches have errors below 1e-6. This tolerance permits
        # roundoff, but rejects singular, scaled, sheared and reflected cameras.
        checks = (
            (np.max(np.abs(matrices[:, 3] - [0, 0, 0, 1]), axis=1) > 1e-5,
             "must have homogeneous last row [0,0,0,1]"),
            (np.max(np.abs(rotation @ rotation.transpose(0, 2, 1) - np.eye(3)), axis=(1, 2)) > 1e-4,
             "rotation must be orthonormal (invertible rigid transform)"),
            (np.abs(np.linalg.det(rotation) - 1.0) > 1e-4,
             "rotation determinant must be +1"),
        )
        for invalid, reason in checks:
            if invalid.any():
                errors.append(_frame_error(name, key, invalid, reason))
    elif key == "depth_signal":
        # Channels are median VGGT depth, WiLoR/VGGT depth ratio, and the
        # fraction of joints with usable depth. Missing samples use [0,1,0].
        for side, hand in enumerate(("L", "R")):
            median, ratio, fraction = values[:, side].T
            checks = (
                (median < 0, "median depth must be nonnegative"),
                (ratio <= 0, "WiLoR/VGGT depth ratio must be positive"),
                ((fraction < 0) | (fraction > 1), "valid fraction must be in [0,1]"),
                ((fraction > 0) & (median <= 0), "available samples must have positive median depth"),
            )
            for invalid, reason in checks:
                if invalid.any():
                    errors.append(_frame_error(name, f"{key}/{hand}", invalid, reason))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("hot3d", "arctic"), default="hot3d")
    parser.add_argument("--wilor_dir", default=None)
    parser.add_argument("--visual_dir", default=None)
    parser.add_argument("--gt_dir", default=None)
    parser.add_argument("--quality_dir", default=None)
    parser.add_argument("--sigma_file", default=None)
    parser.add_argument("--split_file", help="Training splits.json next to the assembled clip directories")
    parser.add_argument("--depth_signal_dir")
    parser.add_argument("--camera_dir")
    parser.add_argument("--scene_dir")
    parser.add_argument("--image_width", type=float, required=True)
    parser.add_argument("--image_height", type=float, required=True)
    parser.add_argument("--output", default="outputs/preprocess/validation.json")
    args = parser.parse_args()
    for field in ("wilor_dir", "visual_dir", "gt_dir", "quality_dir", "sigma_file",
                  "split_file", "depth_signal_dir", "camera_dir", "scene_dir", "output"):
        value = getattr(args, field)
        if value is not None and not value.strip():
            parser.error(f"--{field} must be a nonempty path")
    if not np.isfinite([args.image_width, args.image_height]).all() or min(args.image_width, args.image_height) <= 0:
        parser.error("Image dimensions must be finite positive values")

    for field, family in (("wilor_dir", "wilor_proposals"), ("visual_dir", "visual_feats"),
                          ("gt_dir", "clips_gt"), ("quality_dir", "quality"),
                          ("sigma_file", "adaptive_sigma.npz")):
        if getattr(args, field) is None:
            setattr(args, field, str(Path("data") / args.dataset / family))
    wilor_dir = Path(args.wilor_dir)
    visual_dir = Path(args.visual_dir)
    gt_dir = Path(args.gt_dir)
    names = _names(wilor_dir)
    visual_names = _names(visual_dir)
    gt_names = _names(gt_dir)
    hard_errors = []
    for label, directory in (("proposal", wilor_dir),
                             ("visual", visual_dir), ("GT", gt_dir)):
        if not directory.is_dir():
            hard_errors.append(f"{label} directory missing: {directory}")
    if names != visual_names:
        hard_errors.append(
            f"proposal/visual filename sets differ: {len(names)} vs {len(visual_names)}")
    if names != gt_names:
        hard_errors.append(f"proposal/GT filename sets differ: {len(names)} vs {len(gt_names)}")
    if not names:
        hard_errors.append("no clip files")

    frames = 0
    detection = {"L": 0, "R": 0}
    confidence = {"L": [], "R": []}
    depth = {"L": [], "R": []}
    wrist_in_frame = {"L": 0, "R": 0}
    wrist_total = {"L": 0, "R": 0}
    visual_norm = {"L": [], "R": []}

    for name in names:
        clip = Path(name).stem
        try:
            if clip_names([clip]) != [clip]:
                raise ValueError("Expected a canonical clip name")
            with np.load(wilor_dir / name, allow_pickle=False) as z:
                missing = sorted(REQUIRED_WILOR - set(z.files))
                if missing:
                    hard_errors.append(f"{name}: missing proposal keys {missing}")
                    continue
                proposal = {key: z[key] for key in z.files}
            with np.load(visual_dir / name, allow_pickle=False) as z:
                missing = sorted(REQUIRED_VISUAL - set(z.files))
                if missing:
                    hard_errors.append(f"{name}: missing visual keys {missing}")
                    continue
                visual = {key: z[key] for key in z.files}
            with np.load(gt_dir / name, allow_pickle=False) as z:
                gt = {key: z[key] for key in z.files}
            for family, cache in (("GT", gt), ("proposal", proposal), ("visual", visual)):
                cache_identity(cache, clip, args.dataset, label=f"{name}: {family}")
            if "rot6d_hand_convention" in gt:
                expected = COLUMN_ROTATION_MARKER if args.dataset == "arctic" else "rows"
                marker = gt["rot6d_hand_convention"]
                if marker.shape != () or marker.item() != expected:
                    raise ValueError(f"GT rot6d_hand_convention must be {expected!r}")
        except Exception as exc:
            hard_errors.append(f"{name}: unreadable NPZ: {type(exc).__name__}: {exc}")
            continue

        if proposal["L_present"].ndim != 1 or not proposal["L_present"].size:
            hard_errors.append(f"{name}: proposal L_present must have nonempty (T,) shape")
            continue
        length = int(proposal["L_present"].shape[0])
        shape_errors = []
        for hand, side in (("left", "L"), ("right", "R")):
            for key, shape in {f"{side}_present": (length,), f"{side}_poses": (length, 15, 3),
                               f"{side}_t": (length, 3), f"{side}_q": (length, 4),
                               f"{side}_beta": (length, 10), f"{side}_cam_joints": (length, 21, 3)}.items():
                if proposal[key].shape != shape:
                    shape_errors.append(f"proposal {key}: expected {shape}, got {proposal[key].shape}")
            for key, shape in {f"{side}_present": (length,), f"{side}_visual": (length, 1280)}.items():
                if visual[key].shape != shape:
                    shape_errors.append(f"visual {key}: expected {shape}, got {visual[key].shape}")
            for key, shape in {f"{hand}_valid": (length,), f"{hand}_rot_6d": (length, 6),
                               f"{hand}_aa": (length, 45), f"{hand}_trans": (length, 3),
                               f"{hand}_betas": (10,), "cam_trans": (length, 3),
                               "cam_rot_6d": (length, 6)}.items():
                if (key not in gt or gt[key].shape != shape or gt[key].dtype.kind not in "biuf"
                        or not np.isfinite(gt[key]).all()):
                    shape_errors.append(f"GT {key}: expected finite {shape}")
        if shape_errors:
            hard_errors.extend(f"{name}: {error}" for error in shape_errors)
            continue
        gt_length = int(gt["cam_trans"].shape[0])
        if length != gt_length:
            hard_errors.append(f"{name}: proposal T={length} != GT T={gt_length}")
            continue
        frames += length
        if not np.array_equal(proposal["indices"], np.arange(length)):
            hard_errors.append(f"{name}: indices are not arange(T)")
        intr = np.asarray(gt.get("image_intrinsics", []))
        if (intr.shape != (4,) or intr.dtype.kind not in "iuf"
                or not np.isfinite(intr).all() or np.any(intr[:2] <= 0)):
            hard_errors.append(
                f"{name}: image_intrinsics must be finite [fx,fy,cx,cy] with "
                f"positive focal lengths; frames=all; got {intr.tolist()}")
            continue
        fx, fy, cx, cy = intr

        for gt_hand, hand in (("left", "L"), ("right", "R")):
            try:
                binary_mask(gt[f"{gt_hand}_valid"], (length,), f"{name}: GT {gt_hand}_valid")
                present = binary_mask(proposal[f"{hand}_present"], (length,), f"{name}: proposal {hand}_present")
                visual_present = binary_mask(visual[f"{hand}_present"], (length,), f"{name}: visual {hand}_present")
            except ValueError as exc:
                hard_errors.append(str(exc))
                continue
            conf = np.asarray(proposal.get(f"{hand}_conf", present))
            if conf.shape != (length,) or conf.dtype.kind not in "biuf":
                hard_errors.append(f"{name}/{hand}: bad mask/conf shape")
                continue
            if not np.isfinite(conf).all() or np.any(conf < 0) or np.any(conf > 1) or np.any(conf[~present] != 0) or np.any(conf[present] <= 0):
                hard_errors.append(f"{name}/{hand}: confidence/presence contract violated")
                continue
            if not np.array_equal(present, visual_present):
                hard_errors.append(f"{name}/{hand}: proposal/visual presence mismatch")
            detection[hand] += int(present.sum())
            confidence[hand].extend(conf[present].tolist())
            if not present.any():
                continue

            arrays = [
                proposal[f"{hand}_poses"][present], proposal[f"{hand}_t"][present],
                proposal[f"{hand}_q"][present], proposal[f"{hand}_beta"][present],
                proposal[f"{hand}_cam_joints"][present], visual[f"{hand}_visual"][present],
            ]
            if not all(array.dtype.kind in "iuf" and np.isfinite(array).all() for array in arrays):
                hard_errors.append(f"{name}/{hand}: non-finite detected values")
                continue
            wrist = proposal[f"{hand}_t"][present].astype(np.float64)
            joints = proposal[f"{hand}_cam_joints"][present].astype(np.float64)
            wrist_delta = np.max(np.abs(wrist - joints[:, 0]))
            if wrist_delta > 2e-5:
                hard_errors.append(f"{name}/{hand}: cam_joints[:,0] != t (max {wrist_delta})")
            quat_norm = np.linalg.norm(proposal[f"{hand}_q"][present], axis=-1)
            if np.max(np.abs(quat_norm - 1.0)) > 2e-3:
                hard_errors.append(f"{name}/{hand}: non-unit quaternion")
            z = wrist[:, 2]
            depth[hand].extend(z.tolist())
            positive = z > 1e-4
            if positive.any():
                u = fx * wrist[positive, 0] / z[positive] + cx
                v = fy * wrist[positive, 1] / z[positive] + cy
                in_frame = (
                    (u >= -0.25 * args.image_width) & (u <= 1.25 * args.image_width) &
                    (v >= -0.25 * args.image_height) & (v <= 1.25 * args.image_height)
                )
                wrist_in_frame[hand] += int(in_frame.sum())
            wrist_total[hand] += int(len(z))
            norms = np.linalg.norm(visual[f"{hand}_visual"][present].astype(np.float64), axis=-1)
            visual_norm[hand].extend(norms.tolist())

        for directory, fields in (
            (args.depth_signal_dir, {"depth_signal": (length, 2, 3)}),
            (args.camera_dir, {"camera_extrinsics": (length, 4, 4)}),
            (args.scene_dir, {"scene_pooled": (length, 2048)}),
        ):
            if directory is not None:
                try:
                    with np.load(Path(directory) / name, allow_pickle=False) as artifact:
                        cache_identity(artifact, clip, args.dataset, label=f"{name}: {directory}")
                        for key, shape in fields.items():
                            if (key not in artifact.files or artifact[key].shape != shape
                                    or artifact[key].dtype.kind not in "iuf" or not np.isfinite(artifact[key]).all()):
                                hard_errors.append(f"{name}: {key} must have finite shape {shape}")
                            else:
                                hard_errors.extend(conditioning_errors(name, key, artifact[key]))
                except (OSError, ValueError, BadZipFile) as exc:
                    hard_errors.append(f"{name}: unreadable conditioning cache: {exc}")
        if args.quality_dir:
            for hand in ("left", "right"):
                try:
                    with np.load(Path(args.quality_dir) / f"{Path(name).stem}_{hand}.npz", allow_pickle=False) as quality:
                        cache_identity(quality, clip, args.dataset, hand=hand, label=f"{name}/{hand}: quality")
                        for key in ("mpjpe_wrist_world", "mpjpe_fingers_world", "mpjpe_fingers_rot_aligned"):
                            if (key not in quality.files or quality[key].shape != (length,)
                                    or quality[key].dtype.kind not in "iuf"
                                    or not np.isfinite(quality[key]).all() or np.any(quality[key] < 0)):
                                hard_errors.append(f"{name}/{hand}: invalid quality field {key}")
                except (OSError, ValueError, BadZipFile) as exc:
                    hard_errors.append(f"{name}/{hand}: unreadable quality cache: {exc}")

    summary = {
        "dataset": args.dataset,
        "clip_count_total": len(names),
        "clip_count_checked": len(names),
        "frames_checked": frames,
        "hands": {},
        "hard_errors": hard_errors,
    }
    for hand in ("L", "R"):
        positive_ratio = (
            float(np.mean(np.asarray(depth[hand]) > 1e-4)) if depth[hand] else None)
        in_frame_ratio = (
            wrist_in_frame[hand] / wrist_total[hand] if wrist_total[hand] else None)
        summary["hands"][hand] = {
            "detected": detection[hand],
            "detection_rate": detection[hand] / frames if frames else None,
            "confidence_p50": _percentile(confidence[hand], 50),
            "confidence_p05": _percentile(confidence[hand], 5),
            "depth_m_p50": _percentile(depth[hand], 50),
            "positive_depth_ratio": positive_ratio,
            "expanded_in_frame_ratio": in_frame_ratio,
            "visual_norm_p50": _percentile(visual_norm[hand], 50),
        }
        if depth[hand] and positive_ratio < 0.99:
            hard_errors.append(f"{hand}: positive-depth ratio {positive_ratio:.4f} < 0.99")
        if wrist_total[hand] and in_frame_ratio < 0.95:
            hard_errors.append(f"{hand}: expanded in-frame ratio {in_frame_ratio:.4f} < 0.95")
        if visual_norm[hand] and _percentile(visual_norm[hand], 50) <= 1e-3:
            hard_errors.append(f"{hand}: visual features are degenerate")

    if args.quality_dir:
        quality_dir = Path(args.quality_dir)
        expected = sorted(
            f"{Path(name).stem}_{hand}.npz" for name in names for hand in ("left", "right"))
        actual = sorted(path.name for path in quality_dir.glob("clip-*_*.npz"))
        summary["quality_count"] = len(actual)
        if actual != expected:
            hard_errors.append(
                f"quality filename set differs: actual={len(actual)} expected={len(expected)}")
    sigma_path = Path(args.sigma_file)
    if not sigma_path.is_file():
        hard_errors.append(f"sigma file missing: {sigma_path}")
    else:
        try:
            with np.load(sigma_path, allow_pickle=False) as z:
                cache_identity(z, dataset=args.dataset, label=sigma_path)
                split_path = Path(args.split_file) if args.split_file is not None else gt_dir.parent / "splits.json"
                training = args.split_file is not None or "source_clips" in z or "source_selection" in z
                if not training and split_path.is_file():
                    splits = json.loads(split_path.read_text())
                    if not isinstance(splits, dict):
                        raise ValueError(f"{split_path}: expected a split-name mapping")
                    training = bool(splits.get("train") or splits.get("val"))
                if training:
                    from data_loaders.training_dataset import read_training_sigma

                    splits = training_splits(split_path, args.dataset)
                    available = {Path(name).stem for name in names}
                    for partition in ("train", "val", "calibration"):
                        missing = set(splits.get(partition, [])) - available
                        if missing:
                            hard_errors.append(f"Missing {partition} clips: {sorted(missing)}")
                    read_training_sigma({
                        "dataset": args.dataset, "adaptive_sigma_file": sigma_path,
                        "data_dir": gt_dir, "wilor_dir": wilor_dir, "quality_dir": args.quality_dir,
                    }, splits["train"])
                else:
                    for key in ("sigma_wrist", "sigma_fingers"):
                        if (key not in z.files or z[key].shape != () or z[key].dtype.kind not in "iuf"
                                or not np.isfinite(z[key]) or z[key] <= 0):
                            raise ValueError(f"{sigma_path}: {key} must be a finite positive scalar")
                summary["sigma"] = {key: np.asarray(z[key]).tolist() for key in z.files}
        except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
            hard_errors.append(f"{sigma_path}: invalid sigma cache: {exc}")

    summary["status"] = "PASS" if not hard_errors else "FAIL"
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered + "\n")
    if hard_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
