"""Build WiLoR and VGGT-Omega caches from aligned RGB frames and annotations."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from preprocess.build_depth_signal import R_W2D, depth_signal_one
from preprocess.io_utils import atomic_savez_compressed, binary_mask, cache_identity
from preprocess.validate_cache import conditioning_errors
from utils.calibration import clip_names
from utils.validation import COLUMN_ROTATION_MARKER, positive_int


def extract_frames(*, frames_dir, start_frame, count, out_dir):
    """Read the aligned frame interval in filename order."""
    if start_frame < 0 or count < 1:
        raise ValueError("Frame start must be nonnegative and count positive")
    sources = sorted(p for p in Path(frames_dir).iterdir()
                     if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if start_frame + count > len(sources):
        raise ValueError(f"Need frames [{start_frame}:{start_frame + count}], found {len(sources)}")
    Path(out_dir).mkdir(parents=True)
    paths, shape = [], None
    for index in range(count):
        image = cv2.imread(str(sources[start_frame + index]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode frame {start_frame + index}")
        if shape is None:
            shape = image.shape[:2]
        if image.shape[:2] != shape:
            raise ValueError(f"Frame {start_frame + index}: image dimensions changed")
        if not .5 <= shape[0] / shape[1] <= 2:
            raise ValueError("Image aspect ratio must be in [0.5,2] to avoid an implicit VGGT crop; rectify/crop and update GT intrinsics first")
        path = Path(out_dir) / f"{index:06d}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot write frame {path}")
        paths.append(str(path))
    return paths, shape


def proposals_to_gt_camera(proposal, image_convention):
    """HOT3D upright-image camera → native Aria camera; fingers stay local."""
    if image_convention == "native":
        return
    for side in ("L", "R"):
        present = proposal[f"{side}_present"].astype(bool)
        for key in (f"{side}_t", f"{side}_cam_joints"):
            proposal[key][present] = proposal[key][present] @ R_W2D
        quat = proposal[f"{side}_q"][present]
        if len(quat):
            rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
            rotated = R_W2D.T @ rotation
            proposal[f"{side}_q"][present] = Rotation.from_matrix(rotated).as_quat()[:, [3, 0, 1, 2]]


def validate_producer_arrays(clip, proposal, vggt, count):
    """Reject incomplete/invalid model results before making a cache visible."""
    if "indices" not in proposal or not np.array_equal(proposal["indices"], np.arange(count)):
        raise ValueError(f"{clip}: producer indices must match the input frame order")
    for side in ("L", "R"):
        for suffix, shape in (("present", (count,)), ("conf", (count,)),
                              ("poses", (count, 15, 3)), ("t", (count, 3)),
                              ("q", (count, 4)), ("beta", (count, 10)),
                              ("cam_joints", (count, 21, 3)), ("visual", (count, 1280))):
            key = f"{side}_{suffix}"
            if (key not in proposal or proposal[key].shape != shape
                    or proposal[key].dtype.kind not in "biuf" or not np.isfinite(proposal[key]).all()):
                raise ValueError(f"{clip}: producer {key} must have finite shape {shape}")
        present = binary_mask(proposal[f"{side}_present"], (count,), f"{clip}: producer {side}_present")
        confidence = proposal[f"{side}_conf"]
        if (np.any(confidence < 0) or np.any(confidence > 1)
                or np.any(confidence[~present] != 0) or np.any(confidence[present] <= 0)):
            raise ValueError(f"{clip}/{side}: producer confidence/presence contract violated")
        if present.any():
            if np.max(np.abs(np.linalg.norm(proposal[f"{side}_q"][present], axis=-1) - 1)) > 2e-3:
                raise ValueError(f"{clip}/{side}: producer quaternion is not unit length")
            if np.any(np.linalg.norm(proposal[f"{side}_visual"][present], axis=-1) <= 1e-3):
                raise ValueError(f"{clip}/{side}: producer visual features are degenerate")
    scene = vggt.get("scene_pooled")
    if (scene is None or scene.shape != (count, 2048)
            or scene.dtype.kind not in "iuf" or not np.isfinite(scene).all()):
        raise ValueError(f"{clip}: producer scene_pooled must have finite shape ({count},2048)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--gt_cache", required=True, help="Already aligned clip-NNNNNN.npz in release GT schema")
    parser.add_argument("--start_frame", type=int, default=0, help="Source frame corresponding to GT frame 0; no temporal resampling")
    parser.add_argument("--image_convention", choices=("native", "hot3d_rot90"), required=True)
    parser.add_argument("--focal_length", type=float, required=True, help="WiLoR focal length in source-image pixels")
    parser.add_argument("--out_dir", required=True, help="New output dataset directory; existing outputs are never overwritten")
    parser.add_argument("--wilor_repo", required=True)
    parser.add_argument("--wilor_checkpoint", required=True)
    parser.add_argument("--wilor_detector", required=True)
    parser.add_argument("--wilor_config", required=True)
    parser.add_argument("--wilor_mano_dir", required=True, help="Directory containing licensed MANO_RIGHT.pkl")
    parser.add_argument("--wilor_mean_params", required=True)
    parser.add_argument("--vggt_repo", required=True)
    parser.add_argument("--vggt_checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frame_batch_size", type=positive_int, default=16)
    parser.add_argument("--hand_batch_size", type=positive_int, default=64)
    parser.add_argument("--save_dense_depth", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.focal_length) or args.focal_length <= 0 or args.start_frame < 0:
        parser.error("Focal length must be finite positive and start_frame nonnegative")
    gt_path = Path(args.gt_cache).resolve(strict=True)
    clip = clip_names([gt_path.stem])[0]
    with np.load(gt_path, allow_pickle=False) as z:
        gt = {key: z[key] for key in z.files}
    dataset = "hot3d" if args.image_convention == "hot3d_rot90" else "arctic"
    cache_identity(gt, clip, dataset, label=gt_path)
    marker = gt.get("rot6d_hand_convention")
    if marker is not None and (marker.shape != () or marker.item() != (
            "rows" if dataset == "hot3d" else COLUMN_ROTATION_MARKER)):
        raise ValueError(f"{clip}: GT hand rotation convention disagrees with the image convention")
    camera_trans = gt.get("cam_trans")
    count = camera_trans.shape[0] if camera_trans is not None and camera_trans.ndim == 2 else 0
    if not 1 <= count <= 150:
        raise ValueError("Expected an aligned clip of 1–150 frames")
    intrinsics = np.asarray(gt.get("image_intrinsics", []))
    if (intrinsics.shape != (4,) or intrinsics.dtype.kind not in "iuf"
            or not np.isfinite(intrinsics).all() or min(intrinsics[:2]) <= 0):
        raise ValueError(f"{clip}: GT needs finite positive-focal image_intrinsics")
    for hand in ("left", "right"):
        for key, shape in ((f"{hand}_valid", (count,)), (f"{hand}_rot_6d", (count, 6)),
                           (f"{hand}_trans", (count, 3)), (f"{hand}_aa", (count, 45)),
                           (f"{hand}_betas", (10,)), ("cam_trans", (count, 3)), ("cam_rot_6d", (count, 6))):
            if (key not in gt or gt[key].shape != shape or gt[key].dtype.kind not in "biuf"
                    or not np.isfinite(gt[key]).all()):
                raise ValueError(f"{clip}: GT {key} must have finite shape {shape}")
        binary_mask(gt[f"{hand}_valid"], (count,), f"{clip}: GT {hand}_valid")
    output = Path(args.out_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        frames, hw = extract_frames(frames_dir=args.frames_dir,
                                    start_frame=args.start_frame, count=count, out_dir=temporary / "frames" / clip)
        print(f"{clip}: decoded {count} frames, image size {hw}", flush=True)
        import torch
        from preprocess.upstream import wilor
        from preprocess.upstream.vggt import run_vggt
        torch.manual_seed(42)
        np.random.seed(42)
        wilor.configure(repo=args.wilor_repo, checkpoint=args.wilor_checkpoint,
                        config=args.wilor_config, detector=args.wilor_detector,
                        mano_dir=args.wilor_mano_dir, mean_params=args.wilor_mean_params)
        print(f"{clip}: running dense VGGT-Omega", flush=True)
        vggt = run_vggt(frames, repo=args.vggt_repo, checkpoint=args.vggt_checkpoint, device=args.device)
        camera = vggt["camera_extrinsics"]
        if (camera.shape != (count, 4, 4) or camera.dtype.kind not in "iuf"
                or not np.isfinite(camera).all()):
            raise ValueError(f"{clip}: VGGT camera must have finite shape ({count},4,4)")
        errors = conditioning_errors(clip, "camera_extrinsics", camera)
        if errors:
            raise ValueError(f"{clip}: invalid VGGT camera: {errors}")
        camera = camera.astype(np.float64) @ np.linalg.inv(camera[0].astype(np.float64))
        vggt["camera_extrinsics"] = camera.astype(np.float32)
        print(f"{clip}: running WiLoR", flush=True)
        proposal = wilor.run_wilor(
            frame_paths=frames, f_img_pixels=args.focal_length, device=args.device,
            dtype=torch.float16 if str(args.device).startswith("cuda") else torch.float32,
            frame_batch_size=args.frame_batch_size, hand_batch_size=args.hand_batch_size)
        validate_producer_arrays(clip, proposal, vggt, count)
        proposals_to_gt_camera(proposal, args.image_convention)
        metadata = {key: value for key, value in proposal.items() if key.startswith("wilor_")}
        visual = {key: proposal.pop(key) for key in ("L_visual", "R_visual")}
        visual.update({key: proposal[key] for key in ("L_present", "R_present")})
        visual.update(metadata)
        proposal.update(sequence=np.array(clip), f_img_pixels=np.float32(args.focal_length))
        for arrays in (proposal, visual, vggt):
            arrays.update(dataset=np.array(dataset), clip_id=np.array(clip))
        for family, arrays in (("clips_gt", gt), ("wilor_proposals", proposal), ("visual_feats", visual), ("full_vggt", vggt)):
            atomic_savez_compressed(temporary / family / f"{clip}.npz", **arrays)
        depth_signal_one(clip, temporary / "wilor_proposals", temporary / "full_vggt",
                         temporary / "depth_signal", rot_w2d=args.image_convention == "hot3d_rot90")
        slim = {key: value for key, value in vggt.items() if key != "depth"}
        atomic_savez_compressed(temporary / "vggt_scene_cam" / f"{clip}.npz", **slim)
        with np.load(temporary / "depth_signal" / f"{clip}.npz") as z:
            errors = conditioning_errors(clip, "depth_signal", z["depth_signal"])
            if errors or not np.isfinite(z["depth_signal"]).all():
                raise ValueError(errors)
        manifest = {"clip": clip, "dataset": dataset, "frames": count, "image_size_hw": list(hw),
                    "image_convention": args.image_convention,
                    "apply_r_w2d": args.image_convention == "hot3d_rot90",
                    "source_start_frame": args.start_frame,
                    "focal_length": args.focal_length, "seed": 42}
        if not args.save_dense_depth:
            shutil.rmtree(temporary / "full_vggt")
        (temporary / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(temporary, output)
        print(f"{clip}: complete cache -> {output}", flush=True)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
