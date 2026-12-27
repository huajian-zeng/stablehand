"""Convert aligned dataset images and annotations to StableHand clips.

Camera rotations use rows. HOT3D stores hand rotations as rows and includes
the MANO pose mean. ARCTIC stores hand rotations as columns.
The dataset loader applies the gravity transform.
"""
from __future__ import annotations

import argparse
from functools import wraps
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import re
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from utils.validation import COLUMN_ROTATION_MARKER


def _clip_name(value):
    text = str(value)
    if not re.fullmatch(r"(?:clip-)?[0-9]{1,6}", text):
        raise ValueError("clip_id must be an integer in the six-digit namespace")
    return f"clip-{int(text.removeprefix('clip-')):06d}"


def _window(start, count):
    if start < 0 or not 1 <= count <= 150:
        raise ValueError("start_frame must be nonnegative; num_frames must be in [1, 150]")
    return slice(start, start + count)


def _finite(array, shape, field):
    value = np.asarray(array)
    if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
        raise ValueError(f"{field}: expected finite {shape}, got {value.shape}")
    return value


def _r6(matrix, *, columns=False):
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]] if columns else
                          [matrix[..., 0, :], matrix[..., 1, :]], axis=-1).astype(np.float32)


def stored_intrinsics(native, height):
    """Exact clockwise pixel rotation: (u,v) -> (height-1-v,u)."""
    fx, fy, cx, cy = np.asarray(native, dtype=np.float64)
    return np.array([fy, fx, height - 1 - cy, cx])


def _image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unreadable RGB image: {path}")
    return image


def _output(out_dir, clip):
    root = Path(out_dir).resolve()
    if root.exists():
        raise FileExistsError(f"Use a new output directory: {root}")
    (root / "clips_gt").mkdir(parents=True)
    frames = root / "frames" / clip
    frames.mkdir(parents=True)
    return root, frames


def _atomic_output(function):
    """Publish a complete clip directory and remove failed temporary output."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        destination = Path(kwargs["out_dir"]).resolve()
        if destination.exists():
            raise FileExistsError(f"Use a new output directory: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as holder:
            temporary = Path(holder) / "clip"
            manifest = function(*args, **{**kwargs, "out_dir": temporary})
            def final_paths(value):
                if isinstance(value, dict):
                    return {key: final_paths(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [final_paths(item) for item in value]
                if isinstance(value, str) and value.startswith(str(temporary) + "/"):
                    return str(destination) + value[len(str(temporary)):]
                return value
            manifest = final_paths(manifest)
            (temporary / "raw_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            if destination.exists():
                raise FileExistsError(f"Output appeared during conversion: {destination}")
            temporary.rename(destination)
            return manifest
    return wrapped


def _finish(root, frames, clip, gt, manifest):
    target = root / "clips_gt" / f"{clip}.npz"
    for key, values in gt.items():
        if values.dtype.kind in "iuf" and not np.isfinite(values).all():
            raise ValueError(f"{clip}: GT {key} contains non-finite values")
    gt["dataset"] = np.array(manifest["dataset"])
    np.savez_compressed(target, **gt)
    image_convention = "hot3d_rot90" if manifest["dataset"] == "hot3d" else "native"
    stored_k = manifest["stored_image_intrinsics"]
    manifest.update(
        schema_version=1, clip_id=clip, gt_cache=str(target), frames_dir=str(frames),
        image_convention=image_convention, gt_camera="C2W in source world; native camera axes",
        camera_rot6d="rows", gravity_transform_applied=False,
        package_versions={"numpy": np.__version__, "opencv": cv2.__version__, "scipy": version("scipy")},
        upstream_arguments=["--frames_dir", str(frames), "--gt_cache", str(target),
                            "--image_convention", image_convention,
                            "--focal_length", str(float((stored_k[0] + stored_k[1]) / 2))],
    )
    (root / "raw_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def _hot3d_betas(sequence_dir):
    path = Path(sequence_dir) / "mano_hand_pose_trajectory.jsonl"
    shapes = {}
    with path.open() as handle:
        for line in handle:
            hands = json.loads(line).get("hand_poses", {})
            for index, side in (("0", "left"), ("1", "right")):
                if side not in shapes and "betas" in hands.get(index, {}):
                    shapes[side] = _finite(hands[index]["betas"], (10,), f"{side} betas").astype(np.float32)
            if len(shapes) == 2:
                return shapes
    raise ValueError(f"Both hand shapes are required in {path}; zero-shape fallback is disabled")


def _hot3d_warp(image, calibration, focal_scale, target_k=None):
    # Same calibrated warp as HOT3D's official convert_to_pinhole_camera.
    try:
        from projectaria_tools.core.calibration import CameraCalibration, CameraModelType, distort_by_calibration
        from projectaria_tools.core.sophus import SE3
    except ImportError as exc:
        raise ImportError("HOT3D raw RGB conversion requires projectaria-tools (validated: 1.5.1)") from exc
    if "FISHEYE624" not in str(calibration["projection_model_type"]):
        raise ValueError("HOT3D input must use the FISHEYE624 calibration")
    params = _finite(calibration["projection_params"], (15,), "projection_params")
    if params[0] <= 0:
        raise ValueError("HOT3D focal length must be positive")
    width, height = int(calibration["image_width"]), int(calibration["image_height"])
    if image.shape[:2] != (height, width):
        raise ValueError("HOT3D RGB dimensions differ from calibration")
    # Use the current source calibration and a fixed pinhole grid for the clip.
    native = target_k
    if native is None:
        native = np.array([params[0] * focal_scale, params[0] * focal_scale, params[1], params[2]])
    common = (SE3(), width, height, None, float(calibration.get("max_solid_angle", 3.14)),
              str(calibration.get("serial_number", "")))
    src = CameraCalibration("camera-rgb", CameraModelType.FISHEYE624, params, *common)
    dst = CameraCalibration("camera-rgb-linear", CameraModelType.LINEAR, native, *common)
    warped = distort_by_calibration(image, dst, src)
    return np.rot90(warped, 3).copy(), native


@_atomic_output
def build_hot3d(*, clip_dir, sequence_dir, mano_dir, out_dir,
                start_frame=0, num_frames=150, focal_scale):
    _window(start_frame, num_frames)
    if not np.isfinite(focal_scale) or focal_scale <= 0:
        raise ValueError("focal_scale must be finite and positive")
    source = Path(clip_dir).resolve()
    clip = _clip_name(source.name)
    shapes = _hot3d_betas(sequence_dir)
    models = {}
    for side in ("left", "right"):
        with (Path(mano_dir) / f"MANO_{side.upper()}.pkl").open("rb") as handle:
            model = pickle.load(handle, encoding="latin1")
        models[side] = (_finite(np.asarray(model["hands_components"]), (45, 45), "MANO PCA basis"),
                        _finite(np.asarray(model["hands_mean"]), (45,), "MANO hand mean"))
    gt = {"timestamps_ns": np.zeros(num_frames, np.int64),
          "cam_rot_6d": np.zeros((num_frames, 6), np.float32),
          "cam_trans": np.zeros((num_frames, 3), np.float32),
          "rot6d_hand_convention": np.array("rows"),
          "clip_id": np.int32(int(clip[5:]))}
    for side in ("left", "right"):
        for key, dim in (("rot_6d", 6), ("aa", 45), ("trans", 3), ("pca", 15)):
            gt[f"{side}_{key}"] = np.zeros((num_frames, dim), np.float32)
        gt[f"{side}_valid"] = np.zeros(num_frames, bool)
        gt[f"{side}_betas"] = shapes[side]
    root, frames = _output(out_dir, clip)
    records, first_k, stored_k = [], None, None
    for output_i, source_i in enumerate(range(start_frame, start_frame + num_frames)):
        prefix = source / f"{source_i:06d}"
        info_path = Path(str(prefix) + ".info.json")
        camera_path = Path(str(prefix) + ".cameras.json")
        hands_path = Path(str(prefix) + ".hands.json")
        rgb_path = Path(str(prefix) + ".image_214-1.jpg")
        info = json.loads(info_path.read_text())
        camera = json.loads(camera_path.read_text())["214-1"]
        hands = json.loads(hands_path.read_text())
        if info["sequence_id"] != Path(sequence_dir).name:
            raise ValueError("sequence_dir must match the clip's sequence_id")
        if output_i and info["participant_id"] != gt["participant_id"].item():
            raise ValueError("HOT3D participant changed inside the requested clip")
        gt["sequence_id"], gt["participant_id"] = np.array(info["sequence_id"]), np.array(info["participant_id"])
        gt["timestamps_ns"][output_i] = int(info["image_timestamps_ns"]["214-1"])
        pose = camera["T_world_from_camera"]
        q = _finite(pose["quaternion_wxyz"], (4,), "camera quaternion")
        rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        gt["cam_rot_6d"][output_i] = _r6(rotation)
        gt["cam_trans"][output_i] = _finite(pose["translation_xyz"], (3,), "camera translation")
        for side in ("left", "right"):
            hand = hands.get(side, {})
            if "mano_pose" not in hand:
                continue
            mano_pose = hand["mano_pose"]
            wrist = _finite(mano_pose["wrist_xform"], (6,), f"{side} wrist")
            pca = _finite(mano_pose["thetas"], (15,), f"{side} PCA")
            components, mean = models[side]
            gt[f"{side}_rot_6d"][output_i] = _r6(Rotation.from_rotvec(wrist[:3]).as_matrix())
            gt[f"{side}_trans"][output_i] = wrist[3:]
            gt[f"{side}_pca"][output_i] = pca
            # The released StableHand AA cache contains the full MANO mean.
            gt[f"{side}_aa"][output_i] = pca @ components[:15] + mean
            gt[f"{side}_valid"][output_i] = True
        calibration = camera["calibration"]
        sensor = tuple(calibration.get(key) for key in ("serial_number", "image_width", "image_height"))
        if output_i == 0:
            first_sensor = sensor
        elif first_sensor != sensor:
            raise ValueError("HOT3D camera or resolution changed within the clip")
        image, native_k = _hot3d_warp(_image(rgb_path), calibration, focal_scale, first_k)
        if first_k is None:
            first_k = native_k
            stored_k = stored_intrinsics(native_k, camera["calibration"]["image_height"])
        target = frames / f"{output_i:06d}.png"
        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not write {target}")
        records.append({"source_frame": source_i, "source_rgb": str(rgb_path)})
    gt["image_intrinsics"] = first_k.astype(np.float32)
    return _finish(root, frames, clip, gt, {
        "dataset": "hot3d", "source_clip_dir": str(source), "source_sequence_dir": str(Path(sequence_dir).resolve()),
        "projectaria_tools_version": version("projectaria-tools"),
        "start_frame": start_frame, "num_frames": num_frames, "frames": records,
        "rgb_mode": "raw_fisheye624_to_pinhole", "focal_scale": focal_scale,
        "native_image_intrinsics": first_k.tolist(), "stored_image_intrinsics": stored_k.tolist(),
        "hand_rot6d": "rows", "mano_pose": "PCA15 @ hands_components[:15] + hands_mean",
        "validity": "mano_pose present (not image-field-of-view visibility)",
        "upstream_apply_r_w2d": True,
    })


@_atomic_output
def build_arctic(*, raw_seqs_dir, images_dir, subject, sequence, clip_id, out_dir,
                images_mode, start_frame=0, num_frames=150):
    window = _window(start_frame, num_frames)
    if images_mode not in ("raw", "undistorted"):
        raise ValueError("images_mode must explicitly be raw or undistorted")
    for label, text in (("subject", subject), ("sequence", sequence)):
        if Path(text).name != text or not text or text in (".", ".."):
            raise ValueError(f"{label} must be one path component")
    clip = _clip_name(clip_id)
    prefix = Path(raw_seqs_dir).resolve() / subject / sequence
    mano_path, camera_path = Path(str(prefix) + ".mano.npy"), Path(str(prefix) + ".egocam.dist.npy")
    # ARCTIC official raw annotations are pickled numpy dictionaries.
    mano = np.load(mano_path, allow_pickle=True).item()
    camera = np.load(camera_path, allow_pickle=True).item()
    rot = _finite(np.asarray(camera["R_k_cam_np"])[window], (num_frames, 3, 3), "W2C rotation").astype(np.float64)
    if (not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-4)
            or not np.allclose(np.linalg.det(rot), 1, rtol=0, atol=1e-4)):
        raise ValueError("ARCTIC W2C rotations must be proper orthonormal matrices")
    trans = _finite(np.asarray(camera["T_k_cam_np"])[window], (num_frames, 3, 1), "W2C translation").astype(np.float64)
    c2w = rot.transpose(0, 2, 1)
    k = _finite(camera["intrinsics"], (3, 3), "intrinsics").astype(np.float64)
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("ARCTIC focal lengths must be positive")
    native = np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], np.float32)
    gt = {
        "timestamps_ns": (np.arange(start_frame, start_frame + num_frames) * (1e9 / 30)).astype(np.int64),
        "cam_rot_6d": _r6(c2w), "cam_trans": (-np.einsum("tij,tj->ti", c2w, trans[:, :, 0])).astype(np.float32),
        "sequence_id": np.array(f"{subject}-{sequence}"), "participant_id": np.array(subject),
        "clip_id": np.int32(int(clip[5:])), "image_intrinsics": native,
        "rot6d_hand_convention": np.array(COLUMN_ROTATION_MARKER),
    }
    for side in ("left", "right"):
        hand = mano[side]
        aa = _finite(np.asarray(hand["rot"])[window], (num_frames, 3), f"{side} global rotation")
        gt[f"{side}_rot_6d"] = _r6(Rotation.from_rotvec(aa).as_matrix(), columns=True)
        for key, source_key, dim in (("aa", "pose", 45), ("trans", "trans", 3)):
            gt[f"{side}_{key}"] = _finite(np.asarray(hand[source_key])[window], (num_frames, dim), f"{side} {key}").astype(np.float32)
        gt[f"{side}_betas"] = _finite(hand["shape"], (10,), f"{side} shape").astype(np.float32)
        gt[f"{side}_valid"] = np.ones(num_frames, bool)
        gt[f"{side}_pca"] = np.zeros((num_frames, 15), np.float32)
    root, frames = _output(out_dir, clip)
    records, maps, image_shape = [], None, None
    dist = _finite(np.asarray(camera["dist8"]).reshape(-1), (8,), "dist8")
    for output_i, source_i in enumerate(range(start_frame, start_frame + num_frames)):
        # Official ARCTIC frame 00001 corresponds to raw annotation index 0.
        source = Path(images_dir).resolve() / subject / sequence / "0" / f"{source_i + 1:05d}.jpg"
        image = _image(source)
        if image_shape is None:
            image_shape = image.shape
        elif image.shape != image_shape:
            raise ValueError("ARCTIC image dimensions changed within the requested window")
        if images_mode == "raw":
            if maps is None:
                height, width = image.shape[:2]
                maps = cv2.initUndistortRectifyMap(k, dist, None, k, (width, height), cv2.CV_16SC2)
            image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
        target = frames / f"{output_i:06d}.png"
        if not cv2.imwrite(str(target), image):
            raise OSError(f"Could not write {target}")
        records.append({"source_annotation_frame": source_i, "source_image_number": source_i + 1,
                        "source_rgb": str(source)})
    return _finish(root, frames, clip, gt, {
        "dataset": "arctic",
        "start_frame": start_frame, "num_frames": num_frames, "frames": records,
        "rgb_mode": images_mode, "native_image_intrinsics": native.tolist(), "stored_image_intrinsics": native.tolist(),
        "hand_rot6d": "columns", "mano_pose": "raw pose/trans/shape, no extra hand mean",
        "validity": "ARCTIC annotation present throughout requested sequence window", "upstream_apply_r_w2d": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="dataset", required=True)
    hot = sub.add_parser("hot3d")
    for name in ("clip_dir", "sequence_dir", "mano_dir"):
        hot.add_argument(f"--{name}", required=True)
    hot.add_argument("--focal_scale", type=float, required=True, help="Official pinhole focal multiplier; 1.0 keeps the native focal")
    arctic = sub.add_parser("arctic")
    for name in ("raw_seqs_dir", "images_dir", "subject", "sequence", "clip_id"):
        arctic.add_argument(f"--{name}", required=True)
    arctic.add_argument("--images_mode", choices=("raw", "undistorted"), required=True)
    for command in (hot, arctic):
        command.add_argument("--out_dir", required=True)
        command.add_argument("--start_frame", type=int, default=0)
        command.add_argument("--num_frames", type=int, default=150)
    args = vars(parser.parse_args())
    dataset = args.pop("dataset")
    result = (build_hot3d if dataset == "hot3d" else build_arctic)(**args)
    print(json.dumps({"gt_cache": result["gt_cache"], "frames_dir": result["frames_dir"],
                      "upstream_arguments": result["upstream_arguments"]}, indent=2))


if __name__ == "__main__":
    main()
