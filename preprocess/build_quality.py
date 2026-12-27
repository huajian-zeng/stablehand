"""Build per-frame proposal-quality labels with batched MANO FK."""

import argparse
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation as SciRotation
from tqdm import tqdm

from preprocess.io_utils import atomic_savez_compressed, binary_mask, cache_identity
from utils.mano import create_mano_layers
from utils.calibration import clip_names
from utils.validation import COLUMN_ROTATION_MARKER


OPENPOSE21_TO_MANO16 = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]


def rot6d_to_mat_row_batch(r6d: np.ndarray) -> np.ndarray:
    """Batched 6D → 3x3, row convention (matches clip storage)."""
    a1 = r6d[..., :3].astype(np.float64)
    a2 = r6d[..., 3:6].astype(np.float64)
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-2)


def rot6d_to_mat_cols_batch(r6d: np.ndarray) -> np.ndarray:
    """Decode batched first-two-column 6D storage to rotation matrices."""
    a1 = r6d[..., :3].astype(np.float64)
    a2 = r6d[..., 3:6].astype(np.float64)
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def quat_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    """Batched quaternion (wxyz) → rotation matrix. q: (..., 4) → (..., 3, 3)."""
    q = q.astype(np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1)
    row1 = np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1)
    row2 = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def rmat_to_aa_batch(R: np.ndarray) -> np.ndarray:
    """Batched 3x3 → rotation vector, stable through the pi singularity."""
    matrices = np.asarray(R, dtype=np.float64)
    original_shape = matrices.shape[:-2]
    flat = matrices.reshape(-1, 3, 3)
    valid = np.isfinite(flat).all(axis=(1, 2)) & (np.linalg.det(flat) > 0.0)
    aa = np.zeros((len(flat), 3), dtype=np.float64)
    if valid.any():
        aa[valid] = SciRotation.from_matrix(flat[valid]).as_rotvec()
    return aa.reshape(original_shape + (3,)).astype(np.float32)


def released_arctic_axis_angle(rotation):
    """Use the Rodrigues conversion used for the released ARCTIC quality labels."""
    trace = np.trace(rotation, axis1=-2, axis2=-1)
    theta = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
    skew = rotation - rotation.swapaxes(-1, -2)
    axis = skew[..., [2, 0, 1], [1, 2, 0]]
    scale = np.where(theta < 1e-6, 0.0, theta / (2.0 * np.sin(theta) + 1e-12))
    result = (axis * scale[..., None]).astype(np.float32)
    singular = (theta > np.pi / 2) & ((np.pi - theta < 1e-7) | (np.linalg.norm(axis, axis=-1) < 1e-7))
    if singular.any():
        result[singular] = rmat_to_aa_batch(rotation[singular])
    return result


@torch.no_grad()
def gt_mano_fk_batch(mano_layer, rot6d_row, hand_aa, trans, betas_10,
                     rot6d_convention="rows", released_arctic=False):
    """Batch MANO FK → (T, 16, 3) joints in world frame + (T, 3, 3) world-frame wrist R."""
    if rot6d_convention == "cols":
        R = rot6d_to_mat_cols_batch(rot6d_row)
    elif rot6d_convention == "rows":
        R = rot6d_to_mat_row_batch(rot6d_row)
    else:
        raise ValueError(f"rot6d_convention must be rows|cols, got {rot6d_convention!r}")
    aa_go = released_arctic_axis_angle(R) if released_arctic else rmat_to_aa_batch(R)
    T = rot6d_row.shape[0]
    betas_t = torch.from_numpy(betas_10).float().unsqueeze(0).expand(T, -1)
    out = mano_layer(
        betas=betas_t,
        global_orient=torch.from_numpy(aa_go).float(),
        hand_pose=torch.from_numpy(hand_aa.astype(np.float32)).float(),
        transl=torch.from_numpy(trans.astype(np.float32)).float(),
        return_verts=True,
    )
    return out.joints.numpy().astype(np.float64), R


def lift_wilor_joints(cam_joints_21, cam_rot6d, cam_trans):
    """Lift WiLoR 21 OpenPose joints (T, 21, 3) → world + remap to MANO 16."""
    R_wc = rot6d_to_mat_row_batch(cam_rot6d)
    t_wc = cam_trans.astype(np.float64)
    world_21 = np.einsum("tij,tkj->tki", R_wc, cam_joints_21) + t_wc[:, None, :]
    return world_21[:, OPENPOSE21_TO_MANO16, :], R_wc


def process_clip(cid, gt_dir, wilor_dir, out_dir, mano_layers, skip_existing=False,
                 hand_rot6d_convention="auto", released_arctic=False):
    if clip_names([cid]) != [cid]:
        raise ValueError("Expected a canonical clip name")
    gt_path = os.path.join(gt_dir, f"{cid}.npz")
    w_path = os.path.join(wilor_dir, f"{cid}.npz")
    missing = [path for path in (gt_path, w_path) if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            f"missing required input(s) for {cid}: {missing}; "
            "download the cache or pass --gt_dir/--wilor_dir")
    out_l = os.path.join(out_dir, f"{cid}_left.npz")
    out_r = os.path.join(out_dir, f"{cid}_right.npz")
    if skip_existing and os.path.exists(out_l) and os.path.exists(out_r):
        return True

    with np.load(gt_path, allow_pickle=False) as z:
        gt = {key: z[key] for key in z.files}
    with np.load(w_path, allow_pickle=False) as z:
        w = {key: z[key] for key in z.files}

    dataset = cache_identity(gt, cid, label=gt_path)
    dataset = cache_identity(w, cid, dataset, label=w_path)
    stored_marker = str(gt.get("rot6d_hand_convention", ""))
    if hand_rot6d_convention == "auto":
        if stored_marker not in (COLUMN_ROTATION_MARKER, "rows"):
            raise ValueError("Unmarked GT rotations require --hand_rot6d_convention rows or cols. Use rows for released HOT3D.")
        hand_convention = "cols" if stored_marker == COLUMN_ROTATION_MARKER else "rows"
    else:
        hand_convention = hand_rot6d_convention
        if stored_marker and stored_marker != {"rows": "rows", "cols": COLUMN_ROTATION_MARKER}[hand_convention]:
            raise ValueError(f"{gt_path}: hand rotation convention disagrees with cache metadata")

    if released_arctic and (stored_marker != COLUMN_ROTATION_MARKER or "dataset" in gt):
        raise ValueError("Use --released_arctic_labels only with the downloaded ARCTIC GT")
    cam_rot6d = gt["cam_rot_6d"]
    cam_trans = gt["cam_trans"]
    if cam_trans.ndim != 2 or not len(cam_trans):
        raise ValueError(f"{gt_path}: expected nonempty camera translations")
    T = len(cam_trans)
    if "indices" in w and not np.array_equal(w["indices"], np.arange(T)):
        raise ValueError(f"{w_path}: indices must match the GT frame order")
    metadata = {"clip_id": np.array(cid)}
    if dataset is not None:
        metadata["dataset"] = np.array(dataset)

    outputs = []
    for hand, side, is_right in [("left", "L", False), ("right", "R", True)]:
        layer = mano_layers[is_right]
        rot6d = gt[f"{hand}_rot_6d"]
        aa_45 = gt[f"{hand}_aa"]
        trans = gt[f"{hand}_trans"]
        betas = gt[f"{hand}_betas"].astype(np.float32)
        valid = binary_mask(gt[f"{hand}_valid"], (T,), f"{gt_path}: {hand}_valid")
        present = binary_mask(w[f"{side}_present"], (T,), f"{w_path}: {side}_present")
        expected = ((rot6d, (T, 6)),
                    (aa_45, (T, 45)), (trans, (T, 3)), (betas, (10,)),
                    (cam_rot6d, (T, 6)), (cam_trans, (T, 3)),
                    (w[f"{side}_q"], (T, 4)), (w[f"{side}_cam_joints"], (T, 21, 3)))
        if any(value.shape != shape or value.dtype.kind not in "iuf" for value, shape in expected):
            raise ValueError(f"{cid}/{hand}: GT/proposal frame counts or shapes differ")
        if (not all(np.isfinite(value).all() for value in (betas, cam_rot6d, cam_trans))
                or not all(np.isfinite(value[valid]).all() for value in (rot6d, aa_45, trans))
                or not np.isfinite(w[f"{side}_cam_joints"][present]).all()
                or not np.isfinite(w[f"{side}_q"][present]).all()):
            raise ValueError(f"{cid}/{hand}: non-finite valid GT or detected proposal values")
        if np.any(np.abs(np.linalg.norm(w[f"{side}_q"][present], axis=-1) - 1) > 2e-3):
            raise ValueError(f"{cid}/{hand}: proposal quaternion is not unit length")
        mask = valid & present

        mpjpe_wrist = np.zeros(T, dtype=np.float32)
        mpjpe_fingers = np.zeros(T, dtype=np.float32)
        mpjpe_fingers_rot = np.zeros(T, dtype=np.float32)
        mpjpe_perjoint_world = np.zeros((T, 16), dtype=np.float32)
        mpjpe_perjoint_rot = np.zeros((T, 15), dtype=np.float32)

        if mask.any():
            gt_j16, R_gt_wrist = gt_mano_fk_batch(
                layer, rot6d, aa_45, trans, betas,
                rot6d_convention=hand_convention,
                released_arctic=released_arctic)
            cam_j21 = w[f"{side}_cam_joints"].astype(np.float64)
            wilor_j16, R_wc = lift_wilor_joints(cam_j21, cam_rot6d, cam_trans)
            err = np.linalg.norm(wilor_j16 - gt_j16, axis=-1) * 1000.0
            mpjpe_wrist[mask] = err[mask, 0].astype(np.float32)
            mpjpe_fingers[mask] = err[mask, 1:].mean(axis=-1).astype(np.float32)
            mpjpe_perjoint_world[mask] = err[mask].astype(np.float32)

            R_cam_wrist = quat_to_rotmat_batch(w[f"{side}_q"].astype(np.float64))
            R_pred_world = np.einsum("tij,tjk->tik", R_wc, R_cam_wrist)
            R_align = np.einsum("tij,tkj->tik", R_gt_wrist, R_pred_world)
            pred_rel = wilor_j16[:, 1:] - wilor_j16[:, 0:1]
            pred_aligned = np.einsum("tij,tkj->tki", R_align, pred_rel)
            gt_rel = gt_j16[:, 1:] - gt_j16[:, 0:1]
            finger_rot_err_perjoint = np.linalg.norm(
                pred_aligned - gt_rel, axis=-1) * 1000.0
            finger_rot_err = finger_rot_err_perjoint.mean(-1)
            mpjpe_fingers_rot[mask] = finger_rot_err[mask].astype(np.float32)
            mpjpe_perjoint_rot[mask] = finger_rot_err_perjoint[mask].astype(np.float32)

        metrics = dict(mpjpe_wrist_world=mpjpe_wrist, mpjpe_fingers_world=mpjpe_fingers,
                       mpjpe_fingers_rot_aligned=mpjpe_fingers_rot,
                       mpjpe_perjoint_world=mpjpe_perjoint_world,
                       mpjpe_perjoint_rot_aligned=mpjpe_perjoint_rot)
        if any(not np.isfinite(values).all() for values in metrics.values()):
            raise ValueError(f"{cid}/{hand}: non-finite quality values")
        outputs.append((out_l if hand == "left" else out_r, hand, metrics))
    for out_path, hand, metrics in outputs:
        atomic_savez_compressed(out_path, hand=np.array(hand), **metadata, **metrics)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", default="data/hot3d/clips_gt")
    ap.add_argument("--wilor_dir", default="data/hot3d/wilor_proposals")
    ap.add_argument("--out_dir", default="outputs/preprocess/quality")
    ap.add_argument("--mano_dir", default="data_loaders/mano_models")
    ap.add_argument("--mano_left_convention", choices=("patched", "official"), default="patched")
    ap.add_argument("--released_arctic_labels", action="store_true",
                    help="Use the wrist rotation conversion for the released ARCTIC labels")
    ap.add_argument("--clips", help="Comma-separated clip IDs. Omit to process all clips.")
    ap.add_argument(
        "--hand_rot6d_convention", choices=("auto", "rows", "cols"), default="auto",
        help="Use auto for marked annotations and rows for released HOT3D.")
    ap.add_argument(
        "--shard", default="0/1",
        help="Process shard k/n of the sorted clip list (zero-based k).",
    )
    write_mode = ap.add_mutually_exclusive_group()
    write_mode.add_argument(
        "--skip-existing", "--skip_existing", dest="skip_existing",
        action="store_true", help="Trust and skip existing left/right output pairs.",
    )
    write_mode.add_argument(
        "--overwrite", dest="skip_existing", action="store_false",
        help="Recompute clips even when both outputs already exist.",
    )
    ap.set_defaults(skip_existing=False)
    args = ap.parse_args()

    for flag, directory in (("--gt_dir", args.gt_dir),
                            ("--wilor_dir", args.wilor_dir),
                            ("--mano_dir", args.mano_dir)):
        if not os.path.isdir(directory):
            raise FileNotFoundError(
                f"{flag} directory not found: {directory}; "
                "download the required cache/model files or pass the correct path")
    for filename in ("MANO_LEFT.pkl", "MANO_RIGHT.pkl"):
        path = os.path.join(args.mano_dir, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"MANO model not found: {path}; download it from mano.is.tue.mpg.de")

    try:
        shard_idx, num_shards = (int(x) for x in args.shard.split("/", 1))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("--shard must have form k/n, for example 3/16") from exc
    if num_shards <= 0 or not 0 <= shard_idx < num_shards:
        raise ValueError(
            f"--shard requires 0 <= k < n and n > 0, got {args.shard!r}")

    if args.clips is not None:
        try:
            clips_all = clip_names(args.clips.split(","))
        except ValueError as exc:
            ap.error(f"--clips: {exc}")
    else:
        clips_all = sorted(f[:-4] for f in os.listdir(args.gt_dir)
                           if f.startswith("clip-") and f.endswith(".npz"))
    if not clips_all:
        raise RuntimeError(f"no GT clips found in {args.gt_dir}")
    clips = clips_all[shard_idx::num_shards]
    print(f"Processing {len(clips)}/{len(clips_all)} clips (shard "
          f"{shard_idx}/{num_shards}) → {args.out_dir} "
          f"(skip_existing={args.skip_existing})")
    left, right = create_mano_layers(args.mano_dir, args.mano_left_convention)
    mano_layers = {False: left, True: right}
    os.makedirs(args.out_dir, exist_ok=True)
    n_ok = 0
    for c in tqdm(clips):
        if process_clip(c, args.gt_dir, args.wilor_dir, args.out_dir,
                        mano_layers, skip_existing=args.skip_existing,
                        hand_rot6d_convention=args.hand_rot6d_convention,
                        released_arctic=args.released_arctic_labels):
            n_ok += 1
    print(f"Done. ok={n_ok}/{len(clips)}")


if __name__ == "__main__":
    main()
