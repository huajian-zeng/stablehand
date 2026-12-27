"""Compute per-hand depth features from VGGT-Omega for the Quality Network."""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from preprocess.io_utils import atomic_savez_compressed, binary_mask, cache_identity
from utils.calibration import clip_names
from utils.validation import positive_int

R_W2D = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def depth_signal_one(clip_name, wilor_dir, vggt_dir, out_dir=None, rot_w2d=False):
    """Return the status and a depth feature array of shape (T, 2, 3)."""
    if clip_names([clip_name]) != [clip_name]:
        raise ValueError("Expected a canonical clip name")
    out_path = os.path.join(out_dir, f"{clip_name}.npz") if out_dir else None
    wp = os.path.join(wilor_dir, f"{clip_name}.npz")
    vp = os.path.join(vggt_dir, f"{clip_name}.npz")
    missing = [path for path in (wp, vp) if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            f"missing required input(s) for {clip_name}: {missing}; "
            "pass complete WiLoR and full VGGT cache directories")
    with np.load(wp, allow_pickle=False) as z:
        w = {key: z[key] for key in z.files}
    with np.load(vp, allow_pickle=False) as z:
        v = {key: z[key] for key in z.files}
    dataset = cache_identity(w, clip_name, label=wp)
    dataset = cache_identity(v, clip_name, dataset, label=vp)
    if dataset is not None and rot_w2d != (dataset == "hot3d"):
        raise ValueError(f"{clip_name}: rotation flag does not match cache dataset")
    if "depth" not in v:
        raise KeyError(
            f"{vp}: missing dense depth. Use --save_dense_depth during feature extraction.")
    depth = v["depth"]
    K = v["camera_intrinsics"]
    if depth.ndim != 3 or min(depth.shape) <= 0 or depth.dtype.kind not in "iuf":
        raise ValueError(f"{vp}: depth must have nonempty real (T,H,W) shape")
    depth = depth.astype(np.float32)
    T, H, W = depth.shape
    if "indices" in w and not np.array_equal(w["indices"], np.arange(T)):
        raise ValueError(f"{wp}: indices must match the depth frame order")
    if (K.shape != (T, 3, 3) or K.dtype.kind not in "iuf"
            or not np.isfinite(K).all() or np.any(K[:, [0, 1], [0, 1]] <= 0)):
        raise ValueError(f"{vp}: camera_intrinsics must be finite (T,3,3) with positive focal lengths")
    K = K.astype(np.float64)
    sig = np.zeros((T, 2, 3), dtype=np.float32)
    sig[:, :, 1] = 1.0
    for si, (pk, jk) in enumerate((("L_present", "L_cam_joints"),
                                   ("R_present", "R_cam_joints"))):
        pres = binary_mask(w[pk], (T,), f"{wp}: {pk}")
        joints = w[jk]
        if joints.shape != (T, 21, 3) or joints.dtype.kind not in "iuf" or not np.isfinite(joints[pres]).all():
            raise ValueError(f"{wp}: proposal and depth frames must match, with finite detected joints")
        joints = joints.astype(np.float64)
        if rot_w2d:
            joints = joints @ R_W2D.T
        for t in range(T):
            if not pres[t]:
                continue
            X, Y, Z = joints[t, :, 0], joints[t, :, 1], joints[t, :, 2]
            ok = Z > 1e-3
            fx, fy = K[t, 0, 0], K[t, 1, 1]
            cx, cy = K[t, 0, 2], K[t, 1, 2]
            u = np.round(fx * X / np.maximum(Z, 1e-6) + cx).astype(int)
            vv = np.round(fy * Y / np.maximum(Z, 1e-6) + cy).astype(int)
            ok &= (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
            if not ok.any():
                continue
            zd = depth[t, vv[ok], u[ok]]
            good = np.isfinite(zd) & (zd > 1e-3)
            if not good.any():
                continue
            z_vggt = float(np.median(zd[good]))
            ratio = float(np.median(Z[ok][good] / zd[good]))
            frac = float((ok & np.isfinite(Z)).sum() * (good.mean()) / 21.0)
            sig[t, si] = [z_vggt, ratio, frac]
    if out_path:
        metadata = {"dataset": np.array(dataset)} if dataset is not None else {}
        atomic_savez_compressed(out_path, depth_signal=sig, clip_id=np.array(clip_name), **metadata)
    return "ok", sig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wilor_dir", default="data/hot3d/wilor_proposals")
    p.add_argument("--vggt_dir", required=True, help="Directory with dense VGGT-Omega depth and intrinsics")
    p.add_argument("--out_dir", default="outputs/preprocess/depth_signal")
    p.add_argument("--workers", type=positive_int, default=4)
    p.add_argument("--rot_w2d", action="store_true",
                   help="rotate joints by R_W2D before projection (HOT3D only)")
    args = p.parse_args()
    if not os.path.isdir(args.wilor_dir):
        raise FileNotFoundError(
            f"--wilor_dir directory not found: {args.wilor_dir}; "
            "download the proposal cache or pass the correct path")
    if not os.path.isdir(args.vggt_dir):
        raise FileNotFoundError(
            f"--vggt_dir directory not found: {args.vggt_dir}; pass a full VGGT cache")
    if (os.path.realpath(args.wilor_dir) == os.path.realpath("data/hot3d/wilor_proposals")
            and not args.rot_w2d):
        raise ValueError("--rot_w2d is mandatory for HOT3D's rot90 image convention")

    os.makedirs(args.out_dir, exist_ok=True)
    clips = sorted(os.path.basename(f)[:-4]
                   for f in glob.glob(os.path.join(args.wilor_dir, "clip-*.npz")))
    if not clips:
        raise RuntimeError(f"no proposal clips found in {args.wilor_dir}")
    stats = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(depth_signal_one, c, args.wilor_dir, args.vggt_dir,
                          args.out_dir, args.rot_w2d) for c in clips]
        for fu in futs:
            s, _ = fu.result()
            stats[s] = stats.get(s, 0) + 1
    print(f"done ({args.out_dir}): {stats}")


if __name__ == "__main__":
    main()
