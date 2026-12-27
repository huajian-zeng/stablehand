"""WiLoR proposals and visual features for aligned dataset frames.

Convert OpenCV BGR to RGB before ViTDetDataset applies its crop transform.
The detector confidence is stored for each hand.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import roma
import torch
import torch.nn as nn
from torch.utils.data._utils.collate import default_collate

from scipy.spatial.transform import Rotation


def _rotmat_to_quat(matrix):
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]]


WRIST_KP_IDX = 0

_WILOR_ROOT = _CKPT_PATH = _CFG_PATH = _YOLO_PATH = _MANO_DIR = _MEAN_PARAMS = None
_PIPE = {"model": None, "detector": None, "cfg": None, "vit_state": None,
         "device": None, "dtype": None}


def configure(*, repo, checkpoint, config, detector, mano_dir, mean_params):
    global _WILOR_ROOT, _CKPT_PATH, _CFG_PATH, _YOLO_PATH, _MANO_DIR, _MEAN_PARAMS
    if _PIPE["model"] is not None:
        raise RuntimeError("Use a new process to configure another WiLoR model")
    _WILOR_ROOT, _CKPT_PATH, _CFG_PATH, _YOLO_PATH, _MANO_DIR, _MEAN_PARAMS = (
        Path(path).resolve(strict=True) for path in (repo, checkpoint, config, detector, mano_dir, mean_params))
    if not (_WILOR_ROOT / "wilor").is_dir():
        raise FileNotFoundError(f"Missing wilor package in {_WILOR_ROOT}")
    for path in (_CKPT_PATH, _CFG_PATH, _YOLO_PATH, _MEAN_PARAMS, _MANO_DIR / "MANO_RIGHT.pkl"):
        if not path.is_file():
            raise FileNotFoundError(path)


def _install_pyrender_stub() -> None:
    """Avoid importing libGLU for an inference path that never renders."""
    if "pyrender" in sys.modules and getattr(sys.modules["pyrender"], "__stablehand_stub__", False):
        return

    class _Stub:
        __stablehand_stub__ = True

        def __getattr__(self, _name):
            return _Stub()

        def __call__(self, *_args, **_kwargs):
            return _Stub()

        def __iter__(self):
            return iter(())

    sys.modules["pyrender"] = _Stub()


def _install_lightning_stub() -> None:
    """Provide the tiny Lightning surface imported by WiLoR."""
    if "pytorch_lightning" in sys.modules and getattr(
            sys.modules["pytorch_lightning"], "__stablehand_stub__", False):
        return

    def _identity(fn):
        return fn

    class _LightningModule(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            for key, value in kwargs.items():
                setattr(self, key, value)

        def save_hyperparameters(self, *_args, **_kwargs):
            return None

    pl = types.ModuleType("pytorch_lightning")
    pl.__stablehand_stub__ = True
    utilities = types.ModuleType("pytorch_lightning.utilities")
    rank_zero = types.ModuleType("pytorch_lightning.utilities.rank_zero")
    loggers = types.ModuleType("pytorch_lightning.loggers")
    rank_zero.rank_zero_only = _identity
    utilities.rank_zero_only = _identity
    utilities.rank_zero = rank_zero
    loggers.Logger = object
    pl.utilities = utilities
    pl.LightningModule = _LightningModule
    pl.Callback = object
    pl.loggers = loggers
    for name, module in (
        ("pytorch_lightning", pl),
        ("pytorch_lightning.utilities", utilities),
        ("pytorch_lightning.utilities.rank_zero", rank_zero),
        ("pytorch_lightning.loggers", loggers),
    ):
        sys.modules[name] = module


def _init_pipe(device: str, dtype: torch.dtype) -> None:
    if _PIPE["model"] is not None:
        if _PIPE["device"] != device or _PIPE["dtype"] != dtype:
            raise RuntimeError(
                "WiLoR is process-global; use one device/dtype per process "
                f"(loaded {_PIPE['device']}/{_PIPE['dtype']}, requested {device}/{dtype})")
        return

    if _WILOR_ROOT is None:
        raise RuntimeError("Call configure() before running WiLoR")
    _install_lightning_stub()
    _install_pyrender_stub()
    if str(_WILOR_ROOT) not in sys.path:
        sys.path.insert(0, str(_WILOR_ROOT))

    from wilor.configs import get_config
    from wilor.models.wilor import WiLoR
    from ultralytics import YOLO

    cfg = get_config(str(_CFG_PATH), update_cachedir=True)
    cfg.defrost()
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS", None)
    cfg.MANO.DATA_DIR = str(_MANO_DIR)
    cfg.MANO.MODEL_PATH = str(_MANO_DIR)
    cfg.MANO.MEAN_PARAMS = str(_MEAN_PARAMS)
    cfg.freeze()
    model = WiLoR(cfg, init_renderer=False)
    checkpoint = torch.load(_CKPT_PATH, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys:
        raise RuntimeError(f"WiLoR checkpoint missing keys: {incompatible.missing_keys[:10]}")
    model.eval().to(device=device, dtype=dtype)
    detector = YOLO(str(_YOLO_PATH))
    detector.to(device)

    vit_state = {"output": None}

    def _vit_hook(_module, _inputs, output):
        vit_state["output"] = (
            output[3].detach()
            if isinstance(output, (tuple, list)) and len(output) >= 4 and torch.is_tensor(output[3])
            else None
        )

    model.backbone.register_forward_hook(_vit_hook)
    _PIPE.update(model=model, detector=detector, cfg=cfg, vit_state=vit_state,
                 device=device, dtype=dtype)


def _empty_output(length: int, hand_conf: float,
                  iou_threshold: float, rescale_factor: float) -> dict[str, np.ndarray]:
    out = {
        "L_present": np.zeros(length, np.uint8),
        "R_present": np.zeros(length, np.uint8),
        "L_conf": np.zeros(length, np.float32),
        "R_conf": np.zeros(length, np.float32),
        "L_poses": np.zeros((length, 15, 3), np.float32),
        "R_poses": np.zeros((length, 15, 3), np.float32),
        "L_t": np.zeros((length, 3), np.float32),
        "R_t": np.zeros((length, 3), np.float32),
        "L_q": np.tile(np.array([1, 0, 0, 0], np.float32), (length, 1)),
        "R_q": np.tile(np.array([1, 0, 0, 0], np.float32), (length, 1)),
        "L_beta": np.zeros((length, 10), np.float32),
        "R_beta": np.zeros((length, 10), np.float32),
        "L_cam_joints": np.zeros((length, 21, 3), np.float32),
        "R_cam_joints": np.zeros((length, 21, 3), np.float32),
        "L_visual": np.zeros((length, 1280), np.float32),
        "R_visual": np.zeros((length, 1280), np.float32),
        "indices": np.arange(length, dtype=np.int64),
        "wilor_hand_conf": np.float32(hand_conf),
        "wilor_iou_threshold": np.float32(iou_threshold),
        "wilor_rescale_factor": np.float32(rescale_factor),
    }
    return out


def _read_batch(frame_paths: Sequence[str], lo: int, hi: int) -> tuple[list[np.ndarray], list[int]]:
    images, frame_indices = [], []
    for frame_idx in range(lo, hi):
        image = cv2.imread(
            str(frame_paths[frame_idx]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode frame {frame_idx}")
        images.append(image)
        frame_indices.append(frame_idx)
    return images, frame_indices


def _to_device(batch: dict, device: str, dtype: torch.dtype) -> dict:
    moved = {}
    for key, value in batch.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif value.is_floating_point():
            moved[key] = value.to(device=device, dtype=dtype, non_blocking=True)
        else:
            moved[key] = value.to(device=device, non_blocking=True)
    return moved


def _iter_ranges(length: int, batch_size: int) -> Iterable[tuple[int, int]]:
    for lo in range(0, length, batch_size):
        yield lo, min(length, lo + batch_size)


def _run_frames(
    frame_paths: Sequence[str],
    f_img_pixels: float = 1000.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    hand_conf: float = 0.3,
    iou_threshold: float = 0.5,
    rescale_factor: float = 2.5,
    progress: bool = True,
    frame_batch_size: int = 16,
    hand_batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Run WiLoR with batched detection and hand crops."""
    if frame_batch_size < 1 or hand_batch_size < 1:
        raise ValueError("frame_batch_size and hand_batch_size must be positive")

    _init_pipe(device, dtype)
    model = _PIPE["model"]
    detector = _PIPE["detector"]
    cfg = _PIPE["cfg"]
    vit_state = _PIPE["vit_state"]
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils.renderer import cam_crop_to_full

    length = len(frame_paths)
    out = _empty_output(length, hand_conf, iou_threshold, rescale_factor)
    ranges: Iterable[tuple[int, int]] = _iter_ranges(length, frame_batch_size)
    if progress:
        from tqdm import tqdm
        ranges = tqdm(list(ranges), desc="WiLoR", dynamic_ncols=True)

    for lo, hi in ranges:
        images_bgr, frame_indices = _read_batch(frame_paths, lo, hi)
        if not images_bgr:
            continue
        detections = detector(images_bgr, conf=hand_conf, iou=iou_threshold, verbose=False)
        if len(detections) != len(images_bgr):
            raise RuntimeError(f"Detector returned mismatched frame count for {lo}:{hi}")

        crop_items: list[dict] = []
        crop_meta: list[tuple[int, bool, float]] = []
        for image_bgr, frame_idx, detection in zip(images_bgr, frame_indices, detections):
            boxes, rights, confs = [], [], []
            for det in detection:
                data = det.boxes.data.detach().cpu().numpy().reshape(-1)
                if data.size < 6:
                    continue
                boxes.append(data[:4])
                rights.append(float(det.boxes.cls.detach().cpu().numpy().reshape(-1)[0]))
                confs.append(float(det.boxes.conf.detach().cpu().numpy().reshape(-1)[0]))
            if not boxes:
                continue
            image_for_vit = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            dataset = ViTDetDataset(
                cfg,
                image_for_vit,
                np.stack(boxes).astype(np.float32),
                np.asarray(rights, np.float32),
                rescale_factor=rescale_factor,
            )
            for hand_idx in range(len(dataset)):
                crop_items.append(dataset[hand_idx])
                crop_meta.append((frame_idx, bool(rights[hand_idx] > 0.5), confs[hand_idx]))

        for crop_lo, crop_hi in _iter_ranges(len(crop_items), hand_batch_size):
            batch = _to_device(default_collate(crop_items[crop_lo:crop_hi]), device, dtype)
            meta = crop_meta[crop_lo:crop_hi]
            vit_state["output"] = None
            with torch.inference_mode():
                preds = model(batch)

            img_size = batch["img_size"].float()
            pred_cam = preds["pred_cam"].float()
            right_tensor = batch["right"].float()
            pred_cam_signed = pred_cam.clone()
            pred_cam_signed[:, 1] = (2.0 * right_tensor - 1.0) * pred_cam[:, 1]
            cam_t_full = cam_crop_to_full(
                pred_cam_signed,
                batch["box_center"].float(),
                batch["box_size"].float(),
                img_size,
                focal_length=float(f_img_pixels),
            ).detach().cpu().numpy()

            global_rot = preds["pred_mano_params"]["global_orient"].float()
            hand_rot = preds["pred_mano_params"]["hand_pose"].float()
            betas = preds["pred_mano_params"]["betas"].float().detach().cpu().numpy()
            joints = preds["pred_keypoints_3d"].float().detach().cpu().numpy()
            global_aa = roma.rotmat_to_rotvec(global_rot).detach().cpu().numpy()
            hand_aa = roma.rotmat_to_rotvec(hand_rot).detach().cpu().numpy()
            global_rot_np = global_rot.detach().cpu().numpy()
            vit = vit_state["output"]
            if vit is None:
                raise RuntimeError("WiLoR backbone did not return the required 1280-D visual features")
            visual = vit.float().mean(dim=(2, 3)).detach().cpu().numpy()

            for row, (frame_idx, is_right, confidence) in enumerate(meta):
                hand = "R" if is_right else "L"
                if out[f"{hand}_present"][frame_idx]:
                    continue
                pose = hand_aa[row].copy()
                orient = global_aa[row, 0].copy()
                keypoints = joints[row].copy()
                orient_rot = global_rot_np[row, 0].copy()
                if not is_right:
                    keypoints[:, 0] *= -1
                    orient[1:3] *= -1
                    pose[:, 1:3] *= -1
                    orient_rot = roma.rotvec_to_rotmat(torch.from_numpy(orient)).numpy()

                wrist = keypoints[WRIST_KP_IDX] + cam_t_full[row]
                cam_joints = keypoints + cam_t_full[row][None]
                out[f"{hand}_present"][frame_idx] = 1
                out[f"{hand}_conf"][frame_idx] = np.float32(confidence)
                out[f"{hand}_poses"][frame_idx] = pose.astype(np.float32)
                out[f"{hand}_t"][frame_idx] = wrist.astype(np.float32)
                out[f"{hand}_q"][frame_idx] = _rotmat_to_quat(orient_rot).astype(np.float32)
                out[f"{hand}_beta"][frame_idx] = betas[row].astype(np.float32)
                out[f"{hand}_cam_joints"][frame_idx] = cam_joints.astype(np.float32)
                out[f"{hand}_visual"][frame_idx] = visual[row].astype(np.float32)

    return out


def run_wilor(*, min_frame_batch_size: int = 1,
              min_hand_batch_size: int = 1, **kwargs):
    """Retry on CUDA OOM with smaller hand batches, then smaller frame batches."""
    frame_batch = int(kwargs.pop("frame_batch_size", 16))
    hand_batch = int(kwargs.pop("hand_batch_size", 64))
    while True:
        try:
            return _run_frames(
                frame_batch_size=frame_batch,
                hand_batch_size=hand_batch,
                **kwargs,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            if not is_oom:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            old = (frame_batch, hand_batch)
            if hand_batch > min_hand_batch_size:
                hand_batch = max(min_hand_batch_size, hand_batch // 2)
            elif frame_batch > min_frame_batch_size:
                frame_batch = max(min_frame_batch_size, frame_batch // 2)
            else:
                raise
            print(
                f"[WiLoR] CUDA OOM at frame/hand batch {old}; "
                f"retrying with {(frame_batch, hand_batch)}",
                flush=True,
            )
