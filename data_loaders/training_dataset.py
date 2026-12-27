"""Training dataset for StableHand."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data_loaders.clip_dataset import ClipMotionLoader, collate_dual_hand
from preprocess.io_utils import binary_mask, cache_identity
from utils.calibration import clip_names, training_splits
from utils.dataset_config import (
    validate_dataset_cache, validate_dataset_config, validate_dataset_normalizer,
)
from utils.validation import validate_positive_values


QN_MIN_CONFIDENCE = 0.1
QUALITY_FIELDS = ("mpjpe_wrist_world", "mpjpe_fingers_rot_aligned")


def qn_targets(sample):
    detected = (sample["proposal_conf"] > QN_MIN_CONFIDENCE).repeat_interleave(2, dim=-1)
    return detected & torch.isfinite(sample["mpjpe_percomp"])


def uses_joint_motion_loss(config):
    return config["train_mode"] == "dit_only" and (
        config["lambda_joint_vel"] > 0 or config["lambda_joint_acc"] > 0
    )


def read_training_sigma(config, ids):
    path = config["adaptive_sigma_file"]
    validate_dataset_cache(path, config["dataset"])
    with np.load(path, allow_pickle=False) as artifact:
        count = artifact.get("clip_count")
        if ("dataset" not in artifact or count is None or count.shape != () or
                count.dtype.kind not in "iu" or count.item() != len(ids)):
            raise ValueError(f"{path}: rebuild sigma using only this recipe's training clip list")
        sources = artifact.get("source_clips")
        if (sources is None or sources.ndim != 1 or
                set(clip_names(sources.tolist(), "sigma clips")) != set(ids)):
            raise ValueError(f"{path}: sigma sources differ from the declared training clips")
        selection = artifact.get("source_selection")
        if selection is None or selection.shape != () or selection.item() != "clip_list":
            raise ValueError(f"{path}: fit training sigma with --clips_file")
        values = [artifact.get(key) for key in ("sigma_wrist", "sigma_fingers")]
        if any(v is None or v.shape != () or v.dtype.kind not in "iuf" for v in values):
            raise ValueError(f"{path}: expected wrist and finger sigma scalars")
        sigma = np.asarray(values, dtype=np.float64)
    validate_positive_values(sigma, f"{path} sigma")
    targets = {key: [] for key in QUALITY_FIELDS}
    for clip in ids:
        with np.load(Path(config["data_dir"]) / f"{clip}.npz", allow_pickle=False) as gt, \
                np.load(Path(config["wilor_dir"]) / f"{clip}.npz", allow_pickle=False) as proposal:
            for hand, side in (("left", "L"), ("right", "R")):
                valid, present = gt[f"{hand}_valid"], proposal[f"{side}_present"]
                if (valid.ndim != 1 or present.shape != valid.shape or
                        not np.isin(valid, [0, 1]).all() or not np.isin(present, [0, 1]).all()):
                    raise ValueError(f"{clip}/{hand}: GT and proposal masks must cover the same frames")
                mask = valid.astype(bool) & present.astype(bool)
                quality_path = Path(config["quality_dir"]) / f"{clip}_{hand}.npz"
                with np.load(quality_path, allow_pickle=False) as quality:
                    for key, clips in targets.items():
                        values = np.asarray(quality[key], dtype=np.float64)
                        if values.shape != mask.shape:
                            raise ValueError(f"{quality_path}: {key} must cover all {len(mask)} frames")
                        selected = values[mask]
                        if not np.isfinite(selected).all() or np.any(selected < 0):
                            raise ValueError(f"{quality_path}: invalid {key} on valid proposal frames")
                        clips.append(selected)
    combined = [np.concatenate(clips) for clips in targets.values()]
    if any(not values.size for values in combined):
        raise ValueError(f"{path}: no valid training targets for sigma")
    expected = [np.percentile(values, 80) / math.log(10.0) for values in combined]
    if not np.allclose(sigma, expected, rtol=1e-7, atol=0):
        raise ValueError(f"{path}: sigma differs from statistics computed on the declared training clips")
    return sigma


class CroppedClips(Dataset):
    def __len__(self):
        return len(self.ids)

    def crop(self, index, length, targets=None):
        if not self.training:
            return 0, length
        rng = np.random.default_rng(self.seed + self.epoch * 1000003 + index)
        lo, hi = min(self.config["min_len"], length), min(self.config["max_len"], length)
        count = int(rng.integers(lo, hi + 1))
        start = int(rng.integers(0, length - count + 1))
        if targets is not None and not targets[start:start + count].any():
            frames = targets.any(dim=-1).nonzero().flatten()
            if frames.numel():
                frame = int(frames[rng.integers(len(frames))])
                start = int(rng.integers(max(0, frame - count + 1), min(frame, length - count) + 1))
        return start, count


class TrainingClips(CroppedClips):
    def __init__(self, config, split, *, training):
        self.dataset = validate_dataset_config(config)
        self.config, self.training = config, training
        self.seed, self.epoch = int(config["seed"]), 0
        splits = training_splits(config["splits_file"], self.dataset)
        if split not in splits or not splits[split]:
            raise ValueError(f"{config['splits_file']}: nonempty {split!r} split is required")
        self.ids = splits[split]
        for clip in self.ids:
            validate_dataset_cache(Path(config["data_dir"]) / f"{clip}.npz", self.dataset)
        validate_dataset_cache(config["adaptive_sigma_file"], self.dataset)
        is_dit = config["train_mode"] == "dit_only"
        require_motion = training and uses_joint_motion_loss(config)
        counts = [self._check_clip_files(clip, is_dit, require_motion=require_motion) for clip in self.ids]
        if not is_dit:
            if not training and config["eval_num_clips"]:
                counts = counts[:config["eval_num_clips"]]
            print(f"QN {split}: {sum(counts)} targets across {len(counts)} full clips, "
                  f"{counts.count(0)} clips without targets", flush=True)
            if not sum(counts):
                raise ValueError(f"QN {split} has no detected, labelled quality targets")
        self.sigma = read_training_sigma(config, splits["train"])
        if is_dit:
            directory = Path(config["normalizer_dir"])
            validate_dataset_normalizer(directory, self.dataset, config=config, train_ids=splits["train"])
        self.loader = ClipMotionLoader(
            base_dir=config["data_dir"], wilor_dir=config["wilor_dir"],
            normalizer_dir=config.get("normalizer_dir") if is_dit else None,
            visual_feat_dir=config.get("visual_feat_dir") if is_dit else None,
            scene_feat_dir=config.get("scene_feat_dir") if is_dit else None,
            scene_feat_key=config.get("scene_feat_key", "scene_pooled"),
            depth_signal_dir=config.get("depth_signal_dir") if not is_dit else None,
            use_vggt_cam=is_dit, vggt_cam_dir=config.get("vggt_cam_dir"),
            vggt_apply_r_w2d=not config.get("vggt_no_r_w2d", False),
            gravity_canonical=self.dataset, tcanon_hand_convention=config["tcanon_hand_convention"],
            tcanon_mano_left=config["tcanon_mano_left"],
            proposal_orient_flip=config.get("proposal_orient_flip", False),
            mano_dir=config["mano_dir"], trans_residual=config["trans_residual"] if is_dit else False,
            trans_base_smooth_win=config.get("trans_base_smooth_win", 0),
            trans_base_edge_mode=config.get("trans_base_edge_mode", "clamp") if is_dit else "clamp",
            anchor_conf_min=config.get("anchor_conf_min", 0.0),
            anchor_flip_guard=config.get("anchor_flip_guard", False),
        )
        if is_dit:
            for key in ("mean", "std"):
                values = getattr(self.loader.normalizer, key)
                if values.shape != (108,) or not torch.isfinite(values).all() or (key == "std" and not (values > 0).all()):
                    raise ValueError(f"{directory}/{key}.pt: expected a finite 108-vector with positive standard deviations")

    def _check_clip_files(self, clip, is_dit, *, require_motion=False):
        gt_path = Path(self.config["data_dir"]) / f"{clip}.npz"
        with np.load(gt_path, allow_pickle=False) as gt:
            cache_identity(gt, clip, self.dataset, label=gt_path)
            if "left_valid" not in gt or gt["left_valid"].ndim != 1 or not gt["left_valid"].size:
                raise ValueError(f"{gt_path}: expected a nonempty frame validity vector")
            frames = gt["left_valid"].size
            if require_motion and frames < 3:
                raise ValueError(f"{gt_path}: joint motion losses require at least three frames")
            if not is_dit:
                eligible = {hand: binary_mask(gt[f"{hand}_valid"], (frames,), f"{gt_path}: {hand}")
                            for hand in ("left", "right")}
        fields = {
            "wilor_dir": tuple(f"{side}_{key}" for side in ("L", "R")
                               for key in ("present", "t", "q", "poses")),
        }
        if is_dit:
            fields.update(visual_feat_dir=("L_visual", "R_visual"),
                          scene_feat_dir=(self.config["scene_feat_key"],),
                          vggt_cam_dir=("camera_extrinsics",))
        else:
            fields["depth_signal_dir"] = ("depth_signal",)
        for directory, keys in fields.items():
            path = Path(self.config[directory]) / f"{clip}.npz"
            validate_dataset_cache(path, self.dataset)
            with np.load(path, allow_pickle=False) as cache:
                cache_identity(cache, clip, self.dataset, label=path)
                if "indices" in cache and not np.array_equal(cache["indices"], np.arange(frames)):
                    raise ValueError(f"{path}: indices must match the GT frame order")
                for key in keys:
                    values = cache.get(key)
                    if values is None or not values.ndim or len(values) < frames:
                        raise ValueError(f"{path}: {key} must cover all {frames} frames")
                if not is_dit and directory == "wilor_dir":
                    for hand, side in (("left", "L"), ("right", "R")):
                        present = binary_mask(cache[f"{side}_present"], (frames,), f"{path}: {side}")
                        confidence = np.asarray(cache.get(f"{side}_conf", present), dtype=np.float32)
                        if confidence.shape != (frames,):
                            raise ValueError(f"{path}: expected one confidence per frame for {hand}")
                        eligible[hand] &= present & (confidence > QN_MIN_CONFIDENCE)
        count = 0
        for hand in ("left", "right"):
            path = Path(self.config["quality_dir"]) / f"{clip}_{hand}.npz"
            validate_dataset_cache(path, self.dataset)
            with np.load(path, allow_pickle=False) as cache:
                cache_identity(cache, clip, self.dataset, hand=hand, label=path)
                for key in QUALITY_FIELDS:
                    values = cache.get(key)
                    if values is None or values.shape != (frames,):
                        raise ValueError(f"{path}: {key} must cover all {frames} frames")
                    if not is_dit:
                        values = values.astype(np.float32)
                        count += int(np.count_nonzero(eligible[hand] & np.isfinite(values) & (values >= 0)))
        return count

    def __getitem__(self, index):
        clip = self.ids[index]
        sample = self.loader(clip)
        length = sample["length"]
        if length <= 0:
            raise ValueError(f"{clip}: training clips must contain at least one frame")
        errors = np.full((length, 4), np.nan, dtype=np.float32)
        for side, hand in enumerate(("left", "right")):
            path = Path(self.config["quality_dir"]) / f"{clip}_{hand}.npz"
            with np.load(path, allow_pickle=False) as artifact:
                for group, key in enumerate(QUALITY_FIELDS):
                    values = np.asarray(artifact[key], dtype=np.float32)
                    if values.shape != (length,):
                        raise ValueError(f"{path}: {key} must cover all {length} frames")
                    valid = values > 0
                    if self.config["train_mode"] == "qnet_only":
                        detected = sample["proposal_conf"][:, side].numpy() > QN_MIN_CONFIDENCE
                        valid |= (values == 0) & detected
                    valid &= np.isfinite(values) & sample["hand_valid"][:, side].numpy().astype(bool)
                    errors[valid, side * 2 + group] = values[valid]
        sigma = np.tile(self.sigma, 2)
        sample["quality_acc_percomp"] = torch.from_numpy(np.exp(-errors / sigma).astype(np.float32))
        sample["mpjpe_percomp"] = torch.from_numpy(errors)
        targets = qn_targets(sample) if self.config["train_mode"] == "qnet_only" else None
        start, count = self.crop(index, length, targets)
        for key, value in list(sample.items()):
            if torch.is_tensor(value) and key not in ("betas", "crop_info"):
                sample[key] = value[start:start + count]
        sample["length"] = count
        sample["crop_info"] = torch.tensor([start / length, count / length, float(start)])
        sample["keyid"] = clip
        return sample


def collate_training(batch):
    result = collate_dual_hand(batch)
    for key in ("quality_acc_percomp", "mpjpe_percomp"):
        padded = torch.full((len(batch), int(result["length"].max()), 4), float("nan"))
        for index, sample in enumerate(batch):
            padded[index, :sample["length"]] = sample[key]
        result[key] = padded
    result["keyid"] = [sample["keyid"] for sample in batch]
    return result
