"""Train DiT or the Quality Network on prepared clips."""

import argparse
import json
from pathlib import Path
import random
import warnings

import numpy as np
import torch

from data_loaders.shared_qn import SharedQNClips
from data_loaders.training_dataset import TrainingClips, uses_joint_motion_loss
from utils.checkpoint import normalize_camera_options
from utils.dataset_config import (
    QN_SOURCE_FIELDS, shared_qn_config, validate_dataset_config, with_model_defaults,
)
from train.training_loop_hand import HandTrainLoop, validate_run_paths
from utils.validation import positive_float, positive_int, random_seed


def training_defaults(mode):
    settings = {
        "batch_size": 4, "num_epochs": 10, "workers": 0, "seed": 42, "amp": False,
        "lr": 1e-4, "weight_decay": 0.01, "gradient_clip": 1.0,
        "warmup_steps": 0, "warmup_start_factor": 0.1,
        "min_len": 32, "max_len": 128, "save_interval": 1000,
        "validate_every": 1, "eval_num_clips": 0,
        "early_stop_patience": 5, "early_stop_min_delta": 0.0,
    }
    if mode == "dit_only":
        settings.update(eval_steps=20, fk_loss_frames=32, lambda_smooth=0.1,
                        lambda_joint_vel=1.0, lambda_joint_acc=1.0)
    elif mode == "qnet_only":
        settings["qn_wasserstein_loss_weight"] = 0.1
    return settings


def read_config(path):
    path = Path(path)
    config = normalize_camera_options(json.loads(path.read_text()))
    if "qn_clips_dir" in config:
        return config
    saved = path.name == "args.json"
    if saved and config.get("train_mode") == "qnet_only" and "eval_steps" in config:
        warnings.warn(f"{path}: ignoring eval_steps from the saved QN run")
    return with_model_defaults(config, saved=saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, nargs="+",
                        help="Training config, args.json from a previous training run, or multiple QN configs")
    parser.add_argument("--save_dir", required=True)
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume_checkpoint", help="Resume a saved run")
    checkpoint.add_argument("--init_checkpoint", help="Load initial model weights")
    parser.add_argument("--device")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--max_steps", type=positive_int, help="Limit total optimizer steps")
    for key in ("splits_file", "normalizer_dir", "mano_dir", "data_dir", "wilor_dir", "visual_feat_dir",
                "quality_dir", "adaptive_sigma_file", "scene_feat_dir", "vggt_cam_dir", "depth_signal_dir"):
        parser.add_argument("--" + key)
    for key in ("batch_size", "num_epochs", "validate_every", "save_interval", "early_stop_patience",
                "min_len", "max_len", "eval_steps", "fk_loss_frames"):
        parser.add_argument("--" + key, type=positive_int)
    for key in ("workers", "warmup_steps", "eval_num_clips"):
        parser.add_argument("--" + key, type=int)
    for key in ("weight_decay", "early_stop_min_delta", "warmup_start_factor", "lambda_joint_vel",
                "lambda_joint_acc", "lambda_smooth", "qn_wasserstein_loss_weight"):
        parser.add_argument("--" + key, type=float)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lr", type=positive_float)
    parser.add_argument("--gradient_clip", type=positive_float)
    parser.add_argument("--seed", type=random_seed)
    args = parser.parse_args()
    runtime = {"config", "save_dir", "resume_checkpoint", "init_checkpoint", "device", "deterministic", "max_steps"}
    overrides = {k: v for k, v in vars(args).items() if v is not None and k not in runtime}
    try:
        validate_run_paths(args.save_dir, args.resume_checkpoint, args.init_checkpoint)
        recipes = [read_config(path) for path in args.config]
        if len(recipes) == 1:
            recipe = recipes[0]
            config = training_defaults(recipe.get("train_mode")) | recipe | overrides
        else:
            if overrides.keys() & QN_SOURCE_FIELDS:
                raise ValueError("Set paths and geometry in each QN source configuration")
            config = shared_qn_config([
                recipe if "qn_clips_dir" in recipe else training_defaults(recipe.get("train_mode")) | recipe | overrides
                for recipe in recipes
            ])
        validate_dataset_config(config)
        random_seed(config["seed"])
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    dit = config["train_mode"] == "dit_only"
    joint_weights = ("lambda_joint_vel", "lambda_joint_acc", "lambda_smooth")
    qn_weights = ("qn_wasserstein_loss_weight",)
    inactive = qn_weights if dit else ("fk_loss_frames", *joint_weights)
    for key in inactive:
        if key in config:
            parser.error(f"--{key} does not apply to {config['train_mode']}")
    weights = joint_weights if dit else qn_weights
    for key in ("lr", "weight_decay", "gradient_clip", "early_stop_min_delta", "warmup_start_factor", *weights):
        value = config.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            parser.error(f"config.{key} must be a finite nonnegative number")
    if not config["lr"] or not config["gradient_clip"]:
        parser.error("config.lr and config.gradient_clip must be positive")
    if config["warmup_start_factor"] > 1:
        parser.error("config.warmup_start_factor must be at most one")
    for key in ("workers", "warmup_steps", "eval_num_clips"):
        if type(config.get(key)) is not int or config[key] < 0:
            parser.error(f"config.{key} must be a nonnegative integer")
    positive = ["batch_size", "num_epochs", "validate_every", "save_interval", "early_stop_patience",
                "min_len", "max_len"]
    if dit:
        positive.extend(("eval_steps", "fk_loss_frames"))
    for key in positive:
        if type(config.get(key)) is not int or config[key] <= 0:
            parser.error(f"config.{key} must be a positive integer")
    if config["max_len"] < config["min_len"]:
        parser.error("invalid minimum/maximum clip length")
    if uses_joint_motion_loss(config) and min(config["min_len"], config["fk_loss_frames"]) < 3:
        parser.error("Joint motion losses require min_len and fk_loss_frames of at least three")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    clips = SharedQNClips if isinstance(config["dataset"], dict) else TrainingClips
    training = clips(config, "train", training=True)
    validation = clips(config, "val", training=False)
    print(f"{len(training)} training clips, {len(validation)} validation clips", flush=True)
    trainer = HandTrainLoop(config, training, validation, device=device, save_dir=args.save_dir,
                            resume=args.resume_checkpoint, initialize=args.init_checkpoint)
    trainer.run_loop(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
