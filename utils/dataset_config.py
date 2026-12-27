"""Dataset settings for preprocessing and training."""

import json
from pathlib import Path

import numpy as np

from utils.calibration import BENCHMARK_COUNTS, clip_names
from utils.checkpoint import normalize_camera_options, normalize_model_options
from utils.validation import COLUMN_ROTATION_MARKER


TRAINING_OPTIONS = frozenset({
    "adaptive_sigma_file", "amp", "anchor_conf_min", "anchor_flip_guard",
    "batch_size", "betas_input_ln", "cross_attn_order", "data_dir", "dataset",
    "depth_signal_dir", "dit_visual_proj_dim",
    "early_stop_min_delta", "early_stop_patience", "eval_num_clips", "eval_steps",
    "fk_loss_frames", "fm_pred_type", "gradient_clip", "gravity_canonical", "heads",
    "lambda_joint_acc", "lambda_joint_vel", "lambda_smooth", "layers", "lr", "mano_dir",
    "max_len", "min_len", "modality_tokens", "no_crop_embed", "no_eff_t",
    "no_quality_cond_gate", "no_tarope", "normalizer_dir",
    "num_epochs", "proposal_orient_flip", "q_adaln", "q_granularity", "qn_arch",
    "qn_cam_feat_dim", "qn_d_model", "qn_depth_dim",
    "qn_heads", "qn_layers", "qn_no_det_flag", "qn_output_mode", "qn_output_percomp",
    "qn_wasserstein_loss_weight", "quality_dir", "save_interval", "scene_feat_dim",
    "scene_feat_dir", "scene_feat_key", "seed", "splits_file", "tcanon_hand_convention",
    "tcanon_mano_left", "train_mode", "trans_base_edge_mode", "trans_base_smooth_win",
    "trans_residual", "use_percomp_q", "use_vggt_cam", "validate_every", "visual_dim",
    "vggt_cam_dir", "vggt_no_r_w2d", "visual_feat_dir", "vit_obs_missing_token", "vit_obs_mode",
    "warmup_start_factor", "warmup_steps", "weight_decay", "wilor_dir", "workers", "zero_init",
})


def dataset_settings(dataset):
    """Return the geometry settings for a supported dataset."""
    if not isinstance(dataset, str) or dataset not in ("hot3d", "arctic"):
        raise ValueError("dataset must be exactly hot3d or arctic")
    arctic = dataset == "arctic"
    return {
        "gravity_canonical": dataset,
        "tcanon_hand_convention": "fixed" if arctic else "legacy",
        "tcanon_mano_left": "official" if arctic else "patched",
        "proposal_orient_flip": arctic,
        "vggt_no_r_w2d": arctic,
    }


QN_MODEL_DEFAULTS = {"qn_d_model": 256, "qn_heads": 4, "qn_layers": 4}

QN_SOURCE_FIELDS = {
    "data_dir", "depth_signal_dir", "wilor_dir", "quality_dir", "splits_file",
    "adaptive_sigma_file", "gravity_canonical", "proposal_orient_flip",
    "tcanon_hand_convention", "tcanon_mano_left", "vggt_no_r_w2d",
}


def with_model_defaults(config, *, saved=False):
    defaults = {
        "anchor_conf_min": 0.0, "no_crop_embed": False, "no_tarope": False,
        "qn_no_det_flag": False, "zero_init": False,
    }
    if config.get("dataset") == "hot3d":
        defaults.update(proposal_orient_flip=False, vggt_no_r_w2d=False)
    if config.get("train_mode") == "qnet_only":
        defaults.update(
            heads=2, layers=2, no_eff_t=True, cross_attn_order="scene,head,obs",
            fm_pred_type="v", betas_input_ln=False, modality_tokens=False,
            no_quality_cond_gate=False, q_adaln=False, scene_feat_dim=0,
            trans_base_smooth_win=0, trans_residual=False, use_percomp_q=False,
            use_vggt_cam=False, visual_dim=0, vit_obs_mode="",
        )
    elif config.get("train_mode") == "dit_only":
        defaults.update(qn_depth_dim=0, qn_output_percomp=False)
    return normalize_model_options(defaults | config, saved=saved)


def _validate_option_types(config):
    flags = {
        "amp", "anchor_flip_guard", "betas_input_ln", "modality_tokens", "no_crop_embed",
        "no_eff_t", "no_quality_cond_gate", "no_tarope", "q_adaln", "qn_no_det_flag",
        "qn_output_percomp", "trans_residual", "use_percomp_q", "use_vggt_cam",
        "vit_obs_missing_token", "zero_init",
    }
    integers = {
        "batch_size", "dit_visual_proj_dim", "early_stop_patience", "eval_num_clips",
        "heads", "layers", "max_len", "min_len", "num_epochs", "q_granularity",
        "qn_cam_feat_dim", "qn_d_model", "qn_depth_dim", "qn_heads", "qn_layers",
        "save_interval", "scene_feat_dim", "seed", "trans_base_smooth_win",
        "validate_every", "visual_dim", "warmup_steps", "workers",
    }
    numbers = {
        "anchor_conf_min", "early_stop_min_delta", "gradient_clip", "lr",
        "qn_wasserstein_loss_weight", "warmup_start_factor", "weight_decay",
    }
    for key in flags & config.keys():
        if type(config[key]) is not bool:
            raise ValueError(f"config.{key} must be a boolean")
    for key in integers & config.keys():
        if type(config[key]) is not int:
            raise ValueError(f"config.{key} must be an integer")
    for key in numbers & config.keys():
        if type(config[key]) not in (int, float):
            raise ValueError(f"config.{key} must be a number")


def shared_qn_config(configs):
    sources = {}
    common = None
    for config in configs:
        if "qn_clips_dir" in config:
            name = config.get("dataset")
            if (set(config) != {"dataset", "qn_clips_dir"} or not isinstance(name, str)
                    or name in sources):
                raise ValueError("Expected a distinct dataset name and qn_clips_dir")
            sources[name] = {"qn_clips_dir": config["qn_clips_dir"]}
            continue
        name = validate_dataset_config(config)
        if not isinstance(name, str) or config["train_mode"] != "qnet_only" or name in sources:
            raise ValueError("Shared QN training requires distinct QN datasets")
        config = with_model_defaults(config)
        settings = {k: v for k, v in config.items() if k != "dataset" and k not in QN_SOURCE_FIELDS}
        if common is None:
            common = settings
        elif (QN_MODEL_DEFAULTS | common) != (QN_MODEL_DEFAULTS | settings):
            raise ValueError("Shared QN configurations must agree on model and training settings")
        else:
            common.update(settings)
        sources[name] = {k: config[k] for k in QN_SOURCE_FIELDS if k in config}
    if common is None:
        raise ValueError("Include a QN training config to define the shared model")
    return {**common, "dataset": sources}


def qn_sources(config):
    directories = {}
    for name, fields in sorted(config["dataset"].items()):
        if not isinstance(name, str) or not name.strip() or not isinstance(fields, dict):
            raise ValueError("Expected a dataset name and QN source settings")
        if "qn_clips_dir" in fields:
            path = fields["qn_clips_dir"]
            if (set(fields) != {"qn_clips_dir"} or name.lower().strip() in BENCHMARK_COUNTS
                    or not isinstance(path, str) or not path.strip()):
                raise ValueError(f"Invalid external QN source: {name}")
            root = Path(path).resolve()
            if root in directories:
                raise ValueError(f"QN sources {directories[root]!r} and {name!r} share the same qn_clips_dir")
            directories[root] = name
        elif fields.keys() - QN_SOURCE_FIELDS:
            raise ValueError(f"Invalid QN source settings for {name}")
        yield {**config, **fields, "dataset": name}


def validate_dataset_config(config):
    """Validate the training configuration."""
    if not isinstance(config, dict):
        raise ValueError("Training config must be a JSON object")
    unknown = sorted(set(config) - TRAINING_OPTIONS)
    if unknown:
        raise ValueError(f"Unsupported training options: {', '.join(unknown)}")
    missing = sorted(key for key, value in config.items() if value is None)
    if missing:
        raise ValueError(f"Expected values for: {', '.join(missing)}")
    _validate_option_types(config)
    mode = config.get("train_mode")
    for key in ("heads", "layers", "qn_heads", "qn_layers"):
        if key in config and config[key] <= 0:
            raise ValueError(f"config.{key} must be a positive integer")
    qn = QN_MODEL_DEFAULTS | config
    if qn["qn_d_model"] < 2:
        raise ValueError("config.qn_d_model must be at least 2")
    if qn["qn_d_model"] % qn["qn_heads"]:
        raise ValueError("config.qn_d_model must be divisible by config.qn_heads")
    if mode == "dit_only":
        for key in ("heads", "layers"):
            if key not in config:
                raise ValueError(f"DiT requires config.{key}")
        if config.get("trans_base_edge_mode", "clamp") != "clamp":
            raise ValueError("DiT requires trans_base_edge_mode='clamp'")
    if mode == "qnet_only":
        if "eval_steps" in config:
            raise ValueError("--eval_steps does not apply to qnet_only")
        if (config.get("qn_output_mode") != "error" or config.get("qn_output_percomp") is not True
                or config.get("qn_cam_feat_dim") != 9 or config.get("qn_depth_dim") != 3):
            raise ValueError("QN training requires camera, depth and per-component errors")
    dataset = config.get("dataset")
    if isinstance(dataset, dict):
        if mode != "qnet_only" or len(dataset) < 2:
            raise ValueError("Only a shared QN can use multiple datasets")
        if config.keys() & QN_SOURCE_FIELDS:
            raise ValueError("Set paths and geometry in each QN source configuration")
        for source in qn_sources(config):
            if "qn_clips_dir" not in source:
                validate_dataset_config(source)
        return dataset
    for key, expected in dataset_settings(dataset).items():
        value = config.get(key, False) if isinstance(expected, bool) else config.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"{dataset}: config.{key} must be {expected!r}")
    if mode not in ("dit_only", "qnet_only"):
        raise ValueError("config.train_mode must be dit_only or qnet_only")
    if mode == "dit_only" and config.get("trans_residual") is not True:
        raise ValueError("DiT requires residual translation")
    if mode == "dit_only" and config.get("scene_feat_key") != "scene_pooled":
        raise ValueError("DiT requires scene_pooled features")
    paths = ["splits_file", "data_dir", "wilor_dir", "quality_dir", "adaptive_sigma_file", "mano_dir"]
    paths += (["normalizer_dir", "visual_feat_dir", "scene_feat_dir", "vggt_cam_dir"]
              if mode == "dit_only" else ["depth_signal_dir"])
    for key in paths:
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"config.{key} must be one nonempty path string")
    if config.get("use_vggt_cam", False) is not (mode == "dit_only"):
        raise ValueError(f"{mode}: config.use_vggt_cam must be {mode == 'dit_only'}")
    return dataset


def validate_dataset_cache(path, dataset):
    """Check dataset and rotation fields when present."""
    dataset_settings(dataset)
    expected_rotation = COLUMN_ROTATION_MARKER if dataset == "arctic" else "rows"
    with np.load(Path(path), allow_pickle=False) as cache:
        for key, expected in (("dataset", dataset), ("rot6d_hand_convention", expected_rotation)):
            if key not in cache:
                continue
            value = np.asarray(cache[key])
            if value.shape != () or value.item() != expected:
                raise ValueError(f"{path}: {key} must be {expected!r} for {dataset}")


def validate_dataset_normalizer(directory, dataset, *, config=None, train_ids=None):
    """Check the fitted normalizer against the training configuration."""
    dataset_settings(dataset)
    path = Path(directory) / "metadata.json"
    if not path.exists():
        if config is not None:
            raise ValueError(f"{path}: fit a new normalizer on the declared training clips")
        return
    metadata = json.loads(path.read_text())
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: expected a metadata object")
    if "dataset" in metadata and metadata["dataset"] != dataset:
        raise ValueError(f"{path}: dataset must be {dataset!r}")
    if config is None:
        return
    fit_ids = metadata.get("training_clips")
    if (metadata.get("dataset") != dataset or not isinstance(fit_ids, list) or
            set(clip_names(fit_ids, f"{path}:training_clips")) != set(train_ids) or
            metadata.get("n_clips") != len(train_ids)):
        raise ValueError(f"{path}: normalizer must be fitted on exactly the declared training clips")
    counts = metadata.get("valid_frames_per_channel")
    if (not isinstance(counts, list) or len(counts) != 108 or
            any(type(n) is not int or n < 1 for n in counts)):
        raise ValueError(f"{path}: fit all 108 channels on the training clips")
    if isinstance(metadata.get("conventions"), dict):
        metadata["conventions"] = normalize_camera_options(metadata["conventions"], conventions_only=True)
    expected = {
        "conventions": dataset_settings(dataset), "camera_source": "vggt",
        "trans_mode": "residual",
        "trans_base_smooth_win": config.get("trans_base_smooth_win", 0),
        "anchor_conf_min": config.get("anchor_conf_min", 0.0),
        "anchor_flip_guard": config.get("anchor_flip_guard", False),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{path}: normalizer {key} must match the training configuration ({value!r})")
