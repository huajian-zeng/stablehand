"""Map saved model settings to the training and inference interfaces."""


def normalize_camera_options(options, *, conventions_only=False):
    """Map the camera prefix in saved settings to the current option names."""
    if not isinstance(options, dict):
        raise ValueError("Expected a JSON object for model settings")
    suffix = "_no_r_w2d"
    prefixes = [key.removesuffix(suffix) for key in options
                if key.endswith(suffix) and key != "vggt_no_r_w2d"]
    if not prefixes:
        return options
    if len(prefixes) != 1:
        raise ValueError("Ambiguous camera settings")
    prefix = prefixes[0]
    if not conventions_only and f"use_{prefix}_train" not in options:
        raise ValueError("Incomplete camera settings")
    names = {
        f"{prefix}_no_r_w2d": "vggt_no_r_w2d",
        f"{prefix}_train_dir": "vggt_cam_dir",
        f"use_{prefix}_train": "use_vggt_cam",
        f"qn_{prefix}_depth_dim": "qn_depth_dim",
        f"qn_{prefix}_depth_layernorm": "qn_depth_layernorm",
    }
    result = options.copy()
    for key, name in names.items():
        if key in options:
            if name in options:
                raise ValueError(f"Duplicate camera option: {name}")
            result[name] = result.pop(key)
    return result


def normalize_model_options(options, *, saved=True):
    """Read saved settings without changing the checkpoint or its argument file."""
    result = normalize_camera_options(options).copy()
    if saved and result.get("train_mode") == "qnet_only":
        result.pop("eval_steps", None)
    order = result.get("cross_attn_order")
    if order is not None:
        if not isinstance(order, str):
            raise ValueError("cross_attn_order must be a comma-separated string")
        stages = [stage.strip() for stage in order.split(",")]
        if "action" in stages:
            stages.remove("action")
        result["cross_attn_order"] = ",".join(stages)
    if result.get("scene_feat_dim") == 0:
        result.pop("scene_feat_key", None)
    elif result.get("scene_feat_dim"):
        result.setdefault("scene_feat_key", "scene_pooled")
    for key in ("no_obs_attn_bias", "qn_depth_layernorm"):
        if result.get(key) is False:
            del result[key]
    return result


def validate_checkpoint_features(args):
    """Reject incompatible conditioning features before constructing the model."""
    unsupported = (
        "qn_depth_layernorm",
        "action_feat_dim", "action_in_dit", "use_skeleton_token", "use_mask_signal",
        "presence_head", "q_adaln_perhand", "detection_aware_attn", "dit_depth_cond_dim",
        "qn_cam_ca_dim", "qn_cross_hand_attention", "qn_delta_dim", "qn_depth_drop_abs",
        "qn_geo_layernorm", "qn_kpt2d_dim", "qn_proposal_trans_layernorm", "qn_reproj_dim",
        "qn_scene_feat_dim", "qn_visual_layernorm", "qn_visual_perhand", "qn_visual_proj_dim",
    )
    enabled = [name for name in unsupported if getattr(args, name, False)]
    if enabled:
        raise ValueError(f"Unsupported checkpoint options: {', '.join(enabled)}")
