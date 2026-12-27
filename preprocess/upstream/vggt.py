"""Dense VGGT-Omega cache production with one solve per clip and float16 register pooling."""
from pathlib import Path
import sys

import numpy as np
import torch


def run_vggt(frame_paths, *, repo, checkpoint, device):
    repo = Path(repo).resolve(strict=True)
    if not (repo / "vggt_omega").is_dir():
        repo = repo / "src"
    if not (repo / "vggt_omega").is_dir():
        raise FileNotFoundError(f"Missing vggt_omega package in {repo}")
    checkpoint = Path(checkpoint).resolve(strict=True)
    sys.path.insert(0, str(repo))
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    model = VGGTOmega(enable_depth=True, enable_alignment=False).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(f"VGGT checkpoint missing keys: {result.missing_keys[:10]}")
    del state
    images = load_and_preprocess_images(frame_paths, image_resolution=512).to(device)
    height, width = images.shape[-2:]
    with torch.inference_mode():
        prediction = model(images)
        tokens = prediction["camera_and_register_tokens"][0]
        pose = prediction["pose_enc"]
        extrinsics, intrinsics = encoding_to_camera(pose, (height, width))
        depth = prediction["depth"][0, ..., 0]
        scene_tokens = tokens[:, 1:].float().cpu().numpy().astype(np.float16)
        extrinsics = extrinsics[0].float().cpu().numpy()
        camera = np.tile(np.eye(4, dtype=np.float32), (len(frame_paths), 1, 1))
        camera[:, :3] = extrinsics
        output = {
            "scene_pooled": scene_tokens.mean(axis=1).astype(np.float16),
            "camera_extrinsics": camera,
            "camera_intrinsics": intrinsics[0].float().cpu().numpy(),
            "depth": depth.float().cpu().numpy().astype(np.float16),
            "image_size_hw": np.array([height, width], dtype=np.int32),
            "model_tag": np.array("vggt_omega_1b_512"),
        }
    del model, images, prediction, tokens, pose, depth
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return output
