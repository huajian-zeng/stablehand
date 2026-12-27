# WiLoR and VGGT-Omega

Start with the [base environment](../../README.md#installation). Install the
following extras in a dedicated preprocessing environment. The torchvision
wheel below matches PyTorch 2.5.1 with CUDA 12.4.

```bash
python -m pip install --no-deps torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r preprocess/upstream/requirements.txt
```

We recommend the [WiLoR](https://github.com/huajian-zeng/WiLoR/tree/dc2032bad0c00686dcffbf8b3a7606438496b29c)
and [VGGT-Omega](https://github.com/facebookresearch/vggt-omega/tree/54df8b212bda9af3c1b5099ce539bd00f60ff815)
versions linked here. Obtain the corresponding weights and configuration files
from the original projects. Load only trusted checkpoints. Put licensed MANO
files in `data_loaders/mano_models/`.

Run from the repository root. Set `D` and `CLIP` to the [converted clip](../RAW_DATA.md).
For the ARCTIC example use `D=arctic` and `CLIP=clip-300002`.

```bash
D=hot3d
CLIP=clip-001849
W=/path/to/wilor/weights
python - "$D" "$CLIP" "$W" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

dataset, clip, weights = sys.argv[1:]
w = Path(weights)
raw = Path("outputs/raw") / dataset / clip
manifest = json.loads((raw / "raw_manifest.json").read_text())
subprocess.run([
    sys.executable, "-m", "preprocess.upstream.build_cache",
    *manifest["upstream_arguments"],
    "--wilor_repo", "/path/to/WiLoR",
    "--wilor_config", w / "model_config.yaml",
    "--wilor_checkpoint", w / "wilor_final.ckpt",
    "--wilor_detector", w / "detector.pt",
    "--wilor_mean_params", w / "mano_mean_params.npz",
    "--wilor_mano_dir", "data_loaders/mano_models",
    "--vggt_repo", "/path/to/vggt-omega",
    "--vggt_checkpoint", "/path/to/vggt_omega_1b_512.pt",
    "--out_dir", Path("outputs/clips") / dataset / clip,
], check=True)
PY
```

WiLoR supplies per-hand poses, confidences and 1,280-channel visual features.
VGGT-Omega processes the whole clip in one pass. The adapter expresses cameras
relative to frame 0 and pools register tokens into 2,048 scene channels.
Add `--save_dense_depth` to keep the dense predictions under `full_vggt/`.

For HOT3D the depth projection first maps native joints to `(-Y, X, Z)`.
ARCTIC uses the native coordinates directly. The depth builder projects with
each frame's VGGT-Omega intrinsics and rounds to the nearest pixel. It uses
in-bounds samples with finite camera-space Z and depth above 0.001 m.

Each clip's `MANIFEST.json` records its dataset, frame count, image size and
camera settings. Repeat for each clip in the split, then
[assemble the training cache](../README.md).
