# Training

Follow the [installation guide](../README.md#installation) and
[prepare the training cache](../preprocess/README.md) for your dataset.
Run the commands below from the repository root.

| Dataset | Cache | Quality Network | Motion prior |
|---|---|---|---|
| HOT3D | `data/hot3d_train` | [QN](../configs/train_qn_hot3d.json) | [DiT](../configs/train_dit_hot3d.json) |
| ARCTIC | `data/arctic_train` | [QN](../configs/train_qn_arctic.json) | [DiT](../configs/train_dit_arctic.json) |

QN and DiT train independently. The dataset scripts below accept
`CONFIG` to select another JSON file. Command-line options override
the JSON settings, which override the training defaults. Run the script
with `--help` to list the options. Joint motion losses require at least three
frames in each training clip, crop and joint loss window.

## HOT3D

```bash
bash scripts/train_qn_hot3d.sh
bash scripts/train_dit_hot3d.sh
```

## ARCTIC

```bash
bash scripts/train_qn_arctic.sh
bash scripts/train_dit_arctic.sh
```

Run settings, checkpoints and metrics default to `outputs/train/<run>/`.

## Shared Quality Network

The released motion priors share a QN trained on several datasets.
This example uses two of them, HOT3D and ARCTIC.

Prepare both caches above, then run

```bash
bash scripts/train_qn_shared.sh
```

The script passes both QN configurations to `--config`. Each loader applies
its own split and camera conventions. Set paths in each source config.
Shared settings must agree after command-line overrides.
Each epoch shuffles the pooled clips once. The QN predicts wrist and finger
errors in millimeters. Validation averages absolute error across valid targets,
with `--eval_num_clips` applied per dataset. The best checkpoint is `outputs/train/qn_shared/model_best.pt`.

### Adding datasets

For each additional dataset, create a JSON file such as
`configs/extra.local.json` with a distinct name and a feature directory.

```json
{"dataset": "extra", "qn_clips_dir": "data/extra_train"}
```

Place `splits.json` in that directory with separate `train` and `val` lists
of numeric clip IDs. For example, `42` refers to `clip-000042.npz`.
Save one `clip-NNNNNN.npz` per clip with the following float32 arrays.
Store the left hand first. Use zero confidence for missing hands and
finite input features. Each source needs at least one finite error label
with hand confidence above 0.1 in both the training and selected validation clips.

| Array | Shape | Contents |
|---|---|---|
| `proposal_cam` | (T, 108) | Per hand, camera-frame wrist rotation (6D), MANO finger pose (45 axis-angle values), wrist translation (3, meters) |
| `proposal_conf` | (T, 2) | Detector confidence in [0, 1] |
| `cam_feats` | (T, 9) | Camera-to-world rotation (6D) and translation in meters |
| `depth_signal` | (T, 2, 3) | Median scene depth in meters, median joint-to-scene depth ratio, valid joint fraction |
| `mpjpe_percomp` | (T, 4) | Wrist position and rotation-aligned finger errors per hand in mm, with NaN for unavailable labels |

Use the first two rotation columns in sequence for 6D rotations.
For `cam_feats`, express camera poses in the clip's gravity-aligned world
frame, with the origin at the first camera center and gravity along −Y.
See [the camera transform](../data_loaders/tcanon.py).
See [depth extraction](../preprocess/build_depth_signal.py) and
[error labels](../preprocess/build_quality.py) for the feature definitions.
Keep the QN training configs and append one JSON file per additional source.

```bash
python -m train.train_hand \
    --config configs/train_qn_hot3d.json configs/train_qn_arctic.json configs/extra.local.json \
    --save_dir outputs/train/qn_extended
```

## Calibration

Calibrate a newly trained QN separately for each target dataset. For example,
run the shared QN with the released HOT3D motion prior and a held-out
calibration list from the HOT3D training cache.

```bash
python -m sample.infer_clips \
    --ckpt save/dit_hot3d/model.pt --qn_ckpt outputs/train/qn_shared/model_best.pt \
    --qn_calibration_dir data/hot3d_train \
    --qn_calibration_clips_file data/hot3d_train/calibration.txt \
    --test_split_file data/hot3d/splits.json \
    --depth_signal_dir data/hot3d/depth_signal \
    --clips clip-002736 --no_rrd --out_dir outputs/calibrated_hot3d
```

For [ARCTIC](../README.md#arctic), use the ARCTIC motion prior, clips and
cache paths with the same QN. Omit `--qn_sigma_override` when calibrating.

The calibration directory is the assembled training cache. It defaults to the
cache containing `calibration.txt` when the list is stored alongside `splits.json`
and `clips_gt/`. Inference clips still come from the evaluation cache.
The training cache's `adaptive_sigma.npz` is for label scaling only.

For released weights, use the published sigma values for
[HOT3D](../README.md#inference) or [ARCTIC](../README.md#arctic).
