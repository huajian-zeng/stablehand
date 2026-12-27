# Evaluation

Use the [released checkpoints, data and MANO models](../README.md#download-checkpoints-and-data).
Run the benchmark for your dataset from the repository root.

```bash
bash scripts/evaluate.sh hot3d
# or
bash scripts/evaluate.sh arctic
```

The script runs the selected benchmark (244 HOT3D or 155 ARCTIC clips)
with seed 42 and 20 ODE steps. The output contains predictions and metrics.

Set `DEVICE` to select a GPU and `OUT_ROOT` to choose the result directory.

## Released quality labels

Evaluation uses the released Quality Network to predict observation quality.
To recompute the quality labels, write them to a separate directory.
For HOT3D, use
`python -m preprocess.build_quality --hand_rot6d_convention rows`.
For ARCTIC, use the release conversion for the wrist rotation.

```bash
python -m preprocess.build_quality --gt_dir data/arctic/clips_gt \
    --wilor_dir data/arctic/wilor_proposals --released_arctic_labels \
    --out_dir outputs/preprocess/arctic_quality
```

The [training workflow](../preprocess/README.md) reads the rotation marker
from the converted annotations.
