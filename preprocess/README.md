# Prepare training data

Start with the [installation and data download](../README.md#installation).
Keep the downloaded evaluation cache and checkpoint calibration unchanged.

1. [Convert the dataset annotations and RGB frames](RAW_DATA.md).
2. [Run WiLoR and VGGT-Omega](upstream/README.md) for each clip.
3. Assemble the clip files, build quality labels and fit training statistics.

## Assemble clips

Prepare `splits.json` for the selected dataset. Set `train` and `val` to
nonempty lists of clip names in the form `clip-NNNNNN`. Supply a separate
`calibration` list for deployment calibration of a newly trained QN.
Use the downloaded `data/<dataset>/splits.json` for benchmark evaluation.

Choose the block for your dataset. Image dimensions refer to the pinhole
frames supplied to WiLoR. Adjust the dimensions if your calibration differs.

### HOT3D

```bash
D=hot3d
LEFT=patched
WIDTH=1408
HEIGHT=1408
```

### ARCTIC

```bash
D=arctic
LEFT=official
WIDTH=2800
HEIGHT=2000
```

Run from the repository root. The assembler checks the dataset and clip names,
copies the required files into a new directory and writes the split lists.

```bash
P=data/${D}_train
python -m preprocess.assemble --dataset "$D" --clips_dir "outputs/clips/$D" \
    --split_file "/path/to/$D/splits.json" --out_dir "$P"
```

## Fit and validate

The quality builder reads the hand rotation marker written by the converter.
It computes wrist and rotation-aligned finger errors in millimeters.
To process a subset, pass a nonempty comma-separated list of IDs to
`--clips`. Omit it to process all clips.
Use the generated `train.txt` to fit the quality label scales.
The normalizer fits all 108 motion channels, including residual wrist
translations, using the training clips and VGGT-Omega poses in `--vggt_dir`.
Keep the resulting metadata with the fitted statistics.

```bash
python -m preprocess.build_quality --gt_dir "$P/clips_gt" \
    --wilor_dir "$P/wilor_proposals" --out_dir "$P/quality" \
    --hand_rot6d_convention auto --mano_left_convention "$LEFT"

python -m preprocess.build_adaptive_sigma --dataset "$D" \
    --gt_dir "$P/clips_gt" --wilor_dir "$P/wilor_proposals" \
    --quality_dir "$P/quality" --clips_file "$P/train.txt" \
    --out_path "$P/adaptive_sigma.npz"

python -m preprocess.fit_normalizer --dataset "$D" \
    --data_dir "$P/clips_gt" --wilor_dir "$P/wilor_proposals" \
    --vggt_dir "$P/vggt_scene_cam" --split_file "$P/splits.json" \
    --out_dir "$P/normalizer"

python -m preprocess.validate_cache --dataset "$D" --split_file "$P/splits.json" \
    --gt_dir "$P/clips_gt" --wilor_dir "$P/wilor_proposals" \
    --visual_dir "$P/visual_feats" --quality_dir "$P/quality" \
    --camera_dir "$P/vggt_scene_cam" --scene_dir "$P/vggt_scene_cam" \
    --depth_signal_dir "$P/depth_signal" --sigma_file "$P/adaptive_sigma.npz" \
    --image_width "$WIDTH" --image_height "$HEIGHT" \
    --output "outputs/preprocess/$D-validation.json"
```

The checker verifies coverage of the train, val and calibration lists and
checks the hand labels in the quality files. It recomputes both sigma values
from annotated training frames with a detected hand. Review the validation
report before [training](../docs/training.md).
