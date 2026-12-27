# Dataset images and annotations

Use trusted dataset downloads and licensed MANO models. Each command writes a
new directory containing `clips_gt/clip-NNNNNN.npz`, pinhole PNG frames in
`frames/clip-NNNNNN/` and a `raw_manifest.json` with frame indices, camera
parameters and arguments for [feature extraction](upstream/README.md).
The converter accepts 1–150 frames per clip. Frame indices start at zero.

## HOT3D

Use the loose Aria clip and the matching sequence directory. Install the Aria
calibration library in the preprocessing environment.

```bash
python -m pip install -c requirements-lock.txt projectaria-tools==1.5.1
python -m preprocess.raw_data hot3d \
    --clip_dir /datasets/hot3d/train_aria_loose/clip-001849 \
    --sequence_dir /datasets/hot3d/sequences/P0001_23fa0ee8 \
    --mano_dir data_loaders/mano_models --focal_scale 1.0 \
    --start_frame 0 --num_frames 150 --out_dir outputs/raw/hot3d/clip-001849
```

The converter rectifies stream `214-1` with each frame's FISHEYE624 calibration.
The first frame sets the pinhole grid. A focal scale of 1.0 keeps its focal
length. A clockwise quarter turn makes the stored RGB upright. The manifest
records native and stored intrinsics. GT keeps the native camera axes and
source world coordinates.

Hand and camera rotations use rows. The converter expands PCA15 using
`hands_components[:15]` and adds `hands_mean`. Both hand shapes come from
`mano_hand_pose_trajectory.jsonl`. A frame is valid for a hand when its MANO
pose is present.

## ARCTIC

Use the MANO and camera annotations for the same sequence as the view 0 images.

```bash
python -m preprocess.raw_data arctic \
    --raw_seqs_dir /datasets/arctic/data/raw_seqs \
    --images_dir /datasets/arctic/data/images \
    --subject s01 --sequence box_grab_01 --clip_id 300002 \
    --images_mode raw --start_frame 300 --num_frames 150 \
    --out_dir outputs/raw/arctic/clip-300002
```

With `--images_mode raw`, OpenCV removes distortion using the eight supplied
coefficients and preserves the pinhole intrinsics. Use `--images_mode undistorted`
for images already rectified with this calibration. Annotation frame 0 maps to
`00001.jpg`. The converter inverts world-to-camera extrinsics and stores hand
rotations as columns. Camera rotations use rows.
