"""Assemble per-clip caches for training."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from preprocess.io_utils import cache_identity
from utils.calibration import training_splits


FAMILIES = ("clips_gt", "wilor_proposals", "visual_feats", "depth_signal", "vggt_scene_cam")


def assemble(dataset, clips_dir, split_file, out_dir):
    splits = training_splits(split_file, dataset)
    clips = splits["train"] + splits["val"] + splits.get("calibration", [])
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        root = Path(tmp) / "cache"
        for directory in (*FAMILIES, "manifests"):
            (root / directory).mkdir(parents=True)
        for clip in clips:
            source = clips_dir / clip
            manifest = source / "MANIFEST.json"
            data = json.loads(manifest.read_text())
            if data.get("dataset") != dataset or data.get("clip") != clip:
                raise ValueError(f"{manifest}: expected {dataset} clip {clip}")
            for family in FAMILIES:
                name = f"{family}/{clip}.npz"
                with np.load(source / name, allow_pickle=False) as cache:
                    cache_identity(cache, clip, dataset, label=source / name)
                shutil.copyfile(source / name, root / name)
            shutil.copyfile(manifest, root / "manifests" / f"{clip}.json")
        (root / "splits.json").write_text(json.dumps({"dataset": dataset, **splits}, indent=2) + "\n")
        for key in ("train", "val", "calibration"):
            if splits.get(key):
                (root / f"{key}.txt").write_text("".join(f"{clip}\n" for clip in splits[key]))
        root.rename(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("hot3d", "arctic"), required=True)
    parser.add_argument("--clips_dir", type=Path, required=True)
    parser.add_argument("--split_file", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    assemble(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
