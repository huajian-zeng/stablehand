"""Joint training on prepared datasets and per-clip QN features."""

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import ConcatDataset

from data_loaders.training_dataset import CroppedClips, TrainingClips, qn_targets
from preprocess.validate_cache import conditioning_errors
from utils.calibration import read_splits
from utils.dataset_config import qn_sources


QN_SHAPES = {
    "proposal_cam": (108,), "proposal_conf": (2,), "cam_feats": (9,),
    "depth_signal": (2, 3), "mpjpe_percomp": (4,),
}


class QNFeatureClips(CroppedClips):
    def __init__(self, config, split, *, training):
        self.config, self.training = config, training
        self.dataset = config["dataset"]
        self.seed, self.epoch = config["seed"], 0
        self.root = Path(config["qn_clips_dir"])
        splits = read_splits(self.root / "splits.json", self.dataset)
        if not splits.get(split):
            raise ValueError(f"{self.dataset}: missing {split} clips")
        self.ids = splits[split]
        if not training and config["eval_num_clips"]:
            self.ids = self.ids[:config["eval_num_clips"]]
        for clip in self.ids:
            sample = self._read(clip)
            if qn_targets(sample).any():
                break
        else:
            raise ValueError(f"{self.dataset} {split}: no detected, labelled quality targets")

    def _read(self, clip):
        path = self.root / f"{clip}.npz"
        with np.load(path, allow_pickle=False) as data:
            sample = {k: torch.from_numpy(np.asarray(data[k], dtype=np.float32)) for k in QN_SHAPES}
        length = sample["proposal_cam"].shape[0] if sample["proposal_cam"].ndim else 0
        for key, shape in QN_SHAPES.items():
            value = sample[key]
            if not length or value.shape != (length, *shape):
                raise ValueError(f"{path}: invalid {key} shape {tuple(value.shape)}")
            if key == "mpjpe_percomp":
                if torch.isinf(value).any() or (value < 0).any():
                    raise ValueError(f"{path}: expected nonnegative errors or NaN")
            elif not torch.isfinite(value).all():
                raise ValueError(f"{path}: nonfinite {key}")
        errors = conditioning_errors(str(path), "depth_signal", sample["depth_signal"].numpy())
        if errors:
            raise ValueError("; ".join(errors))
        conf = sample["proposal_conf"]
        if (conf < 0).any() or (conf > 1).any():
            raise ValueError(f"{path}: confidence must be in [0, 1]")
        return sample

    def __getitem__(self, index):
        sample = self._read(self.ids[index])
        start, count = self.crop(index, len(sample["proposal_cam"]), qn_targets(sample))
        return {k: v[start:start + count] for k, v in sample.items()}


class SharedQNClips(ConcatDataset):
    def __init__(self, config, split, *, training):
        self.dataset = config["dataset"]
        sources = []
        self.ids = []
        for source in qn_sources(config):
            loader = QNFeatureClips if "qn_clips_dir" in source else TrainingClips
            clips = loader(source, split, training=training)
            if loader is TrainingClips and not training and config["eval_num_clips"]:
                clips.ids = clips.ids[:config["eval_num_clips"]]
            clips.seed += len(self.ids)
            self.ids.extend((clips.dataset, clip) for clip in clips.ids)
            print(f"{clips.dataset} {split}: {len(clips)} clips", flush=True)
            sources.append(clips)
        super().__init__(sources)

    @property
    def epoch(self):
        return self.datasets[0].epoch

    @epoch.setter
    def epoch(self, value):
        for clips in self.datasets:
            clips.epoch = value

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        return dict(keyid=self.ids[index], **{k: sample[k] for k in QN_SHAPES})


def collate_qn(batch):
    lengths = torch.tensor([len(item["proposal_cam"]) for item in batch])
    result = {k: pad_sequence([item[k] for item in batch], batch_first=True) for k in QN_SHAPES}
    result["mask"] = torch.arange(lengths.max())[None, :] < lengths[:, None]
    result["keyid"] = [item["keyid"] for item in batch]
    return result
