"""Read clip lists and validate dataset partitions for training and calibration."""

from itertools import combinations
import json
from pathlib import Path
import re


SPLIT_NAMES = ("train", "val", "calibration", "test")
BENCHMARK_COUNTS = {"hot3d": 244, "arctic": 155}
RELEASE_ROOT = Path(__file__).resolve().parents[1]


def clip_names(values, label="clips"):
    """Normalize numeric IDs or clip-prefixed IDs, rejecting empty or duplicate lists."""
    names = []
    for value in values:
        match = re.fullmatch(r"(?:clip-)?([0-9]{1,6})", str(value).strip())
        if match is None:
            raise ValueError(f"Invalid {label} ID: {value!r}")
        names.append(f"clip-{int(match.group(1)):06d}")
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{label} must be nonempty and contain unique clip IDs")
    return names


def read_clip_list(path):
    """Read newline-separated clip IDs, ignoring blank lines and full-line comments."""
    return clip_names([line.strip() for line in Path(path).read_text().splitlines()
                       if line.strip() and not line.strip().startswith("#")], str(path))


def read_splits(path, dataset=None):
    spec = json.loads(Path(path).read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: expected a split-name mapping")
    if dataset is not None and "dataset" in spec and spec["dataset"] != dataset:
        raise ValueError(f"{path}: split dataset must be {dataset!r}")
    unknown = set(spec) - set(SPLIT_NAMES) - {"dataset"}
    if unknown:
        raise ValueError(f"{path}: unknown split fields: {sorted(unknown)}")
    for key in SPLIT_NAMES:
        if key in spec and not isinstance(spec[key], list):
            raise ValueError(f"{path}: {key} must be a clip-ID list")
    splits = {key: clip_names(values, f"{path}:{key}") if values else []
              for key, values in spec.items() if key in SPLIT_NAMES}
    for first, second in combinations(splits, 2):
        if not set(splits[first]).isdisjoint(splits[second]):
            raise ValueError(f"{path}: invalid partition assignment for {first}/{second}")
    return splits


def benchmark_path(dataset):
    if dataset not in BENCHMARK_COUNTS:
        raise ValueError("Expected hot3d or arctic for the benchmark")
    return RELEASE_ROOT / "data" / dataset / "splits.json"


def read_benchmark_ids(dataset):
    path = benchmark_path(dataset)
    count = BENCHMARK_COUNTS[dataset]
    help_text = f"Install the official {dataset} test-only split with all {count} IDs at {path}."
    try:
        splits = read_splits(path, dataset)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{help_text} {exc}") from exc
    if set(splits) != {"test"} or len(splits["test"]) != count:
        raise ValueError(help_text)
    return splits["test"]


def training_splits(path, dataset, *, test_split_file=None):
    splits = read_splits(path, dataset)
    public_ids = set(read_benchmark_ids(dataset))
    if test_split_file is not None and Path(test_split_file).resolve() != benchmark_path(dataset).resolve():
        if not Path(test_split_file).is_file():
            raise FileNotFoundError(f"Pass the downloaded {dataset} splits.json to --test_split_file")
        benchmark = read_splits(test_split_file, dataset)
        if set(benchmark) != {"test"} or set(benchmark["test"]) != public_ids:
            raise ValueError(f"{test_split_file}: expected the complete {dataset} benchmark split")
    for partition in ("train", "val", "calibration"):
        if not public_ids.isdisjoint(splits.get(partition, [])):
            raise ValueError(f"{path}: invalid {partition} selection for {dataset}")
    for partition in ("train", "val"):
        if not splits.get(partition):
            raise ValueError(f"{path}: nonempty {partition!r} split is required")
    return splits


def select_calibration_clips(data_dir, inference_clips, *, dataset, explicit, test_split_file=None):
    """Use the calibration partition of the assembled training cache."""
    benchmark = Path(test_split_file) if test_split_file is not None else benchmark_path(dataset)
    split_path = Path(data_dir).parent / "splits.json"
    splits = training_splits(split_path, dataset, test_split_file=benchmark)
    selected = clip_names(explicit, "calibration clips")
    if set(selected) != set(splits.get("calibration", [])):
        raise ValueError(f"Invalid calibration selection: use the calibration list from {split_path}")
    if not set(selected).isdisjoint(clip_names(inference_clips, "inference clips")):
        raise ValueError("Invalid calibration selection for these inference clips")
    for name in selected:
        path = Path(data_dir) / f"{name}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing calibration clip: {path}")
    return selected, str(benchmark)
