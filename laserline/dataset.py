from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from torch.utils.data import Dataset

from .io import SUPPORTED_EXTENSIONS
from .preprocessing import build_classification_features, load_and_preprocess_laserline


DEFAULT_TRACE_REGEX = r"Trace\d+"


@dataclass(frozen=True)
class LaserLineSample:
    source_path: Path
    class_name: str
    canonical_class: str
    trace_id: str


def normalize_class_name(class_name: str) -> str:
    return class_name.strip().replace(" ", "_").lower()


def canonicalize_class_name(class_name: str, class_aliases: dict[str, str] | None = None) -> str:
    alias_map = {
        normalize_class_name(alias): normalize_class_name(target)
        for alias, target in (class_aliases or {}).items()
    }
    normalized_class = normalize_class_name(class_name)
    return alias_map.get(normalized_class, normalized_class)


def discover_classification_samples(
    split_root: str | Path,
    *,
    class_aliases: dict[str, str] | None = None,
    recursive: bool = True,
    trace_regex: str = DEFAULT_TRACE_REGEX,
) -> list[LaserLineSample]:
    split_root = Path(split_root)
    if not split_root.exists():
        raise FileNotFoundError(f"Split directory not found: {split_root}")

    class_dirs = sorted(directory for directory in split_root.iterdir() if directory.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least 2 class directories in {split_root}, got {[d.name for d in class_dirs]}")

    trace_pattern = re.compile(trace_regex, flags=re.IGNORECASE)
    samples: list[LaserLineSample] = []

    for class_dir in class_dirs:
        file_iter = class_dir.rglob("*") if recursive else class_dir.glob("*")
        file_paths = sorted(
            path for path in file_iter if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for file_path in file_paths:
            trace_match = trace_pattern.search(file_path.name)
            trace_id = normalize_class_name(trace_match.group(0) if trace_match else file_path.stem)
            samples.append(
                LaserLineSample(
                    source_path=file_path.resolve(),
                    class_name=class_dir.name,
                    canonical_class=canonicalize_class_name(class_dir.name, class_aliases),
                    trace_id=trace_id,
                )
            )

    if not samples:
        raise ValueError(f"No samples found in {split_root}. Supported extensions: {SUPPORTED_EXTENSIONS}")

    return samples


class LaserLineDataset(Dataset):
    """Laser line classification dataset for recursive folder layouts and JSON laser scans."""

    def __init__(
        self,
        root: str | None = None,
        split: str | None = "train",
        num_point: int = 1024,
        use_normals: bool = True,
        *,
        recursive: bool = True,
        class_aliases: dict[str, str] | None = None,
        trace_regex: str = DEFAULT_TRACE_REGEX,
        samples: Iterable[LaserLineSample] | None = None,
        class_names: Sequence[str] | None = None,
        augmentation_config: dict | None = None,
        normals_config: dict | None = None,
    ):
        self.root = Path(root) if root is not None else None
        self.split = split
        self.num_point = num_point
        self.use_normals = use_normals
        self.recursive = recursive
        self.class_aliases = class_aliases or {}
        self.trace_regex = trace_regex
        self.augmentation_config = augmentation_config
        self.normals_config = normals_config

        if samples is None:
            if self.root is None:
                raise ValueError("Either 'root' or 'samples' must be provided for LaserLineDataset.")
            split_dir = self._resolve_split_root(self.root, split)
            self.samples = discover_classification_samples(
                split_dir,
                class_aliases=self.class_aliases,
                recursive=self.recursive,
                trace_regex=self.trace_regex,
            )
        else:
            self.samples = list(samples)

        if not self.samples:
            raise ValueError("LaserLineDataset received no samples.")

        discovered_classes = sorted({sample.canonical_class for sample in self.samples})
        self.classes = list(class_names) if class_names is not None else discovered_classes
        if len(self.classes) < 2:
            raise ValueError(f"Expected at least 2 classes, got {self.classes}")

        if unknown_classes := sorted(set(discovered_classes) - set(self.classes)):
            raise ValueError(f"Samples contain classes not present in class_names: {unknown_classes}")

        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.sample_labels: List[int] = [self.class_to_idx[sample.canonical_class] for sample in self.samples]

    @staticmethod
    def _resolve_split_root(root: Path, split: str | None) -> Path:
        if split is None:
            return root
        candidate = root / split
        return candidate if candidate.exists() else root

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        result = load_and_preprocess_laserline(
            sample.source_path,
            num_point=self.num_point,
            augmentation_config=self.augmentation_config,
            normals_config=self.normals_config,
            apply_augmentation=self.augmentation_config is not None,
        )
        points = build_classification_features(result, use_normals=self.use_normals)
        return points, np.int32(self.sample_labels[index])

    def get_num_classes(self) -> int:
        return len(self.classes)

    def get_class_names(self):
        return list(self.classes)
