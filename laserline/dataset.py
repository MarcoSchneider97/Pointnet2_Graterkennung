from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
from torch.utils.data import Dataset

from .geometry import estimate_normals_xz, normalize_xyz, resample_curve
from .io import SUPPORTED_EXTENSIONS, load_scan_file


class LaserLineDataset(Dataset):
    """Laser line classification dataset with folder split train/<class>, test/<class>."""

    def __init__(self, root: str, split: str = "train", num_point: int = 1024, use_normals: bool = True):
        self.root = Path(root)
        self.split = split
        self.num_point = num_point
        self.use_normals = use_normals

        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self.classes = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
        if len(self.classes) < 2:
            raise ValueError(f"Expected at least 2 classes in {split_dir}, got {self.classes}")

        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples: List[Tuple[Path, int]] = []

        for class_name in self.classes:
            class_dir = split_dir / class_name
            for file_path in sorted(class_dir.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    self.samples.append((file_path, self.class_to_idx[class_name]))

        if not self.samples:
            raise ValueError(f"No samples found in {split_dir}. Supported extensions: {SUPPORTED_EXTENSIONS}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        file_path, label = self.samples[index]
        xyz = load_scan_file(file_path)
        xyz = resample_curve(xyz, self.num_point)
        xyz = normalize_xyz(xyz)

        if self.use_normals:
            normals = estimate_normals_xz(xyz)
            points = np.concatenate([xyz, normals], axis=1).astype(np.float32)
        else:
            points = xyz.astype(np.float32)

        return points, np.int32(label)

    def get_num_classes(self) -> int:
        return len(self.classes)

    def get_class_names(self):
        return self.classes
