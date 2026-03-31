from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
from torch.utils.data import Dataset

from .geometry import force_zero_y
from .io import SUPPORTED_EXTENSIONS
from .preprocessing import (
    LEGACY_SEGMENTATION_FEATURE_LAYOUT,
    UPSTREAM_SEGMENTATION_FEATURE_LAYOUT,
    build_legacy_segmentation_features,
    build_upstream_segmentation_features,
    preprocess_laserline_points,
)


class LaserLineSegmentationDataset(Dataset):
    """Per-point burr segmentation dataset for ordered laser lines.

    Expected layout:
      root/
        train/
          *.csv|txt|xyz|npy
        test/
          *.csv|txt|xyz|npy

    File format:
      - 3 columns: x,z,label
      - 4+ columns: x,y,z,label,(...)
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        num_point: int = 1024,
        use_normals: bool = True,
        num_seg_classes: int = 2,
        feature_layout: str = UPSTREAM_SEGMENTATION_FEATURE_LAYOUT,
        normals_config: dict | None = None,
    ):
        self.root = Path(root)
        self.split = split
        self.num_point = num_point
        self.use_normals = use_normals
        self.num_seg_classes = num_seg_classes
        self.feature_layout = feature_layout
        self.normals_config = normals_config

        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        self.files: List[Path] = [
            p for p in sorted(split_dir.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not self.files:
            raise ValueError(f"No files found in {split_dir}. Supported extensions: {SUPPORTED_EXTENSIONS}")

    def __len__(self) -> int:
        return len(self.files)

    @staticmethod
    def _load_xyz_label(file_path: Path):
        if file_path.suffix.lower() == ".npy":
            data = np.load(file_path)
        else:
            data = np.genfromtxt(file_path, delimiter=",", dtype=np.float32)
            if np.isnan(data).all() or data.ndim == 0:
                data = np.genfromtxt(file_path, delimiter=None, dtype=np.float32)

        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(1, -1)

        if data.shape[1] == 3:
            x = data[:, 0:1]
            z = data[:, 1:2]
            y = np.zeros_like(x)
            xyz = np.concatenate([x, y, z], axis=1)
            labels = data[:, 2].astype(np.int64)
        elif data.shape[1] >= 4:
            xyz = force_zero_y(data[:, :3])
            labels = data[:, 3].astype(np.int64)
        else:
            raise ValueError(f"File {file_path} must contain x,z,label or x,y,z,label. Got shape {data.shape}")

        if xyz.shape[0] < 2:
            raise ValueError(f"File {file_path} contains too few points: {xyz.shape[0]}")

        return xyz.astype(np.float32), labels

    def __getitem__(self, index: int):
        xyz, labels = self._load_xyz_label(self.files[index])

        source_idx = np.linspace(0, xyz.shape[0] - 1, self.num_point)
        source_idx = np.round(source_idx).astype(np.int64)
        xyz = xyz[source_idx]
        labels = labels[source_idx]

        result = preprocess_laserline_points(
            xyz,
            num_point=self.num_point,
            augmentation_config=None,
            normals_config=self.normals_config,
            apply_augmentation=False,
            resample=False,
        )
        if self.feature_layout == UPSTREAM_SEGMENTATION_FEATURE_LAYOUT:
            points = build_upstream_segmentation_features(result)
        elif self.feature_layout == LEGACY_SEGMENTATION_FEATURE_LAYOUT:
            points = build_legacy_segmentation_features(result, use_normals=self.use_normals)
        else:
            raise ValueError(f"Unsupported segmentation feature_layout: {self.feature_layout}")

        labels = np.clip(labels, 0, self.num_seg_classes - 1).astype(np.int64)
        return points, labels
