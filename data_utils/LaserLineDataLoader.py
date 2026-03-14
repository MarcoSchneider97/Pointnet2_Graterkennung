"""Data loader for laser triangulation line scans used for burr/no-burr classification.

Each sample is expected to provide X and Z coordinates (2 columns). The loader
converts them to PointNet++ features [x, y, z, nx, ny, nz] where y is fixed to 0.
Normals are estimated along the polyline by finite differences.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset


SUPPORTED_EXTENSIONS = {".txt", ".csv", ".npy", ".xyz"}


class LaserLineDataLoader(Dataset):
    """Dataset for binary (or multi-class) classification on laser line scans.

    Expected folder layout:

    root/
      train/
        IO/
          sample_001.csv
          ...
        NIO/
          sample_101.csv
      test/
        IO/
        NIO/

    Each file contains either:
      - 2 columns: x, z
      - 3 columns: x, y, z (y will still be kept as provided)

    For 2-column data, y is set to 0.0.
    """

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
            raise ValueError(f"Expected at least 2 class folders in {split_dir}, found: {self.classes}")

        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples: List[Tuple[Path, int]] = []

        for class_name in self.classes:
            class_dir = split_dir / class_name
            for file_path in sorted(class_dir.iterdir()):
                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS and file_path.is_file():
                    self.samples.append((file_path, self.class_to_idx[class_name]))

        if not self.samples:
            raise ValueError(f"No samples found in {split_dir}. Supported extensions: {SUPPORTED_EXTENSIONS}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        file_path, label = self.samples[index]
        xyz = self._load_xyz(file_path)
        xyz = self._resample_curve(xyz, self.num_point)
        xyz = self._normalize_xyz(xyz)

        if self.use_normals:
            normals = self._estimate_normals(xyz)
            points = np.concatenate([xyz, normals], axis=1).astype(np.float32)
        else:
            points = xyz.astype(np.float32)

        return points, np.int32(label)

    @staticmethod
    def _load_xyz(file_path: Path) -> np.ndarray:
        if file_path.suffix.lower() == ".npy":
            data = np.load(file_path)
        else:
            data = np.genfromtxt(file_path, delimiter=",", dtype=np.float32)
            if np.isnan(data).all() or data.ndim == 0:
                data = np.genfromtxt(file_path, delimiter=None, dtype=np.float32)

        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, data.shape[0])

        if data.shape[1] == 2:
            x = data[:, 0:1]
            z = data[:, 1:2]
            y = np.zeros_like(x)
            xyz = np.concatenate([x, y, z], axis=1)
        elif data.shape[1] >= 3:
            xyz = data[:, :3]
        else:
            raise ValueError(f"File {file_path} must contain at least 2 columns, got shape {data.shape}")

        if xyz.shape[0] < 2:
            raise ValueError(f"File {file_path} contains too few points: {xyz.shape[0]}")

        return xyz

    @staticmethod
    def _resample_curve(points: np.ndarray, num_point: int) -> np.ndarray:
        """Resample ordered polyline to fixed number of points using arc-length interpolation."""
        diffs = np.diff(points, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])

        total_length = cumulative[-1]
        if total_length <= 1e-8:
            idx = np.random.choice(points.shape[0], num_point, replace=True)
            return points[idx]

        targets = np.linspace(0.0, total_length, num_point)
        x = np.interp(targets, cumulative, points[:, 0])
        y = np.interp(targets, cumulative, points[:, 1])
        z = np.interp(targets, cumulative, points[:, 2])
        return np.stack([x, y, z], axis=1)

    @staticmethod
    def _normalize_xyz(points: np.ndarray) -> np.ndarray:
        centered = points - np.mean(points, axis=0, keepdims=True)
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale > 1e-8:
            centered = centered / scale
        return centered

    @staticmethod
    def _estimate_normals(points: np.ndarray) -> np.ndarray:
        """Estimate per-point normals for line data in the X-Z plane.

        Tangent is computed from local finite differences; normal is a 90° rotation
        in X-Z plane: n = [-tz, 0, tx].
        """
        tangents = np.zeros_like(points, dtype=np.float32)
        tangents[1:-1] = points[2:] - points[:-2]
        tangents[0] = points[1] - points[0]
        tangents[-1] = points[-1] - points[-2]

        tangent_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangent_norm[tangent_norm < 1e-8] = 1.0
        tangents = tangents / tangent_norm

        normals = np.zeros_like(tangents, dtype=np.float32)
        normals[:, 0] = -tangents[:, 2]
        normals[:, 1] = 0.0
        normals[:, 2] = tangents[:, 0]

        normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
        normal_norm[normal_norm < 1e-8] = 1.0
        normals = normals / normal_norm
        return normals

    def get_num_classes(self) -> int:
        return len(self.classes)

    def get_class_names(self) -> Sequence[str]:
        return self.classes
