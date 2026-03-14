from __future__ import annotations

from pathlib import Path

import numpy as np

SUPPORTED_EXTENSIONS = {".txt", ".csv", ".npy", ".xyz"}


def load_scan_file(file_path: Path) -> np.ndarray:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension '{suffix}' for {file_path}")

    if suffix == ".npy":
        data = np.load(file_path)
    else:
        data = np.genfromtxt(file_path, delimiter=",", dtype=np.float32)
        if np.isnan(data).all() or data.ndim == 0:
            data = np.genfromtxt(file_path, delimiter=None, dtype=np.float32)

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] < 2:
        raise ValueError(f"File {file_path} needs at least 2 columns, got {data.shape}")

    if data.shape[1] == 2:
        x = data[:, 0:1]
        y = np.zeros_like(x)
        z = data[:, 1:2]
        xyz = np.concatenate([x, y, z], axis=1)
    else:
        xyz = data[:, :3]

    if xyz.shape[0] < 2:
        raise ValueError(f"File {file_path} contains too few points ({xyz.shape[0]})")

    return xyz
