from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import force_zero_y

SUPPORTED_EXTENSIONS = {".txt", ".csv", ".npy", ".xyz", ".json"}


def _load_json_scan(file_path: Path) -> np.ndarray:
    with file_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"JSON scan must contain an object with X/Z arrays: {file_path}")

    if "X" in payload and "Z" in payload:
        x = np.asarray(payload["X"], dtype=np.float32)
        z = np.asarray(payload["Z"], dtype=np.float32)
        y = np.zeros_like(x, dtype=np.float32)

        if x.ndim != 1 or z.ndim != 1 or y.ndim != 1:
            raise ValueError(f"JSON scan arrays must be one-dimensional: {file_path}")

        if not (len(x) == len(y) == len(z)):
            raise ValueError(
                f"JSON scan arrays must have matching lengths for X, Y and Z. "
                f"Got X={len(x)} Y={len(y)} Z={len(z)} in {file_path}"
            )

        xyz = np.stack([x, y, z], axis=1)
        return force_zero_y(xyz)

    if "profile_points_sensor_mm" in payload:
        profile_points = np.asarray(payload["profile_points_sensor_mm"], dtype=np.float32)
        if profile_points.ndim != 2 or profile_points.shape[1] < 3:
            raise ValueError(
                f"JSON sensor profile must contain profile_points_sensor_mm with shape [N, >=3]: {file_path}"
            )

        valid_mask = payload.get("valid_mask")
        if valid_mask is not None:
            valid_mask_array = np.asarray(valid_mask, dtype=bool)
            if valid_mask_array.ndim != 1 or len(valid_mask_array) != profile_points.shape[0]:
                raise ValueError(
                    f"JSON sensor profile valid_mask must be one-dimensional and match profile length: {file_path}"
                )
        else:
            valid_mask_array = np.ones(profile_points.shape[0], dtype=bool)

        finite_mask = np.isfinite(profile_points[:, :3]).all(axis=1)
        xyz = profile_points[valid_mask_array & finite_mask, :3]
        return force_zero_y(xyz)

    raise ValueError(f"JSON scan must contain 'X'/'Z' arrays or profile_points_sensor_mm: {file_path}")


def load_scan_file(file_path: Path) -> np.ndarray:
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension '{suffix}' for {file_path}")

    if suffix == ".json":
        xyz = _load_json_scan(file_path)
    else:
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
            xyz = force_zero_y(data[:, :3])

    if xyz.shape[0] < 2:
        raise ValueError(f"File {file_path} contains too few points ({xyz.shape[0]})")

    return force_zero_y(xyz)
