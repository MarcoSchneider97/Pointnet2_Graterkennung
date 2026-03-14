from __future__ import annotations

import numpy as np


def resample_curve(points: np.ndarray, num_point: int) -> np.ndarray:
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


def normalize_xyz(points: np.ndarray) -> np.ndarray:
    centered = points - np.mean(points, axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(centered, axis=1))
    if scale > 1e-8:
        centered = centered / scale
    return centered


def estimate_normals_xz(points: np.ndarray) -> np.ndarray:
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
    return normals / normal_norm
