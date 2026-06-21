from __future__ import annotations

import numpy as np


def force_zero_y(points: np.ndarray) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError(f"Expected point array with shape [N, >=3], got {xyz.shape}")

    xyz = xyz[:, :3].copy()
    xyz[:, 1] = 0.0
    return xyz.astype(np.float32)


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


def _resolve_odd_window(window: int, num_points: int) -> int:
    window = max(int(window), 1)
    if window % 2 == 0:
        window += 1
    if window > num_points:
        window = num_points if num_points % 2 == 1 else max(num_points - 1, 1)
    return max(window, 1)


def _smooth_curve(points: np.ndarray, smoothing_window: int) -> np.ndarray:
    num_points = points.shape[0]
    window = _resolve_odd_window(smoothing_window, num_points)
    if window <= 1:
        return points.astype(np.float32, copy=True)

    pad = window // 2
    kernel = np.ones(window, dtype=np.float32) / float(window)
    padded = np.pad(points, ((pad, pad), (0, 0)), mode="edge")
    smoothed = np.empty_like(points, dtype=np.float32)

    for axis_index in range(points.shape[1]):
        smoothed[:, axis_index] = np.convolve(padded[:, axis_index], kernel, mode="valid")

    smoothed[:, 1] = 0.0
    return smoothed.astype(np.float32)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    return (vectors / norms).astype(np.float32)


def _angle_from_xz(vector: np.ndarray) -> float:
    return float(np.arctan2(vector[2], vector[0]))


def _vector_from_xz_angle(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), 0.0, np.sin(angle)], dtype=np.float32)


def _signed_angle_delta(previous_angle: float, current_angle: float) -> float:
    return float(np.arctan2(np.sin(current_angle - previous_angle), np.cos(current_angle - previous_angle)))


def _enforce_normal_continuity(
    normals: np.ndarray,
    *,
    max_neighbor_angle_degrees: float,
    enforce_same_direction: bool,
) -> np.ndarray:
    if normals.shape[0] == 0:
        return normals.astype(np.float32)

    consistent = normals.astype(np.float32, copy=True)
    if not enforce_same_direction:
        return _normalize_vectors(consistent)

    reference = np.mean(consistent, axis=0)
    if np.linalg.norm(reference) < 1e-8:
        reference = consistent[0]
    if np.linalg.norm(reference) < 1e-8:
        reference = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    reference = reference / max(np.linalg.norm(reference), 1e-8)

    if float(np.dot(consistent[0], reference)) < 0.0:
        consistent[0] *= -1.0

    max_delta = float(np.deg2rad(max_neighbor_angle_degrees))
    for index in range(1, consistent.shape[0]):
        previous = consistent[index - 1]
        current = consistent[index]

        if float(np.dot(previous, current)) < 0.0:
            current = -current

        previous_angle = _angle_from_xz(previous)
        current_angle = _angle_from_xz(current)
        angle_delta = _signed_angle_delta(previous_angle, current_angle)

        if abs(angle_delta) > max_delta:
            current_angle = previous_angle + np.clip(angle_delta, -max_delta, max_delta)
            current = _vector_from_xz_angle(current_angle)

        consistent[index] = current

    return _normalize_vectors(consistent)


def _orient_normals_to_positive_z(normals: np.ndarray) -> np.ndarray:
    if normals.shape[0] == 0:
        return normals.astype(np.float32)

    mean_normal = np.mean(normals, axis=0)
    if float(mean_normal[2]) < 0.0:
        return (-normals).astype(np.float32)
    return normals.astype(np.float32)


def estimate_normals_xz(
    points: np.ndarray,
    *,
    smoothing_window: int = 7,
    tangent_span: int = 5,
    max_neighbor_angle_degrees: float = 60.0,
    enforce_same_direction: bool = True,
) -> np.ndarray:
    xyz = force_zero_y(points)
    smoothed_xyz = _smooth_curve(xyz, smoothing_window=smoothing_window)
    num_points = smoothed_xyz.shape[0]
    span = max(1, min(int(tangent_span), max(num_points - 1, 1)))

    point_indices = np.arange(num_points)
    backward_indices = np.maximum(point_indices - span, 0)
    forward_indices = np.minimum(point_indices + span, num_points - 1)
    tangents = smoothed_xyz[forward_indices] - smoothed_xyz[backward_indices]
    tangents = _normalize_vectors(tangents)

    normals = np.zeros_like(tangents, dtype=np.float32)
    normals[:, 0] = -tangents[:, 2]
    normals[:, 1] = 0.0
    normals[:, 2] = tangents[:, 0]
    normals = _normalize_vectors(normals)
    normals = _enforce_normal_continuity(
        normals,
        max_neighbor_angle_degrees=max_neighbor_angle_degrees,
        enforce_same_direction=enforce_same_direction,
    )
    # Laserline classification expects a canonical sensor-facing normal direction.
    return _orient_normals_to_positive_z(normals)
