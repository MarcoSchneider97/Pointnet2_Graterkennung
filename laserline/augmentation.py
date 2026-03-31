from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import normalize_xyz


def default_augmentation_config() -> dict[str, Any]:
    return {
        "enabled": True,
        "normalize_after": True,
        "rotate_y": {
            "enabled": True,
            "max_degrees": 180.0,
        },
        "noise": {
            "enabled": True,
            "sigma": 0.001,
            "clip": 0.003,
            "axes": ["z"],
        },
    }


def merge_augmentation_config(config: dict[str, Any] | None) -> dict[str, Any]:
    resolved = default_augmentation_config()
    if not config:
        return resolved

    for key, value in config.items():
        if isinstance(value, dict) and isinstance(resolved.get(key), dict):
            resolved[key].update(value)
        else:
            resolved[key] = value
    return resolved


def rotate_points_y(points: np.ndarray, angle_radians: float) -> np.ndarray:
    cosval = float(np.cos(angle_radians))
    sinval = float(np.sin(angle_radians))
    rotation_matrix = np.array(
        [
            [cosval, 0.0, sinval],
            [0.0, 1.0, 0.0],
            [-sinval, 0.0, cosval],
        ],
        dtype=np.float32,
    )
    return points @ rotation_matrix.T


def add_gaussian_noise(points: np.ndarray, *, sigma: float, clip: float, axes: list[str] | tuple[str, ...]) -> np.ndarray:
    axis_to_index = {"x": 0, "y": 1, "z": 2}
    enabled_axes = {axis.lower() for axis in axes}

    noise = np.zeros_like(points, dtype=np.float32)
    for axis_name, axis_index in axis_to_index.items():
        if axis_name in enabled_axes and axis_index < noise.shape[1]:
            axis_noise = np.random.normal(loc=0.0, scale=sigma, size=points.shape[0]).astype(np.float32)
            noise[:, axis_index] = np.clip(axis_noise, -clip, clip)

    return points + noise


def augment_laserline_points(
    points: np.ndarray,
    augmentation_config: dict[str, Any] | None,
) -> np.ndarray:
    config = merge_augmentation_config(augmentation_config)
    augmented = np.asarray(points, dtype=np.float32).copy()

    if not config.get("enabled", True):
        return normalize_xyz(augmented) if config.get("normalize_after", True) else augmented

    rotate_cfg = config.get("rotate_y", {})
    if rotate_cfg.get("enabled", True):
        max_degrees = float(rotate_cfg.get("max_degrees", 180.0))
        max_radians = np.deg2rad(max_degrees)
        angle_radians = float(np.random.uniform(-max_radians, max_radians))
        augmented = rotate_points_y(augmented, angle_radians)

    noise_cfg = config.get("noise", {})
    if noise_cfg.get("enabled", True):
        sigma = float(noise_cfg.get("sigma", 0.005))
        clip = float(noise_cfg.get("clip", 0.02))
        axes = noise_cfg.get("axes")
        if axes is None:
            axes = ["z"]
        if isinstance(axes, str):
            axes = [axes]
        augmented = add_gaussian_noise(augmented, sigma=sigma, clip=clip, axes=list(axes))

    if config.get("normalize_after", True):
        augmented = normalize_xyz(augmented)

    return augmented.astype(np.float32)
