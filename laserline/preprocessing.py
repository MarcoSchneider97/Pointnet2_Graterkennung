from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .augmentation import augment_laserline_points
from .geometry import estimate_normals_xz, force_zero_y, normalize_xyz, resample_curve
from .io import load_scan_file


UPSTREAM_SEGMENTATION_FEATURE_LAYOUT = "upstream_9d"
LEGACY_SEGMENTATION_FEATURE_LAYOUT = "legacy_xyz_normals"


def default_normals_config() -> dict[str, int]:
    return {
        "smoothing_window": 7,
        "tangent_span": 5,
        "max_neighbor_angle_degrees": 60.0,
        "enforce_same_direction": True,
    }


def merge_normals_config(config: dict[str, Any] | None) -> dict[str, Any]:
    resolved = default_normals_config()
    if not config:
        return resolved

    for key, value in config.items():
        if key in {"smoothing_window", "tangent_span"} and value is not None:
            resolved[key] = int(value)
        elif key == "max_neighbor_angle_degrees" and value is not None:
            resolved[key] = float(value)
        elif key == "enforce_same_direction" and value is not None:
            resolved[key] = bool(value)
    return resolved


@dataclass(frozen=True)
class LaserlinePreprocessingResult:
    raw_xyz: np.ndarray
    resampled_xyz: np.ndarray
    normalized_xyz: np.ndarray
    augmented_xyz: np.ndarray | None
    final_xyz: np.ndarray
    normals: np.ndarray


def preprocess_laserline_points(
    xyz: np.ndarray,
    *,
    num_point: int,
    augmentation_config: dict[str, Any] | None = None,
    normals_config: dict[str, Any] | None = None,
    apply_augmentation: bool = False,
    resample: bool = True,
) -> LaserlinePreprocessingResult:
    raw_xyz = force_zero_y(xyz)
    if resample:
        resampled_xyz = resample_curve(raw_xyz, num_point).astype(np.float32)
    else:
        resampled_xyz = raw_xyz.astype(np.float32)
    normalized_xyz = normalize_xyz(resampled_xyz).astype(np.float32)

    augmented_xyz = None
    final_xyz = normalized_xyz
    if apply_augmentation:
        augmented_xyz = augment_laserline_points(normalized_xyz, augmentation_config).astype(np.float32)
        final_xyz = augmented_xyz

    resolved_normals_config = merge_normals_config(normals_config)
    normals = estimate_normals_xz(
        final_xyz,
        smoothing_window=resolved_normals_config["smoothing_window"],
        tangent_span=resolved_normals_config["tangent_span"],
        max_neighbor_angle_degrees=resolved_normals_config["max_neighbor_angle_degrees"],
        enforce_same_direction=resolved_normals_config["enforce_same_direction"],
    ).astype(np.float32)
    return LaserlinePreprocessingResult(
        raw_xyz=raw_xyz,
        resampled_xyz=resampled_xyz,
        normalized_xyz=normalized_xyz,
        augmented_xyz=augmented_xyz,
        final_xyz=final_xyz.astype(np.float32),
        normals=normals,
    )


def load_and_preprocess_laserline(
    file_path: str | Path,
    *,
    num_point: int,
    augmentation_config: dict[str, Any] | None = None,
    normals_config: dict[str, Any] | None = None,
    apply_augmentation: bool = False,
) -> LaserlinePreprocessingResult:
    xyz = load_scan_file(Path(file_path))
    return preprocess_laserline_points(
        xyz,
        num_point=num_point,
        augmentation_config=augmentation_config,
        normals_config=normals_config,
        apply_augmentation=apply_augmentation,
        resample=True,
    )


def build_classification_features(result: LaserlinePreprocessingResult, *, use_normals: bool) -> np.ndarray:
    if use_normals:
        return np.concatenate([result.final_xyz, result.normals], axis=1).astype(np.float32)
    return result.final_xyz.astype(np.float32)


def build_upstream_segmentation_features(result: LaserlinePreprocessingResult) -> np.ndarray:
    zero_rgb = np.zeros_like(result.resampled_xyz, dtype=np.float32)
    return np.concatenate([result.resampled_xyz, zero_rgb, result.normalized_xyz], axis=1).astype(np.float32)


def build_legacy_segmentation_features(result: LaserlinePreprocessingResult, *, use_normals: bool) -> np.ndarray:
    if use_normals:
        return np.concatenate([result.final_xyz, result.normals], axis=1).astype(np.float32)
    return result.final_xyz.astype(np.float32)
