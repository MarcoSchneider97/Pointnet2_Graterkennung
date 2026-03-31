from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from laserline.augmentation import augment_laserline_points
from laserline.classification_split import split_samples_by_trace
from laserline.dataset import LaserLineDataset, discover_classification_samples
from laserline.geometry import estimate_normals_xz
from laserline.io import load_scan_file
from laserline.preprocessing import build_upstream_segmentation_features, preprocess_laserline_points


def test_load_json_scan_supports_xz_format(synthetic_classification_dataset: dict[str, Path]) -> None:
    xyz = load_scan_file(synthetic_classification_dataset["sample_file"])
    assert xyz.shape == (64, 3)
    assert xyz[:, 1].sum() == pytest.approx(0.0)


def test_load_json_scan_rejects_mismatched_lengths(tmp_path: Path) -> None:
    invalid_file = tmp_path / "invalid.json"
    invalid_file.write_text(json.dumps({"X": [0.0, 1.0], "Z": [0.0]}), encoding="utf-8")

    with pytest.raises(ValueError, match="matching lengths"):
        load_scan_file(invalid_file)


def test_load_json_scan_forces_y_to_zero_even_if_present(synthetic_json_with_y_file: Path) -> None:
    xyz = load_scan_file(synthetic_json_with_y_file)
    assert xyz.shape == (64, 3)
    assert np.allclose(xyz[:, 1], 0.0)


def test_dataset_discovers_recursive_samples_and_canonical_classes(
    synthetic_classification_dataset: dict[str, Path],
) -> None:
    dataset = LaserLineDataset(
        root=str(synthetic_classification_dataset["train_root"]),
        split=None,
        num_point=32,
        use_normals=False,
        recursive=True,
        class_aliases={
            "mit_grat": "mit_grat",
            "mit_Grat": "mit_grat",
            "ohne_grat": "ohne_grat",
            "ohne_Grat": "ohne_grat",
        },
    )

    assert len(dataset) == 12
    assert dataset.get_class_names() == ["mit_grat", "ohne_grat"]
    assert dataset.samples[0].source_path.suffix == ".json"
    assert dataset.samples[0].trace_id.startswith("trace")


def test_trace_group_split_is_deterministic_and_disjoint(synthetic_classification_dataset: dict[str, Path]) -> None:
    samples = discover_classification_samples(
        synthetic_classification_dataset["train_root"],
        class_aliases={
            "mit_grat": "mit_grat",
            "mit_Grat": "mit_grat",
            "ohne_grat": "ohne_grat",
            "ohne_Grat": "ohne_grat",
        },
        recursive=True,
    )

    train_a, val_a, _ = split_samples_by_trace(samples, train_root=synthetic_classification_dataset["train_root"], val_ratio=0.2, seed=42)
    train_b, val_b, _ = split_samples_by_trace(samples, train_root=synthetic_classification_dataset["train_root"], val_ratio=0.2, seed=42)

    assert [sample.source_path for sample in train_a] == [sample.source_path for sample in train_b]
    assert [sample.source_path for sample in val_a] == [sample.source_path for sample in val_b]

    train_traces = {(sample.canonical_class, sample.trace_id) for sample in train_a}
    val_traces = {(sample.canonical_class, sample.trace_id) for sample in val_a}
    assert train_traces.isdisjoint(val_traces)
    assert {sample.canonical_class for sample in train_a} == {"mit_grat", "ohne_grat"}
    assert {sample.canonical_class for sample in val_a} == {"mit_grat", "ohne_grat"}


def test_augmentation_noise_can_be_limited_to_z_axis() -> None:
    np.random.seed(11)
    base_points = np.stack(
        [
            np.linspace(-1.0, 1.0, 32, dtype=np.float32),
            np.zeros(32, dtype=np.float32),
            np.linspace(0.0, 0.5, 32, dtype=np.float32),
        ],
        axis=1,
    )

    augmented = augment_laserline_points(
        base_points,
        {
            "enabled": True,
            "normalize_after": False,
            "rotate_y": {"enabled": False},
            "noise": {"enabled": True, "sigma": 0.01, "clip": 0.02, "axes": ["z"]},
        },
    )

    assert np.allclose(augmented[:, 0], base_points[:, 0])
    assert np.allclose(augmented[:, 1], base_points[:, 1])
    assert not np.allclose(augmented[:, 2], base_points[:, 2])


def test_augmentation_pipeline_rotates_adds_noise_and_renormalizes() -> None:
    np.random.seed(7)
    base_points = np.stack(
        [
            np.linspace(-1.0, 1.0, 64, dtype=np.float32),
            np.zeros(64, dtype=np.float32),
            np.linspace(0.1, 0.6, 64, dtype=np.float32),
        ],
        axis=1,
    )

    augmented = augment_laserline_points(
        base_points,
        {
            "enabled": True,
            "normalize_after": True,
            "rotate_y": {"enabled": True, "max_degrees": 180.0},
            "noise": {"enabled": True, "sigma": 0.01, "clip": 0.02, "axes": ["z"]},
        },
    )

    assert augmented.shape == base_points.shape
    assert not np.allclose(augmented, base_points)
    assert np.max(np.linalg.norm(augmented, axis=1)) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(augmented[:, 1], 0.0, atol=1e-6)


def test_upstream_segmentation_feature_layout_is_9d() -> None:
    xyz = np.stack(
        [
            np.linspace(-2.0, 2.0, 32, dtype=np.float32),
            np.ones(32, dtype=np.float32) * 3.5,
            np.linspace(0.0, 1.0, 32, dtype=np.float32),
        ],
        axis=1,
    )
    result = preprocess_laserline_points(
        xyz,
        num_point=32,
        augmentation_config=None,
        apply_augmentation=False,
        resample=False,
    )
    features = build_upstream_segmentation_features(result)

    assert features.shape == (32, 9)
    assert np.allclose(features[:, 1], 0.0)
    assert np.allclose(features[:, 3:6], 0.0)
    assert np.allclose(features[:, 7], 0.0)


def test_normals_estimation_is_stable_with_local_smoothing_and_span() -> None:
    x = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    z = (0.35 * x) + np.random.default_rng(7).normal(0.0, 0.006, size=x.shape[0]).astype(np.float32)
    points = np.stack([x, np.zeros_like(x), z], axis=1)

    normals = estimate_normals_xz(points, smoothing_window=9, tangent_span=7)
    expected_normal = np.array([-0.35, 0.0, 1.0], dtype=np.float32)
    expected_normal /= np.linalg.norm(expected_normal)
    alignment = np.abs(normals @ expected_normal)

    assert float(np.median(alignment)) > 0.98


def test_normals_are_kept_in_one_direction_and_neighbor_turn_is_limited() -> None:
    x = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    z = (0.25 * x) + np.random.default_rng(21).normal(0.0, 0.01, size=x.shape[0]).astype(np.float32)
    points = np.stack([x, np.zeros_like(x), z], axis=1)

    normals = estimate_normals_xz(
        points,
        smoothing_window=11,
        tangent_span=7,
        max_neighbor_angle_degrees=60.0,
        enforce_same_direction=True,
    )

    mean_normal = normals.mean(axis=0)
    mean_normal /= np.linalg.norm(mean_normal)
    assert np.all(normals @ mean_normal > 0.0)

    neighbor_dot = np.sum(normals[1:] * normals[:-1], axis=1)
    assert float(np.min(neighbor_dot)) >= float(np.cos(np.deg2rad(60.0)) - 1e-4)
