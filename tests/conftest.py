from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json_scan(path: Path, *, amplitude: float, offset: float) -> None:
    x = np.linspace(-1.0, 1.0, 64)
    z = offset + amplitude * np.sin(np.linspace(0.0, np.pi, 64))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"X": x.tolist(), "Z": z.tolist()}), encoding="utf-8")


def _write_json_scan_with_y(path: Path, *, amplitude: float, offset: float, y_offset: float) -> None:
    x = np.linspace(-1.0, 1.0, 64)
    y = np.full(64, y_offset, dtype=np.float32)
    z = offset + amplitude * np.sin(np.linspace(0.0, np.pi, 64))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"X": x.tolist(), "Y": y.tolist(), "Z": z.tolist()}), encoding="utf-8")


def _write_segmentation_scan(path: Path, *, amplitude: float, offset: float) -> None:
    x = np.linspace(-1.0, 1.0, 64)
    z = offset + amplitude * np.sin(np.linspace(0.0, np.pi, 64))
    labels = (z > (offset + (amplitude * 0.55))).astype(int)
    data = np.column_stack([x, z, labels]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, delimiter=",", fmt=["%.6f", "%.6f", "%d"])


@pytest.fixture
def synthetic_classification_dataset(tmp_path: Path) -> dict[str, Path]:
    train_root = tmp_path / "train"
    test_root = tmp_path / "test"
    train_classes = {"mit_grat": 0.9, "ohne_grat": -0.9}
    test_classes = {"mit_Grat": 0.9, "ohne_Grat": -0.9}

    for class_name, offset in train_classes.items():
        for trace_id in range(3):
            for line_id in range(2):
                file_path = (
                    train_root
                    / class_name
                    / f"bauteil{trace_id + 1}"
                    / f"Artis_Trace{trace_id:03d}_Linie{line_id:05d}.json"
                )
                _write_json_scan(file_path, amplitude=0.1 + (0.02 * trace_id), offset=offset)

    for class_name, offset in test_classes.items():
        for trace_id in range(2):
            file_path = test_root / class_name / f"bearbeitet_Trace{trace_id}_Linie00000.json"
            _write_json_scan(file_path, amplitude=0.05 + (0.01 * trace_id), offset=offset)

    sample_file = train_root / "mit_grat" / "bauteil1" / "Artis_Trace000_Linie00000.json"
    predict_file = test_root / "mit_Grat" / "bearbeitet_Trace0_Linie00000.json"
    return {
        "train_root": train_root,
        "test_root": test_root,
        "sample_file": sample_file,
        "predict_file": predict_file,
    }


@pytest.fixture
def synthetic_config(tmp_path: Path, synthetic_classification_dataset: dict[str, Path]) -> Path:
    config = {
        "classification": {
            "train_root": str(synthetic_classification_dataset["train_root"]),
            "test_root": str(synthetic_classification_dataset["test_root"]),
            "class_aliases": {
                "mit_grat": "mit_grat",
                "mit_Grat": "mit_grat",
                "ohne_grat": "ohne_grat",
                "ohne_Grat": "ohne_grat",
            },
            "split": {
                "strategy": "trace_grouped",
                "trace_regex": r"Trace\d+",
                "val_ratio": 0.2,
                "seed": 42,
            },
            "loader": {
                "recursive": True,
                "format": "json_xz",
            },
            "training": {
                "model": "pointnet2_cls_ssg",
                "num_point": 128,
                "batch_size": 2,
                "epoch": 1,
                "learning_rate": 0.001,
                "optimizer": "Adam",
                "decay_rate": 0.0001,
                "workers": 0,
                "use_normals": False,
                "label_smoothing": 0.0,
                "log_dir": "pytest_smoke_default",
                "seed": 42,
                "augmentation": {
                    "enabled": True,
                    "normalize_after": True,
                    "rotate_y": {
                        "enabled": True,
                        "max_degrees": 90.0,
                    },
                    "noise": {
                        "enabled": True,
                        "sigma": 0.002,
                        "clip": 0.01,
                        "axes": ["z"],
                    },
                },
                "normals": {
                    "smoothing_window": 5,
                    "tangent_span": 3,
                    "max_neighbor_angle_degrees": 60.0,
                    "enforce_same_direction": True,
                },
                "early_stopping": {
                    "enabled": True,
                    "patience": 3,
                    "min_delta": 0.001,
                },
            },
        },
        "runtime": {
            "device": "cpu",
            "gpu": "0",
        },
    }

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


@pytest.fixture
def synthetic_segmentation_dataset(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "laserline_seg"
    for split, offset in (("train", 0.2), ("test", -0.2)):
        for file_index in range(2):
            file_path = root / split / f"line_{file_index:02d}.csv"
            _write_segmentation_scan(file_path, amplitude=0.15 + (0.02 * file_index), offset=offset)
    return {"data_root": root}


@pytest.fixture
def synthetic_segmentation_config(tmp_path: Path, synthetic_segmentation_dataset: dict[str, Path]) -> Path:
    config = {
        "segmentation": {
            "data_root": str(synthetic_segmentation_dataset["data_root"]),
            "feature_layout": "upstream_9d",
            "force_zero_y": True,
            "training": {
                "model": "pointnet2_sem_seg",
                "num_point": 32,
                "num_seg_classes": 2,
                "batch_size": 2,
                "epoch": 1,
                "learning_rate": 0.001,
                "decay_rate": 0.0001,
                "workers": 0,
                "use_normals": False,
                "normals": {
                    "smoothing_window": 5,
                    "tangent_span": 3,
                    "max_neighbor_angle_degrees": 60.0,
                    "enforce_same_direction": True,
                },
                "log_dir": "pytest_seg_default",
            },
        },
        "runtime": {
            "device": "cpu",
            "gpu": "0",
        },
    }

    config_path = tmp_path / "segmentation_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


@pytest.fixture
def synthetic_json_with_y_file(tmp_path: Path) -> Path:
    file_path = tmp_path / "with_y.json"
    _write_json_scan_with_y(file_path, amplitude=0.2, offset=0.4, y_offset=7.5)
    return file_path
