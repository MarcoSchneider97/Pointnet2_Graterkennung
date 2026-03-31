from __future__ import annotations

import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model_name", ["pointnet_cls", "pointnet2_cls_ssg", "pointnet2_cls_msg"])
def test_train_test_and_predict_smoke(
    synthetic_classification_dataset: dict[str, Path],
    synthetic_config: Path,
    model_name: str,
) -> None:
    log_dir = f"pytest_cls_{model_name}_{uuid.uuid4().hex[:8]}"
    experiment_dir = REPO_ROOT / "log" / "classification" / log_dir

    try:
        train_result = subprocess.run(
            [
                sys.executable,
                "train_laserline_classification.py",
                "--config",
                str(synthetic_config),
                "--log_dir",
                log_dir,
                "--model",
                model_name,
                "--use_cpu",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Training complete." in train_result.stdout
        assert (experiment_dir / "checkpoints" / "best_model.pth").exists()
        assert (experiment_dir / "train_val_split_manifest.json").exists()
        assert (experiment_dir / "resolved_config.yaml").exists()
        assert (experiment_dir / "history.csv").exists()
        assert (experiment_dir / "best_metrics.json").exists()
        assert (experiment_dir / f"{model_name}.py").exists()

        test_result = subprocess.run(
            [
                sys.executable,
                "test_laserline_classification.py",
                "--config",
                str(synthetic_config),
                "--log_dir",
                log_dir,
                "--use_cpu",
                "--num_votes",
                "1",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Test instance accuracy" in test_result.stdout
        assert (experiment_dir / "test_metrics.json").exists()
        assert (experiment_dir / "confusion_matrix.csv").exists()

        predict_result = subprocess.run(
            [
                sys.executable,
                "predict_laserline.py",
                "--config",
                str(synthetic_config),
                "--log_dir",
                log_dir,
                "--file",
                str(synthetic_classification_dataset["predict_file"]),
                "--use_cpu",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Prediction:" in predict_result.stdout
    finally:
        shutil.rmtree(experiment_dir, ignore_errors=True)


def test_repeated_classification_runs_get_unique_directories(synthetic_config: Path) -> None:
    log_dir = f"pytest_cls_unique_{uuid.uuid4().hex[:8]}"
    classification_root = REPO_ROOT / "log" / "classification"
    requested_dir = classification_root / log_dir

    created_dirs: list[Path] = []
    try:
        first_result = subprocess.run(
            [
                sys.executable,
                "train_laserline_classification.py",
                "--config",
                str(synthetic_config),
                "--log_dir",
                log_dir,
                "--model",
                "pointnet_cls",
                "--use_cpu",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert requested_dir.exists()
        created_dirs.append(requested_dir)
        assert "Training complete." in first_result.stdout

        second_result = subprocess.run(
            [
                sys.executable,
                "train_laserline_classification.py",
                "--config",
                str(synthetic_config),
                "--log_dir",
                log_dir,
                "--model",
                "pointnet_cls",
                "--use_cpu",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        unique_dirs = sorted(classification_root.glob(f"{log_dir}__*"))
        assert len(unique_dirs) == 1
        created_dirs.extend(unique_dirs)
        assert "Using unique run directory" in second_result.stdout
        assert unique_dirs[0] != requested_dir
        assert (unique_dirs[0] / "checkpoints" / "best_model.pth").exists()
    finally:
        for directory in created_dirs:
            shutil.rmtree(directory, ignore_errors=True)
