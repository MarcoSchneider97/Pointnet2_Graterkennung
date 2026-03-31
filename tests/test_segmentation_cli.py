from __future__ import annotations

import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "model_name",
    ["laserline_sem_seg", "pointnet_sem_seg", "pointnet2_sem_seg", "pointnet2_sem_seg_msg"],
)
def test_segmentation_train_and_eval_smoke(
    synthetic_segmentation_config: Path,
    model_name: str,
) -> None:
    log_dir = f"pytest_seg_{model_name}_{uuid.uuid4().hex[:8]}"
    experiment_dir = REPO_ROOT / "log" / "laserline_segmentation" / log_dir

    try:
        train_result = subprocess.run(
            [
                sys.executable,
                "train_laserline_segmentation.py",
                "--config",
                str(synthetic_segmentation_config),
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
        assert "Saved best model" in train_result.stdout
        assert (experiment_dir / "checkpoints" / "best_model.pth").exists()
        assert (experiment_dir / "resolved_config.yaml").exists()
        assert (experiment_dir / "history.csv").exists()
        assert (experiment_dir / "best_metrics.json").exists()
        assert (experiment_dir / f"{model_name}.py").exists()

        test_result = subprocess.run(
            [
                sys.executable,
                "test_laserline_segmentation.py",
                "--config",
                str(synthetic_segmentation_config),
                "--log_dir",
                log_dir,
                "--use_cpu",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Point accuracy:" in test_result.stdout
        assert "mIoU:" in test_result.stdout
        assert (experiment_dir / "test_metrics.json").exists()
        assert (experiment_dir / "confusion_matrix.csv").exists()
    finally:
        shutil.rmtree(experiment_dir, ignore_errors=True)
