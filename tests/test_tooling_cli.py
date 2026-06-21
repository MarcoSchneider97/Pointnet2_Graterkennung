from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_preprocessing_viewer_saves_png(
    synthetic_classification_dataset: dict[str, Path],
    synthetic_config: Path,
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "preprocessing.png"
    env = dict(os.environ, MPLBACKEND="Agg")

    result = subprocess.run(
        [
            sys.executable,
            "view_laserline_preprocessing.py",
            "--config",
            str(synthetic_config),
            "--file",
            str(synthetic_classification_dataset["sample_file"]),
            "--mode",
            "train",
            "--seed",
            "7",
            "--output",
            str(output_path),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    assert output_path.exists()
    assert "Saved preprocessing plot" in result.stdout


def test_preprocessing_viewer_saves_multiple_sample_plots(
    synthetic_config: Path,
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "preprocessing_batch"
    env = dict(os.environ, MPLBACKEND="Agg")

    result = subprocess.run(
        [
            sys.executable,
            "view_laserline_preprocessing.py",
            "--config",
            str(synthetic_config),
            "--split",
            "train",
            "--count",
            "3",
            "--shuffle",
            "--seed",
            "11",
            "--output",
            str(output_dir),
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    generated_pngs = sorted(output_dir.glob("*.png"))
    assert len(generated_pngs) == 3
    assert result.stdout.count("Saved preprocessing plot") == 3


def test_classification_benchmark_runner_writes_summary(synthetic_config: Path) -> None:
    benchmark_name = f"pytest_benchmark_{uuid.uuid4().hex[:8]}"
    benchmark_root = REPO_ROOT / "log" / "classification" / "benchmarks" / benchmark_name

    try:
        result = subprocess.run(
            [
                sys.executable,
                "benchmark_classification_models.py",
                "--config",
                str(synthetic_config),
                "--benchmark_name",
                benchmark_name,
                "--models",
                "pointnet_cls,pointnet2_cls_ssg,pointnet2_cls_msg",
                "--use_cpu",
            ],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        summary_json = benchmark_root / "summary.json"
        summary_csv = benchmark_root / "summary.csv"
        assert summary_json.exists()
        assert summary_csv.exists()

        payload = json.loads(summary_json.read_text(encoding="utf-8"))
        assert len(payload["models"]) == 3
        assert all("model_name" in row for row in payload["models"])
        assert "Starting model 'pointnet_cls'" in result.stdout
        assert "=== TRAIN pointnet_cls ===" in result.stdout
        assert "Benchmark finished." in result.stdout
    finally:
        shutil.rmtree(benchmark_root, ignore_errors=True)
