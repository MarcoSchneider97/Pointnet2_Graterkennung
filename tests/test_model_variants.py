from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from laserline.model_registry import (
    BENCHMARK_CLASSIFICATION_MODELS,
    CLASSIFICATION_MODELS,
    get_model_spec,
    instantiate_model,
    resolve_amp_enabled,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.append(str(MODELS_DIR))


@pytest.mark.parametrize(
    ("model_name", "num_point"),
    [
        ("pointnet_cls", 32),
        ("pointnet2_cls_ssg", 32),
        ("pointnet2_cls_msg", 128),
        ("pointnet2_cls_ssg_laserline", 1024),
        ("pointnet2_cls_msg_laserline", 1024),
    ],
)
def test_classification_model_variants_forward(model_name: str, num_point: int) -> None:
    model = instantiate_model(model_name, num_classes=2, use_normals=False)
    model.eval()

    points = torch.rand(2, 3, num_point)
    with torch.no_grad():
        logits, aux = model(points)

    assert logits.shape == (2, 2)
    assert aux is not None


@pytest.mark.parametrize(
    "model_name",
    ["laserline_sem_seg", "pointnet_sem_seg", "pointnet2_sem_seg", "pointnet2_sem_seg_msg"],
)
def test_segmentation_model_variants_forward(model_name: str) -> None:
    spec = get_model_spec(model_name)
    model = instantiate_model(model_name, num_classes=2, use_normals=False)
    model.eval()

    input_channels = 9 if spec.feature_layout == "upstream_9d" else 3
    points = torch.rand(1, input_channels, 32)
    with torch.no_grad():
        logits, aux = model(points)

    assert logits.shape == (1, 32, 2)
    assert aux is not None


def test_laserline_pointnet2_variants_disable_amp_automatically() -> None:
    enabled, reason = resolve_amp_enabled("pointnet2_cls_ssg_laserline", requested_amp=True)
    assert enabled is False
    assert reason is not None

    enabled, reason = resolve_amp_enabled("pointnet2_cls_msg_laserline", requested_amp=True)
    assert enabled is False
    assert reason is not None

    enabled, reason = resolve_amp_enabled("pointnet2_cls_ssg", requested_amp=True)
    assert enabled is True
    assert reason is None


def test_benchmark_default_includes_all_classification_variants() -> None:
    assert BENCHMARK_CLASSIFICATION_MODELS == CLASSIFICATION_MODELS
