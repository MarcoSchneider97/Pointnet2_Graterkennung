from __future__ import annotations

import importlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch.nn as nn

UPSTREAM_REPO = "yanx27/Pointnet_Pointnet2_pytorch"
UPSTREAM_COMMIT = "eb64fe0b4c24055559cea26299cb485dcb43d8dd"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    task: str
    dependencies: tuple[str, ...]
    min_points: int
    feature_layout: str
    upstream_exact: bool
    accepts_normal_channel: bool
    supports_amp: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "pointnet_cls": ModelSpec(
        name="pointnet_cls",
        task="classification",
        dependencies=("pointnet_utils.py",),
        min_points=1,
        feature_layout="classification_xyz_or_xyz_normals",
        upstream_exact=True,
        accepts_normal_channel=True,
        supports_amp=True,
    ),
    "pointnet2_cls_ssg": ModelSpec(
        name="pointnet2_cls_ssg",
        task="classification",
        dependencies=("pointnet2_utils.py",),
        min_points=32,
        feature_layout="classification_xyz_or_xyz_normals",
        upstream_exact=True,
        accepts_normal_channel=True,
        supports_amp=True,
    ),
    "pointnet2_cls_msg": ModelSpec(
        name="pointnet2_cls_msg",
        task="classification",
        dependencies=("pointnet2_utils.py",),
        min_points=128,
        feature_layout="classification_xyz_or_xyz_normals",
        upstream_exact=True,
        accepts_normal_channel=True,
        supports_amp=True,
    ),
    "pointnet2_cls_ssg_laserline": ModelSpec(
        name="pointnet2_cls_ssg_laserline",
        task="classification",
        dependencies=("pointnet2_utils.py",),
        min_points=1024,
        feature_layout="classification_xyz_or_xyz_normals",
        upstream_exact=False,
        accepts_normal_channel=True,
        supports_amp=False,
    ),
    "pointnet2_cls_msg_laserline": ModelSpec(
        name="pointnet2_cls_msg_laserline",
        task="classification",
        dependencies=("pointnet2_utils.py",),
        min_points=1024,
        feature_layout="classification_xyz_or_xyz_normals",
        upstream_exact=False,
        accepts_normal_channel=True,
        supports_amp=False,
    ),
    "pointnet_sem_seg": ModelSpec(
        name="pointnet_sem_seg",
        task="segmentation",
        dependencies=("pointnet_utils.py",),
        min_points=1,
        feature_layout="upstream_9d",
        upstream_exact=True,
        accepts_normal_channel=False,
        supports_amp=True,
    ),
    "pointnet2_sem_seg": ModelSpec(
        name="pointnet2_sem_seg",
        task="segmentation",
        dependencies=("pointnet2_utils.py",),
        min_points=32,
        feature_layout="upstream_9d",
        upstream_exact=True,
        accepts_normal_channel=False,
        supports_amp=True,
    ),
    "pointnet2_sem_seg_msg": ModelSpec(
        name="pointnet2_sem_seg_msg",
        task="segmentation",
        dependencies=("pointnet2_utils.py",),
        min_points=32,
        feature_layout="upstream_9d",
        upstream_exact=True,
        accepts_normal_channel=False,
        supports_amp=True,
    ),
    "laserline_sem_seg": ModelSpec(
        name="laserline_sem_seg",
        task="segmentation",
        dependencies=("pointnet2_utils.py",),
        min_points=32,
        feature_layout="legacy_xyz_normals",
        upstream_exact=False,
        accepts_normal_channel=True,
        supports_amp=True,
    ),
}

CLASSIFICATION_MODELS = tuple(spec.name for spec in MODEL_SPECS.values() if spec.task == "classification")
BENCHMARK_CLASSIFICATION_MODELS = ("pointnet_cls", "pointnet2_cls_ssg", "pointnet2_cls_msg")
SEGMENTATION_MODELS = tuple(spec.name for spec in MODEL_SPECS.values() if spec.task == "segmentation")


def get_model_spec(model_name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[model_name]
    except KeyError as error:
        raise ValueError(f"Unknown model '{model_name}'") from error


def validate_model_name(model_name: str, *, task: str) -> str:
    spec = get_model_spec(model_name)
    if spec.task != task:
        raise ValueError(f"Unsupported {task} model '{model_name}'.")
    return model_name


def validate_num_point(model_name: str, num_point: int) -> int:
    minimum = get_model_spec(model_name).min_points
    if num_point < minimum:
        raise ValueError(f"Model '{model_name}' requires num_point >= {minimum}, got {num_point}")
    return num_point


def instantiate_model(model_name: str, *, num_classes: int, use_normals: bool) -> nn.Module:
    spec = get_model_spec(model_name)
    model_module = importlib.import_module(model_name)
    if spec.accepts_normal_channel:
        return model_module.get_model(num_classes, normal_channel=use_normals)
    return model_module.get_model(num_classes)


def resolve_amp_enabled(model_name: str, requested_amp: bool) -> tuple[bool, str | None]:
    if not requested_amp:
        return False, None

    spec = get_model_spec(model_name)
    if spec.supports_amp:
        return True, None

    return (
        False,
        f"AMP requested for '{model_name}', but disabled automatically because its "
        "tight PointNet++ neighborhood queries are not stable with mixed precision "
        "on real laserline data. Training will run in float32 on the GPU.",
    )


def snapshot_model_artifacts(
    *,
    model_name: str,
    exp_dir: str | Path,
    project_root: str | Path,
    extra_files: tuple[str, ...] = (),
) -> None:
    models_dir = Path(project_root) / "models"
    target_dir = Path(exp_dir)

    files_to_copy = [models_dir / f"{model_name}.py"]
    files_to_copy.extend(models_dir / dependency for dependency in get_model_spec(model_name).dependencies)
    files_to_copy.extend(Path(project_root) / file_name for file_name in extra_files)

    for source in files_to_copy:
        if source.exists():
            shutil.copy(source, target_dir / source.name)
