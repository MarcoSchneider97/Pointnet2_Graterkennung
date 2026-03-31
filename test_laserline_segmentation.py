"""Evaluation script for per-point burr segmentation on laser lines."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.config import coalesce, load_config
from laserline.model_registry import UPSTREAM_COMMIT, get_model_spec, instantiate_model, validate_model_name
from laserline.preprocessing import merge_normals_config
from laserline.reporting import segmentation_metrics_from_confusion, write_confusion_matrix_csv, write_json
from laserline.segmentation_dataset import LaserLineSegmentationDataset

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR
sys.path.append(str(ROOT_DIR / "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laserline segmentation evaluation")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument("--data_root", type=str, default=None, help="root containing train/test segmentation splits")
    parser.add_argument("--log_dir", type=str, required=True, help="experiment root name under log/laserline_segmentation")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    parser.add_argument("--workers", type=int, default=None, help="dataloader workers")
    parser.add_argument("--use_cpu", action="store_true", default=None, help="force CPU mode")
    parser.add_argument("--gpu", type=str, default=None, help="GPU id")
    return parser.parse_args()


def mean_iou(pred, target, num_class):
    ious = []
    for cls in range(num_class):
        inter = np.logical_and(pred == cls, target == cls).sum()
        union = np.logical_or(pred == cls, target == cls).sum()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def torch_runtime_diagnostics() -> dict[str, object]:
    diagnostics: dict[str, object] = {
        "python_executable": sys.executable,
        "torch_file": torch.__file__,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
    }
    if torch.cuda.is_available():
        diagnostics["cuda_device_name"] = torch.cuda.get_device_name(0)
        diagnostics["cuda_device_count"] = torch.cuda.device_count()
    return diagnostics


def resolve_device(*, use_cpu: bool, requested_device: str) -> tuple[torch.device, str | None]:
    if use_cpu or requested_device == "cpu":
        return torch.device("cpu"), None
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            return torch.device("cpu"), (
                "CUDA was requested but is not available in the active Python runtime. "
                "Falling back to CPU.\n"
                f"Diagnostics: {torch_runtime_diagnostics()}"
            )
        return torch.device("cuda"), None
    raise ValueError(f"Unsupported runtime.device value: {requested_device}")


def main(args):
    config = load_config(args.config)
    segmentation_cfg = config.get("segmentation", {})
    training_cfg = segmentation_cfg.get("training", {})
    runtime_cfg = config.get("runtime", {})

    data_root = Path(coalesce(args.data_root, segmentation_cfg.get("data_root", "data/laserline_seg")))
    requested_device = str(runtime_cfg.get("device", "cuda")).lower()
    use_cpu = requested_device == "cpu" if args.use_cpu is None else args.use_cpu
    gpu = str(coalesce(args.gpu, runtime_cfg.get("gpu", "0")))

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    device, device_warning = resolve_device(use_cpu=use_cpu, requested_device=requested_device)

    experiment_dir = Path("log") / "laserline_segmentation" / args.log_dir
    checkpoint_path = experiment_dir / "checkpoints" / "best_model.pth"
    test_metrics_path = experiment_dir / "test_metrics.json"
    confusion_matrix_path = experiment_dir / "confusion_matrix.csv"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    num_seg_classes = int(checkpoint["num_seg_classes"])
    use_normals = bool(checkpoint.get("use_normals", training_cfg.get("use_normals", True)))
    normals_config = merge_normals_config(checkpoint.get("normals_config", training_cfg.get("normals")))
    model_name = checkpoint.get("model_name")
    if model_name is None:
        model_name = os.listdir(experiment_dir / "logs")[0].split(".")[0]
    model_name = validate_model_name(model_name, task="segmentation")
    feature_layout = checkpoint.get("feature_layout", get_model_spec(model_name).feature_layout)
    batch_size = int(coalesce(args.batch_size, training_cfg.get("batch_size", 16)))
    workers = int(coalesce(args.workers, training_cfg.get("workers", 4)))

    dataset = LaserLineSegmentationDataset(
        str(data_root),
        "test",
        int(checkpoint["num_point"]),
        use_normals,
        num_seg_classes,
        feature_layout=feature_layout,
        normals_config=normals_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )

    model = instantiate_model(model_name, num_classes=num_seg_classes, use_normals=use_normals).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_acc = []
    all_ious = []
    conf = np.zeros((num_seg_classes, num_seg_classes), dtype=np.int64)

    with torch.no_grad():
        for points, target in tqdm(loader, total=len(loader)):
            points = points.to(device, non_blocking=(device.type == "cuda")).transpose(2, 1)
            target = target.to(device, non_blocking=(device.type == "cuda"))

            pred, _ = model(points)
            pred_choice = pred.data.max(2)[1]

            total_acc.append(float(pred_choice.eq(target).float().mean().item()))

            pred_np = pred_choice.cpu().numpy()
            target_np = target.cpu().numpy()
            for batch_index in range(pred_np.shape[0]):
                all_ious.append(mean_iou(pred_np[batch_index], target_np[batch_index], num_seg_classes))
                for gt, pred_label in zip(target_np[batch_index].tolist(), pred_np[batch_index].tolist()):
                    conf[gt, pred_label] += 1

    class_names = [f"class_{index}" for index in range(num_seg_classes)]
    metric_payload = segmentation_metrics_from_confusion(conf, class_names)
    metric_payload.update(
        {
            "model_name": model_name,
            "upstream_commit": checkpoint.get("upstream_commit", UPSTREAM_COMMIT),
            "feature_layout": feature_layout,
            "checkpoint_path": str(checkpoint_path.resolve()),
            "resolved_config_path": checkpoint.get("resolved_config_path"),
        }
    )
    write_confusion_matrix_csv(confusion_matrix_path, conf, class_names)
    write_json(test_metrics_path, metric_payload)

    print(f"Runtime diagnostics: {torch_runtime_diagnostics()}")
    if device_warning:
        print(device_warning)
    print(f"Segmentation root: {data_root}")
    print(f"Model: {model_name}")
    print(f"Point accuracy: {np.mean(total_acc):.4f}")
    print(f"mIoU: {np.mean(all_ious):.4f}")
    print(f"Confusion matrix:\n{conf}")
    print(f"Saved test metrics to {test_metrics_path}")


if __name__ == "__main__":
    main(parse_args())
