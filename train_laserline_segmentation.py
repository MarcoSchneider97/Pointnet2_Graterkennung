"""Training script for per-point burr segmentation on laser lines."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
import importlib
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.config import coalesce, deep_copy_config, load_config, save_config
from laserline.model_registry import (
    UPSTREAM_COMMIT,
    get_model_spec,
    instantiate_model,
    snapshot_model_artifacts,
    validate_model_name,
    validate_num_point,
)
from laserline.preprocessing import LEGACY_SEGMENTATION_FEATURE_LAYOUT, merge_normals_config
from laserline.reporting import append_history_row, write_json
from laserline.run_dirs import make_unique_run_dir
from laserline.segmentation_dataset import LaserLineSegmentationDataset

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR
sys.path.append(str(ROOT_DIR / "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laserline segmentation training")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument("--data_root", type=str, default=None, help="root containing train/test segmentation splits")
    parser.add_argument("--model", type=str, default=None, help="model name in models/ directory")
    parser.add_argument("--log_dir", type=str, default=None, help="experiment folder name")
    parser.add_argument("--num_point", type=int, default=None, help="number of points per line")
    parser.add_argument("--num_seg_classes", type=int, default=None, help="number of segmentation classes")
    parser.add_argument("--epoch", type=int, default=None, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=None, help="learning rate")
    parser.add_argument("--decay_rate", type=float, default=None, help="weight decay")
    parser.add_argument("--workers", type=int, default=None, help="dataloader workers")
    parser.add_argument("--disable_normals", action="store_true", default=None, help="disable normal features")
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


def evaluate(model, loader, device, num_class, criterion, class_weights):
    model.eval()
    total_loss = []
    total_acc = []
    all_ious = []

    with torch.no_grad():
        for points, target in loader:
            points = points.to(device, non_blocking=(device.type == "cuda")).transpose(2, 1)
            target = target.to(device, non_blocking=(device.type == "cuda"))

            pred, trans_feat = model(points)
            loss = criterion(
                pred.contiguous().view(-1, num_class),
                target.view(-1),
                trans_feat,
                weight=class_weights,
            )
            total_loss.append(float(loss.item()))

            pred_choice = pred.data.max(2)[1]
            total_acc.append(float(pred_choice.eq(target).float().mean().item()))

            for batch_index in range(pred_choice.shape[0]):
                all_ious.append(
                    mean_iou(
                        pred_choice[batch_index].cpu().numpy(),
                        target[batch_index].cpu().numpy(),
                        num_class,
                    )
                )

    return float(np.mean(total_loss)), float(np.mean(total_acc)), float(np.mean(all_ious))


def compute_class_weights(dataset, num_class):
    counts = np.zeros(num_class, dtype=np.float64)
    for file_path in dataset.files:
        _, labels = dataset._load_xyz_label(file_path)
        for cls in range(num_class):
            counts[cls] += np.sum(labels == cls)
    counts[counts == 0] = 1
    weights = counts.sum() / counts
    weights = weights / np.mean(weights)
    return torch.tensor(weights.astype(np.float32))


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
            warning_message = (
                "CUDA was requested but is not available in the active Python runtime. "
                "Falling back to CPU.\n"
                f"Diagnostics: {torch_runtime_diagnostics()}"
            )
            return torch.device("cpu"), warning_message
        return torch.device("cuda"), None
    raise ValueError(f"Unsupported runtime.device value: {requested_device}")


def resolve_settings(args):
    config = load_config(args.config)
    segmentation_cfg = config.get("segmentation", {})
    training_cfg = segmentation_cfg.get("training", {})
    runtime_cfg = config.get("runtime", {})
    normals_cfg = training_cfg.get("normals")

    requested_use_normals = training_cfg.get("use_normals", True) if args.disable_normals is None else not args.disable_normals
    requested_device = str(runtime_cfg.get("device", "cuda")).lower()
    use_cpu = requested_device == "cpu" if args.use_cpu is None else args.use_cpu

    model_name = validate_model_name(
        str(coalesce(args.model, training_cfg.get("model", "pointnet2_sem_seg"))),
        task="segmentation",
    )
    model_spec = get_model_spec(model_name)
    num_point = validate_num_point(
        model_name,
        int(coalesce(args.num_point, training_cfg.get("num_point", 1024))),
    )
    requested_feature_layout = str(coalesce(segmentation_cfg.get("feature_layout"), model_spec.feature_layout))
    configured_feature_layout = model_spec.feature_layout
    effective_use_normals = requested_use_normals if model_spec.feature_layout == LEGACY_SEGMENTATION_FEATURE_LAYOUT else False

    return {
        "config": config,
        "config_path": str(Path(args.config).resolve()),
        "data_root": Path(coalesce(args.data_root, segmentation_cfg.get("data_root", "data/laserline_seg"))),
        "model_name": model_name,
        "feature_layout": configured_feature_layout,
        "requested_feature_layout": requested_feature_layout,
        "force_zero_y": bool(segmentation_cfg.get("force_zero_y", True)),
        "log_dir": str(coalesce(args.log_dir, training_cfg.get("log_dir", "laserline_pointnet2_sem_seg"))),
        "num_point": num_point,
        "num_seg_classes": int(coalesce(args.num_seg_classes, training_cfg.get("num_seg_classes", 2))),
        "epoch": int(coalesce(args.epoch, training_cfg.get("epoch", 200))),
        "batch_size": int(coalesce(args.batch_size, training_cfg.get("batch_size", 16))),
        "learning_rate": float(coalesce(args.learning_rate, training_cfg.get("learning_rate", 0.001))),
        "decay_rate": float(coalesce(args.decay_rate, training_cfg.get("decay_rate", 1e-4))),
        "workers": int(coalesce(args.workers, training_cfg.get("workers", 4))),
        "use_normals": effective_use_normals,
        "requested_use_normals": requested_use_normals,
        "normals": merge_normals_config(normals_cfg),
        "use_cpu": use_cpu,
        "requested_device": requested_device,
        "gpu": str(coalesce(args.gpu, runtime_cfg.get("gpu", "0"))),
    }


def build_resolved_run_config(settings: dict[str, object]) -> dict[str, object]:
    config = deep_copy_config(settings["config"])
    config.setdefault("segmentation", {})
    config["segmentation"]["data_root"] = str(settings["data_root"])
    config["segmentation"]["feature_layout"] = settings["feature_layout"]
    config["segmentation"]["force_zero_y"] = settings["force_zero_y"]
    config["segmentation"].setdefault("training", {})
    config["segmentation"]["training"]["model"] = settings["model_name"]
    config["segmentation"]["training"]["log_dir"] = settings.get("actual_log_dir", settings["log_dir"])
    config["segmentation"]["training"]["num_point"] = settings["num_point"]
    config["segmentation"]["training"]["num_seg_classes"] = settings["num_seg_classes"]
    config["segmentation"]["training"]["epoch"] = settings["epoch"]
    config["segmentation"]["training"]["batch_size"] = settings["batch_size"]
    config["segmentation"]["training"]["learning_rate"] = settings["learning_rate"]
    config["segmentation"]["training"]["decay_rate"] = settings["decay_rate"]
    config["segmentation"]["training"]["workers"] = settings["workers"]
    config["segmentation"]["training"]["use_normals"] = settings["requested_use_normals"]
    config["segmentation"]["training"]["normals"] = settings["normals"]
    config.setdefault("runtime", {})
    config["runtime"]["device"] = "cpu" if settings["use_cpu"] else settings["requested_device"]
    config["runtime"]["gpu"] = settings["gpu"]
    return config


def main(args):
    settings = resolve_settings(args)

    os.environ["CUDA_VISIBLE_DEVICES"] = settings["gpu"]
    device, device_warning = resolve_device(use_cpu=settings["use_cpu"], requested_device=settings["requested_device"])

    requested_exp_dir = Path("log") / "laserline_segmentation" / settings["log_dir"]
    exp_dir, used_unique_dir = make_unique_run_dir(requested_exp_dir)
    settings["actual_log_dir"] = exp_dir.relative_to(Path("log") / "laserline_segmentation").as_posix()
    ckpt_dir = exp_dir / "checkpoints"
    logs_dir = exp_dir / "logs"
    history_path = exp_dir / "history.csv"
    best_metrics_path = exp_dir / "best_metrics.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    if history_path.exists():
        history_path.unlink()
    if best_metrics_path.exists():
        best_metrics_path.unlink()

    logger = logging.getLogger("LaserlineSegTrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    file_handler = logging.FileHandler(str(logs_dir / f"{settings['model_name']}.txt"))
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    resolved_run_config = build_resolved_run_config(settings)
    save_config(resolved_run_config, exp_dir / "resolved_config.yaml")

    train_ds = LaserLineSegmentationDataset(
        str(settings["data_root"]),
        "train",
        settings["num_point"],
        settings["use_normals"],
        settings["num_seg_classes"],
        feature_layout=settings["feature_layout"],
        normals_config=settings["normals"],
    )
    test_ds = LaserLineSegmentationDataset(
        str(settings["data_root"]),
        "test",
        settings["num_point"],
        settings["use_normals"],
        settings["num_seg_classes"],
        feature_layout=settings["feature_layout"],
        normals_config=settings["normals"],
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["workers"],
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["workers"],
        pin_memory=(device.type == "cuda"),
    )

    logger.info(f"Resolved config: {resolved_run_config}")
    if used_unique_dir:
        logger.info(f"Requested log_dir already existed. Using unique run directory: {settings['actual_log_dir']}")
    logger.info(f"Using device: {device}")
    logger.info(f"Runtime diagnostics: {torch_runtime_diagnostics()}")
    if device_warning:
        logger.info(device_warning)
    logger.info(f"Train samples: {len(train_ds)}, Test samples: {len(test_ds)}")
    logger.info(f"Segmentation root: {settings['data_root']}")
    logger.info(f"Feature layout: {settings['feature_layout']}")
    logger.info(f"Normals: {settings['normals']}")
    if settings["requested_feature_layout"] != settings["feature_layout"]:
        logger.info(
            "Overriding requested feature layout "
            f"{settings['requested_feature_layout']} -> {settings['feature_layout']} "
            f"to match model {settings['model_name']}"
        )

    model_module = importlib.import_module(settings["model_name"])
    snapshot_model_artifacts(
        model_name=settings["model_name"],
        exp_dir=exp_dir,
        project_root=ROOT_DIR,
        extra_files=("train_laserline_segmentation.py",),
    )

    model = instantiate_model(
        settings["model_name"],
        num_classes=settings["num_seg_classes"],
        use_normals=settings["use_normals"],
    ).to(device)
    criterion = model_module.get_loss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["decay_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)

    class_weights = compute_class_weights(train_ds, settings["num_seg_classes"]).to(device)

    best_iou = 0.0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    checkpoint_path = ckpt_dir / "best_model.pth"
    for epoch in range(settings["epoch"]):
        epoch_start = time.perf_counter()
        model.train()
        train_losses = []
        train_acc = []

        for points, target in tqdm(train_loader, total=len(train_loader), smoothing=0.9):
            points = points.to(device, non_blocking=(device.type == "cuda")).transpose(2, 1)
            target = target.to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad()
            pred, trans_feat = model(points)
            loss = criterion(
                pred.contiguous().view(-1, settings["num_seg_classes"]),
                target.view(-1),
                trans_feat,
                weight=class_weights,
            )
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))
            pred_choice = pred.data.max(2)[1]
            train_acc.append(float(pred_choice.eq(target).float().mean().item()))

        val_loss, val_acc, val_iou = evaluate(
            model,
            test_loader,
            device,
            settings["num_seg_classes"],
            criterion,
            class_weights,
        )
        logger.info(
            f"Epoch {epoch + 1}/{settings['epoch']} train_loss={np.mean(train_losses):.4f} "
            f"train_acc={np.mean(train_acc):.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mIoU={val_iou:.4f}"
        )

        improved = val_iou >= best_iou
        epoch_seconds = float(time.perf_counter() - epoch_start)
        if improved:
            best_iou = val_iou
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_mIoU": best_iou,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "num_point": settings["num_point"],
                    "num_seg_classes": settings["num_seg_classes"],
                    "use_normals": settings["use_normals"],
                    "model_name": settings["model_name"],
                    "feature_layout": settings["feature_layout"],
                    "requested_log_dir": settings["log_dir"],
                    "actual_log_dir": settings["actual_log_dir"],
                    "normals_config": settings["normals"],
                    "upstream_commit": UPSTREAM_COMMIT,
                    "config_path": settings["config_path"],
                    "resolved_config_path": str((exp_dir / "resolved_config.yaml").resolve()),
                },
                str(checkpoint_path),
            )
            logger.info(f"Saved best model with mIoU={best_iou:.4f}")
            write_json(
                best_metrics_path,
                {
                    "model_name": settings["model_name"],
                    "upstream_commit": UPSTREAM_COMMIT,
                    "feature_layout": settings["feature_layout"],
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "best_val_mIoU": best_iou,
                    "checkpoint_path": str(checkpoint_path.resolve()),
                    "resolved_config_path": str((exp_dir / "resolved_config.yaml").resolve()),
                },
            )

        scheduler.step()
        append_history_row(
            history_path,
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(train_losses)) if train_losses else 0.0,
                "train_acc": float(np.mean(train_acc)) if train_acc else 0.0,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_mIoU": val_iou,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": epoch_seconds,
                "is_best": int(improved),
            },
        )

    if best_epoch > 0 and not best_metrics_path.exists():
        write_json(
            best_metrics_path,
            {
                "model_name": settings["model_name"],
                "upstream_commit": UPSTREAM_COMMIT,
                "feature_layout": settings["feature_layout"],
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "best_val_mIoU": best_iou,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "resolved_config_path": str((exp_dir / "resolved_config.yaml").resolve()),
            },
        )


if __name__ == "__main__":
    main(parse_args())
