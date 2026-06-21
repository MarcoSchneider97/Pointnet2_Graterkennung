"""Training script for laser line burr classification with PointNet models."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
import importlib
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.augmentation import merge_augmentation_config
from laserline.classification_split import split_samples_by_trace, write_split_manifest
from laserline.config import coalesce, deep_copy_config, load_config, resolve_split_root, save_config
from laserline.dataset import LaserLineDataset, discover_classification_samples_from_roots
from laserline.model_registry import (
    UPSTREAM_COMMIT,
    instantiate_model,
    resolve_amp_enabled,
    snapshot_model_artifacts,
    validate_model_name,
    validate_num_point,
)
from laserline.preprocessing import merge_normals_config
from laserline.reporting import append_history_row, write_json
from laserline.run_dirs import make_unique_run_dir

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR
sys.path.append(str(ROOT_DIR / "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laser line burr classification training")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="backward-compatible root containing train/test or the direct training split root",
    )
    parser.add_argument("--use_cpu", action="store_true", default=None, help="force CPU mode")
    parser.add_argument("--gpu", type=str, default=None, help="GPU id")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size in training")
    parser.add_argument("--model", type=str, default=None, help="model name in models/ directory")
    parser.add_argument("--epoch", type=int, default=None, help="number of epochs")
    parser.add_argument("--learning_rate", type=float, default=None, help="learning rate")
    parser.add_argument("--num_point", type=int, default=None, help="number of points per line")
    parser.add_argument("--optimizer", type=str, default=None, choices=["Adam", "SGD"], help="optimizer")
    parser.add_argument("--log_dir", type=str, default=None, help="experiment folder name")
    parser.add_argument("--decay_rate", type=float, default=None, help="weight decay")
    parser.add_argument("--disable_normals", action="store_true", default=None, help="disable normal features")
    parser.add_argument("--workers", type=int, default=None, help="dataloader workers")
    parser.add_argument("--label_smoothing", type=float, default=None, help="optional CE label smoothing")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    return parser.parse_args()


def inplace_relu(module):
    if module.__class__.__name__.find("ReLU") != -1:
        module.inplace = True


def configure_reproducibility(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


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
            diagnostics = torch_runtime_diagnostics()
            warning_message = (
                "CUDA was requested but is not available in the active Python runtime. "
                "Falling back to CPU.\n"
                f"Diagnostics: {diagnostics}\n"
                "If you want GPU training, start the script with the SenRob interpreter or let the script re-enter it automatically."
            )
            return torch.device("cpu"), warning_message
        return torch.device("cuda"), None

    raise ValueError(f"Unsupported runtime.device value: {requested_device}")


def evaluate(model, loader, device, num_class, *, use_amp: bool, criterion):
    model.eval()
    mean_correct = []
    mean_loss = []
    class_acc = np.zeros((num_class, 3), dtype=np.float64)
    use_autocast = use_amp and device.type == "cuda"

    with torch.no_grad():
        for points, target in loader:
            points = points.to(device, non_blocking=(device.type == "cuda")).transpose(2, 1)
            target = target.to(device, non_blocking=(device.type == "cuda"))

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_autocast):
                pred, trans_feat = model(points)
                loss = criterion(pred, target, trans_feat)
            mean_loss.append(float(loss.item()))
            pred_choice = pred.data.max(1)[1]

            for cat in np.unique(target.cpu()):
                cls_mask = target == cat
                classacc = pred_choice[cls_mask].eq(target[cls_mask].long().data).cpu().sum()
                class_acc[cat, 0] += classacc.item() / float(points[cls_mask].size()[0])
                class_acc[cat, 1] += 1

            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))

    class_acc[:, 2] = np.divide(class_acc[:, 0], class_acc[:, 1], out=np.zeros_like(class_acc[:, 0]), where=class_acc[:, 1] > 0)
    return float(np.mean(mean_loss)), float(np.mean(mean_correct)), float(np.mean(class_acc[:, 2]))


def class_weights_from_dataset(dataset: LaserLineDataset) -> torch.Tensor:
    counts = Counter(dataset.sample_labels)
    total = sum(counts.values())
    weights = np.zeros(dataset.get_num_classes(), dtype=np.float32)
    for cls_idx in range(dataset.get_num_classes()):
        cls_count = counts.get(cls_idx, 1)
        weights[cls_idx] = total / max(cls_count, 1)
    weights /= np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def label_smoothed_nll_loss(
    log_probs: torch.Tensor,
    target: torch.Tensor,
    *,
    weight: torch.Tensor | None,
    smoothing: float,
) -> torch.Tensor:
    per_sample_nll = F.nll_loss(log_probs, target, weight=weight, reduction="none")
    smooth_loss = -log_probs.mean(dim=1)
    if weight is not None:
        smooth_loss = smooth_loss * weight[target]
    return ((1.0 - smoothing) * per_sample_nll + smoothing * smooth_loss).mean()


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_config_roots(
    *,
    data_root: str | None,
    configured_root: str | Path | None,
    configured_roots: list[str] | None,
    split_name: str,
) -> list[Path]:
    if data_root is not None:
        root = resolve_split_root(
            data_root=data_root,
            explicit_root=None,
            config_root=data_root,
            split_name=split_name,
        )
        return [root]
    if configured_roots:
        return [Path(root) for root in configured_roots]
    if configured_root is None:
        raise ValueError(f"Missing classification.{split_name}_root or classification.{split_name}_roots in config.")
    return [Path(configured_root)]


def resolve_settings(args):
    config = load_config(args.config)
    classification_cfg = config.get("classification", {})
    training_cfg = classification_cfg.get("training", {})
    split_cfg = classification_cfg.get("split", {})
    loader_cfg = classification_cfg.get("loader", {})
    runtime_cfg = config.get("runtime", {})
    augmentation_cfg = training_cfg.get("augmentation")
    normals_cfg = training_cfg.get("normals")

    if split_cfg.get("strategy", "trace_grouped") != "trace_grouped":
        raise ValueError("Only 'trace_grouped' classification validation splits are supported.")

    train_roots = resolve_config_roots(
        data_root=args.data_root,
        configured_root=classification_cfg.get("train_root"),
        configured_roots=classification_cfg.get("train_roots"),
        split_name="train",
    )
    test_roots = resolve_config_roots(
        data_root=args.data_root,
        configured_root=classification_cfg.get("test_root"),
        configured_roots=classification_cfg.get("test_roots"),
        split_name="test",
    )
    exclude_roots = [Path(path) for path in loader_cfg.get("exclude_roots", [])]

    use_normals = training_cfg.get("use_normals", True) if args.disable_normals is None else not args.disable_normals
    requested_device = str(runtime_cfg.get("device", "cuda")).lower()
    use_cpu = requested_device == "cpu" if args.use_cpu is None else args.use_cpu
    gpu = str(coalesce(args.gpu, runtime_cfg.get("gpu", "0")))
    seed = int(coalesce(args.seed, training_cfg.get("seed"), split_cfg.get("seed"), 42))

    model_name = validate_model_name(
        str(coalesce(args.model, training_cfg.get("model", "pointnet2_cls_ssg"))),
        task="classification",
    )
    num_point = validate_num_point(
        model_name,
        int(coalesce(args.num_point, training_cfg.get("num_point", 1024))),
    )

    requested_amp = bool(training_cfg.get("amp", True))
    amp_enabled, amp_reason = resolve_amp_enabled(model_name, requested_amp)

    resolved = {
        "config": config,
        "config_path": str(Path(args.config).resolve()),
        "train_root": train_roots[0],
        "train_roots": train_roots,
        "test_root": test_roots[0],
        "test_roots": test_roots,
        "class_aliases": classification_cfg.get("class_aliases", {}),
        "class_names": classification_cfg.get("class_names"),
        "recursive": bool(loader_cfg.get("recursive", True)),
        "class_source": str(loader_cfg.get("class_source", "directory")),
        "exclude_roots": exclude_roots,
        "progress_every": int(loader_cfg.get("progress_every", 5000)),
        "trace_regex": str(split_cfg.get("trace_regex", r"Trace\d+")),
        "val_ratio": float(split_cfg.get("val_ratio", 0.2)),
        "seed": seed,
        "use_cpu": use_cpu,
        "gpu": gpu,
        "batch_size": int(coalesce(args.batch_size, training_cfg.get("batch_size", 32))),
        "model_name": model_name,
        "epoch": int(coalesce(args.epoch, training_cfg.get("epoch", 200))),
        "learning_rate": float(coalesce(args.learning_rate, training_cfg.get("learning_rate", 0.001))),
        "num_point": num_point,
        "optimizer": str(coalesce(args.optimizer, training_cfg.get("optimizer", "Adam"))),
        "log_dir": str(coalesce(args.log_dir, training_cfg.get("log_dir", "laserline_pointnet2"))),
        "decay_rate": float(coalesce(args.decay_rate, training_cfg.get("decay_rate", 1e-4))),
        "use_normals": use_normals,
        "workers": int(coalesce(args.workers, training_cfg.get("workers", 4))),
        "label_smoothing": float(coalesce(args.label_smoothing, training_cfg.get("label_smoothing", 0.0))),
        "amp": amp_enabled,
        "amp_requested": requested_amp,
        "amp_reason": amp_reason,
        "pin_memory": bool(training_cfg.get("pin_memory", True)),
        "persistent_workers": bool(training_cfg.get("persistent_workers", True)),
        "prefetch_factor": int(training_cfg.get("prefetch_factor", 4)),
        "allow_tf32": bool(training_cfg.get("allow_tf32", True)),
        "deterministic": bool(training_cfg.get("deterministic", False)),
        "early_stopping_enabled": bool(training_cfg.get("early_stopping", {}).get("enabled", True)),
        "early_stopping_patience": int(training_cfg.get("early_stopping", {}).get("patience", 20)),
        "early_stopping_min_delta": float(training_cfg.get("early_stopping", {}).get("min_delta", 0.001)),
        "requested_device": requested_device,
        "augmentation": merge_augmentation_config(augmentation_cfg),
        "normals": merge_normals_config(normals_cfg),
    }
    return resolved


def build_resolved_run_config(settings: dict[str, object]) -> dict[str, object]:
    config = deep_copy_config(settings["config"])
    config["classification"]["train_root"] = str(settings["train_root"])
    config["classification"]["test_root"] = str(settings["test_root"])
    config["classification"]["train_roots"] = [str(root) for root in settings["train_roots"]]
    config["classification"]["test_roots"] = [str(root) for root in settings["test_roots"]]
    config["classification"]["loader"]["recursive"] = settings["recursive"]
    config["classification"]["loader"]["class_source"] = settings["class_source"]
    config["classification"]["loader"]["exclude_roots"] = [str(root) for root in settings["exclude_roots"]]
    config["classification"]["loader"]["progress_every"] = settings["progress_every"]
    config["classification"]["split"]["strategy"] = "trace_grouped"
    config["classification"]["split"]["trace_regex"] = settings["trace_regex"]
    config["classification"]["split"]["val_ratio"] = settings["val_ratio"]
    config["classification"]["split"]["seed"] = settings["seed"]
    config["classification"]["training"]["model"] = settings["model_name"]
    config["classification"]["training"]["num_point"] = settings["num_point"]
    config["classification"]["training"]["batch_size"] = settings["batch_size"]
    config["classification"]["training"]["epoch"] = settings["epoch"]
    config["classification"]["training"]["learning_rate"] = settings["learning_rate"]
    config["classification"]["training"]["optimizer"] = settings["optimizer"]
    config["classification"]["training"]["decay_rate"] = settings["decay_rate"]
    config["classification"]["training"]["workers"] = settings["workers"]
    config["classification"]["training"]["use_normals"] = settings["use_normals"]
    config["classification"]["training"]["label_smoothing"] = settings["label_smoothing"]
    config["classification"]["training"]["log_dir"] = settings.get("actual_log_dir", settings["log_dir"])
    config["classification"]["training"]["seed"] = settings["seed"]
    config["classification"]["training"]["amp"] = settings["amp"]
    config["classification"]["training"]["pin_memory"] = settings["pin_memory"]
    config["classification"]["training"]["persistent_workers"] = settings["persistent_workers"]
    config["classification"]["training"]["prefetch_factor"] = settings["prefetch_factor"]
    config["classification"]["training"]["allow_tf32"] = settings["allow_tf32"]
    config["classification"]["training"]["deterministic"] = settings["deterministic"]
    config["classification"]["training"]["early_stopping"] = {
        "enabled": settings["early_stopping_enabled"],
        "patience": settings["early_stopping_patience"],
        "min_delta": settings["early_stopping_min_delta"],
    }
    config["classification"]["training"]["augmentation"] = settings["augmentation"]
    config["classification"]["training"]["normals"] = settings["normals"]
    config["runtime"]["device"] = "cpu" if settings["use_cpu"] else settings["requested_device"]
    config["runtime"]["gpu"] = settings["gpu"]
    return config


def main(args):
    settings = resolve_settings(args)
    configure_reproducibility(settings["seed"], settings["deterministic"])

    os.environ["CUDA_VISIBLE_DEVICES"] = settings["gpu"]
    device, device_warning = resolve_device(use_cpu=settings["use_cpu"], requested_device=settings["requested_device"])
    if device.type == "cuda" and settings["allow_tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    requested_exp_dir = Path("log") / "classification" / settings["log_dir"]
    exp_dir, used_unique_dir = make_unique_run_dir(requested_exp_dir)
    settings["actual_log_dir"] = exp_dir.relative_to(Path("log") / "classification").as_posix()
    checkpoints_dir = exp_dir / "checkpoints"
    logs_dir = exp_dir / "logs"
    history_path = exp_dir / "history.csv"
    best_metrics_path = exp_dir / "best_metrics.json"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    if history_path.exists():
        history_path.unlink()
    if best_metrics_path.exists():
        best_metrics_path.unlink()

    logger = logging.getLogger("LaserLineTrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(str(logs_dir / f"{settings['model_name']}.txt"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    def log(message):
        logger.info(message)

    discovered_samples = discover_classification_samples_from_roots(
        settings["train_roots"],
        class_aliases=settings["class_aliases"],
        recursive=settings["recursive"],
        trace_regex=settings["trace_regex"],
        class_source=settings["class_source"],
        class_names=settings["class_names"],
        exclude_roots=settings["exclude_roots"],
        progress_label="train discovery",
        progress_every=settings["progress_every"],
    )
    class_names = sorted({sample.canonical_class for sample in discovered_samples})
    train_samples, val_samples, split_manifest = split_samples_by_trace(
        discovered_samples,
        train_root=settings["train_root"],
        val_ratio=settings["val_ratio"],
        seed=settings["seed"],
    )

    train_dataset = LaserLineDataset(
        num_point=settings["num_point"],
        use_normals=settings["use_normals"],
        samples=train_samples,
        class_names=class_names,
        augmentation_config=settings["augmentation"],
        normals_config=settings["normals"],
    )
    val_dataset = LaserLineDataset(
        num_point=settings["num_point"],
        use_normals=settings["use_normals"],
        samples=val_samples,
        class_names=class_names,
        augmentation_config=None,
        normals_config=settings["normals"],
    )

    resolved_run_config = build_resolved_run_config(settings)
    save_config(resolved_run_config, exp_dir / "resolved_config.yaml")
    write_split_manifest(split_manifest, exp_dir / "train_val_split_manifest.json")

    num_class = train_dataset.get_num_classes()
    log(f"Resolved config: {resolved_run_config}")
    if used_unique_dir:
        log(f"Requested log_dir already existed. Using unique run directory: {settings['actual_log_dir']}")
    log(f"Using device: {device}")
    log(f"Runtime diagnostics: {torch_runtime_diagnostics()}")
    if device_warning:
        log(device_warning)
    log(f"Classes ({num_class}): {train_dataset.get_class_names()}")
    log(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    log(f"Train roots: {settings['train_roots']}")
    log(f"Holdout test roots: {settings['test_roots']}")
    log(f"AMP enabled: {settings['amp']} (requested: {settings['amp_requested']})")
    if settings["amp_reason"]:
        log(settings["amp_reason"])
    log(f"Augmentation: {settings['augmentation']}")
    log(f"Normals: {settings['normals']}")
    log(
        "Early stopping: "
        f"enabled={settings['early_stopping_enabled']} "
        f"patience={settings['early_stopping_patience']} "
        f"min_delta={settings['early_stopping_min_delta']}"
    )
    for class_name, summary in split_manifest["class_summary"].items():
        log(f"Split summary {class_name}: {summary}")

    loader_kwargs = {}
    if settings["workers"] > 0:
        loader_kwargs["persistent_workers"] = settings["persistent_workers"]
        loader_kwargs["prefetch_factor"] = settings["prefetch_factor"]

    train_loader = DataLoader(
        train_dataset,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["workers"],
        pin_memory=(device.type == "cuda" and settings["pin_memory"]),
        drop_last=False,
        worker_init_fn=seed_worker,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=settings["workers"],
        pin_memory=(device.type == "cuda" and settings["pin_memory"]),
        worker_init_fn=seed_worker,
        **loader_kwargs,
    )

    model_module = importlib.import_module(settings["model_name"])
    snapshot_model_artifacts(
        model_name=settings["model_name"],
        exp_dir=exp_dir,
        project_root=ROOT_DIR,
        extra_files=("train_laserline_classification.py",),
    )

    classifier = instantiate_model(
        settings["model_name"],
        num_classes=num_class,
        use_normals=settings["use_normals"],
    ).to(device)
    model_loss = model_module.get_loss().to(device)
    classifier.apply(inplace_relu)

    class_weights = class_weights_from_dataset(train_dataset).to(device)

    def criterion(pred, target, trans_feat):
        base_loss = model_loss(pred, target.long(), trans_feat)
        weighted_loss = label_smoothed_nll_loss(
            pred,
            target.long(),
            weight=class_weights,
            smoothing=settings["label_smoothing"],
        )
        return 0.5 * base_loss + 0.5 * weighted_loss

    if settings["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=settings["learning_rate"],
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=settings["decay_rate"],
        )
    else:
        optimizer = torch.optim.SGD(classifier.parameters(), lr=settings["learning_rate"], momentum=0.9)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)
    scaler = torch.amp.GradScaler("cuda", enabled=(settings["amp"] and device.type == "cuda"))
    best_instance_acc = float("-inf")
    best_class_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = checkpoints_dir / "best_model.pth"

    for epoch in range(settings["epoch"]):
        epoch_start = time.perf_counter()
        classifier.train()
        train_losses = []
        mean_correct = []

        for points, target in tqdm(train_loader, total=len(train_loader), smoothing=0.9):
            optimizer.zero_grad()
            points = points.to(device, non_blocking=(device.type == "cuda")).transpose(2, 1)
            target = target.to(device, non_blocking=(device.type == "cuda"))

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(settings["amp"] and device.type == "cuda"),
            ):
                pred, trans_feat = classifier(points)
                loss = criterion(pred, target, trans_feat)
            pred_choice = pred.data.max(1)[1]
            correct = pred_choice.eq(target.long().data).cpu().sum()
            train_losses.append(float(loss.item()))
            mean_correct.append(correct.item() / float(points.size()[0]))

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        train_instance_acc = float(np.mean(mean_correct)) if mean_correct else 0.0
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        val_loss, instance_acc, class_acc = evaluate(
            classifier,
            val_loader,
            device,
            num_class=num_class,
            use_amp=settings["amp"],
            criterion=criterion,
        )
        epoch_seconds = float(time.perf_counter() - epoch_start)

        log(f"Epoch {epoch + 1}/{settings['epoch']} Train Loss: {train_loss:.4f}, Train Instance Acc: {train_instance_acc:.4f}")
        log(f"Epoch {epoch + 1}/{settings['epoch']} Val Loss: {val_loss:.4f}, Val Instance Acc: {instance_acc:.4f}, Class Acc: {class_acc:.4f}")

        improvement_threshold = best_instance_acc + settings["early_stopping_min_delta"]
        improved = best_instance_acc == float("-inf") or instance_acc > improvement_threshold

        if improved:
            best_instance_acc = instance_acc
            best_class_acc = class_acc
            best_val_loss = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            state = {
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "instance_acc": instance_acc,
                "class_acc": class_acc,
                "model_state_dict": classifier.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "classes": train_dataset.get_class_names(),
                "use_normals": settings["use_normals"],
                "num_point": settings["num_point"],
                "model_name": settings["model_name"],
                "requested_log_dir": settings["log_dir"],
                "actual_log_dir": settings["actual_log_dir"],
                "amp_enabled": settings["amp"],
                "normals_config": settings["normals"],
                "upstream_commit": UPSTREAM_COMMIT,
                "config_path": settings["config_path"],
                "resolved_config_path": str((exp_dir / "resolved_config.yaml").resolve()),
                "split_manifest_path": str((exp_dir / "train_val_split_manifest.json").resolve()),
            }
            torch.save(state, str(checkpoint_path))
            log(f"Saved best model to {checkpoint_path}")
            write_json(
                best_metrics_path,
                {
                    "model_name": settings["model_name"],
                    "upstream_commit": UPSTREAM_COMMIT,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_instance_acc": best_instance_acc,
                    "best_val_class_acc": best_class_acc,
                    "amp_enabled": settings["amp"],
                    "checkpoint_path": str(checkpoint_path.resolve()),
                    "resolved_config_path": str((exp_dir / "resolved_config.yaml").resolve()),
                    "split_manifest_path": str((exp_dir / "train_val_split_manifest.json").resolve()),
                },
            )
        else:
            epochs_without_improvement += 1
            log(
                f"No val improvement for {epochs_without_improvement} epoch(s). "
                f"Best epoch so far: {best_epoch} with val instance acc {best_instance_acc:.4f}"
            )

        scheduler.step()
        append_history_row(
            history_path,
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_instance_acc": train_instance_acc,
                "val_loss": val_loss,
                "val_instance_acc": instance_acc,
                "val_class_acc": class_acc,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "epoch_seconds": epoch_seconds,
                "is_best": int(improved),
            },
        )

        if settings["early_stopping_enabled"] and epochs_without_improvement >= settings["early_stopping_patience"]:
            log(
                "Early stopping triggered "
                f"after epoch {epoch + 1}. "
                f"Best epoch: {best_epoch}, best val instance acc: {best_instance_acc:.4f}"
            )
            break

    log(
        f"Training complete. Best val instance acc: {best_instance_acc:.4f}, "
        f"best val class acc: {best_class_acc:.4f}, best epoch: {best_epoch}"
    )
    if best_epoch > 0 and not best_metrics_path.exists():
        write_json(
            best_metrics_path,
            {
                "model_name": settings["model_name"],
                "upstream_commit": UPSTREAM_COMMIT,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "best_val_instance_acc": best_instance_acc,
                "best_val_class_acc": best_class_acc,
                "amp_enabled": settings["amp"],
                "checkpoint_path": str(checkpoint_path.resolve()),
                "resolved_config_path": str((exp_dir / "resolved_config.yaml").resolve()),
                "split_manifest_path": str((exp_dir / "train_val_split_manifest.json").resolve()),
            },
        )


if __name__ == "__main__":
    main(parse_args())
