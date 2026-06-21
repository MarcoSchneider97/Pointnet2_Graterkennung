"""Evaluation script for laser line burr classification with PointNet models."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.config import coalesce, load_config, resolve_split_root
from laserline.dataset import LaserLineDataset, discover_classification_samples_from_roots
from laserline.model_registry import UPSTREAM_COMMIT, instantiate_model, validate_model_name, validate_num_point
from laserline.preprocessing import merge_normals_config
from laserline.reporting import classification_metrics_from_confusion, write_confusion_matrix_csv, write_json

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR
sys.path.append(str(ROOT_DIR / "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laser line burr classification testing")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="backward-compatible root containing train/test or the direct test split root",
    )
    parser.add_argument("--use_cpu", action="store_true", default=None, help="force CPU mode")
    parser.add_argument("--gpu", type=str, default=None, help="GPU id")
    parser.add_argument("--batch_size", type=int, default=None, help="batch size")
    parser.add_argument("--num_point", type=int, default=None, help="number of points per line")
    parser.add_argument("--log_dir", type=str, required=True, help="experiment root name under log/classification")
    parser.add_argument("--disable_normals", action="store_true", default=None, help="disable normal features")
    parser.add_argument("--num_votes", type=int, default=3, help="aggregate scores with voting")
    parser.add_argument("--workers", type=int, default=None, help="dataloader workers")
    return parser.parse_args()


def evaluate(model, loader, device, num_class, vote_num=1):
    mean_correct = []
    class_acc = np.zeros((num_class, 3), dtype=np.float64)
    conf = np.zeros((num_class, num_class), dtype=np.int64)
    model.eval()

    with torch.no_grad():
        for points, target in tqdm(loader, total=len(loader)):
            points = points.to(device).transpose(2, 1)
            target = target.to(device)
            vote_pool = torch.zeros(target.size()[0], num_class, device=device)

            for _ in range(vote_num):
                pred, _ = model(points)
                vote_pool += pred
            pred = vote_pool / vote_num
            pred_choice = pred.data.max(1)[1]

            for cat in np.unique(target.cpu()):
                cls_mask = target == cat
                classacc = pred_choice[cls_mask].eq(target[cls_mask].long().data).cpu().sum()
                class_acc[cat, 0] += classacc.item() / float(points[cls_mask].size()[0])
                class_acc[cat, 1] += 1

            for target_idx, pred_idx in zip(target.cpu().numpy().tolist(), pred_choice.cpu().numpy().tolist()):
                conf[target_idx, pred_idx] += 1

            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))

    class_acc[:, 2] = np.divide(class_acc[:, 0], class_acc[:, 1], out=np.zeros_like(class_acc[:, 0]), where=class_acc[:, 1] > 0)
    return float(np.mean(mean_correct)), float(np.mean(class_acc[:, 2])), conf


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


def main(args):
    config = load_config(args.config)
    classification_cfg = config.get("classification", {})
    training_cfg = classification_cfg.get("training", {})
    loader_cfg = classification_cfg.get("loader", {})
    split_cfg = classification_cfg.get("split", {})
    runtime_cfg = config.get("runtime", {})

    test_roots = resolve_config_roots(
        data_root=args.data_root,
        configured_root=classification_cfg.get("test_root"),
        configured_roots=classification_cfg.get("test_roots"),
        split_name="test",
    )
    requested_device = str(runtime_cfg.get("device", "cuda")).lower()
    use_cpu = requested_device == "cpu" if args.use_cpu is None else args.use_cpu
    gpu = str(coalesce(args.gpu, runtime_cfg.get("gpu", "0")))

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    device, device_warning = resolve_device(use_cpu=use_cpu, requested_device=requested_device)

    experiment_dir = Path("log") / "classification" / args.log_dir
    checkpoint_path = experiment_dir / "checkpoints" / "best_model.pth"
    test_metrics_path = experiment_dir / "test_metrics.json"
    confusion_matrix_path = experiment_dir / "confusion_matrix.csv"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    classes = checkpoint.get("classes")
    model_name = checkpoint.get("model_name")
    if model_name is None:
        model_name = os.listdir(experiment_dir / "logs")[0].split(".")[0]
    model_name = validate_model_name(model_name, task="classification")
    use_normals = checkpoint.get("use_normals", training_cfg.get("use_normals", True))
    if args.disable_normals is not None:
        use_normals = not args.disable_normals
    normals_config = merge_normals_config(checkpoint.get("normals_config", training_cfg.get("normals")))
    num_point = validate_num_point(
        model_name,
        int(coalesce(args.num_point, checkpoint.get("num_point"), training_cfg.get("num_point", 1024))),
    )
    batch_size = int(coalesce(args.batch_size, training_cfg.get("batch_size", 32)))
    workers = int(coalesce(args.workers, training_cfg.get("workers", 4)))

    logger = logging.getLogger("LaserLineEval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(str(experiment_dir / "logs" / f"{model_name}_eval.txt")))
    logger.addHandler(logging.StreamHandler(sys.stdout))

    def log(message):
        logger.info(message)

    test_samples = discover_classification_samples_from_roots(
        test_roots,
        class_aliases=classification_cfg.get("class_aliases", {}),
        recursive=bool(loader_cfg.get("recursive", True)),
        trace_regex=str(split_cfg.get("trace_regex", r"Trace\d+")),
        class_source=str(loader_cfg.get("class_source", "directory")),
        class_names=classification_cfg.get("class_names"),
        exclude_roots=loader_cfg.get("exclude_roots", []),
        progress_label="test discovery",
        progress_every=int(loader_cfg.get("progress_every", 5000)),
    )
    test_dataset = LaserLineDataset(
        num_point=num_point,
        use_normals=use_normals,
        samples=test_samples,
        class_names=classes,
        normals_config=normals_config,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )
    num_class = test_dataset.get_num_classes()

    classifier = instantiate_model(
        model_name,
        num_classes=num_class,
        use_normals=use_normals,
    ).to(device)
    classifier.load_state_dict(checkpoint["model_state_dict"])

    instance_acc, class_acc, conf = evaluate(classifier, test_loader, device, num_class, vote_num=args.num_votes)
    metric_payload = classification_metrics_from_confusion(conf, test_dataset.get_class_names())
    metric_payload.update(
        {
            "model_name": model_name,
            "upstream_commit": checkpoint.get("upstream_commit", UPSTREAM_COMMIT),
            "class_accuracy": class_acc,
            "checkpoint_path": str(checkpoint_path.resolve()),
            "resolved_config_path": checkpoint.get("resolved_config_path"),
            "vote_num": args.num_votes,
        }
    )
    write_confusion_matrix_csv(confusion_matrix_path, conf, test_dataset.get_class_names())
    write_json(test_metrics_path, metric_payload)
    log(f"Runtime diagnostics: {torch_runtime_diagnostics()}")
    if device_warning:
        log(device_warning)
    log(f"Test roots: {test_roots}")
    log(f"Classes: {test_dataset.get_class_names()}")
    log(f"Test instance accuracy: {instance_acc:.4f}")
    log(f"Test class accuracy: {class_acc:.4f}")
    log(f"Confusion matrix:\n{conf}")
    log(f"Saved test metrics to {test_metrics_path}")


if __name__ == "__main__":
    main(parse_args())
