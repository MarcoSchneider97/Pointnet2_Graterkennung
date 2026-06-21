"""Preflight checks for classification training configs."""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

os.environ.setdefault("LASERLINE_RUNTIME_REEXEC", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODELS_DIR = REPO_ROOT / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.append(str(MODELS_DIR))

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Preflight classification training config")
    parser.add_argument("--config", required=True, help="classification YAML config")
    parser.add_argument("--models", default=None, help="comma-separated models to forward-check")
    parser.add_argument("--sample-checks", type=int, default=16, help="dataset samples to inspect")
    parser.add_argument("--batch-size", type=int, default=2, help="forward-check batch size")
    parser.add_argument("--progress-every", type=int, default=5000, help="print discovery progress every N scanned paths")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="run model checks on CPU")
    return parser.parse_args()


def _model_names(args: argparse.Namespace, config: dict) -> list[str]:
    from laserline.model_registry import validate_model_name

    if args.models:
        names = [name.strip() for name in args.models.split(",") if name.strip()]
    else:
        names = config["classification"].get("benchmark", {}).get(
            "models",
            [config["classification"]["training"].get("model", "pointnet2_cls_ssg")],
        )
    return [validate_model_name(name, task="classification") for name in names]


def main() -> None:
    args = parse_args()
    import torch

    from laserline.augmentation import merge_augmentation_config
    from laserline.classification_split import split_samples_by_trace
    from laserline.config import load_config
    from laserline.dataset import LaserLineDataset, discover_classification_samples_from_roots
    from laserline.model_registry import instantiate_model, validate_num_point
    from laserline.preprocessing import merge_normals_config

    config = load_config(args.config)
    classification_cfg = config["classification"]
    loader_cfg = classification_cfg.get("loader", {})
    split_cfg = classification_cfg.get("split", {})
    training_cfg = classification_cfg.get("training", {})
    roots = classification_cfg.get("train_roots") or [classification_cfg["train_root"]]
    exclude_roots = loader_cfg.get("exclude_roots", [])

    print(f"discovering samples from {roots}", flush=True)
    samples = discover_classification_samples_from_roots(
        roots,
        class_aliases=classification_cfg.get("class_aliases", {}),
        recursive=bool(loader_cfg.get("recursive", True)),
        trace_regex=str(split_cfg.get("trace_regex", r"Trace\d+")),
        class_source=str(loader_cfg.get("class_source", "directory")),
        class_names=classification_cfg.get("class_names"),
        exclude_roots=exclude_roots,
        progress_label="preflight discovery",
        progress_every=args.progress_every,
    )
    class_names = sorted({sample.canonical_class for sample in samples})
    train_samples, val_samples, manifest = split_samples_by_trace(
        samples,
        train_root=Path(roots[0]),
        val_ratio=float(split_cfg.get("val_ratio", 0.2)),
        seed=int(split_cfg.get("seed", training_cfg.get("seed", 42))),
    )
    model_names = _model_names(args, config)
    num_point = max(
        validate_num_point(name, int(training_cfg.get("num_point", 2048)))
        for name in model_names
    )
    use_normals = bool(training_cfg.get("use_normals", True))
    dataset = LaserLineDataset(
        num_point=num_point,
        use_normals=use_normals,
        samples=train_samples,
        class_names=class_names,
        augmentation_config=merge_augmentation_config(training_cfg.get("augmentation")),
        normals_config=merge_normals_config(training_cfg.get("normals")),
    )

    print(f"config={args.config}")
    print(f"roots={roots}")
    print(f"exclude_roots={exclude_roots}")
    print(f"samples={len(samples)} train={len(train_samples)} val={len(val_samples)} classes={class_names}")
    print(f"class_counts={dict(Counter(sample.canonical_class for sample in samples))}")
    for class_name, summary in manifest["class_summary"].items():
        print(f"split[{class_name}]={summary}")

    check_count = min(args.sample_checks, len(dataset))
    checked = []
    for index in range(check_count):
        features, label = dataset[index]
        xyz = features[:, :3]
        checked.append(
            {
                "index": index,
                "shape": tuple(features.shape),
                "label": int(label),
                "max_abs_y": float(np.max(np.abs(xyz[:, 1]))),
                "max_radius": float(np.max(np.linalg.norm(xyz, axis=1))),
                "normal_norm_min": float(np.min(np.linalg.norm(features[:, 3:6], axis=1))) if use_normals else None,
                "normal_norm_max": float(np.max(np.linalg.norm(features[:, 3:6], axis=1))) if use_normals else None,
            }
        )
    print(f"sample_checks={checked}")

    batch_size = min(args.batch_size, len(dataset))
    batch = np.stack([dataset[index][0] for index in range(batch_size)], axis=0)
    points = torch.from_numpy(batch).float().transpose(2, 1)
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")
    points = points.to(device)
    print(f"forward_device={device} batch_shape={tuple(points.shape)}")

    for model_name in model_names:
        model = instantiate_model(model_name, num_classes=len(class_names), use_normals=use_normals).to(device)
        model.eval()
        with torch.no_grad():
            logits, _ = model(points)
        print(f"forward[{model_name}] logits_shape={tuple(logits.shape)} finite={bool(torch.isfinite(logits).all())}")


if __name__ == "__main__":
    main()
