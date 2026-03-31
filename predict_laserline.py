"""Single-file inference for laser line classification."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from laserline.config import coalesce, load_config
from laserline.model_registry import instantiate_model, validate_model_name, validate_num_point
from laserline.preprocessing import build_classification_features, load_and_preprocess_laserline, merge_normals_config

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "models"))


def parse_args():
    parser = argparse.ArgumentParser("Predict one laser line file")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument("--file", type=str, required=True, help="input line file (.json/.csv/.txt/.npy/.xyz)")
    parser.add_argument("--log_dir", type=str, required=True, help="experiment under log/classification")
    parser.add_argument("--num_point", type=int, default=None, help="resampled points")
    parser.add_argument("--disable_normals", action="store_true", default=None, help="disable normal features")
    parser.add_argument("--use_cpu", action="store_true", default=None, help="force CPU mode")
    parser.add_argument("--gpu", type=str, default=None, help="GPU id")
    return parser.parse_args()


def main(args):
    config = load_config(args.config)
    training_cfg = config.get("classification", {}).get("training", {})
    runtime_cfg = config.get("runtime", {})

    requested_device = str(runtime_cfg.get("device", "cuda")).lower()
    use_cpu = requested_device == "cpu" if args.use_cpu is None else args.use_cpu
    gpu = str(coalesce(args.gpu, runtime_cfg.get("gpu", "0")))

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    if not use_cpu and requested_device == "cuda" and not torch.cuda.is_available():
        print(
            "Warning: CUDA was requested but is not available in the active Python runtime. "
            "Falling back to CPU.",
            file=sys.stderr,
        )
        print(
            f"Python: {sys.executable}\nTorch: {torch.__file__}\nTorch version: {torch.__version__}\nCUDA in torch: {torch.version.cuda}",
            file=sys.stderr,
        )
        device = torch.device("cpu")
    else:
        device = torch.device("cpu" if use_cpu or requested_device == "cpu" else "cuda")

    experiment_dir = Path("log") / "classification" / args.log_dir
    checkpoint_path = experiment_dir / "checkpoints" / "best_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    classes = checkpoint.get("classes")
    if not classes:
        raise ValueError(f"No class metadata found in checkpoint: {checkpoint_path}")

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
    model = instantiate_model(model_name, num_classes=len(classes), use_normals=use_normals).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    result = load_and_preprocess_laserline(
        Path(args.file),
        num_point=num_point,
        augmentation_config=None,
        normals_config=normals_config,
        apply_augmentation=False,
    )
    feat = build_classification_features(result, use_normals=use_normals)

    points = torch.from_numpy(feat.astype(np.float32)).unsqueeze(0).to(device).transpose(2, 1)
    with torch.no_grad():
        logits, _ = model(points)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    print(f"Prediction: {classes[pred_idx]} (idx={pred_idx})")
    print("Probabilities:")
    for idx, cls_name in enumerate(classes):
        print(f"  {cls_name}: {probs[idx]:.4f}")


if __name__ == "__main__":
    main(parse_args())
