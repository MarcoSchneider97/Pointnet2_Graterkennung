"""Single-file inference for laser line classification."""

import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from laserline.geometry import estimate_normals_xz, normalize_xyz, resample_curve
from laserline.io import load_scan_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "models"))


def parse_args():
    parser = argparse.ArgumentParser("Predict one laser line file")
    parser.add_argument("--file", type=str, required=True, help="input line file (.csv/.txt/.npy/.xyz)")
    parser.add_argument("--log_dir", type=str, required=True, help="experiment under log/classification")
    parser.add_argument("--num_point", type=int, default=1024, help="resampled points")
    parser.add_argument("--disable_normals", action="store_true", default=False)
    parser.add_argument("--use_cpu", action="store_true", default=False)
    parser.add_argument("--gpu", type=str, default="0")
    return parser.parse_args()


def main(args):
    use_normals = not args.disable_normals
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")

    experiment_dir = Path("log") / "classification" / args.log_dir
    checkpoint_path = experiment_dir / "checkpoints" / "best_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classes = checkpoint.get("classes")

    model_name = os.listdir(experiment_dir / "logs")[0].split(".")[0]
    model_module = importlib.import_module(model_name)
    model = model_module.get_model(len(classes), normal_channel=use_normals).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    xyz = load_scan_file(Path(args.file))
    xyz = resample_curve(xyz, args.num_point)
    xyz = normalize_xyz(xyz)

    if use_normals:
        feat = np.concatenate([xyz, estimate_normals_xz(xyz)], axis=1)
    else:
        feat = xyz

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
