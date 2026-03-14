"""Evaluation script for per-point burr segmentation on laser lines."""

import argparse
import importlib
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.segmentation_dataset import LaserLineSegmentationDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laserline segmentation evaluation")
    parser.add_argument("--data_root", type=str, default="data/laserline_seg")
    parser.add_argument("--log_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--use_cpu", action="store_true", default=False)
    parser.add_argument("--gpu", type=str, default="0")
    return parser.parse_args()


def mean_iou(pred, target, num_class):
    ious = []
    for cls in range(num_class):
        inter = np.logical_and(pred == cls, target == cls).sum()
        union = np.logical_or(pred == cls, target == cls).sum()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")

    exp_dir = os.path.join("log", "laserline_segmentation", args.log_dir)
    checkpoint = torch.load(os.path.join(exp_dir, "checkpoints", "best_model.pth"), map_location=device)
    num_seg_classes = checkpoint["num_seg_classes"]
    use_normals = checkpoint.get("use_normals", True)

    dataset = LaserLineSegmentationDataset(args.data_root, "test", checkpoint["num_point"], use_normals, num_seg_classes)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model_name = os.listdir(os.path.join(exp_dir, "logs"))[0].split(".")[0]
    model_module = importlib.import_module(model_name)
    model = model_module.get_model(num_seg_classes, normal_channel=use_normals).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_acc, all_ious = [], []
    conf = np.zeros((num_seg_classes, num_seg_classes), dtype=np.int64)

    with torch.no_grad():
        for points, target in tqdm(loader, total=len(loader)):
            points = points.to(device).transpose(2, 1)
            target = target.to(device)

            pred, _ = model(points)
            pred_choice = pred.data.max(2)[1]

            total_acc.append(float(pred_choice.eq(target).float().mean().item()))

            p = pred_choice.cpu().numpy()
            t = target.cpu().numpy()
            for b in range(p.shape[0]):
                all_ious.append(mean_iou(p[b], t[b], num_seg_classes))
                for gt, pr in zip(t[b].tolist(), p[b].tolist()):
                    conf[gt, pr] += 1

    print(f"Point accuracy: {np.mean(total_acc):.4f}")
    print(f"mIoU: {np.mean(all_ious):.4f}")
    print(f"Confusion matrix:\n{conf}")


if __name__ == "__main__":
    main(parse_args())
