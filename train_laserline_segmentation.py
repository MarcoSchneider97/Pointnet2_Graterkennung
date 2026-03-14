"""Training script for per-point burr segmentation on laser lines."""

import argparse
import importlib
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.segmentation_dataset import LaserLineSegmentationDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laserline segmentation training")
    parser.add_argument("--data_root", type=str, default="data/laserline_seg")
    parser.add_argument("--model", type=str, default="laserline_sem_seg")
    parser.add_argument("--log_dir", type=str, default="laserline_semseg")
    parser.add_argument("--num_point", type=int, default=1024)
    parser.add_argument("--num_seg_classes", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--decay_rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--disable_normals", action="store_true", default=False)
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


def evaluate(model, loader, device, num_class, criterion, class_weights):
    model.eval()
    total_loss, total_acc = [], []
    all_ious = []

    with torch.no_grad():
        for points, target in loader:
            points = points.to(device).transpose(2, 1)
            target = target.to(device)

            pred, _ = model(points)
            loss = criterion(pred.contiguous().view(-1, num_class), target.view(-1), None, weight=class_weights)
            total_loss.append(float(loss.item()))

            pred_choice = pred.data.max(2)[1]
            total_acc.append(float(pred_choice.eq(target).float().mean().item()))

            for b in range(pred_choice.shape[0]):
                all_ious.append(mean_iou(pred_choice[b].cpu().numpy(), target[b].cpu().numpy(), num_class))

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


def main(args):
    use_normals = not args.disable_normals
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")

    exp_dir = Path("log") / "laserline_segmentation" / args.log_dir
    ckpt_dir = exp_dir / "checkpoints"
    logs_dir = exp_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("LaserlineSegTrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(str(logs_dir / f"{args.model}.txt")))
    logger.addHandler(logging.StreamHandler(sys.stdout))

    train_ds = LaserLineSegmentationDataset(args.data_root, "train", args.num_point, use_normals, args.num_seg_classes)
    test_ds = LaserLineSegmentationDataset(args.data_root, "test", args.num_point, use_normals, args.num_seg_classes)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model_module = importlib.import_module(args.model)
    shutil.copy(f"models/{args.model}.py", str(exp_dir))
    shutil.copy("train_laserline_segmentation.py", str(exp_dir))

    model = model_module.get_model(args.num_seg_classes, normal_channel=use_normals).to(device)
    criterion = model_module.get_loss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.decay_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)

    class_weights = compute_class_weights(train_ds, args.num_seg_classes).to(device)

    best_iou = 0.0
    for epoch in range(args.epoch):
        model.train()
        train_losses = []
        train_acc = []

        for points, target in tqdm(train_loader, total=len(train_loader), smoothing=0.9):
            points = points.to(device).transpose(2, 1)
            target = target.to(device)

            optimizer.zero_grad()
            pred, _ = model(points)
            loss = criterion(pred.contiguous().view(-1, args.num_seg_classes), target.view(-1), None, weight=class_weights)
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))
            pred_choice = pred.data.max(2)[1]
            train_acc.append(float(pred_choice.eq(target).float().mean().item()))

        val_loss, val_acc, val_iou = evaluate(model, test_loader, device, args.num_seg_classes, criterion, class_weights)
        logger.info(
            f"Epoch {epoch + 1}/{args.epoch} train_loss={np.mean(train_losses):.4f} "
            f"train_acc={np.mean(train_acc):.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mIoU={val_iou:.4f}"
        )

        if val_iou >= best_iou:
            best_iou = val_iou
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_mIoU": best_iou,
                    "num_point": args.num_point,
                    "num_seg_classes": args.num_seg_classes,
                    "use_normals": use_normals,
                },
                str(ckpt_dir / "best_model.pth"),
            )
            logger.info(f"Saved best model with mIoU={best_iou:.4f}")

        scheduler.step()


if __name__ == "__main__":
    main(parse_args())
