"""Training script for laser line burr classification with PointNet++."""

import argparse
import importlib
import logging
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.dataset import LaserLineDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laser line burr classification training")
    parser.add_argument("--data_root", type=str, default="data/laserline_burr", help="dataset root folder")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="use CPU mode")
    parser.add_argument("--gpu", type=str, default="0", help="GPU id")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size in training")
    parser.add_argument("--model", default="pointnet2_cls_ssg", help="model name in models/ directory")
    parser.add_argument("--epoch", default=200, type=int, help="number of epochs")
    parser.add_argument("--learning_rate", default=0.001, type=float, help="learning rate")
    parser.add_argument("--num_point", type=int, default=1024, help="number of points per line")
    parser.add_argument("--optimizer", type=str, default="Adam", choices=["Adam", "SGD"], help="optimizer")
    parser.add_argument("--log_dir", type=str, default="laserline_pointnet2", help="experiment folder name")
    parser.add_argument("--decay_rate", type=float, default=1e-4, help="weight decay")
    parser.add_argument("--disable_normals", action="store_true", default=False, help="disable normal features")
    parser.add_argument("--workers", type=int, default=4, help="dataloader workers")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="optional CE label smoothing")
    return parser.parse_args()


def inplace_relu(m):
    if m.__class__.__name__.find("ReLU") != -1:
        m.inplace = True


def evaluate(model, loader, device, num_class):
    model.eval()
    mean_correct = []
    class_acc = np.zeros((num_class, 3), dtype=np.float64)

    with torch.no_grad():
        for points, target in loader:
            points = points.to(device).transpose(2, 1)
            target = target.to(device)

            pred, _ = model(points)
            pred_choice = pred.data.max(1)[1]

            for cat in np.unique(target.cpu()):
                cls_mask = target == cat
                classacc = pred_choice[cls_mask].eq(target[cls_mask].long().data).cpu().sum()
                class_acc[cat, 0] += classacc.item() / float(points[cls_mask].size()[0])
                class_acc[cat, 1] += 1

            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))

    class_acc[:, 2] = np.divide(class_acc[:, 0], class_acc[:, 1], out=np.zeros_like(class_acc[:, 0]), where=class_acc[:, 1] > 0)
    return float(np.mean(mean_correct)), float(np.mean(class_acc[:, 2]))


def class_weights_from_dataset(dataset):
    labels = [label for _, label in dataset.samples]
    counts = Counter(labels)
    total = sum(counts.values())
    weights = np.zeros(dataset.get_num_classes(), dtype=np.float32)
    for cls_idx in range(dataset.get_num_classes()):
        cls_count = counts.get(cls_idx, 1)
        weights[cls_idx] = total / max(cls_count, 1)
    weights /= np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def main(args):
    args.use_normals = not args.disable_normals
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")

    exp_dir = Path("log") / "classification" / args.log_dir
    checkpoints_dir = exp_dir / "checkpoints"
    logs_dir = exp_dir / "logs"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("LaserLineTrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(str(logs_dir / f"{args.model}.txt"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    def log(msg):
        logger.info(msg)

    train_dataset = LaserLineDataset(root=args.data_root, split="train", num_point=args.num_point, use_normals=args.use_normals)
    test_dataset = LaserLineDataset(root=args.data_root, split="test", num_point=args.num_point, use_normals=args.use_normals)

    if train_dataset.classes != test_dataset.classes:
        raise ValueError(f"Class mismatch between train/test: {train_dataset.classes} vs {test_dataset.classes}")

    num_class = train_dataset.get_num_classes()
    log(f"PARAMETERS: {args}")
    log(f"Using device: {device}")
    log(f"Classes ({num_class}): {train_dataset.get_class_names()}")
    log(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model_module = importlib.import_module(args.model)
    shutil.copy(f"./models/{args.model}.py", str(exp_dir))
    shutil.copy("models/pointnet2_utils.py", str(exp_dir))
    shutil.copy("./train_laserline_classification.py", str(exp_dir))

    classifier = model_module.get_model(num_class, normal_channel=args.use_normals).to(device)
    model_loss = model_module.get_loss().to(device)
    classifier.apply(inplace_relu)

    class_weights = class_weights_from_dataset(train_dataset).to(device)

    def criterion(pred, target, trans_feat):
        base_loss = model_loss(pred, target.long(), trans_feat)
        ce_loss = torch.nn.functional.cross_entropy(
            pred,
            target.long(),
            weight=class_weights,
            label_smoothing=args.label_smoothing,
        )
        return 0.5 * base_loss + 0.5 * ce_loss

    if args.optimizer == "Adam":
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=args.decay_rate,
        )
    else:
        optimizer = torch.optim.SGD(classifier.parameters(), lr=0.01, momentum=0.9)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)
    best_instance_acc = 0.0
    best_class_acc = 0.0
    checkpoint_path = checkpoints_dir / "best_model.pth"

    for epoch in range(args.epoch):
        classifier.train()
        mean_correct = []

        for points, target in tqdm(train_loader, total=len(train_loader), smoothing=0.9):
            optimizer.zero_grad()
            points = points.to(device).transpose(2, 1)
            target = target.to(device)

            pred, trans_feat = classifier(points)
            loss = criterion(pred, target, trans_feat)
            pred_choice = pred.data.max(1)[1]
            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))

            loss.backward()
            optimizer.step()

        train_instance_acc = float(np.mean(mean_correct)) if mean_correct else 0.0
        instance_acc, class_acc = evaluate(classifier, test_loader, device, num_class=num_class)

        log(f"Epoch {epoch + 1}/{args.epoch} Train Instance Acc: {train_instance_acc:.4f}")
        log(f"Epoch {epoch + 1}/{args.epoch} Test Instance Acc: {instance_acc:.4f}, Class Acc: {class_acc:.4f}")

        if instance_acc >= best_instance_acc:
            best_instance_acc = instance_acc
            best_class_acc = max(best_class_acc, class_acc)
            state = {
                "epoch": epoch + 1,
                "instance_acc": instance_acc,
                "class_acc": class_acc,
                "model_state_dict": classifier.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "classes": train_dataset.get_class_names(),
                "use_normals": args.use_normals,
                "num_point": args.num_point,
            }
            torch.save(state, str(checkpoint_path))
            log(f"Saved best model to {checkpoint_path}")

        scheduler.step()

    log(f"Training complete. Best instance acc: {best_instance_acc:.4f}, best class acc: {best_class_acc:.4f}")


if __name__ == "__main__":
    main(parse_args())
