"""Evaluation script for laser line burr classification with PointNet++."""

import argparse
import importlib
import logging
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from laserline.dataset import LaserLineDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, "models"))


def parse_args():
    parser = argparse.ArgumentParser("Laser line burr classification testing")
    parser.add_argument("--data_root", type=str, default="data/laserline_burr", help="dataset root folder")
    parser.add_argument("--use_cpu", action="store_true", default=False, help="use CPU mode")
    parser.add_argument("--gpu", type=str, default="0", help="GPU id")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--num_point", type=int, default=1024, help="number of points per line")
    parser.add_argument("--log_dir", type=str, required=True, help="experiment root name under log/classification")
    parser.add_argument("--disable_normals", action="store_true", default=False, help="disable normal features")
    parser.add_argument("--num_votes", type=int, default=3, help="aggregate scores with voting")
    parser.add_argument("--workers", type=int, default=4, help="dataloader workers")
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

            for t, p in zip(target.cpu().numpy().tolist(), pred_choice.cpu().numpy().tolist()):
                conf[t, p] += 1

            correct = pred_choice.eq(target.long().data).cpu().sum()
            mean_correct.append(correct.item() / float(points.size()[0]))

    class_acc[:, 2] = np.divide(class_acc[:, 0], class_acc[:, 1], out=np.zeros_like(class_acc[:, 0]), where=class_acc[:, 1] > 0)
    return float(np.mean(mean_correct)), float(np.mean(class_acc[:, 2])), conf


def main(args):
    args.use_normals = not args.disable_normals
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda")

    experiment_dir = os.path.join("log", "classification", args.log_dir)
    logger = logging.getLogger("LaserLineEval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler(sys.stdout))

    def log(msg):
        logger.info(msg)

    test_dataset = LaserLineDataset(root=args.data_root, split="test", num_point=args.num_point, use_normals=args.use_normals)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    num_class = test_dataset.get_num_classes()

    model_name = os.listdir(os.path.join(experiment_dir, "logs"))[0].split(".")[0]
    model_module = importlib.import_module(model_name)
    classifier = model_module.get_model(num_class, normal_channel=args.use_normals).to(device)

    checkpoint_path = os.path.join(experiment_dir, "checkpoints", "best_model.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    classifier.load_state_dict(checkpoint["model_state_dict"])

    instance_acc, class_acc, conf = evaluate(classifier, test_loader, device, num_class, vote_num=args.num_votes)
    log(f"Test instance accuracy: {instance_acc:.4f}")
    log(f"Test class accuracy: {class_acc:.4f}")
    log(f"Classes: {test_dataset.get_class_names()}")
    log(f"Confusion matrix:\n{conf}")


if __name__ == "__main__":
    main(parse_args())
