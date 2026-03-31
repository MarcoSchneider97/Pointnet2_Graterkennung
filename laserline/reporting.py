from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def append_history_row(path: str | Path, row: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    file_exists = target.exists()

    with target.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)


def write_confusion_matrix_csv(path: str | Path, matrix: np.ndarray, class_names: Iterable[str]) -> None:
    names = list(class_names)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gt/pred", *names])
        for index, class_name in enumerate(names):
            writer.writerow([class_name, *matrix[index].tolist()])


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def classification_metrics_from_confusion(matrix: np.ndarray, class_names: Iterable[str]) -> dict[str, Any]:
    names = list(class_names)
    total = int(matrix.sum())
    per_class: dict[str, dict[str, float | int]] = {}
    precisions = []
    recalls = []
    f1_scores = []

    for class_index, class_name in enumerate(names):
        true_positive = float(matrix[class_index, class_index])
        false_negative = float(matrix[class_index, :].sum() - true_positive)
        false_positive = float(matrix[:, class_index].sum() - true_positive)
        support = int(matrix[class_index, :].sum())

        precision = _safe_div(true_positive, true_positive + false_positive)
        recall = _safe_div(true_positive, true_positive + false_negative)
        f1_score = _safe_div(2.0 * precision * recall, precision + recall)
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1_score,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)

    return {
        "instance_accuracy": _safe_div(float(np.trace(matrix)), float(total)),
        "macro_precision": float(np.mean(precisions)) if precisions else 0.0,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
    }


def segmentation_metrics_from_confusion(matrix: np.ndarray, class_names: Iterable[str]) -> dict[str, Any]:
    names = list(class_names)
    total = int(matrix.sum())
    per_class_iou: dict[str, float] = {}
    per_class_accuracy: dict[str, float] = {}
    ious = []

    for class_index, class_name in enumerate(names):
        true_positive = float(matrix[class_index, class_index])
        false_negative = float(matrix[class_index, :].sum() - true_positive)
        false_positive = float(matrix[:, class_index].sum() - true_positive)
        union = true_positive + false_negative + false_positive

        iou = _safe_div(true_positive, union)
        accuracy = _safe_div(true_positive, true_positive + false_negative)
        per_class_iou[class_name] = iou
        per_class_accuracy[class_name] = accuracy
        ious.append(iou)

    return {
        "point_accuracy": _safe_div(float(np.trace(matrix)), float(total)),
        "mIoU": float(np.mean(ious)) if ious else 0.0,
        "per_class_iou": per_class_iou,
        "per_class_accuracy": per_class_accuracy,
    }
