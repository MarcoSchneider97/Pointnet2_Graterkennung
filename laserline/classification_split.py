from __future__ import annotations

import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Iterable

from .dataset import LaserLineSample

MAX_EXACT_VALIDATION_GROUPS = 24


def _sort_key(sample: LaserLineSample) -> tuple[str, str, str]:
    return (sample.canonical_class, sample.trace_id, str(sample.source_path))


def _sample_entry(sample: LaserLineSample, base_root: Path) -> dict[str, str]:
    try:
        rel_path = sample.source_path.relative_to(base_root)
        path_value = rel_path.as_posix()
    except ValueError:
        path_value = str(sample.source_path)

    return {
        "path": path_value,
        "class_name": sample.class_name,
        "canonical_class": sample.canonical_class,
        "trace_id": sample.trace_id,
    }


def _select_validation_groups(
    grouped_samples: dict[str, list[LaserLineSample]],
    *,
    val_ratio: float,
    seed: int,
    class_name: str,
) -> set[str]:
    group_items = sorted(grouped_samples.items(), key=lambda item: item[0])
    if len(group_items) < 2:
        raise ValueError(
            f"Grouped validation split requires at least two trace groups per class. "
            f"Class '{class_name}' only has {len(group_items)}."
        )

    rng = random.Random(f"{seed}:{class_name}")
    rng.shuffle(group_items)

    total_count = sum(len(samples) for _, samples in group_items)
    target_samples = total_count * val_ratio
    target_group_count = max(1, round(len(group_items) * val_ratio))
    target_group_count = min(target_group_count, len(group_items) - 1)

    if len(group_items) > MAX_EXACT_VALIDATION_GROUPS:
        selected_groups = {group_id for group_id, _ in group_items[:target_group_count]}
        if not selected_groups:
            raise RuntimeError(f"Unable to derive a validation split for class '{class_name}'.")
        return selected_groups

    best_indices: tuple[int, ...] | None = None
    best_score: tuple[float, int, tuple[int, ...]] | None = None

    all_indices = range(len(group_items))
    for subset_size in range(1, len(group_items)):
        for subset_indices in combinations(all_indices, subset_size):
            val_count = sum(len(group_items[index][1]) for index in subset_indices)
            score = (
                abs(val_count - target_samples),
                abs(len(subset_indices) - target_group_count),
                subset_indices,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_indices = subset_indices

    if best_indices is None:
        raise RuntimeError(f"Unable to derive a validation split for class '{class_name}'.")

    return {group_items[index][0] for index in best_indices}


def split_samples_by_trace(
    samples: Iterable[LaserLineSample],
    *,
    train_root: str | Path,
    val_ratio: float,
    seed: int,
) -> tuple[list[LaserLineSample], list[LaserLineSample], dict[str, object]]:
    samples = list(samples)
    if not samples:
        raise ValueError("No samples available for grouped train/val split.")

    train_root_path = Path(train_root).resolve()
    by_class: dict[str, list[LaserLineSample]] = defaultdict(list)
    for sample in samples:
        by_class[sample.canonical_class].append(sample)

    train_samples: list[LaserLineSample] = []
    val_samples: list[LaserLineSample] = []
    class_summaries: dict[str, dict[str, object]] = {}

    for class_name in sorted(by_class):
        grouped_samples: dict[str, list[LaserLineSample]] = defaultdict(list)
        for sample in sorted(by_class[class_name], key=_sort_key):
            grouped_samples[sample.trace_id].append(sample)

        val_groups = _select_validation_groups(grouped_samples, val_ratio=val_ratio, seed=seed, class_name=class_name)
        train_groups = sorted(trace_id for trace_id in grouped_samples if trace_id not in val_groups)
        val_groups = sorted(val_groups)

        class_train_samples: list[LaserLineSample] = []
        class_val_samples: list[LaserLineSample] = []
        for trace_id, trace_samples in grouped_samples.items():
            target = class_val_samples if trace_id in val_groups else class_train_samples
            target.extend(sorted(trace_samples, key=_sort_key))

        if not class_train_samples or not class_val_samples:
            raise ValueError(
                f"Both train and val must contain samples for class '{class_name}'. "
                f"Got train={len(class_train_samples)} val={len(class_val_samples)}."
            )

        train_samples.extend(class_train_samples)
        val_samples.extend(class_val_samples)
        class_summaries[class_name] = {
            "total_samples": len(by_class[class_name]),
            "train_samples": len(class_train_samples),
            "val_samples": len(class_val_samples),
            "train_traces": train_groups,
            "val_traces": val_groups,
            "num_trace_groups": len(grouped_samples),
        }

    train_samples = sorted(train_samples, key=_sort_key)
    val_samples = sorted(val_samples, key=_sort_key)

    manifest = {
        "strategy": "trace_grouped",
        "seed": seed,
        "val_ratio": val_ratio,
        "train_root": str(train_root_path),
        "class_summary": class_summaries,
        "train_samples": [_sample_entry(sample, train_root_path) for sample in train_samples],
        "val_samples": [_sample_entry(sample, train_root_path) for sample in val_samples],
    }
    return train_samples, val_samples, manifest


def write_split_manifest(manifest: dict[str, object], path: str | Path) -> None:
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
