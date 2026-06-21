"""Visualize laser line preprocessing, augmentation and normals."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from laserline.augmentation import merge_augmentation_config
from laserline.config import coalesce, load_config
from laserline.dataset import canonicalize_class_name, discover_classification_samples
from laserline.preprocessing import load_and_preprocess_laserline, merge_normals_config


def parse_args():
    parser = argparse.ArgumentParser("Visualize laser line preprocessing")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument("--file", type=str, default=None, help="single input laser line file")
    parser.add_argument("--split", type=str, choices=["train", "test"], default="train", help="sample from classification train or test split when --file is not set")
    parser.add_argument("--class_name", type=str, default=None, help="optional class filter like mit_grat or ohne_grat")
    parser.add_argument("--count", type=int, default=1, help="number of sampled files to inspect")
    parser.add_argument("--root", type=str, default=None, help="root directory for --labelled_7d sampling")
    parser.add_argument("--shuffle", action="store_true", default=False, help="shuffle discovered files before sampling")
    parser.add_argument("--mode", type=str, choices=["train", "eval"], default="train", help="show train or eval preprocessing")
    parser.add_argument("--num_point", type=int, default=None, help="override resampled point count")
    parser.add_argument("--seed", type=int, default=42, help="random seed for deterministic augmentation view")
    parser.add_argument("--labelled_7d", action="store_true", default=False, help="visualize raw 7D files as x,y,z,nx,ny,nz,label")
    parser.add_argument("--normal_scale", type=float, default=2.0, help="normal arrow length for --labelled_7d plots")
    parser.add_argument("--show", action="store_true", default=False, help="show interactive plot windows sequentially")
    parser.add_argument("--output", type=str, default=None, help="save plot as PNG; for multiple samples this can be a directory or a PNG prefix")
    return parser.parse_args()


def _plot_line(ax, points: np.ndarray, title: str, *, color: str) -> None:
    ax.scatter(points[:, 0], points[:, 2], color=color, s=12, alpha=0.9, linewidths=0.0)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.axis("equal")
    ax.grid(True, alpha=0.25)


def _resolve_sample_files(args, config: dict[str, object]) -> list[Path]:
    if args.file:
        return [Path(args.file)]

    if args.root:
        root_path = Path(args.root)
        if not root_path.exists():
            raise ValueError(
                f"Root directory does not exist or is not mounted: {root_path}\n"
                "On Windows, check the drive mapping with `net use` or pass the UNC path instead of a mapped drive."
            )
        if not root_path.is_dir():
            raise ValueError(f"--root must point to a directory, got: {root_path}")
        files = sorted(root_path.rglob("*.npy"))
        if not files:
            raise ValueError(f"No .npy files found under existing directory: {root_path}")
        indices = np.arange(len(files))
        if args.shuffle:
            rng = np.random.default_rng(args.seed)
            rng.shuffle(indices)
        selected_count = min(args.count, len(files))
        if selected_count <= 0:
            raise ValueError("--count must be >= 1")
        return [files[index] for index in indices[:selected_count]]

    classification_cfg = config.get("classification", {})
    loader_cfg = classification_cfg.get("loader", {})
    split_root = Path(classification_cfg[f"{args.split}_root"])
    class_aliases = classification_cfg.get("class_aliases", {})
    trace_regex = str(classification_cfg.get("split", {}).get("trace_regex", r"Trace\d+"))
    recursive = bool(loader_cfg.get("recursive", True))

    samples = discover_classification_samples(
        split_root,
        class_aliases=class_aliases,
        recursive=recursive,
        trace_regex=trace_regex,
    )
    if args.class_name:
        requested_class = canonicalize_class_name(args.class_name, class_aliases)
        samples = [sample for sample in samples if sample.canonical_class == requested_class]
        if not samples:
            raise ValueError(f"No samples found for class '{args.class_name}' in split '{args.split}'.")

    indices = np.arange(len(samples))
    if args.shuffle:
        rng = np.random.default_rng(args.seed)
        rng.shuffle(indices)
    selected_count = min(args.count, len(samples))
    if selected_count <= 0:
        raise ValueError("--count must be >= 1")
    return [samples[index].source_path for index in indices[:selected_count]]


def _resolve_output_path(output_value: str | None, file_path: Path, *, index: int, total: int) -> Path | None:
    if output_value is None:
        return None

    output_path = Path(output_value)
    if total == 1 and output_path.suffix.lower() == ".png":
        return output_path

    if output_path.suffix.lower() == ".png":
        output_dir = output_path.parent
        file_name = f"{output_path.stem}_{index:02d}_{file_path.stem}.png"
    else:
        output_dir = output_path
        file_name = f"{index:02d}_{file_path.stem}.png"

    return output_dir / file_name


def _render_sample(
    *,
    file_path: Path,
    num_point: int,
    augmentation_cfg: dict[str, object],
    normals_config: dict[str, object],
    mode: str,
    seed: int,
    output_path: Path | None,
    show: bool,
    sample_index: int,
    total_samples: int,
) -> None:
    np.random.seed(seed)
    result = load_and_preprocess_laserline(
        file_path,
        num_point=num_point,
        augmentation_config=augmentation_cfg,
        normals_config=normals_config,
        apply_augmentation=(mode == "train"),
    )

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes = axes.flatten()

    _plot_line(axes[0], result.raw_xyz, "Raw (y=0)", color="#3b82f6")
    _plot_line(axes[1], result.resampled_xyz, f"Resampled ({num_point})", color="#0f766e")
    _plot_line(axes[2], result.normalized_xyz, "Normalized", color="#f59e0b")

    augmented_stage = result.augmented_xyz if result.augmented_xyz is not None else result.final_xyz
    augmented_title = "Augmented" if result.augmented_xyz is not None else "Eval Final (no aug)"
    _plot_line(axes[3], augmented_stage, augmented_title, color="#dc2626")
    _plot_line(axes[4], result.final_xyz, "Final Features", color="#7c3aed")

    axes[5].scatter(result.final_xyz[:, 0], result.final_xyz[:, 2], color="#111827", s=12, alpha=0.9, linewidths=0.0)
    step = max(1, len(result.final_xyz) // 32)
    display_normals = result.normals[::step] * 0.03
    axes[5].quiver(
        result.final_xyz[::step, 0],
        result.final_xyz[::step, 2],
        display_normals[:, 0],
        display_normals[:, 2],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="#16a34a",
        width=0.003,
    )
    axes[5].set_title("Normals on Final Line")
    axes[5].set_xlabel("x")
    axes[5].set_ylabel("z")
    axes[5].axis("equal")
    axes[5].grid(True, alpha=0.25)

    figure.suptitle(
        f"Laserline preprocessing debug | sample={sample_index}/{total_samples} | mode={mode} | seed={seed} | file={file_path.name}",
        fontsize=12,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180)
        print(f"Saved preprocessing plot to {output_path}")

    if show:
        print(f"Showing sample {sample_index}/{total_samples}: {file_path}")
        plt.show()

    plt.close(figure)


def _render_labelled_7d_sample(
    *,
    file_path: Path,
    normal_scale: float,
    output_path: Path | None,
    show: bool,
    sample_index: int,
    total_samples: int,
) -> None:
    data = np.load(file_path)
    if data.ndim != 2 or data.shape[1] != 7:
        raise ValueError(f"Expected 7D array with shape [N, 7], got {data.shape}: {file_path}")

    import matplotlib.pyplot as plt

    xyz = data[:, :3]
    normals = data[:, 3:6]
    labels = data[:, 6]
    y_abs_max = float(np.max(np.abs(xyz[:, 1]))) if len(xyz) else float("nan")
    ny_abs_max = float(np.max(np.abs(normals[:, 1]))) if len(normals) else float("nan")
    normal_lengths = np.linalg.norm(normals, axis=1)

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    axes[0].scatter(xyz[:, 0], xyz[:, 2], c=labels, cmap="tab10", s=8, alpha=0.9, linewidths=0.0)
    axes[0].set_title("XYZ colored by label")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("z")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(xyz[:, 0], xyz[:, 2], color="#111827", s=8, alpha=0.85, linewidths=0.0)
    step = max(1, len(xyz) // 48)
    axes[1].quiver(
        xyz[::step, 0],
        xyz[::step, 2],
        normals[::step, 0] * normal_scale,
        normals[::step, 2] * normal_scale,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="#16a34a",
        width=0.003,
    )
    axes[1].set_title(f"Normals (x/z projection, scale={normal_scale:g})")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("z")
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.25)

    axes[2].hist(labels, bins=np.arange(np.min(labels) - 0.5, np.max(labels) + 1.5, 1.0), color="#2563eb")
    axes[2].set_title("Label distribution")
    axes[2].set_xlabel("label")
    axes[2].set_ylabel("points")
    axes[2].grid(True, axis="y", alpha=0.25)

    figure.suptitle(
        "7D labelled laserline | "
        f"sample={sample_index}/{total_samples} | points={len(data)} | "
        f"max|y|={y_abs_max:.3g} | max|ny|={ny_abs_max:.3g} | "
        f"normal_norm={float(np.min(normal_lengths)):.4f}..{float(np.max(normal_lengths)):.4f} | "
        f"file={file_path.name}",
        fontsize=11,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180)
        print(f"Saved 7D plot to {output_path}")

    if show:
        print(f"Showing 7D sample {sample_index}/{total_samples}: {file_path}")
        plt.show()

    plt.close(figure)


def main(args):
    if not args.show:
        matplotlib.use("Agg")

    config = load_config(args.config)
    classification_cfg = config.get("classification", {})
    training_cfg = classification_cfg.get("training", {})
    augmentation_cfg = merge_augmentation_config(training_cfg.get("augmentation"))
    normals_config = merge_normals_config(training_cfg.get("normals"))
    num_point = int(coalesce(args.num_point, training_cfg.get("num_point", 1024)))
    sample_files = _resolve_sample_files(args, config)

    if not args.show and args.output is None:
        raise ValueError("Use --show for interactive inspection or provide --output to save the plots.")

    for sample_offset, file_path in enumerate(sample_files, start=1):
        output_path = _resolve_output_path(args.output, file_path, index=sample_offset, total=len(sample_files))
        if args.labelled_7d:
            _render_labelled_7d_sample(
                file_path=file_path,
                normal_scale=args.normal_scale,
                output_path=output_path,
                show=args.show,
                sample_index=sample_offset,
                total_samples=len(sample_files),
            )
            continue
        _render_sample(
            file_path=file_path,
            num_point=num_point,
            augmentation_cfg=augmentation_cfg,
            normals_config=normals_config,
            mode=args.mode,
            seed=args.seed + sample_offset - 1,
            output_path=output_path,
            show=args.show,
            sample_index=sample_offset,
            total_samples=len(sample_files),
        )


if __name__ == "__main__":
    main(parse_args())
