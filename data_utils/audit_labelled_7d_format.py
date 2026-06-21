"""Audit labelled 7D laserline numpy files.

Expected columns are x, y, z, nx, ny, nz, label.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("LASERLINE_RUNTIME_REEXEC", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import numpy as np


DEFAULT_ROOTS = [
    Path(r"Z:\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Real_Data\Labelled_7D"),
    Path(r"Z:\18_MT_Gruppe_Robotik\HiWi\Anil Erman\01_POINTNET2_FOLDER\0_DATA\Syn_Data\Labelled_7D"),
]


@dataclass
class RootAudit:
    root: str
    files: int = 0
    ok_files: int = 0
    failed_files: int = 0
    total_points: int = 0
    min_points: int | None = None
    max_points: int | None = None
    bad_shape_count: int = 0
    bad_shape: list[str] = field(default_factory=list)
    nonfinite_count: int = 0
    nonfinite: list[str] = field(default_factory=list)
    nonzero_y_count: int = 0
    nonzero_y: list[str] = field(default_factory=list)
    nonzero_ny_count: int = 0
    nonzero_ny: list[str] = field(default_factory=list)
    bad_normal_norm_count: int = 0
    bad_normal_norm: list[str] = field(default_factory=list)
    non_integer_label_count: int = 0
    non_integer_label: list[str] = field(default_factory=list)
    label_values: list[float] = field(default_factory=list)
    dtype_counts: dict[str, int] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Audit labelled 7D .npy files")
    parser.add_argument("--root", action="append", type=Path, default=None, help="root to audit; can be repeated")
    parser.add_argument("--output", type=Path, default=Path("debug/labelled_7d_audit.json"), help="JSON report path")
    parser.add_argument("--atol", type=float, default=1e-8, help="absolute tolerance for y and ny == 0")
    parser.add_argument("--normal-atol", type=float, default=1e-3, help="absolute tolerance for normal length == 1")
    parser.add_argument("--max-examples", type=int, default=25, help="maximum example paths stored per issue type")
    parser.add_argument("--workers", type=int, default=12, help="parallel file checks")
    parser.add_argument("--progress-every", type=int, default=5000, help="print progress after this many files")
    return parser.parse_args()


def _remember(items: list[str], value: str, *, max_examples: int) -> None:
    if len(items) < max_examples:
        items.append(value)


def _check_file(path: Path, *, atol: float, normal_atol: float) -> dict[str, object]:
    result: dict[str, object] = {
        "path": str(path),
        "ok": False,
        "points": 0,
        "dtype": None,
        "labels": [],
        "issues": [],
    }
    try:
        data = np.load(path, mmap_mode="r")
        result["dtype"] = str(data.dtype)
    except Exception as exc:  # pragma: no cover - defensive audit path
        result["issues"] = [f"bad_shape: load failed: {exc}"]
        return result

    if data.ndim != 2 or data.shape[1] != 7 or data.shape[0] < 1:
        result["issues"] = ["bad_shape"]
        return result

    result["points"] = int(data.shape[0])
    labels = np.asarray(data[:, 6])
    result["labels"] = [float(value) for value in np.unique(labels)]

    issues: list[str] = []
    if not np.isfinite(data).all():
        issues.append("nonfinite")
    if not np.allclose(data[:, 1], 0.0, atol=atol, rtol=0.0):
        issues.append("nonzero_y")
    if not np.allclose(data[:, 4], 0.0, atol=atol, rtol=0.0):
        issues.append("nonzero_ny")

    normal_lengths = np.linalg.norm(data[:, 3:6], axis=1)
    if not np.allclose(normal_lengths, 1.0, atol=normal_atol, rtol=0.0):
        issues.append("bad_normal_norm")
    if not np.allclose(labels, np.rint(labels), atol=atol, rtol=0.0):
        issues.append("non_integer_label")

    result["issues"] = issues
    result["ok"] = not issues
    return result


def _add_issue(audit: RootAudit, issue: str, path: str, *, max_examples: int) -> None:
    if issue.startswith("bad_shape"):
        audit.bad_shape_count += 1
        suffix = "" if issue == "bad_shape" else f" :: {issue}"
        _remember(audit.bad_shape, f"{path}{suffix}", max_examples=max_examples)
    elif issue == "nonfinite":
        audit.nonfinite_count += 1
        _remember(audit.nonfinite, path, max_examples=max_examples)
    elif issue == "nonzero_y":
        audit.nonzero_y_count += 1
        _remember(audit.nonzero_y, path, max_examples=max_examples)
    elif issue == "nonzero_ny":
        audit.nonzero_ny_count += 1
        _remember(audit.nonzero_ny, path, max_examples=max_examples)
    elif issue == "bad_normal_norm":
        audit.bad_normal_norm_count += 1
        _remember(audit.bad_normal_norm, path, max_examples=max_examples)
    elif issue == "non_integer_label":
        audit.non_integer_label_count += 1
        _remember(audit.non_integer_label, path, max_examples=max_examples)


def _audit_root(
    root: Path,
    *,
    atol: float,
    normal_atol: float,
    max_examples: int,
    workers: int,
    progress_every: int,
) -> RootAudit:
    audit = RootAudit(root=str(root))
    label_values: set[float] = set()
    paths = list(root.rglob("*.npy"))
    audit.files = len(paths)
    print(f"Auditing {audit.files} files under {root}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(_check_file, path, atol=atol, normal_atol=normal_atol) for path in paths]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            path = str(result["path"])
            dtype = result["dtype"]
            if dtype:
                audit.dtype_counts[str(dtype)] = audit.dtype_counts.get(str(dtype), 0) + 1

            points = int(result["points"])
            if points:
                audit.total_points += points
                audit.min_points = points if audit.min_points is None else min(audit.min_points, points)
                audit.max_points = points if audit.max_points is None else max(audit.max_points, points)

            label_values.update(float(value) for value in result["labels"])
            issues = list(result["issues"])
            if result["ok"]:
                audit.ok_files += 1
            else:
                audit.failed_files += 1
                for issue in issues:
                    _add_issue(audit, str(issue), path, max_examples=max_examples)

            if progress_every > 0 and index % progress_every == 0:
                print(f"  {index}/{audit.files} checked; failed={audit.failed_files}", flush=True)

    audit.label_values = sorted(label_values)
    return audit


def main() -> None:
    args = parse_args()
    roots = args.root if args.root else DEFAULT_ROOTS
    audits = [
        _audit_root(
            root,
            atol=args.atol,
            normal_atol=args.normal_atol,
            max_examples=args.max_examples,
            workers=args.workers,
            progress_every=args.progress_every,
        )
        for root in roots
    ]
    report = {
        "expected_columns": ["x", "y", "z", "nx", "ny", "nz", "label"],
        "y_zero_atol": args.atol,
        "normal_length_atol": args.normal_atol,
        "roots": [asdict(audit) for audit in audits],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for audit in audits:
        print(f"{audit.root}")
        print(f"  files={audit.files} ok={audit.ok_files} failed={audit.failed_files} points={audit.total_points}")
        print(f"  point_count_range={audit.min_points}..{audit.max_points} dtypes={audit.dtype_counts}")
        print(f"  labels={audit.label_values}")
        for name in ("bad_shape", "nonfinite", "nonzero_y", "nonzero_ny", "bad_normal_norm", "non_integer_label"):
            print(f"  {name}={getattr(audit, f'{name}_count')}")
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
