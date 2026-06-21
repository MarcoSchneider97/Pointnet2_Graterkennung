"""Run all classification models sequentially and collect metrics."""

from __future__ import annotations

from runtime_bootstrap import bootstrap_python_runtime

bootstrap_python_runtime()

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from laserline.config import load_config
from laserline.model_registry import BENCHMARK_CLASSIFICATION_MODELS, validate_model_name
from laserline.run_dirs import make_unique_run_dir


def parse_args():
    parser = argparse.ArgumentParser("Benchmark classification models")
    parser.add_argument("--config", type=str, default="config.yaml", help="path to YAML config")
    parser.add_argument("--benchmark_name", type=str, default=None, help="benchmark folder name")
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="comma-separated classification models to run; defaults to all classification variants",
    )
    parser.add_argument("--use_cpu", action="store_true", default=False, help="force CPU mode")
    parser.add_argument("--gpu", type=str, default=None, help="GPU id")
    parser.add_argument("--epoch", type=int, default=None, help="override epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="override batch size")
    parser.add_argument("--num_point", type=int, default=None, help="override num_point")
    parser.add_argument("--workers", type=int, default=None, help="override workers")
    parser.add_argument("--seed", type=int, default=None, help="override seed")
    parser.add_argument("--learning_rate", type=float, default=None, help="override learning rate")
    parser.add_argument("--label_smoothing", type=float, default=None, help="override label smoothing")
    parser.add_argument("--skip_test", action="store_true", default=False, help="skip holdout evaluation after training")
    return parser.parse_args()


def _append_optional_args(command: list[str], optional_values: dict[str, object], *, use_cpu: bool) -> list[str]:
    for flag, value in optional_values.items():
        if value is not None:
            command.extend([flag, str(value)])
    if use_cpu:
        command.append("--use_cpu")
    return command


def _resolved_model_profile(args, config: dict, model_name: str) -> dict[str, object]:
    benchmark_cfg = config.get("classification", {}).get("benchmark", {})
    default_profile = benchmark_cfg.get("default", {})
    model_profile = benchmark_cfg.get("profiles", {}).get(model_name, {})

    resolved = {
        "gpu": args.gpu,
        "epoch": default_profile.get("epoch"),
        "batch_size": default_profile.get("batch_size"),
        "num_point": default_profile.get("num_point"),
        "workers": default_profile.get("workers"),
        "seed": default_profile.get("seed"),
        "learning_rate": default_profile.get("learning_rate"),
        "label_smoothing": default_profile.get("label_smoothing"),
    }
    resolved.update(model_profile)

    cli_overrides = {
        "gpu": args.gpu,
        "epoch": args.epoch,
        "batch_size": args.batch_size,
        "num_point": args.num_point,
        "workers": args.workers,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "label_smoothing": args.label_smoothing,
    }
    for key, value in cli_overrides.items():
        if value is not None:
            resolved[key] = value

    return resolved


def _resolve_model_names(args, config: dict) -> list[str]:
    if not args.models:
        configured_models = config.get("classification", {}).get("benchmark", {}).get("models")
        if configured_models:
            return [validate_model_name(model_name, task="classification") for model_name in configured_models]
        return list(BENCHMARK_CLASSIFICATION_MODELS)

    model_names = [model_name.strip() for model_name in args.models.split(",") if model_name.strip()]
    if not model_names:
        raise ValueError("--models did not contain any valid model names.")
    return [validate_model_name(model_name, task="classification") for model_name in model_names]


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_summary_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "model_name",
        "status",
        "train_returncode",
        "test_returncode",
        "benchmark_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _run_and_stream(
    command: list[str],
    *,
    cwd: Path,
    log_handle,
    stage_label: str,
) -> subprocess.CompletedProcess[str]:
    header = f"=== {stage_label} ==="
    print(f"\n{header}", flush=True)
    print("Command:", " ".join(command), flush=True)
    log_handle.write(f"\n{header}\n")
    log_handle.write(f"Command: {' '.join(command)}\n")
    log_handle.flush()

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
    )
    log_handle.write(f"Return code: {result.returncode}\n")
    log_handle.flush()
    return result


def _failure_hint(*, experiment_dir: Path, stage_name: str) -> str:
    logs_dir = experiment_dir / "logs"
    if logs_dir.exists():
        return f"{stage_name} failed. See logs in {logs_dir}"
    return f"{stage_name} failed before logs were written."


def main(args):
    config = load_config(args.config)
    skip_test = args.skip_test or bool(config.get("classification", {}).get("benchmark", {}).get("skip_test", False))
    requested_benchmark_name = args.benchmark_name or datetime.now().strftime("benchmark_%Y%m%d_%H%M%S")
    benchmark_root, used_unique_dir = make_unique_run_dir(Path("log") / "classification" / "benchmarks" / requested_benchmark_name)
    benchmark_name = benchmark_root.name
    benchmark_root.mkdir(parents=True, exist_ok=True)
    benchmark_log_path = benchmark_root / "benchmark.log"

    summary_rows: list[dict] = []
    model_names = _resolve_model_names(args, config)
    if used_unique_dir:
        print(
            f"Requested benchmark_name '{requested_benchmark_name}' existed. "
            f"Using unique run directory '{benchmark_name}'.",
            flush=True,
        )
    print(
        f"Benchmark root: {benchmark_root} | models: {', '.join(model_names)}",
        flush=True,
    )
    with benchmark_log_path.open("w", encoding="utf-8") as log_handle:
        if used_unique_dir:
            log_handle.write(
                f"Requested benchmark_name '{requested_benchmark_name}' already existed. "
                f"Using unique run directory '{benchmark_name}'.\n"
            )
        for model_name in model_names:
            start_time = time.perf_counter()
            run_log_dir = f"benchmarks/{benchmark_name}/{model_name}"
            experiment_dir = Path("log") / "classification" / run_log_dir
            best_metrics_path = experiment_dir / "best_metrics.json"
            test_metrics_path = experiment_dir / "test_metrics.json"
            model_profile = _resolved_model_profile(args, config, model_name)
            print(
                f"\nStarting model '{model_name}' with profile {model_profile}",
                flush=True,
            )
            log_handle.write(f"\nStarting model '{model_name}' with profile {model_profile}\n")
            log_handle.flush()

            train_optional_values = {
                "--gpu": model_profile.get("gpu"),
                "--epoch": model_profile.get("epoch"),
                "--batch_size": model_profile.get("batch_size"),
                "--num_point": model_profile.get("num_point"),
                "--workers": model_profile.get("workers"),
                "--seed": model_profile.get("seed"),
                "--learning_rate": model_profile.get("learning_rate"),
                "--label_smoothing": model_profile.get("label_smoothing"),
            }
            test_optional_values = {
                "--gpu": model_profile.get("gpu"),
                "--batch_size": model_profile.get("batch_size"),
                "--workers": model_profile.get("workers"),
            }

            train_command = _append_optional_args(
                [
                    sys.executable,
                    "train_laserline_classification.py",
                    "--config",
                    args.config,
                    "--model",
                    model_name,
                    "--log_dir",
                    run_log_dir,
                ],
                train_optional_values,
                use_cpu=args.use_cpu,
            )
            train_result = _run_and_stream(
                train_command,
                cwd=Path(__file__).resolve().parent,
                log_handle=log_handle,
                stage_label=f"TRAIN {model_name}",
            )

            test_returncode = None
            if train_result.returncode == 0 and not skip_test:
                test_command = _append_optional_args(
                    [
                        sys.executable,
                        "test_laserline_classification.py",
                        "--config",
                        args.config,
                        "--log_dir",
                        run_log_dir,
                        "--num_votes",
                        "1",
                    ],
                    test_optional_values,
                    use_cpu=args.use_cpu,
                )
                test_result = _run_and_stream(
                    test_command,
                    cwd=Path(__file__).resolve().parent,
                    log_handle=log_handle,
                    stage_label=f"TEST {model_name}",
                )
                test_returncode = test_result.returncode
            else:
                test_result = None

            benchmark_seconds = float(time.perf_counter() - start_time)
            best_metrics = _load_json(best_metrics_path) if best_metrics_path.exists() else {}
            test_metrics = _load_json(test_metrics_path) if test_metrics_path.exists() else {}
            status = "ok" if train_result.returncode == 0 and (skip_test or test_returncode == 0) else "failed"

            summary_rows.append(
                {
                    "model_name": model_name,
                    "status": status,
                    "upstream_commit": best_metrics.get("upstream_commit", test_metrics.get("upstream_commit", "")),
                    "checkpoint_path": best_metrics.get("checkpoint_path", ""),
                    "resolved_config_path": best_metrics.get("resolved_config_path", test_metrics.get("resolved_config_path", "")),
                    "train_returncode": train_result.returncode,
                    "test_returncode": test_returncode if test_returncode is not None else "",
                    "best_epoch": best_metrics.get("best_epoch", ""),
                    "best_val_instance_acc": best_metrics.get("best_val_instance_acc", ""),
                    "best_val_class_acc": best_metrics.get("best_val_class_acc", ""),
                    "test_instance_accuracy": test_metrics.get("instance_accuracy", ""),
                    "test_macro_f1": test_metrics.get("macro_f1", ""),
                    "num_point": model_profile.get("num_point", ""),
                    "batch_size": model_profile.get("batch_size", ""),
                    "learning_rate": model_profile.get("learning_rate", ""),
                    "label_smoothing": model_profile.get("label_smoothing", ""),
                    "benchmark_seconds": benchmark_seconds,
                    "error": ""
                    if status == "ok"
                    else (
                        _failure_hint(experiment_dir=experiment_dir, stage_name="train")
                        if train_result.returncode != 0
                        else _failure_hint(experiment_dir=experiment_dir, stage_name="test")
                    ),
                }
            )
            print(
                f"Finished model '{model_name}' with status '{status}' in {benchmark_seconds:.1f}s",
                flush=True,
            )
            log_handle.write(
                f"Finished model '{model_name}' with status '{status}' in {benchmark_seconds:.1f}s\n"
            )
            log_handle.flush()

    summary_json_path = benchmark_root / "summary.json"
    summary_csv_path = benchmark_root / "summary.csv"
    summary_payload = {
        "requested_benchmark_name": requested_benchmark_name,
        "benchmark_name": benchmark_name,
        "models": summary_rows,
    }
    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
    _write_summary_csv(summary_csv_path, summary_rows)

    if used_unique_dir:
        print(f"Requested benchmark_name '{requested_benchmark_name}' existed. Using unique run directory '{benchmark_name}'.")
    print(f"Benchmark finished. Summary written to {summary_json_path}")
    print(f"CSV summary written to {summary_csv_path}")


if __name__ == "__main__":
    main(parse_args())
