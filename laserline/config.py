from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a YAML mapping at the top level: {config_path}")

    return data


def save_config(config: dict[str, Any], path: str | Path) -> None:
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def coalesce(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def deep_copy_config(config: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(config)


def resolve_split_root(
    *,
    data_root: str | Path | None,
    explicit_root: str | Path | None,
    config_root: str | Path,
    split_name: str,
) -> Path:
    if explicit_root is not None:
        return Path(explicit_root)

    if data_root is not None:
        base_root = Path(data_root)
        candidate = base_root / split_name
        return candidate if candidate.exists() else base_root

    return Path(config_root)
