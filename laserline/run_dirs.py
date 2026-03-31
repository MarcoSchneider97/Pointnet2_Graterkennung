from __future__ import annotations

from datetime import datetime
from pathlib import Path


def make_unique_run_dir(base_dir: str | Path) -> tuple[Path, bool]:
    requested = Path(base_dir)
    if not requested.exists():
        return requested, False

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = requested.parent / f"{requested.name}__{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = requested.parent / f"{requested.name}__{timestamp}_{suffix:02d}"
        suffix += 1
    return candidate, True
