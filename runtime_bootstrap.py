from __future__ import annotations

import os
import site
import sys
from pathlib import Path


_REEXEC_GUARD = "LASERLINE_RUNTIME_REEXEC"
_DEFAULT_ENV_NAME = "SenRob"


def _normalized(path: str | Path) -> str:
    return str(Path(path).resolve()).lower()


def _remove_user_site_from_sys_path() -> None:
    try:
        user_site = site.getusersitepackages()
    except Exception:
        return

    if not user_site:
        return

    user_site_normalized = _normalized(user_site)
    filtered_sys_path: list[str] = []
    for entry in sys.path:
        try:
            entry_normalized = _normalized(entry)
        except Exception:
            filtered_sys_path.append(entry)
            continue

        if entry_normalized.startswith(user_site_normalized):
            continue
        filtered_sys_path.append(entry)

    sys.path[:] = filtered_sys_path
    os.environ["PYTHONNOUSERSITE"] = "1"


def _candidate_python_from_prefix(prefix: str | Path | None) -> Path | None:
    if not prefix:
        return None
    candidate = Path(prefix) / ("python.exe" if os.name == "nt" else "bin/python")
    return candidate if candidate.exists() else None


def _find_named_conda_env_python(env_name: str) -> Path | None:
    candidates: list[Path] = []
    home = Path.home()
    candidates.append(home / ".conda" / "envs" / env_name / ("python.exe" if os.name == "nt" else "bin/python"))

    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        conda_root = Path(conda_exe).resolve().parent.parent
        candidates.append(conda_root / "envs" / env_name / ("python.exe" if os.name == "nt" else "bin/python"))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _maybe_reexec_into_expected_python(preferred_env_name: str | None = None) -> None:
    if os.environ.get(_REEXEC_GUARD) == "1":
        return

    expected_python = _candidate_python_from_prefix(os.environ.get("CONDA_PREFIX"))
    if expected_python is None and preferred_env_name:
        expected_python = _find_named_conda_env_python(preferred_env_name)
    if expected_python is None:
        return

    if _normalized(sys.executable) == _normalized(expected_python):
        return

    os.environ[_REEXEC_GUARD] = "1"
    os.execv(str(expected_python), [str(expected_python), *sys.argv])


def bootstrap_python_runtime(preferred_env_name: str | None = _DEFAULT_ENV_NAME) -> None:
    _maybe_reexec_into_expected_python(preferred_env_name=preferred_env_name)
    _remove_user_site_from_sys_path()
