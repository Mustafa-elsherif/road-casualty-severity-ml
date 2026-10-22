"""Project configuration and path resolution.

The project must work identically when code is launched from the project root
(``scripts/``, ``pytest``), from inside ``notebooks/`` (Jupyter sets the CWD to
the notebook folder) and from ``dashboard/``. Rather than hard-coding
``D:/Project Data Cleansing``, we walk up the directory tree until we find the
marker file ``config/config.yaml``. That keeps every other path relative and
makes the project portable.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Dict

import yaml

_MARKER = Path("config") / "config.yaml"


def _find_root(start: Path | None = None) -> Path:
    """Walk upwards from *start* until a directory containing the marker is found."""
    here = (start or Path(__file__).resolve()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / _MARKER).is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate the project root: no directory above {here} contains {_MARKER}."
    )


PROJECT_ROOT: Path = _find_root()


@functools.lru_cache(maxsize=1)
def get_config() -> Dict[str, Any]:
    """Load ``config/config.yaml`` once and cache it."""
    with (PROJECT_ROOT / _MARKER).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(*parts: str, must_exist: bool = False) -> Path:
    """Turn a project-relative path into an absolute one.

    Parameters
    ----------
    *parts:
        Path fragments relative to the project root, e.g. ``"data", "raw"``.
    must_exist:
        When True, raise a clear error instead of returning a dangling path.
    """
    path = PROJECT_ROOT.joinpath(*parts)
    if must_exist and not path.exists():
        raise FileNotFoundError(
            f"Expected to find '{path}'. Run `python scripts/download_data.py` "
            f"(for raw data) or `python scripts/run_pipeline.py` (for derived data) first."
        )
    return path


def cfg_path(key: str, must_exist: bool = False) -> Path:
    """Resolve one of the named entries under ``files:`` in the config."""
    files = get_config()["files"]
    if key not in files:
        raise KeyError(f"'{key}' is not defined under files: in config/config.yaml. Known: {sorted(files)}")
    return resolve_path(files[key], must_exist=must_exist)


def seed() -> int:
    """The single random seed used everywhere, so results are reproducible."""
    return int(get_config()["project"]["random_seed"])
