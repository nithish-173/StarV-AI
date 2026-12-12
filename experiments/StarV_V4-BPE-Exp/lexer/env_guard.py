"""Stage 1 fail-closed runtime and dependency pin verification."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

import pygments
import pygments.lexers

_LOCK_PATH = Path(__file__).resolve().parent.parent / "manifests" / "p1_environment_lock.json"


class EnvironmentLockError(RuntimeError):
    """Raised when runtime or pinned dependency versions/hashes drift."""


def verify_environment_lock(lock_path: Path = _LOCK_PATH) -> dict[str, Any]:
    """Verify Python 3.12.9 and Pygments 2.21.0 hashes match the pinned manifest."""
    if not lock_path.is_file():
        raise EnvironmentLockError(f"Missing environment lock file: {lock_path}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected_py = lock["runtime"]["python_version"]
    actual_py = ".".join(map(str, sys.version_info[:3]))
    if actual_py != expected_py:
        raise EnvironmentLockError(f"Python version mismatch: expected {expected_py}, got {actual_py}")

    pyg_spec = lock["dependencies"]["Pygments"]
    expected_pyg = pyg_spec["pinned_version"]
    if pygments.__version__ != expected_pyg:
        raise EnvironmentLockError(f"Pygments version mismatch: expected {expected_pyg}, got {pygments.__version__}")

    dist = importlib.metadata.distribution("Pygments")
    record_txt = dist.read_text("RECORD")
    if not record_txt:
        raise EnvironmentLockError("Pygments RECORD metadata missing")
    rec_sha = hashlib.sha256(record_txt.encode("utf-8")).hexdigest()
    if rec_sha != pyg_spec["dist_record_sha256"]:
        raise EnvironmentLockError(f"Pygments RECORD SHA-256 mismatch: {rec_sha}")

    init_sha = hashlib.sha256(Path(pygments.__file__).read_bytes()).hexdigest()
    lex_sha = hashlib.sha256(Path(pygments.lexers.__file__).read_bytes()).hexdigest()
    if init_sha != pyg_spec["init_py_sha256"] or lex_sha != pyg_spec["lexers_init_py_sha256"]:
        raise EnvironmentLockError("Pygments package module SHA-256 mismatch")

    return lock
