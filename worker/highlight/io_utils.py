"""Atomic file persistence helpers for idempotent highlight caches and reports."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any


def write_json_atomic(path: Path, payload: Any, *, ensure_ascii: bool = True) -> Path:
    """Serialize strict JSON to a sibling temp file and atomically replace `path`."""
    text = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=ensure_ascii) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path
