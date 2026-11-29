"""Preview frame extraction (ffmpeg) and court.json validation shared with worker."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable

from app.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.packaging import validate_court_config  # noqa: E402

CommandRunner = Callable[[list[str]], None]


def validate_court_payload(config: Any) -> dict[str, Any]:
    """Validate normalized/pixel 4-corner court polygon before launching GPU work."""
    return validate_court_config(config)


def resolve_ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg not found on PATH; install ffmpeg for court preview extraction")


def _default_run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def extract_preview_frame(
    video_source: str | Path,
    out_jpg: Path,
    *,
    seek_seconds: float = 1.0,
    ffmpeg_bin: str | None = None,
    command_runner: CommandRunner = _default_run,
) -> Path:
    """Extract a single JPEG preview frame from a local video or HTTP read PAR URL."""
    binary = ffmpeg_bin or resolve_ffmpeg_binary()
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    tmp_jpg = out_jpg.with_suffix(".part.jpg")

    for seek in (seek_seconds, 0.0):
        cmd = [
            binary,
            "-y",
            "-ss", f"{max(0.0, seek):.2f}",
            "-i", str(video_source),
            "-frames:v", "1",
            "-q:v", "3",
            str(tmp_jpg),
        ]
        try:
            command_runner(cmd)
        except Exception:
            tmp_jpg.unlink(missing_ok=True)
            if seek == 0.0:
                raise
            continue
        if tmp_jpg.is_file() and tmp_jpg.stat().st_size > 0:
            tmp_jpg.replace(out_jpg)
            return out_jpg
        tmp_jpg.unlink(missing_ok=True)

    raise RuntimeError("ffmpeg did not produce a non-empty preview JPEG frame")
