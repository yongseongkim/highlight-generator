"""Preview frame extraction (ffmpeg) and court.json validation shared with worker."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

from app.config import REPO_ROOT

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.packaging import validate_court_config  # noqa: E402

CommandRunner = Callable[[list[str]], None]
DEFAULT_FFMPEG_TIMEOUT_S = 180.0


class FfmpegUnavailableError(RuntimeError):
    """Raised when ffmpeg is not installed on the backend host."""


def validate_court_payload(config: Any) -> dict[str, Any]:
    """Validate normalized/pixel 4-corner court polygon before launching GPU work."""
    return validate_court_config(config)


def resolve_ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FfmpegUnavailableError("ffmpeg not found on PATH; install ffmpeg for preview and reel concatenation")


def _default_run(cmd: list[str], *, timeout_s: float = DEFAULT_FFMPEG_TIMEOUT_S) -> None:
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        summary = detail[-1][:240] if detail else f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg failed ({summary})")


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


def concat_clips_to_reel(
    clip_paths: list[Path],
    out_mp4: Path,
    *,
    ffmpeg_bin: str | None = None,
    command_runner: CommandRunner = _default_run,
) -> Path:
    """Losslessly concatenate already-encoded 720p30 H.264/AAC clips via FFmpeg concat demuxer."""
    if not clip_paths:
        raise ValueError("clip_paths must contain at least one clip")
    resolved_clips: list[str] = []
    for path in clip_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Clip file not found for reel concatenation: {path.name}")
        resolved = str(path.resolve())
        if "\n" in resolved or "\r" in resolved:
            raise ValueError("Clip path contains unsupported control characters")
        resolved_clips.append(resolved)
    binary = ffmpeg_bin or resolve_ffmpeg_binary()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Use a private temp dir for the concat listing (never inside web-served plays/)
    # and a unique sibling temp MP4 for collision-free atomic replacement under concurrent requests.
    tmp_handle = tempfile.NamedTemporaryFile(
        prefix=f".{out_mp4.stem}.",
        suffix=".part.mp4",
        dir=str(out_mp4.parent),
        delete=False,
    )
    tmp_mp4 = Path(tmp_handle.name)
    tmp_handle.close()
    try:
        with tempfile.TemporaryDirectory(prefix="hl_concat_") as list_dir:
            listing = Path(list_dir) / "concat.txt"
            lines = [f"file '{resolved.replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for resolved in resolved_clips]
            listing.write_text("".join(lines), encoding="utf-8")
            cmd = [
                binary,
                "-y",
                "-loglevel", "error",
                "-f", "concat",
                "-safe", "0",
                "-i", str(listing),
                "-c", "copy",
                "-movflags", "+faststart",
                str(tmp_mp4),
            ]
            command_runner(cmd)
        if not tmp_mp4.is_file() or tmp_mp4.stat().st_size <= 0:
            raise RuntimeError("ffmpeg did not produce a non-empty custom reel MP4")
        tmp_mp4.replace(out_mp4)
        return out_mp4
    except Exception:
        tmp_mp4.unlink(missing_ok=True)
        raise
