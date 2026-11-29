"""Safe YouTube download helper for local, Windows PC, and cloud worker runs."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
from typing import Callable
import urllib.parse

ALLOWED_YOUTUBE_HOSTS = frozenset({
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "music.youtube.com",
})

# Prefer H.264/VP9 up to 1080p and avoid AV1 so NVIDIA T4 (Tencent GN7), L4 (GCP),
# RTX 4060 Ti (Windows PC), and OpenCV frame seeking all work consistently.
DEFAULT_YTDLP_FORMAT = (
    "bestvideo[height<=1080][vcodec!*=av01][ext=mp4]+bestaudio[ext=m4a]/"
    "bestvideo[height<=1080][vcodec!*=av01]+bestaudio/"
    "best[height<=1080][vcodec!*=av01]/best[height<=1080]/best"
)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")

CommandRunner = Callable[[list[str]], None]


class YoutubeDownloadError(RuntimeError):
    """Raised when validating or downloading a YouTube URL fails."""


def extract_youtube_id(parsed: urllib.parse.SplitResult) -> str | None:
    """Extract a safe YouTube video ID from common watch/shorts/youtu.be URLs."""
    host = (parsed.hostname or "").lower()
    parts = [part for part in parsed.path.split("/") if part]
    candidate: str | None = None
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif parts and parts[0] == "watch":
        query = urllib.parse.parse_qs(parsed.query)
        values = query.get("v")
        if values:
            candidate = values[0]
    elif len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
        candidate = parts[1]
    if candidate and _VIDEO_ID_RE.match(candidate):
        return candidate
    return None


def validate_youtube_url(url: str) -> tuple[str, str | None]:
    """Validate that a URL is an HTTPS YouTube URL without CLI injection risk."""
    cleaned = url.strip()
    if not cleaned or cleaned.startswith("-") or any(ch.isspace() for ch in cleaned):
        raise ValueError("Invalid YouTube URL")
    parsed = urllib.parse.urlsplit(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_YOUTUBE_HOSTS:
        raise ValueError(f"YouTube URL must use HTTPS on a youtube.com/youtu.be host, got {host or parsed.scheme!r}")
    if not parsed.path or parsed.path == "/":
        raise ValueError("YouTube URL is missing a video path")
    return cleaned, extract_youtube_id(parsed)


def resolve_ytdlp_command(ytdlp_bin: str | None = None) -> list[str]:
    """Locate yt-dlp directly on PATH, or fall back to `uvx yt-dlp`."""
    if ytdlp_bin:
        return [ytdlp_bin]
    found = shutil.which("yt-dlp")
    if found:
        return [found]
    uvx = shutil.which("uvx")
    if uvx:
        return [uvx, "yt-dlp"]
    raise FileNotFoundError("yt-dlp was not found on PATH and uvx is unavailable; install yt-dlp or uv")


def resolve_ffmpeg_location() -> str | None:
    """Return system ffmpeg or the bundled imageio-ffmpeg binary for yt-dlp muxing."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def build_ytdlp_command(
    url: str,
    dest: Path,
    *,
    ytdlp_cmd: list[str],
    format_selector: str = DEFAULT_YTDLP_FORMAT,
    cookies_file: Path | None = None,
    ffmpeg_location: str | None = None,
) -> list[str]:
    """Build a safe single-video yt-dlp invocation writing to `dest`."""
    cleaned, _ = validate_youtube_url(url)
    cmd = [
        *ytdlp_cmd,
        "--no-playlist",
        "--no-progress",
        "--merge-output-format", "mp4",
        "-f", format_selector,
        "-o", str(dest),
    ]
    if ffmpeg_location:
        cmd.extend(["--ffmpeg-location", ffmpeg_location])
    if cookies_file is not None:
        if not cookies_file.is_file():
            raise FileNotFoundError(f"yt-dlp cookies file not found: {cookies_file}")
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.extend(["--", cleaned])
    return cmd


def _default_run(cmd: list[str]) -> None:
    print(f"[worker] exec: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def download_youtube_video(
    url: str,
    dest: Path,
    *,
    ytdlp_bin: str | None = None,
    format_selector: str = DEFAULT_YTDLP_FORMAT,
    cookies_file: Path | None = None,
    max_bytes: int | None = None,
    command_runner: CommandRunner = _default_run,
) -> int:
    """Download a single YouTube video into `dest` (.mp4) and return its byte size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ytdlp_cmd = resolve_ytdlp_command(ytdlp_bin)
    ffmpeg_loc = resolve_ffmpeg_location()
    cmd = build_ytdlp_command(
        url,
        dest,
        ytdlp_cmd=ytdlp_cmd,
        format_selector=format_selector,
        cookies_file=cookies_file,
        ffmpeg_location=ffmpeg_loc,
    )
    try:
        command_runner(cmd)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise YoutubeDownloadError(f"yt-dlp failed to download YouTube video: {exc}") from exc

    if not dest.is_file():
        # yt-dlp sometimes appends `.mp4` when merging streams if template lacks it
        alt = dest.with_suffix(dest.suffix + ".mp4")
        if alt.is_file():
            alt.replace(dest)
    if not dest.is_file():
        raise YoutubeDownloadError(f"yt-dlp finished without creating expected file: {dest.name}")

    size = dest.stat().st_size
    if size == 0:
        dest.unlink(missing_ok=True)
        raise YoutubeDownloadError("Downloaded YouTube video is empty")
    if max_bytes is not None and size > max_bytes:
        dest.unlink(missing_ok=True)
        raise YoutubeDownloadError(f"Downloaded YouTube video exceeds max size ({size} > {max_bytes} bytes)")
    return size
