"""Entrypoint for the highlight-generator worker (Windows PC, Mac, GCP Spot, Tencent Spot).

Cloud / remote mode (GCP Batch, Tencent Spot, Windows PC pull agent):
  Reads INPUT_PAR_URL (or YOUTUBE_URL), RESULT_PAR_URL, and COURT_JSON_B64 (or COURT_JSON)
  from environment variables, runs highlight-detect + highlight-plays, packs all outputs
  into one uncompressed result.tar, uploads it via HTTP PUT, and exits.

Local mode (Windows PC / macOS MPS / local CUDA CLI test):
  Pass --input-file (or --youtube-url), --court-file (or --court-json), and --output-tar
  (or --output-dir) directly without any cloud credentials or PAR URLs.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, Mapping

from worker.contracts import (
    DEFAULT_DETAIL_BACKEND,
    DEFAULT_SPORT,
    DEFAULT_VIDEO_ENCODER,
    VIDEO_ENCODERS,
    WORKER_DETAIL_BACKENDS,
    WORKER_SPORTS,
    validate_vlm_pair,
)
from worker.packaging import build_result_tar, collect_output_files, validate_court_config
from worker.par_io import download_file, redact_url, upload_file, validate_par_url
from worker.youtube import DEFAULT_YTDLP_FORMAT, download_youtube_video, validate_youtube_url

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"})
_SAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9._-]+")

CommandRunner = Callable[[list[str]], None]


@dataclass(frozen=True)
class WorkerConfig:
    job_id: str
    sport: str
    device: str
    video_name: str
    detail_backend: str
    pose_model: Path
    sam_model: Path
    yoloe_model: Path | None = None
    shuttle_model: Path | None = None
    shuttle_stride: int = 0
    enable_audio: bool = True
    pose_batch_size: int = 0
    pose_tensorrt: bool = False
    video_encoder: str = DEFAULT_VIDEO_ENCODER
    vlm_api_url: str | None = None
    vlm_model: str | None = None
    vlm_api_key: str | None = None
    vlm_top_k: int = 12
    vlm_keyframes: int = 4
    vlm_weight: float = 0.5
    worker_target: str = "local"
    input_par_url: str | None = None
    youtube_url: str | None = None
    result_par_url: str | None = None
    input_file: Path | None = None
    output_tar: Path | None = None
    output_dir: Path | None = None
    court_config: dict | None = None
    ytdlp_bin: str | None = None
    ytdlp_format: str = DEFAULT_YTDLP_FORMAT
    ytdlp_cookies_file: Path | None = None
    max_highlights: int = 0
    highlight_budget: float = 0.0
    max_candidate_clips: int = 0
    motion_before: float = 12.0
    motion_after: float = 8.0
    seed_percentile: float = 95.0
    detect_max_highlights: int = 30
    detect_highlight_budget: float = 120.0
    max_detail_calls: int = 90
    pose_fps: float = 10.0
    input_width: int = 1280
    work_dir: Path | None = None
    keep_work_dir: bool = False
    allow_http: bool = False
    max_input_bytes: int | None = 4 * 1024 * 1024 * 1024  # 4 GiB safety cap


def sanitize_video_name(raw_name: str) -> str:
    """Return a safe single-component filename preserving a supported video extension."""
    base = Path(raw_name.strip()).name if raw_name.strip() else "input.mp4"
    raw_stem = Path(base).stem
    raw_ext = Path(base).suffix.lower()
    stem = _SAFE_STEM_CHARS.sub("_", raw_stem).strip("._-") or "input"
    ext = raw_ext if raw_ext in ALLOWED_VIDEO_EXTS else ".mp4"
    return f"{stem}{ext}"


def resolve_shuttle_model_path(raw: str | None, *, models_dir: Path) -> Path | None:
    """Resolve TrackNetV3 checkpoint path: auto-discover when unset, disable on empty/none/off/false."""
    if raw is not None:
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in {"none", "off", "false"}:
            return None
        return Path(cleaned)
    candidate = models_dir / "tracknetv3.pt"
    return candidate if candidate.is_file() else None


def _resolve_default_models_dir(env: Mapping[str, str]) -> Path:
    configured = env.get("HIGHLIGHT_MODELS_DIR", "").strip()
    if configured:
        return Path(configured)
    return REPO_ROOT / "models"


def _load_court_from_inputs(
    *,
    court_file: Path | None,
    court_json: str | None,
    court_json_b64: str | None,
) -> dict:
    sources = [bool(court_file), bool(court_json), bool(court_json_b64)]
    if sum(sources) == 0:
        raise ValueError("Provide court configuration via --court-file, COURT_JSON, or COURT_JSON_B64")
    if sum(sources) > 1:
        raise ValueError("Specify only one court source (--court-file, COURT_JSON, or COURT_JSON_B64)")
    if court_file is not None:
        raw_text = court_file.read_text(encoding="utf-8")
    elif court_json_b64 is not None:
        try:
            raw_text = base64.b64decode(court_json_b64, validate=True).decode("utf-8")
        except Exception as exc:
            raise ValueError("Invalid base64 in COURT_JSON_B64") from exc
    else:
        raw_text = court_json or ""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid court JSON: {exc.msg}") from exc
    return validate_court_config(parsed)


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {key}: {raw!r}") from exc


def _env_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float for {key}: {raw!r}") from exc


def parse_config(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> WorkerConfig:
    """Parse worker configuration from CLI arguments with environment variable defaults."""
    environ = os.environ if env is None else env
    models_dir = _resolve_default_models_dir(environ)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-id", default=environ.get("JOB_ID", "local"))
    parser.add_argument("--worker-target", default=environ.get("WORKER_TARGET", "local"))
    parser.add_argument("--sport", default=environ.get("SPORT", DEFAULT_SPORT), choices=list(WORKER_SPORTS))
    parser.add_argument("--device", default=environ.get("DEVICE", "cuda:0"))
    parser.add_argument("--video-name", default=environ.get("VIDEO_NAME", "input.mp4"))
    parser.add_argument("--detail-backend", default=environ.get("DETAIL_BACKEND", DEFAULT_DETAIL_BACKEND), choices=list(WORKER_DETAIL_BACKENDS))
    parser.add_argument("--pose-model", type=Path, default=Path(environ.get("POSE_MODEL", str(models_dir / "yolo11s-pose.pt"))))
    parser.add_argument("--yoloe-model", type=Path, default=Path(environ.get("YOLOE_MODEL", str(models_dir / "yoloe-11s-seg.pt"))))
    parser.add_argument("--sam-model", type=Path, default=Path(environ.get("SAM_MODEL", str(models_dir / "sam3.pt"))))
    default_shuttle_model = resolve_shuttle_model_path(environ.get("SHUTTLE_MODEL"), models_dir=models_dir)
    parser.add_argument("--shuttle-model", type=Path, default=default_shuttle_model)
    parser.add_argument(
        "--no-shuttle",
        action="store_true",
        help="disable TrackNetV3 shuttle tracking even if models/tracknetv3.pt is present",
    )
    parser.add_argument("--shuttle-stride", type=int, default=_env_int(environ, "SHUTTLE_STRIDE", 0))
    parser.add_argument(
        "--no-audio",
        action="store_true",
        default=environ.get("ENABLE_AUDIO", "true").strip().lower() in {"0", "false", "no"},
    )
    parser.add_argument("--pose-batch-size", type=int, default=_env_int(environ, "POSE_BATCH_SIZE", 0))
    parser.add_argument(
        "--pose-tensorrt",
        action="store_true",
        default=environ.get("POSE_TENSORRT", "").strip().lower() in {"1", "true", "yes"},
    )
    parser.add_argument(
        "--video-encoder",
        default=environ.get("VIDEO_ENCODER", DEFAULT_VIDEO_ENCODER),
        choices=list(VIDEO_ENCODERS),
    )
    parser.add_argument("--vlm-api-url", default=environ.get("VLM_API_URL") or None)
    parser.add_argument("--vlm-model", default=environ.get("VLM_MODEL") or None)
    parser.add_argument("--vlm-api-key", default=environ.get("VLM_API_KEY") or None)
    parser.add_argument("--vlm-top-k", type=int, default=_env_int(environ, "VLM_TOP_K", 12))
    parser.add_argument("--vlm-keyframes", type=int, default=_env_int(environ, "VLM_KEYFRAMES", 4))
    parser.add_argument("--vlm-weight", type=float, default=_env_float(environ, "VLM_WEIGHT", 0.5))

    parser.add_argument("--input-par-url", default=environ.get("INPUT_PAR_URL") or None)
    parser.add_argument("--youtube-url", default=environ.get("YOUTUBE_URL") or None)
    parser.add_argument("--result-par-url", default=environ.get("RESULT_PAR_URL") or None)
    parser.add_argument("--input-file", type=Path, default=Path(environ["INPUT_FILE"]) if environ.get("INPUT_FILE") else None)
    parser.add_argument("--output-tar", type=Path, default=Path(environ["OUTPUT_TAR"]) if environ.get("OUTPUT_TAR") else None)
    parser.add_argument("--output-dir", type=Path, default=Path(environ["OUTPUT_DIR"]) if environ.get("OUTPUT_DIR") else None)

    parser.add_argument("--ytdlp-bin", default=environ.get("YTDLP_BIN") or None)
    parser.add_argument("--ytdlp-format", default=environ.get("YTDLP_FORMAT", DEFAULT_YTDLP_FORMAT))
    parser.add_argument(
        "--ytdlp-cookies-file",
        type=Path,
        default=Path(environ["YTDLP_COOKIES_FILE"]) if environ.get("YTDLP_COOKIES_FILE") else None,
    )

    parser.add_argument("--court-file", type=Path, default=Path(environ["COURT_FILE"]) if environ.get("COURT_FILE") else None)
    parser.add_argument("--court-json", default=environ.get("COURT_JSON") or None)
    parser.add_argument("--court-json-b64", default=environ.get("COURT_JSON_B64") or None)

    parser.add_argument("--max-highlights", type=int, default=_env_int(environ, "MAX_HIGHLIGHTS", 0))
    parser.add_argument("--highlight-budget", type=float, default=_env_float(environ, "HIGHLIGHT_BUDGET", 0.0))
    parser.add_argument("--max-candidate-clips", type=int, default=_env_int(environ, "MAX_CANDIDATE_CLIPS", 0))
    parser.add_argument("--motion-before", type=float, default=_env_float(environ, "MOTION_BEFORE", 12.0))
    parser.add_argument("--motion-after", type=float, default=_env_float(environ, "MOTION_AFTER", 8.0))
    parser.add_argument("--seed-percentile", type=float, default=_env_float(environ, "SEED_PERCENTILE", 95.0))
    parser.add_argument("--detect-max-highlights", type=int, default=_env_int(environ, "DETECT_MAX_HIGHLIGHTS", 30))
    parser.add_argument("--detect-highlight-budget", type=float, default=_env_float(environ, "DETECT_HIGHLIGHT_BUDGET", 120.0))
    parser.add_argument("--max-detail-calls", type=int, default=_env_int(environ, "MAX_DETAIL_CALLS", 90))
    parser.add_argument("--pose-fps", type=float, default=_env_float(environ, "POSE_FPS", 10.0))
    parser.add_argument("--input-width", type=int, default=_env_int(environ, "INPUT_WIDTH", 1280))

    parser.add_argument("--work-dir", type=Path, default=Path(environ["WORK_DIR"]) if environ.get("WORK_DIR") else None)
    parser.add_argument("--keep-work-dir", action="store_true", default=environ.get("KEEP_WORK_DIR", "").lower() in {"1", "true", "yes"})
    parser.add_argument("--allow-http", action="store_true", default=environ.get("ALLOW_HTTP", "").lower() in {"1", "true", "yes"})

    args = parser.parse_args(argv)

    input_count = sum(bool(x) for x in (args.input_par_url, args.youtube_url, args.input_file))
    if input_count != 1:
        raise ValueError(
            "Provide exactly one input source: --input-par-url (INPUT_PAR_URL), "
            "--youtube-url (YOUTUBE_URL), or --input-file (INPUT_FILE)"
        )
    if not (args.result_par_url or args.output_tar or args.output_dir):
        raise ValueError("Provide at least one output destination: --result-par-url, --output-tar, or --output-dir")
    if args.input_par_url:
        validate_par_url(args.input_par_url, allow_http=args.allow_http)
    youtube_url: str | None = None
    youtube_id: str | None = None
    if args.youtube_url:
        youtube_url, youtube_id = validate_youtube_url(args.youtube_url)
    if args.result_par_url:
        validate_par_url(args.result_par_url, allow_http=args.allow_http)

    if args.max_highlights < 0 or not math.isfinite(args.highlight_budget) or args.highlight_budget < 0:
        raise ValueError("--max-highlights and --highlight-budget must be nonnegative (0 = auto)")
    if args.max_candidate_clips < -1:
        raise ValueError("--max-candidate-clips must be -1 (recommended only), 0 (auto), or positive")
    if not all(math.isfinite(v) and v > 0 for v in (args.motion_before, args.motion_after, args.pose_fps)):
        raise ValueError("--motion-before, --motion-after, and --pose-fps must be finite and positive")
    if not math.isfinite(args.seed_percentile) or not 50.0 <= args.seed_percentile < 100.0:
        raise ValueError("--seed-percentile must be in [50, 100)")
    if args.input_width < 32 or args.input_width % 32:
        raise ValueError("--input-width must be a positive multiple of 32")
    if args.detect_max_highlights < 0 or args.max_detail_calls < 0 or args.detect_highlight_budget < 0:
        raise ValueError("Detection counts and budgets must be nonnegative")
    if args.shuttle_stride < 0 or args.pose_batch_size < 0:
        raise ValueError("--shuttle-stride and --pose-batch-size must be nonnegative")
    validate_vlm_pair(args.vlm_api_url, args.vlm_model)
    if not 1 <= args.vlm_top_k <= 30 or not 1 <= args.vlm_keyframes <= 6:
        raise ValueError("--vlm-top-k must be in [1, 30] and --vlm-keyframes in [1, 6]")
    if not math.isfinite(args.vlm_weight) or not 0.0 <= args.vlm_weight <= 1.0:
        raise ValueError("--vlm-weight must be in [0, 1]")

    court_config = _load_court_from_inputs(
        court_file=args.court_file,
        court_json=args.court_json,
        court_json_b64=args.court_json_b64,
    )

    if args.input_file and args.video_name == "input.mp4":
        raw_video_name = args.input_file.name
    elif youtube_id and args.video_name == "input.mp4":
        raw_video_name = f"{youtube_id}.mp4"
    else:
        raw_video_name = args.video_name
    video_name = sanitize_video_name(raw_video_name)

    return WorkerConfig(
        job_id=args.job_id.strip() or "local",
        worker_target=args.worker_target.strip() or "local",
        sport=args.sport,
        device=args.device,
        video_name=video_name,
        detail_backend=args.detail_backend,
        pose_model=args.pose_model,
        yoloe_model=args.yoloe_model,
        sam_model=args.sam_model,
        shuttle_model=None if args.no_shuttle else args.shuttle_model,
        shuttle_stride=args.shuttle_stride,
        enable_audio=not args.no_audio,
        pose_batch_size=args.pose_batch_size,
        pose_tensorrt=args.pose_tensorrt,
        video_encoder=args.video_encoder,
        vlm_api_url=args.vlm_api_url,
        vlm_model=args.vlm_model,
        vlm_api_key=args.vlm_api_key,
        vlm_top_k=args.vlm_top_k,
        vlm_keyframes=args.vlm_keyframes,
        vlm_weight=args.vlm_weight,
        input_par_url=args.input_par_url,
        youtube_url=youtube_url,
        result_par_url=args.result_par_url,
        input_file=args.input_file,
        output_tar=args.output_tar,
        output_dir=args.output_dir,
        court_config=court_config,
        ytdlp_bin=args.ytdlp_bin,
        ytdlp_format=args.ytdlp_format,
        ytdlp_cookies_file=args.ytdlp_cookies_file,
        max_highlights=args.max_highlights,
        highlight_budget=args.highlight_budget,
        max_candidate_clips=args.max_candidate_clips,
        motion_before=args.motion_before,
        motion_after=args.motion_after,
        seed_percentile=args.seed_percentile,
        detect_max_highlights=args.detect_max_highlights,
        detect_highlight_budget=args.detect_highlight_budget,
        max_detail_calls=args.max_detail_calls,
        pose_fps=args.pose_fps,
        input_width=args.input_width,
        work_dir=args.work_dir,
        keep_work_dir=args.keep_work_dir,
        allow_http=args.allow_http,
    )


def require_local_checkpoints(config: WorkerConfig) -> None:
    """Verify required model checkpoints exist before downloading video or running GPU work."""
    if not config.pose_model.is_file():
        raise FileNotFoundError(f"Pose checkpoint not found: {config.pose_model}")
    details_enabled = (
        config.max_detail_calls > 0
        and config.detect_max_highlights > 0
        and config.detect_highlight_budget > 0
    )
    if config.detail_backend == "yoloe" and details_enabled:
        yoloe_path = config.yoloe_model or (config.pose_model.parent / "yoloe-11s-seg.pt")
        if not yoloe_path.is_file():
            raise FileNotFoundError(f"YOLOE checkpoint not found: {yoloe_path}")
    if config.detail_backend == "sam3" and details_enabled and not config.sam_model.is_file():
        raise FileNotFoundError(f"SAM 3 checkpoint not found: {config.sam_model}")
    if config.shuttle_model is not None and not config.shuttle_model.is_file():
        raise FileNotFoundError(f"TrackNetV3 shuttle checkpoint not found: {config.shuttle_model}")


def build_detect_command(
    config: WorkerConfig,
    *,
    video_path: Path,
    court_path: Path,
    detect_dir: Path,
    python_executable: str | None = None,
) -> list[str]:
    """Construct the `worker.highlight.detect` command for badminton pose + detail + optional TrackNetV3."""
    py = python_executable or sys.executable
    cmd = [
        py, "-m", "worker.highlight.detect",
        str(video_path),
        "--sport", config.sport,
        "--device", config.device,
        "--model", str(config.pose_model),
        "--pose-fps", str(config.pose_fps),
        "--input-width", str(config.input_width),
        "--court", str(court_path),
        "--detail-backend", config.detail_backend,
        "--max-highlights", str(config.detect_max_highlights),
        "--highlight-budget", str(config.detect_highlight_budget),
        "--max-detail-calls", str(config.max_detail_calls),
        "--out-dir", str(detect_dir),
        "--no-clips",
        "--no-overlay",
    ]
    if config.pose_batch_size > 0:
        cmd.extend(["--batch-size", str(config.pose_batch_size)])
    if config.pose_tensorrt:
        cmd.append("--tensorrt")
    if config.detail_backend == "yoloe":
        yoloe_path = config.yoloe_model or (config.pose_model.parent / "yoloe-11s-seg.pt")
        cmd.extend(["--yoloe-model", str(yoloe_path)])
    elif config.detail_backend == "sam3":
        cmd.extend(["--sam-model", str(config.sam_model)])
    if config.shuttle_model is not None:
        cmd.extend(["--shuttle-model", str(config.shuttle_model), "--shuttle-stride", str(config.shuttle_stride)])
    return cmd


def build_plays_command(
    config: WorkerConfig,
    *,
    video_path: Path,
    court_path: Path,
    detect_dir: Path,
    plays_dir: Path,
    python_executable: str | None = None,
) -> list[str]:
    """Construct the `worker.highlight.plays --motion-seeds --reel` command from cached detect outputs."""
    py = python_executable or sys.executable
    stem = video_path.stem
    poses_path = detect_dir / f"{stem}_poses.npz"
    highlights_path = detect_dir / f"{stem}_highlights.json"
    shuttle_path = detect_dir / f"{stem}_shuttle.json"
    cmd = [
        py, "-m", "worker.highlight.plays",
        str(video_path),
        "--sport", config.sport,
        "--motion-seeds",
        "--poses", str(poses_path),
        "--court", str(court_path),
        "--motion-before", str(config.motion_before),
        "--motion-after", str(config.motion_after),
        "--seed-percentile", str(config.seed_percentile),
        "--max-highlights", str(config.max_highlights),
        "--highlight-budget", str(config.highlight_budget),
        "--max-candidate-clips", str(config.max_candidate_clips),
        "--out-dir", str(plays_dir),
        "--reel",
    ]
    if config.detail_backend in {"yoloe", "sam3"} and highlights_path.is_file():
        cmd.extend(["--sam-evidence", str(highlights_path)])
    if shuttle_path.is_file():
        cmd.extend(["--shuttle-evidence", str(shuttle_path)])
    if not config.enable_audio:
        cmd.append("--no-audio")
    if config.video_encoder != "libx264":
        cmd.extend(["--video-encoder", config.video_encoder])
    if config.vlm_api_url and config.vlm_model:
        # API key stays in VLM_API_KEY env var rather than CLI argv so logs never expose it.
        cmd.extend([
            "--vlm-api-url", config.vlm_api_url,
            "--vlm-model", config.vlm_model,
            "--vlm-top-k", str(config.vlm_top_k),
            "--vlm-keyframes", str(config.vlm_keyframes),
            "--vlm-weight", str(config.vlm_weight),
        ])
    return cmd


def resolve_worker_python(
    python_executable: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    current_prefix: str | None = None,
    current_executable: str | None = None,
) -> str:
    """Resolve the Python interpreter used to run GPU inference subprocesses.

    When invoked from `backend/.venv` (which intentionally excludes PyTorch/OpenCV),
    automatically switch to the repository root `.venv` interpreter if present so
    `target=local` runs cleanly without breaking backend boundary isolation.
    """
    if python_executable is not None and str(python_executable).strip():
        return str(python_executable).strip()
    environ = os.environ if env is None else env
    from_env = environ.get("LOCAL_WORKER_PYTHON", "").strip()
    if from_env:
        return from_env

    root = (repo_root or REPO_ROOT).resolve()
    root_venv = root / ".venv"
    prefix_path = Path(current_prefix if current_prefix is not None else sys.prefix).resolve()
    fallback_exe = current_executable if current_executable is not None else sys.executable
    if prefix_path != root_venv.resolve():
        for rel in (Path("bin") / "python", Path("Scripts") / "python.exe"):
            candidate = root_venv / rel
            if candidate.is_file():
                # Keep the venv entrypoint path (do not resolve symlinks) so Python loads `.venv/pyvenv.cfg`.
                return str(candidate)
    return fallback_exe


def _default_run_command(cmd: list[str]) -> None:
    print(f"[worker] exec: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if repo_str not in parts:
        env["PYTHONPATH"] = os.pathsep.join([repo_str, *parts]) if parts else repo_str
    subprocess.run(cmd, env=env, check=True)


def run_job(
    config: WorkerConfig,
    *,
    command_runner: CommandRunner = _default_run_command,
    verify_checkpoints: bool = True,
    python_executable: str | Path | None = None,
) -> dict:
    """Execute one complete highlight extraction job and return the worker manifest."""
    if verify_checkpoints:
        require_local_checkpoints(config)

    created_temp = config.work_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix=f"highlight-{config.job_id}-")) if created_temp else config.work_dir
    assert work_dir is not None
    work_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    overall_start = time.perf_counter()

    try:
        court_path = work_dir / "court.json"
        court_path.write_text(json.dumps(config.court_config, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        video_path = work_dir / config.video_name
        t0 = time.perf_counter()
        if config.input_par_url:
            source_kind = "par"
            print(f"[worker] job={config.job_id} downloading input from {redact_url(config.input_par_url)}", flush=True)
            size = download_file(
                config.input_par_url,
                video_path,
                max_bytes=config.max_input_bytes,
                allow_http=config.allow_http,
            )
            print(f"[worker] job={config.job_id} downloaded {size} bytes", flush=True)
        elif config.youtube_url:
            source_kind = "youtube"
            print(f"[worker] job={config.job_id} downloading YouTube video {config.youtube_url}", flush=True)
            size = download_youtube_video(
                config.youtube_url,
                video_path,
                ytdlp_bin=config.ytdlp_bin,
                format_selector=config.ytdlp_format,
                cookies_file=config.ytdlp_cookies_file,
                max_bytes=config.max_input_bytes,
                command_runner=command_runner,
            )
            print(f"[worker] job={config.job_id} downloaded YouTube video ({size} bytes)", flush=True)
        else:
            source_kind = "file"
            assert config.input_file is not None
            if not config.input_file.is_file():
                raise FileNotFoundError(f"Input video not found: {config.input_file}")
            # Local mode reads the source video directly to avoid copying multi-GB files
            # and to keep *_poses.npz source identity aligned with the original path.
            video_path = config.input_file.resolve()
        timings["input_stage_s"] = time.perf_counter() - t0

        detect_dir = work_dir / "detect"
        plays_dir = work_dir / "plays"
        detect_dir.mkdir(parents=True, exist_ok=True)
        plays_dir.mkdir(parents=True, exist_ok=True)

        worker_python = resolve_worker_python(python_executable)

        t0 = time.perf_counter()
        detect_cmd = build_detect_command(
            config,
            video_path=video_path,
            court_path=court_path,
            detect_dir=detect_dir,
            python_executable=worker_python,
        )
        command_runner(detect_cmd)
        timings["detect_stage_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        plays_cmd = build_plays_command(
            config,
            video_path=video_path,
            court_path=court_path,
            detect_dir=detect_dir,
            plays_dir=plays_dir,
            python_executable=worker_python,
        )
        prev_vlm_key = os.environ.get("VLM_API_KEY")
        if config.vlm_api_key is not None:
            os.environ["VLM_API_KEY"] = config.vlm_api_key
        try:
            command_runner(plays_cmd)
        finally:
            if config.vlm_api_key is not None:
                if prev_vlm_key is None:
                    os.environ.pop("VLM_API_KEY", None)
                else:
                    os.environ["VLM_API_KEY"] = prev_vlm_key
        timings["plays_stage_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        members, summary = collect_output_files(
            video_stem=video_path.stem,
            court_path=court_path,
            detect_dir=detect_dir,
            plays_dir=plays_dir,
        )
        summary["worker_target"] = config.worker_target
        summary["source_kind"] = source_kind
        tar_path = config.output_tar if config.output_tar is not None else work_dir / "result.tar"
        manifest_path = work_dir / "worker_manifest.json"
        timings["collect_stage_s"] = time.perf_counter() - t0
        timings["total_before_tar_s"] = time.perf_counter() - overall_start
        tar_start = time.perf_counter()
        manifest = build_result_tar(
            tar_path=tar_path,
            job_id=config.job_id,
            sport=config.sport,
            video_name=video_path.name,
            device=config.device,
            detail_backend=config.detail_backend,
            timings_s=timings,
            members=members,
            summary=summary,
            manifest_path=manifest_path,
        )
        tar_s = time.perf_counter() - tar_start
        print(
            f"[worker] job={config.job_id} packaged {tar_path.name} ({tar_path.stat().st_size} bytes, "
            f"{summary['selected_unit_count']} selected unit(s)) in {tar_s:.2f}s",
            flush=True,
        )

        if config.output_dir is not None:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest_path, config.output_dir / "worker_manifest.json")
            for arcname, src in members:
                target = config.output_dir / arcname
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)

        if config.result_par_url:
            t0 = time.perf_counter()
            print(f"[worker] job={config.job_id} uploading result.tar to {redact_url(config.result_par_url)}", flush=True)
            uploaded = upload_file(tar_path, config.result_par_url, allow_http=config.allow_http)
            upload_s = time.perf_counter() - t0
            print(f"[worker] job={config.job_id} uploaded {uploaded} bytes in {upload_s:.2f}s", flush=True)

        return manifest
    finally:
        if created_temp and not config.keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    try:
        config = parse_config(argv)
        run_job(config)
    except Exception as exc:
        print(f"[worker] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
