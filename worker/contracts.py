"""Shared stdlib-only option contracts across `worker/`, `worker/highlight/`, and `backend/`."""

from __future__ import annotations

import math

DEFAULT_SPORT = "badminton"
WORKER_SPORTS: tuple[str, ...] = ("badminton",)

DEFAULT_DETAIL_BACKEND = "sam3"
# Web/worker runs expose open-vocabulary or pose-only backends (closed-set `yolo` requires a custom CLI --object-model).
WORKER_DETAIL_BACKENDS: tuple[str, ...] = ("sam3", "yoloe", "none")
CLI_DETAIL_BACKENDS: tuple[str, ...] = ("sam3", "yoloe", "yolo", "none")

DEFAULT_VIDEO_ENCODER = "libx264"
VIDEO_ENCODERS: tuple[str, ...] = ("libx264", "h264_nvenc", "h264_videotoolbox")
VIDEO_ENCODER_FFMPEG_FLAGS: dict[str, tuple[str, ...]] = {
    "h264_nvenc": ("-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"),
    "h264_videotoolbox": ("-c:v", "h264_videotoolbox", "-q:v", "65"),
    "libx264": ("-c:v", "libx264", "-preset", "veryfast", "-crf", "22"),
}

# Duration-proportional clip selection defaults (badminton averages ~3.5-4.5 rallies/min).
# 0 means auto-scale by video duration; explicit positive integers override directly.
DEFAULT_MAX_HIGHLIGHTS = 0
DEFAULT_HIGHLIGHT_BUDGET_S = 0.0
DEFAULT_MAX_CANDIDATE_CLIPS = 0

DEFAULT_RECOMMENDED_PER_MINUTE = 0.5
MIN_RECOMMENDED_CLIPS = 3
MAX_RECOMMENDED_CLIPS = 25
DEFAULT_RECOMMENDED_BUDGET_RATIO = 0.20
MIN_RECOMMENDED_BUDGET_S = 60.0
MAX_RECOMMENDED_BUDGET_S = 600.0

DEFAULT_CANDIDATE_CLIPS_PER_MINUTE = 4.0
MIN_CANDIDATE_CLIPS = 10
MAX_CANDIDATE_CLIPS = 120


def resolve_recommended_limits(
    duration_s: float,
    *,
    max_highlights: int | None = 0,
    highlight_budget: float | None = 0.0,
) -> tuple[int, float]:
    """Resolve effective recommended clip count and duration budget.

    `0` or `None` scales proportionally to video duration (e.g. 10 min -> 5 clips / 120s,
    20 min -> 10 clips / 240s, 30 min -> 15 clips / 360s); positive overrides are preserved.
    """
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration_s must be finite and nonnegative")
    if max_highlights is not None and max_highlights < 0:
        raise ValueError("max_highlights must be nonnegative (0 = auto)")
    if highlight_budget is not None and (not math.isfinite(highlight_budget) or highlight_budget < 0):
        raise ValueError("highlight_budget must be finite and nonnegative (0 = auto)")

    if max_highlights is None or max_highlights == 0:
        scaled = round((duration_s / 60.0) * DEFAULT_RECOMMENDED_PER_MINUTE)
        eff_count = max(MIN_RECOMMENDED_CLIPS, min(MAX_RECOMMENDED_CLIPS, scaled))
    else:
        eff_count = int(max_highlights)

    if highlight_budget is None or highlight_budget == 0.0:
        scaled_budget = float(round(duration_s * DEFAULT_RECOMMENDED_BUDGET_RATIO))
        eff_budget = max(MIN_RECOMMENDED_BUDGET_S, min(MAX_RECOMMENDED_BUDGET_S, scaled_budget))
    else:
        eff_budget = float(highlight_budget)

    return eff_count, eff_budget


def resolve_candidate_pool_limit(
    duration_s: float,
    *,
    max_candidate_clips: int = 0,
    min_required: int = 0,
    clips_per_minute: float = DEFAULT_CANDIDATE_CLIPS_PER_MINUTE,
) -> int:
    """Resolve how many candidate rally clips to export for user browsing & custom reel building.

    `0` auto-scales proportionally to match duration (~4 clips/min, clamped [10, 120]);
    `-1` exports only the recommended clips (`min_required`); positive ints set an explicit cap.
    """
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError("duration_s must be finite and nonnegative")
    if max_candidate_clips < -1:
        raise ValueError("max_candidate_clips must be -1 (recommended only), 0 (auto), or positive")
    if min_required < 0:
        raise ValueError("min_required must be nonnegative")
    if not math.isfinite(clips_per_minute) or clips_per_minute <= 0:
        raise ValueError("clips_per_minute must be finite and positive")

    if max_candidate_clips == -1:
        return int(min_required)
    if max_candidate_clips == 0:
        scaled = round((duration_s / 60.0) * clips_per_minute)
        pool = max(MIN_CANDIDATE_CLIPS, min(MAX_CANDIDATE_CLIPS, scaled))
    else:
        pool = int(max_candidate_clips)
    return max(int(min_required), pool)


def validate_vlm_pair(api_url: str | None, model: str | None) -> None:
    """Ensure VLM API URL and model are either both supplied or both omitted."""
    if bool(api_url) != bool(model):
        raise ValueError("Specify both vlm_api_url and vlm_model together")
