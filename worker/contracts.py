"""Shared stdlib-only option contracts across `worker/`, `worker/highlight/`, and `backend/`."""

from __future__ import annotations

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


def validate_vlm_pair(api_url: str | None, model: str | None) -> None:
    """Ensure VLM API URL and model are either both supplied or both omitted."""
    if bool(api_url) != bool(model):
        raise ValueError("Specify both vlm_api_url and vlm_model together")
