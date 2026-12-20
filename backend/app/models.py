"""Domain models and API schemas for the highlight-generator backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from worker.contracts import DEFAULT_DETAIL_BACKEND, DEFAULT_SPORT  # noqa: E402


class JobStatus(StrEnum):
    CREATED = "CREATED"
    UPLOADED = "UPLOADED"
    PREVIEW_READY = "PREVIEW_READY"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PUBLISHING = "PUBLISHING"
    DONE = "DONE"
    FAILED = "FAILED"


ACTIVE_JOB_STATUSES = frozenset({
    JobStatus.QUEUED,
    JobStatus.RUNNING,
    JobStatus.PUBLISHING,
})

RUNNING_JOB_STATUSES = frozenset({
    JobStatus.RUNNING,
    JobStatus.PUBLISHING,
})


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobRecord:
    id: str
    requester_email: str
    title: str
    source_type: str  # upload | youtube
    video_name: str
    sport: str = DEFAULT_SPORT
    detail_backend: str = DEFAULT_DETAIL_BACKEND
    requested_target: str = "auto"
    assigned_target: str | None = None
    assigned_worker_id: str | None = None
    remote_job_ref: str | None = None
    status: JobStatus = JobStatus.CREATED
    source_youtube_url: str | None = None
    storage_input_key: str | None = None
    storage_result_key: str | None = None
    preview_path: str | None = None
    court_json: dict[str, Any] | None = None
    start_params: dict[str, Any] | None = None
    worker_env: dict[str, str] | None = None
    dispatch_attempts: list[list[str]] = field(default_factory=list)
    manifest_json: dict[str, Any] | None = None
    publish_result: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize a job safely for browser responses (never includes worker_env or PAR tokens)."""
        return {
            "id": self.id,
            "requester_email": self.requester_email,
            "title": self.title,
            "source_type": self.source_type,
            "source_youtube_url": self.source_youtube_url,
            "video_name": self.video_name,
            "sport": self.sport,
            "detail_backend": self.detail_backend,
            "requested_target": self.requested_target,
            "assigned_target": None if self.assigned_target == "cloud_dispatching" else self.assigned_target,
            "assigned_worker_id": self.assigned_worker_id,
            "status": str(self.status),
            "has_preview": bool(self.preview_path),
            "court": self.court_json,
            "dispatch_attempts": self.dispatch_attempts,
            "manifest": self.manifest_json,
            "result": self.publish_result,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(frozen=True)
class WorkerHeartbeatRecord:
    worker_id: str
    target: str
    device: str
    gpu_name: str
    platform: str
    last_seen_at: datetime

    def to_public_dict(self, *, online: bool) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "target": self.target,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "platform": self.platform,
            "last_seen_at": self.last_seen_at.isoformat(),
            "online": online,
        }


@dataclass(frozen=True)
class UserSession:
    email: str
    name: str
    is_owner: bool
