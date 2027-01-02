"""Repository protocol and in-memory implementation for fast unit tests."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import threading
from typing import Any, Callable, Protocol

from app.models import ACTIVE_JOB_STATUSES, RUNNING_JOB_STATUSES, JobRecord, JobStatus, WorkerHeartbeatRecord, utcnow


def apply_candidate_annotations(
    publish_result: dict[str, Any] | None,
    updates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate and apply `hidden` / `label` annotations onto published candidate metadata."""
    if not updates:
        raise ValueError("Provide at least one candidate annotation update")
    updated_result = deepcopy(publish_result or {})
    candidates = updated_result.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Job has no published candidate clips available to annotate")

    by_id = {str(c.get("id")): c for c in candidates if isinstance(c, dict) and c.get("id")}
    missing = [cid for cid in updates if cid not in by_id]
    if missing:
        raise ValueError(f"Unknown candidate clip id(s): {', '.join(missing)}")

    for cid, patch in updates.items():
        cand = by_id[cid]
        if "hidden" in patch and patch["hidden"] is not None:
            cand["hidden"] = bool(patch["hidden"])
        if "label" in patch and patch["label"] is not None:
            cand["label"] = str(patch["label"]).strip()[:80]
    return updated_result


class JobRepository(Protocol):
    def init_schema(self) -> None: ...

    def close(self) -> None: ...

    def create_job(self, job: JobRecord) -> JobRecord: ...

    def get_job(self, job_id: str) -> JobRecord | None: ...

    def list_jobs(self, *, requester_email: str | None = None, limit: int = 50) -> list[JobRecord]: ...

    def update_job(self, job_id: str, **fields: Any) -> JobRecord: ...

    def upsert_custom_reel(self, job_id: str, reel_entry: dict[str, Any], *, max_items: int = 20) -> JobRecord: ...

    def update_candidate_annotations(self, job_id: str, updates: dict[str, dict[str, Any]]) -> JobRecord: ...

    def count_active_jobs(self) -> int: ...

    def count_running_jobs(self, *, targets: tuple[str, ...] | None = None) -> int: ...

    def count_queued_jobs(self) -> int: ...

    def count_jobs_since(self, since: datetime) -> int: ...

    def count_started_jobs_since(self, since: datetime) -> int: ...

    def claim_next_pending_job(
        self,
        *,
        allowed_requested_targets: tuple[str, ...],
        assigned_target: str,
        worker_id: str | None = None,
        auto_grace_s: float = 0.0,
        retry_backoff_s: float = 0.0,
        now: datetime | None = None,
    ) -> JobRecord | None: ...

    def reclaim_stale_dispatching_jobs(self, *, max_age_s: float = 120.0, now: datetime | None = None) -> int: ...

    def upsert_heartbeat(
        self,
        worker_id: str,
        *,
        target: str,
        device: str,
        gpu_name: str = "",
        platform: str = "",
        now: datetime | None = None,
    ) -> WorkerHeartbeatRecord: ...

    def list_heartbeats(self, *, target: str | None = None) -> list[WorkerHeartbeatRecord]: ...

    def has_online_worker(self, target: str, *, ttl_s: float, now: datetime | None = None) -> bool: ...


class InMemoryJobRepository:
    """In-memory JobRepository mirroring PostgreSQL semantics for unit tests."""

    def __init__(self, *, clock: Callable[[], datetime] = utcnow) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._heartbeats: dict[str, WorkerHeartbeatRecord] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def init_schema(self) -> None:
        return

    def close(self) -> None:
        return

    def create_job(self, job: JobRecord) -> JobRecord:
        if job.id in self._jobs:
            raise ValueError(f"Duplicate job id: {job.id}")
        stored = deepcopy(job)
        self._jobs[job.id] = stored
        return deepcopy(stored)

    def get_job(self, job_id: str) -> JobRecord | None:
        found = self._jobs.get(job_id)
        return deepcopy(found) if found is not None else None

    def list_jobs(self, *, requester_email: str | None = None, limit: int = 50) -> list[JobRecord]:
        items = list(self._jobs.values())
        if requester_email is not None:
            target = requester_email.lower()
            items = [j for j in items if j.requester_email.lower() == target]
        items.sort(key=lambda j: j.created_at, reverse=True)
        return [deepcopy(j) for j in items[:limit]]

    def update_job(self, job_id: str, **fields: Any) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            for key, value in fields.items():
                if not hasattr(job, key):
                    raise AttributeError(f"Unknown JobRecord field: {key}")
                if key == "status" and not isinstance(value, JobStatus):
                    value = JobStatus(value)
                setattr(job, key, deepcopy(value))
            job.updated_at = self._clock()
            return deepcopy(job)

    def upsert_custom_reel(self, job_id: str, reel_entry: dict[str, Any], *, max_items: int = 20) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            updated_result = dict(job.publish_result or {})
            existing = [
                item
                for item in (updated_result.get("custom_reels") or [])
                if isinstance(item, dict) and item.get("id") != reel_entry.get("id")
            ]
            existing.insert(0, deepcopy(reel_entry))
            updated_result["custom_reels"] = existing[:max_items]
            job.publish_result = updated_result
            job.updated_at = utcnow()
            return deepcopy(job)

    def update_candidate_annotations(self, job_id: str, updates: dict[str, dict[str, Any]]) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Job not found: {job_id}")
            job.publish_result = apply_candidate_annotations(job.publish_result, updates)
            job.updated_at = self._clock()
            return deepcopy(job)

    def count_active_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status in ACTIVE_JOB_STATUSES)

    def count_running_jobs(self, *, targets: tuple[str, ...] | None = None) -> int:
        if targets is None:
            return sum(1 for j in self._jobs.values() if j.status in RUNNING_JOB_STATUSES)
        allowed = set(targets)
        return sum(
            1
            for j in self._jobs.values()
            if j.status in RUNNING_JOB_STATUSES and j.assigned_target in allowed
        )

    def count_queued_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == JobStatus.QUEUED)

    def count_jobs_since(self, since: datetime) -> int:
        return sum(1 for j in self._jobs.values() if j.created_at >= since)

    def count_started_jobs_since(self, since: datetime) -> int:
        draft_statuses = {JobStatus.CREATED, JobStatus.UPLOADED, JobStatus.PREVIEW_READY}
        return sum(
            1
            for j in self._jobs.values()
            if j.created_at >= since and j.status not in draft_statuses
        )

    def claim_next_pending_job(
        self,
        *,
        allowed_requested_targets: tuple[str, ...],
        assigned_target: str,
        worker_id: str | None = None,
        auto_grace_s: float = 0.0,
        retry_backoff_s: float = 0.0,
        now: datetime | None = None,
    ) -> JobRecord | None:
        if not allowed_requested_targets:
            return None
        ts = now or self._clock()
        auto_cutoff = ts - timedelta(seconds=max(0.0, auto_grace_s))
        backoff_cutoff = ts - timedelta(seconds=max(0.0, retry_backoff_s))
        allowed = set(allowed_requested_targets)

        with self._lock:
            candidates: list[JobRecord] = []
            for j in self._jobs.values():
                if j.status != JobStatus.QUEUED or j.assigned_target is not None:
                    continue
                if j.requested_target not in allowed:
                    continue
                if j.requested_target == "auto" and auto_grace_s > 0.0 and j.updated_at > auto_cutoff:
                    continue
                if retry_backoff_s > 0.0 and j.dispatch_attempts and j.updated_at > backoff_cutoff:
                    continue
                candidates.append(j)
            if not candidates:
                return None
            candidates.sort(key=lambda j: j.created_at)
            chosen = candidates[0]
            chosen.status = JobStatus.RUNNING
            chosen.assigned_target = assigned_target
            chosen.assigned_worker_id = worker_id
            chosen.worker_env = None
            chosen.updated_at = ts
            return deepcopy(chosen)

    def reclaim_stale_dispatching_jobs(self, *, max_age_s: float = 120.0, now: datetime | None = None) -> int:
        ts = now or self._clock()
        cutoff = ts - timedelta(seconds=max(0.0, max_age_s))
        reclaimed = 0
        with self._lock:
            for j in self._jobs.values():
                if (
                    j.status == JobStatus.RUNNING
                    and j.assigned_target == "cloud_dispatching"
                    and j.updated_at <= cutoff
                ):
                    j.status = JobStatus.QUEUED
                    j.assigned_target = None
                    j.assigned_worker_id = None
                    j.remote_job_ref = None
                    j.worker_env = None
                    j.updated_at = ts
                    reclaimed += 1
        return reclaimed

    def upsert_heartbeat(
        self,
        worker_id: str,
        *,
        target: str,
        device: str,
        gpu_name: str = "",
        platform: str = "",
        now: datetime | None = None,
    ) -> WorkerHeartbeatRecord:
        ts = now or utcnow()
        rec = WorkerHeartbeatRecord(
            worker_id=worker_id,
            target=target,
            device=device,
            gpu_name=gpu_name,
            platform=platform,
            last_seen_at=ts,
        )
        self._heartbeats[worker_id] = rec
        return rec

    def list_heartbeats(self, *, target: str | None = None) -> list[WorkerHeartbeatRecord]:
        items = list(self._heartbeats.values())
        if target is not None:
            items = [h for h in items if h.target == target]
        items.sort(key=lambda h: h.last_seen_at, reverse=True)
        return items

    def has_online_worker(self, target: str, *, ttl_s: float, now: datetime | None = None) -> bool:
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(seconds=ttl_s)
        return any(h.target == target and h.last_seen_at >= cutoff for h in self._heartbeats.values())
