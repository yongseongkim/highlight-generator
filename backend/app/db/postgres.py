"""PostgreSQL implementation of JobRepository using psycopg v3 + connection pool."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.db.repository import apply_candidate_annotations
from app.models import ACTIVE_JOB_STATUSES, RUNNING_JOB_STATUSES, JobRecord, JobStatus, WorkerHeartbeatRecord

SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")

_UPDATABLE_COLUMNS = frozenset({
    "title",
    "source_youtube_url",
    "video_name",
    "sport",
    "detail_backend",
    "requested_target",
    "assigned_target",
    "assigned_worker_id",
    "remote_job_ref",
    "status",
    "storage_input_key",
    "storage_result_key",
    "preview_path",
    "court_json",
    "start_params",
    "worker_env",
    "dispatch_attempts",
    "manifest_json",
    "publish_result",
    "error_message",
})

_JSONB_COLUMNS = frozenset({
    "court_json",
    "start_params",
    "worker_env",
    "dispatch_attempts",
    "manifest_json",
    "publish_result",
})

_SELECT_JOB_COLUMNS = (
    "id, requester_email, title, source_type, source_youtube_url, video_name, "
    "sport, detail_backend, requested_target, assigned_target, assigned_worker_id, "
    "remote_job_ref, status, storage_input_key, storage_result_key, preview_path, "
    "court_json, start_params, worker_env, dispatch_attempts, manifest_json, publish_result, "
    "error_message, created_at, updated_at"
)


def _row_to_job(row: tuple[Any, ...]) -> JobRecord:
    return JobRecord(
        id=row[0],
        requester_email=row[1],
        title=row[2],
        source_type=row[3],
        source_youtube_url=row[4],
        video_name=row[5],
        sport=row[6],
        detail_backend=row[7],
        requested_target=row[8],
        assigned_target=row[9],
        assigned_worker_id=row[10],
        remote_job_ref=row[11],
        status=JobStatus(row[12]),
        storage_input_key=row[13],
        storage_result_key=row[14],
        preview_path=row[15],
        court_json=row[16],
        start_params=row[17],
        worker_env=row[18],
        dispatch_attempts=row[19] or [],
        manifest_json=row[20],
        publish_result=row[21],
        error_message=row[22],
        created_at=row[23],
        updated_at=row[24],
    )


def _wrap_jsonb(value: Any) -> Any:
    if value is None:
        return None
    from psycopg.types.json import Jsonb

    return Jsonb(value)


class PostgresJobRepository:
    """PostgreSQL-backed job & worker-heartbeat store with SKIP LOCKED atomic claiming."""

    def __init__(self, database_url: str, *, pool: Any | None = None, min_size: int = 1, max_size: int = 8) -> None:
        self.database_url = database_url
        if pool is not None:
            self._pool = pool
            self._owns_pool = False
        else:
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(conninfo=database_url, min_size=min_size, max_size=max_size, open=True)
            self._owns_pool = True

    def init_schema(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def close(self) -> None:
        if self._owns_pool:
            self._pool.close()

    def create_job(self, job: JobRecord) -> JobRecord:
        sql = f"""
            INSERT INTO jobs (
                id, requester_email, title, source_type, source_youtube_url, video_name,
                sport, detail_backend, requested_target, assigned_target, assigned_worker_id,
                remote_job_ref, status, storage_input_key, storage_result_key, preview_path,
                court_json, start_params, worker_env, dispatch_attempts, manifest_json, publish_result,
                error_message, created_at, updated_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s
            )
            RETURNING {_SELECT_JOB_COLUMNS}
        """
        params = (
            job.id,
            job.requester_email,
            job.title,
            job.source_type,
            job.source_youtube_url,
            job.video_name,
            job.sport,
            job.detail_backend,
            job.requested_target,
            job.assigned_target,
            job.assigned_worker_id,
            job.remote_job_ref,
            str(job.status),
            job.storage_input_key,
            job.storage_result_key,
            job.preview_path,
            _wrap_jsonb(job.court_json),
            _wrap_jsonb(job.start_params),
            _wrap_jsonb(job.worker_env),
            _wrap_jsonb(job.dispatch_attempts),
            _wrap_jsonb(job.manifest_json),
            _wrap_jsonb(job.publish_result),
            job.error_message,
            job.created_at,
            job.updated_at,
        )
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
            conn.commit()
        assert row is not None
        return _row_to_job(row)

    def get_job(self, job_id: str) -> JobRecord | None:
        sql = f"SELECT {_SELECT_JOB_COLUMNS} FROM jobs WHERE id = %s"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (job_id,))
                row = cur.fetchone()
        return _row_to_job(row) if row is not None else None

    def list_jobs(self, *, requester_email: str | None = None, limit: int = 50) -> list[JobRecord]:
        if requester_email is not None:
            sql = (
                f"SELECT {_SELECT_JOB_COLUMNS} FROM jobs "
                "WHERE LOWER(requester_email) = LOWER(%s) "
                "ORDER BY created_at DESC LIMIT %s"
            )
            params: tuple[Any, ...] = (requester_email, limit)
        else:
            sql = f"SELECT {_SELECT_JOB_COLUMNS} FROM jobs ORDER BY created_at DESC LIMIT %s"
            params = (limit,)
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [_row_to_job(row) for row in rows]

    def update_job(self, job_id: str, **fields: Any) -> JobRecord:
        if not fields:
            found = self.get_job(job_id)
            if found is None:
                raise KeyError(f"Job not found: {job_id}")
            return found
        unknown = set(fields) - _UPDATABLE_COLUMNS
        if unknown:
            raise AttributeError(f"Unknown or immutable job column(s): {', '.join(sorted(unknown))}")

        assignments: list[str] = []
        values: list[Any] = []
        for col, raw in fields.items():
            assignments.append(f"{col} = %s")
            if col == "status":
                values.append(str(JobStatus(raw)))
            elif col in _JSONB_COLUMNS:
                values.append(_wrap_jsonb(raw))
            else:
                values.append(raw)
        assignments.append("updated_at = NOW()")
        values.append(job_id)

        sql = f"UPDATE jobs SET {', '.join(assignments)} WHERE id = %s RETURNING {_SELECT_JOB_COLUMNS}"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(values))
                row = cur.fetchone()
            conn.commit()
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        return _row_to_job(row)

    def upsert_custom_reel(self, job_id: str, reel_entry: dict[str, Any], *, max_items: int = 20) -> JobRecord:
        """Atomically prepend/deduplicate a custom reel entry inside a row-locked transaction."""
        select_sql = "SELECT publish_result FROM jobs WHERE id = %s FOR UPDATE"
        update_sql = f"UPDATE jobs SET publish_result = %s, updated_at = NOW() WHERE id = %s RETURNING {_SELECT_JOB_COLUMNS}"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(select_sql, (job_id,))
                current = cur.fetchone()
                if current is None:
                    raise KeyError(f"Job not found: {job_id}")
                updated_result = dict(current[0] or {})
                existing = [
                    item
                    for item in (updated_result.get("custom_reels") or [])
                    if isinstance(item, dict) and item.get("id") != reel_entry.get("id")
                ]
                existing.insert(0, dict(reel_entry))
                updated_result["custom_reels"] = existing[:max_items]
                cur.execute(update_sql, (_wrap_jsonb(updated_result), job_id))
                row = cur.fetchone()
            conn.commit()
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        return _row_to_job(row)

    def update_candidate_annotations(self, job_id: str, updates: dict[str, dict[str, Any]]) -> JobRecord:
        """Atomically update candidate `hidden` / `label` fields inside a row-locked transaction."""
        select_sql = "SELECT publish_result FROM jobs WHERE id = %s FOR UPDATE"
        update_sql = f"UPDATE jobs SET publish_result = %s, updated_at = NOW() WHERE id = %s RETURNING {_SELECT_JOB_COLUMNS}"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(select_sql, (job_id,))
                current = cur.fetchone()
                if current is None:
                    raise KeyError(f"Job not found: {job_id}")
                updated_result = apply_candidate_annotations(current[0], updates)
                cur.execute(update_sql, (_wrap_jsonb(updated_result), job_id))
                row = cur.fetchone()
            conn.commit()
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        return _row_to_job(row)

    def count_active_jobs(self) -> int:
        statuses = [str(s) for s in ACTIVE_JOB_STATUSES]
        sql = "SELECT COUNT(*) FROM jobs WHERE status = ANY(%s)"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (statuses,))
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def count_running_jobs(self, *, targets: tuple[str, ...] | None = None) -> int:
        statuses = [str(s) for s in RUNNING_JOB_STATUSES]
        if targets is None:
            sql = "SELECT COUNT(*) FROM jobs WHERE status = ANY(%s)"
            params: tuple[Any, ...] = (statuses,)
        else:
            sql = "SELECT COUNT(*) FROM jobs WHERE status = ANY(%s) AND assigned_target = ANY(%s)"
            params = (statuses, list(targets))
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def count_queued_jobs(self) -> int:
        sql = "SELECT COUNT(*) FROM jobs WHERE status = %s"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (str(JobStatus.QUEUED),))
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def count_jobs_since(self, since: datetime) -> int:
        sql = "SELECT COUNT(*) FROM jobs WHERE created_at >= %s"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (since,))
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def count_started_jobs_since(self, since: datetime) -> int:
        sql = (
            "SELECT COUNT(*) FROM jobs "
            "WHERE created_at >= %s AND status NOT IN ('CREATED', 'UPLOADED', 'PREVIEW_READY')"
        )
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (since,))
                row = cur.fetchone()
        return int(row[0]) if row else 0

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
        use_auto_grace = auto_grace_s > 0.0
        use_retry_backoff = retry_backoff_s > 0.0
        returning_cols = ", ".join(f"j.{col.strip()}" for col in _SELECT_JOB_COLUMNS.split(","))
        if now is None:
            sql = f"""
                WITH next_job AS (
                    SELECT id
                    FROM jobs
                    WHERE status = 'QUEUED'
                      AND assigned_target IS NULL
                      AND requested_target = ANY(%s)
                      AND (NOT %s OR requested_target <> 'auto' OR updated_at <= NOW() - make_interval(secs => %s))
                      AND (NOT %s OR dispatch_attempts = '[]'::jsonb OR updated_at <= NOW() - make_interval(secs => %s))
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE jobs j
                SET status = 'RUNNING',
                    assigned_target = %s,
                    assigned_worker_id = %s,
                    worker_env = NULL,
                    updated_at = NOW()
                FROM next_job
                WHERE j.id = next_job.id
                RETURNING {returning_cols}
            """
            params: tuple[Any, ...] = (
                list(allowed_requested_targets),
                use_auto_grace,
                float(max(0.0, auto_grace_s)),
                use_retry_backoff,
                float(max(0.0, retry_backoff_s)),
                assigned_target,
                worker_id,
            )
        else:
            auto_cutoff = now - timedelta(seconds=max(0.0, auto_grace_s))
            backoff_cutoff = now - timedelta(seconds=max(0.0, retry_backoff_s))
            sql = f"""
                WITH next_job AS (
                    SELECT id
                    FROM jobs
                    WHERE status = 'QUEUED'
                      AND assigned_target IS NULL
                      AND requested_target = ANY(%s)
                      AND (NOT %s OR requested_target <> 'auto' OR updated_at <= %s)
                      AND (NOT %s OR dispatch_attempts = '[]'::jsonb OR updated_at <= %s)
                    ORDER BY created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE jobs j
                SET status = 'RUNNING',
                    assigned_target = %s,
                    assigned_worker_id = %s,
                    worker_env = NULL,
                    updated_at = %s
                FROM next_job
                WHERE j.id = next_job.id
                RETURNING {returning_cols}
            """
            params = (
                list(allowed_requested_targets),
                use_auto_grace,
                auto_cutoff,
                use_retry_backoff,
                backoff_cutoff,
                assigned_target,
                worker_id,
                now,
            )
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
            conn.commit()
        return _row_to_job(row) if row is not None else None

    def reclaim_stale_dispatching_jobs(self, *, max_age_s: float = 120.0, now: datetime | None = None) -> int:
        if now is None:
            sql = """
                UPDATE jobs
                SET status = 'QUEUED',
                    assigned_target = NULL,
                    assigned_worker_id = NULL,
                    remote_job_ref = NULL,
                    worker_env = NULL,
                    updated_at = NOW()
                WHERE status = 'RUNNING'
                  AND assigned_target = 'cloud_dispatching'
                  AND updated_at <= NOW() - make_interval(secs => %s)
            """
            params: tuple[Any, ...] = (float(max(0.0, max_age_s)),)
        else:
            cutoff = now - timedelta(seconds=max(0.0, max_age_s))
            sql = """
                UPDATE jobs
                SET status = 'QUEUED',
                    assigned_target = NULL,
                    assigned_worker_id = NULL,
                    remote_job_ref = NULL,
                    worker_env = NULL,
                    updated_at = %s
                WHERE status = 'RUNNING'
                  AND assigned_target = 'cloud_dispatching'
                  AND updated_at <= %s
            """
            params = (now, cutoff)
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                reclaimed = cur.rowcount or 0
            conn.commit()
        return int(reclaimed)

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
        ts = now or datetime.now(timezone.utc)
        sql = """
            INSERT INTO worker_heartbeats (worker_id, target, device, gpu_name, platform, last_seen_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (worker_id) DO UPDATE
            SET target = EXCLUDED.target,
                device = EXCLUDED.device,
                gpu_name = EXCLUDED.gpu_name,
                platform = EXCLUDED.platform,
                last_seen_at = EXCLUDED.last_seen_at
            RETURNING worker_id, target, device, gpu_name, platform, last_seen_at
        """
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (worker_id, target, device, gpu_name, platform, ts))
                row = cur.fetchone()
            conn.commit()
        assert row is not None
        return WorkerHeartbeatRecord(
            worker_id=row[0],
            target=row[1],
            device=row[2],
            gpu_name=row[3],
            platform=row[4],
            last_seen_at=row[5],
        )

    def list_heartbeats(self, *, target: str | None = None) -> list[WorkerHeartbeatRecord]:
        if target is not None:
            sql = (
                "SELECT worker_id, target, device, gpu_name, platform, last_seen_at "
                "FROM worker_heartbeats WHERE target = %s ORDER BY last_seen_at DESC"
            )
            params: tuple[Any, ...] = (target,)
        else:
            sql = (
                "SELECT worker_id, target, device, gpu_name, platform, last_seen_at "
                "FROM worker_heartbeats ORDER BY last_seen_at DESC"
            )
            params = ()
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [
            WorkerHeartbeatRecord(
                worker_id=r[0],
                target=r[1],
                device=r[2],
                gpu_name=r[3],
                platform=r[4],
                last_seen_at=r[5],
            )
            for r in rows
        ]

    def has_online_worker(self, target: str, *, ttl_s: float, now: datetime | None = None) -> bool:
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(seconds=ttl_s)
        sql = "SELECT 1 FROM worker_heartbeats WHERE target = %s AND last_seen_at >= %s LIMIT 1"
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (target, cutoff))
                row = cur.fetchone()
        return row is not None
