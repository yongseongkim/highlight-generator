-- PostgreSQL schema for highlight-generator backend.
-- Uses JSONB for flexible court/manifest payloads and supports atomic worker claiming
-- via `SELECT ... FOR UPDATE SKIP LOCKED`.

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    requester_email TEXT NOT NULL,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('upload', 'youtube')),
    source_youtube_url TEXT,
    video_name TEXT NOT NULL,
    sport TEXT NOT NULL DEFAULT 'badminton',
    detail_backend TEXT NOT NULL DEFAULT 'sam3',
    requested_target TEXT NOT NULL DEFAULT 'auto',
    assigned_target TEXT,
    assigned_worker_id TEXT,
    remote_job_ref TEXT,
    status TEXT NOT NULL,
    storage_input_key TEXT,
    storage_result_key TEXT,
    preview_path TEXT,
    court_json JSONB,
    start_params JSONB,
    worker_env JSONB,
    dispatch_attempts JSONB NOT NULL DEFAULT '[]'::jsonb,
    manifest_json JSONB,
    publish_result JSONB,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS start_params JSONB;

CREATE INDEX IF NOT EXISTS idx_jobs_requester_created
    ON jobs (requester_email, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_jobs_status_target_created
    ON jobs (status, assigned_target, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_jobs_status_requested_created
    ON jobs (status, requested_target, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_jobs_created_at
    ON jobs (created_at DESC);

CREATE TABLE IF NOT EXISTS worker_heartbeats (
    worker_id TEXT PRIMARY KEY,
    target TEXT NOT NULL,
    device TEXT NOT NULL,
    gpu_name TEXT NOT NULL DEFAULT '',
    platform TEXT NOT NULL DEFAULT '',
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_worker_heartbeats_target_seen
    ON worker_heartbeats (target, last_seen_at DESC);
