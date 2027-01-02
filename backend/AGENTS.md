# Backend Agent Guide

Keep this file concise and English. User-facing docs live in `backend/README.md`.

## Commands

- Install: `uv sync --directory backend` (add `--extra oci` for OCI Object Storage SDK).
- Behavior tests (no Postgres server or network required):
  `PYTHONPATH=. uv run --directory backend python -m unittest discover -s tests -v`
- Local Postgres: `docker compose -f backend/docker-compose.yml up -d`
- Local dev server: `PYTHONPATH=. uv run --directory backend uvicorn app.main:create_app --factory --reload --port 8000`

## Code map

Standalone `uv` FastAPI + PostgreSQL (`psycopg` v3) service with zero PyTorch/CUDA/OpenCV dependencies.

| Files under `backend/` | Responsibility |
| --- | --- |
| `app/config.py`, `app/models.py` | Env settings, `JobStatus`, `JobRecord`, `WorkerHeartbeatRecord`, `UserSession` |
| `app/db/schema.sql`, `app/db/postgres.py`, `app/db/repository.py` | PostgreSQL DDL (`start_params`, `jobs`, `worker_heartbeats`), `SKIP LOCKED` atomic claim (`claim_next_pending_job`), in-memory test repo |
| `app/auth.py` | Google OAuth (`openid email profile` + `email_verified` + allowlist), HMAC cookies, Bearer worker auth |
| `app/preview.py` | `ffmpeg` single-frame preview extraction, lossless custom reel concatenation, and `court.json` pre-validation |
| `app/storage.py` | `LocalDiskStorage` (local disk `PUT` + short-lived HMAC-signed local PAR with optional `Content-Range` chunked `result.tar` upload for polling workers), `OciParStorage`, and `build_storage()` |
| `app/publisher.py`, `scripts/auth_gdrive.py` | Safe tar extraction, `LocalFolderPublisher`, owner OAuth `drive.file` `GoogleDrivePublisher`, and `build_publisher()` |
| `app/runner.py`, `app/dispatcher.py`, `app/main.py` | Shared `build_worker_job_spec`/`finalize_job_result`, `CloudJobDispatcher` (with stale lease reclaim) + `GcpJobReconciler` + `CloudControlLoop`, FastAPI-free standalone `python -m app.dispatcher` CLI, FastAPI app (`POST /api/jobs/{id}/start` DB-only queue, `/api/worker/claim` lazy PAR minting, signed local worker transfer routes, idempotent `/api/worker/complete`, `PATCH /api/jobs/{id}/candidates` row-locked annotations, `POST /api/jobs/{id}/reel`) + `frontend/dist` static & allowlisted root icon/manifest serving |
| `docker-compose.yml`, `Dockerfile`, `.sops.yaml.example` | Local Postgres 16, single-container OCI build bundling `frontend/dist`, `sops` template |

## Invariants

- **GPU-free boundary, dispatcher isolation & shared contracts**: `backend/app/` GPU-package exclusion, `app/dispatcher.py` FastAPI-free isolation, and `worker.contracts` parity are enforced by `../tests/test_contracts.py` and `tests/test_backend.py`; keep `backend/pyproject.toml` free of vision/GPU packages.
- **PostgreSQL queue safety & decoupled dispatch**: remote `POST /api/jobs/{id}/start` only persists metadata + `start_params` + `status=QUEUED` (`assigned_target=NULL`, `worker_env=NULL`) without minting PARs or calling cloud APIs. `claim_next_pending_job` (single queue path shared by `/api/worker/claim` and `CloudJobDispatcher`) must use `FOR UPDATE SKIP LOCKED` and keep `worker_env = NULL` so ephemeral PAR tokens (OCI PAR or HMAC-signed local PAR in `STORAGE_MODE=local`) are minted lazily at claim/dispatch time and never retained in PostgreSQL. Reclaim stale `cloud_dispatching` leases via `reclaim_stale_dispatching_jobs()`, hide `cloud_dispatching` in `JobRecord.to_public_dict()`, keep `/api/worker/complete` idempotent with worker ownership checks, and never expose `worker_env` in `JobRecord.to_public_dict()`.
- **Zero-cost `windows` queue isolation**: `CloudJobDispatcher` must never claim jobs with `requested_target == "windows"`, and must respect `MAX_CLOUD_CONCURRENT_JOBS` (default `1`) and `AUTO_CLOUD_GRACE_S` when Windows is online.
- **Auth & private Drive ACLs**: enforce `email_verified == True` + `ALLOWED_EMAILS`
  in `AUTH_MODE=google`, scope job visibility to requester unless `user.is_owner`, and
  guard `/api/worker/*` with constant-time `Bearer WORKER_TOKEN` verification (reject
  empty token). Publish to Drive via owner's OAuth 2.0 (`drive.file`, `Production`
  consent) into a private per-match folder (owner keeps ownership) and call
  `permissions.create(type="user", role="reader", sendNotificationEmail=False)` once
  on the folder only when requester != owner. Never use a GCP Service Account or `rclone`.
- **Pre-validation & cost guards**: validate `court.json` (convex 4-pt polygon >= 0.5%
  area) before creating PARs or launching GPU work; enforce `MAX_CONCURRENT_JOBS` and
  `MAX_DAILY_JOBS` (counting started jobs only, excluding drafts); block path traversal
  and links in `safe_extract_tar`; delete OCI/local temporary files after publishing.
- **Secrets via `sops`**: never commit plaintext `.env`, `age.key`, or credential JSONs.
- **No VPC peering/VPN/NAT**: call GCP Batch and Tencent CVM over outbound HTTPS 443 only.
