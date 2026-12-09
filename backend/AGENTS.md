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
| `app/db/schema.sql`, `app/db/postgres.py`, `app/db/repository.py` | PostgreSQL DDL, `SKIP LOCKED` atomic claim + heartbeat store, in-memory test repo |
| `app/auth.py` | Google OAuth (`openid email profile` + `email_verified` + allowlist), HMAC cookies, Bearer worker auth |
| `app/preview.py` | `ffmpeg` single-frame preview extraction, lossless custom reel concatenation, and `court.json` pre-validation |
| `app/storage.py` | `LocalDiskStorage` and `OciParStorage` (short-lived single-object PAR URLs + temp cleanup) |
| `app/publisher.py`, `scripts/auth_gdrive.py` | Safe tar extraction, `LocalFolderPublisher`, owner OAuth `drive.file` `GoogleDrivePublisher` (with `clips/` subfolder & custom reel upload) |
| `app/runner.py`, `app/main.py` | `PostgresWindowsDispatcher`, GCP Batch multi-region/L4→T4 Spot REST + `GcpJobReconciler`, Tencent TC3 signer, FastAPI app (`POST /api/jobs/{id}/reel`) + `frontend/dist` static & allowlisted root icon/manifest serving |
| `docker-compose.yml`, `Dockerfile`, `.sops.yaml.example` | Local Postgres 16, single-container OCI build bundling `frontend/dist`, `sops` template |

## Invariants

- **GPU-free boundary & shared contracts**: `backend/app/` GPU-package exclusion and `worker.contracts` parity are enforced by `../tests/test_contracts.py` and `tests/test_backend.py`; keep `backend/pyproject.toml` free of vision/GPU packages.
- **PostgreSQL queue safety**: `claim_next_queued_job` must use `FOR UPDATE SKIP LOCKED`
  and clear `worker_env = NULL` in the same transaction so ephemeral PAR tokens are
  never retained in the database. Never expose `worker_env` in `JobRecord.to_public_dict()`.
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
