# Agent guide

Keep this file concise and English; keep user-facing docs in Korean in `README.md`.
Detailed module maps and component invariants live in each subdirectory's `AGENTS.md` and `README.md` — read the matching subdirectory guide before editing it.
Prefer `benchmark/*.md` summaries over generated logs/media, and keep run logs in `outputs/`.

## Commands

- Root / worker install: `uv sync --frozen`
- Core & worker tests (no model inference): `uv run python -m unittest discover -s tests -v`
- Backend tests: `PYTHONPATH=. uv run --directory backend python -m unittest discover -s tests -v`
- Frontend checks: `npm --prefix frontend run typecheck`, `npm --prefix frontend test`, `npm --prefix frontend run build`
- Whitespace check: `git diff --check`
- Docs-only edits: check links, fences, and command flags; skip model runs.

## Architecture

```text
              Browser (Video / YouTube / 4-pt Court)
                                 | interact
                                 v
+-----------------------------------------------------------------+
| WEB UI (frontend/ -> frontend/dist/)                            |
|   App, NewJobWizard, CourtCanvas, CandidatePicker               |
+-----------------------------------------------------------------+
                                 | request
                                 v
+-----------------------------------------------------------------+
| CONTROL PLANE (backend/ -- Local or Cloud Instance)             |
|   main.py, auth.py, preview.py, storage.py                      |
|   runner.py (WorkerRouter, GcpJobReconciler)                    |
+-----------------------------------------------------------------+
            | persist                          | dispatch
            v                                  v
       PostgreSQL          +--------------------------------------+
 jobs, worker_heartbeats   | TARGETS (worker/dispatch.py)         |
                           |   LocalWorkerDispatcher              |
                           |   poll_agent.py (windows)            |
                           |   GcpBatchDispatcher                 |
                           |   TencentSpotDispatcher              |
                           +--------------------------------------+
                                               | run
                                               v
                           +--------------------------------------+
                           | WORKER (worker/)                     |
                           |   run_job.py                         |
                           |   highlight/detect.py                |
                           |   highlight/plays.py                 |
                           |   packaging.py                       |
                           +--------------------------------------+
                                               | upload
                                               v
                            Local Disk / Cloud Object Storage (PAR)
                                               | read
                                               v
+-----------------------------------------------------------------+
| RESULT PUBLISHER (backend/app/publisher.py)                     |
|   safe_extract_tar, LocalFolderPublisher                        |
|   GoogleDrivePublisher                                          |
+-----------------------------------------------------------------+
                                 | publish
                                 v
                Local Folder / Private Google Drive
```

## Repository layout

Python >=3.10 managed with `uv`; frontend uses Vite + React + TypeScript.

| Path | Role | Guides |
| --- | --- | --- |
| `worker/` | Core highlight engine (`worker/highlight/`), local CLIs, YouTube/PAR runner, multi-target router (`windows`/`gcp`/`tencent`/`local`/`auto`), Windows poll agent, CUDA 12.8 Dockerfile | [worker/AGENTS.md](worker/AGENTS.md), [worker/README.md](worker/README.md) |
| `backend/` | Standalone FastAPI + PostgreSQL (`psycopg` v3) control plane, Google OAuth allowlist, `local`/`oci` storage, `local`/`gdrive` publisher, `sops` secrets | [backend/AGENTS.md](backend/AGENTS.md), [backend/README.md](backend/README.md) |
| `frontend/` | Static SPA (`dist/`) with Google login gate, upload/YouTube wizard, interactive 4-corner court Canvas, job monitoring | [frontend/AGENTS.md](frontend/AGENTS.md), [frontend/README.md](frontend/README.md) |
| `benchmark/` | Compact Mac benchmark summaries and resource charts | [benchmark/README.md](benchmark/README.md) |
| `SPEC.md`, `docs/` | Implemented discovery contract (`SPEC.md`), proposed sport/model-mix specs (`docs/specs/`), vision model research (`docs/research/`, not Mac results) | [SPEC.md](SPEC.md), [docs/specs/README.md](docs/specs/README.md) |
| `references/` | External sports CV and telemetry case-study notes (evidence-backed reference docs, not implemented specs) | [references/README.md](references/README.md) |
| `detector/`, `videos/` | Legacy 2019 CNN experiment with separate `requirements.txt`; do not share code with `worker/highlight/` | — |

## Cross-cutting invariants

- **Boundary isolation**: Keep `worker/highlight/` independent of web frameworks and cloud SDKs, keep `worker/*.py` runnable with stdlib when imported by `backend/`, and keep `backend/` free of PyTorch/CUDA/OpenCV.
- **No silent CPU inference**: Preserve CUDA/NVDEC and MPS/OpenCV execution paths; fail explicitly rather than falling back to CPU inference.
- **Local-first & cloud parity**: Local web runs must work without OCI/GCP/Drive credentials via local storage/runner/publisher adapters while sharing the same court Canvas UI and job state machine.
- **Same-Origin static frontend**: Serve `frontend/dist/` from `backend/` or a reverse proxy; do not introduce a separate SSR/Node frontend pod.
- **Secrets & credentials**: Manage cloud/OAuth/Drive secrets with `sops` on `backend/` only; never commit plaintext secrets or keys, and never place OCI, Drive, or `sops` credentials in `worker/`.
- **Repo hygiene & git workflow**: Use feature branches and PRs; do not push directly to `master` unless requested. Keep models, input videos, caches, generated media, and secrets out of commits. Reuse existing caches for iteration and test changed behavior at the appropriate scope.
