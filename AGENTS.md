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
+--------------------------------------------------------------------------------------+
| Browser  -->  frontend/ (Vite + React + TS static SPA -> frontend/dist/)             |
|  App (auth gate) | NewJobWizard + CourtCanvas (4-pt court) | CandidatePicker         |
+------------------------------------------+-------------------------------------------+
                                           | Same-Origin HTTPS (/api/*, /auth/*)
                                           | + direct PUT upload (local or OCI PAR)
                                           v
+--------------------------------------------------------------------------------------+
| backend/ (FastAPI control plane -- NO PyTorch/CUDA/OpenCV; sops secrets live here)   |
|                                                                                      |
|  [main.py + auth.py]         [preview.py]                [db/postgres.py]            |
|   OAuth allowlist, Bearer,    ffmpeg 1-frame JPG,         PostgreSQL jobs +          |
|   cost guards, state API      court check, custom reel    heartbeats (SKIP LOCKED)   |
|                                                                                      |
|  [storage.py]                [runner.py]                 [publisher.py]              |
|   local disk | OCI PAR        WorkerRouter +              safe_extract_tar ->        |
|   temp buffer + cleanup       GcpJobReconciler            local folder | Drive API   |
+---------+--------------------------------+---------------------------------+---------+
          | PAR URLs (or local paths)      | dispatch / poll / reconcile     | publish
          v                                v                                 v
+-------------------+   +----------------------------------------------+   +-----------+
| Storage Buffer    |   | Execution Targets (worker/dispatch.py)       |   | Outputs   |
| - local disk      |<->|  local   : root .venv (MPS/CUDA, no cloud)   |   | - local   |
| - OCI Object      |   |  windows : poll_agent outbound HTTPS ($0)    |   |   files   |
|   Storage (PAR)   |   |  gcp     : Batch Spot (Seoul->Tokyo->Osaka-> |   | - private |
+-------------------+   |            Taiwan L4, then Seoul/Tokyo/TW T4)|   |   Drive   |
                        |  tencent : CVM Spot T4 (auto shutdown)       |   +-----------+
                        +----------------------+-----------------------+
                                               | runs worker.run_job -> result.tar
                                               v
+--------------------------------------------------------------------------------------+
| worker/  [contracts.py + worker/*.py: stdlib-only]  +  [highlight/: CUDA | MPS]      |
|                                                                                      |
|  run_job.py (PAR/YouTube/file, court guard, resolve_worker_python, packaging.py)     |
|   +--> Stage 1 (detect.py): YOLO11-pose + ByteTrack + 0-margin court filter          |
|   |                         + SAM 3 (default) / YOLOE + optional TrackNetV3          |
|   +--> Stage 2 (plays.py) : motion seeds / shuttle rally / events + audio DSP        |
|   |                         + optional VLM rerank -> parallel H.264 clips & reel     |
|   +--> Discovery (SPEC.md): discovery*.py + fusion*.py + model_mix.py (CLI)          |
+--------------------------------------------------------------------------------------+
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
| `detector/`, `videos/` | Legacy 2019 CNN experiment with separate `requirements.txt`; do not share code with `worker/highlight/` | — |

## Cross-cutting invariants

- **Boundary isolation**: Keep `worker/highlight/` independent of web frameworks and cloud SDKs, keep `worker/*.py` runnable with stdlib when imported by `backend/`, and keep `backend/` free of PyTorch/CUDA/OpenCV.
- **No silent CPU inference**: Preserve CUDA/NVDEC and MPS/OpenCV execution paths; fail explicitly rather than falling back to CPU inference.
- **Local-first & cloud parity**: Local web runs must work without OCI/GCP/Drive credentials via local storage/runner/publisher adapters while sharing the same court Canvas UI and job state machine.
- **Same-Origin static frontend**: Serve `frontend/dist/` from `backend/` or a reverse proxy; do not introduce a separate SSR/Node frontend pod.
- **Secrets & credentials**: Manage cloud/OAuth/Drive secrets with `sops` on `backend/` only; never commit plaintext secrets or keys, and never place OCI, Drive, or `sops` credentials in `worker/`.
- **Repo hygiene & git workflow**: Use feature branches and PRs; do not push directly to `master` unless requested. Keep models, input videos, caches, generated media, and secrets out of commits. Reuse existing caches for iteration and test changed behavior at the appropriate scope.
