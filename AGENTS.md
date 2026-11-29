# Agent guide

Keep this file concise and English. Keep user-facing documentation in Korean in
`README.md`. Read relevant modules or README sections; prefer benchmark summaries
over generated logs and media. Record benchmark inputs, settings, timings, Mac
metrics and validation in the matching `benchmark/*.md`. Keep run logs in `outputs/`.
`SPEC.md` documents implemented discovery. `docs/specs/` describes proposed sport
engines; `docs/research/` records model research, not integration or Mac results.
`README.md` (`## 웹·Spot GPU 실행 구조 (구현 예정)`) documents the planned OCI web
server and GCP Spot GPU architecture.

## Commands

- Install: `uv sync --frozen`
- Behavior tests (no model inference): `uv run python -m unittest discover -s tests -v`
- Whitespace: `git diff --check`
- CLI details: `uv run highlight-plays --help` (also pose, detect, court, patterns, discover, fusion).
- External model imports: `uv run highlight-model-import --help`; mixing contract in `docs/specs/model-mix.md`.
- Docs-only edits: check links, fences, and command flags; skip model runs.

## Code map

Python >=3.10; uv, PyTorch, Ultralytics, OpenCV. Current code is in `src/highlight/`.
Legacy `detector/` and `videos/` have separate dependencies.

| Files under `src/highlight/` | Responsibility |
| --- | --- |
| `video.py`, `pose.py`, `extract_pose.py` | CUDA/MPS decoding, YOLO poses, CPU ByteTrack, caches |
| `court.py`, `court_geometry.py` | Player ROI, opt-in line diagnostics, explicit floor landmark calibration |
| `motion.py` | Strong motion seeds and bounded context expansion |
| `game_units.py`, `plays.py` | Event-defined plays, motion mode, ranking, exports |
| `pattern_signals.py`, `patterns.py` | Temporal action rules, cached SAM support, optional refinement |
| `badminton.py`, `badminton_events.py` | Sparse pose candidates and budgeted detail keyframes |
| `detect.py`, `signals.py`, `candidates.py`, `shots.py` | Sport dispatch, original cues, inferred basket outcomes |
| `sam.py`, `objects.py`, `viz.py` | Detail inference and visualization |
| `fusion.py`, `fusion_signals.py`, `fusion_review.py` | Multi-rate overlays, evidence packets, validated agent reviews |
| `discovery_signals.py`, `discovery_plan.py` | Dense CV/optional pose seeds and independent SAM request scheduling |
| `discovery_sam.py`, `discovery_candidates.py`, `discovery.py` | Exact-input cache, bounded candidate union, discovery CLI; contract in `SPEC.md` |
| `discovery_objects.py`, `model_evidence.py`, `model_mix.py` | Independent YOLO scouts, source-bound imports, model evidence union; external inference remains separate |

`scripts/benchmark_pose.py` measures fresh inference; `benchmark_patterns.py`
measures cached extraction (`--motion-seeds` for contexts). `monitor_mac.py` and
`plot_mac_benchmark.py` record/export resources. Behavior tests are in `tests/`.
`benchmark_fusion.py` measures dense CV, fresh object/SAM calls, and overlay export.

## Invariants

- Filter player feet to the supplied court with zero margin before motion/action
  analysis and SAM support. OpenCV lines do not identify the target court.
- Player ROI is not physical court calibration. Draw raw edges only with the
  debug flag; project court lines only from explicit floor landmarks. Four-point
  fit error never verifies court identity; keep proposed/reviewed status explicit.
- Motion cuts are estimates: defaults are 12 s before/8 s after; merged contexts
  stay bounded/disjoint. Tracking loss or a lull never verifies service/landing.
- Event mode preserves whole units; skip rather than trim to fit budgets. Keep
  unknown boundaries and verification separate from interest scores.
- Compact/net actions need no overhead. A pose, net touch, or sparse SAM sample
  cannot confirm a hairpin, hit, winner, or complete rally. Football goals need
  external events; the basketball rim rule is inferred evidence.
- `highlight-plays` uses cached poses/optional SAM only. Fresh SAM is bounded in
  detect/pattern refinement; require its gated checkpoint before expensive work.
- Discovery reserves pose-independent scout requests before refinement. Missing
  pose never disables scouting; single/static detections do not verify motion.
  Keep unassociated evidence reviewable without claiming airborne court identity.
- Pose cache keys include source/checkpoint identity, stride, width, confidence.
  Associate saved SAM by source frame/geometry/crop, not cross-cache IDs.
- Preserve CUDA/NVDEC and MPS/OpenCV paths; never silently use CPU inference.
- Fusion keeps native object labels, source frame/time, sampling gaps and bounded
  display ages. Flying objects need more than ground-ROI membership. LLM reviews
  cite existing evidence IDs; interest judgments never add boundary verification.
- Label fresh inference, cached analysis, and export costs separately. Parent RSS
  excludes FFmpeg and does not measure total GPU memory; Mac counters include other apps; thermal
  pressure is not temperature. Speed comparisons do not establish accuracy.

## Planned web & Spot GPU overview

Status: `worker/` (`worker/run_job.py`, `worker/youtube.py`, `worker/par_io.py`,
`worker/packaging.py`, `worker/dispatch.py`, `worker/poll_agent.py`,
`worker/Dockerfile`, `tests/test_worker.py`), `backend/` (`backend/app/`,
`backend/docker-compose.yml`, `backend/Dockerfile`,
`backend/tests/test_backend.py`), and `frontend/` (`frontend/src/`,
`frontend/vite.config.ts`) are implemented. Support flexible worker target
selection across home Windows PC (`windows` via outbound HTTPS pull agent),
GCP Batch Spot (`gcp`, L4), Tencent Cloud Spot (`tencent`, T4), and local machine
(`local`, Mac MPS / local CUDA), with `auto` fallback routing. Keep
`src/highlight/` independent of web framework and cloud SDK dependencies. See the
Korean diagram and flow in `README.md` (`## 웹·Spot GPU 실행 구조 (구현 예정)`).

Layout (all Python projects managed with `uv`):

- `src/highlight/`: unchanged core analysis engine and local CLIs.
- `worker/` (implemented): CUDA 12.8 container (`Dockerfile` pre-baking
  `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`, `uv` `.venv`, `yt-dlp`,
  `ffmpeg`, `yolo11s-pose.pt`, `sam3.pt`), single-job runner
  (`python -m worker.run_job`) supporting PAR URLs, YouTube URLs (non-AV1 default
  for T4/L4/RTX NVDEC parity), or local files, packing one uncompressed
  `result.tar` with `worker_manifest.json`; target dispatchers + fallback router
  (`worker/dispatch.py` for `windows`/`gcp`/`tencent`/`local`); and outbound
  HTTPS pull agent (`python -m worker.poll_agent`) for a home Windows PC behind
  NAT.
- `backend/` (implemented): standalone `uv` FastAPI + PostgreSQL (`psycopg` v3,
  `FOR UPDATE SKIP LOCKED`) service (no PyTorch/CUDA deps), pluggable
  `local`/`oci` storage, `WorkerRouter` target selection
  (`windows`/`gcp`/`tencent`/`local`/`auto`), `local`/`gdrive` publisher,
  `backend/docker-compose.yml` for local PostgreSQL, multi-stage `Dockerfile`
  bundling `frontend/dist`, and `sops`-managed secrets.
- `frontend/` (implemented): Vite + React + TypeScript static build (`dist/`)
  served Same-Origin by `backend/` or reverse proxy — no separate SSR/Node
  frontend pod. Includes Google login gate, upload/YouTube wizard, interactive
  4-corner court + net ground Canvas with live convexity/area validation, live
  Windows PC worker status, and job/result links.

```text
Browser (Google login + direct upload + 4-pt court Canvas)
  --> frontend/ static dist (Same-Origin, no separate frontend pod)
  --> backend/ (uv + FastAPI + PostgreSQL + sops; OCI single pod OR local machine)
        |-- [local mode]   --> local disk + local MPS/CUDA CLI
        |-- [windows mode] <-> home Windows PC outbound poll agent (HTTPS 443)
        |-- [cloud mode]   <-> OCI Object Storage (temp buffer, 1 h single-object PARs)
                           --> GCP Batch (L4 Spot) / Tencent CVM (T4 Spot)
                                 <-> OCI Object Storage via PARs (pull video, push result.tar)
        --> backend/ Drive uploader (owner OAuth drive.file)
              --> private per-match Drive folder (owner + requester email reader only)
```

Implementation invariants for the web and Spot worker layers:

- **Local-first & cloud parity**: Running the web app on a local machine on demand
  must work without OCI/GCP credentials by selecting local storage/runner adapters,
  while sharing the same court-preview UI and job state machine.
- **Auth & private Drive ACLs**: Web login uses Google OAuth (`openid email profile`)
  with `email_verified` and an explicit allowlist on `backend/`. Result upload uses
  the owner's Google One OAuth 2.0 token (`drive.file` scope, `Production` consent
  status to avoid 7-day refresh-token expiry) via Drive API v3 directly (not `rclone`
  and never a GCP Service Account, which has 0-byte personal quota). Upload into a
  private per-match folder (owner always retains full access) and call
  `permissions.create(type="user", role="reader", sendNotificationEmail=False)` once
  on the folder for the logged-in requester email when requester != owner.
- **Secrets via `sops`**: Encrypt `backend/` credentials (GCP SA JSON, Google OAuth
  secrets, owner Drive refresh token, session key) with `sops` (e.g., `age`). Never
  commit plaintext secrets or decryption keys, and never place OCI, Drive, or `sops`
  credentials in `worker/`.
- **No VPC peering, VPN, or NAT Gateway**: `backend/` calls GCP Batch over outbound
  HTTPS 443 with a least-privilege Service Account (`roles/batch.jobsEditor`, worker
  SA `roles/iam.serviceAccountUser`) and passes only short-lived single-object PAR
  URLs (`input` read, `result.tar` write) to `worker/`.
- **Spot worker hygiene**: Target `asia-northeast3` across zones on `g2-standard-4`
  (NVIDIA L4 24 GB Spot, AV1 NVDEC capable), inbound deny-all, outbound HTTPS 443
  only, scale-to-zero on exit, pre-baked image with `.venv`, `yolo11s-pose.pt`, and
  `sam3.pt`. Package multi-file outputs into a single `result.tar` for single-object
  write PAR upload.
- **Web UX & cost guards**: Direct-upload videos from browser to OCI Object Storage
  via PAR in cloud mode; treat YouTube download as optional fallback. Validate
  `court.json` (`normalized: true`, convex 4-pt polygon >= 0.5% area per `court.py`)
  before launching GPU work, enforce concurrency and daily job limits, keep
  `*_poses.npz` in Drive outputs, and delete OCI temp objects after Drive upload.

## Changes

Use feature branches and PRs; do not push directly to `master` unless requested.
Keep models, input videos, caches, generated media, and secrets out of commits;
track compact benchmark summaries instead. Reuse existing caches for iteration.
Test changed behavior at the appropriate scope; docs edits need no new tests.
