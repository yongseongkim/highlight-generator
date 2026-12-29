# Worker & Core Engine Agent Guide

Keep this file concise and English. User-facing worker/CLI docs live in
`worker/README.md`; discovery contract in `../SPEC.md`; proposed sport engines
in `../docs/specs/`; benchmark summaries in `../benchmark/`.

## Commands

- Install (repo root): `uv sync --frozen`
- Behavior tests (no GPU/model inference): `uv run python -m unittest discover -s tests -v`
- CLI details: `uv run highlight-plays --help` (also `pose`, `detect`, `court`, `patterns`, `discover`, `fusion`, `model-import`).
- Local stack launchers: `uv run dev --help`, `uv run dashboard --help`, `uv run worker --help`.
- Worker runner / agent: `uv run python -m worker.run_job --help`, `uv run python -m worker.poll_agent --help`.

## Code map

Python >=3.10 (`uv`, PyTorch, Ultralytics, OpenCV). Keep `worker/highlight/`
independent of web frameworks and cloud SDKs. `pyproject.toml` packages `worker`
via `module-root = ""` and `module-name = "worker"` (`worker/__init__.py` must
stay free of heavy imports so `backend/` imports `worker/*.py` cleanly).

| Files under `worker/highlight/` | Responsibility |
| --- | --- |
| `video.py`, `pose.py`, `extract_pose.py` | CUDA/NVDEC & MPS/OpenCV decoding, batched YOLO poses (+ optional CUDA TensorRT FP16), decode prefetch, CPU ByteTrack, caches |
| `court.py`, `court_geometry.py` | Player ROI, opt-in line diagnostics, explicit floor landmark calibration |
| `motion.py` | Strong motion seeds and bounded context expansion |
| `game_units.py`, `plays.py`, `debug_overlay.py` | Event-defined plays, motion + TrackNetV3 shuttle refinement & tail trimming, multi-signal scoring (pose + shuttle + audio + VLM), opt-in selected-clip debug overlays, exports |
| `shuttle.py` | Official TrackNetV3 UNet GPU tracking (NVDEC/OpenCV + CUDA FP16 + auto ~30fps stride), direct vs interpolated separation, hit/net-crossing/rally analysis (`highlight-shuttle`) |
| `audio.py` | FFmpeg PCM + NumPy STFT DSP hit transients, rally tempo bursts, post-rally cheer/applause scoring (`highlight-audio`) |
| `vlm_rerank.py` | Stdlib OpenAI-compatible Vision API reranker (Gemini/OpenAI/local Qwen3-VL) for top-K candidates without boundary verification |
| `pattern_signals.py`, `patterns.py`, `io_utils.py` | Temporal action rules, cached detail support, optional refinement, thread-safe `ClipExporter` + `export_clips` (H.264/NVENC/VideoToolbox), atomic JSON cache writes |
| `badminton.py`, `badminton_events.py` | Sparse pose candidates, budgeted SAM 3 (default) / YOLOE / YOLO keyframes, optional TrackNetV3 stage |
| `detect.py`, `signals.py`, `candidates.py`, `shots.py` | Sport dispatch, original cues, inferred basket outcomes |
| `sam.py`, `objects.py`, `viz.py` | SAM 3 (`Sam3`, default), opt-in YOLOE (`YoloEObjects`), closed-set YOLO (`YoloObjects`), visualization |
| `fusion.py`, `fusion_signals.py`, `fusion_review.py` | Multi-rate overlays, evidence packets, validated agent reviews |
| `discovery_signals.py`, `discovery_plan.py` | Dense CV/optional pose seeds and independent SAM request scheduling |
| `discovery_sam.py`, `discovery_candidates.py`, `discovery.py` | Exact-input cache, bounded candidate union, discovery CLI (`../SPEC.md`) |
| `discovery_objects.py`, `model_evidence.py`, `model_mix.py` | Independent YOLO scouts, source-bound imports, model evidence union |

| Files under `worker/` | Responsibility |
| --- | --- |
| `contracts.py` | Stdlib-only shared option defaults, enums (`detail_backend`, `video_encoder`, `sport`, VLM pair guard), and duration-proportional recommended/candidate clip limits used by `worker/` and `backend/` |
| `run_job.py`, `packaging.py` | Single-job runner (PAR/YouTube/local), court pre-validation, `result.tar` + `worker_manifest.json` |
| `par_io.py`, `youtube.py` | Streaming PAR HTTP GET/PUT with token redaction/retries; non-AV1 `yt-dlp` download |
| `dispatch.py`, `poll_agent.py` | `WorkerJobSpec`, `local`/`windows`/`gcp` (multi-region L4→T4 Spot plan)/`tencent` dispatchers + `WorkerRouter`, Windows outbound pull agent |
| `dev.py` | Stdlib-only local launchers (`uv run dev`, `uv run dashboard`, `uv run worker`) with `mac`/`pc`/`wsl`/`lan`/`spot` presets |
| `Dockerfile`, `scripts/build_and_push.sh` | CUDA 12.8 pre-baked container (`NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`) |

`../benchmark/scripts/` (`benchmark_pose.py`, `benchmark_patterns.py`,
`benchmark_fusion.py`, `benchmark_worker_perf.py`, `monitor_mac.py`,
`plot_mac_benchmark.py`) measures inference, cached extraction, worker
TrackNetV3/clip-export perf, and Mac resources. Behavior tests live in
`../tests/`.

## Invariants

### Vision & highlight extraction (`worker/highlight/`)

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
- Preserve CUDA/NVDEC and MPS/OpenCV paths; never silently use CPU inference
  (including TrackNetV3, YOLOE, SAM 3, and CUDA-only TensorRT FP16 export).
- Separate TrackNetV3 direct heatmap detections (`observed`) from short-gap
  fills (`interpolated`); never let interpolated points or tracking losses
  verify hits, landings, or rally boundaries.
- Audio DSP peaks/cheers and OpenAI-compatible VLM reviews are auxiliary
  interest signals only; VLM responses never set `boundary_verified=True` and
  `VLM_API_KEY` must never be passed on CLI argv or written to manifests/logs.
- Fusion keeps native object labels, source frame/time, sampling gaps, and bounded
  display ages. Flying objects need more than ground-ROI membership. LLM reviews
  cite existing evidence IDs; interest judgments never add boundary verification.
- Label fresh inference, cached analysis, and export costs separately. Parent RSS
  excludes FFmpeg and does not measure total GPU memory; Mac counters include other
  apps; thermal pressure is not temperature. Speed comparisons do not establish accuracy.

### Stateless worker & Spot hygiene (`worker/*.py`, `worker/Dockerfile`)

- Never embed OCI, Google Drive, or `sops` credentials in `worker/`. Accept only
  short-lived single-object PAR URLs and redact PAR tokens/query signatures from
  all logs, errors, and manifests.
- Validate `court.json` (convex 4-pt polygon >= 0.5% area, optional net >= 5%)
  and verify required local checkpoints before downloading video or starting GPU work.
- `worker/*.py` stdlib-only isolation and shared option contracts (`worker/contracts.py`) are enforced by `../tests/test_contracts.py`.
- Keep `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` in `worker/Dockerfile`
  so NVDEC (`libnvcuvid.so`) mounts on GCP/Tencent Spot GPUs; default YouTube
  downloads exclude AV1 (`vcodec!*=av01`) for T4/L4/RTX parity.
- Pack multi-file outputs into one uncompressed `result.tar` with `worker_manifest.json`
  for single-object write PAR upload and scale-to-zero exit.
