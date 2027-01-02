"""FastAPI control plane for highlight-generator (OCI cloud + local machine)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
import sys
import threading
from typing import Annotated, Any
import uuid

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.auth import (
    OAUTH_STATE_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    AuthError,
    build_google_login_url,
    create_session_token,
    exchange_google_code,
    new_oauth_state,
    verify_session_token,
    verify_worker_bearer,
)
from app.config import REPO_ROOT, Settings
from app.db.postgres import PostgresJobRepository
from app.db.repository import JobRepository
from app.models import JobRecord, JobStatus, UserSession, utcnow
from app.preview import FfmpegUnavailableError, concat_clips_to_reel, extract_preview_frame, validate_court_payload
from app.publisher import LocalFolderPublisher, ResultPublisher, build_publisher
from app.runner import (
    CloudControlLoop,
    CloudJobDispatcher,
    GcpBatchHttpClient,
    GcpJobReconciler,
    build_worker_job_spec,
    build_worker_router,
    finalize_job_result as _finalize_job_result,
)
from app.storage import ChunkOrderError, LocalDiskStorage, StorageAdapter, build_storage

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.contracts import (  # noqa: E402
    DEFAULT_DETAIL_BACKEND,
    DEFAULT_HIGHLIGHT_BUDGET_S,
    DEFAULT_MAX_CANDIDATE_CLIPS,
    DEFAULT_MAX_HIGHLIGHTS,
    DEFAULT_SPORT,
    MAX_CANDIDATE_CLIPS,
    WORKER_DETAIL_BACKENDS,
    WORKER_SPORTS,
)
from worker.dispatch import GcpBatchDispatcher, WorkerJobSpec, WorkerRouter  # noqa: E402
from worker.poll_agent import redact_text_urls  # noqa: E402
from worker.run_job import sanitize_video_name  # noqa: E402
from worker.youtube import validate_youtube_url  # noqa: E402


class CreateJobRequest(BaseModel):
    title: str = Field(default="Badminton Match", min_length=1, max_length=120)
    source_type: str = Field(default="upload", pattern="^(upload|youtube)$")
    video_name: str = Field(default="input.mp4", min_length=1, max_length=200)
    youtube_url: str | None = None
    sport: str = Field(default=DEFAULT_SPORT, pattern=f"^({'|'.join(WORKER_SPORTS)})$")
    detail_backend: str = Field(
        default=DEFAULT_DETAIL_BACKEND,
        pattern=f"^({'|'.join(WORKER_DETAIL_BACKENDS)})$",
    )
    target: str | None = Field(default=None, pattern="^(auto|local|windows|gcp|tencent)$")


class StartJobRequest(BaseModel):
    court: dict[str, Any]
    target: str | None = Field(default=None, pattern="^(auto|local|windows|gcp|tencent)$")
    max_highlights: int = Field(default=DEFAULT_MAX_HIGHLIGHTS, ge=0, le=50)
    highlight_budget: float = Field(default=DEFAULT_HIGHLIGHT_BUDGET_S, ge=0.0, le=1200.0)
    max_candidate_clips: int = Field(default=DEFAULT_MAX_CANDIDATE_CLIPS, ge=-1, le=MAX_CANDIDATE_CLIPS)
    motion_before: float = Field(default=12.0, gt=0, le=60)
    motion_after: float = Field(default=8.0, gt=0, le=60)
    seed_percentile: float = Field(default=95.0, ge=50.0, lt=100.0)


class BuildCustomReelRequest(BaseModel):
    candidate_ids: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        ..., min_length=1, max_length=MAX_CANDIDATE_CLIPS
    )
    order: str = Field(default="chronological", pattern="^(chronological|selection)$")


class CandidateAnnotationPatch(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    hidden: bool | None = None
    label: str | None = Field(default=None, max_length=80)


class UpdateCandidatesRequest(BaseModel):
    updates: list[CandidateAnnotationPatch] = Field(..., min_length=1, max_length=MAX_CANDIDATE_CLIPS)


class WorkerHeartbeatRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    target: str = Field(default="windows", pattern="^windows$")
    device: str = Field(default="cuda:0", max_length=40)
    gpu_name: str = Field(default="", max_length=120)
    platform: str = Field(default="", max_length=200)


class WorkerClaimRequest(BaseModel):
    worker_id: str = Field(min_length=1, max_length=120)
    target: str = Field(default="windows", pattern="^windows$")
    device: str = Field(default="cuda:0", max_length=40)


class WorkerCompleteRequest(BaseModel):
    job_id: str = Field(min_length=1, max_length=80)
    worker_id: str = Field(min_length=1, max_length=120)
    status: str = Field(pattern="^(succeeded|failed)$")
    manifest: dict[str, Any] | None = None
    error: str | None = None


def _check_job_access(job: JobRecord | None, user: UserSession) -> JobRecord:
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not user.is_owner and job.requester_email.lower() != user.email.lower():
        raise HTTPException(status_code=403, detail="Forbidden")
    return job


def create_app(
    *,
    settings: Settings | None = None,
    repo: JobRepository | None = None,
    storage: StorageAdapter | None = None,
    publisher: ResultPublisher | None = None,
    router: WorkerRouter | None = None,
    preview_extractor=extract_preview_frame,
    reel_builder=concat_clips_to_reel,
    oauth_exchanger=exchange_google_code,
    run_local_in_background: bool = True,
    gcp_client: Any = None,
    enable_cloud_watcher: bool = True,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    job_repo = repo or PostgresJobRepository(cfg.database_url)
    storage_adapter = storage or build_storage(cfg)
    result_publisher = publisher or build_publisher(cfg)
    active_gcp_client = (
        gcp_client
        if gcp_client is not None
        else (
            GcpBatchHttpClient(cfg)
            if (cfg.gcp_project_id and cfg.gcp_batch_image_uri and cfg.gcp_worker_sa_email)
            else None
        )
    )
    worker_router = router or build_worker_router(cfg, job_repo, gcp_client=active_gcp_client)

    watcher_stop = threading.Event()
    watcher_thread: threading.Thread | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal watcher_thread
        job_repo.init_schema()
        control_loop = getattr(_app.state, "cloud_control_loop", None)
        if enable_cloud_watcher and cfg.enable_in_process_dispatcher and control_loop is not None:
            def _watch_loop() -> None:
                while not watcher_stop.wait(cfg.gcp_poll_interval_s):
                    try:
                        control_loop.run_once()
                    except Exception:
                        pass

            watcher_thread = threading.Thread(target=_watch_loop, name="cloud-control-loop", daemon=True)
            watcher_thread.start()
        try:
            yield
        finally:
            watcher_stop.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=2.0)
            job_repo.close()

    app = FastAPI(title="highlight-generator API", version="0.1.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.repo = job_repo
    app.state.storage = storage_adapter
    app.state.publisher = result_publisher
    app.state.router = worker_router

    def finalize_job_result(job_id: str) -> JobRecord:
        return _finalize_job_result(
            job_id,
            repo=job_repo,
            storage=storage_adapter,
            publisher=result_publisher,
        )

    app.state.finalize_job_result = finalize_job_result
    has_cloud_target = any(t not in {"windows", "local"} for t in worker_router.dispatchers)
    app.state.cloud_dispatcher = (
        CloudJobDispatcher(
            settings=cfg,
            repo=job_repo,
            storage=storage_adapter,
            router=worker_router,
        )
        if storage_adapter.mode != "local" and has_cloud_target
        else None
    )
    app.state.gcp_reconciler = (
        GcpJobReconciler(
            settings=cfg,
            repo=job_repo,
            storage=storage_adapter,
            router=worker_router,
            gcp_client=active_gcp_client,
            finalize_job_result=finalize_job_result,
        )
        if active_gcp_client is not None and "gcp" in worker_router.dispatchers
        else None
    )
    app.state.cloud_control_loop = (
        CloudControlLoop(
            dispatcher=app.state.cloud_dispatcher,
            reconciler=app.state.gcp_reconciler,
        )
        if (app.state.cloud_dispatcher is not None or app.state.gcp_reconciler is not None)
        else None
    )

    def _run_local_job_sync(job_id: str, spec: WorkerJobSpec) -> None:
        job_repo.update_job(job_id, status=JobStatus.RUNNING, assigned_target="local", assigned_worker_id="local")
        try:
            worker_router.dispatch(spec, target="local")
        except Exception as exc:
            job_repo.update_job(
                job_id,
                status=JobStatus.FAILED,
                error_message=redact_text_urls(f"{type(exc).__name__}: {exc}"),
            )
            return
        finalize_job_result(job_id)

    def current_user(request: Request) -> UserSession:
        if cfg.auth_mode == "local":
            email = cfg.local_auth_email
            return UserSession(email=email, name="Local User", is_owner=(email == cfg.owner_email))
        token = request.cookies.get(SESSION_COOKIE_NAME, "")
        try:
            return verify_session_token(
                token,
                secret=cfg.session_secret,
                owner_email=cfg.owner_email,
                allowed_emails=cfg.allowed_emails,
            )
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from None

    def require_worker_auth(authorization: str | None = Header(default=None)) -> None:
        try:
            verify_worker_bearer(authorization, expected_token=cfg.worker_token)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from None

    def _supports_local_polling() -> bool:
        return isinstance(storage_adapter, LocalDiskStorage) and storage_adapter.supports_signed_local_par

    def _exposed_targets() -> list[str]:
        if storage_adapter.mode == "local":
            local_targets: set[str] = set()
            if "local" in worker_router.dispatchers:
                local_targets.add("local")
            if _supports_local_polling():
                local_targets.add("windows")
            if cfg.enabled_targets:
                filtered = local_targets & set(cfg.enabled_targets)
                if filtered:
                    local_targets = filtered
            return sorted(local_targets)
        if cfg.enabled_targets:
            return sorted(t for t in cfg.enabled_targets if t in {"windows", "gcp", "tencent"})
        remote_targets = {t for t in worker_router.dispatchers.keys() if t != "local"}
        if cfg.worker_token or "windows" in cfg.worker_fallback_order:
            remote_targets.add("windows")
        return sorted(remote_targets)

    def _effective_default_target() -> str:
        if storage_adapter.mode == "local" and cfg.worker_default_target == "auto" and not _supports_local_polling():
            return "local"
        return cfg.worker_default_target

    # --- Health & Auth ---

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "auth_mode": cfg.auth_mode,
            "storage_mode": storage_adapter.mode,
            "publisher_mode": result_publisher.mode,
            "allow_file_upload": cfg.allow_file_upload,
            "default_target": _effective_default_target(),
        }

    @app.get("/api/me")
    def get_me(user: UserSession = Depends(current_user)) -> dict[str, Any]:
        return {
            "email": user.email,
            "name": user.name,
            "is_owner": user.is_owner,
            "auth_mode": cfg.auth_mode,
            "storage_mode": storage_adapter.mode,
            "publisher_mode": result_publisher.mode,
            "allow_file_upload": cfg.allow_file_upload,
            "default_target": _effective_default_target(),
            "available_targets": _exposed_targets(),
        }

    @app.get("/auth/login")
    def auth_login() -> Response:
        if cfg.auth_mode == "local":
            return RedirectResponse(url="/", status_code=302)
        state = new_oauth_state()
        url = build_google_login_url(cfg, state=state)
        resp = RedirectResponse(url=url, status_code=302)
        resp.set_cookie(
            OAUTH_STATE_COOKIE_NAME,
            state,
            max_age=600,
            httponly=True,
            secure=cfg.cookie_secure,
            samesite="lax",
        )
        return resp

    @app.get("/auth/callback")
    def auth_callback(request: Request, code: str = "", state: str = "") -> Response:
        if cfg.auth_mode == "local":
            return RedirectResponse(url="/", status_code=302)
        expected_state = request.cookies.get(OAUTH_STATE_COOKIE_NAME, "")
        if not state or not expected_state or state != expected_state:
            raise HTTPException(status_code=400, detail="Invalid OAuth state")
        if not code:
            raise HTTPException(status_code=400, detail="Missing OAuth authorization code")
        try:
            session = oauth_exchanger(cfg, code=code)
        except AuthError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None

        token = create_session_token(
            email=session.email,
            name=session.name,
            secret=cfg.session_secret,
            ttl_s=cfg.session_ttl_s,
        )
        resp = RedirectResponse(url="/", status_code=302)
        resp.delete_cookie(OAUTH_STATE_COOKIE_NAME)
        resp.set_cookie(
            SESSION_COOKIE_NAME,
            token,
            max_age=cfg.session_ttl_s,
            httponly=True,
            secure=cfg.cookie_secure,
            samesite="lax",
        )
        return resp

    @app.post("/auth/logout")
    def auth_logout() -> JSONResponse:
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE_NAME)
        return resp

    # --- Workers Status & Windows PC Outbound Pull Endpoints ---

    @app.get("/api/workers")
    def list_workers(_user: UserSession = Depends(current_user)) -> dict[str, Any]:
        now = utcnow()
        cutoff = now - timedelta(seconds=cfg.windows_heartbeat_ttl_s)
        heartbeats = job_repo.list_heartbeats()
        gcp_disp = worker_router.dispatchers.get("gcp")
        gcp_spot_plan = (
            [c.label for c in gcp_disp.config.candidate_plan()]
            if isinstance(gcp_disp, GcpBatchDispatcher)
            else []
        )
        return {
            "configured_targets": _exposed_targets(),
            "default_target": _effective_default_target(),
            "fallback_order": list(cfg.worker_fallback_order),
            "gcp_spot_plan": gcp_spot_plan,
            "pending_jobs": job_repo.count_queued_jobs(),
            "max_cloud_concurrent_jobs": cfg.max_cloud_concurrent_jobs,
            "windows_online": any(h.target == "windows" and h.last_seen_at >= cutoff for h in heartbeats),
            "workers": [h.to_public_dict(online=(h.last_seen_at >= cutoff)) for h in heartbeats],
        }

    @app.post("/api/worker/heartbeat")
    def worker_heartbeat(body: WorkerHeartbeatRequest, _auth: None = Depends(require_worker_auth)) -> dict[str, Any]:
        rec = job_repo.upsert_heartbeat(
            body.worker_id,
            target=body.target,
            device=body.device,
            gpu_name=body.gpu_name,
            platform=body.platform,
        )
        return {"ok": True, "worker": rec.to_public_dict(online=True)}

    @app.post("/api/worker/claim")
    def worker_claim(body: WorkerClaimRequest, _auth: None = Depends(require_worker_auth)) -> Response:
        job_repo.upsert_heartbeat(body.worker_id, target=body.target, device=body.device)
        claimed_job = job_repo.claim_next_pending_job(
            allowed_requested_targets=(body.target, "auto"),
            assigned_target=body.target,
            worker_id=body.worker_id,
            auto_grace_s=0.0,
            retry_backoff_s=0.0,
        )
        if claimed_job is None:
            return Response(status_code=204)
        try:
            spec, result_key = build_worker_job_spec(
                claimed_job,
                settings=cfg,
                storage=storage_adapter,
                remote_worker=True,
            )
            attempts = [list(a) for a in (claimed_job.dispatch_attempts or [])]
            attempts.append([body.target, "claimed"])
            job_repo.update_job(
                claimed_job.id,
                storage_result_key=result_key,
                dispatch_attempts=attempts,
                worker_env=None,
            )
        except Exception as exc:
            job_repo.update_job(
                claimed_job.id,
                status=JobStatus.QUEUED,
                assigned_target=None,
                assigned_worker_id=None,
                worker_env=None,
            )
            raise HTTPException(
                status_code=500,
                detail=redact_text_urls(f"Failed to prepare worker I/O ({type(exc).__name__})"),
            ) from None
        env = spec.to_worker_env(target=body.target, device=body.device)
        return JSONResponse({"job_id": claimed_job.id, "env": env})

    @app.get("/api/worker/jobs/{job_id}/input")
    def worker_download_local_input(job_id: str, exp: int, sig: str) -> FileResponse:
        if not isinstance(storage_adapter, LocalDiskStorage) or not storage_adapter.verify_local_par(
            job_id, "read", exp, sig
        ):
            raise HTTPException(status_code=403, detail="Invalid or expired local transfer signature")
        job = job_repo.get_job(job_id)
        if job is None or not job.storage_input_key:
            raise HTTPException(status_code=404, detail="Input video not found")
        input_path = storage_adapter.resolve_local_file(job.storage_input_key)
        if not input_path.is_file():
            raise HTTPException(status_code=404, detail="Input video file missing")
        return FileResponse(input_path, media_type="application/octet-stream", filename=job.video_name)

    @app.put("/api/worker/jobs/{job_id}/result")
    async def worker_upload_local_result(job_id: str, exp: int, sig: str, request: Request) -> Response:
        if not isinstance(storage_adapter, LocalDiskStorage) or not storage_adapter.verify_local_par(
            job_id, "write", exp, sig
        ):
            raise HTTPException(status_code=403, detail="Invalid or expired local transfer signature")
        job = job_repo.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        result_key = job.storage_result_key or f"results/{job_id}/result.tar"
        content_range = request.headers.get("content-range")
        if content_range:
            try:
                received, complete = await storage_adapter.save_upload_chunk(
                    result_key,
                    request.stream(),
                    content_range=content_range,
                    max_bytes=cfg.max_upload_bytes,
                )
            except ChunkOrderError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            if complete:
                return JSONResponse({"ok": True, "complete": True, "bytes_written": received}, status_code=200)
            return JSONResponse({"ok": True, "complete": False, "bytes_received": received}, status_code=202)
        try:
            written = await storage_adapter.save_upload_stream(
                result_key,
                request.stream(),
                max_bytes=cfg.max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return JSONResponse({"ok": True, "complete": True, "bytes_written": written}, status_code=200)

    @app.post("/api/worker/complete")
    def worker_complete(
        body: WorkerCompleteRequest,
        background_tasks: BackgroundTasks,
        _auth: None = Depends(require_worker_auth),
    ) -> dict[str, Any]:
        job = job_repo.get_job(body.job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if body.status == "succeeded" and job.status in {JobStatus.PUBLISHING, JobStatus.DONE}:
            return {"ok": True, "status": str(job.status)}
        if job.status != JobStatus.RUNNING:
            raise HTTPException(status_code=409, detail=f"Job is not running (status={job.status})")
        if job.assigned_worker_id and job.assigned_worker_id != body.worker_id:
            raise HTTPException(status_code=409, detail="Worker does not own this job")
        if body.status == "failed":
            safe_error = redact_text_urls(body.error or "Worker reported failure")
            updated = job_repo.update_job(
                body.job_id,
                status=JobStatus.FAILED,
                error_message=safe_error,
                worker_env=None,
            )
            storage_adapter.cleanup_job_temp(
                input_key=job.storage_input_key,
                result_key=job.storage_result_key,
            )
            return {"ok": True, "status": str(updated.status)}

        if run_local_in_background:
            job_repo.update_job(body.job_id, status=JobStatus.PUBLISHING, manifest_json=body.manifest)
            background_tasks.add_task(finalize_job_result, body.job_id)
            return {"ok": True, "status": str(JobStatus.PUBLISHING)}
        updated = finalize_job_result(body.job_id)
        return {"ok": True, "status": str(updated.status)}

    # --- User Job Lifecycle Routes ---

    @app.post("/api/jobs")
    def create_job(body: CreateJobRequest, user: UserSession = Depends(current_user)) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        requested_target = body.target or _effective_default_target()
        if requested_target == "auto" and storage_adapter.mode == "local":
            exposed = _exposed_targets()
            requested_target = "windows" if ("local" not in exposed and "windows" in exposed) else "local"

        youtube_url: str | None = None
        storage_input_key: str | None = None
        upload_payload: dict[str, str] | None = None
        initial_status = JobStatus.CREATED

        if body.source_type == "youtube":
            if not body.youtube_url:
                raise HTTPException(status_code=422, detail="youtube_url is required when source_type='youtube'")
            try:
                youtube_url, vid = validate_youtube_url(body.youtube_url)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            video_name = sanitize_video_name(f"{vid}.mp4" if vid else body.video_name)
            initial_status = JobStatus.PREVIEW_READY
        else:
            if not cfg.allow_file_upload:
                raise HTTPException(
                    status_code=400,
                    detail="Direct file upload is disabled on this server; provide a YouTube URL",
                )
            video_name = sanitize_video_name(body.video_name)
            upload_target = storage_adapter.prepare_upload(job_id, video_name)
            storage_input_key = upload_target.storage_key
            upload_payload = {
                "url": upload_target.upload_url,
                "method": upload_target.method,
            }

        job = JobRecord(
            id=job_id,
            requester_email=user.email,
            title=body.title.strip(),
            source_type=body.source_type,
            source_youtube_url=youtube_url,
            video_name=video_name,
            sport=body.sport,
            detail_backend=body.detail_backend,
            requested_target=requested_target,
            status=initial_status,
            storage_input_key=storage_input_key,
        )
        created = job_repo.create_job(job)
        return {"job": created.to_public_dict(), "upload": upload_payload}

    @app.put("/api/jobs/{job_id}/upload")
    async def upload_local_video(
        job_id: str,
        request: Request,
        user: UserSession = Depends(current_user),
    ) -> dict[str, Any]:
        if not cfg.allow_file_upload:
            raise HTTPException(status_code=400, detail="Direct file upload is disabled on this server")
        if not isinstance(storage_adapter, LocalDiskStorage):
            raise HTTPException(status_code=400, detail="Direct local upload is only enabled in STORAGE_MODE=local")
        job = _check_job_access(job_repo.get_job(job_id), user)
        if not job.storage_input_key:
            raise HTTPException(status_code=400, detail="Job does not expect file upload")
        try:
            written = await storage_adapter.save_upload_stream(
                job.storage_input_key,
                request.stream(),
                max_bytes=cfg.max_upload_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        updated = job_repo.update_job(job_id, status=JobStatus.UPLOADED)
        return {"ok": True, "bytes_written": written, "job": updated.to_public_dict()}

    @app.post("/api/jobs/{job_id}/uploaded")
    def mark_uploaded_and_preview(job_id: str, user: UserSession = Depends(current_user)) -> dict[str, Any]:
        if not cfg.allow_file_upload:
            raise HTTPException(status_code=400, detail="Direct file upload is disabled on this server")
        job = _check_job_access(job_repo.get_job(job_id), user)
        if not job.storage_input_key:
            raise HTTPException(status_code=400, detail="Job has no uploaded video object")
        source = storage_adapter.get_preview_source(job.storage_input_key)
        preview_out = storage_adapter.preview_file_path(job_id)
        try:
            preview_extractor(source, preview_out)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Preview extraction failed: {exc}") from None
        updated = job_repo.update_job(job_id, status=JobStatus.PREVIEW_READY, preview_path=str(preview_out))
        return {
            "job": updated.to_public_dict(),
            "preview_url": f"/api/jobs/{job_id}/preview.jpg",
        }

    @app.get("/api/jobs/{job_id}/preview.jpg")
    def get_preview(job_id: str, user: UserSession = Depends(current_user)) -> FileResponse:
        job = _check_job_access(job_repo.get_job(job_id), user)
        if not job.preview_path or not Path(job.preview_path).is_file():
            raise HTTPException(status_code=404, detail="Preview image not available")
        return FileResponse(job.preview_path, media_type="image/jpeg")

    @app.post("/api/jobs/{job_id}/start")
    def start_job(
        job_id: str,
        body: StartJobRequest,
        user: UserSession = Depends(current_user),
    ) -> dict[str, Any]:
        job = _check_job_access(job_repo.get_job(job_id), user)
        if job.status in {JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.PUBLISHING, JobStatus.DONE}:
            raise HTTPException(status_code=409, detail=f"Job is already in status {job.status}")

        # 1. Validate court.json BEFORE checking GPU capacity or creating PAR URLs.
        try:
            validated_court = validate_court_payload(body.court)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        # 2. Enforce daily rate limits and target/storage compatibility before queuing.
        since_24h = utcnow() - timedelta(hours=24)
        if job_repo.count_started_jobs_since(since_24h) >= cfg.max_daily_jobs:
            raise HTTPException(status_code=429, detail="Daily job limit reached")

        exposed = _exposed_targets()
        chosen_target = body.target or job.requested_target or _effective_default_target()
        if storage_adapter.mode == "local":
            if chosen_target == "auto":
                if "local" not in exposed and "windows" in exposed:
                    chosen_target = "windows"
                elif _supports_local_polling() and job_repo.has_online_worker(
                    "windows", ttl_s=cfg.windows_heartbeat_ttl_s
                ):
                    chosen_target = "windows"
                else:
                    chosen_target = "local"
            elif chosen_target == "windows" and not _supports_local_polling():
                raise HTTPException(
                    status_code=400,
                    detail="Local polling worker requires WORKER_TOKEN in STORAGE_MODE=local",
                )
            elif chosen_target not in {"local", "windows"}:
                raise HTTPException(
                    status_code=400,
                    detail="Cloud worker targets (gcp/tencent) require STORAGE_MODE=oci",
                )
            if chosen_target == "local" and "local" not in exposed:
                raise HTTPException(
                    status_code=400,
                    detail="Worker target 'local' is not configured",
                )

        start_params = {
            "max_highlights": body.max_highlights,
            "highlight_budget": body.highlight_budget,
            "max_candidate_clips": body.max_candidate_clips,
            "motion_before": body.motion_before,
            "motion_after": body.motion_after,
            "seed_percentile": body.seed_percentile,
        }

        if chosen_target == "local":
            if job_repo.count_active_jobs() >= cfg.max_concurrent_jobs:
                raise HTTPException(status_code=429, detail="Max concurrent jobs limit reached; try again later")
            stored = job_repo.update_job(
                job_id,
                requested_target="local",
                court_json=validated_court,
                start_params=start_params,
                error_message=None,
            )
            try:
                spec, result_key = build_worker_job_spec(
                    stored,
                    settings=cfg,
                    storage=storage_adapter,
                    remote_worker=False,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            job_repo.update_job(job_id, storage_result_key=result_key)
            if run_local_in_background:
                updated = job_repo.update_job(
                    job_id,
                    status=JobStatus.QUEUED,
                    assigned_target="local",
                    dispatch_attempts=[["local", "queued"]],
                )
                thread = threading.Thread(target=_run_local_job_sync, args=(job_id, spec), daemon=True)
                thread.start()
                return {"job": updated.to_public_dict()}
            _run_local_job_sync(job_id, spec)
            final = job_repo.get_job(job_id)
            assert final is not None
            return {"job": final.to_public_dict()}

        if chosen_target != "auto" and chosen_target not in exposed:
            raise HTTPException(status_code=400, detail=f"Worker target {chosen_target!r} is not configured")
        if job_repo.count_queued_jobs() >= cfg.max_queued_jobs:
            raise HTTPException(status_code=429, detail="Pending job queue is full; try again later")

        # Decoupled remote queue: persist metadata + status=QUEUED only.
        # PAR tokens and cloud submissions happen lazily when Windows claims or CloudJobDispatcher dispatches.
        updated = job_repo.update_job(
            job_id,
            requested_target=chosen_target,
            assigned_target=None,
            assigned_worker_id=None,
            remote_job_ref=None,
            status=JobStatus.QUEUED,
            court_json=validated_court,
            start_params=start_params,
            worker_env=None,
            dispatch_attempts=[],
            error_message=None,
        )
        return {"job": updated.to_public_dict()}

    @app.get("/api/jobs")
    def list_jobs(limit: int = 50, user: UserSession = Depends(current_user)) -> dict[str, Any]:
        bounded = max(1, min(limit, 200))
        items = job_repo.list_jobs(requester_email=None if user.is_owner else user.email, limit=bounded)
        return {"jobs": [j.to_public_dict() for j in items]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, user: UserSession = Depends(current_user)) -> dict[str, Any]:
        job = _check_job_access(job_repo.get_job(job_id), user)
        return {"job": job.to_public_dict()}

    @app.post("/api/jobs/{job_id}/reel")
    def build_custom_reel(
        job_id: str,
        body: BuildCustomReelRequest,
        user: UserSession = Depends(current_user),
    ) -> dict[str, Any]:
        job = _check_job_access(job_repo.get_job(job_id), user)
        if job.status != JobStatus.DONE or not job.publish_result:
            raise HTTPException(status_code=409, detail="Custom reel creation requires a completed job")
        try:
            reel_entry = result_publisher.build_custom_reel(
                job,
                body.candidate_ids,
                order=body.order,
                reel_builder=reel_builder,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except FfmpegUnavailableError:
            raise HTTPException(status_code=503, detail="Video stitching service is unavailable on this server") from None
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Published candidate clip file not found") from None
        except Exception as exc:
            safe_err = redact_text_urls(type(exc).__name__)
            raise HTTPException(status_code=500, detail=f"Custom reel creation failed ({safe_err})") from None

        updated = job_repo.upsert_custom_reel(job_id, reel_entry, max_items=20)
        return {**reel_entry, "job": updated.to_public_dict()}

    @app.patch("/api/jobs/{job_id}/candidates")
    def update_candidates(
        job_id: str,
        body: UpdateCandidatesRequest,
        user: UserSession = Depends(current_user),
    ) -> dict[str, Any]:
        job = _check_job_access(job_repo.get_job(job_id), user)
        if job.status != JobStatus.DONE or not job.publish_result:
            raise HTTPException(status_code=409, detail="Candidate annotations require a completed job")
        patch_map: dict[str, dict[str, Any]] = {}
        for item in body.updates:
            if item.id in patch_map:
                raise HTTPException(status_code=422, detail=f"Duplicate candidate id in updates: {item.id}")
            if item.hidden is None and item.label is None:
                raise HTTPException(status_code=422, detail=f"Update for {item.id} must specify hidden or label")
            patch: dict[str, Any] = {}
            if item.hidden is not None:
                patch["hidden"] = item.hidden
            if item.label is not None:
                patch["label"] = item.label
            patch_map[item.id] = patch
        try:
            updated = job_repo.update_candidate_annotations(job_id, patch_map)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except KeyError:
            raise HTTPException(status_code=404, detail="Job not found") from None
        return {"job": updated.to_public_dict()}

    @app.get("/api/jobs/{job_id}/files/{file_path:path}")
    def download_local_result(job_id: str, file_path: str, user: UserSession = Depends(current_user)) -> FileResponse:
        if not isinstance(result_publisher, LocalFolderPublisher):
            raise HTTPException(status_code=404, detail="Local file serving is disabled in cloud publisher mode")
        _check_job_access(job_repo.get_job(job_id), user)
        try:
            resolved = result_publisher.resolve_published_file(job_id, file_path)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="File not found") from None
        return FileResponse(resolved)

    # --- Optional Same-Origin Static Frontend (Zero Separate Frontend Pod) ---
    index_html = cfg.frontend_dist_dir / "index.html"
    assets_dir = cfg.frontend_dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")
    if index_html.is_file():
        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(index_html)

    static_root_files = {
        "favicon.svg": "image/svg+xml",
        "favicon.ico": "image/x-icon",
        "apple-touch-icon.png": "image/png",
        "icon-192.png": "image/png",
        "icon-512.png": "image/png",
        "icon-512-transparent.png": "image/png",
        "site.webmanifest": "application/manifest+json",
    }
    for filename, media_type in static_root_files.items():
        candidate_path = cfg.frontend_dist_dir / filename
        if candidate_path.is_file():
            def _make_static_route(file_path: Path, content_type: str):
                def _serve_static_root_file() -> FileResponse:
                    return FileResponse(file_path, media_type=content_type)
                return _serve_static_root_file

            app.add_api_route(
                f"/{filename}",
                _make_static_route(candidate_path, media_type),
                methods=["GET"],
                include_in_schema=False,
            )

    return app


def _create_default_app() -> FastAPI:
    return create_app()


app = None  # Lazy ASGI factory: run with `uvicorn app.main:create_app --factory`
