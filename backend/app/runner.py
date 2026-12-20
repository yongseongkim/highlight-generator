"""Bridge between backend PostgreSQL jobs and `worker.dispatch` targets."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Callable

import httpx

from app.config import REPO_ROOT, Settings
from app.db.repository import JobRepository
from app.models import JobRecord, JobStatus, utcnow
from app.publisher import ResultPublisher
from app.storage import StorageAdapter

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.contracts import (  # noqa: E402
    DEFAULT_HIGHLIGHT_BUDGET_S,
    DEFAULT_MAX_CANDIDATE_CLIPS,
    DEFAULT_MAX_HIGHLIGHTS,
)
from worker.dispatch import (  # noqa: E402
    DispatchResult,
    GcpBatchConfig,
    GcpBatchDispatcher,
    LocalWorkerDispatcher,
    TargetUnavailableError,
    TencentSpotConfig,
    TencentSpotDispatcher,
    WorkerDispatcher,
    WorkerJobSpec,
    WorkerRouter,
)
from worker.poll_agent import redact_text_urls  # noqa: E402

logger = logging.getLogger(__name__)

_GCP_SPOT_UNAVAILABLE_TOKENS = (
    "RESOURCE_POOL_EXHAUSTED",
    "ZONE_RESOURCE_POOL_EXHAUSTED",
    "STOCKOUT",
    "PREEMPTED",
    "QUOTA_EXCEEDED",
    "DOES NOT EXIST IN ZONE",
    "NOT SUPPORTED IN",
    "UNSUPPORTED MACHINE",
    "UNSUPPORTED ACCELERATOR",
)


@dataclass(frozen=True)
class GcpJobStatus:
    state: str
    description: str = ""
    spot_unavailable: bool = False


def is_gcp_spot_unavailable_text(text: str) -> bool:
    """Detect Spot capacity exhaustion or unsupported GPU/region responses from GCP Batch."""
    upper = text.upper()
    if any(token in upper for token in _GCP_SPOT_UNAVAILABLE_TOKENS):
        return True
    return "ACCELERATOR" in upper and ("NOT AVAILABLE" in upper or "NOT FOUND" in upper or "DOES NOT EXIST" in upper)


class PostgresWindowsDispatcher:
    """Windows PC pull-queue dispatcher backed directly by PostgreSQL jobs & heartbeats."""

    target = "windows"

    def __init__(self, repo: JobRepository, *, heartbeat_ttl_s: float = 90.0, device: str = "cuda:0") -> None:
        self.repo = repo
        self.heartbeat_ttl_s = heartbeat_ttl_s
        self.device = device

    def is_available(self) -> bool:
        return self.repo.has_online_worker(self.target, ttl_s=self.heartbeat_ttl_s)

    def submit(self, spec: WorkerJobSpec) -> DispatchResult:
        if not self.is_available():
            raise TargetUnavailableError("No online Windows PC worker heartbeat")
        if spec.input_file is not None:
            raise ValueError("Windows remote worker requires input_par_url or youtube_url, not input_file")
        if spec.result_par_url is None:
            raise ValueError("Windows remote worker requires result_par_url")
        env = spec.to_worker_env(target=self.target, device=self.device)
        self.repo.enqueue_for_worker(spec.job_id, self.target, env)
        return DispatchResult(
            target=self.target,
            job_id=spec.job_id,
            status="queued",
            remote_ref=f"windows-db-queue:{spec.job_id}",
            payload={"summary": spec.to_redacted_summary()},
        )


class GcpBatchHttpClient:
    """Minimal GCP Batch v1 REST client using google-auth Service Account credentials."""

    def __init__(self, settings: Settings, *, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._http_client = http_client

    def _load_sa_info(self) -> dict[str, Any]:
        if self.settings.gcp_sa_json_b64:
            return json.loads(base64.b64decode(self.settings.gcp_sa_json_b64).decode("utf-8"))
        if self.settings.gcp_sa_json_file:
            return json.loads(Path(self.settings.gcp_sa_json_file).read_text(encoding="utf-8"))
        raise RuntimeError("Configure GCP_SA_JSON_B64 or GCP_SA_JSON_FILE to submit GCP Batch jobs")

    def _access_token(self) -> str:
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_info(
            self._load_sa_info(),
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
        creds.refresh(Request())
        assert creds.token is not None
        return str(creds.token)

    def submit_job(self, endpoint_url: str, gcp_job_id: str, payload: dict[str, Any]) -> str:
        token = self._access_token()
        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=30.0)
        try:
            resp = client.post(
                f"{endpoint_url}?job_id={gcp_job_id}",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
        finally:
            if close_client:
                client.close()

        if resp.status_code in {429, 503} or is_gcp_spot_unavailable_text(resp.text):
            raise TargetUnavailableError(f"GCP Spot capacity unavailable (HTTP {resp.status_code})")
        if resp.status_code not in {200, 201}:
            raise RuntimeError(f"GCP Batch submit failed (HTTP {resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        return str(data.get("name") or f"{endpoint_url}/{gcp_job_id}")

    def _job_url(self, remote_job_name: str) -> str:
        return (
            remote_job_name
            if remote_job_name.startswith("https://")
            else f"https://batch.googleapis.com/v1/{remote_job_name.lstrip('/')}"
        )

    def get_job_status(self, remote_job_name: str) -> GcpJobStatus:
        token = self._access_token()
        url = self._job_url(remote_job_name)
        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=20.0)
        try:
            resp = client.get(url, headers={"Authorization": f"Bearer {token}"})
        finally:
            if close_client:
                client.close()
        if resp.status_code != 200:
            raise RuntimeError(f"GCP Batch status check failed (HTTP {resp.status_code})")
        status_obj = resp.json().get("status") or {}
        state = str(status_obj.get("state", "STATE_UNSPECIFIED"))
        events = status_obj.get("statusEvents") or []
        descriptions = [str(ev.get("description", "")).strip() for ev in events if isinstance(ev, dict) and ev.get("description")]
        joined = " | ".join(descriptions[-3:])
        spot_unavail = any(is_gcp_spot_unavailable_text(desc) for desc in descriptions)
        return GcpJobStatus(state=state, description=joined, spot_unavailable=spot_unavail)

    def get_job_state(self, remote_job_name: str) -> str:
        return self.get_job_status(remote_job_name).state

    def delete_job(self, remote_job_name: str) -> None:
        """Cancel/delete a GCP Batch job idempotently (200/202/204/404 treated as success)."""
        token = self._access_token()
        url = self._job_url(remote_job_name)
        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=20.0)
        try:
            resp = client.delete(url, headers={"Authorization": f"Bearer {token}"})
        finally:
            if close_client:
                client.close()
        if resp.status_code not in {200, 202, 204, 404}:
            raise RuntimeError(f"GCP Batch delete failed (HTTP {resp.status_code})")


def sign_tencent_tc3_headers(
    *,
    secret_id: str,
    secret_key: str,
    service: str,
    host: str,
    action: str,
    version: str,
    region: str,
    payload_json: str,
    timestamp: int | None = None,
) -> dict[str, str]:
    """Compute Tencent Cloud API v3 TC3-HMAC-SHA256 authorization headers."""
    ts = int(datetime.now(timezone.utc).timestamp()) if timestamp is None else timestamp
    date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
    content_type = "application/json; charset=utf-8"

    hashed_payload = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    canonical_headers = f"content-type:{content_type}\nhost:{host}\nx-tc-action:{action.lower()}\n"
    signed_headers = "content-type;host;x-tc-action"
    canonical_request = f"POST\n/\n\n{canonical_headers}\n{signed_headers}\n{hashed_payload}"

    credential_scope = f"{date}/{service}/tc3_request"
    hashed_canonical = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
    string_to_sign = f"TC3-HMAC-SHA256\n{ts}\n{credential_scope}\n{hashed_canonical}"

    def _hmac_sha256(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    secret_date = _hmac_sha256(f"TC3{secret_key}".encode("utf-8"), date)
    secret_service = _hmac_sha256(secret_date, service)
    secret_signing = _hmac_sha256(secret_service, "tc3_request")
    signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    authorization = (
        f"TC3-HMAC-SHA256 Credential={secret_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return {
        "Authorization": authorization,
        "Content-Type": content_type,
        "Host": host,
        "X-TC-Action": action,
        "X-TC-Timestamp": str(ts),
        "X-TC-Version": version,
        "X-TC-Region": region,
    }


class TencentCvmHttpClient:
    """Minimal Tencent Cloud CVM RunInstances REST client via TC3-HMAC-SHA256."""

    def __init__(self, settings: Settings, *, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._http_client = http_client

    def run_instances(self, region: str, payload: dict[str, Any]) -> str:
        if not (self.settings.tencent_secret_id and self.settings.tencent_secret_key):
            raise RuntimeError("Configure TENCENT_SECRET_ID and TENCENT_SECRET_KEY to submit Tencent Spot jobs")
        host = "cvm.tencentcloudapi.com"
        body = json.dumps(payload, separators=(",", ":"))
        headers = sign_tencent_tc3_headers(
            secret_id=self.settings.tencent_secret_id,
            secret_key=self.settings.tencent_secret_key,
            service="cvm",
            host=host,
            action="RunInstances",
            version="2017-03-12",
            region=region,
            payload_json=body,
        )
        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=30.0)
        try:
            resp = client.post(f"https://{host}/", headers=headers, content=body.encode("utf-8"))
        finally:
            if close_client:
                client.close()

        data = resp.json().get("Response", {})
        if "Error" in data:
            code = str(data["Error"].get("Code", ""))
            msg = str(data["Error"].get("Message", ""))
            if any(tok in code for tok in ("ResourceInsufficient", "ResourcesSoldOut", "ZoneSoldOut")):
                raise TargetUnavailableError(f"Tencent Spot capacity unavailable: {code}")
            raise RuntimeError(f"Tencent CVM RunInstances failed ({code}): {msg}")
        ids = data.get("InstanceIdSet") or []
        return str(ids[0]) if ids else f"tencent:{region}:submitted"


def build_worker_router(
    settings: Settings,
    repo: JobRepository,
    *,
    local_command_runner=None,
    local_verify_checkpoints: bool = True,
    gcp_client: GcpBatchHttpClient | None = None,
    tencent_client: TencentCvmHttpClient | None = None,
) -> WorkerRouter:
    """Assemble configured dispatchers for local, Windows PC, GCP Batch, and Tencent Spot."""
    dispatchers: dict[str, WorkerDispatcher] = {
        "local": LocalWorkerDispatcher(
            device=settings.local_worker_device,
            models_dir=settings.models_dir,
            python_executable=settings.local_worker_python or None,
            command_runner=local_command_runner,
            verify_checkpoints=local_verify_checkpoints,
        ),
        "windows": PostgresWindowsDispatcher(
            repo,
            heartbeat_ttl_s=settings.windows_heartbeat_ttl_s,
            device="cuda:0",
        ),
    }

    if settings.gcp_project_id and settings.gcp_batch_image_uri and settings.gcp_worker_sa_email:
        client = gcp_client or GcpBatchHttpClient(settings)
        dispatchers["gcp"] = GcpBatchDispatcher(
            GcpBatchConfig(
                project_id=settings.gcp_project_id,
                region=settings.gcp_regions[0] if settings.gcp_regions else settings.gcp_region,
                regions=settings.gcp_regions,
                gpu_profiles=settings.gcp_gpu_profiles,
                image_uri=settings.gcp_batch_image_uri,
                service_account_email=settings.gcp_worker_sa_email,
            ),
            submit_fn=client.submit_job,
        )

    if (
        settings.tencent_image_id
        and settings.tencent_container_image
        and settings.tencent_vpc_id
        and settings.tencent_subnet_id
    ):
        tc_client = tencent_client or TencentCvmHttpClient(settings)
        dispatchers["tencent"] = TencentSpotDispatcher(
            TencentSpotConfig(
                region=settings.tencent_region,
                zone=settings.tencent_zone,
                image_id=settings.tencent_image_id,
                container_image=settings.tencent_container_image,
                vpc_id=settings.tencent_vpc_id,
                subnet_id=settings.tencent_subnet_id,
                security_group_id=settings.tencent_security_group_id,
            ),
            submit_fn=tc_client.run_instances,
        )

    return WorkerRouter(dispatchers, default_order=settings.worker_fallback_order)


def build_worker_job_spec(
    job: JobRecord,
    *,
    settings: Settings,
    storage: StorageAdapter,
    remote_worker: bool,
) -> tuple[WorkerJobSpec, str]:
    """Mint fresh worker I/O bindings (PAR URLs or local paths) and assemble WorkerJobSpec."""
    if not job.court_json:
        raise ValueError(f"Cannot build worker spec for job {job.id} without stored court_json")
    io_binding = storage.prepare_worker_io(
        job_id=job.id,
        input_key=job.storage_input_key if job.source_type == "upload" else None,
        video_name=job.video_name,
        remote_worker=remote_worker,
    )
    params = job.start_params or {}
    spec = WorkerJobSpec(
        job_id=job.id,
        court_config=job.court_json,
        input_par_url=io_binding.input_par_url if job.source_type == "upload" else None,
        youtube_url=job.source_youtube_url if job.source_type == "youtube" else None,
        input_file=io_binding.input_file if job.source_type == "upload" else None,
        result_par_url=io_binding.result_par_url,
        output_tar=io_binding.output_tar,
        video_name=job.video_name,
        sport=job.sport,
        detail_backend=job.detail_backend,
        shuttle_model=settings.worker_shuttle_model or None,
        enable_audio=settings.worker_enable_audio,
        pose_batch_size=settings.worker_pose_batch_size,
        pose_tensorrt=settings.worker_pose_tensorrt,
        video_encoder=settings.worker_video_encoder,
        vlm_api_url=settings.vlm_api_url or None,
        vlm_model=settings.vlm_model or None,
        vlm_api_key=settings.vlm_api_key or None,
        vlm_top_k=settings.vlm_top_k,
        max_highlights=int(params.get("max_highlights", DEFAULT_MAX_HIGHLIGHTS)),
        highlight_budget=float(params.get("highlight_budget", DEFAULT_HIGHLIGHT_BUDGET_S)),
        max_candidate_clips=int(params.get("max_candidate_clips", DEFAULT_MAX_CANDIDATE_CLIPS)),
        motion_before=float(params.get("motion_before", 12.0)),
        motion_after=float(params.get("motion_after", 8.0)),
        seed_percentile=float(params.get("seed_percentile", 95.0)),
        allow_http=(
            settings.public_base_url.startswith("http://127.0.0.1")
            or settings.public_base_url.startswith("http://localhost")
        ),
    )
    return spec, io_binding.result_key


def finalize_job_result(
    job_id: str,
    *,
    repo: JobRepository,
    storage: StorageAdapter,
    publisher: ResultPublisher,
) -> JobRecord:
    """Unpack result.tar, publish (local or private Google Drive), and delete temp buffer."""
    job = repo.get_job(job_id)
    if job is None:
        raise KeyError(f"Job not found: {job_id}")
    if not job.storage_result_key:
        return repo.update_job(job_id, status=JobStatus.FAILED, error_message="Missing storage_result_key")

    repo.update_job(job_id, status=JobStatus.PUBLISHING, worker_env=None)
    work_dir = Path(tempfile.mkdtemp(prefix=f"hl-publish-{job_id}-"))
    try:
        tar_path = storage.materialize_result_tar(job.storage_result_key, work_dir / "result.tar")
        manifest, publish_result = publisher.publish(job, tar_path, work_dir)
        updated = repo.update_job(
            job_id,
            status=JobStatus.DONE,
            manifest_json=manifest,
            publish_result=publish_result,
            error_message=None,
            worker_env=None,
        )
        storage.cleanup_job_temp(
            input_key=job.storage_input_key,
            result_key=job.storage_result_key,
        )
        return updated
    except Exception as exc:
        safe_err = redact_text_urls(f"{type(exc).__name__}: {exc}")
        return repo.update_job(
            job_id,
            status=JobStatus.FAILED,
            error_message=safe_err,
            worker_env=None,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


class CloudJobDispatcher:
    """Periodically claim unassigned QUEUED jobs and dispatch them to cloud Spot targets.

    Jobs with `requested_target == "windows"` are never touched here so users can queue
    zero-cost home-PC jobs safely even while their Windows PC is powered off.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        repo: JobRepository,
        storage: StorageAdapter,
        router: WorkerRouter,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.storage = storage
        self.router = router
        self.clock = clock

    def _configured_cloud_targets(self) -> tuple[str, ...]:
        ordered = [
            t
            for t in self.settings.worker_fallback_order
            if t not in {"windows", "local"} and t in self.router.dispatchers
        ]
        for t in self.router.dispatchers:
            if t not in {"windows", "local"} and t not in ordered:
                ordered.append(t)
        return tuple(ordered)

    def _auto_cloud_order(self) -> tuple[str, ...]:
        return tuple(
            t
            for t in self.settings.worker_fallback_order
            if t not in {"windows", "local"} and t in self.router.dispatchers
        )

    def dispatch_once(self) -> tuple[JobRecord | None, bool]:
        """Claim and submit at most one pending job. Returns `(job, dispatched_ok)`."""
        configured_cloud = self._configured_cloud_targets()
        if not configured_cloud:
            return None, False

        if self.repo.count_running_jobs() >= self.settings.max_concurrent_jobs:
            return None, False
        cloud_running = self.repo.count_running_jobs(targets=(*configured_cloud, "cloud_dispatching"))
        if cloud_running >= self.settings.max_cloud_concurrent_jobs:
            return None, False

        now = self.clock()
        auto_cloud_order = self._auto_cloud_order()
        allowed_targets = list(configured_cloud)
        windows_online = False
        if auto_cloud_order:
            allowed_targets.append("auto")
            if "windows" in self.settings.worker_fallback_order:
                windows_online = self.repo.has_online_worker(
                    "windows",
                    ttl_s=self.settings.windows_heartbeat_ttl_s,
                    now=now,
                )
        auto_grace_s = self.settings.auto_cloud_grace_s if windows_online else 0.0

        claimed = self.repo.claim_next_pending_job(
            allowed_requested_targets=tuple(allowed_targets),
            assigned_target="cloud_dispatching",
            worker_id="cloud-dispatcher",
            auto_grace_s=auto_grace_s,
            retry_backoff_s=self.settings.cloud_retry_backoff_s,
            now=now,
        )
        if claimed is None:
            return None, False

        prior_attempts = [list(a) for a in (claimed.dispatch_attempts or [])]
        try:
            spec, result_key = build_worker_job_spec(
                claimed,
                settings=self.settings,
                storage=self.storage,
                remote_worker=True,
            )
            if claimed.requested_target == "auto":
                if "windows" in self.settings.worker_fallback_order:
                    prior_attempts.append(
                        ["windows", "busy_grace_elapsed" if windows_online else "offline"]
                    )
                res = self.router.dispatch(spec, target="auto", fallback_order=auto_cloud_order)
            else:
                res = self.router.dispatch(spec, target=claimed.requested_target)
        except TargetUnavailableError as exc:
            # Transient Spot capacity exhaustion: return job to QUEUED for backoff retry
            # or pickup if Windows PC comes online in the meantime.
            prior_attempts.append(["cloud_dispatcher", redact_text_urls(f"retry_later:{exc}")])
            released = self.repo.update_job(
                claimed.id,
                status=JobStatus.QUEUED,
                assigned_target=None,
                assigned_worker_id=None,
                remote_job_ref=None,
                dispatch_attempts=prior_attempts,
                error_message=None,
                worker_env=None,
            )
            return released, False
        except Exception as exc:
            safe_err = redact_text_urls(f"{type(exc).__name__}: {exc}")
            prior_attempts.append(["cloud_dispatcher", "error"])
            failed = self.repo.update_job(
                claimed.id,
                status=JobStatus.FAILED,
                assigned_target=None,
                assigned_worker_id=None,
                remote_job_ref=None,
                dispatch_attempts=prior_attempts,
                error_message=safe_err,
                worker_env=None,
            )
            return failed, False

        combined = prior_attempts + [[t, r] for t, r in res.attempts]
        submitted = self.repo.update_job(
            claimed.id,
            status=JobStatus.RUNNING,
            assigned_target=res.target,
            assigned_worker_id=None,
            remote_job_ref=res.remote_ref,
            storage_result_key=result_key,
            dispatch_attempts=combined,
            error_message=None,
            worker_env=None,
        )
        return submitted, True

    def dispatch_pending(self) -> int:
        """Dispatch pending cloud-eligible jobs up to configured cloud concurrency limits."""
        dispatched = 0
        budget = max(1, self.settings.max_cloud_concurrent_jobs)
        for _ in range(budget):
            job, ok = self.dispatch_once()
            if job is None:
                break
            if ok:
                dispatched += 1
            elif job.status == JobStatus.QUEUED:
                # Avoid hot-looping on a re-queued Spot capacity failure within the same tick.
                break
        return dispatched


class GcpJobReconciler:
    """Poll active GCP Batch Spot jobs to auto-publish on success or fail over across regions/GPUs."""

    def __init__(
        self,
        *,
        settings: Settings,
        repo: JobRepository,
        storage: StorageAdapter,
        router: WorkerRouter,
        gcp_client: Any,
        finalize_job_result: Callable[[str], JobRecord],
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.storage = storage
        self.router = router
        self.gcp_client = gcp_client
        self.finalize_job_result = finalize_job_result
        self.clock = clock

    def _build_retry_spec(self, job: JobRecord) -> tuple[WorkerJobSpec, str]:
        return build_worker_job_spec(
            job,
            settings=self.settings,
            storage=self.storage,
            remote_worker=True,
        )

    def _count_tried_gcp_candidates(self, attempts: list[list[str]]) -> int:
        # Count every attempted GCP candidate entry ("gcp:<region>:<gpu>") so duplicate
        # accelerator types across different machine types still advance the plan index.
        count = sum(
            1
            for target, _reason in attempts
            if isinstance(target, str) and target.startswith("gcp:")
        )
        return count if count > 0 else 1

    def _fail_over_spot_job(self, job: JobRecord, reason: str) -> JobRecord:
        assert job.remote_job_ref is not None
        try:
            self.gcp_client.delete_job(job.remote_job_ref)
        except Exception:
            pass  # best-effort cancel before switching region/target

        prior_attempts = [list(a) for a in (job.dispatch_attempts or [])]
        next_index = self._count_tried_gcp_candidates(prior_attempts)
        prior_attempts.append(["gcp_watcher", reason])

        spec, result_key = self._build_retry_spec(job)
        gcp_dispatcher = self.router.dispatchers.get("gcp")
        if isinstance(gcp_dispatcher, GcpBatchDispatcher):
            try:
                res = gcp_dispatcher.submit(spec, start_candidate_index=next_index)
                combined = prior_attempts + [[t, r] for t, r in res.attempts]
                return self.repo.update_job(
                    job.id,
                    status=JobStatus.RUNNING,
                    assigned_target="gcp",
                    remote_job_ref=res.remote_ref,
                    storage_result_key=result_key,
                    dispatch_attempts=combined,
                    error_message=None,
                )
            except TargetUnavailableError as exc:
                prior_attempts.append(["gcp", f"unavailable:{exc}"])

        if job.requested_target == "auto" and "tencent" in self.router.dispatchers:
            try:
                tc_res = self.router.dispatch(spec, target="tencent")
                combined = prior_attempts + [[t, r] for t, r in tc_res.attempts]
                return self.repo.update_job(
                    job.id,
                    status=JobStatus.RUNNING,
                    assigned_target="tencent",
                    remote_job_ref=tc_res.remote_ref,
                    storage_result_key=result_key,
                    dispatch_attempts=combined,
                    error_message=None,
                )
            except TargetUnavailableError as exc:
                prior_attempts.append(["tencent", f"unavailable:{exc}"])

        self.storage.cleanup_job_temp(input_key=job.storage_input_key, result_key=job.storage_result_key)
        return self.repo.update_job(
            job.id,
            status=JobStatus.FAILED,
            dispatch_attempts=prior_attempts,
            error_message=redact_text_urls(f"All Spot GPU regions/targets exhausted ({reason})"),
            worker_env=None,
        )

    def reconcile_job(self, job_id: str) -> JobRecord | None:
        job = self.repo.get_job(job_id)
        if (
            job is None
            or job.assigned_target != "gcp"
            or job.status not in {JobStatus.QUEUED, JobStatus.RUNNING}
            or not job.remote_job_ref
        ):
            return None

        status = self.gcp_client.get_job_status(job.remote_job_ref)
        if status.state == "SUCCEEDED":
            return self.finalize_job_result(job.id)

        elapsed_s = (self.clock() - job.updated_at).total_seconds()
        timed_out_in_queue = (
            status.state in {"QUEUED", "SCHEDULED"}
            and elapsed_s >= self.settings.gcp_spot_queue_timeout_s
        )
        spot_exhausted = status.spot_unavailable and status.state in {"QUEUED", "SCHEDULED", "FAILED"}

        if spot_exhausted or timed_out_in_queue:
            reason = (
                f"spot_unavailable:{status.description[:120]}"
                if spot_exhausted
                else f"queue_timeout:{int(elapsed_s)}s"
            )
            return self._fail_over_spot_job(job, reason)

        if status.state == "FAILED":
            self.storage.cleanup_job_temp(input_key=job.storage_input_key, result_key=job.storage_result_key)
            detail = redact_text_urls(status.description or "GCP Batch job failed")
            return self.repo.update_job(
                job.id,
                status=JobStatus.FAILED,
                error_message=detail,
                worker_env=None,
            )

        return None

    def reconcile_all(self) -> int:
        active_jobs = [
            j
            for j in self.repo.list_jobs(limit=50)
            if j.assigned_target == "gcp" and j.status in {JobStatus.QUEUED, JobStatus.RUNNING} and j.remote_job_ref
        ]
        handled = 0
        for job in active_jobs:
            try:
                if self.reconcile_job(job.id) is not None:
                    handled += 1
            except Exception as exc:
                logger.warning(
                    "GCP job reconciliation failed for job=%s: %s",
                    job.id,
                    redact_text_urls(f"{type(exc).__name__}: {exc}"),
                )
        return handled


class CloudControlLoop:
    """Coordinate periodic cloud dispatching and GCP Batch reconciliation in one safe tick."""

    def __init__(
        self,
        *,
        dispatcher: CloudJobDispatcher | None = None,
        reconciler: GcpJobReconciler | None = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.reconciler = reconciler

    def run_once(self) -> tuple[int, int]:
        reconciled = 0
        dispatched = 0
        # Reconcile finished jobs first so newly freed GPU slots can dispatch immediately.
        if self.reconciler is not None:
            try:
                reconciled = self.reconciler.reconcile_all()
            except Exception as exc:
                logger.warning("Cloud reconciliation tick failed: %s", redact_text_urls(f"{type(exc).__name__}: {exc}"))
        if self.dispatcher is not None:
            try:
                dispatched = self.dispatcher.dispatch_pending()
            except Exception as exc:
                logger.warning("Cloud dispatch tick failed: %s", redact_text_urls(f"{type(exc).__name__}: {exc}"))
        return dispatched, reconciled
