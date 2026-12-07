"""Bridge between backend PostgreSQL jobs and `worker.dispatch` targets."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import sys
from typing import Any

import httpx

from app.config import REPO_ROOT, Settings
from app.db.repository import JobRepository

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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

        if resp.status_code in {429, 503} or "RESOURCE_POOL_EXHAUSTED" in resp.text:
            raise TargetUnavailableError(f"GCP Spot capacity unavailable (HTTP {resp.status_code})")
        if resp.status_code not in {200, 201}:
            raise RuntimeError(f"GCP Batch submit failed (HTTP {resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        return str(data.get("name") or f"{endpoint_url}/{gcp_job_id}")

    def get_job_state(self, remote_job_name: str) -> str:
        token = self._access_token()
        url = (
            remote_job_name
            if remote_job_name.startswith("https://")
            else f"https://batch.googleapis.com/v1/{remote_job_name.lstrip('/')}"
        )
        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=20.0)
        try:
            resp = client.get(url, headers={"Authorization": f"Bearer {token}"})
        finally:
            if close_client:
                client.close()
        if resp.status_code != 200:
            raise RuntimeError(f"GCP Batch status check failed (HTTP {resp.status_code})")
        return str(resp.json().get("status", {}).get("state", "STATE_UNSPECIFIED"))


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
                region=settings.gcp_region,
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
