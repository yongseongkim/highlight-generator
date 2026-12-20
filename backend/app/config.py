"""Typed environment configuration for local and OCI cloud backend deployments."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.dispatch import DEFAULT_GCP_SPOT_GPU_PROFILES, DEFAULT_GCP_SPOT_REGIONS  # noqa: E402


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_emails(raw: str) -> frozenset[str]:
    return frozenset(item.strip().lower() for item in raw.split(",") if item.strip())


def _parse_gcp_gpu_profiles(raw: str) -> tuple[tuple[str, str, int], ...]:
    items = _parse_csv(raw)
    if not items:
        return DEFAULT_GCP_SPOT_GPU_PROFILES
    profiles: list[tuple[str, str, int]] = []
    for item in items:
        parts = [p.strip() for p in item.split(":")]
        if len(parts) not in {2, 3} or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid GCP_GPU_PROFILES entry {item!r}; expected machine:accelerator[:count]")
        count = int(parts[2]) if len(parts) == 3 and parts[2] else 1
        if count < 1:
            raise ValueError(f"Accelerator count must be positive in GCP_GPU_PROFILES entry {item!r}")
        profiles.append((parts[0], parts[1], count))
    return tuple(profiles)


@dataclass(frozen=True)
class Settings:
    database_url: str
    auth_mode: str = "local"  # local | google
    storage_mode: str = "local"  # local | oci
    publisher_mode: str = "local"  # local | gdrive
    allow_file_upload: bool = True
    local_result_chunk_bytes: int = 50 * 1024 * 1024  # 50 MiB (stays under 100 MB proxy cap)
    worker_default_target: str = "local"  # local | windows | gcp | tencent | auto
    worker_fallback_order: tuple[str, ...] = ("windows", "gcp", "tencent")
    enabled_targets: tuple[str, ...] = ()

    local_data_dir: Path = BACKEND_ROOT / "data"
    local_worker_device: str = "mps"
    local_worker_python: str = ""
    local_auth_email: str = "owner@example.com"
    public_base_url: str = "http://127.0.0.1:8000"
    frontend_dist_dir: Path = REPO_ROOT / "frontend" / "dist"
    models_dir: Path = REPO_ROOT / "models"

    owner_email: str = "owner@example.com"
    allowed_emails: frozenset[str] = frozenset({"owner@example.com"})
    session_secret: str = "dev-only-insecure-session-secret"
    session_ttl_s: int = 7 * 24 * 3600
    cookie_secure: bool = False

    max_concurrent_jobs: int = 2
    max_queued_jobs: int = 20
    max_cloud_concurrent_jobs: int = 1
    max_daily_jobs: int = 10
    max_upload_bytes: int = 4 * 1024 * 1024 * 1024  # 4 GiB

    worker_token: str = ""
    windows_heartbeat_ttl_s: float = 90.0
    auto_cloud_grace_s: float = 30.0
    cloud_retry_backoff_s: float = 60.0
    cloud_dispatch_lease_s: float = 120.0
    enable_in_process_dispatcher: bool = True

    # Optional worker pipeline acceleration & quality features
    worker_shuttle_model: str = ""
    worker_enable_audio: bool = True
    worker_pose_batch_size: int = 0
    worker_pose_tensorrt: bool = False
    worker_video_encoder: str = "libx264"
    vlm_api_url: str = ""
    vlm_model: str = ""
    vlm_api_key: str = ""
    vlm_top_k: int = 12

    # Google Login OAuth (openid email profile)
    google_oauth_client_id: str = ""
    google_oauth_client_secret: str = ""

    # Owner Google Drive OAuth (drive.file scope, Production consent status)
    gdrive_client_id: str = ""
    gdrive_client_secret: str = ""
    gdrive_refresh_token: str = ""
    gdrive_root_folder_id: str = ""

    # OCI Object Storage temporary buffer
    oci_region: str = "ap-seoul-1"
    oci_namespace: str = ""
    oci_bucket_name: str = ""
    oci_auth_mode: str = "instance_principal"  # instance_principal | config_file
    oci_par_ttl_minutes: int = 60

    # GCP Batch Spot (multi-region & GPU fallback: Seoul -> Tokyo -> Osaka -> Taiwan, L4 -> T4)
    gcp_project_id: str = ""
    gcp_region: str = "asia-northeast3"
    gcp_regions: tuple[str, ...] = DEFAULT_GCP_SPOT_REGIONS
    gcp_gpu_profiles: tuple[tuple[str, str, int], ...] = DEFAULT_GCP_SPOT_GPU_PROFILES
    gcp_poll_interval_s: float = 15.0
    gcp_spot_queue_timeout_s: float = 180.0
    gcp_batch_image_uri: str = ""
    gcp_worker_sa_email: str = ""
    gcp_sa_json_b64: str = ""
    gcp_sa_json_file: str = ""

    # Tencent Cloud CVM T4 Spot
    tencent_region: str = "ap-seoul"
    tencent_zone: str = "ap-seoul-1"
    tencent_image_id: str = ""
    tencent_container_image: str = ""
    tencent_vpc_id: str = ""
    tencent_subnet_id: str = ""
    tencent_security_group_id: str = ""
    tencent_secret_id: str = ""
    tencent_secret_key: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        owner = e.get("OWNER_EMAIL", "owner@example.com").strip().lower()
        allowed = _parse_emails(e.get("ALLOWED_EMAILS", owner)) | ({owner} if owner else set())
        public_base_url = e.get("PUBLIC_BASE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
        cookie_secure_raw = e.get("COOKIE_SECURE", "").strip().lower()
        cookie_secure = (
            cookie_secure_raw in {"1", "true", "yes"}
            if cookie_secure_raw
            else public_base_url.startswith("https://")
        )
        fallback = _parse_csv(e.get("WORKER_FALLBACK_ORDER", "windows,gcp,tencent")) or ("windows", "gcp", "tencent")
        enabled_targets = tuple(t.lower() for t in _parse_csv(e.get("ENABLED_TARGETS", "")) if t.strip())
        gcp_region = e.get("GCP_REGION", "asia-northeast3").strip() or "asia-northeast3"
        raw_gcp_regions = _parse_csv(e.get("GCP_REGIONS", ""))
        if raw_gcp_regions:
            gcp_regions = raw_gcp_regions
        elif e.get("GCP_REGION", "").strip():
            # Legacy single GCP_REGION sets preferred primary region while keeping East-Asia fallbacks.
            gcp_regions = tuple(dict.fromkeys((gcp_region, *DEFAULT_GCP_SPOT_REGIONS)))
        else:
            gcp_regions = DEFAULT_GCP_SPOT_REGIONS
        gcp_gpu_profiles = _parse_gcp_gpu_profiles(e.get("GCP_GPU_PROFILES", ""))
        local_data_raw = e.get("LOCAL_DATA_DIR", str(BACKEND_ROOT / "data")).strip()
        local_data_dir = Path(local_data_raw)
        if not local_data_dir.is_absolute():
            local_data_dir = (BACKEND_ROOT / local_data_dir).resolve()

        return cls(
            database_url=e.get(
                "DATABASE_URL",
                "postgresql://highlight:highlight_dev_password@127.0.0.1:5432/highlight",
            ).strip(),
            auth_mode=e.get("AUTH_MODE", "local").strip().lower(),
            storage_mode=e.get("STORAGE_MODE", "local").strip().lower(),
            publisher_mode=e.get("PUBLISHER_MODE", "local").strip().lower(),
            allow_file_upload=(
                e.get("ALLOW_FILE_UPLOAD", "true").strip().lower() not in {"0", "false", "no"}
            ),
            local_result_chunk_bytes=max(0, int(e.get("LOCAL_RESULT_CHUNK_BYTES", str(50 * 1024 * 1024)))),
            worker_default_target=e.get("WORKER_DEFAULT_TARGET", "local").strip().lower(),
            worker_fallback_order=fallback,
            enabled_targets=enabled_targets,
            local_data_dir=local_data_dir,
            local_worker_device=e.get("LOCAL_WORKER_DEVICE", "mps").strip(),
            local_worker_python=e.get("LOCAL_WORKER_PYTHON", "").strip(),
            local_auth_email=e.get("LOCAL_AUTH_EMAIL", owner).strip().lower(),
            public_base_url=public_base_url,
            frontend_dist_dir=Path(e.get("FRONTEND_DIST_DIR", str(REPO_ROOT / "frontend" / "dist"))),
            models_dir=Path(e.get("HIGHLIGHT_MODELS_DIR", str(REPO_ROOT / "models"))),
            owner_email=owner,
            allowed_emails=frozenset(allowed),
            session_secret=e.get("SESSION_SECRET", "dev-only-insecure-session-secret").strip(),
            session_ttl_s=int(e.get("SESSION_TTL_S", str(7 * 24 * 3600))),
            cookie_secure=cookie_secure,
            max_concurrent_jobs=int(e.get("MAX_CONCURRENT_JOBS", "2")),
            max_queued_jobs=max(1, int(e.get("MAX_QUEUED_JOBS", "20"))),
            max_cloud_concurrent_jobs=max(1, int(e.get("MAX_CLOUD_CONCURRENT_JOBS", "1"))),
            max_daily_jobs=int(e.get("MAX_DAILY_JOBS", "10")),
            max_upload_bytes=int(e.get("MAX_UPLOAD_BYTES", str(4 * 1024 * 1024 * 1024))),
            worker_token=e.get("WORKER_TOKEN", "").strip(),
            windows_heartbeat_ttl_s=float(e.get("WINDOWS_HEARTBEAT_TTL_S", "90")),
            auto_cloud_grace_s=max(0.0, float(e.get("AUTO_CLOUD_GRACE_S", "30"))),
            cloud_retry_backoff_s=max(0.0, float(e.get("CLOUD_RETRY_BACKOFF_S", "60"))),
            cloud_dispatch_lease_s=max(10.0, float(e.get("CLOUD_DISPATCH_LEASE_S", "120"))),
            enable_in_process_dispatcher=(
                e.get("ENABLE_IN_PROCESS_DISPATCHER", "true").strip().lower() not in {"0", "false", "no"}
            ),
            worker_shuttle_model=e.get("SHUTTLE_MODEL", "").strip(),
            worker_enable_audio=e.get("ENABLE_AUDIO", "true").strip().lower() not in {"0", "false", "no"},
            worker_pose_batch_size=int(e.get("POSE_BATCH_SIZE", "0")),
            worker_pose_tensorrt=e.get("POSE_TENSORRT", "").strip().lower() in {"1", "true", "yes"},
            worker_video_encoder=e.get("VIDEO_ENCODER", "libx264").strip(),
            vlm_api_url=e.get("VLM_API_URL", "").strip(),
            vlm_model=e.get("VLM_MODEL", "").strip(),
            vlm_api_key=e.get("VLM_API_KEY", "").strip(),
            vlm_top_k=int(e.get("VLM_TOP_K", "12")),
            google_oauth_client_id=e.get("GOOGLE_OAUTH_CLIENT_ID", "").strip(),
            google_oauth_client_secret=e.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip(),
            gdrive_client_id=e.get("GDRIVE_CLIENT_ID", "").strip(),
            gdrive_client_secret=e.get("GDRIVE_CLIENT_SECRET", "").strip(),
            gdrive_refresh_token=e.get("GDRIVE_REFRESH_TOKEN", "").strip(),
            gdrive_root_folder_id=e.get("GDRIVE_ROOT_FOLDER_ID", "").strip(),
            oci_region=e.get("OCI_REGION", "ap-seoul-1").strip(),
            oci_namespace=e.get("OCI_NAMESPACE", "").strip(),
            oci_bucket_name=e.get("OCI_BUCKET_NAME", "").strip(),
            oci_auth_mode=e.get("OCI_AUTH_MODE", "instance_principal").strip().lower(),
            oci_par_ttl_minutes=int(e.get("OCI_PAR_TTL_MINUTES", "60")),
            gcp_project_id=e.get("GCP_PROJECT_ID", "").strip(),
            gcp_region=gcp_regions[0],
            gcp_regions=gcp_regions,
            gcp_gpu_profiles=gcp_gpu_profiles,
            gcp_poll_interval_s=max(1.0, float(e.get("GCP_POLL_INTERVAL_S", "15"))),
            gcp_spot_queue_timeout_s=max(15.0, float(e.get("GCP_SPOT_QUEUE_TIMEOUT_S", "180"))),
            gcp_batch_image_uri=e.get("GCP_BATCH_IMAGE_URI", "").strip(),
            gcp_worker_sa_email=e.get("GCP_WORKER_SA_EMAIL", "").strip(),
            gcp_sa_json_b64=e.get("GCP_SA_JSON_B64", "").strip(),
            gcp_sa_json_file=e.get("GCP_SA_JSON_FILE", "").strip(),
            tencent_region=e.get("TENCENT_REGION", "ap-seoul").strip(),
            tencent_zone=e.get("TENCENT_ZONE", "ap-seoul-1").strip(),
            tencent_image_id=e.get("TENCENT_IMAGE_ID", "").strip(),
            tencent_container_image=e.get("TENCENT_CONTAINER_IMAGE", "").strip(),
            tencent_vpc_id=e.get("TENCENT_VPC_ID", "").strip(),
            tencent_subnet_id=e.get("TENCENT_SUBNET_ID", "").strip(),
            tencent_security_group_id=e.get("TENCENT_SECURITY_GROUP_ID", "").strip(),
            tencent_secret_id=e.get("TENCENT_SECRET_ID", "").strip(),
            tencent_secret_key=e.get("TENCENT_SECRET_KEY", "").strip(),
        )
