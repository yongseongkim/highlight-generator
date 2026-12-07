"""Flexible worker dispatchers and fallback router for Windows PC, GCP, Tencent, and local runs."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import shlex
import time
from typing import Any, Callable, Mapping, Protocol

from worker.contracts import (
    DEFAULT_DETAIL_BACKEND,
    DEFAULT_SPORT,
    DEFAULT_VIDEO_ENCODER,
    VIDEO_ENCODERS,
    WORKER_DETAIL_BACKENDS,
    WORKER_SPORTS,
    validate_vlm_pair,
)
from worker.packaging import validate_court_config
from worker.par_io import redact_url, validate_par_url
from worker.run_job import CommandRunner, WorkerConfig, resolve_shuttle_model_path, run_job, sanitize_video_name
from worker.youtube import DEFAULT_YTDLP_FORMAT, validate_youtube_url

VALID_TARGETS = ("local", "windows", "gcp", "tencent")

# East-Asia Spot fallback order by lowest RTT to Korea/OCI Seoul.
DEFAULT_GCP_SPOT_REGIONS: tuple[str, ...] = (
    "asia-northeast3",  # Seoul
    "asia-northeast1",  # Tokyo
    "asia-northeast2",  # Osaka
    "asia-east1",       # Taiwan
)
# Try L4 (faster, native NVENC) across nearby regions first, then fall back to T4 Spot.
DEFAULT_GCP_SPOT_GPU_PROFILES: tuple[tuple[str, str, int], ...] = (
    ("g2-standard-4", "nvidia-l4", 1),
    ("n1-standard-4", "nvidia-tesla-t4", 1),
)
# Osaka (asia-northeast2) offers L4 GPUs but does not offer NVIDIA T4 GPUs.
_GCP_T4_UNSUPPORTED_REGIONS = frozenset({"asia-northeast2"})


class TargetUnavailableError(RuntimeError):
    """Raised when a worker target is offline or lacks Spot capacity so routing can fall back."""


@dataclass(frozen=True)
class WorkerJobSpec:
    """Cloud-agnostic job contract shared across local, Windows PC, GCP, and Tencent workers."""

    job_id: str
    court_config: dict[str, Any]
    input_par_url: str | None = None
    youtube_url: str | None = None
    input_file: Path | None = None
    result_par_url: str | None = None
    output_tar: Path | None = None
    output_dir: Path | None = None
    video_name: str = "input.mp4"
    sport: str = DEFAULT_SPORT
    detail_backend: str = DEFAULT_DETAIL_BACKEND
    shuttle_model: str | None = None
    enable_audio: bool = True
    pose_batch_size: int = 0
    pose_tensorrt: bool = False
    video_encoder: str = DEFAULT_VIDEO_ENCODER
    vlm_api_url: str | None = None
    vlm_model: str | None = None
    vlm_api_key: str | None = None
    vlm_top_k: int = 12
    max_highlights: int = 0
    highlight_budget: float = 0.0
    max_candidate_clips: int = 0
    motion_before: float = 12.0
    motion_after: float = 8.0
    seed_percentile: float = 95.0
    detect_max_highlights: int = 30
    detect_highlight_budget: float = 120.0
    max_detail_calls: int = 90
    pose_fps: float = 10.0
    input_width: int = 1280
    ytdlp_format: str = DEFAULT_YTDLP_FORMAT
    allow_http: bool = False

    def __post_init__(self) -> None:
        if not self.job_id.strip():
            raise ValueError("job_id must be non-empty")
        validate_court_config(self.court_config)
        input_count = sum(bool(x) for x in (self.input_par_url, self.youtube_url, self.input_file))
        if input_count != 1:
            raise ValueError("Specify exactly one of input_par_url, youtube_url, or input_file")
        if not (self.result_par_url or self.output_tar or self.output_dir):
            raise ValueError("Specify at least one of result_par_url, output_tar, or output_dir")
        if self.input_par_url:
            validate_par_url(self.input_par_url, allow_http=self.allow_http)
        if self.result_par_url:
            validate_par_url(self.result_par_url, allow_http=self.allow_http)
        if self.youtube_url:
            validate_youtube_url(self.youtube_url)
        if self.sport not in WORKER_SPORTS:
            raise ValueError(f"Unsupported sport for worker dispatch: {self.sport!r}")
        if self.detail_backend not in WORKER_DETAIL_BACKENDS:
            raise ValueError(f"Unsupported detail_backend: {self.detail_backend!r}")
        if self.video_encoder not in VIDEO_ENCODERS:
            raise ValueError(f"Unsupported video_encoder: {self.video_encoder!r}")
        if self.max_highlights < 0:
            raise ValueError("max_highlights must be nonnegative (0 = duration-proportional auto)")
        if not math.isfinite(self.highlight_budget) or self.highlight_budget < 0:
            raise ValueError("highlight_budget must be finite and nonnegative (0 = duration-proportional auto)")
        if self.max_candidate_clips < -1:
            raise ValueError("max_candidate_clips must be >= -1 (0 = auto, -1 = recommended only)")
        validate_vlm_pair(self.vlm_api_url, self.vlm_model)

    def to_worker_env(self, *, target: str, device: str = "cuda:0") -> dict[str, str]:
        """Serialize the job into the exact env vars consumed by `python -m worker.run_job`."""
        court_b64 = base64.b64encode(
            json.dumps(self.court_config, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).decode("ascii")
        env = {
            "JOB_ID": self.job_id,
            "WORKER_TARGET": target,
            "SPORT": self.sport,
            "DEVICE": device,
            "VIDEO_NAME": sanitize_video_name(self.video_name),
            "DETAIL_BACKEND": self.detail_backend,
            "COURT_JSON_B64": court_b64,
            "MAX_HIGHLIGHTS": str(self.max_highlights),
            "HIGHLIGHT_BUDGET": str(self.highlight_budget),
            "MAX_CANDIDATE_CLIPS": str(self.max_candidate_clips),
            "MOTION_BEFORE": str(self.motion_before),
            "MOTION_AFTER": str(self.motion_after),
            "SEED_PERCENTILE": str(self.seed_percentile),
            "DETECT_MAX_HIGHLIGHTS": str(self.detect_max_highlights),
            "DETECT_HIGHLIGHT_BUDGET": str(self.detect_highlight_budget),
            "MAX_DETAIL_CALLS": str(self.max_detail_calls),
            "POSE_FPS": str(self.pose_fps),
            "INPUT_WIDTH": str(self.input_width),
            "YTDLP_FORMAT": self.ytdlp_format,
            "ENABLE_AUDIO": "true" if self.enable_audio else "false",
            "VIDEO_ENCODER": self.video_encoder,
        }
        if self.shuttle_model:
            env["SHUTTLE_MODEL"] = self.shuttle_model
        if self.pose_batch_size > 0:
            env["POSE_BATCH_SIZE"] = str(self.pose_batch_size)
        if self.pose_tensorrt:
            env["POSE_TENSORRT"] = "true"
        if self.vlm_api_url and self.vlm_model:
            env["VLM_API_URL"] = self.vlm_api_url
            env["VLM_MODEL"] = self.vlm_model
            env["VLM_TOP_K"] = str(self.vlm_top_k)
            if self.vlm_api_key:
                env["VLM_API_KEY"] = self.vlm_api_key
        if self.input_par_url:
            env["INPUT_PAR_URL"] = self.input_par_url
        if self.youtube_url:
            env["YOUTUBE_URL"] = self.youtube_url
        if self.input_file:
            env["INPUT_FILE"] = str(self.input_file)
        if self.result_par_url:
            env["RESULT_PAR_URL"] = self.result_par_url
        if self.output_tar:
            env["OUTPUT_TAR"] = str(self.output_tar)
        if self.output_dir:
            env["OUTPUT_DIR"] = str(self.output_dir)
        if self.allow_http:
            env["ALLOW_HTTP"] = "true"
        return env

    def to_redacted_summary(self) -> dict[str, Any]:
        """Return safe log metadata without exposing PAR tokens."""
        return {
            "job_id": self.job_id,
            "sport": self.sport,
            "video_name": sanitize_video_name(self.video_name),
            "detail_backend": self.detail_backend,
            "source_kind": "par" if self.input_par_url else "youtube" if self.youtube_url else "file",
            "input_par_url": redact_url(self.input_par_url) if self.input_par_url else None,
            "youtube_url": self.youtube_url,
            "result_par_url": redact_url(self.result_par_url) if self.result_par_url else None,
        }


@dataclass(frozen=True)
class DispatchResult:
    target: str
    job_id: str
    status: str
    remote_ref: str | None = None
    payload: dict[str, Any] | None = None
    attempts: tuple[tuple[str, str], ...] = ()


class WorkerDispatcher(Protocol):
    target: str

    def is_available(self) -> bool: ...

    def submit(self, spec: WorkerJobSpec) -> DispatchResult: ...


class PendingJobStore(Protocol):
    """Queue interface implemented by SQLite in `backend/` or `InMemoryJobQueue` in tests."""

    def enqueue(self, job_id: str, env: dict[str, str]) -> None: ...

    def claim(self, worker_id: str) -> tuple[str, dict[str, str]] | None: ...

    def complete(self, job_id: str, status: str, manifest: dict[str, Any] | None = None, error: str | None = None) -> None: ...


class InMemoryJobQueue:
    """Thread-safe-enough simple in-memory queue for local development and unit tests."""

    def __init__(self) -> None:
        self.pending: list[tuple[str, dict[str, str]]] = []
        self.claimed: dict[str, str] = {}
        self.completed: dict[str, dict[str, Any]] = {}

    def enqueue(self, job_id: str, env: dict[str, str]) -> None:
        self.pending.append((job_id, dict(env)))

    def claim(self, worker_id: str) -> tuple[str, dict[str, str]] | None:
        if not self.pending:
            return None
        job_id, env = self.pending.pop(0)
        self.claimed[job_id] = worker_id
        return job_id, env

    def complete(
        self,
        job_id: str,
        status: str,
        manifest: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        self.completed[job_id] = {"status": status, "manifest": manifest, "error": error}


class LocalWorkerDispatcher:
    """Execute `worker.run_job` directly on the current machine (Mac MPS or local CUDA)."""

    target = "local"

    def __init__(
        self,
        *,
        device: str = "mps",
        models_dir: Path | None = None,
        python_executable: str | Path | None = None,
        command_runner: CommandRunner | None = None,
        verify_checkpoints: bool = True,
    ) -> None:
        self.device = device
        self.models_dir = models_dir
        self.python_executable = python_executable
        self.command_runner = command_runner
        self.verify_checkpoints = verify_checkpoints

    def is_available(self) -> bool:
        return True

    def submit(self, spec: WorkerJobSpec) -> DispatchResult:
        models_dir = self.models_dir or (Path(__file__).resolve().parents[1] / "models")
        cfg = WorkerConfig(
            job_id=spec.job_id,
            worker_target=self.target,
            sport=spec.sport,
            device=self.device,
            video_name=sanitize_video_name(spec.video_name),
            detail_backend=spec.detail_backend,
            pose_model=models_dir / "yolo11s-pose.pt",
            yoloe_model=models_dir / "yoloe-11s-seg.pt",
            sam_model=models_dir / "sam3.pt",
            shuttle_model=resolve_shuttle_model_path(spec.shuttle_model, models_dir=models_dir),
            enable_audio=spec.enable_audio,
            pose_batch_size=spec.pose_batch_size,
            pose_tensorrt=spec.pose_tensorrt,
            video_encoder=spec.video_encoder,
            vlm_api_url=spec.vlm_api_url,
            vlm_model=spec.vlm_model,
            vlm_api_key=spec.vlm_api_key,
            vlm_top_k=spec.vlm_top_k,
            input_par_url=spec.input_par_url,
            youtube_url=spec.youtube_url,
            result_par_url=spec.result_par_url,
            input_file=spec.input_file,
            output_tar=spec.output_tar,
            output_dir=spec.output_dir,
            court_config=spec.court_config,
            ytdlp_format=spec.ytdlp_format,
            max_highlights=spec.max_highlights,
            highlight_budget=spec.highlight_budget,
            max_candidate_clips=spec.max_candidate_clips,
            motion_before=spec.motion_before,
            motion_after=spec.motion_after,
            seed_percentile=spec.seed_percentile,
            detect_max_highlights=spec.detect_max_highlights,
            detect_highlight_budget=spec.detect_highlight_budget,
            max_detail_calls=spec.max_detail_calls,
            pose_fps=spec.pose_fps,
            input_width=spec.input_width,
            allow_http=spec.allow_http,
        )
        kwargs: dict[str, Any] = {
            "verify_checkpoints": self.verify_checkpoints,
            "python_executable": self.python_executable,
        }
        if self.command_runner is not None:
            kwargs["command_runner"] = self.command_runner
        manifest = run_job(cfg, **kwargs)
        return DispatchResult(
            target=self.target,
            job_id=spec.job_id,
            status="succeeded",
            remote_ref=f"local:{spec.job_id}",
            payload=manifest,
        )


@dataclass
class WorkerHeartbeat:
    worker_id: str
    device: str
    gpu_name: str
    last_seen_s: float


class WindowsQueueDispatcher:
    """Queue jobs for a home Windows PC running the outbound `worker.poll_agent`."""

    target = "windows"

    def __init__(
        self,
        *,
        queue: PendingJobStore | None = None,
        heartbeat_ttl_s: float = 90.0,
        device: str = "cuda:0",
        require_online: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.queue: PendingJobStore = queue if queue is not None else InMemoryJobQueue()
        self.heartbeat_ttl_s = heartbeat_ttl_s
        self.device = device
        self.require_online = require_online
        self.clock = clock
        self._heartbeats: dict[str, WorkerHeartbeat] = {}

    def record_heartbeat(
        self,
        worker_id: str,
        *,
        device: str = "cuda:0",
        gpu_name: str = "",
        now: float | None = None,
    ) -> WorkerHeartbeat:
        ts = self.clock() if now is None else now
        hb = WorkerHeartbeat(worker_id=worker_id, device=device, gpu_name=gpu_name, last_seen_s=ts)
        self._heartbeats[worker_id] = hb
        return hb

    def online_workers(self, *, now: float | None = None) -> list[WorkerHeartbeat]:
        ts = self.clock() if now is None else now
        return [hb for hb in self._heartbeats.values() if ts - hb.last_seen_s <= self.heartbeat_ttl_s]

    def is_available(self) -> bool:
        return not self.require_online or bool(self.online_workers())

    def submit(self, spec: WorkerJobSpec) -> DispatchResult:
        if self.require_online and not self.online_workers():
            raise TargetUnavailableError("No Windows PC worker heartbeat within TTL")
        if spec.input_file is not None:
            raise ValueError("Windows remote worker requires input_par_url or youtube_url, not local input_file")
        if spec.result_par_url is None:
            raise ValueError("Windows remote worker requires result_par_url")
        env = spec.to_worker_env(target=self.target, device=self.device)
        self.queue.enqueue(spec.job_id, env)
        return DispatchResult(
            target=self.target,
            job_id=spec.job_id,
            status="queued",
            remote_ref=f"windows-queue:{spec.job_id}",
            payload={"summary": spec.to_redacted_summary(), "online_workers": len(self.online_workers())},
        )


@dataclass(frozen=True)
class GcpSpotCandidate:
    region: str
    machine_type: str = "g2-standard-4"
    accelerator_type: str = "nvidia-l4"
    accelerator_count: int = 1

    @property
    def label(self) -> str:
        return f"{self.region}:{self.accelerator_type}"


@dataclass(frozen=True)
class GcpBatchConfig:
    project_id: str
    image_uri: str
    service_account_email: str
    region: str = "asia-northeast3"
    regions: tuple[str, ...] = field(default_factory=tuple)
    machine_type: str = "g2-standard-4"
    accelerator_type: str = "nvidia-l4"
    accelerator_count: int = 1
    gpu_profiles: tuple[tuple[str, str, int], ...] = field(default_factory=tuple)
    provisioning_model: str = "SPOT"
    max_retry_count: int = 2
    boot_disk_gb: int = 50
    max_run_duration_s: int = 3600
    allowed_locations: tuple[str, ...] = field(default_factory=tuple)

    def candidate_plan(self) -> tuple[GcpSpotCandidate, ...]:
        """Expand configured regions and GPU profiles into an ordered Spot fallback plan."""
        raw_regions = self.regions if self.regions else (self.region,)
        ordered_regions: list[str] = []
        for reg in raw_regions:
            cleaned = reg.strip()
            if cleaned and cleaned not in ordered_regions:
                ordered_regions.append(cleaned)
        if not ordered_regions:
            ordered_regions = [self.region]

        raw_profiles = (
            self.gpu_profiles
            if self.gpu_profiles
            else ((self.machine_type, self.accelerator_type, self.accelerator_count),)
        )
        candidates: list[GcpSpotCandidate] = []
        seen: set[tuple[str, str, str, int]] = set()
        for machine_type, accel_type, accel_count in raw_profiles:
            for reg in ordered_regions:
                if (
                    accel_type == "nvidia-tesla-t4"
                    and reg in _GCP_T4_UNSUPPORTED_REGIONS
                    and len(ordered_regions) > 1
                ):
                    continue
                key = (reg, machine_type, accel_type, int(accel_count))
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(
                    GcpSpotCandidate(
                        region=reg,
                        machine_type=machine_type,
                        accelerator_type=accel_type,
                        accelerator_count=int(accel_count),
                    )
                )
        return tuple(candidates)


GcpSubmitFn = Callable[[str, str, dict[str, Any]], str]


class GcpBatchDispatcher:
    """Build and submit GCP Batch v1 Spot GPU jobs with multi-region / GPU fallback."""

    target = "gcp"

    def __init__(
        self,
        config: GcpBatchConfig,
        *,
        submit_fn: GcpSubmitFn | None = None,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.submit_fn = submit_fn
        self.dry_run = dry_run

    def is_available(self) -> bool:
        return bool(self.config.project_id and self.config.image_uri and self.config.service_account_email)

    def endpoint_url(self, region: str | None = None) -> str:
        loc = region or self.config.region
        return f"https://batch.googleapis.com/v1/projects/{self.config.project_id}/locations/{loc}/jobs"

    def build_job_payload(
        self,
        spec: WorkerJobSpec,
        *,
        candidate: GcpSpotCandidate | None = None,
    ) -> dict[str, Any]:
        if spec.input_file is not None:
            raise ValueError("GCP Batch worker requires input_par_url or youtube_url, not local input_file")
        if spec.result_par_url is None:
            raise ValueError("GCP Batch worker requires result_par_url")
        chosen = candidate or self.config.candidate_plan()[0]
        env = spec.to_worker_env(target=self.target, device="cuda:0")
        instance_policy: dict[str, Any] = {
            "machineType": chosen.machine_type,
            "provisioningModel": self.config.provisioning_model,
            "accelerators": [
                {
                    "type": chosen.accelerator_type,
                    "count": chosen.accelerator_count,
                }
            ],
            "bootDisk": {
                "type": "pd-balanced",
                "sizeGb": str(self.config.boot_disk_gb),
            },
        }
        allocation_policy: dict[str, Any] = {
            "instances": [
                {
                    "policy": instance_policy,
                    "installGpuDrivers": True,
                }
            ],
            "serviceAccount": {"email": self.config.service_account_email},
        }
        if self.config.allowed_locations:
            region_locs = [
                loc for loc in self.config.allowed_locations if chosen.region in loc
            ]
            if region_locs:
                allocation_policy["location"] = {"allowedLocations": region_locs}

        return {
            "taskGroups": [
                {
                    "taskCount": "1",
                    "parallelism": "1",
                    "taskSpec": {
                        "runnables": [
                            {
                                "container": {
                                    "imageUri": self.config.image_uri,
                                },
                                "environment": {"variables": env},
                            }
                        ],
                        "maxRetryCount": self.config.max_retry_count,
                        "maxRunDuration": f"{self.config.max_run_duration_s}s",
                    },
                }
            ],
            "allocationPolicy": allocation_policy,
            "logsPolicy": {"destination": "CLOUD_LOGGING"},
        }

    def submit(self, spec: WorkerJobSpec, *, start_candidate_index: int = 0) -> DispatchResult:
        plan = self.config.candidate_plan()
        if start_candidate_index < 0 or start_candidate_index >= len(plan):
            raise TargetUnavailableError(
                f"No remaining GCP Spot candidates (start_candidate_index={start_candidate_index}, total={len(plan)})"
            )
        if self.dry_run:
            cand = plan[start_candidate_index]
            gcp_job_id = f"hl-{spec.job_id}" if start_candidate_index == 0 else f"hl-{spec.job_id}-a{start_candidate_index}"
            payload = self.build_job_payload(spec, candidate=cand)
            return DispatchResult(
                target=self.target,
                job_id=spec.job_id,
                status="dry_run",
                remote_ref=f"{self.endpoint_url(cand.region)}?job_id={gcp_job_id}",
                payload=payload,
                attempts=((f"gcp:{cand.label}", "dry_run"),),
            )
        if self.submit_fn is None:
            raise RuntimeError("GcpBatchDispatcher requires submit_fn unless dry_run=True")

        attempts: list[tuple[str, str]] = []
        for idx in range(start_candidate_index, len(plan)):
            cand = plan[idx]
            gcp_job_id = f"hl-{spec.job_id}" if idx == 0 else f"hl-{spec.job_id}-a{idx}"
            payload = self.build_job_payload(spec, candidate=cand)
            try:
                remote_name = self.submit_fn(self.endpoint_url(cand.region), gcp_job_id, payload)
            except TargetUnavailableError as exc:
                attempts.append((f"gcp:{cand.label}", f"unavailable:{exc}"))
                continue
            attempts.append((f"gcp:{cand.label}", "submitted"))
            return DispatchResult(
                target=self.target,
                job_id=spec.job_id,
                status="submitted",
                remote_ref=remote_name,
                payload=payload,
                attempts=tuple(attempts),
            )

        summary = ", ".join(f"{name}={reason}" for name, reason in attempts)
        raise TargetUnavailableError(f"All GCP Spot candidates unavailable: {summary}")


@dataclass(frozen=True)
class TencentSpotConfig:
    region: str = "ap-seoul"
    zone: str = "ap-seoul-1"
    image_id: str = ""
    container_image: str = ""
    vpc_id: str = ""
    subnet_id: str = ""
    security_group_id: str = ""
    instance_type: str = "GN7.2XLARGE32"
    system_disk_type: str = "CLOUD_PREMIUM"
    system_disk_gb: int = 60
    internet_max_bandwidth_mbps: int = 100
    max_price_usd: float | None = None
    shutdown_on_exit: bool = True


TencentSubmitFn = Callable[[str, dict[str, Any]], str]


class TencentSpotDispatcher:
    """Build and submit Tencent Cloud CVM Spot GPU jobs (`GN7` NVIDIA T4)."""

    target = "tencent"

    def __init__(
        self,
        config: TencentSpotConfig,
        *,
        submit_fn: TencentSubmitFn | None = None,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.submit_fn = submit_fn
        self.dry_run = dry_run

    def is_available(self) -> bool:
        return bool(
            self.config.image_id
            and self.config.container_image
            and self.config.vpc_id
            and self.config.subnet_id
        )

    def build_user_data_script(self, spec: WorkerJobSpec) -> str:
        """Render a self-terminating cloud-init script that runs the pre-baked container."""
        env = spec.to_worker_env(target=self.target, device="cuda:0")
        # Pass env lines via base64 so special characters never enter shell interpolation.
        env_lines = "\n".join(f"{key}={val}" for key, val in env.items()) + "\n"
        env_b64 = base64.b64encode(env_lines.encode("utf-8")).decode("ascii")
        image = shlex.quote(self.config.container_image)
        cleanup_cmd = "rm -f /run/highlight.env; shutdown -h now" if self.config.shutdown_on_exit else "rm -f /run/highlight.env"
        return "\n".join([
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"trap '{cleanup_cmd}' EXIT",
            "umask 077",
            f"printf '%s' {shlex.quote(env_b64)} | base64 -d > /run/highlight.env",
            f"docker run --rm --gpus all --env-file /run/highlight.env {image}",
            "",
        ])

    def build_run_instances_payload(self, spec: WorkerJobSpec) -> dict[str, Any]:
        if spec.input_file is not None:
            raise ValueError("Tencent Spot worker requires input_par_url or youtube_url, not local input_file")
        if spec.result_par_url is None:
            raise ValueError("Tencent Spot worker requires result_par_url")
        user_data_b64 = base64.b64encode(self.build_user_data_script(spec).encode("utf-8")).decode("ascii")
        spot_options: dict[str, Any] = {"SpotInstanceType": "one-time"}
        if self.config.max_price_usd is not None:
            spot_options["MaxPrice"] = f"{self.config.max_price_usd:.4f}"

        payload: dict[str, Any] = {
            "InstanceChargeType": "SPOTPAID",
            "InstanceMarketOptions": {
                "MarketType": "spot",
                "SpotOptions": spot_options,
            },
            "Placement": {"Zone": self.config.zone},
            "InstanceType": self.config.instance_type,
            "ImageId": self.config.image_id,
            "InstanceCount": 1,
            "InstanceName": f"hl-{spec.job_id}"[:60],
            "SystemDisk": {
                "DiskType": self.config.system_disk_type,
                "DiskSize": self.config.system_disk_gb,
            },
            "VirtualPrivateCloud": {
                "VpcId": self.config.vpc_id,
                "SubnetId": self.config.subnet_id,
            },
            "InternetAccessible": {
                "InternetChargeType": "TRAFFIC_POSTPAID_BY_HOUR",
                "InternetMaxBandwidthOut": self.config.internet_max_bandwidth_mbps,
                "PublicIpAssigned": True,
            },
            "InstanceChargePrepaid": None,
            "UserData": user_data_b64,
        }
        del payload["InstanceChargePrepaid"]
        if self.config.security_group_id:
            payload["SecurityGroupIds"] = [self.config.security_group_id]
        return payload

    def submit(self, spec: WorkerJobSpec) -> DispatchResult:
        payload = self.build_run_instances_payload(spec)
        if self.dry_run:
            return DispatchResult(
                target=self.target,
                job_id=spec.job_id,
                status="dry_run",
                remote_ref=f"tencent:{self.config.region}:{self.config.zone}:hl-{spec.job_id}",
                payload=payload,
            )
        if self.submit_fn is None:
            raise RuntimeError("TencentSpotDispatcher requires submit_fn unless dry_run=True")
        instance_id = self.submit_fn(self.config.region, payload)
        return DispatchResult(
            target=self.target,
            job_id=spec.job_id,
            status="submitted",
            remote_ref=instance_id,
            payload=payload,
        )


class WorkerRouter:
    """Route jobs to an explicit worker target or auto-fallback across windows/gcp/tencent."""

    def __init__(
        self,
        dispatchers: Mapping[str, WorkerDispatcher],
        *,
        default_order: tuple[str, ...] = ("windows", "gcp", "tencent"),
    ) -> None:
        for name in dispatchers:
            if name not in VALID_TARGETS:
                raise ValueError(f"Unknown worker target: {name!r}")
        self.dispatchers = dict(dispatchers)
        self.default_order = default_order

    def dispatch(
        self,
        spec: WorkerJobSpec,
        *,
        target: str = "auto",
        fallback_order: tuple[str, ...] | None = None,
    ) -> DispatchResult:
        if target != "auto":
            if target not in self.dispatchers:
                raise KeyError(f"Worker target {target!r} is not configured")
            result = self.dispatchers[target].submit(spec)
            return DispatchResult(
                target=result.target,
                job_id=result.job_id,
                status=result.status,
                remote_ref=result.remote_ref,
                payload=result.payload,
                attempts=result.attempts if result.attempts else ((target, result.status),),
            )

        order = fallback_order if fallback_order is not None else self.default_order
        attempts: list[tuple[str, str]] = []
        for candidate in order:
            dispatcher = self.dispatchers.get(candidate)
            if dispatcher is None:
                attempts.append((candidate, "not_configured"))
                continue
            if not dispatcher.is_available():
                attempts.append((candidate, "unavailable"))
                continue
            try:
                result = dispatcher.submit(spec)
            except TargetUnavailableError as exc:
                attempts.append((candidate, f"unavailable:{exc}"))
                continue
            if result.attempts:
                attempts.extend(result.attempts)
            else:
                attempts.append((candidate, result.status))
            return DispatchResult(
                target=result.target,
                job_id=result.job_id,
                status=result.status,
                remote_ref=result.remote_ref,
                payload=result.payload,
                attempts=tuple(attempts),
            )

        summary = ", ".join(f"{name}={reason}" for name, reason in attempts)
        raise TargetUnavailableError(f"No worker target available for job {spec.job_id}: {summary}")
