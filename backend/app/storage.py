"""Pluggable storage adapters: local disk (dev/on-demand PC) and OCI Object Storage PAR."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import AsyncIterator, Protocol

from app.config import REPO_ROOT, Settings

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.run_job import sanitize_video_name  # noqa: E402

_CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


class ChunkOrderError(ValueError):
    """Raised when a chunked upload arrives with an out-of-order byte offset."""


def _parse_content_range(header: str) -> tuple[int, int, int]:
    match = _CONTENT_RANGE_RE.fullmatch(header.strip())
    if not match:
        raise ValueError("Invalid Content-Range header; expected 'bytes <start>-<end>/<total>'")
    start, end, total = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
    if total <= 0 or start < 0 or end < start or end >= total:
        raise ValueError("Out-of-bounds Content-Range values")
    return start, end, total


@dataclass(frozen=True)
class UploadTarget:
    storage_key: str
    upload_url: str
    method: str = "PUT"


@dataclass(frozen=True)
class WorkerIoBinding:
    input_file: Path | None = None
    input_par_url: str | None = None
    result_key: str | None = None
    result_par_url: str | None = None
    output_tar: Path | None = None


class StorageAdapter(Protocol):
    mode: str

    def prepare_upload(self, job_id: str, video_name: str) -> UploadTarget: ...

    def prepare_worker_io(
        self,
        *,
        job_id: str,
        input_key: str | None,
        video_name: str,
        remote_worker: bool,
    ) -> WorkerIoBinding: ...

    def get_preview_source(self, input_key: str) -> str: ...

    def preview_file_path(self, job_id: str) -> Path: ...

    def materialize_result_tar(self, result_key: str, dest_tar: Path) -> Path: ...

    def cleanup_job_temp(self, *, input_key: str | None, result_key: str | None) -> None: ...


class LocalDiskStorage:
    """Local filesystem buffer used when running backend on a Mac/PC without OCI."""

    mode = "local"

    def __init__(
        self,
        *,
        data_dir: Path,
        public_base_url: str,
        transfer_secret: str = "",
        par_ttl_minutes: int = 60,
        result_chunk_bytes: int = 50 * 1024 * 1024,
    ) -> None:
        self.data_dir = data_dir.resolve()
        self.public_base_url = public_base_url.rstrip("/")
        self.transfer_secret = transfer_secret.strip()
        self.par_ttl_minutes = max(1, int(par_ttl_minutes))
        self.result_chunk_bytes = max(0, int(result_chunk_bytes))
        self.uploads_dir = self.data_dir / "uploads"
        self.results_dir = self.data_dir / "results"
        self.previews_dir = self.data_dir / "previews"
        for d in (self.uploads_dir, self.results_dir, self.previews_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def supports_signed_local_par(self) -> bool:
        return bool(self.transfer_secret)

    def sign_local_par(self, job_id: str, action: str, exp: int) -> str:
        if not self.transfer_secret:
            raise RuntimeError("WORKER_TOKEN is required to sign local worker transfer URLs")
        msg = f"{job_id}:{action}:{exp}".encode("utf-8")
        return hmac.new(self.transfer_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()

    def verify_local_par(
        self,
        job_id: str,
        action: str,
        exp: int,
        sig: str,
        *,
        now: int | None = None,
    ) -> bool:
        if not self.transfer_secret or not sig:
            return False
        current = int(time.time()) if now is None else now
        if exp < current:
            return False
        expected = self.sign_local_par(job_id, action, exp)
        return hmac.compare_digest(expected, sig)

    def resolve_local_file(self, storage_key: str) -> Path:
        return self._resolve_key(storage_key)

    def _resolve_key(self, key: str) -> Path:
        candidate = (self.data_dir / key).resolve()
        if not candidate.is_relative_to(self.data_dir):
            raise ValueError(f"Unsafe storage key: {key!r}")
        return candidate

    def prepare_upload(self, job_id: str, video_name: str) -> UploadTarget:
        safe_name = sanitize_video_name(video_name)
        key = f"uploads/{job_id}/{safe_name}"
        return UploadTarget(
            storage_key=key,
            upload_url=f"{self.public_base_url}/api/jobs/{job_id}/upload",
            method="PUT",
        )

    async def save_upload_stream(
        self,
        storage_key: str,
        chunks: AsyncIterator[bytes],
        *,
        max_bytes: int,
    ) -> int:
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        written = 0
        try:
            with part.open("wb") as out:
                async for chunk in chunks:
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError(f"Upload exceeded max size ({max_bytes} bytes)")
                    out.write(chunk)
            if written == 0:
                raise ValueError("Uploaded file is empty")
            part.replace(dest)
            return written
        except Exception:
            part.unlink(missing_ok=True)
            raise

    async def save_upload_chunk(
        self,
        storage_key: str,
        chunks: AsyncIterator[bytes],
        *,
        content_range: str,
        max_bytes: int,
    ) -> tuple[int, bool]:
        start, end, total = _parse_content_range(content_range)
        if total > max_bytes:
            raise ValueError(f"Upload exceeded max size ({max_bytes} bytes)")
        expected_len = end - start + 1
        dest = self._resolve_key(storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")

        if start > 0 and not part.is_file():
            # Allow idempotent retry of the final chunk when the original 200 response was lost in transit.
            if end + 1 == total and dest.is_file() and dest.stat().st_size == total:
                incoming = bytearray()
                async for chunk in chunks:
                    if not chunk:
                        continue
                    incoming.extend(chunk)
                    if len(incoming) > expected_len:
                        raise ValueError(f"Chunk body exceeded Content-Range length ({expected_len} bytes)")
                if len(incoming) != expected_len:
                    raise ValueError(f"Chunk body length ({len(incoming)}) did not match Content-Range ({expected_len})")
                with dest.open("rb") as existing:
                    existing.seek(start)
                    if existing.read(expected_len) == bytes(incoming):
                        return total, True
                raise ChunkOrderError("Upload already completed with different content")
            raise ChunkOrderError(f"Missing earlier bytes before offset {start}")

        prior_size = 0
        if start == 0:
            mode = "wb"
        else:
            prior_size = part.stat().st_size
            if prior_size < start:
                raise ChunkOrderError(f"Missing earlier bytes before offset {start}")
            mode = "r+b"

        written = 0
        try:
            with part.open(mode) as out:
                if start > 0:
                    out.seek(start)
                async for chunk in chunks:
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > expected_len:
                        raise ValueError(f"Chunk body exceeded Content-Range length ({expected_len} bytes)")
                    out.write(chunk)

            if written != expected_len:
                raise ValueError(f"Chunk body length ({written}) did not match Content-Range ({expected_len})")
        except Exception:
            if start == 0:
                part.unlink(missing_ok=True)
            elif part.is_file():
                os.truncate(part, prior_size)
            raise

        received_end = end + 1
        if received_end == total:
            if part.stat().st_size != total:
                raise ChunkOrderError("Incomplete partial upload at final chunk")
            part.replace(dest)
            return total, True
        return received_end, False

    def prepare_worker_io(
        self,
        *,
        job_id: str,
        input_key: str | None,
        video_name: str,
        remote_worker: bool,
    ) -> WorkerIoBinding:
        result_key = f"results/{job_id}/result.tar"
        result_path = self._resolve_key(result_key)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        if remote_worker:
            if not self.transfer_secret:
                raise RuntimeError(
                    "STORAGE_MODE=local requires WORKER_TOKEN to issue signed local transfer URLs "
                    "for polling workers (or use STORAGE_MODE=oci / target=local)"
                )
            exp = int(time.time()) + self.par_ttl_minutes * 60
            input_par_url: str | None = None
            if input_key:
                read_sig = self.sign_local_par(job_id, "read", exp)
                input_par_url = f"{self.public_base_url}/api/worker/jobs/{job_id}/input?exp={exp}&sig={read_sig}"
            write_sig = self.sign_local_par(job_id, "write", exp)
            # Keep `sig` as the final query parameter so URL suffix tampering invalidates the signature.
            chunk_hint = f"&chunk_bytes={self.result_chunk_bytes}" if self.result_chunk_bytes > 0 else ""
            result_par_url = f"{self.public_base_url}/api/worker/jobs/{job_id}/result?exp={exp}{chunk_hint}&sig={write_sig}"
            return WorkerIoBinding(
                input_par_url=input_par_url,
                result_key=result_key,
                result_par_url=result_par_url,
            )
        input_file = self._resolve_key(input_key) if input_key else None
        return WorkerIoBinding(
            input_file=input_file,
            result_key=result_key,
            output_tar=result_path,
        )

    def get_preview_source(self, input_key: str) -> str:
        path = self._resolve_key(input_key)
        if not path.is_file():
            raise FileNotFoundError(f"Uploaded video not found: {input_key}")
        return str(path)

    def preview_file_path(self, job_id: str) -> Path:
        return self.previews_dir / f"{job_id}.jpg"

    def materialize_result_tar(self, result_key: str, dest_tar: Path) -> Path:
        src = self._resolve_key(result_key)
        if not src.is_file():
            raise FileNotFoundError(f"Result archive not found: {result_key}")
        if src == dest_tar.resolve():
            return src
        dest_tar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_tar)
        return dest_tar

    def cleanup_job_temp(self, *, input_key: str | None, result_key: str | None) -> None:
        for key in (input_key, result_key):
            if not key:
                continue
            path = self._resolve_key(key)
            path.unlink(missing_ok=True)
            path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)
            if path.parent != self.uploads_dir and path.parent != self.results_dir:
                try:
                    path.parent.rmdir()
                except OSError:
                    pass


class OciParStorage:
    """OCI Object Storage adapter issuing short-lived single-object PAR URLs."""

    mode = "oci"

    def __init__(self, settings: Settings, *, client: object | None = None) -> None:
        if not settings.oci_namespace or not settings.oci_bucket_name:
            raise RuntimeError("OCI_NAMESPACE and OCI_BUCKET_NAME are required when STORAGE_MODE=oci")
        self.region = settings.oci_region
        self.namespace = settings.oci_namespace
        self.bucket = settings.oci_bucket_name
        self.auth_mode = settings.oci_auth_mode
        self.par_ttl_minutes = settings.oci_par_ttl_minutes
        self.previews_dir = settings.local_data_dir.resolve() / "previews"
        self.previews_dir.mkdir(parents=True, exist_ok=True)
        self._client = client

    def _get_client(self):  # noqa: ANN202
        if self._client is not None:
            return self._client
        try:
            import oci
        except ImportError as exc:
            raise RuntimeError("OCI SDK not installed; run `uv sync --directory backend --extra oci`") from exc
        if self.auth_mode == "instance_principal":
            signer = oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
            self._client = oci.object_storage.ObjectStorageClient(config={"region": self.region}, signer=signer)
        else:
            config = oci.config.from_file()
            self._client = oci.object_storage.ObjectStorageClient(config)
        return self._client

    def _create_par(self, object_name: str, *, access_type: str, ttl_minutes: int) -> str:
        import oci

        client = self._get_client()
        expires = datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)
        details = oci.object_storage.models.CreatePreauthenticatedRequestDetails(
            name=f"hl-{access_type.lower()}-{int(expires.timestamp())}",
            object_name=object_name,
            access_type=access_type,
            time_expires=expires,
        )
        resp = client.create_preauthenticated_request(self.namespace, self.bucket, details)
        access_uri = resp.data.access_uri
        return f"https://objectstorage.{self.region}.oraclecloud.com{access_uri}"

    def prepare_upload(self, job_id: str, video_name: str) -> UploadTarget:
        safe_name = sanitize_video_name(video_name)
        key = f"jobs/{job_id}/input/{safe_name}"
        par_url = self._create_par(key, access_type="ObjectWrite", ttl_minutes=15)
        return UploadTarget(storage_key=key, upload_url=par_url, method="PUT")

    def prepare_worker_io(
        self,
        *,
        job_id: str,
        input_key: str | None,
        video_name: str,
        remote_worker: bool,
    ) -> WorkerIoBinding:
        result_key = f"jobs/{job_id}/result.tar"
        input_par = (
            self._create_par(input_key, access_type="ObjectRead", ttl_minutes=self.par_ttl_minutes)
            if input_key
            else None
        )
        result_par = self._create_par(result_key, access_type="ObjectWrite", ttl_minutes=self.par_ttl_minutes)
        return WorkerIoBinding(
            input_par_url=input_par,
            result_key=result_key,
            result_par_url=result_par,
        )

    def get_preview_source(self, input_key: str) -> str:
        return self._create_par(input_key, access_type="ObjectRead", ttl_minutes=10)

    def preview_file_path(self, job_id: str) -> Path:
        return self.previews_dir / f"{job_id}.jpg"

    def materialize_result_tar(self, result_key: str, dest_tar: Path) -> Path:
        client = self._get_client()
        dest_tar.parent.mkdir(parents=True, exist_ok=True)
        resp = client.get_object(self.namespace, self.bucket, result_key)
        part = dest_tar.with_suffix(".part")
        try:
            with part.open("wb") as out:
                for chunk in resp.data.raw.stream(1024 * 1024, decode_content=False):
                    if chunk:
                        out.write(chunk)
            part.replace(dest_tar)
            return dest_tar
        except Exception:
            part.unlink(missing_ok=True)
            raise

    def cleanup_job_temp(self, *, input_key: str | None, result_key: str | None) -> None:
        client = self._get_client()
        for key in (input_key, result_key):
            if not key:
                continue
            try:
                client.delete_object(self.namespace, self.bucket, key)
            except Exception:
                # Best-effort cleanup; OCI bucket 1-day lifecycle rule acts as safety net.
                continue


def build_storage(settings: Settings) -> StorageAdapter:
    """Instantiate the configured StorageAdapter without coupling callers to FastAPI."""
    if settings.storage_mode == "oci":
        return OciParStorage(settings)
    if settings.storage_mode == "local":
        return LocalDiskStorage(
            data_dir=settings.local_data_dir,
            public_base_url=settings.public_base_url,
            transfer_secret=settings.worker_token,
            par_ttl_minutes=settings.oci_par_ttl_minutes,
            result_chunk_bytes=settings.local_result_chunk_bytes,
        )
    raise ValueError(f"Unsupported STORAGE_MODE: {settings.storage_mode!r}")
