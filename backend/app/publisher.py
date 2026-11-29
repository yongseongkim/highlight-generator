"""Pluggable result publishers: local downloads and private per-match Google Drive."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
import re
import tarfile
from typing import Any, Protocol

import httpx

from app.config import Settings
from app.models import JobRecord

GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
_SAFE_FOLDER_CHARS = re.compile(r"[^A-Za-z0-9가-힣._ -]+")


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> dict[str, Any]:
    """Safely extract result.tar (blocking traversal/links) and return worker_manifest.json."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, mode="r:*") as archive:
        members = archive.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported tar member type: {member.name!r}")
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            resolved = (dest_root / member_path).resolve()
            if not resolved.is_relative_to(dest_root):
                raise ValueError(f"Tar member escapes destination: {member.name!r}")
        for member in members:
            target = (dest_root / member.name).resolve()
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            with extracted, target.open("wb") as out:
                while True:
                    chunk = extracted.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

    manifest_file = dest_root / "worker_manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError("result.tar is missing worker_manifest.json")
    return json.loads(manifest_file.read_text(encoding="utf-8"))


class ResultPublisher(Protocol):
    mode: str

    def publish(self, job: JobRecord, tar_path: Path, work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]: ...


class LocalFolderPublisher:
    """Unpack result.tar into local published storage and expose backend file download URLs."""

    mode = "local"

    def __init__(self, *, data_dir: Path, public_base_url: str) -> None:
        self.published_dir = (data_dir / "published").resolve()
        self.published_dir.mkdir(parents=True, exist_ok=True)
        self.public_base_url = public_base_url.rstrip("/")

    def resolve_published_file(self, job_id: str, rel_path: str) -> Path:
        job_dir = (self.published_dir / job_id).resolve()
        candidate = (job_dir / rel_path).resolve()
        if not candidate.is_relative_to(job_dir) or not candidate.is_file():
            raise FileNotFoundError(f"Published file not found: {rel_path}")
        return candidate

    def publish(self, job: JobRecord, tar_path: Path, work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:  # noqa: ARG002
        target_dir = self.published_dir / job.id
        manifest = safe_extract_tar(tar_path, target_dir)
        base = f"{self.public_base_url}/api/jobs/{job.id}/files"
        reel_rel = manifest.get("reel")
        clips_rel = manifest.get("clips", [])
        publish_result = {
            "mode": self.mode,
            "folder_url": f"{base}/plays/review.html",
            "reel_url": f"{base}/{reel_rel}" if reel_rel else None,
            "clip_urls": [f"{base}/{clip}" for clip in clips_rel],
            "review_url": f"{base}/plays/review.html",
            "poses_url": f"{base}/{manifest['poses_npz']}" if manifest.get("poses_npz") else None,
            "shared_with": [job.requester_email],
        }
        return manifest, publish_result


class GoogleDrivePublisher:
    """Upload match outputs to owner's private Google Drive folder and grant requester reader ACL.

    Uses the owner's Google One OAuth 2.0 refresh token (`drive.file` scope, Production
    consent status) directly via Drive API v3 — never a GCP Service Account (0-byte quota).
    The owner always retains full owner permissions; if requester != owner, `permissions.create`
    is called once on the match folder for the logged-in requester email only.
    """

    mode = "gdrive"

    def __init__(self, settings: Settings, *, http_client: httpx.Client | None = None) -> None:
        if not (settings.gdrive_client_id and settings.gdrive_client_secret and settings.gdrive_refresh_token):
            raise RuntimeError("GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, and GDRIVE_REFRESH_TOKEN are required")
        self.client_id = settings.gdrive_client_id
        self.client_secret = settings.gdrive_client_secret
        self.refresh_token = settings.gdrive_refresh_token
        self.root_folder_id = settings.gdrive_root_folder_id or None
        self.owner_email = settings.owner_email.strip().lower()
        self._http_client = http_client

    def _refresh_access_token(self, client: httpx.Client) -> str:
        resp = client.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "grant_type": "refresh_token",
            },
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Google Drive OAuth refresh failed (HTTP {resp.status_code})")
        token = resp.json().get("access_token")
        if not token:
            raise RuntimeError("Google Drive OAuth refresh response missing access_token")
        return str(token)

    def _create_folder(self, client: httpx.Client, token: str, name: str, parent_id: str | None) -> tuple[str, str]:
        meta: dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            meta["parents"] = [parent_id]
        resp = client.post(
            f"{DRIVE_FILES_URL}?fields=id,webViewLink",
            headers={"Authorization": f"Bearer {token}"},
            json=meta,
        )
        if resp.status_code not in {200, 201}:
            raise RuntimeError(f"Google Drive folder creation failed (HTTP {resp.status_code})")
        data = resp.json()
        folder_id = str(data["id"])
        folder_url = str(data.get("webViewLink") or f"https://drive.google.com/drive/folders/{folder_id}")
        return folder_id, folder_url

    def _upload_file(self, client: httpx.Client, token: str, local_path: Path, folder_id: str) -> tuple[str, str]:
        mime_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        size = local_path.stat().st_size
        init_resp = client.post(
            f"{DRIVE_UPLOAD_URL}?uploadType=resumable&fields=id,webViewLink",
            headers={
                "Authorization": f"Bearer {token}",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(size),
            },
            json={"name": local_path.name, "parents": [folder_id]},
        )
        if init_resp.status_code not in {200, 201}:
            raise RuntimeError(f"Google Drive upload init failed for {local_path.name} (HTTP {init_resp.status_code})")
        upload_uri = init_resp.headers.get("Location")
        if not upload_uri:
            raise RuntimeError(f"Google Drive upload init missing Location header for {local_path.name}")

        with local_path.open("rb") as fh:
            put_resp = client.put(
                upload_uri,
                headers={"Content-Type": mime_type, "Content-Length": str(size)},
                content=fh,
            )
        if put_resp.status_code not in {200, 201}:
            raise RuntimeError(f"Google Drive upload failed for {local_path.name} (HTTP {put_resp.status_code})")
        data = put_resp.json()
        file_id = str(data["id"])
        file_url = str(data.get("webViewLink") or f"https://drive.google.com/file/d/{file_id}/view")
        return file_id, file_url

    def _grant_reader_permission(self, client: httpx.Client, token: str, folder_id: str, email: str) -> None:
        resp = client.post(
            f"{DRIVE_FILES_URL}/{folder_id}/permissions?sendNotificationEmail=false",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "type": "user",
                "role": "reader",
                "emailAddress": email,
            },
        )
        if resp.status_code not in {200, 201}:
            raise RuntimeError(f"Google Drive permissions.create failed (HTTP {resp.status_code})")

    def publish(self, job: JobRecord, tar_path: Path, work_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        extract_dir = work_dir / "extracted"
        manifest = safe_extract_tar(tar_path, extract_dir)
        date_prefix = job.created_at.strftime("%Y-%m-%d")
        safe_title = _SAFE_FOLDER_CHARS.sub("_", job.title).strip(" _")[:40] or "match"
        folder_name = f"{date_prefix}_{safe_title}_{job.id[:8]}"

        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=300.0)
        try:
            token = self._refresh_access_token(client)
            folder_id, folder_url = self._create_folder(client, token, folder_name, self.root_folder_id)

            uploaded_urls: dict[str, str] = {}
            upload_paths: list[str] = ["worker_manifest.json"]
            for entry in manifest.get("files", []):
                upload_paths.append(str(entry["path"]))

            for rel_path in upload_paths:
                local_file = extract_dir / rel_path
                if local_file.is_file():
                    _, web_link = self._upload_file(client, token, local_file, folder_id)
                    uploaded_urls[rel_path] = web_link

            requester = job.requester_email.strip().lower()
            shared_with = [self.owner_email]
            if requester and requester != self.owner_email:
                self._grant_reader_permission(client, token, folder_id, requester)
                shared_with.append(requester)
        finally:
            if close_client:
                client.close()

        reel_rel = manifest.get("reel")
        clips_rel = manifest.get("clips", [])
        publish_result = {
            "mode": self.mode,
            "folder_id": folder_id,
            "folder_url": folder_url,
            "reel_url": uploaded_urls.get(reel_rel) if reel_rel else None,
            "clip_urls": [uploaded_urls[c] for c in clips_rel if c in uploaded_urls],
            "review_url": uploaded_urls.get("plays/review.html"),
            "poses_url": uploaded_urls.get(manifest["poses_npz"]) if manifest.get("poses_npz") else None,
            "shared_with": shared_with,
        }
        return manifest, publish_result
