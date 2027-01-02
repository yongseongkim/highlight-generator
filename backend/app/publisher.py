"""Pluggable result publishers: local downloads and private per-match Google Drive."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import tarfile
import tempfile
from typing import Any, Callable, Protocol

import httpx

from app.config import Settings
from app.models import JobRecord
from app.preview import concat_clips_to_reel

GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
_SAFE_FOLDER_CHARS = re.compile(r"[^A-Za-z0-9가-힣._ -]+")
ReelBuilder = Callable[[list[Path], Path], Path]


def _resolve_contained_path(root_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `root_dir`, rejecting absolute paths and `..` escapes."""
    raw = Path(rel_path)
    if raw.is_absolute() or ".." in raw.parts:
        raise ValueError(f"Unsafe manifest path: {rel_path!r}")
    root_resolved = root_dir.resolve()
    candidate = (root_resolved / raw).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Manifest path escapes extraction root: {rel_path!r}")
    return candidate


def _find_existing_custom_reel(job: JobRecord, digest: str) -> dict[str, Any] | None:
    result = job.publish_result or {}
    for item in result.get("custom_reels") or []:
        if isinstance(item, dict) and item.get("id") == digest and item.get("reel_url"):
            return dict(item)
    return None


def _candidate_sort_time(cand: dict[str, Any]) -> float:
    raw = cand.get("play_start_s")
    if raw is None:
        raw = cand.get("start_s")
    return float(raw) if raw is not None else 0.0


def _resolve_selected_candidates(
    job: JobRecord,
    candidate_ids: list[str],
    *,
    order: str = "chronological",
) -> tuple[list[dict[str, Any]], str]:
    """Validate and order user-selected candidate clips, returning (candidates, short_digest)."""
    if order not in {"chronological", "selection"}:
        raise ValueError(f"Unsupported reel order: {order!r}")
    if not candidate_ids:
        raise ValueError("Select at least one candidate clip")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Duplicate candidate_ids are not allowed")
    result = job.publish_result or {}
    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Job has no published candidate clips available for custom reel creation")
    by_id = {str(c.get("id")): c for c in candidates if isinstance(c, dict) and c.get("id")}
    chosen: list[dict[str, Any]] = []
    missing: list[str] = []
    for cid in candidate_ids:
        cand = by_id.get(cid)
        if cand is None:
            missing.append(cid)
        else:
            chosen.append(cand)
    if missing:
        raise ValueError(f"Unknown candidate clip id(s): {', '.join(missing)}")
    if order == "chronological":
        chosen.sort(key=lambda c: (_candidate_sort_time(c), str(c.get("id"))))
    ordered_ids = [str(c["id"]) for c in chosen]
    digest = hashlib.sha256(f"{order}:{','.join(ordered_ids)}".encode("utf-8")).hexdigest()[:10]
    return chosen, digest


def _manifest_candidates_fallback(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    raw = manifest.get("candidate_clips")
    if isinstance(raw, list) and raw:
        return [dict(item) for item in raw if isinstance(item, dict) and item.get("path")]
    clips_rel = manifest.get("clips", [])
    return [
        {
            "id": f"c{idx:02d}",
            "rank": idx,
            "recommended": True,
            "path": rel,
            "clip_name": Path(rel).name,
            "play_start_s": float(idx),
            "play_end_s": float(idx),
            "start_s": float(idx),
            "end_s": float(idx),
            "duration_s": 0.0,
            "ranking_score": 0.0,
            "unit_type": "motion_candidate",
        }
        for idx, rel in enumerate(clips_rel, 1)
    ]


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

    def build_custom_reel(
        self,
        job: JobRecord,
        candidate_ids: list[str],
        *,
        order: str = "chronological",
        reel_builder: ReelBuilder = concat_clips_to_reel,
    ) -> dict[str, Any]: ...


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
        debug_reel_rel = manifest.get("debug_reel")
        clips_rel = manifest.get("clips", [])
        candidates = []
        for item in _manifest_candidates_fallback(manifest):
            rel = str(item["path"])
            if not _resolve_contained_path(target_dir, rel).is_file():
                continue
            debug_rel = item.get("debug_path")
            debug_url = None
            if debug_rel and _resolve_contained_path(target_dir, str(debug_rel)).is_file():
                debug_url = f"{base}/{debug_rel}"
            thumb_rel = item.get("thumbnail_path")
            thumb_url = None
            if thumb_rel and _resolve_contained_path(target_dir, str(thumb_rel)).is_file():
                thumb_url = f"{base}/{thumb_rel}"
            candidates.append({
                **item,
                "clip_url": f"{base}/{rel}",
                "debug_clip_url": debug_url,
                "thumbnail_url": thumb_url,
                "hidden": bool(item.get("hidden", False)),
                "label": str(item.get("label", "") or ""),
            })
        publish_result = {
            "mode": self.mode,
            "folder_url": f"{base}/plays/review.html",
            "reel_url": f"{base}/{reel_rel}" if reel_rel else None,
            "debug_reel_url": f"{base}/{debug_reel_rel}" if debug_reel_rel else None,
            "clip_urls": [f"{base}/{clip}" for clip in clips_rel],
            "candidates": candidates,
            "selection_policy": manifest.get("selection_policy"),
            "custom_reels": [],
            "review_url": f"{base}/plays/review.html",
            "poses_url": f"{base}/{manifest['poses_npz']}" if manifest.get("poses_npz") else None,
            "shared_with": [job.requester_email],
        }
        return manifest, publish_result

    def build_custom_reel(
        self,
        job: JobRecord,
        candidate_ids: list[str],
        *,
        order: str = "chronological",
        reel_builder: ReelBuilder = concat_clips_to_reel,
    ) -> dict[str, Any]:
        chosen, digest = _resolve_selected_candidates(job, candidate_ids, order=order)
        out_rel = f"plays/custom_reel_{digest}.mp4"
        out_mp4 = (self.published_dir / job.id / out_rel).resolve()
        if not out_mp4.is_relative_to((self.published_dir / job.id).resolve()):
            raise ValueError("Invalid custom reel output path")
        existing = _find_existing_custom_reel(job, digest)
        if existing is not None and out_mp4.is_file() and out_mp4.stat().st_size > 0:
            return existing
        clip_paths = [self.resolve_published_file(job.id, str(c["path"])) for c in chosen]
        reel_builder(clip_paths, out_mp4)
        base = f"{self.public_base_url}/api/jobs/{job.id}/files"
        return {
            "id": digest,
            "reel_url": f"{base}/{out_rel}",
            "candidate_ids": [str(c["id"]) for c in chosen],
            "clip_count": len(chosen),
            "duration_s": round(sum(float(c.get("duration_s", 0.0)) for c in chosen), 2),
            "order": order,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }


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

    def _download_file(self, client: httpx.Client, token: str, file_id: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with client.stream(
            "GET",
            f"{DRIVE_FILES_URL}/{file_id}?alt=media",
            headers={"Authorization": f"Bearer {token}"},
        ) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Google Drive download failed for {file_id} (HTTP {resp.status_code})")
            with dest.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        return dest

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

        upload_paths: list[str] = ["worker_manifest.json"]
        for entry in manifest.get("files", []):
            upload_paths.append(str(entry["path"]))
        # Validate every manifest path stays inside extract_dir BEFORE creating any Drive folder or upload.
        resolved_uploads: list[tuple[str, Path]] = []
        for rel_path in upload_paths:
            local_file = _resolve_contained_path(extract_dir, rel_path)
            if local_file.is_file():
                resolved_uploads.append((rel_path, local_file))
        has_clips_subdir = any(p.startswith("plays/clips/") for p, _ in resolved_uploads)

        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=300.0)
        clips_folder_id: str | None = None
        clips_folder_url: str | None = None
        uploaded_urls: dict[str, str] = {}
        uploaded_ids: dict[str, str] = {}
        try:
            token = self._refresh_access_token(client)
            folder_id, folder_url = self._create_folder(client, token, folder_name, self.root_folder_id)
            if has_clips_subdir:
                clips_folder_id, clips_folder_url = self._create_folder(client, token, "clips", folder_id)

            for rel_path, local_file in resolved_uploads:
                target_parent = clips_folder_id if (clips_folder_id and rel_path.startswith("plays/clips/")) else folder_id
                file_id, web_link = self._upload_file(client, token, local_file, target_parent)
                uploaded_urls[rel_path] = web_link
                uploaded_ids[rel_path] = file_id

            requester = job.requester_email.strip().lower()
            shared_with = [self.owner_email]
            if requester and requester != self.owner_email:
                self._grant_reader_permission(client, token, folder_id, requester)
                shared_with.append(requester)
        finally:
            if close_client:
                client.close()

        reel_rel = manifest.get("reel")
        debug_reel_rel = manifest.get("debug_reel")
        clips_rel = manifest.get("clips", [])
        candidates = []
        for item in _manifest_candidates_fallback(manifest):
            rel = str(item["path"])
            if rel not in uploaded_urls:
                continue
            debug_rel = item.get("debug_path")
            thumb_rel = item.get("thumbnail_path")
            thumb_file_id = uploaded_ids.get(str(thumb_rel)) if thumb_rel else None
            thumb_url = (
                f"https://drive.google.com/thumbnail?id={thumb_file_id}&sz=w640"
                if thumb_file_id
                else None
            )
            candidates.append({
                **item,
                "clip_url": uploaded_urls[rel],
                "file_id": uploaded_ids[rel],
                "debug_clip_url": uploaded_urls.get(debug_rel) if debug_rel else None,
                "thumbnail_file_id": thumb_file_id,
                "thumbnail_url": thumb_url,
                "hidden": bool(item.get("hidden", False)),
                "label": str(item.get("label", "") or ""),
            })
        publish_result: dict[str, Any] = {
            "mode": self.mode,
            "folder_id": folder_id,
            "folder_url": folder_url,
            "clips_folder_id": clips_folder_id,
            "clips_folder_url": clips_folder_url,
            "reel_url": uploaded_urls.get(reel_rel) if reel_rel else None,
            "debug_reel_url": uploaded_urls.get(debug_reel_rel) if debug_reel_rel else None,
            "clip_urls": [uploaded_urls[c] for c in clips_rel if c in uploaded_urls],
            "candidates": candidates,
            "selection_policy": manifest.get("selection_policy"),
            "custom_reels": [],
            "review_url": uploaded_urls.get("plays/review.html"),
            "poses_url": uploaded_urls.get(manifest["poses_npz"]) if manifest.get("poses_npz") else None,
            "shared_with": shared_with,
        }
        return manifest, publish_result

    def build_custom_reel(
        self,
        job: JobRecord,
        candidate_ids: list[str],
        *,
        order: str = "chronological",
        reel_builder: ReelBuilder = concat_clips_to_reel,
    ) -> dict[str, Any]:
        chosen, digest = _resolve_selected_candidates(job, candidate_ids, order=order)
        existing = _find_existing_custom_reel(job, digest)
        if existing is not None and existing.get("file_id"):
            return existing
        result = job.publish_result or {}
        folder_id = result.get("folder_id")
        if not folder_id:
            raise ValueError("Published Google Drive folder_id is missing for this job")
        for cand in chosen:
            if not cand.get("file_id"):
                raise ValueError(f"Candidate clip {cand.get('id')!r} is missing its Google Drive file_id")

        close_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=300.0)
        try:
            token = self._refresh_access_token(client)
            with tempfile.TemporaryDirectory(prefix=f"hl_reel_{job.id}_") as td:
                tmp_dir = Path(td)
                local_clips: list[Path] = []
                for idx, cand in enumerate(chosen, 1):
                    # Always use a fixed safe temp filename (never embed untrusted manifest clip_name).
                    clip_dest = tmp_dir / f"{idx:03d}.mp4"
                    self._download_file(client, token, str(cand["file_id"]), clip_dest)
                    local_clips.append(clip_dest)
                out_mp4 = tmp_dir / f"custom_reel_{digest}.mp4"
                reel_builder(local_clips, out_mp4)
                file_id, web_link = self._upload_file(client, token, out_mp4, str(folder_id))
        finally:
            if close_client:
                client.close()

        return {
            "id": digest,
            "reel_url": web_link,
            "file_id": file_id,
            "candidate_ids": [str(c["id"]) for c in chosen],
            "clip_count": len(chosen),
            "duration_s": round(sum(float(c.get("duration_s", 0.0)) for c in chosen), 2),
            "order": order,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }


def build_publisher(settings: Settings) -> ResultPublisher:
    """Instantiate the configured ResultPublisher without coupling callers to FastAPI."""
    if settings.publisher_mode == "gdrive":
        return GoogleDrivePublisher(settings)
    if settings.publisher_mode == "local":
        return LocalFolderPublisher(data_dir=settings.local_data_dir, public_base_url=settings.public_base_url)
    raise ValueError(f"Unsupported PUBLISHER_MODE: {settings.publisher_mode!r}")
