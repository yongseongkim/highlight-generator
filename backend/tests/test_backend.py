"""Behavior tests for backend API, PostgreSQL repository, Windows pull agent, and Google Drive ACLs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
for p in (str(BACKEND_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.auth import AuthError, create_session_token, exchange_google_code, verify_session_token  # noqa: E402
from app.config import Settings  # noqa: E402
from app.db.postgres import PostgresJobRepository  # noqa: E402
from app.db.repository import InMemoryJobRepository  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import JobRecord, JobStatus  # noqa: E402
from app.publisher import GoogleDrivePublisher, LocalFolderPublisher, safe_extract_tar  # noqa: E402
from app.runner import build_worker_router, sign_tencent_tc3_headers  # noqa: E402
from app.storage import LocalDiskStorage, UploadTarget, WorkerIoBinding  # noqa: E402
from worker.dispatch import (  # noqa: E402
    GcpBatchConfig,
    GcpBatchDispatcher,
    TargetUnavailableError,
    TencentSpotConfig,
    TencentSpotDispatcher,
    WorkerRouter,
)

VALID_COURT = {
    "normalized": True,
    "polygon": [[0.2, 0.45], [0.8, 0.45], [0.95, 0.95], [0.05, 0.95]],
    "net": [[0.3, 0.6], [0.85, 0.65]],
}


def _make_sample_result_tar(tar_path: Path, *, stem: str = "match") -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "detect").mkdir()
        (root / "plays").mkdir()
        (root / "court.json").write_text(json.dumps(VALID_COURT), encoding="utf-8")
        (root / "detect" / f"{stem}_poses.npz").write_bytes(b"npz-bytes")
        (root / "detect" / f"{stem}_highlights.json").write_text("{}", encoding="utf-8")
        (root / "plays" / f"{stem}_plays.mp4").write_bytes(b"reel-mp4")
        (root / "plays" / f"{stem}_play1_motion_candidate.mp4").write_bytes(b"clip1-mp4")
        (root / "plays" / f"{stem}_plays.json").write_text("{}", encoding="utf-8")
        (root / "plays" / "review.html").write_text("<html>ok</html>", encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "job_id": "test-job",
            "reel": f"plays/{stem}_plays.mp4",
            "clips": [f"plays/{stem}_play1_motion_candidate.mp4"],
            "review_html": "plays/review.html",
            "plays_json": f"plays/{stem}_plays.json",
            "poses_npz": f"detect/{stem}_poses.npz",
            "highlights_json": f"detect/{stem}_highlights.json",
            "court_json": "court.json",
            "files": [
                {"path": "court.json", "size_bytes": 1, "sha256": "x"},
                {"path": f"detect/{stem}_poses.npz", "size_bytes": 9, "sha256": "x"},
                {"path": f"plays/{stem}_plays.mp4", "size_bytes": 8, "sha256": "x"},
                {"path": f"plays/{stem}_play1_motion_candidate.mp4", "size_bytes": 9, "sha256": "x"},
                {"path": "plays/review.html", "size_bytes": 15, "sha256": "x"},
            ],
        }
        (root / "worker_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with tarfile.open(tar_path, mode="w") as archive:
            for item in root.rglob("*"):
                if item.is_file():
                    archive.add(item, arcname=str(item.relative_to(root)))
    return tar_path


class _FakeCloudParStorage:
    mode = "oci"

    def __init__(self, tmp_dir: Path) -> None:
        self.tmp_dir = tmp_dir
        self.cleaned: list[tuple[str | None, str | None]] = []
        self.result_tars: dict[str, Path] = {}
        self.prepare_io_calls: list[str] = []

    def prepare_upload(self, job_id: str, video_name: str) -> UploadTarget:
        key = f"jobs/{job_id}/input/{video_name}"
        return UploadTarget(
            storage_key=key,
            upload_url=f"https://objectstorage.ap-seoul-1.oraclecloud.com/p/UP_TOK/n/ns/b/buf/o/{key}",
        )

    def prepare_worker_io(self, *, job_id: str, input_key: str | None, video_name: str, remote_worker: bool) -> WorkerIoBinding:
        self.prepare_io_calls.append(job_id)
        result_key = f"jobs/{job_id}/result.tar"
        return WorkerIoBinding(
            input_par_url=(
                f"https://objectstorage.ap-seoul-1.oraclecloud.com/p/IN_TOK/n/ns/b/buf/o/{input_key}"
                if input_key
                else None
            ),
            result_key=result_key,
            result_par_url=f"https://objectstorage.ap-seoul-1.oraclecloud.com/p/OUT_TOK/n/ns/b/buf/o/{result_key}",
        )

    def get_preview_source(self, input_key: str) -> str:
        return f"https://objectstorage.ap-seoul-1.oraclecloud.com/p/PRE_TOK/n/ns/b/buf/o/{input_key}"

    def preview_file_path(self, job_id: str) -> Path:
        return self.tmp_dir / f"{job_id}.jpg"

    def materialize_result_tar(self, result_key: str, dest_tar: Path) -> Path:
        src = self.result_tars[result_key]
        dest_tar.write_bytes(src.read_bytes())
        return dest_tar

    def cleanup_job_temp(self, *, input_key: str | None, result_key: str | None) -> None:
        self.cleaned.append((input_key, result_key))


class PostgresRepositorySqlTests(unittest.TestCase):
    def test_postgres_repo_uses_skip_locked_and_clears_worker_env_on_claim(self) -> None:
        executed: list[tuple[str, tuple | None]] = []

        class FakeCursor:
            rowcount = 1

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def execute(self, sql: str, params=None) -> None:
                executed.append((sql, params))

            def fetchone(self):
                last_sql = executed[-1][0]
                if "assigned_target IS NULL" in last_sql and "FOR UPDATE SKIP LOCKED" in last_sql:
                    now = datetime.now(timezone.utc)
                    return (
                        "job-100", "owner@example.com", "Pending Match", "youtube",
                        "https://youtu.be/0dj21Djz180", "0dj21Djz180.mp4", "badminton", "sam3",
                        "windows", "windows", "win-1", None, "RUNNING", None, None, None,
                        VALID_COURT, {"max_highlights": 7}, None, [], None, None, None, now, now,
                    )
                if "ON CONFLICT (worker_id)" in last_sql:
                    return ("win-1", "windows", "cuda:0", "RTX 4060 Ti", "Windows", datetime.now(timezone.utc))
                if "SELECT 1 FROM worker_heartbeats" in last_sql:
                    return (1,)
                return None

        class FakeConn:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def cursor(self):
                return FakeCursor()

            def commit(self) -> None:
                return None

        class FakePool:
            def connection(self):
                return FakeConn()

            def close(self) -> None:
                return None

        repo = PostgresJobRepository("postgresql://unused", pool=FakePool())
        repo.init_schema()
        self.assertIn("CREATE TABLE IF NOT EXISTS jobs", executed[0][0])
        self.assertIn("start_params JSONB", executed[0][0])
        self.assertIn("CREATE TABLE IF NOT EXISTS worker_heartbeats", executed[0][0])

        pending = repo.claim_next_pending_job(
            allowed_requested_targets=("windows", "auto"),
            assigned_target="windows",
            worker_id="win-1",
            auto_grace_s=30.0,
            retry_backoff_s=60.0,
        )
        self.assertIsNotNone(pending)
        assert pending is not None
        self.assertEqual(pending.id, "job-100")
        self.assertEqual(pending.start_params, {"max_highlights": 7})
        pending_sql = executed[-1][0]
        self.assertIn("FOR UPDATE SKIP LOCKED", pending_sql)
        self.assertIn("assigned_target IS NULL", pending_sql)
        self.assertIn("worker_env = NULL", pending_sql)

        reclaimed = repo.reclaim_stale_dispatching_jobs(max_age_s=120.0)
        self.assertEqual(reclaimed, 1)
        reclaim_sql = executed[-1][0]
        self.assertIn("assigned_target = 'cloud_dispatching'", reclaim_sql)
        self.assertIn("status = 'QUEUED'", reclaim_sql)

        hb = repo.upsert_heartbeat("win-1", target="windows", device="cuda:0", gpu_name="RTX 4060 Ti")
        self.assertEqual(hb.worker_id, "win-1")
        self.assertTrue(repo.has_online_worker("windows", ttl_s=90.0))

    def test_postgres_repo_locks_row_for_candidate_annotations(self) -> None:
        executed: list[tuple[str, tuple | None]] = []
        stored_result = {
            "mode": "local",
            "candidates": [{"id": "c001", "rank": 1, "hidden": False, "label": ""}],
        }

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def execute(self, sql: str, params=None) -> None:
                executed.append((sql, params))

            def fetchone(self):
                last_sql, last_params = executed[-1]
                if "SELECT publish_result FROM jobs WHERE id = %s FOR UPDATE" in last_sql:
                    return (stored_result,)
                if "UPDATE jobs SET publish_result = %s" in last_sql:
                    now = datetime.now(timezone.utc)
                    updated_payload = last_params[0].obj if hasattr(last_params[0], "obj") else last_params[0]
                    return (
                        "job-100", "owner@example.com", "Match", "upload",
                        None, "match.mp4", "badminton", "sam3",
                        "local", "local", None, None, "DONE", None, None, None,
                        VALID_COURT, None, None, [], None, updated_payload, None, now, now,
                    )
                return None

        class FakeConn:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def cursor(self):
                return FakeCursor()

            def commit(self) -> None:
                return None

        class FakePool:
            def connection(self):
                return FakeConn()

            def close(self) -> None:
                return None

        repo = PostgresJobRepository("postgresql://unused", pool=FakePool())
        updated = repo.update_candidate_annotations("job-100", {"c001": {"hidden": True, "label": " 오탐 "}})
        self.assertIn("SELECT publish_result FROM jobs WHERE id = %s FOR UPDATE", executed[0][0])
        self.assertIn("UPDATE jobs SET publish_result = %s", executed[1][0])
        c1 = updated.publish_result["candidates"][0]
        self.assertTrue(c1["hidden"])
        self.assertEqual(c1["label"], "오탐")


class AuthAndSecurityTests(unittest.TestCase):
    def test_session_token_tamper_expiry_and_allowlist_checks(self) -> None:
        secret = "super-secret-signing-key"
        allowed = frozenset({"owner@example.com", "friend@example.com"})
        token = create_session_token(email="friend@example.com", name="Friend", secret=secret, ttl_s=3600, now=1000)

        sess = verify_session_token(token, secret=secret, owner_email="owner@example.com", allowed_emails=allowed, now=1500)
        self.assertEqual(sess.email, "friend@example.com")
        self.assertFalse(sess.is_owner)

        # Tampered signature fails
        with self.assertRaises(AuthError):
            verify_session_token(token[:-2] + "aa", secret=secret, owner_email="owner@example.com", allowed_emails=allowed, now=1500)

        # Expired token fails
        with self.assertRaises(AuthError):
            verify_session_token(token, secret=secret, owner_email="owner@example.com", allowed_emails=allowed, now=5000)

        # Removed from allowlist fails
        with self.assertRaises(AuthError):
            verify_session_token(
                token,
                secret=secret,
                owner_email="owner@example.com",
                allowed_emails=frozenset({"owner@example.com"}),
                now=1500,
            )

    def test_google_oauth_exchange_requires_verified_allowlisted_email(self) -> None:
        settings = Settings.from_env({
            "AUTH_MODE": "google",
            "OWNER_EMAIL": "owner@example.com",
            "ALLOWED_EMAILS": "owner@example.com,friend@example.com",
            "GOOGLE_OAUTH_CLIENT_ID": "cid",
            "GOOGLE_OAUTH_CLIENT_SECRET": "csec",
            "PUBLIC_BASE_URL": "https://hl.example.com",
        })

        def make_client(profile: dict) -> httpx.Client:
            def handler(request: httpx.Request) -> httpx.Response:
                if "oauth2.googleapis.com/token" in str(request.url):
                    return httpx.Response(200, json={"access_token": "tok"})
                return httpx.Response(200, json=profile)

            return httpx.Client(transport=httpx.MockTransport(handler))

        ok_session = exchange_google_code(
            settings,
            code="abc",
            http_client=make_client({"email": "friend@example.com", "email_verified": True, "name": "Min"}),
        )
        self.assertEqual(ok_session.email, "friend@example.com")
        self.assertFalse(ok_session.is_owner)

        with self.assertRaises(AuthError):
            exchange_google_code(
                settings,
                code="abc",
                http_client=make_client({"email": "friend@example.com", "email_verified": False}),
            )

        with self.assertRaises(AuthError):
            exchange_google_code(
                settings,
                code="abc",
                http_client=make_client({"email": "stranger@example.com", "email_verified": True}),
            )

    def test_safe_extract_tar_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evil_tar = root / "evil.tar"
            payload = root / "x.txt"
            payload.write_text("pwn", encoding="utf-8")
            with tarfile.open(evil_tar, "w") as archive:
                archive.add(payload, arcname="../escape.txt")
            with self.assertRaises(ValueError):
                safe_extract_tar(evil_tar, root / "dest")

    def test_tencent_tc3_signature_format(self) -> None:
        headers = sign_tencent_tc3_headers(
            secret_id="AKIDtest",
            secret_key="SECRETtest",
            service="cvm",
            host="cvm.tencentcloudapi.com",
            action="RunInstances",
            version="2017-03-12",
            region="ap-seoul",
            payload_json='{"InstanceCount":1}',
            timestamp=1700000000,
        )
        self.assertTrue(headers["Authorization"].startswith("TC3-HMAC-SHA256 Credential=AKIDtest/2023-11-14/cvm/tc3_request"))
        self.assertEqual(headers["X-TC-Action"], "RunInstances")
        self.assertEqual(headers["X-TC-Region"], "ap-seoul")


class GoogleDrivePublisherTests(unittest.TestCase):
    def test_private_drive_folder_grants_reader_only_when_requester_not_owner(self) -> None:
        settings = Settings.from_env({
            "OWNER_EMAIL": "owner@example.com",
            "PUBLISHER_MODE": "gdrive",
            "GDRIVE_CLIENT_ID": "gd-cid",
            "GDRIVE_CLIENT_SECRET": "gd-csec",
            "GDRIVE_REFRESH_TOKEN": "gd-refresh",
            "GDRIVE_ROOT_FOLDER_ID": "root-folder-123",
        })

        def run_for_requester(requester_email: str) -> tuple[dict, list[dict]]:
            permission_calls: list[dict] = []
            counter = [0]

            def handler(request: httpx.Request) -> httpx.Response:
                url = str(request.url)
                if "oauth2.googleapis.com/token" in url:
                    return httpx.Response(200, json={"access_token": "drive-access-tok"})
                if "/permissions" in url:
                    self.assertIn("sendNotificationEmail=false", url)
                    permission_calls.append(json.loads(request.content.decode("utf-8")))
                    return httpx.Response(200, json={"id": "perm-1"})
                if "upload/drive/v3/files" in url and request.method == "POST":
                    counter[0] += 1
                    return httpx.Response(200, headers={"Location": f"https://upload.example.com/session/{counter[0]}"})
                if "upload.example.com/session/" in url and request.method == "PUT":
                    fid = f"file-{counter[0]}"
                    return httpx.Response(200, json={"id": fid, "webViewLink": f"https://drive.google.com/file/d/{fid}/view"})
                if "drive/v3/files" in url and request.method == "POST":
                    meta = json.loads(request.content.decode("utf-8"))
                    self.assertEqual(meta["parents"], ["root-folder-123"])
                    return httpx.Response(200, json={"id": "folder-99", "webViewLink": "https://drive.google.com/drive/folders/folder-99"})
                raise AssertionError(f"Unexpected Drive HTTP call: {request.method} {url}")

            client = httpx.Client(transport=httpx.MockTransport(handler))
            pub = GoogleDrivePublisher(settings, http_client=client)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                tar_path = _make_sample_result_tar(tmp_path / "result.tar")
                job = JobRecord(
                    id="abcdef123456",
                    requester_email=requester_email,
                    title="Sunday Doubles",
                    source_type="upload",
                    video_name="match.mp4",
                )
                _, result = pub.publish(job, tar_path, tmp_path / "work")
            return result, permission_calls

        # Friend request: owner keeps ownership + friend gets single folder reader permission
        friend_res, friend_perms = run_for_requester("friend@example.com")
        self.assertEqual(len(friend_perms), 1)
        self.assertEqual(
            friend_perms[0],
            {"type": "user", "role": "reader", "emailAddress": "friend@example.com"},
        )
        self.assertEqual(friend_res["shared_with"], ["owner@example.com", "friend@example.com"])
        self.assertEqual(friend_res["folder_id"], "folder-99")
        self.assertIsNotNone(friend_res["reel_url"])
        self.assertIsNotNone(friend_res["poses_url"])

        # Owner request: no redundant permissions.create call
        owner_res, owner_perms = run_for_requester("owner@example.com")
        self.assertEqual(owner_perms, [])
        self.assertEqual(owner_res["shared_with"], ["owner@example.com"])

    def test_drive_publisher_places_candidate_clips_in_clips_subfolder_and_builds_custom_reel(self) -> None:
        settings = Settings.from_env({
            "OWNER_EMAIL": "owner@example.com",
            "PUBLISHER_MODE": "gdrive",
            "GDRIVE_CLIENT_ID": "gd-cid",
            "GDRIVE_CLIENT_SECRET": "gd-csec",
            "GDRIVE_REFRESH_TOKEN": "gd-refresh",
            "GDRIVE_ROOT_FOLDER_ID": "root-folder-123",
        })
        created_folders: list[dict] = []
        uploaded_parents: dict[str, str] = {}
        downloaded_ids: list[str] = []
        counter = [0]
        pending_meta: dict[str, dict] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "oauth2.googleapis.com/token" in url:
                return httpx.Response(200, json={"access_token": "drive-tok"})
            if "/permissions" in url:
                return httpx.Response(200, json={"id": "perm-1"})
            if "alt=media" in url and request.method == "GET":
                fid = url.split("/files/")[1].split("?")[0]
                downloaded_ids.append(fid)
                return httpx.Response(200, content=f"mp4-bytes-{fid}".encode("utf-8"))
            if "upload/drive/v3/files" in url and request.method == "POST":
                counter[0] += 1
                meta = json.loads(request.content.decode("utf-8"))
                sess = f"https://upload.example.com/session/{counter[0]}"
                pending_meta[sess] = meta
                uploaded_parents[meta["name"]] = meta["parents"][0]
                return httpx.Response(200, headers={"Location": sess})
            if "upload.example.com/session/" in url and request.method == "PUT":
                fid = f"file-{counter[0]}"
                return httpx.Response(200, json={"id": fid, "webViewLink": f"https://drive.google.com/file/d/{fid}/view"})
            if "drive/v3/files" in url and request.method == "POST":
                meta = json.loads(request.content.decode("utf-8"))
                created_folders.append(meta)
                if meta["name"] == "clips":
                    return httpx.Response(200, json={"id": "folder-clips", "webViewLink": "https://drive.google.com/drive/folders/folder-clips"})
                return httpx.Response(200, json={"id": "folder-match", "webViewLink": "https://drive.google.com/drive/folders/folder-match"})
            raise AssertionError(f"Unexpected Drive HTTP call: {request.method} {url}")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        pub = GoogleDrivePublisher(settings, http_client=client)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "stage"
            (stage / "detect").mkdir(parents=True)
            (stage / "plays" / "clips").mkdir(parents=True)
            (stage / "court.json").write_text(json.dumps(VALID_COURT), encoding="utf-8")
            (stage / "detect" / "match_poses.npz").write_bytes(b"npz")
            (stage / "detect" / "match_highlights.json").write_text("{}", encoding="utf-8")
            (stage / "plays" / "match_plays.mp4").write_bytes(b"reel")
            (stage / "plays" / "review.html").write_text("<html></html>", encoding="utf-8")
            (stage / "plays" / "match_plays.json").write_text("{}", encoding="utf-8")
            for name in ("match_clip01.mp4", "match_clip02.mp4", "match_clip03.mp4"):
                (stage / "plays" / "clips" / name).write_bytes(f"bytes-{name}".encode("utf-8"))

            manifest = {
                "schema_version": 1,
                "job_id": "job-drive-pool",
                "reel": "plays/match_plays.mp4",
                "clips": ["plays/clips/match_clip01.mp4", "plays/clips/match_clip03.mp4"],
                "candidate_clips": [
                    {"id": "c01", "rank": 1, "recommended": True, "path": "plays/clips/match_clip01.mp4", "clip_name": "match_clip01.mp4", "play_start_s": 10.0, "play_end_s": 20.0, "start_s": 9.3, "end_s": 20.8, "duration_s": 11.5, "ranking_score": 1.2},
                    {"id": "c02", "rank": 3, "recommended": False, "path": "plays/clips/match_clip02.mp4", "clip_name": "match_clip02.mp4", "play_start_s": 30.0, "play_end_s": 38.0, "start_s": 29.3, "end_s": 38.8, "duration_s": 9.5, "ranking_score": 0.9},
                    {"id": "c03", "rank": 2, "recommended": True, "path": "plays/clips/match_clip03.mp4", "clip_name": "match_clip03.mp4", "play_start_s": 50.0, "play_end_s": 60.0, "start_s": 49.3, "end_s": 60.8, "duration_s": 11.5, "ranking_score": 1.1},
                ],
                "candidate_clip_count": 3,
                "selected_unit_count": 2,
                "poses_npz": "detect/match_poses.npz",
                "files": [
                    {"path": "court.json"},
                    {"path": "detect/match_poses.npz"},
                    {"path": "detect/match_highlights.json"},
                    {"path": "plays/match_plays.mp4"},
                    {"path": "plays/review.html"},
                    {"path": "plays/match_plays.json"},
                    {"path": "plays/clips/match_clip01.mp4"},
                    {"path": "plays/clips/match_clip02.mp4"},
                    {"path": "plays/clips/match_clip03.mp4"},
                ],
            }
            (stage / "worker_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            tar_path = root / "result.tar"
            with tarfile.open(tar_path, "w") as archive:
                for f in stage.rglob("*"):
                    if f.is_file():
                        archive.add(f, arcname=f.relative_to(stage).as_posix())

            job = JobRecord(
                id="job-drive-pool",
                requester_email="owner@example.com",
                title="Drive Pool Match",
                source_type="upload",
                video_name="match.mp4",
            )
            _, result = pub.publish(job, tar_path, root / "work")
            job.publish_result = result

            # Top-level match folder gets reel/review; clips/ subfolder gets all 3 candidate clips.
            self.assertEqual([f["name"] for f in created_folders][1], "clips")
            self.assertEqual(created_folders[1]["parents"], ["folder-match"])
            self.assertEqual(uploaded_parents["match_plays.mp4"], "folder-match")
            self.assertEqual(uploaded_parents["review.html"], "folder-match")
            self.assertEqual(uploaded_parents["match_clip01.mp4"], "folder-clips")
            self.assertEqual(uploaded_parents["match_clip02.mp4"], "folder-clips")
            self.assertEqual(uploaded_parents["match_clip03.mp4"], "folder-clips")
            self.assertEqual(result["clips_folder_id"], "folder-clips")
            self.assertEqual(len(result["candidates"]), 3)

            # Custom reel stitches ONLY requested clips (chronological c02 -> c03) and uploads to match folder.
            stitched_names: list[str] = []

            def fake_builder(paths: list[Path], out_mp4: Path) -> Path:
                stitched_names.extend(p.name for p in paths)
                out_mp4.write_bytes(b"custom-drive-reel")
                return out_mp4

            custom = pub.build_custom_reel(job, ["c03", "c02"], order="chronological", reel_builder=fake_builder)
            self.assertEqual(custom["candidate_ids"], ["c02", "c03"])
            self.assertEqual(custom["clip_count"], 2)
            self.assertEqual(stitched_names, ["001.mp4", "002.mp4"])
            by_id = {c["id"]: c["file_id"] for c in result["candidates"]}
            self.assertEqual(downloaded_ids, [by_id["c02"], by_id["c03"]])
            self.assertEqual(uploaded_parents[f"custom_reel_{custom['id']}.mp4"], "folder-match")
            self.assertTrue(custom["reel_url"].startswith("https://drive.google.com/file/d/"))

            # Idempotency: repeating the exact same selection reuses existing custom reel without re-uploading.
            job.publish_result["custom_reels"] = [custom]
            prior_downloads = len(downloaded_ids)
            prior_uploads = counter[0]
            reused = pub.build_custom_reel(job, ["c02", "c03"], order="chronological", reel_builder=fake_builder)
            self.assertEqual(reused["file_id"], custom["file_id"])
            self.assertEqual(len(downloaded_ids), prior_downloads)
            self.assertEqual(counter[0], prior_uploads)

    def test_drive_publisher_blocks_manifest_path_traversal(self) -> None:
        settings = Settings.from_env({
            "OWNER_EMAIL": "owner@example.com",
            "PUBLISHER_MODE": "gdrive",
            "GDRIVE_CLIENT_ID": "gd-cid",
            "GDRIVE_CLIENT_SECRET": "gd-csec",
            "GDRIVE_REFRESH_TOKEN": "gd-refresh",
            "GDRIVE_ROOT_FOLDER_ID": "root-folder-123",
        })
        uploaded: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "oauth2.googleapis.com/token" in url:
                return httpx.Response(200, json={"access_token": "drive-tok"})
            if "drive/v3/files" in url and request.method == "POST":
                return httpx.Response(200, json={"id": "folder-match", "webViewLink": "https://drive.google.com/drive/folders/folder-match"})
            uploaded.append(url)
            return httpx.Response(200, json={"id": "file-x", "webViewLink": "https://drive.google.com/file/d/file-x/view"})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        pub = GoogleDrivePublisher(settings, http_client=client)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "secret.env"
            secret.write_text("TOP_SECRET=1", encoding="utf-8")
            stage = root / "stage"
            stage.mkdir()
            (stage / "worker_manifest.json").write_text(
                json.dumps({"files": [{"path": "../../secret.env"}]}),
                encoding="utf-8",
            )
            tar_path = root / "result.tar"
            with tarfile.open(tar_path, "w") as archive:
                archive.add(stage / "worker_manifest.json", arcname="worker_manifest.json")

            job = JobRecord(
                id="job-traversal",
                requester_email="owner@example.com",
                title="Bad Manifest",
                source_type="upload",
                video_name="match.mp4",
            )
            with self.assertRaises(ValueError):
                pub.publish(job, tar_path, root / "work")
            self.assertEqual(uploaded, [])


class BackendApiEndToEndTests(unittest.TestCase):
    def test_local_mode_upload_preview_court_validation_run_and_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "yolo11s-pose.pt").write_bytes(b"pose")

            settings = Settings.from_env({
                "AUTH_MODE": "local",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "WORKER_DEFAULT_TARGET": "local",
                "LOCAL_DATA_DIR": str(data_dir),
                "HIGHLIGHT_MODELS_DIR": str(models_dir),
                "LOCAL_WORKER_DEVICE": "mps",
                "OWNER_EMAIL": "owner@example.com",
            })
            repo = InMemoryJobRepository()

            def fake_worker_cli(cmd: list[str]) -> None:
                out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                stem = Path(cmd[3]).stem
                if cmd[2] == "worker.highlight.detect":
                    (out_dir / f"{stem}_poses.npz").write_bytes(b"npz-local")
                    (out_dir / f"{stem}_highlights.json").write_text("{}", encoding="utf-8")
                elif cmd[2] == "worker.highlight.plays":
                    (out_dir / f"{stem}_plays.mp4").write_bytes(b"reel-local")
                    (out_dir / f"{stem}_play1_motion_candidate.mp4").write_bytes(b"clip1-local")
                    (out_dir / "review.html").write_text("<html>review</html>", encoding="utf-8")
                    (out_dir / f"{stem}_plays.json").write_text(
                        json.dumps({
                            "reel": f"{stem}_plays.mp4",
                            "selected_units": [{"clip": f"{stem}_play1_motion_candidate.mp4"}],
                        }),
                        encoding="utf-8",
                    )

            def fake_preview(_src, out_jpg: Path) -> Path:
                out_jpg.parent.mkdir(parents=True, exist_ok=True)
                out_jpg.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
                return out_jpg

            router = build_worker_router(settings, repo, local_command_runner=fake_worker_cli)
            app = create_app(
                settings=settings,
                repo=repo,
                router=router,
                preview_extractor=fake_preview,
                run_local_in_background=False,
            )

            with TestClient(app) as client:
                # 1. Create upload job
                created = client.post(
                    "/api/jobs",
                    json={"title": "Local Match", "source_type": "upload", "video_name": "game.mp4", "detail_backend": "none"},
                )
                self.assertEqual(created.status_code, 200)
                job_id = created.json()["job"]["id"]
                self.assertEqual(created.json()["upload"]["method"], "PUT")

                # 2. Upload bytes directly via PUT
                up = client.put(f"/api/jobs/{job_id}/upload", content=b"fake-mp4-video-bytes")
                self.assertEqual(up.status_code, 200)
                self.assertEqual(up.json()["job"]["status"], "UPLOADED")

                # 3. Generate and fetch preview frame
                prev = client.post(f"/api/jobs/{job_id}/uploaded")
                self.assertEqual(prev.status_code, 200)
                self.assertEqual(prev.json()["job"]["status"], "PREVIEW_READY")
                img = client.get(f"/api/jobs/{job_id}/preview.jpg")
                self.assertEqual(img.status_code, 200)
                self.assertTrue(img.content.startswith(b"\xff\xd8"))

                # 4. Bad bowtie court is rejected before launching worker
                bad_court = {
                    "normalized": True,
                    "polygon": [[0.2, 0.4], [0.8, 0.9], [0.8, 0.4], [0.2, 0.9]],
                }
                rejected = client.post(f"/api/jobs/{job_id}/start", json={"court": bad_court})
                self.assertEqual(rejected.status_code, 422)

                # 5. Valid court runs worker, publishes locally, cleans temp upload
                started = client.post(f"/api/jobs/{job_id}/start", json={"court": VALID_COURT})
                self.assertEqual(started.status_code, 200)
                job_data = started.json()["job"]
                self.assertEqual(job_data["status"], "DONE")
                self.assertIsNotNone(job_data["result"]["reel_url"])
                self.assertIsNotNone(job_data["result"]["poses_url"])

                # 6. Download published reel via backend route
                reel_resp = client.get(f"/api/jobs/{job_id}/files/plays/game_plays.mp4")
                self.assertEqual(reel_resp.status_code, 200)
                self.assertEqual(reel_resp.content, b"reel-local")

    def test_windows_pull_acl_visibility_and_auto_fallback_to_tencent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings.from_env({
                "AUTH_MODE": "google",
                "STORAGE_MODE": "oci",
                "PUBLISHER_MODE": "local",
                "WORKER_DEFAULT_TARGET": "auto",
                "WORKER_FALLBACK_ORDER": "windows,gcp,tencent",
                "OWNER_EMAIL": "owner@example.com",
                "ALLOWED_EMAILS": "owner@example.com,friend@example.com",
                "SESSION_SECRET": "test-secret",
                "WORKER_TOKEN": "win-secret-tok",
                "LOCAL_DATA_DIR": str(root / "data"),
                "MAX_CONCURRENT_JOBS": "2",
                "MAX_DAILY_JOBS": "2",
            })
            repo = InMemoryJobRepository()
            cloud_storage = _FakeCloudParStorage(root / "previews")
            local_pub = LocalFolderPublisher(data_dir=root / "data", public_base_url="http://127.0.0.1:8000")

            gcp_disp = GcpBatchDispatcher(
                GcpBatchConfig(project_id="p", image_uri="img", service_account_email="sa@p.iam"),
                submit_fn=lambda *_args: (_ for _ in ()).throw(TargetUnavailableError("RESOURCE_POOL_EXHAUSTED")),
            )
            tc_disp = TencentSpotDispatcher(
                TencentSpotConfig(image_id="img", container_image="worker:v1", vpc_id="v", subnet_id="s"),
                submit_fn=lambda region, _payload: f"{region}:ins-spot-7",
            )
            router = WorkerRouter({"gcp": gcp_disp, "tencent": tc_disp})

            app = create_app(
                settings=settings,
                repo=repo,
                storage=cloud_storage,
                publisher=local_pub,
                router=router,
                run_local_in_background=False,
            )

            owner_cookie = create_session_token(email="owner@example.com", name="Owner", secret="test-secret", ttl_s=3600)
            friend_cookie = create_session_token(email="friend@example.com", name="Friend", secret="test-secret", ttl_s=3600)
            win_headers = {"Authorization": "Bearer win-secret-tok"}

            with TestClient(app) as client:
                # Unauthenticated user is blocked
                self.assertEqual(client.get("/api/jobs").status_code, 401)
                # Invalid worker token is blocked
                self.assertEqual(client.post("/api/worker/claim", json={"worker_id": "w"}).status_code, 401)

                # 1) Windows offline -> /start only queues in DB (no sync PAR or cloud call);
                #    CloudJobDispatcher tick then tries GCP (exhausted) -> falls back to Tencent Spot!
                client.cookies.set("hl_session", owner_cookie)
                j1 = client.post(
                    "/api/jobs",
                    json={"title": "Owner YT", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180"},
                ).json()["job"]["id"]
                s1 = client.post(f"/api/jobs/{j1}/start", json={"court": VALID_COURT})
                self.assertEqual(s1.status_code, 200)
                self.assertEqual(s1.json()["job"]["status"], "QUEUED")
                self.assertIsNone(s1.json()["job"]["assigned_target"])
                self.assertEqual(cloud_storage.prepare_io_calls, [])

                dispatched = app.state.cloud_dispatcher.dispatch_pending()
                self.assertEqual(dispatched, 1)
                self.assertEqual(cloud_storage.prepare_io_calls, [j1])
                j1_after = client.get(f"/api/jobs/{j1}").json()["job"]
                self.assertEqual(j1_after["status"], "RUNNING")
                self.assertEqual(j1_after["assigned_target"], "tencent")
                self.assertEqual([a[0] for a in j1_after["dispatch_attempts"]], ["windows", "gcp", "tencent"])

                # 2) Windows PC comes online -> friend submits job -> queued without PAR,
                #    then Windows PC pulls directly via /api/worker/claim ($0)!
                hb = client.post(
                    "/api/worker/heartbeat",
                    headers=win_headers,
                    json={"worker_id": "home-win", "gpu_name": "RTX 4060 Ti"},
                )
                self.assertEqual(hb.status_code, 200)

                client.cookies.set("hl_session", friend_cookie)
                # Friend cannot view owner's job
                self.assertEqual(client.get(f"/api/jobs/{j1}").status_code, 403)

                j2 = client.post(
                    "/api/jobs",
                    json={"title": "Friend YT", "source_type": "youtube", "youtube_url": "https://youtu.be/lp2hhnV7QXY"},
                ).json()["job"]["id"]
                s2 = client.post(f"/api/jobs/{j2}/start", json={"court": VALID_COURT})
                self.assertEqual(s2.status_code, 200)
                self.assertIsNone(s2.json()["job"]["assigned_target"])
                self.assertEqual(s2.json()["job"]["status"], "QUEUED")
                self.assertEqual(cloud_storage.prepare_io_calls, [j1])  # PAR not minted yet!

                # 3) Windows PC claims job atomically (minting fresh PAR on claim); second claim returns 204
                claim1 = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "home-win"})
                self.assertEqual(claim1.status_code, 200)
                self.assertEqual(claim1.json()["job_id"], j2)
                self.assertEqual(claim1.json()["env"]["YOUTUBE_URL"], "https://youtu.be/lp2hhnV7QXY")
                self.assertEqual(cloud_storage.prepare_io_calls, [j1, j2])
                self.assertEqual(repo.get_job(j2).assigned_target, "windows")
                self.assertIsNone(repo.get_job(j2).worker_env)

                claim2 = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "home-win"})
                self.assertEqual(claim2.status_code, 204)

                # 4) Windows PC uploads result.tar and reports complete -> published & temp cleaned
                tar_file = _make_sample_result_tar(root / "win_result.tar", stem="lp2hhnV7QXY")
                cloud_storage.result_tars[repo.get_job(j2).storage_result_key] = tar_file
                done = client.post(
                    "/api/worker/complete",
                    headers=win_headers,
                    json={"job_id": j2, "worker_id": "home-win", "status": "succeeded"},
                )
                self.assertEqual(done.status_code, 200)
                self.assertEqual(done.json()["status"], "DONE")
                self.assertEqual(len(cloud_storage.cleaned), 1)

                # 5) Owner sees BOTH jobs; friend sees ONLY their own job
                self.assertEqual(len(client.get("/api/jobs").json()["jobs"]), 1)
                client.cookies.set("hl_session", owner_cookie)
                self.assertEqual(len(client.get("/api/jobs").json()["jobs"]), 2)

                # 6) Daily job limit (MAX_DAILY_JOBS=2) blocks a 3rd start
                j3 = client.post(
                    "/api/jobs",
                    json={"title": "Third", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180"},
                ).json()["job"]["id"]
                s3 = client.post(f"/api/jobs/{j3}/start", json={"court": VALID_COURT})
                self.assertEqual(s3.status_code, 429)

    def test_backend_serves_static_frontend_dist_same_origin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            (dist / "assets").mkdir(parents=True)
            (dist / "index.html").write_text("<!doctype html><div id='root'></div>", encoding="utf-8")
            (dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
            (dist / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
            (dist / "favicon.ico").write_bytes(b"\x00\x00\x01\x00")
            (dist / "apple-touch-icon.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (dist / "icon-192.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (dist / "icon-512.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (dist / "icon-512-transparent.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (dist / "site.webmanifest").write_text('{"name":"Highlight Generator"}', encoding="utf-8")
            (dist / "secret.txt").write_text("should-not-be-served", encoding="utf-8")

            settings = Settings.from_env({
                "AUTH_MODE": "local",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "LOCAL_DATA_DIR": str(root / "data"),
                "FRONTEND_DIST_DIR": str(dist),
            })
            repo = InMemoryJobRepository()
            app = create_app(settings=settings, repo=repo)
            with TestClient(app) as client:
                idx = client.get("/")
                self.assertEqual(idx.status_code, 200)
                self.assertIn("id='root'", idx.text)
                asset = client.get("/assets/app.js")
                self.assertEqual(asset.status_code, 200)
                self.assertIn("console.log('ok')", asset.text)

                expected_root_files = {
                    "/favicon.svg": "image/svg+xml",
                    "/favicon.ico": "image/x-icon",
                    "/apple-touch-icon.png": "image/png",
                    "/icon-192.png": "image/png",
                    "/icon-512.png": "image/png",
                    "/icon-512-transparent.png": "image/png",
                    "/site.webmanifest": "application/manifest+json",
                }
                for route, expected_mime in expected_root_files.items():
                    resp = client.get(route)
                    self.assertEqual(resp.status_code, 200, route)
                    self.assertTrue(resp.headers["content-type"].startswith(expected_mime), (route, resp.headers))

                self.assertEqual(client.get("/secret.txt").status_code, 404)

    def test_api_and_model_defaults_match_shared_worker_contracts(self) -> None:
        from app.main import BuildCustomReelRequest, CreateJobRequest, StartJobRequest
        from worker.contracts import (
            DEFAULT_DETAIL_BACKEND,
            DEFAULT_HIGHLIGHT_BUDGET_S,
            DEFAULT_MAX_CANDIDATE_CLIPS,
            DEFAULT_MAX_HIGHLIGHTS,
            DEFAULT_SPORT,
            MAX_CANDIDATE_CLIPS,
            WORKER_DETAIL_BACKENDS,
        )

        req = CreateJobRequest()
        self.assertEqual(req.sport, DEFAULT_SPORT)
        self.assertEqual(req.detail_backend, DEFAULT_DETAIL_BACKEND)
        for backend in WORKER_DETAIL_BACKENDS:
            self.assertEqual(CreateJobRequest(detail_backend=backend).detail_backend, backend)

        start_req = StartJobRequest(court=VALID_COURT)
        self.assertEqual(start_req.max_highlights, DEFAULT_MAX_HIGHLIGHTS)
        self.assertEqual(start_req.highlight_budget, DEFAULT_HIGHLIGHT_BUDGET_S)
        self.assertEqual(start_req.max_candidate_clips, DEFAULT_MAX_CANDIDATE_CLIPS)
        self.assertEqual(BuildCustomReelRequest(candidate_ids=["c001"]).candidate_ids, ["c001"])
        with self.assertRaises(Exception):
            BuildCustomReelRequest(candidate_ids=["x" * 100])
        self.assertEqual(MAX_CANDIDATE_CLIPS, 120)

        rec = JobRecord(
            id="job-contract-1",
            requester_email="owner@example.com",
            title="Match",
            source_type="upload",
            video_name="game.mp4",
        )
        self.assertEqual(rec.sport, DEFAULT_SPORT)
        self.assertEqual(rec.detail_backend, DEFAULT_DETAIL_BACKEND)

    def test_local_custom_reel_endpoint_stitches_user_selected_candidates_and_rejects_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "yolo11s-pose.pt").write_bytes(b"pose")

            settings = Settings.from_env({
                "AUTH_MODE": "local",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "WORKER_DEFAULT_TARGET": "local",
                "LOCAL_DATA_DIR": str(data_dir),
                "HIGHLIGHT_MODELS_DIR": str(models_dir),
                "LOCAL_WORKER_DEVICE": "mps",
                "OWNER_EMAIL": "owner@example.com",
            })
            repo = InMemoryJobRepository()

            def fake_worker_cli(cmd: list[str]) -> None:
                out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                stem = Path(cmd[3]).stem
                if cmd[2] == "worker.highlight.detect":
                    (out_dir / f"{stem}_poses.npz").write_bytes(b"npz")
                    (out_dir / f"{stem}_highlights.json").write_text("{}", encoding="utf-8")
                elif cmd[2] == "worker.highlight.plays":
                    clips_dir = out_dir / "clips"
                    clips_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"{stem}_plays.mp4").write_bytes(b"recommended-reel")
                    for idx, name in enumerate((f"{stem}_clip01.mp4", f"{stem}_clip02.mp4", f"{stem}_clip03.mp4"), 1):
                        (clips_dir / name).write_bytes(f"clip-{idx}".encode("utf-8"))
                    (out_dir / "review.html").write_text("<html>review</html>", encoding="utf-8")
                    cands = [
                        {"id": "c01", "rank": 2, "recommended": False, "clip": f"clips/{stem}_clip01.mp4", "play_start_s": 10.0, "play_end_s": 18.0, "start_s": 9.35, "end_s": 18.75, "ranking_score": 0.95, "unit_type": "motion_candidate", "boundary_status": "estimated", "features": {}},
                        {"id": "c02", "rank": 1, "recommended": True, "clip": f"clips/{stem}_clip02.mp4", "play_start_s": 30.0, "play_end_s": 42.0, "start_s": 29.35, "end_s": 42.75, "ranking_score": 1.21, "unit_type": "motion_candidate", "boundary_status": "estimated", "features": {}},
                        {"id": "c03", "rank": 3, "recommended": False, "clip": f"clips/{stem}_clip03.mp4", "play_start_s": 60.0, "play_end_s": 68.0, "start_s": 59.35, "end_s": 68.75, "ranking_score": 0.88, "unit_type": "motion_candidate", "boundary_status": "estimated", "features": {}},
                    ]
                    (out_dir / f"{stem}_plays.json").write_text(
                        json.dumps({
                            "reel": f"{stem}_plays.mp4",
                            "candidate_clips": cands,
                            "selected_units": [cands[1]],
                        }),
                        encoding="utf-8",
                    )

            def fake_preview(_src, out_jpg: Path) -> Path:
                out_jpg.parent.mkdir(parents=True, exist_ok=True)
                out_jpg.write_bytes(b"\xff\xd8\xff\xe0JPG")
                return out_jpg

            def fake_reel_builder(paths: list[Path], out_mp4: Path) -> Path:
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                out_mp4.write_bytes(b"|".join(p.read_bytes() for p in paths))
                return out_mp4

            router = build_worker_router(settings, repo, local_command_runner=fake_worker_cli)
            app = create_app(
                settings=settings,
                repo=repo,
                router=router,
                preview_extractor=fake_preview,
                reel_builder=fake_reel_builder,
                run_local_in_background=False,
            )

            with TestClient(app) as client:
                job_id = client.post(
                    "/api/jobs",
                    json={"title": "Pool Match", "source_type": "upload", "video_name": "match.mp4", "detail_backend": "none"},
                ).json()["job"]["id"]
                client.put(f"/api/jobs/{job_id}/upload", content=b"mp4")
                client.post(f"/api/jobs/{job_id}/uploaded")
                started = client.post(f"/api/jobs/{job_id}/start", json={"court": VALID_COURT})
                self.assertEqual(started.status_code, 200)
                job_json = started.json()["job"]
                self.assertEqual(job_json["status"], "DONE")
                self.assertEqual(len(job_json["result"]["candidates"]), 3)
                self.assertEqual(len(job_json["result"]["clip_urls"]), 1)

                # Build custom reel in chronological order (c03, c01 -> stitched as c01|c03)
                res = client.post(
                    f"/api/jobs/{job_id}/reel",
                    json={"candidate_ids": ["c03", "c01"], "order": "chronological"},
                )
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["candidate_ids"], ["c01", "c03"])
                self.assertEqual(body["clip_count"], 2)
                self.assertEqual(len(body["job"]["result"]["custom_reels"]), 1)
                dl = client.get(body["reel_url"].replace("http://127.0.0.1:8000", ""))
                self.assertEqual(dl.status_code, 200)
                self.assertEqual(dl.content, b"clip-1|clip-3")

                # Preserve explicit user selection order when order='selection'
                res_sel = client.post(
                    f"/api/jobs/{job_id}/reel",
                    json={"candidate_ids": ["c03", "c01"], "order": "selection"},
                )
                self.assertEqual(res_sel.status_code, 200)
                self.assertEqual(res_sel.json()["candidate_ids"], ["c03", "c01"])
                dl_sel = client.get(res_sel.json()["reel_url"].replace("http://127.0.0.1:8000", ""))
                self.assertEqual(dl_sel.content, b"clip-3|clip-1")

                # Reject unknown or duplicate candidate IDs
                bad_id = client.post(f"/api/jobs/{job_id}/reel", json={"candidate_ids": ["c99"]})
                self.assertEqual(bad_id.status_code, 422)
                dup_id = client.post(f"/api/jobs/{job_id}/reel", json={"candidate_ids": ["c01", "c01"]})
                self.assertEqual(dup_id.status_code, 422)

                # Non-DONE job returns 409
                draft_id = client.post(
                    "/api/jobs",
                    json={"title": "Draft", "source_type": "upload", "video_name": "d.mp4", "detail_backend": "none"},
                ).json()["job"]["id"]
                not_done = client.post(f"/api/jobs/{draft_id}/reel", json={"candidate_ids": ["c01"]})
                self.assertEqual(not_done.status_code, 409)

    def test_concat_clips_to_reel_safety_cleanup_and_custom_reel_concurrency(self) -> None:
        from app.preview import FfmpegUnavailableError, concat_clips_to_reel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip_q = root / "clip'quote.mp4"
            clip_q.write_bytes(b"mp4-a")
            out_mp4 = root / "plays" / "custom_reel.mp4"
            seen_listings: list[str] = []

            def fake_ffmpeg(cmd: list[str]) -> None:
                list_path = Path(cmd[cmd.index("-i") + 1])
                seen_listings.append(list_path.read_text(encoding="utf-8"))
                # Listing file must NOT reside inside web-served out_mp4.parent
                self.assertNotEqual(list_path.parent.resolve(), out_mp4.parent.resolve())
                Path(cmd[-1]).write_bytes(b"stitched-mp4")

            concat_clips_to_reel([clip_q], out_mp4, ffmpeg_bin="/usr/bin/ffmpeg", command_runner=fake_ffmpeg)
            self.assertEqual(out_mp4.read_bytes(), b"stitched-mp4")
            self.assertIn("'\\''quote.mp4", seen_listings[0])
            # Zero leftover temp files in out_mp4.parent
            self.assertEqual([p.name for p in out_mp4.parent.iterdir()], ["custom_reel.mp4"])

            # Control char / newline in path must be rejected before invoking ffmpeg -safe 0.
            bad_clip = root / "bad\nfile.mp4"
            bad_clip.write_bytes(b"x")
            with self.assertRaises(ValueError):
                concat_clips_to_reel([bad_clip], out_mp4, ffmpeg_bin="/usr/bin/ffmpeg", command_runner=fake_ffmpeg)

            # Missing ffmpeg raises FfmpegUnavailableError (not FileNotFoundError).
            with patch("app.preview.shutil.which", return_value=None):
                with self.assertRaises(FfmpegUnavailableError):
                    concat_clips_to_reel([clip_q], out_mp4, ffmpeg_bin=None, command_runner=fake_ffmpeg)

        # Repository atomic upsert_custom_reel preserves concurrent entries and deduplicates by id.
        repo = InMemoryJobRepository()
        rec = repo.create_job(JobRecord(
            id="job-race",
            requester_email="owner@example.com",
            title="Race",
            source_type="upload",
            video_name="m.mp4",
            status=JobStatus.DONE,
            publish_result={"mode": "local", "custom_reels": []},
        ))
        repo.upsert_custom_reel(rec.id, {"id": "aaa", "reel_url": "/a.mp4"})
        updated = repo.upsert_custom_reel(rec.id, {"id": "bbb", "reel_url": "/b.mp4"})
        self.assertEqual([r["id"] for r in updated.publish_result["custom_reels"]], ["bbb", "aaa"])

        # Postgres upsert_custom_reel locks the row with FOR UPDATE inside a single transaction.
        executed_sql: list[str] = []

        class FakeCursor:
            def __init__(self) -> None:
                self._step = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                executed_sql.append(str(sql))

            def fetchone(self):
                self._step += 1
                if self._step == 1:
                    return ({"mode": "local", "custom_reels": [{"id": "old"}]},)
                return (
                    "job-pg", "owner@example.com", "Match", "upload", None, "m.mp4", "badminton", "sam3",
                    "auto", None, None, None, "DONE", None, None, None, None, None, None, [], None,
                    {"mode": "local", "custom_reels": [{"id": "new"}, {"id": "old"}]}, None,
                    datetime.now(timezone.utc), datetime.now(timezone.utc),
                )

        class FakeConn:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def cursor(self):
                return FakeCursor()

            def commit(self):
                return None

        class FakePool:
            def connection(self):
                return FakeConn()

        pg_repo = PostgresJobRepository("postgresql://unused", pool=FakePool())
        pg_updated = pg_repo.upsert_custom_reel("job-pg", {"id": "new"})
        self.assertTrue(any("FOR UPDATE" in s for s in executed_sql))
        self.assertEqual([r["id"] for r in pg_updated.publish_result["custom_reels"]], ["new", "old"])

    def test_custom_reel_endpoint_enforces_acl_and_maps_missing_ffmpeg_to_503(self) -> None:
        from app.preview import FfmpegUnavailableError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings.from_env({
                "AUTH_MODE": "google",
                "SESSION_SECRET": "test-secret-0123456789",
                "ALLOWED_EMAILS": "owner@example.com,friend@example.com",
                "OWNER_EMAIL": "owner@example.com",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "LOCAL_DATA_DIR": str(root / "data"),
            })
            repo = InMemoryJobRepository()
            job = repo.create_job(JobRecord(
                id="job-acl",
                requester_email="owner@example.com",
                title="ACL Match",
                source_type="upload",
                video_name="m.mp4",
                status=JobStatus.DONE,
                publish_result={
                    "mode": "local",
                    "candidates": [{"id": "c001", "path": "plays/clips/clip001.mp4", "play_start_s": 1.0, "duration_s": 5.0}],
                    "custom_reels": [],
                },
            ))
            clip_path = root / "data" / "published" / job.id / "plays" / "clips" / "clip001.mp4"
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            clip_path.write_bytes(b"mp4")

            def missing_ffmpeg_builder(_paths: list[Path], _out: Path) -> Path:
                raise FfmpegUnavailableError("ffmpeg not found on PATH: /secret/server/path")

            app = create_app(settings=settings, repo=repo, reel_builder=missing_ffmpeg_builder)
            friend_cookie = create_session_token(email="friend@example.com", name="Friend", secret=settings.session_secret, ttl_s=3600)
            owner_cookie = create_session_token(email="owner@example.com", name="Owner", secret=settings.session_secret, ttl_s=3600)

            with TestClient(app) as client:
                client.cookies.set("hl_session", friend_cookie)
                denied = client.post(f"/api/jobs/{job.id}/reel", json={"candidate_ids": ["c001"]})
                self.assertEqual(denied.status_code, 403)

                client.cookies.set("hl_session", owner_cookie)
                unavail = client.post(f"/api/jobs/{job.id}/reel", json={"candidate_ids": ["c001"]})
                self.assertEqual(unavail.status_code, 503)
                self.assertNotIn("/secret/server/path", unavail.text)

    def test_local_storage_mode_exposes_local_target_resolves_auto_and_forwards_worker_python(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "yolo11s-pose.pt").write_bytes(b"pose")
            custom_py = str(root / "venv" / "bin" / "python")

            settings = Settings.from_env({
                "AUTH_MODE": "local",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "WORKER_DEFAULT_TARGET": "auto",
                "LOCAL_DATA_DIR": str(root / "data"),
                "HIGHLIGHT_MODELS_DIR": str(models_dir),
                "LOCAL_WORKER_DEVICE": "mps",
                "LOCAL_WORKER_PYTHON": custom_py,
                "OWNER_EMAIL": "owner@example.com",
            })
            self.assertEqual(settings.local_worker_python, custom_py)
            repo = InMemoryJobRepository()
            seen_exes: list[str] = []

            def fake_worker_cli(cmd: list[str]) -> None:
                seen_exes.append(cmd[0])
                out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                stem = Path(cmd[3]).stem
                if cmd[2] == "worker.highlight.detect":
                    (out_dir / f"{stem}_poses.npz").write_bytes(b"npz")
                    (out_dir / f"{stem}_highlights.json").write_text("{}", encoding="utf-8")
                elif cmd[2] == "worker.highlight.plays":
                    (out_dir / "review.html").write_text("<html>ok</html>", encoding="utf-8")
                    (out_dir / f"{stem}_plays.json").write_text(
                        json.dumps({"reel": None, "selected_units": []}),
                        encoding="utf-8",
                    )

            router = build_worker_router(settings, repo, local_command_runner=fake_worker_cli)
            app = create_app(
                settings=settings,
                repo=repo,
                router=router,
                run_local_in_background=False,
            )

            with TestClient(app) as client:
                me = client.get("/api/me").json()
                self.assertEqual(me["available_targets"], ["local"])
                self.assertEqual(me["default_target"], "local")

                workers = client.get("/api/workers").json()
                self.assertEqual(workers["configured_targets"], ["local"])
                self.assertEqual(workers["default_target"], "local")

                # Upload + start with target="auto" resolves cleanly to local and invokes LOCAL_WORKER_PYTHON.
                created = client.post(
                    "/api/jobs",
                    json={"title": "Auto Local", "source_type": "upload", "video_name": "m.mp4", "detail_backend": "none", "target": "auto"},
                ).json()
                job_id = created["job"]["id"]
                self.assertEqual(client.put(f"/api/jobs/{job_id}/upload", content=b"mp4").status_code, 200)
                started = client.post(f"/api/jobs/{job_id}/start", json={"court": VALID_COURT, "target": "auto"})
                self.assertEqual(started.status_code, 200)
                self.assertEqual(started.json()["job"]["status"], "DONE")
                self.assertEqual(started.json()["job"]["assigned_target"], "local")
                self.assertEqual(seen_exes, [custom_py, custom_py])

                # Explicit remote target under STORAGE_MODE=local still fails explicitly with 400.
                created2 = client.post(
                    "/api/jobs",
                    json={"title": "Remote Reject", "source_type": "upload", "video_name": "m2.mp4", "detail_backend": "none"},
                ).json()
                job2_id = created2["job"]["id"]
                self.assertEqual(client.put(f"/api/jobs/{job2_id}/upload", content=b"mp4").status_code, 200)
                rejected = client.post(f"/api/jobs/{job2_id}/start", json={"court": VALID_COURT, "target": "gcp"})
                self.assertEqual(rejected.status_code, 400)

    def test_gcp_multiregion_config_status_client_and_async_spot_reconciler(self) -> None:
        from datetime import timedelta
        from app.runner import GcpBatchHttpClient, GcpJobReconciler, GcpJobStatus

        # 1) Settings defaults to Seoul -> Tokyo -> Osaka -> Taiwan and L4 -> T4 profiles.
        cfg_default = Settings.from_env({
            "GCP_PROJECT_ID": "proj-1",
            "GCP_BATCH_IMAGE_URI": "asia-northeast3-docker.pkg.dev/proj-1/hl/worker:v1",
            "GCP_WORKER_SA_EMAIL": "worker@proj-1.iam.gserviceaccount.com",
        })
        self.assertEqual(
            cfg_default.gcp_regions,
            ("asia-northeast3", "asia-northeast1", "asia-northeast2", "asia-east1"),
        )
        self.assertEqual(
            cfg_default.gcp_gpu_profiles,
            (("g2-standard-4", "nvidia-l4", 1), ("n1-standard-4", "nvidia-tesla-t4", 1)),
        )
        # Explicit single-region GCP_REGIONS override is respected verbatim.
        cfg_custom = Settings.from_env({
            "GCP_REGIONS": "asia-northeast1,asia-east1",
            "GCP_GPU_PROFILES": "g2-standard-4:nvidia-l4",
            "GCP_SPOT_QUEUE_TIMEOUT_S": "120",
        })
        self.assertEqual(cfg_custom.gcp_regions, ("asia-northeast1", "asia-east1"))
        self.assertEqual(cfg_custom.gcp_gpu_profiles, (("g2-standard-4", "nvidia-l4", 1),))
        self.assertEqual(cfg_custom.gcp_spot_queue_timeout_s, 120.0)

        # 2) GcpBatchHttpClient parses statusEvents spot exhaustion and supports idempotent delete_job.
        deleted_urls: list[str] = []

        def gcp_handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if request.method == "GET":
                return httpx.Response(200, json={
                    "status": {
                        "state": "QUEUED",
                        "statusEvents": [
                            {"description": "ZONE_RESOURCE_POOL_EXHAUSTED in asia-northeast3-a"}
                        ],
                    }
                })
            if request.method == "DELETE":
                deleted_urls.append(url)
                return httpx.Response(404, json={"error": {"message": "not found"}})
            if request.method == "POST":
                return httpx.Response(400, text="Accelerator nvidia-tesla-t4 does not exist in zone asia-northeast2-a")
            raise AssertionError(f"Unexpected GCP HTTP call: {request.method} {url}")

        http_client = GcpBatchHttpClient(cfg_default, http_client=httpx.Client(transport=httpx.MockTransport(gcp_handler)))
        with patch.object(http_client, "_access_token", return_value="tok"):
            st = http_client.get_job_status("projects/proj-1/locations/asia-northeast3/jobs/hl-j1")
            self.assertEqual(st.state, "QUEUED")
            self.assertTrue(st.spot_unavailable)
            http_client.delete_job("projects/proj-1/locations/asia-northeast3/jobs/hl-j1")
            self.assertEqual(len(deleted_urls), 1)
            with self.assertRaises(TargetUnavailableError):
                http_client.submit_job("https://batch.googleapis.com/v1/projects/proj-1/locations/asia-northeast2/jobs", "hl-j1", {})

        # 3) GcpJobReconciler:
        #    (a) Seoul L4 stuck/exhausted -> cancels Seoul job, fails over to Tokyo L4;
        #    (b) Tokyo L4 SUCCEEDED -> triggers finalize_job_result automatically;
        #    (c) All GCP candidates exhausted on auto -> fails over to Tencent Spot;
        #    (d) Non-spot FAILED -> marks FAILED without failing over and cleans temp objects.
        class FakeGcpClient:
            def __init__(self) -> None:
                self.status_by_ref: dict[str, GcpJobStatus] = {}
                self.submitted: list[tuple[str, str]] = []
                self.deleted: list[str] = []

            def submit_job(self, endpoint_url: str, gcp_job_id: str, _payload: dict) -> str:
                self.submitted.append((endpoint_url, gcp_job_id))
                return f"{endpoint_url}/{gcp_job_id}"

            def get_job_status(self, remote_job_name: str) -> GcpJobStatus:
                return self.status_by_ref[remote_job_name]

            def delete_job(self, remote_job_name: str) -> None:
                self.deleted.append(remote_job_name)

        class FakeCloudStorage:
            mode = "oci"

            def __init__(self) -> None:
                self.cleaned: list[tuple[str | None, str | None]] = []

            def prepare_worker_io(self, *, job_id: str, input_key: str | None, video_name: str, remote_worker: bool) -> WorkerIoBinding:
                return WorkerIoBinding(
                    input_par_url=f"https://objectstorage.ap-seoul-1.oraclecloud.com/p/IN/n/ns/b/b/o/{input_key}" if input_key else None,
                    result_par_url=f"https://objectstorage.ap-seoul-1.oraclecloud.com/p/OUT/n/ns/b/b/o/results/{job_id}/result.tar",
                    result_key=f"results/{job_id}/result.tar",
                )

            def cleanup_job_temp(self, *, input_key: str | None, result_key: str | None) -> None:
                self.cleaned.append((input_key, result_key))

        class FakeTencentClient:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def run_instances(self, region: str, _payload: dict) -> str:
                self.calls.append(region)
                return f"{region}:ins-tc-fallback"

        fake_gcp = FakeGcpClient()
        fake_tc = FakeTencentClient()
        fake_storage = FakeCloudStorage()
        repo = InMemoryJobRepository()
        settings = Settings.from_env({
            "GCP_PROJECT_ID": "proj-1",
            "GCP_REGIONS": "asia-northeast3,asia-northeast1",
            "GCP_GPU_PROFILES": "g2-standard-4:nvidia-l4",
            "GCP_BATCH_IMAGE_URI": "asia-northeast3-docker.pkg.dev/proj-1/hl/worker:v1",
            "GCP_WORKER_SA_EMAIL": "worker@proj-1.iam.gserviceaccount.com",
            "GCP_SPOT_QUEUE_TIMEOUT_S": "120",
            "TENCENT_IMAGE_ID": "img-1",
            "TENCENT_CONTAINER_IMAGE": "ccr/worker:v1",
            "TENCENT_VPC_ID": "vpc-1",
            "TENCENT_SUBNET_ID": "sub-1",
        })
        router = build_worker_router(settings, repo, gcp_client=fake_gcp, tencent_client=fake_tc)
        finalized: list[str] = []

        def fake_finalize(job_id: str) -> JobRecord:
            finalized.append(job_id)
            return repo.update_job(job_id, status=JobStatus.DONE, publish_result={"mode": "gdrive"})

        now = [datetime(2026, 12, 7, 1, 0, 0, tzinfo=timezone.utc)]
        reconciler = GcpJobReconciler(
            settings=settings,
            repo=repo,
            storage=fake_storage,
            router=router,
            gcp_client=fake_gcp,
            finalize_job_result=fake_finalize,
            clock=lambda: now[0],
        )

        # (a) Job queued in Seoul L4 -> Spot exhausted -> cancels Seoul and fails over to Tokyo L4.
        seoul_ref = "https://batch.googleapis.com/v1/projects/proj-1/locations/asia-northeast3/jobs/hl-j-failover"
        job1 = repo.create_job(JobRecord(
            id="j-failover",
            requester_email="owner@example.com",
            title="Failover Match",
            source_type="youtube",
            source_youtube_url="https://www.youtube.com/watch?v=0dj21Djz180",
            video_name="0dj21Djz180.mp4",
            requested_target="auto",
            assigned_target="gcp",
            remote_job_ref=seoul_ref,
            status=JobStatus.RUNNING,
            court_json=VALID_COURT,
            storage_result_key="results/j-failover/result.tar",
            dispatch_attempts=[["gcp:asia-northeast3:nvidia-l4", "submitted"]],
            updated_at=now[0] - timedelta(seconds=30),
        ))
        fake_gcp.status_by_ref[seoul_ref] = GcpJobStatus(
            state="QUEUED",
            description="ZONE_RESOURCE_POOL_EXHAUSTED",
            spot_unavailable=True,
        )
        res1 = reconciler.reconcile_job(job1.id)
        self.assertIsNotNone(res1)
        assert res1 is not None
        self.assertEqual(fake_gcp.deleted, [seoul_ref])
        self.assertEqual(res1.assigned_target, "gcp")
        self.assertIn("/locations/asia-northeast1/jobs/hl-j-failover-a1", res1.remote_job_ref or "")

        # (b) Tokyo L4 succeeds -> finalize_job_result triggered automatically.
        tokyo_ref = res1.remote_job_ref
        assert tokyo_ref is not None
        fake_gcp.status_by_ref[tokyo_ref] = GcpJobStatus(state="SUCCEEDED")
        res1_done = reconciler.reconcile_job(job1.id)
        assert res1_done is not None
        self.assertEqual(res1_done.status, JobStatus.DONE)
        self.assertEqual(finalized, [job1.id])

        # (c) Job already on final GCP candidate (index 1 = Tokyo L4) times out in QUEUED -> falls back to Tencent Spot.
        tokyo_ref2 = "https://batch.googleapis.com/v1/projects/proj-1/locations/asia-northeast1/jobs/hl-j-tc-a1"
        job2 = repo.create_job(JobRecord(
            id="j-tc",
            requester_email="owner@example.com",
            title="Tencent Fallback",
            source_type="youtube",
            source_youtube_url="https://www.youtube.com/watch?v=0dj21Djz180",
            video_name="0dj21Djz180.mp4",
            requested_target="auto",
            assigned_target="gcp",
            remote_job_ref=tokyo_ref2,
            status=JobStatus.RUNNING,
            court_json=VALID_COURT,
            storage_result_key="results/j-tc/result.tar",
            dispatch_attempts=[
                ["gcp:asia-northeast3:nvidia-l4", "unavailable:exhausted"],
                ["gcp:asia-northeast1:nvidia-l4", "submitted"],
            ],
            updated_at=now[0] - timedelta(seconds=200),
        ))
        fake_gcp.status_by_ref[tokyo_ref2] = GcpJobStatus(state="QUEUED", description="waiting", spot_unavailable=False)
        res2 = reconciler.reconcile_job(job2.id)
        assert res2 is not None
        self.assertEqual(res2.assigned_target, "tencent")
        self.assertEqual(res2.remote_job_ref, "ap-seoul:ins-tc-fallback")
        self.assertEqual(fake_tc.calls, ["ap-seoul"])

        # (d) Non-spot failure -> marks FAILED directly and cleans up temp objects.
        bad_ref = "https://batch.googleapis.com/v1/projects/proj-1/locations/asia-northeast3/jobs/hl-j-err"
        job3 = repo.create_job(JobRecord(
            id="j-err",
            requester_email="owner@example.com",
            title="Bad Video",
            source_type="upload",
            video_name="bad.mp4",
            requested_target="gcp",
            assigned_target="gcp",
            remote_job_ref=bad_ref,
            status=JobStatus.RUNNING,
            court_json=VALID_COURT,
            storage_input_key="inputs/j-err/bad.mp4",
            storage_result_key="results/j-err/result.tar",
            dispatch_attempts=[["gcp:asia-northeast3:nvidia-l4", "submitted"]],
            updated_at=now[0],
        ))
        fake_gcp.status_by_ref[bad_ref] = GcpJobStatus(
            state="FAILED",
            description="Container exited with code 1 on https://objectstorage.ap-seoul-1.oraclecloud.com/p/SECRET/n/ns/b/b/o/in.mp4",
            spot_unavailable=False,
        )
        res3 = reconciler.reconcile_job(job3.id)
        assert res3 is not None
        self.assertEqual(res3.status, JobStatus.FAILED)
        self.assertNotIn("SECRET", res3.error_message or "")
        self.assertIn(("inputs/j-err/bad.mp4", "results/j-err/result.tar"), fake_storage.cleaned)

        # (e) Duplicate accelerator labels in attempts still advance candidate index cleanly,
        #     and reconcile_all() isolates per-job errors so one failing poll does not starve others.
        self.assertEqual(
            reconciler._count_tried_gcp_candidates([
                ["gcp:asia-northeast3:nvidia-l4", "unavailable:stockout"],
                ["gcp:asia-northeast3:nvidia-l4", "submitted"],
            ]),
            2,
        )
        broken_ref = "https://batch.googleapis.com/v1/projects/proj-1/locations/asia-northeast3/jobs/hl-j-broken"
        healthy_ref = "https://batch.googleapis.com/v1/projects/proj-1/locations/asia-northeast1/jobs/hl-j-healthy"
        repo.create_job(JobRecord(
            id="j-broken",
            requester_email="owner@example.com",
            title="Broken Poll",
            source_type="youtube",
            source_youtube_url="https://www.youtube.com/watch?v=0dj21Djz180",
            video_name="0dj21Djz180.mp4",
            requested_target="gcp",
            assigned_target="gcp",
            remote_job_ref=broken_ref,
            status=JobStatus.RUNNING,
            court_json=VALID_COURT,
            storage_result_key="results/j-broken/result.tar",
            dispatch_attempts=[["gcp:asia-northeast3:nvidia-l4", "submitted"]],
            updated_at=now[0],
        ))
        repo.create_job(JobRecord(
            id="j-healthy",
            requester_email="owner@example.com",
            title="Healthy Poll",
            source_type="youtube",
            source_youtube_url="https://www.youtube.com/watch?v=0dj21Djz180",
            video_name="0dj21Djz180.mp4",
            requested_target="gcp",
            assigned_target="gcp",
            remote_job_ref=healthy_ref,
            status=JobStatus.RUNNING,
            court_json=VALID_COURT,
            storage_result_key="results/j-healthy/result.tar",
            dispatch_attempts=[["gcp:asia-northeast1:nvidia-l4", "submitted"]],
            updated_at=now[0],
        ))
        # broken_ref is absent from status_by_ref -> raises KeyError; healthy_ref must still finalize.
        fake_gcp.status_by_ref[healthy_ref] = GcpJobStatus(state="SUCCEEDED")
        handled = reconciler.reconcile_all()
        self.assertEqual(handled, 1)
        self.assertIn("j-healthy", finalized)

    def test_decoupled_pending_queue_policies_concurrency_grace_backoff_and_isolation(self) -> None:
        from datetime import timedelta
        from app.dispatcher import build_control_loop
        from app.runner import CloudControlLoop, CloudJobDispatcher, GcpJobReconciler, GcpJobStatus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = [datetime(2026, 12, 20, 4, 0, 0, tzinfo=timezone.utc)]
            repo = InMemoryJobRepository(clock=lambda: now[0])
            storage = _FakeCloudParStorage(root / "previews")
            publisher = LocalFolderPublisher(data_dir=root / "data", public_base_url="http://127.0.0.1:8000")

            # Web API holds ZERO GCP/Tencent credentials when ENABLE_IN_PROCESS_DISPATCHER=false
            # and exposes targets purely via ENABLED_TARGETS.
            web_settings = Settings.from_env({
                "AUTH_MODE": "google",
                "STORAGE_MODE": "oci",
                "PUBLISHER_MODE": "local",
                "WORKER_DEFAULT_TARGET": "auto",
                "ENABLED_TARGETS": "windows,gcp",
                "ENABLE_IN_PROCESS_DISPATCHER": "false",
                "OWNER_EMAIL": "owner@example.com",
                "ALLOWED_EMAILS": "owner@example.com",
                "SESSION_SECRET": "decoupled-secret",
                "WORKER_TOKEN": "win-tok-123",
                "MAX_CONCURRENT_JOBS": "2",
                "MAX_CLOUD_CONCURRENT_JOBS": "1",
                "MAX_QUEUED_JOBS": "10",
                "MAX_DAILY_JOBS": "20",
            })
            web_app = create_app(
                settings=web_settings,
                repo=repo,
                storage=storage,
                publisher=publisher,
                enable_cloud_watcher=False,
                run_local_in_background=False,
            )
            self.assertIsNone(web_app.state.cloud_dispatcher)

            # Separate dispatcher process config with GCP Spot credentials & MAX_CLOUD_CONCURRENT_JOBS=1.
            disp_settings = Settings.from_env({
                "STORAGE_MODE": "oci",
                "PUBLISHER_MODE": "local",
                "LOCAL_DATA_DIR": str(root / "data"),
                "GCP_PROJECT_ID": "proj-spot",
                "GCP_REGIONS": "asia-northeast3",
                "GCP_GPU_PROFILES": "g2-standard-4:nvidia-l4",
                "GCP_BATCH_IMAGE_URI": "icn.ocir.io/ns/highlight/worker:v1",
                "GCP_WORKER_SA_EMAIL": "worker@proj-spot.iam.gserviceaccount.com",
                "MAX_CONCURRENT_JOBS": "2",
                "MAX_CLOUD_CONCURRENT_JOBS": "1",
                "AUTO_CLOUD_GRACE_S": "30",
                "CLOUD_RETRY_BACKOFF_S": "60",
                "WINDOWS_HEARTBEAT_TTL_S": "90",
            })

            class FakeGcp:
                def __init__(self) -> None:
                    self.fail_unavailable = False
                    self.submitted: list[tuple[str, str, dict]] = []
                    self.status_by_ref: dict[str, GcpJobStatus] = {}

                def submit_job(self, endpoint_url: str, gcp_job_id: str, payload: dict) -> str:
                    if self.fail_unavailable:
                        raise TargetUnavailableError("ZONE_RESOURCE_POOL_EXHAUSTED")
                    ref = f"{endpoint_url}/{gcp_job_id}"
                    self.submitted.append((endpoint_url, gcp_job_id, payload))
                    self.status_by_ref[ref] = GcpJobStatus(state="RUNNING")
                    return ref

                def get_job_status(self, remote_job_name: str) -> GcpJobStatus:
                    return self.status_by_ref[remote_job_name]

                def delete_job(self, remote_job_name: str) -> None:
                    return None

            fake_gcp = FakeGcp()
            disp_router = build_worker_router(disp_settings, repo, gcp_client=fake_gcp)
            dispatcher = CloudJobDispatcher(
                settings=disp_settings,
                repo=repo,
                storage=storage,
                router=disp_router,
                clock=lambda: now[0],
            )
            reconciler = GcpJobReconciler(
                settings=disp_settings,
                repo=repo,
                storage=storage,
                router=disp_router,
                gcp_client=fake_gcp,
                finalize_job_result=lambda jid: repo.update_job(jid, status=JobStatus.DONE),
                clock=lambda: now[0],
            )
            control_loop = CloudControlLoop(dispatcher=dispatcher, reconciler=reconciler)

            # Verify standalone app.dispatcher.build_control_loop wires cleanly too.
            standalone_loop = build_control_loop(
                disp_settings,
                repo=repo,
                storage=storage,
                publisher=publisher,
                gcp_client=fake_gcp,
            )
            self.assertIsNotNone(standalone_loop.dispatcher)
            self.assertIsNotNone(standalone_loop.reconciler)

            owner_cookie = create_session_token(email="owner@example.com", name="Owner", secret="decoupled-secret", ttl_s=3600)
            win_headers = {"Authorization": "Bearer win-tok-123"}

            with TestClient(web_app) as client:
                client.cookies.set("hl_session", owner_cookie)
                me = client.get("/api/me").json()
                self.assertEqual(me["available_targets"], ["gcp", "windows"])

                # (a) Zero-cost "windows" job queued while Windows PC is OFFLINE:
                #     Web API accepts it without 503, and CloudJobDispatcher NEVER touches it.
                w_id = client.post(
                    "/api/jobs",
                    json={"title": "Wait For Home PC", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180", "target": "windows"},
                ).json()["job"]["id"]
                w_start = client.post(
                    f"/api/jobs/{w_id}/start",
                    json={"court": VALID_COURT, "target": "windows", "max_highlights": 7, "motion_before": 15.0},
                )
                self.assertEqual(w_start.status_code, 200)
                self.assertEqual(w_start.json()["job"]["status"], "QUEUED")
                self.assertIsNone(w_start.json()["job"]["assigned_target"])
                self.assertEqual(storage.prepare_io_calls, [])

                dispatched, _ = control_loop.run_once()
                self.assertEqual(dispatched, 0)
                self.assertEqual(len(fake_gcp.submitted), 0)
                self.assertEqual(repo.get_job(w_id).status, JobStatus.QUEUED)

                # (b) Queue two "gcp" jobs -> MAX_CLOUD_CONCURRENT_JOBS=1 serializes them safely!
                g1 = client.post(
                    "/api/jobs",
                    json={"title": "Cloud 1", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180", "target": "gcp"},
                ).json()["job"]["id"]
                g2 = client.post(
                    "/api/jobs",
                    json={"title": "Cloud 2", "source_type": "youtube", "youtube_url": "https://youtu.be/lp2hhnV7QXY", "target": "gcp"},
                ).json()["job"]["id"]
                self.assertEqual(client.post(f"/api/jobs/{g1}/start", json={"court": VALID_COURT, "target": "gcp", "max_highlights": 5}).status_code, 200)
                self.assertEqual(client.post(f"/api/jobs/{g2}/start", json={"court": VALID_COURT, "target": "gcp", "max_highlights": 9}).status_code, 200)

                dispatched, reconciled = control_loop.run_once()
                self.assertEqual((dispatched, reconciled), (1, 0))
                self.assertEqual(repo.get_job(g1).status, JobStatus.RUNNING)
                self.assertEqual(repo.get_job(g2).status, JobStatus.QUEUED)
                # Saved start_params propagated to GCP Batch container env.
                g1_env = fake_gcp.submitted[0][2]["taskGroups"][0]["taskSpec"]["runnables"][0]["environment"]["variables"]
                self.assertEqual(g1_env["MAX_HIGHLIGHTS"], "5")

                # When g1 SUCCEEDS on GCP, a single tick reconciles g1 -> DONE and immediately launches g2!
                fake_gcp.status_by_ref[repo.get_job(g1).remote_job_ref] = GcpJobStatus(state="SUCCEEDED")
                dispatched, reconciled = control_loop.run_once()
                self.assertEqual((dispatched, reconciled), (1, 1))
                self.assertEqual(repo.get_job(g1).status, JobStatus.DONE)
                self.assertEqual(repo.get_job(g2).status, JobStatus.RUNNING)
                fake_gcp.status_by_ref[repo.get_job(g2).remote_job_ref] = GcpJobStatus(state="SUCCEEDED")
                control_loop.run_once()
                self.assertEqual(repo.get_job(g2).status, JobStatus.DONE)

                # (c) Windows comes online -> claims its waiting "windows" job with saved start_params!
                claim_w = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "home-rtx"})
                self.assertEqual(claim_w.status_code, 200)
                self.assertEqual(claim_w.json()["job_id"], w_id)
                self.assertEqual(claim_w.json()["env"]["MAX_HIGHLIGHTS"], "7")
                self.assertEqual(claim_w.json()["env"]["MOTION_BEFORE"], "15.0")
                repo.update_job(w_id, status=JobStatus.DONE)

                # (d) "auto" job while Windows is ONLINE respects AUTO_CLOUD_GRACE_S=30 before cloud pickup.
                repo.upsert_heartbeat("home-rtx", target="windows", device="cuda:0", now=now[0])
                a_id = client.post(
                    "/api/jobs",
                    json={"title": "Auto Fast", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180", "target": "auto"},
                ).json()["job"]["id"]
                self.assertEqual(client.post(f"/api/jobs/{a_id}/start", json={"court": VALID_COURT, "target": "auto"}).status_code, 200)

                # At t+10s (< 30s grace): Cloud Dispatcher waits for Windows PC.
                now[0] += timedelta(seconds=10)
                self.assertEqual(dispatcher.dispatch_pending(), 0)
                self.assertEqual(repo.get_job(a_id).status, JobStatus.QUEUED)

                # At t+35s (> 30s grace), simulate transient Spot stockout: job returns to QUEUED with backoff!
                now[0] += timedelta(seconds=25)
                fake_gcp.fail_unavailable = True
                self.assertEqual(dispatcher.dispatch_pending(), 0)
                requeued = repo.get_job(a_id)
                self.assertEqual(requeued.status, JobStatus.QUEUED)
                self.assertIsNone(requeued.assigned_target)
                self.assertTrue(any(a[0] == "cloud_dispatcher" for a in requeued.dispatch_attempts))

                # At t+45s (10s after stockout, < 60s backoff): Cloud backs off even if Spot recovers.
                fake_gcp.fail_unavailable = False
                now[0] += timedelta(seconds=10)
                self.assertEqual(dispatcher.dispatch_pending(), 0)

                # Meanwhile Windows PC ignores cloud backoff and can claim the "auto" job immediately!
                # First test claim rollback safety if PAR creation fails once:
                orig_prepare = storage.prepare_worker_io

                def broken_prepare(**kwargs):
                    raise RuntimeError("transient OCI PAR error")

                storage.prepare_worker_io = broken_prepare  # type: ignore[method-assign]
                failed_claim = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "home-rtx"})
                self.assertEqual(failed_claim.status_code, 500)
                self.assertEqual(repo.get_job(a_id).status, JobStatus.QUEUED)
                self.assertIsNone(repo.get_job(a_id).assigned_target)

                # Restore PAR storage -> Windows claims successfully!
                storage.prepare_worker_io = orig_prepare  # type: ignore[method-assign]
                ok_claim = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "home-rtx"})
                self.assertEqual(ok_claim.status_code, 200)
                self.assertEqual(ok_claim.json()["job_id"], a_id)

                # (e) Explicit "gcp" job hitting transient stockout retries cleanly after CLOUD_RETRY_BACKOFF_S=60.
                g3 = client.post(
                    "/api/jobs",
                    json={"title": "Cloud Retry", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180", "target": "gcp"},
                ).json()["job"]["id"]
                self.assertEqual(client.post(f"/api/jobs/{g3}/start", json={"court": VALID_COURT, "target": "gcp"}).status_code, 200)
                fake_gcp.fail_unavailable = True
                self.assertEqual(dispatcher.dispatch_pending(), 0)
                self.assertEqual(repo.get_job(g3).status, JobStatus.QUEUED)
                fake_gcp.fail_unavailable = False
                now[0] += timedelta(seconds=65)
                self.assertEqual(dispatcher.dispatch_pending(), 1)
                self.assertEqual(repo.get_job(g3).status, JobStatus.RUNNING)
                repo.update_job(g3, status=JobStatus.DONE)

                # (f) Crashed cloud_dispatching lease is hidden from public API and auto-reclaimed after lease TTL.
                g4 = client.post(
                    "/api/jobs",
                    json={"title": "Stale Lease", "source_type": "youtube", "youtube_url": "https://youtu.be/0dj21Djz180", "target": "gcp"},
                ).json()["job"]["id"]
                self.assertEqual(client.post(f"/api/jobs/{g4}/start", json={"court": VALID_COURT, "target": "gcp"}).status_code, 200)
                repo.update_job(
                    g4,
                    status=JobStatus.RUNNING,
                    assigned_target="cloud_dispatching",
                    assigned_worker_id="cloud-dispatcher",
                )
                public_g4 = client.get(f"/api/jobs/{g4}").json()["job"]
                self.assertIsNone(public_g4["assigned_target"])
                # Within 120s lease, dispatcher does not double-dispatch.
                now[0] += timedelta(seconds=60)
                self.assertEqual(dispatcher.dispatch_pending(), 0)
                # After 120s lease expires, dispatcher automatically reclaims and submits to GCP.
                now[0] += timedelta(seconds=70)
                self.assertEqual(dispatcher.dispatch_pending(), 1)
                self.assertEqual(repo.get_job(g4).assigned_target, "gcp")
                self.assertEqual(repo.get_job(g4).status, JobStatus.RUNNING)

    def test_local_mode_signed_par_polling_worker_and_complete_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings.from_env({
                "AUTH_MODE": "local",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "WORKER_DEFAULT_TARGET": "windows",
                "WORKER_TOKEN": "local-poll-secret",
                "LOCAL_DATA_DIR": str(root / "data"),
                "PUBLIC_BASE_URL": "http://127.0.0.1:8000",
                "OWNER_EMAIL": "owner@example.com",
            })
            repo = InMemoryJobRepository()
            app = create_app(settings=settings, repo=repo, run_local_in_background=False)
            win_headers = {"Authorization": "Bearer local-poll-secret"}

            with TestClient(app) as client:
                me = client.get("/api/me").json()
                self.assertEqual(me["available_targets"], ["local", "windows"])
                self.assertEqual(me["default_target"], "windows")

                # 1. Create + upload + queue for local polling worker while worker is offline.
                created = client.post(
                    "/api/jobs",
                    json={"title": "Local Poll Match", "source_type": "upload", "video_name": "match.mp4", "target": "windows"},
                ).json()
                job_id = created["job"]["id"]
                self.assertEqual(client.put(f"/api/jobs/{job_id}/upload", content=b"local-mp4-video-bytes").status_code, 200)
                started = client.post(f"/api/jobs/{job_id}/start", json={"court": VALID_COURT, "target": "windows"})
                self.assertEqual(started.status_code, 200)
                self.assertEqual(started.json()["job"]["status"], "QUEUED")
                self.assertIsNone(started.json()["job"]["assigned_target"])

                # 2. Local polling worker claims job and receives short-lived HMAC-signed local PAR URLs.
                claimed = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "win-local", "device": "cuda:0"})
                self.assertEqual(claimed.status_code, 200)
                env = claimed.json()["env"]
                self.assertEqual(env["ALLOW_HTTP"], "true")
                in_url = env["INPUT_PAR_URL"].replace("http://127.0.0.1:8000", "")
                out_url = env["RESULT_PAR_URL"].replace("http://127.0.0.1:8000", "")

                # 3. Signed GET/PUT enforce signature and action scoping.
                self.assertEqual(client.get(in_url + "bad").status_code, 403)
                # Using read signature on PUT /result must fail with 403.
                read_query = in_url.split("?", 1)[1]
                self.assertEqual(client.put(f"/api/worker/jobs/{job_id}/result?{read_query}", content=b"x").status_code, 403)

                dl = client.get(in_url)
                self.assertEqual(dl.status_code, 200)
                self.assertEqual(dl.content, b"local-mp4-video-bytes")

                # 4. Upload result.tar via signed local PUT URL.
                tar_file = _make_sample_result_tar(root / "local_poll_result.tar", stem="match")
                up_res = client.put(out_url, content=tar_file.read_bytes())
                self.assertEqual(up_res.status_code, 200)

                # 5. Wrong worker cannot complete another worker's job (409).
                wrong = client.post(
                    "/api/worker/complete",
                    headers=win_headers,
                    json={"job_id": job_id, "worker_id": "other-pc", "status": "succeeded"},
                )
                self.assertEqual(wrong.status_code, 409)

                # 6. Owning worker completes -> published DONE, and duplicate complete is idempotent.
                done1 = client.post(
                    "/api/worker/complete",
                    headers=win_headers,
                    json={"job_id": job_id, "worker_id": "win-local", "status": "succeeded"},
                )
                self.assertEqual(done1.status_code, 200)
                self.assertEqual(done1.json()["status"], "DONE")
                done2 = client.post(
                    "/api/worker/complete",
                    headers=win_headers,
                    json={"job_id": job_id, "worker_id": "win-local", "status": "succeeded"},
                )
                self.assertEqual(done2.status_code, 200)
                self.assertEqual(done2.json()["status"], "DONE")

                # 7. Cloud targets (gcp/tencent) are still rejected in STORAGE_MODE=local.
                j2 = client.post("/api/jobs", json={"title": "No GCP", "source_type": "upload", "video_name": "b.mp4"}).json()["job"]["id"]
                self.assertEqual(client.post(f"/api/jobs/{j2}/start", json={"court": VALID_COURT, "target": "gcp"}).status_code, 400)

    def test_youtube_only_windows_polling_with_chunked_result_upload_and_gdrive_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings.from_env({
                "AUTH_MODE": "google",
                "STORAGE_MODE": "local",
                "PUBLISHER_MODE": "local",
                "ALLOW_FILE_UPLOAD": "false",
                "WORKER_DEFAULT_TARGET": "windows",
                "ENABLED_TARGETS": "windows",
                "WORKER_FALLBACK_ORDER": "windows",
                "ENABLE_IN_PROCESS_DISPATCHER": "false",
                "WORKER_TOKEN": "yt-win-secret",
                "LOCAL_RESULT_CHUNK_BYTES": "4096",
                "LOCAL_DATA_DIR": str(root / "data"),
                "PUBLIC_BASE_URL": "https://highlight.example.com",
                "OWNER_EMAIL": "owner@example.com",
                "ALLOWED_EMAILS": "owner@example.com,friend@example.com",
                "SESSION_SECRET": "yt-session-secret",
            })
            repo = InMemoryJobRepository()
            published_calls: list[tuple[str, bytes]] = []

            class _FakePublisher:
                mode = "gdrive"

                def publish(self, job: JobRecord, tar_path: Path, work_dir: Path):
                    published_calls.append((job.id, tar_path.read_bytes()))
                    manifest = safe_extract_tar(tar_path, work_dir / "extracted")
                    return manifest, {
                        "mode": "gdrive",
                        "folder_url": "https://drive.google.com/drive/folders/folder-1",
                        "reel_url": "https://drive.google.com/file/d/reel-1/view",
                        "shared_with": [settings.owner_email, job.requester_email],
                    }

                def build_custom_reel(self, *args, **kwargs):
                    raise NotImplementedError

            app = create_app(
                settings=settings,
                repo=repo,
                publisher=_FakePublisher(),
                run_local_in_background=False,
            )
            cookie = create_session_token(
                email="friend@example.com",
                name="Friend",
                secret="yt-session-secret",
                ttl_s=3600,
            )
            win_headers = {"Authorization": "Bearer yt-win-secret"}

            with TestClient(app) as client:
                client.cookies.set("hl_session", cookie)
                health = client.get("/api/health").json()
                self.assertIs(health["allow_file_upload"], False)
                me = client.get("/api/me").json()
                self.assertIs(me["allow_file_upload"], False)
                self.assertEqual(me["available_targets"], ["windows"])
                self.assertEqual(me["default_target"], "windows")

                # Direct file upload creation is rejected when ALLOW_FILE_UPLOAD=false.
                rejected = client.post(
                    "/api/jobs",
                    json={"title": "No Upload", "source_type": "upload", "video_name": "match.mp4"},
                )
                self.assertEqual(rejected.status_code, 400)

                # When ENABLED_TARGETS=windows excludes "local", target="local" is rejected
                # and target="auto" queues for "windows" even while Windows PC is offline.
                auto_job = client.post(
                    "/api/jobs",
                    json={
                        "title": "Auto Windows Only",
                        "source_type": "youtube",
                        "youtube_url": "https://www.youtube.com/watch?v=0dj21Djz180",
                        "target": "auto",
                    },
                )
                self.assertEqual(auto_job.status_code, 200)
                auto_id = auto_job.json()["job"]["id"]
                self.assertEqual(auto_job.json()["job"]["requested_target"], "windows")
                self.assertEqual(
                    client.post(f"/api/jobs/{auto_id}/start", json={"court": VALID_COURT, "target": "local"}).status_code,
                    400,
                )
                auto_started = client.post(f"/api/jobs/{auto_id}/start", json={"court": VALID_COURT, "target": "auto"})
                self.assertEqual(auto_started.status_code, 200)
                self.assertEqual(auto_started.json()["job"]["status"], "QUEUED")
                self.assertEqual(auto_started.json()["job"]["requested_target"], "windows")
                repo.update_job(auto_id, status=JobStatus.DONE)

                # YouTube job works end-to-end without input storage.
                created = client.post(
                    "/api/jobs",
                    json={
                        "title": "YT Match",
                        "source_type": "youtube",
                        "youtube_url": "https://www.youtube.com/watch?v=0dj21Djz180",
                    },
                )
                self.assertEqual(created.status_code, 200)
                job_id = created.json()["job"]["id"]
                self.assertEqual(created.json()["job"]["status"], "PREVIEW_READY")

                started = client.post(f"/api/jobs/{job_id}/start", json={"court": VALID_COURT})
                self.assertEqual(started.status_code, 200)
                self.assertEqual(started.json()["job"]["status"], "QUEUED")
                self.assertEqual(started.json()["job"]["requested_target"], "windows")

                # Windows worker claims job and receives chunk_bytes hint in RESULT_PAR_URL (with no INPUT_PAR_URL).
                claimed = client.post("/api/worker/claim", headers=win_headers, json={"worker_id": "home-rtx"})
                self.assertEqual(claimed.status_code, 200)
                env = claimed.json()["env"]
                self.assertNotIn("INPUT_PAR_URL", env)
                self.assertEqual(env["YOUTUBE_URL"], "https://www.youtube.com/watch?v=0dj21Djz180")
                self.assertIn("chunk_bytes=4096", env["RESULT_PAR_URL"])
                out_path = env["RESULT_PAR_URL"].replace("https://highlight.example.com", "")

                # Tampering with signature at the end of RESULT_PAR_URL is rejected.
                self.assertEqual(client.put(out_path + "bad", content=b"x").status_code, 403)

                # Out-of-order non-zero initial chunk is rejected with 409.
                tar_file = _make_sample_result_tar(root / "chunked_result.tar", stem="0dj21Djz180")
                tar_bytes = tar_file.read_bytes()
                total = len(tar_bytes)
                self.assertGreater(total, 4096)
                oob = client.put(
                    out_path,
                    headers={"Content-Range": f"bytes 4096-{min(8191, total - 1)}/{total}"},
                    content=tar_bytes[4096:8192],
                )
                self.assertEqual(oob.status_code, 409)

                # Upload in 4096-byte chunks, verifying truncated-chunk rollback, mid-chunk retry,
                # and idempotent final-chunk retry (for lost 200 response over Wi-Fi).
                offset = 0
                chunk_idx = 0
                final_hdrs: dict[str, str] = {}
                final_chunk = b""
                while offset < total:
                    end = min(offset + 4096, total) - 1
                    chunk = tar_bytes[offset : end + 1]
                    hdrs = {"Content-Range": f"bytes {offset}-{end}/{total}"}
                    if chunk_idx == 1 and end + 1 < total:
                        # A truncated chunk must fail with 400 and roll back .part so skipping ahead fails with 409.
                        short_resp = client.put(out_path, headers=hdrs, content=chunk[:100])
                        self.assertEqual(short_resp.status_code, 400)
                        skip_end = min(offset + 50 + 4096, total) - 1
                        skip_resp = client.put(
                            out_path,
                            headers={"Content-Range": f"bytes {offset + 50}-{skip_end}/{total}"},
                            content=tar_bytes[offset + 50 : skip_end + 1],
                        )
                        self.assertEqual(skip_resp.status_code, 409)
                    resp = client.put(out_path, headers=hdrs, content=chunk)
                    expected_status = 200 if end + 1 == total else 202
                    self.assertEqual(resp.status_code, expected_status)
                    if chunk_idx == 1 and end + 1 < total:
                        retry_resp = client.put(out_path, headers=hdrs, content=chunk)
                        self.assertEqual(retry_resp.status_code, 202)
                    if end + 1 == total:
                        final_hdrs = hdrs
                        final_chunk = chunk
                    offset = end + 1
                    chunk_idx += 1

                # Retrying the identical final chunk after completion succeeds idempotently; mismatched bytes fail 409.
                self.assertEqual(client.put(out_path, headers=final_hdrs, content=final_chunk).status_code, 200)
                tampered_final = bytes([final_chunk[0] ^ 0xFF]) + final_chunk[1:]
                self.assertEqual(client.put(out_path, headers=final_hdrs, content=tampered_final).status_code, 409)

                # Complete publishes exact reconstructed tar and removes temp files from local disk.
                done = client.post(
                    "/api/worker/complete",
                    headers=win_headers,
                    json={"job_id": job_id, "worker_id": "home-rtx", "status": "succeeded"},
                )
                self.assertEqual(done.status_code, 200)
                self.assertEqual(done.json()["status"], "DONE")
                self.assertEqual(len(published_calls), 1)
                self.assertEqual(published_calls[0][1], tar_bytes)
                self.assertFalse((root / "data" / "results" / job_id / "result.tar").exists())
                self.assertFalse((root / "data" / "results" / job_id / "result.tar.part").exists())

    def test_candidate_thumbnails_and_annotations_patch_endpoint_and_acl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_path = root / "with_thumbs.tar"
            src = root / "src"
            (src / "detect").mkdir(parents=True)
            (src / "plays" / "clips").mkdir(parents=True)
            (src / "court.json").write_text(json.dumps(VALID_COURT), encoding="utf-8")
            (src / "detect" / "match_poses.npz").write_bytes(b"npz")
            (src / "detect" / "match_highlights.json").write_text("{}", encoding="utf-8")
            (src / "plays" / "match_plays.json").write_text("{}", encoding="utf-8")
            (src / "plays" / "review.html").write_text("<html>ok</html>", encoding="utf-8")
            (src / "plays" / "match_plays.mp4").write_bytes(b"reel")
            (src / "plays" / "clips" / "c001.mp4").write_bytes(b"clip1")
            (src / "plays" / "clips" / "c001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (src / "plays" / "clips" / "c002.mp4").write_bytes(b"clip2")
            manifest = {
                "schema_version": 1,
                "job_id": "job-ann",
                "reel": "plays/match_plays.mp4",
                "clips": ["plays/clips/c001.mp4"],
                "candidate_clips": [
                    {
                        "id": "c001",
                        "rank": 1,
                        "recommended": True,
                        "path": "plays/clips/c001.mp4",
                        "thumbnail_path": "plays/clips/c001.jpg",
                        "thumbnail_time_s": 14.5,
                        "thumbnail_source": "motion_peak",
                        "unit_type": "motion_candidate",
                        "play_start_s": 10.0,
                        "play_end_s": 18.0,
                        "start_s": 9.5,
                        "end_s": 18.5,
                        "duration_s": 9.0,
                        "ranking_score": 1.4,
                        "boundary_status": "estimated",
                    },
                    {
                        "id": "c002",
                        "rank": 2,
                        "recommended": False,
                        "path": "plays/clips/c002.mp4",
                        "thumbnail_path": None,
                        "unit_type": "motion_candidate",
                        "play_start_s": 30.0,
                        "play_end_s": 38.0,
                        "start_s": 29.5,
                        "end_s": 38.5,
                        "duration_s": 9.0,
                        "ranking_score": 0.9,
                        "boundary_status": "estimated",
                    },
                ],
                "review_html": "plays/review.html",
                "plays_json": "plays/match_plays.json",
                "poses_npz": "detect/match_poses.npz",
                "highlights_json": "detect/match_highlights.json",
                "court_json": "court.json",
                "files": [
                    {"path": "court.json", "size_bytes": 1, "sha256": "x"},
                    {"path": "plays/clips/c001.mp4", "size_bytes": 5, "sha256": "x"},
                    {"path": "plays/clips/c001.jpg", "size_bytes": 4, "sha256": "x"},
                    {"path": "plays/clips/c002.mp4", "size_bytes": 5, "sha256": "x"},
                ],
            }
            (src / "worker_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with tarfile.open(tar_path, mode="w") as archive:
                for item in src.rglob("*"):
                    if item.is_file():
                        archive.add(item, arcname=str(item.relative_to(src)))

            # Verify LocalFolderPublisher attaches thumbnail_url + default hidden/label
            local_pub = LocalFolderPublisher(data_dir=root / "data", public_base_url="http://127.0.0.1:8000")
            job = JobRecord(
                id="job-ann",
                requester_email="player@example.com",
                title="Match",
                source_type="upload",
                video_name="match.mp4",
                status=JobStatus.DONE,
            )
            _, publish_result = local_pub.publish(job, tar_path, root / "work")
            c1, c2 = publish_result["candidates"]
            self.assertEqual(c1["thumbnail_url"], "http://127.0.0.1:8000/api/jobs/job-ann/files/plays/clips/c001.jpg")
            self.assertIsNone(c2["thumbnail_url"])
            self.assertFalse(c1["hidden"])
            self.assertEqual(c1["label"], "")

            # Verify GoogleDrivePublisher uploads thumbnail into clips subfolder and sets thumbnail_url
            uploaded_names: list[str] = []

            def fake_drive_handler(request: httpx.Request) -> httpx.Response:
                url = str(request.url)
                if url.startswith("https://oauth2.googleapis.com/token"):
                    return httpx.Response(200, json={"access_token": "tok"})
                if "/upload/drive/v3/files" in url and request.method == "POST":
                    body = json.loads(request.content.decode("utf-8"))
                    uploaded_names.append(body["name"])
                    fid = f"fid-{len(uploaded_names)}"
                    return httpx.Response(200, headers={"Location": f"https://upload.local/{fid}"}, json={"id": fid})
                if url.startswith("https://upload.local/"):
                    fid = url.rsplit("/", 1)[-1]
                    return httpx.Response(200, json={"id": fid, "webViewLink": f"https://drive.google.com/file/d/{fid}/view"})
                if "/permissions" in url:
                    return httpx.Response(200, json={"id": "perm-1"})
                if "/drive/v3/files" in url and request.method == "POST":
                    body = json.loads(request.content.decode("utf-8"))
                    fid = "folder-clips" if body["name"] == "clips" else "folder-main"
                    return httpx.Response(200, json={"id": fid, "webViewLink": f"https://drive.google.com/drive/folders/{fid}"})
                raise AssertionError(f"Unexpected request: {request.method} {url}")

            drive_settings = Settings.from_env({
                "AUTH_MODE": "google",
                "PUBLISHER_MODE": "gdrive",
                "GDRIVE_CLIENT_ID": "cid",
                "GDRIVE_CLIENT_SECRET": "sec",
                "GDRIVE_REFRESH_TOKEN": "ref",
                "OWNER_EMAIL": "owner@example.com",
                "ALLOWED_EMAILS": "owner@example.com,player@example.com,other@example.com",
                "SESSION_SECRET": "ann-secret",
            })
            with httpx.Client(transport=httpx.MockTransport(fake_drive_handler)) as mock_client:
                drive_pub = GoogleDrivePublisher(drive_settings, http_client=mock_client)
                _, drive_res = drive_pub.publish(job, tar_path, root / "work_drive")
            self.assertIn("c001.jpg", uploaded_names)
            dc1 = drive_res["candidates"][0]
            self.assertTrue(dc1["thumbnail_file_id"].startswith("fid-"))
            self.assertIn(dc1["thumbnail_file_id"], dc1["thumbnail_url"])

            # Verify PATCH /api/jobs/{id}/candidates persistence, validation, and ACL
            repo = InMemoryJobRepository()
            job.publish_result = publish_result
            repo.create_job(job)
            pending_job = JobRecord(
                id="job-pending",
                requester_email="player@example.com",
                title="Pending",
                source_type="upload",
                video_name="p.mp4",
                status=JobStatus.QUEUED,
            )
            repo.create_job(pending_job)

            app = create_app(settings=drive_settings, repo=repo, publisher=local_pub, run_local_in_background=False)
            player_cookie = create_session_token(email="player@example.com", name="Player", secret="ann-secret", ttl_s=3600)
            other_cookie = create_session_token(email="other@example.com", name="Other", secret="ann-secret", ttl_s=3600)

            with TestClient(app) as client:
                # Other user cannot annotate requester's job (403)
                client.cookies.set("hl_session", other_cookie)
                r_forbid = client.patch("/api/jobs/job-ann/candidates", json={"updates": [{"id": "c001", "hidden": True}]})
                self.assertEqual(r_forbid.status_code, 403)

                # Requester can annotate hidden + trimmed label
                client.cookies.set("hl_session", player_cookie)
                r_ok = client.patch(
                    "/api/jobs/job-ann/candidates",
                    json={"updates": [{"id": "c001", "label": "  결승 스매시  "}, {"id": "c002", "hidden": True}]},
                )
                self.assertEqual(r_ok.status_code, 200)
                updated_cands = {c["id"]: c for c in r_ok.json()["job"]["result"]["candidates"]}
                self.assertEqual(updated_cands["c001"]["label"], "결승 스매시")
                self.assertFalse(updated_cands["c001"]["hidden"])
                self.assertTrue(updated_cands["c002"]["hidden"])

                # Reloading GET /api/jobs/{id} returns persisted annotations
                reloaded = client.get("/api/jobs/job-ann").json()["job"]["result"]["candidates"]
                self.assertEqual({c["id"]: (c["hidden"], c["label"]) for c in reloaded}, {
                    "c001": (False, "결승 스매시"),
                    "c002": (True, ""),
                })

                # Validation errors: non-DONE job (409), unknown id (422), duplicate id (422), empty patch (422)
                self.assertEqual(
                    client.patch("/api/jobs/job-pending/candidates", json={"updates": [{"id": "c001", "hidden": True}]}).status_code,
                    409,
                )
                self.assertEqual(
                    client.patch("/api/jobs/job-ann/candidates", json={"updates": [{"id": "unknown", "hidden": True}]}).status_code,
                    422,
                )
                self.assertEqual(
                    client.patch(
                        "/api/jobs/job-ann/candidates",
                        json={"updates": [{"id": "c001", "hidden": True}, {"id": "c001", "hidden": False}]},
                    ).status_code,
                    422,
                )
                self.assertEqual(
                    client.patch("/api/jobs/job-ann/candidates", json={"updates": [{"id": "c001"}]}).status_code,
                    422,
                )


if __name__ == "__main__":
    unittest.main()
