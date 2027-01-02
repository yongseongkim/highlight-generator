"""Behavior tests for the stateless highlight worker (no GPU or network required)."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock
import urllib.error

from worker.dispatch import (
    GcpBatchConfig,
    GcpBatchDispatcher,
    LocalWorkerDispatcher,
    TargetUnavailableError,
    TencentSpotConfig,
    TencentSpotDispatcher,
    WindowsQueueDispatcher,
    WorkerJobSpec,
    WorkerRouter,
)
from worker.packaging import collect_output_files, validate_court_config
from worker.par_io import TransferError, download_file, redact_url, upload_file, validate_par_url
from worker.poll_agent import parse_agent_config, redact_text_urls, run_poll_once
from worker.run_job import (
    build_detect_command,
    build_plays_command,
    parse_config,
    require_local_checkpoints,
    run_job,
    sanitize_video_name,
)
from worker.youtube import build_ytdlp_command, validate_youtube_url

VALID_COURT = {
    "normalized": True,
    "polygon": [[0.2, 0.45], [0.8, 0.45], [0.95, 0.95], [0.05, 0.95]],
    "net": [[0.3, 0.6], [0.85, 0.65]],
}


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body))} if headers is None else headers

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args) -> None:
        self._buf.close()


class _FakeParTransport:
    """In-process HTTPS transport stub for OCI PAR GET/PUT tests without opening sockets."""

    def __init__(
        self,
        input_bytes: bytes,
        *,
        fail_get_once: bool = False,
        fail_put_once: bool = False,
        get_status: int = 200,
    ):
        self.input_bytes = input_bytes
        self.fail_get_once = fail_get_once
        self.fail_put_once = fail_put_once
        self.get_status = get_status
        self.get_calls = 0
        self.put_calls = 0
        self.uploaded_bytes: bytes | None = None
        self.uploaded_headers: dict[str, str] = {}
        self.uploaded_target: str | None = None

    def fake_urlopen(self, req, timeout=None):  # noqa: ANN001, ARG002
        self.get_calls += 1
        url = req.full_url
        if self.get_status != 200:
            raise urllib.error.HTTPError(url, self.get_status, "error", {}, None)
        if self.fail_get_once and self.get_calls == 1:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        return _FakeHttpResponse(self.input_bytes, status=200)

    def make_https_connection(self, host, port=443, timeout=None, context=None):  # noqa: ANN001, ARG002
        transport = self

        class _FakeConn:
            def __init__(self) -> None:
                self._headers: dict[str, str] = {}
                self._chunks: list[bytes] = []
                self._target = ""

            def putrequest(self, method: str, target: str) -> None:
                if method != "PUT":
                    raise AssertionError(f"Expected PUT, got {method}")
                self._target = target

            def putheader(self, key: str, value: str) -> None:
                self._headers[key] = value

            def endheaders(self) -> None:
                return

            def send(self, data: bytes) -> None:
                self._chunks.append(bytes(data))

            def getresponse(self) -> _FakeHttpResponse:
                transport.put_calls += 1
                body = b"".join(self._chunks)
                if transport.fail_put_once and transport.put_calls == 1:
                    return _FakeHttpResponse(b"bad gateway", status=502)
                transport.uploaded_bytes = body
                transport.uploaded_headers = dict(self._headers)
                transport.uploaded_target = self._target
                return _FakeHttpResponse(b"", status=200)

            def close(self) -> None:
                return

        return _FakeConn()


class WorkerUnitTests(unittest.TestCase):
    def test_redact_url_hides_par_token_and_query(self) -> None:
        par = "https://objectstorage.ap-seoul-1.oraclecloud.com/p/SECRET_PAR_TOKEN_999/n/ns/b/buf/o/game.mp4"
        redacted = redact_url(par)
        self.assertNotIn("SECRET_PAR_TOKEN_999", redacted)
        self.assertIn("/p/<REDACTED>/n/ns/b/buf/o/game.mp4", redacted)

        signed = "https://storage.example.com/result.tar?Signature=TOPSECRET&Expires=12345"
        redacted_signed = redact_url(signed)
        self.assertNotIn("TOPSECRET", redacted_signed)
        self.assertTrue(redacted_signed.endswith("?<REDACTED>"))

    def test_validate_par_url_enforces_https_for_remote_hosts(self) -> None:
        validate_par_url("https://objectstorage.ap-seoul-1.oraclecloud.com/p/tok/n/ns/b/b/o/v.mp4")
        validate_par_url("http://127.0.0.1:9000/p/tok/o/v.mp4")
        with self.assertRaises(ValueError):
            validate_par_url("http://example.com/p/tok/o/v.mp4")
        with self.assertRaises(ValueError):
            validate_par_url("file:///etc/passwd")

    def test_validate_court_config_rejects_bad_geometry(self) -> None:
        self.assertEqual(validate_court_config(VALID_COURT), VALID_COURT)

        # Bowtie (self-intersecting, non-convex)
        bowtie = {
            "normalized": True,
            "polygon": [[0.2, 0.4], [0.8, 0.9], [0.8, 0.4], [0.2, 0.9]],
        }
        with self.assertRaises(ValueError):
            validate_court_config(bowtie)

        # Area smaller than 0.5% of image
        tiny = {
            "normalized": True,
            "polygon": [[0.1, 0.1], [0.12, 0.1], [0.12, 0.12], [0.1, 0.12]],
        }
        with self.assertRaises(ValueError):
            validate_court_config(tiny)

        # Corner outside [0, 1]
        out_of_bounds = {
            "normalized": True,
            "polygon": [[0.2, 0.45], [1.1, 0.45], [0.95, 0.95], [0.05, 0.95]],
        }
        with self.assertRaises(ValueError):
            validate_court_config(out_of_bounds)

        # Net shorter than 0.05
        short_net = {**VALID_COURT, "net": [[0.5, 0.5], [0.51, 0.51]]}
        with self.assertRaises(ValueError):
            validate_court_config(short_net)

    def test_sanitize_video_name_and_parse_config(self) -> None:
        self.assertEqual(sanitize_video_name("../../bad match!.mkv"), "bad_match.mkv")
        self.assertEqual(sanitize_video_name("weird.exe"), "weird.mp4")

        court_b64 = base64.b64encode(json.dumps(VALID_COURT).encode("utf-8")).decode("ascii")
        env = {
            "JOB_ID": "job-42",
            "INPUT_PAR_URL": "https://objectstorage.ap-seoul-1.oraclecloud.com/p/IN_TOK/n/ns/b/b/o/match.mp4",
            "RESULT_PAR_URL": "https://objectstorage.ap-seoul-1.oraclecloud.com/p/OUT_TOK/n/ns/b/b/o/result.tar",
            "COURT_JSON_B64": court_b64,
            "VIDEO_NAME": "club_match.mp4",
            "MAX_HIGHLIGHTS": "7",
            "HIGHLIGHT_BUDGET": "90",
        }
        cfg = parse_config([], env=env)
        self.assertEqual(cfg.job_id, "job-42")
        self.assertEqual(cfg.video_name, "club_match.mp4")
        self.assertEqual(cfg.max_highlights, 7)
        self.assertEqual(cfg.highlight_budget, 90.0)
        self.assertEqual(cfg.court_config, VALID_COURT)

        # Reject missing output target
        bad_env = dict(env)
        del bad_env["RESULT_PAR_URL"]
        with self.assertRaises(ValueError):
            parse_config([], env=bad_env)

        # Reject both INPUT_PAR_URL and INPUT_FILE
        both_env = dict(env, INPUT_FILE="/tmp/local.mp4")
        with self.assertRaises(ValueError):
            parse_config([], env=both_env)

    def test_require_local_checkpoints_and_command_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pose_pt = root / "yolo11s-pose.pt"
            sam_pt = root / "sam3.pt"
            pose_pt.write_bytes(b"pose")
            court_file = root / "court.json"
            court_file.write_text(json.dumps(VALID_COURT), encoding="utf-8")
            video_file = root / "game.mp4"
            video_file.write_bytes(b"video")

            cfg_sam = parse_config(
                [
                    "--input-file", str(video_file),
                    "--court-file", str(court_file),
                    "--output-tar", str(root / "result.tar"),
                    "--pose-model", str(pose_pt),
                    "--detail-backend", "sam3",
                    "--sam-model", str(sam_pt),
                    "--device", "cuda:0",
                ],
                env={},
            )
            with self.assertRaises(FileNotFoundError):
                require_local_checkpoints(cfg_sam)

            sam_pt.write_bytes(b"sam")
            require_local_checkpoints(cfg_sam)

            detect_dir = root / "detect"
            plays_dir = root / "plays"
            detect_dir.mkdir()
            (detect_dir / "game_highlights.json").write_text("{}", encoding="utf-8")

            detect_cmd = build_detect_command(cfg_sam, video_path=video_file, court_path=court_file, detect_dir=detect_dir, python_executable="python")
            self.assertIn("--sam-model", detect_cmd)
            self.assertIn("--no-clips", detect_cmd)
            self.assertIn("--no-overlay", detect_cmd)

            plays_cmd = build_plays_command(cfg_sam, video_path=video_file, court_path=court_file, detect_dir=detect_dir, plays_dir=plays_dir, python_executable="python")
            self.assertIn("--motion-seeds", plays_cmd)
            self.assertIn("--reel", plays_cmd)
            self.assertIn("--sam-evidence", plays_cmd)

            # Pose-only mode does not require sam3.pt and omits --sam-evidence
            sam_pt.unlink()
            cfg_none = parse_config(
                [
                    "--input-file", str(video_file),
                    "--court-file", str(court_file),
                    "--output-tar", str(root / "result.tar"),
                    "--pose-model", str(pose_pt),
                    "--sam-model", str(sam_pt),
                    "--detail-backend", "none",
                    "--device", "mps",
                ],
                env={},
            )
            require_local_checkpoints(cfg_none)
            detect_cmd_none = build_detect_command(cfg_none, video_path=video_file, court_path=court_file, detect_dir=detect_dir, python_executable="python")
            plays_cmd_none = build_plays_command(cfg_none, video_path=video_file, court_path=court_file, detect_dir=detect_dir, plays_dir=plays_dir, python_executable="python")
            self.assertNotIn("--sam-model", detect_cmd_none)
            self.assertNotIn("--sam-evidence", plays_cmd_none)


class WorkerTransferAndPipelineTests(unittest.TestCase):
    def test_download_and_upload_retry_transient_and_hide_secret_on_403(self) -> None:
        payload = b"badminton-video-bytes" * 64
        transport = _FakeParTransport(payload, fail_get_once=True, fail_put_once=True)
        base = "https://objectstorage.ap-seoul-1.oraclecloud.com"

        with (
            mock.patch("worker.par_io.urllib.request.urlopen", side_effect=transport.fake_urlopen),
            mock.patch("worker.par_io.http.client.HTTPSConnection", side_effect=transport.make_https_connection),
            tempfile.TemporaryDirectory() as tmp,
        ):
            dest = Path(tmp) / "input.mp4"
            n = download_file(f"{base}/p/SECRET_DL/n/ns/b/b/o/input.mp4", dest, backoff_s=0.0)
            self.assertEqual(n, len(payload))
            self.assertEqual(dest.read_bytes(), payload)
            self.assertEqual(transport.get_calls, 2)

            uploaded = upload_file(dest, f"{base}/p/SECRET_UP/n/ns/b/b/o/result.tar", backoff_s=0.0)
            self.assertEqual(uploaded, len(payload))
            self.assertEqual(transport.uploaded_bytes, payload)
            self.assertEqual(transport.uploaded_headers.get("Content-Length"), str(len(payload)))
            self.assertEqual(transport.uploaded_headers.get("Content-Type"), "application/x-tar")
            self.assertEqual(transport.put_calls, 2)

            # Oversized input aborts cleanly without leaving .part file
            small_dest = Path(tmp) / "too_big.mp4"
            with self.assertRaises(TransferError):
                download_file(f"{base}/p/SECRET_DL/n/ns/b/b/o/input.mp4", small_dest, max_bytes=16, backoff_s=0.0)
            self.assertFalse(small_dest.exists())
            self.assertFalse(small_dest.with_suffix(".mp4.part").exists())

        # Non-transient 403 fails immediately and never exposes the PAR secret token
        forbidden = _FakeParTransport(b"", get_status=403)
        with (
            mock.patch("worker.par_io.urllib.request.urlopen", side_effect=forbidden.fake_urlopen),
            tempfile.TemporaryDirectory() as tmp,
        ):
            with self.assertRaises(TransferError) as ctx:
                download_file(f"{base}/p/DO_NOT_LEAK_TOKEN/n/ns/b/b/o/input.mp4", Path(tmp) / "in.mp4", backoff_s=0.0)
            self.assertEqual(forbidden.get_calls, 1)
            self.assertNotIn("DO_NOT_LEAK_TOKEN", str(ctx.exception))
            self.assertIn("<REDACTED>", str(ctx.exception))

    def test_end_to_end_par_job_uploads_verified_result_tar_and_redacts_logs(self) -> None:
        fake_video = b"\x00\x00\x00\x18ftypmp42" + b"video-data" * 100
        transport = _FakeParTransport(fake_video)
        base = "https://objectstorage.ap-seoul-1.oraclecloud.com"
        recorded_cmds: list[list[str]] = []
        created_work_dirs: list[Path] = []

        def fake_runner(cmd: list[str]) -> None:
            recorded_cmds.append(cmd)
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            created_work_dirs.append(out_dir.parent)
            video_path = Path(cmd[3])
            stem = video_path.stem
            if cmd[2] == "worker.highlight.detect":
                self.assertEqual(video_path.read_bytes(), fake_video)
                (out_dir / f"{stem}_poses.npz").write_bytes(b"npz-cache-bytes")
                (out_dir / f"{stem}_highlights.json").write_text(json.dumps({"windows": []}), encoding="utf-8")
                (out_dir / f"{stem}_court.json").write_text(json.dumps({"polygon": VALID_COURT["polygon"]}), encoding="utf-8")
            elif cmd[2] == "worker.highlight.plays":
                clip_name = f"{stem}_play1_motion_candidate.mp4"
                reel_name = f"{stem}_plays.mp4"
                (out_dir / clip_name).write_bytes(b"clip1-mp4-bytes")
                (out_dir / reel_name).write_bytes(b"reel-mp4-bytes")
                (out_dir / "review.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
                report = {
                    "reel": reel_name,
                    "selected_units": [{"unit_type": "motion_candidate", "clip": clip_name}],
                }
                (out_dir / f"{stem}_plays.json").write_text(json.dumps(report), encoding="utf-8")
            else:
                raise AssertionError(f"Unexpected command: {cmd}")

        with (
            mock.patch("worker.par_io.urllib.request.urlopen", side_effect=transport.fake_urlopen),
            mock.patch("worker.par_io.http.client.HTTPSConnection", side_effect=transport.make_https_connection),
            tempfile.TemporaryDirectory() as tmp,
        ):
            models = Path(tmp) / "models"
            models.mkdir()
            (models / "yolo11s-pose.pt").write_bytes(b"pose")
            (models / "yoloe-11s-seg.pt").write_bytes(b"yoloe")
            (models / "sam3.pt").write_bytes(b"sam3")

            court_b64 = base64.b64encode(json.dumps(VALID_COURT).encode("utf-8")).decode("ascii")
            env = {
                "JOB_ID": "match-2026-11-29",
                "INPUT_PAR_URL": f"{base}/p/TOPSECRET_READ_PAR/n/ns/b/buf/o/match.mp4",
                "RESULT_PAR_URL": f"{base}/p/TOPSECRET_WRITE_PAR/n/ns/b/buf/o/result.tar",
                "COURT_JSON_B64": court_b64,
                "VIDEO_NAME": "sunday_match.mp4",
                "HIGHLIGHT_MODELS_DIR": str(models),
            }
            cfg = parse_config([], env=env)

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                manifest = run_job(cfg, command_runner=fake_runner)

            logs = stdout_buf.getvalue()
            self.assertNotIn("TOPSECRET_READ_PAR", logs)
            self.assertNotIn("TOPSECRET_WRITE_PAR", logs)
            self.assertEqual(len(recorded_cmds), 2)
            self.assertIsNotNone(transport.uploaded_bytes)
            # Temp work dir must be cleaned up automatically
            self.assertFalse(created_work_dirs[0].exists())

            with tarfile.open(fileobj=io.BytesIO(transport.uploaded_bytes), mode="r:") as archive:
                names = set(archive.getnames())
                expected = {
                    "worker_manifest.json",
                    "court.json",
                    "detect/sunday_match_poses.npz",
                    "detect/sunday_match_highlights.json",
                    "detect/sunday_match_court.json",
                    "plays/sunday_match_plays.mp4",
                    "plays/sunday_match_play1_motion_candidate.mp4",
                    "plays/sunday_match_plays.json",
                    "plays/review.html",
                }
                self.assertEqual(names, expected)

                manifest_raw = archive.extractfile("worker_manifest.json").read().decode("utf-8")
                self.assertNotIn("TOPSECRET_READ_PAR", manifest_raw)
                self.assertNotIn("TOPSECRET_WRITE_PAR", manifest_raw)
                archived_manifest = json.loads(manifest_raw)
                self.assertEqual(archived_manifest["job_id"], "match-2026-11-29")
                self.assertEqual(archived_manifest["reel"], "plays/sunday_match_plays.mp4")
                self.assertEqual(archived_manifest["clips"], ["plays/sunday_match_play1_motion_candidate.mp4"])
                self.assertEqual(archived_manifest["poses_npz"], "detect/sunday_match_poses.npz")

                for entry in archived_manifest["files"]:
                    member_bytes = archive.extractfile(entry["path"]).read()
                    self.assertEqual(len(member_bytes), entry["size_bytes"])
                    self.assertEqual(hashlib.sha256(member_bytes).hexdigest(), entry["sha256"])

            self.assertEqual(manifest["selected_unit_count"], 1)

    def test_collect_output_files_includes_candidate_thumbnails_and_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            court = root / "court.json"
            detect_dir = root / "detect"
            plays_dir = root / "plays"
            clips_dir = plays_dir / "clips"
            detect_dir.mkdir()
            clips_dir.mkdir(parents=True)
            court.write_text(json.dumps(VALID_COURT), encoding="utf-8")
            (detect_dir / "match_poses.npz").write_bytes(b"npz")
            (detect_dir / "match_highlights.json").write_text("{}", encoding="utf-8")
            (plays_dir / "review.html").write_text("<html></html>", encoding="utf-8")
            (clips_dir / "match_clip001.mp4").write_bytes(b"mp4")
            (clips_dir / "match_clip001.jpg").write_bytes(b"jpg")
            (plays_dir / "match_plays.json").write_text(
                json.dumps({
                    "candidate_clips": [
                        {
                            "id": "c001",
                            "rank": 1,
                            "recommended": True,
                            "clip": "clips/match_clip001.mp4",
                            "thumbnail": "clips/match_clip001.jpg",
                            "thumbnail_time_s": 14.25,
                            "thumbnail_source": "motion_peak",
                            "start_s": 10.0,
                            "end_s": 18.0,
                            "play_start_s": 10.5,
                            "play_end_s": 17.5,
                            "ranking_score": 1.32,
                            "boundary_status": "estimated",
                        }
                    ],
                    "selected_units": [{"id": "c001"}],
                }),
                encoding="utf-8",
            )
            members, summary = collect_output_files(
                video_stem="match",
                court_path=court,
                detect_dir=detect_dir,
                plays_dir=plays_dir,
            )
            arcnames = {arc for arc, _ in members}
            self.assertIn("plays/clips/match_clip001.jpg", arcnames)
            cand = summary["candidate_clips"][0]
            self.assertEqual(cand["thumbnail_path"], "plays/clips/match_clip001.jpg")
            self.assertEqual(cand["thumbnail_time_s"], 14.25)
            self.assertEqual(cand["thumbnail_source"], "motion_peak")

            # Traversal thumbnail path must fail fast
            (plays_dir / "match_plays.json").write_text(
                json.dumps({
                    "candidate_clips": [
                        {
                            "id": "c001",
                            "clip": "clips/match_clip001.mp4",
                            "thumbnail": "../court.json",
                        }
                    ],
                    "selected_units": [],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                collect_output_files(
                    video_stem="match",
                    court_path=court,
                    detect_dir=detect_dir,
                    plays_dir=plays_dir,
                )

    def test_chunked_upload_splits_by_query_hint_and_retries_single_chunk(self) -> None:
        recorded: list[tuple[dict[str, str], bytes]] = []
        attempts = {"count": 0}

        class _ChunkedConn:
            def __init__(self) -> None:
                self._headers: dict[str, str] = {}
                self._chunks: list[bytes] = []

            def putrequest(self, method: str, target: str) -> None:
                if method != "PUT":
                    raise AssertionError(f"Expected PUT, got {method}")

            def putheader(self, key: str, value: str) -> None:
                self._headers[key] = value

            def endheaders(self) -> None:
                return

            def send(self, data: bytes) -> None:
                self._chunks.append(bytes(data))

            def getresponse(self) -> _FakeHttpResponse:
                attempts["count"] += 1
                body = b"".join(self._chunks)
                # Fail chunk #2 once with 503; upload_file must retry only chunk #2.
                if attempts["count"] == 2:
                    return _FakeHttpResponse(b"temporary", status=503)
                recorded.append((dict(self._headers), body))
                return _FakeHttpResponse(b"", status=202 if len(recorded) < 3 else 200)

            def close(self) -> None:
                return

        payload = b"AAAA" + b"BBBB" + b"CC"  # 10 bytes with chunk_bytes=4 -> 4 + 4 + 2
        url = "https://highlight.example.com/api/worker/jobs/j1/result?exp=9999999999&chunk_bytes=4&sig=SECRET"
        with (
            mock.patch("worker.par_io.http.client.HTTPSConnection", side_effect=lambda *a, **kw: _ChunkedConn()),
            tempfile.TemporaryDirectory() as tmp,
        ):
            src = Path(tmp) / "result.tar"
            src.write_bytes(payload)
            written = upload_file(src, url, backoff_s=0.0)
            self.assertEqual(written, len(payload))

        self.assertEqual(attempts["count"], 4)  # 3 chunks + 1 retry on chunk #2
        self.assertEqual(
            [hdrs.get("Content-Range") for hdrs, _ in recorded],
            ["bytes 0-3/10", "bytes 4-7/10", "bytes 8-9/10"],
        )
        self.assertEqual([hdrs.get("Content-Length") for hdrs, _ in recorded], ["4", "4", "2"])
        self.assertEqual(b"".join(body for _, body in recorded), payload)

    def test_local_mode_handles_zero_selected_units_without_reel(self) -> None:
        seen_video_paths: list[Path] = []

        def fake_runner(cmd: list[str]) -> None:
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            video_path = Path(cmd[3])
            seen_video_paths.append(video_path)
            stem = video_path.stem
            if cmd[2] == "worker.highlight.detect":
                (out_dir / f"{stem}_poses.npz").write_bytes(b"npz")
                (out_dir / f"{stem}_highlights.json").write_text("{}", encoding="utf-8")
            elif cmd[2] == "worker.highlight.plays":
                (out_dir / "review.html").write_text("<html>no plays</html>", encoding="utf-8")
                (out_dir / f"{stem}_plays.json").write_text(
                    json.dumps({"reel": None, "selected_units": []}),
                    encoding="utf-8",
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pose_pt = root / "yolo11s-pose.pt"
            pose_pt.write_bytes(b"pose")
            input_video = root / "quiet_court.mp4"
            input_video.write_bytes(b"quiet")
            court_file = root / "court.json"
            court_file.write_text(json.dumps(VALID_COURT), encoding="utf-8")
            out_tar = root / "out" / "result.tar"
            out_dir = root / "out" / "unpacked"

            cfg = parse_config(
                [
                    "--job-id", "local-quiet",
                    "--input-file", str(input_video),
                    "--court-file", str(court_file),
                    "--output-tar", str(out_tar),
                    "--output-dir", str(out_dir),
                    "--pose-model", str(pose_pt),
                    "--detail-backend", "none",
                    "--device", "mps",
                ],
                env={},
            )
            manifest = run_job(cfg, command_runner=fake_runner)

            # Local mode must read original input directly without copying
            self.assertEqual(seen_video_paths, [input_video.resolve(), input_video.resolve()])
            self.assertIsNone(manifest["reel"])
            self.assertEqual(manifest["clips"], [])
            self.assertEqual(manifest["selected_unit_count"], 0)
            self.assertTrue(out_tar.is_file())
            self.assertTrue((out_dir / "worker_manifest.json").is_file())
            self.assertTrue((out_dir / "detect" / "quiet_court_poses.npz").is_file())
            self.assertTrue((out_dir / "plays" / "review.html").is_file())


class WorkerYoutubeTests(unittest.TestCase):
    def test_youtube_url_validation_and_ytdlp_command_safety(self) -> None:
        cleaned, vid = validate_youtube_url("https://www.youtube.com/watch?v=0dj21Djz180&t=12s")
        self.assertEqual(vid, "0dj21Djz180")
        self.assertIn("youtube.com", cleaned)

        _, short_vid = validate_youtube_url("https://youtu.be/lp2hhnV7QXY")
        self.assertEqual(short_vid, "lp2hhnV7QXY")

        for bad in (
            "http://www.youtube.com/watch?v=0dj21Djz180",
            "https://evil.example.com/watch?v=0dj21Djz180",
            "--exec=rm -rf /",
            "https://www.youtube.com/",
        ):
            with self.assertRaises(ValueError):
                validate_youtube_url(bad)

        cmd = build_ytdlp_command(
            "https://www.youtube.com/watch?v=0dj21Djz180",
            Path("/tmp/0dj21Djz180.mp4"),
            ytdlp_cmd=["yt-dlp"],
            ffmpeg_location="/usr/bin/ffmpeg",
        )
        self.assertIn("--no-playlist", cmd)
        self.assertIn("--merge-output-format", cmd)
        # Non-AV1 preference ensures Tencent T4, GCP L4, and Windows RTX all decode cleanly
        fmt = cmd[cmd.index("-f") + 1]
        self.assertIn("vcodec!*=av01", fmt)
        self.assertEqual(cmd[-2:], ["--", "https://www.youtube.com/watch?v=0dj21Djz180"])

    def test_run_job_with_youtube_url_downloads_and_packages(self) -> None:
        seen_cmds: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> None:
            seen_cmds.append(cmd)
            if "yt-dlp" in cmd[0] or (len(cmd) > 1 and cmd[1] == "yt-dlp"):
                dest = Path(cmd[cmd.index("-o") + 1])
                dest.write_bytes(b"fake-youtube-mp4-bytes")
                return
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            video_path = Path(cmd[3])
            stem = video_path.stem
            if cmd[2] == "worker.highlight.detect":
                self.assertEqual(video_path.name, "lp2hhnV7QXY.mp4")
                (out_dir / f"{stem}_poses.npz").write_bytes(b"npz")
                (out_dir / f"{stem}_highlights.json").write_text("{}", encoding="utf-8")
            elif cmd[2] == "worker.highlight.plays":
                reel_name = f"{stem}_plays.mp4"
                clip_name = f"{stem}_play1_motion_candidate.mp4"
                (out_dir / reel_name).write_bytes(b"reel")
                (out_dir / clip_name).write_bytes(b"clip")
                (out_dir / "review.html").write_text("<html>ok</html>", encoding="utf-8")
                (out_dir / f"{stem}_plays.json").write_text(
                    json.dumps({"reel": reel_name, "selected_units": [{"clip": clip_name}]}),
                    encoding="utf-8",
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pose_pt = root / "yolo11s-pose.pt"
            pose_pt.write_bytes(b"pose")
            out_tar = root / "result.tar"

            cfg = parse_config(
                [
                    "--job-id", "yt-local-1",
                    "--worker-target", "windows",
                    "--youtube-url", "https://www.youtube.com/watch?v=lp2hhnV7QXY",
                    "--court-json", json.dumps(VALID_COURT),
                    "--output-tar", str(out_tar),
                    "--pose-model", str(pose_pt),
                    "--detail-backend", "none",
                    "--ytdlp-bin", "yt-dlp",
                    "--device", "cuda:0",
                ],
                env={},
            )
            manifest = run_job(cfg, command_runner=fake_runner)

            self.assertEqual(len(seen_cmds), 3)
            self.assertEqual(manifest["source_kind"], "youtube")
            self.assertEqual(manifest["worker_target"], "windows")
            self.assertEqual(manifest["reel"], "plays/lp2hhnV7QXY_plays.mp4")
            self.assertEqual(manifest["poses_npz"], "detect/lp2hhnV7QXY_poses.npz")
            self.assertTrue(out_tar.is_file())


class WorkerDispatchAndRouterTests(unittest.TestCase):
    def _sample_cloud_spec(self) -> WorkerJobSpec:
        return WorkerJobSpec(
            job_id="job-flex-1",
            court_config=VALID_COURT,
            youtube_url="https://www.youtube.com/watch?v=0dj21Djz180",
            result_par_url="https://objectstorage.ap-seoul-1.oraclecloud.com/p/SECRET_OUT/n/ns/b/buf/o/result.tar",
            video_name="0dj21Djz180.mp4",
        )

    def test_job_spec_env_round_trip_and_gcp_tencent_payloads(self) -> None:
        spec = self._sample_cloud_spec()
        summary = spec.to_redacted_summary()
        self.assertNotIn("SECRET_OUT", json.dumps(summary))

        # Env round-trips cleanly back into worker.run_job.parse_config
        env = spec.to_worker_env(target="gcp", device="cuda:0")
        parsed = parse_config([], env=env)
        self.assertEqual(parsed.job_id, "job-flex-1")
        self.assertEqual(parsed.worker_target, "gcp")
        self.assertEqual(parsed.youtube_url, spec.youtube_url)
        self.assertEqual(parsed.court_config, VALID_COURT)

        # GCP Batch L4 Spot payload
        gcp = GcpBatchDispatcher(
            GcpBatchConfig(
                project_id="my-proj",
                image_uri="asia-northeast3-docker.pkg.dev/my-proj/hl/worker:v1",
                service_account_email="worker@my-proj.iam.gserviceaccount.com",
            ),
            dry_run=True,
        )
        gcp_res = gcp.submit(spec)
        self.assertEqual(gcp_res.target, "gcp")
        self.assertEqual(gcp_res.status, "dry_run")
        policy = gcp_res.payload["allocationPolicy"]["instances"][0]["policy"]
        self.assertEqual(policy["machineType"], "g2-standard-4")
        self.assertEqual(policy["provisioningModel"], "SPOT")
        self.assertEqual(policy["accelerators"][0]["type"], "nvidia-l4")
        self.assertTrue(gcp_res.payload["allocationPolicy"]["instances"][0]["installGpuDrivers"])
        container_env = gcp_res.payload["taskGroups"][0]["taskSpec"]["runnables"][0]["environment"]["variables"]
        self.assertEqual(container_env["WORKER_TARGET"], "gcp")

        # Tencent Cloud CVM Spot T4 payload + cloud-init self-shutdown check
        tencent = TencentSpotDispatcher(
            TencentSpotConfig(
                region="ap-seoul",
                zone="ap-seoul-1",
                image_id="img-gpu-docker",
                container_image="ccr.ccs.tencentyun.com/hl/worker:v1",
                vpc_id="vpc-123",
                subnet_id="subnet-456",
                security_group_id="sg-789",
            ),
            dry_run=True,
        )
        tc_res = tencent.submit(spec)
        self.assertEqual(tc_res.target, "tencent")
        self.assertEqual(tc_res.payload["InstanceChargeType"], "SPOTPAID")
        self.assertEqual(tc_res.payload["InstanceType"], "GN7.2XLARGE32")
        user_data = base64.b64decode(tc_res.payload["UserData"]).decode("utf-8")
        self.assertIn("shutdown -h now", user_data)
        self.assertIn("docker run --rm --gpus all", user_data)

    def test_router_supports_explicit_choice_and_auto_fallback(self) -> None:
        spec = self._sample_cloud_spec()
        now = [100.0]
        win = WindowsQueueDispatcher(heartbeat_ttl_s=60.0, clock=lambda: now[0])

        def gcp_exhausted(_url: str, _job_id: str, _payload: dict) -> str:
            raise TargetUnavailableError("RESOURCE_POOL_EXHAUSTED")

        gcp = GcpBatchDispatcher(
            GcpBatchConfig(
                project_id="my-proj",
                image_uri="asia-northeast3-docker.pkg.dev/my-proj/hl/worker:v1",
                service_account_email="worker@my-proj.iam.gserviceaccount.com",
            ),
            submit_fn=gcp_exhausted,
        )
        tencent = TencentSpotDispatcher(
            TencentSpotConfig(
                image_id="img-1",
                container_image="worker:v1",
                vpc_id="vpc-1",
                subnet_id="sub-1",
            ),
            submit_fn=lambda region, _payload: f"{region}:ins-spot-99",
        )
        router = WorkerRouter({"windows": win, "gcp": gcp, "tencent": tencent})

        # 1) Windows PC offline -> GCP capacity exhausted -> falls back to Tencent Spot
        res_tc = router.dispatch(spec, target="auto")
        self.assertEqual(res_tc.target, "tencent")
        self.assertEqual(res_tc.remote_ref, "ap-seoul:ins-spot-99")
        self.assertEqual(
            [name for name, _ in res_tc.attempts],
            ["windows", "gcp", "tencent"],
        )

        # 2) Windows PC sends heartbeat -> auto routes to Windows PC first ($0)
        win.record_heartbeat("home-win-4060ti", gpu_name="RTX 4060 Ti")
        res_win = router.dispatch(spec, target="auto")
        self.assertEqual(res_win.target, "windows")
        self.assertEqual(res_win.status, "queued")

        # 3) Explicit target selection overrides auto order
        res_explicit_tc = router.dispatch(spec, target="tencent")
        self.assertEqual(res_explicit_tc.target, "tencent")

        # 4) Stale Windows heartbeat expires cleanly
        now[0] = 200.0
        self.assertFalse(win.is_available())
        with self.assertRaises(TargetUnavailableError):
            router.dispatch(spec, target="windows")

    def test_gcp_batch_multi_region_and_gpu_spot_fallback_chain(self) -> None:
        from worker.dispatch import DEFAULT_GCP_SPOT_GPU_PROFILES, DEFAULT_GCP_SPOT_REGIONS

        spec = self._sample_cloud_spec()
        cfg = GcpBatchConfig(
            project_id="my-proj",
            image_uri="asia-northeast3-docker.pkg.dev/my-proj/hl/worker:v1",
            service_account_email="worker@my-proj.iam.gserviceaccount.com",
            regions=DEFAULT_GCP_SPOT_REGIONS,
            gpu_profiles=DEFAULT_GCP_SPOT_GPU_PROFILES,
        )
        plan = cfg.candidate_plan()
        # L4 across Seoul -> Tokyo -> Osaka -> Taiwan, then T4 across Seoul -> Tokyo -> Taiwan (skipping Osaka T4).
        self.assertEqual(
            [c.label for c in plan],
            [
                "asia-northeast3:nvidia-l4",
                "asia-northeast1:nvidia-l4",
                "asia-northeast2:nvidia-l4",
                "asia-east1:nvidia-l4",
                "asia-northeast3:nvidia-tesla-t4",
                "asia-northeast1:nvidia-tesla-t4",
                "asia-east1:nvidia-tesla-t4",
            ],
        )

        # Simulate L4 exhausted in all 4 East-Asia regions -> succeeds on Seoul T4 with unique job id.
        seen_calls: list[tuple[str, str, str, str]] = []

        def fake_submit(endpoint_url: str, gcp_job_id: str, payload: dict) -> str:
            policy = payload["allocationPolicy"]["instances"][0]["policy"]
            accel = policy["accelerators"][0]["type"]
            machine = policy["machineType"]
            seen_calls.append((endpoint_url, gcp_job_id, machine, accel))
            if accel == "nvidia-l4":
                raise TargetUnavailableError("ZONE_RESOURCE_POOL_EXHAUSTED")
            return f"{endpoint_url}/{gcp_job_id}"

        gcp = GcpBatchDispatcher(cfg, submit_fn=fake_submit)
        res = gcp.submit(spec)
        self.assertEqual(res.target, "gcp")
        self.assertEqual(res.status, "submitted")
        self.assertEqual(len(seen_calls), 5)
        # First 4 tried L4 across Seoul/Tokyo/Osaka/Taiwan; 5th succeeded on Seoul T4 with unique -a4 suffix.
        self.assertIn("/locations/asia-northeast3/jobs", seen_calls[0][0])
        self.assertIn("/locations/asia-northeast1/jobs", seen_calls[1][0])
        self.assertIn("/locations/asia-northeast2/jobs", seen_calls[2][0])
        self.assertIn("/locations/asia-east1/jobs", seen_calls[3][0])
        self.assertEqual(seen_calls[4][1], "hl-job-flex-1-a4")
        self.assertEqual(seen_calls[4][2], "n1-standard-4")
        self.assertEqual(seen_calls[4][3], "nvidia-tesla-t4")
        self.assertEqual(len(res.attempts), 5)
        self.assertEqual(res.attempts[-1], ("gcp:asia-northeast3:nvidia-tesla-t4", "submitted"))

        # Resuming from start_candidate_index=5 jumps directly to Tokyo T4.
        seen_calls.clear()
        res_resume = gcp.submit(spec, start_candidate_index=5)
        self.assertEqual(len(seen_calls), 1)
        self.assertIn("/locations/asia-northeast1/jobs", seen_calls[0][0])
        self.assertEqual(seen_calls[0][1], "hl-job-flex-1-a5")
        self.assertEqual(res_resume.attempts[-1], ("gcp:asia-northeast1:nvidia-tesla-t4", "submitted"))

        # When start_candidate_index is past end of plan, raises TargetUnavailableError cleanly.
        with self.assertRaises(TargetUnavailableError):
            gcp.submit(spec, start_candidate_index=len(plan))

    def test_local_dispatcher_runs_in_process(self) -> None:
        def fake_runner(cmd: list[str]) -> None:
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

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            models.mkdir()
            (models / "yolo11s-pose.pt").write_bytes(b"pose")
            video = root / "match.mp4"
            video.write_bytes(b"video")

            spec = WorkerJobSpec(
                job_id="local-1",
                court_config=VALID_COURT,
                input_file=video,
                output_tar=root / "result.tar",
                detail_backend="none",
            )
            local = LocalWorkerDispatcher(device="mps", models_dir=models, command_runner=fake_runner)
            router = WorkerRouter({"local": local})
            res = router.dispatch(spec, target="local")
            self.assertEqual(res.target, "local")
            self.assertEqual(res.status, "succeeded")
            self.assertEqual(res.payload["worker_target"], "local")

    def test_local_worker_python_resolution_prefers_repo_venv_and_explicit_override(self) -> None:
        from worker.run_job import resolve_worker_python

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            repo_venv_py = root / ".venv" / "bin" / "python"
            repo_venv_py.parent.mkdir(parents=True)
            repo_venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
            backend_venv = root / "backend" / ".venv"
            backend_venv.mkdir(parents=True)

            # 1) Explicit argument takes precedence.
            self.assertEqual(
                resolve_worker_python("/opt/custom/python", env={}, repo_root=root),
                "/opt/custom/python",
            )
            # 2) LOCAL_WORKER_PYTHON env var overrides auto-detection.
            self.assertEqual(
                resolve_worker_python(env={"LOCAL_WORKER_PYTHON": "/env/worker/python"}, repo_root=root),
                "/env/worker/python",
            )
            # 3) Running from backend/.venv auto-selects repo-root .venv/bin/python.
            self.assertEqual(
                resolve_worker_python(
                    env={},
                    repo_root=root,
                    current_prefix=str(backend_venv),
                    current_executable=str(backend_venv / "bin" / "python"),
                ),
                str(repo_venv_py),
            )
            # 4) Running from repo-root .venv itself keeps current_executable.
            self.assertEqual(
                resolve_worker_python(
                    env={},
                    repo_root=root,
                    current_prefix=str(root / ".venv"),
                    current_executable=str(repo_venv_py),
                ),
                str(repo_venv_py),
            )

            # 5) LocalWorkerDispatcher forwards python_executable to both detect & plays commands.
            seen_exes: list[str] = []

            def fake_runner(cmd: list[str]) -> None:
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

            models = root / "models"
            models.mkdir()
            (models / "yolo11s-pose.pt").write_bytes(b"pose")
            video = root / "match.mp4"
            video.write_bytes(b"video")
            spec = WorkerJobSpec(
                job_id="local-py-1",
                court_config=VALID_COURT,
                input_file=video,
                output_tar=root / "result.tar",
                detail_backend="none",
            )
            local = LocalWorkerDispatcher(
                device="mps",
                models_dir=models,
                python_executable=repo_venv_py,
                command_runner=fake_runner,
            )
            local.submit(spec)
            self.assertEqual(seen_exes, [str(repo_venv_py), str(repo_venv_py)])


class WindowsPollAgentTests(unittest.TestCase):
    def test_poll_agent_claims_executes_and_redacts_failure_errors(self) -> None:
        spec = WorkerJobSpec(
            job_id="win-job-7",
            court_config=VALID_COURT,
            input_par_url="https://objectstorage.ap-seoul-1.oraclecloud.com/p/SECRET_IN/n/ns/b/b/o/in.mp4",
            result_par_url="https://objectstorage.ap-seoul-1.oraclecloud.com/p/SECRET_OUT/n/ns/b/b/o/result.tar",
        )
        cfg = parse_agent_config(
            [
                "--backend-url", "https://highlight.example.com",
                "--worker-token", "tok-abc",
                "--worker-id", "win-rtx4060ti",
                "--device", "cuda:0",
                "--once",
            ],
            env={},
        )

        # Case 1: idle (204 on claim)
        idle_calls: list[str] = []

        def idle_post(url: str, body: dict, headers: dict, _timeout: float):
            idle_calls.append(url)
            self.assertEqual(headers["Authorization"], "Bearer tok-abc")
            if url.endswith("/claim"):
                return 204, None
            return 200, {"ok": True}

        self.assertIsNone(run_poll_once(cfg, http_post_json=idle_post))
        self.assertEqual(len(idle_calls), 2)

        # Case 2: claim + succeed
        completed_payloads: list[dict] = []

        def success_post(url: str, body: dict, _headers: dict, _timeout: float):
            if url.endswith("/claim"):
                return 200, {"job_id": spec.job_id, "env": spec.to_worker_env(target="windows", device="cuda:0")}
            if url.endswith("/complete"):
                completed_payloads.append(body)
            return 200, {"ok": True}

        outcome = run_poll_once(
            cfg,
            http_post_json=success_post,
            job_executor=lambda wcfg: {"job_id": wcfg.job_id, "worker_target": wcfg.worker_target, "reel": "plays/input_plays.mp4"},
        )
        self.assertEqual(outcome["status"], "succeeded")
        self.assertEqual(completed_payloads[0]["status"], "succeeded")
        self.assertEqual(completed_payloads[0]["manifest"]["worker_target"], "windows")

        # Case 3: failure redacts PAR token before posting error back to OCI backend
        failed_payloads: list[dict] = []

        def fail_post(url: str, body: dict, _headers: dict, _timeout: float):
            if url.endswith("/claim"):
                return 200, {"job_id": spec.job_id, "env": spec.to_worker_env(target="windows", device="cuda:0")}
            if url.endswith("/complete"):
                failed_payloads.append(body)
            return 200, {"ok": True}

        def failing_exec(_wcfg):
            raise RuntimeError(f"boom at {spec.input_par_url}")

        fail_outcome = run_poll_once(cfg, http_post_json=fail_post, job_executor=failing_exec)
        self.assertEqual(fail_outcome["status"], "failed")
        self.assertNotIn("SECRET_IN", failed_payloads[0]["error"])
        self.assertIn("<REDACTED>", failed_payloads[0]["error"])
        self.assertNotIn("SECRET_IN", redact_text_urls(f"err {spec.input_par_url}"))


if __name__ == "__main__":
    unittest.main()
