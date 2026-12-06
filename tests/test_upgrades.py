"""Unit tests for TrackNetV3 shuttle tracking, audio DSP, YOLOE, batched pose, and VLM reranking."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from worker.dispatch import WorkerJobSpec
from worker.highlight.audio import analyze_audio_waveform, audio_features_for_interval
from worker.highlight.extract_pose import _iter_batches
from worker.highlight.game_units import GameUnit, SportEvent, refine_motion_units_with_shuttle, score_units, select_units
from worker.highlight.io_utils import write_json_atomic
from worker.highlight.model_evidence import validate_stream
from worker.highlight.objects import YoloEObjects, require_yoloe_weights
from worker.highlight.patterns import ClipExporter
from worker.highlight.pose import PoseDetector, default_pose_batch_size, export_pose_tensorrt
from worker.highlight.shuttle import (
    ShuttlePoint,
    TrackNetV3Net,
    count_net_crossings,
    detect_shuttle_hits,
    detect_shuttle_rallies,
    extract_heatmap_peak,
    filter_points_to_court_volume,
    infer_tracknet_dims,
    interpolate_short_gaps,
    point_in_court_airborne_volume,
    reanalyze_shuttle_analysis,
    shuttle_features_for_interval,
    to_model_evidence_stream,
)
from worker.highlight.video import Frame
from worker.highlight.vlm_rerank import (
    VlmConfig,
    rerank_candidates_with_vlm,
    sample_candidate_times,
    validate_vlm_api_url,
    validate_vlm_decision,
)
from worker.packaging import collect_output_files
from worker.run_job import build_detect_command, build_plays_command, parse_config, require_local_checkpoints

VALID_COURT = {
    "normalized": True,
    "polygon": [[0.2, 0.2], [0.8, 0.2], [0.85, 0.9], [0.15, 0.9]],
    "net": [[0.2, 0.55], [0.8, 0.55]],
}


class TrackNetV3Tests(unittest.TestCase):
    def test_tracknet_architecture_shapes_and_checkpoint_dim_inference(self):
        net_concat = TrackNetV3Net(in_dim=27, out_dim=8)
        x = torch.zeros((1, 27, 64, 64), dtype=torch.float32)
        with torch.inference_mode():
            y = net_concat(x)
        self.assertEqual(tuple(y.shape), (1, 8, 64, 64))
        self.assertGreaterEqual(float(y.min()), 0.0)
        self.assertLessEqual(float(y.max()), 1.0)

        ddp_sd = {f"module.{k}": v for k, v in net_concat.state_dict().items()}
        from worker.highlight.shuttle import _extract_state_dict
        in_dim, seq_len, bg_mode = infer_tracknet_dims(_extract_state_dict({"model": ddp_sd}))
        self.assertEqual((in_dim, seq_len, bg_mode), (27, 8, "concat"))

        net_plain = TrackNetV3Net(in_dim=24, out_dim=8)
        self.assertEqual(infer_tracknet_dims(net_plain.state_dict()), (24, 8, ""))

    def test_heatmap_peak_decoding_and_gap_interpolation_separation(self):
        hm = np.zeros((288, 512), dtype=np.float32)
        hm[143:146, 255:258] = 0.92
        found, x, y, conf = extract_heatmap_peak(hm, src_width=1920, src_height=1080, threshold=0.5)
        self.assertTrue(found)
        self.assertAlmostEqual(x, 961.875, delta=4.0)
        self.assertAlmostEqual(y, 541.875, delta=4.0)
        self.assertAlmostEqual(conf, 0.92, places=2)

        noise = np.full((288, 512), 0.1, dtype=np.float32)
        found_noise, _, _, _ = extract_heatmap_peak(noise, src_width=1920, src_height=1080, threshold=0.5)
        self.assertFalse(found_noise)

        pts = [
            ShuttlePoint(0, 0.0, 100.0, 200.0, 1, 0.9, "observed"),
            ShuttlePoint(3, 0.1, 160.0, 230.0, 1, 0.85, "observed"),
            ShuttlePoint(20, 0.67, 400.0, 300.0, 1, 0.9, "observed"),
        ]
        filled = interpolate_short_gaps(pts, max_gap_frames=4, fps=30.0)
        observed = [p for p in filled if p.observation_kind == "observed"]
        interp = [p for p in filled if p.observation_kind == "interpolated"]
        self.assertEqual(len(observed), 3)
        self.assertEqual([p.frame_index for p in interp], [1, 2])
        self.assertAlmostEqual(interp[0].x, 120.0, places=2)

    def test_hits_net_crossings_rallies_ignore_static_shuttles_and_interpolations(self):
        # Simulate a real rally oscillating across y=540 net with sharp reversals + a static floor shuttle.
        points: list[ShuttlePoint] = []
        # Static spare shuttle sitting at (50, 950) during t=0..2s
        for i in range(20):
            points.append(ShuttlePoint(i, i * 0.1, 50.0 + (i % 2), 950.0, 1, 0.9, "observed"))
        # Active rally during t=5.0..9.2s oscillating between y=250 and y=850 across net y=540
        rally_coords = [
            (5.0, 800, 820), (5.2, 820, 620), (5.4, 840, 420), (5.6, 860, 240),  # crossing 1
            (5.75, 860, 280), (5.9, 850, 560), (6.05, 840, 840),                 # hit + smash crossing 2
            (6.25, 820, 760), (6.5, 800, 460), (6.75, 780, 220),                 # hit + crossing 3
            (7.0, 790, 420), (7.2, 800, 780),                                    # hit + crossing 4
        ]
        for idx, (t, x, y) in enumerate(rally_coords, start=150):
            points.append(ShuttlePoint(idx, t, float(x), float(y), 1, 0.92, "observed"))
        # Add an interpolated sharp fake turn at t=15s — must NOT produce a hit or rally!
        points.extend([
            ShuttlePoint(450, 15.0, 100.0, 100.0, 1, 0.5, "interpolated"),
            ShuttlePoint(451, 15.1, 500.0, 900.0, 1, 0.5, "interpolated"),
            ShuttlePoint(452, 15.2, 100.0, 100.0, 1, 0.5, "interpolated"),
        ])

        net = [[300.0, 540.0], [1600.0, 540.0]]
        hits, rallies = detect_shuttle_rallies(points, duration_s=20.0, width=1920, height=1080, net_segment=net)
        self.assertGreaterEqual(len(hits), 2)
        self.assertTrue(all(4.5 <= h.time_s <= 8.0 for h in hits))
        self.assertEqual(len(rallies), 1)
        rally = rallies[0]
        self.assertFalse(rally.verified)
        self.assertGreaterEqual(rally.net_crossings, 3)
        self.assertGreaterEqual(rally.hit_count, 2)

        analysis = {
            "width": 1920,
            "height": 1080,
            "net": net,
            "points": [p.__dict__ for p in points],
            "hits": [h.__dict__ for h in hits],
            "rallies": [r.__dict__ for r in rallies],
        }
        feats = shuttle_features_for_interval(analysis, 4.5, 8.0)
        self.assertGreater(feats["shuttle_score"], 0.4)
        self.assertGreaterEqual(feats["shuttle_net_crossings"], 3)

        # Verify refine_motion_units_with_shuttle snaps overlapping motion unit and adds missed rally.
        motion_unit = GameUnit(
            sport="badminton", unit_type="motion_candidate",
            play_start_s=5.5, play_end_s=6.5, start_s=5.5, end_s=6.5,
            start_reason="motion_lull", end_reason="motion_lull",
            start_verified=False, end_verified=False, court_id="main",
            events=[], features={"motion_seed_score": 0.6},
        )
        analysis["rallies"].append({
            "start_s": 12.0, "end_s": 15.5, "start_frame": 360, "end_frame": 465,
            "hit_count": 4, "smash_candidate_count": 1, "net_crossings": 3,
            "observed_points": 20, "interpolated_points": 0, "peak_speed_px_s": 900.0,
            "path_length_px": 1500.0, "verified": False,
        })
        refined = refine_motion_units_with_shuttle([motion_unit], analysis, duration_s=20.0)
        self.assertEqual(len(refined), 2)
        self.assertAlmostEqual(refined[0].play_start_s, 5.0, places=2)
        self.assertAlmostEqual(refined[0].play_end_s, 7.2, places=2)
        self.assertEqual(refined[0].boundary_status, "estimated")
        self.assertTrue(refined[1].features.get("shuttle_only_candidate"))
        self.assertEqual(refined[1].boundary_status, "estimated")

        # Validate model_evidence stream export schema compatibility.
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "game.mp4"
            video.write_bytes(b"video")
            analysis["video"] = str(video)
            analysis["checkpoint"] = str(Path(td) / "tracknetv3.pt")
            stream = to_model_evidence_stream(analysis, video)
            meta = {"video": str(video), "width": 1920, "height": 1080, "fps": 30.0, "frames": 600}
            validate_stream(stream, meta)

    def test_court_airborne_volume_global_static_suppression_and_high_altitude_crossings(self):
        # Main court polygon in center of 1920x1080 frame (left/right side courts sit at x < 450 or x > 1470).
        court_poly = [[600.0, 340.0], [1320.0, 340.0], [1460.0, 920.0], [460.0, 920.0]]
        net = [[540.0, 620.0], [1380.0, 620.0]]

        # High clear rising near ceiling (y=40) above main court MUST be kept; side court at x=120 MUST be excluded.
        self.assertTrue(point_in_court_airborne_volume(960.0, 40.0, court_poly))
        self.assertFalse(point_in_court_airborne_volume(120.0, 450.0, court_poly))
        self.assertFalse(point_in_court_airborne_volume(1800.0, 450.0, court_poly))

        pts: list[ShuttlePoint] = []
        # Intermittent static spare floor shuttle at (920, 880) every 3.0s across 15s (evaded old 1s window!)
        for k, t_s in enumerate((1.0, 4.0, 7.0, 10.0, 13.0)):
            pts.append(ShuttlePoint(k * 90, t_s, 920.0, 880.0, 1, 0.85, "observed"))
        # Side-court active rally at x=150 (must be excluded completely by court volume!)
        for k in range(10):
            pts.append(ShuttlePoint(100 + k, 2.0 + k * 0.15, 150.0, 300.0 + (k % 2) * 350.0, 1, 0.9, "observed"))
        # Main-court high-altitude exchange staying ABOVE 2D floor net y=620 (y oscillates 120 <-> 480)
        high_coords = [
            (20.0, 960, 480), (20.15, 960, 300), (20.30, 960, 120),
            (20.45, 960, 310), (20.60, 960, 500),
            (20.75, 960, 310), (20.90, 960, 110),
            (21.05, 960, 320), (21.25, 960, 490),
        ]
        for idx, (t_s, x, y) in enumerate(high_coords, start=600):
            pts.append(ShuttlePoint(idx, t_s, float(x), float(y), 1, 0.93, "observed"))

        in_court, excluded = filter_points_to_court_volume(pts, court_poly)
        self.assertEqual(excluded, 10)  # all 10 side-court points filtered out
        crossings = count_net_crossings(in_court, net, width=1920, height=1080, court_polygon=court_poly)
        self.assertGreaterEqual(crossings, 2)  # airborne longitudinal reversals caught despite y < 620

        # Reanalyzing a polluted cached shuttle dict cleans out side-court hits & static floor shuttles.
        cached = {
            "width": 1920, "height": 1080, "fps": 30.0, "frames": 900, "duration_s": 30.0,
            "points": [p.__dict__ for p in pts],
            "hits": [], "rallies": [], "summary": {},
        }
        cleaned = reanalyze_shuttle_analysis(cached, court_polygon=court_poly, net_segment=net)
        self.assertEqual(cleaned["summary"]["excluded_outside_court_points"], 10)
        self.assertGreaterEqual(cleaned["summary"]["excluded_static_points"], 5)
        self.assertEqual(len(cleaned["rallies"]), 1)
        self.assertGreaterEqual(cleaned["rallies"][0]["start_s"], 19.5)

    def test_count_net_crossings_suppresses_high_fps_jitter_and_single_frame_spikes(self):
        court_poly = [[600.0, 340.0], [1320.0, 340.0], [1460.0, 920.0], [460.0, 920.0]]
        net = [[540.0, 620.0], [1380.0, 620.0]]

        # 60 fps trajectory with 3 real cross-net shots (~0.55s each), polluted by:
        # 1) rapid 60fps jitter around the net line (±10px)
        # 2) isolated 1-frame detection spikes jumping 350px and returning immediately
        pts: list[ShuttlePoint] = []
        frame = 0
        # Leg 1: near -> far (t=0.0..0.50s, y: 820 -> 360)
        for i in range(30):
            t_s = frame / 60.0
            y = 820.0 - (460.0 * i / 29.0)
            if i in (5, 12, 22):
                # 1-frame TrackNetV3 spike far away and immediately back
                y = 140.0 if y > 500 else 860.0
            pts.append(ShuttlePoint(frame, t_s, 960.0, y, 1, 0.9, "observed"))
            frame += 1
        # 12 frames of micro-jitter hugging the net line (610 <-> 630 at 60fps)
        for i in range(12):
            t_s = frame / 60.0
            y = 610.0 if (i % 2 == 0) else 630.0
            pts.append(ShuttlePoint(frame, t_s, 960.0, y, 1, 0.85, "observed"))
            frame += 1
        # Leg 2: far -> near (t=0.70..1.25s, y: 360 -> 840)
        for i in range(34):
            t_s = frame / 60.0
            y = 360.0 + (480.0 * i / 33.0)
            if i in (8, 20):
                y = 180.0
            pts.append(ShuttlePoint(frame, t_s, 960.0, y, 1, 0.9, "observed"))
            frame += 1
        # Leg 3: near -> far (t=1.27..1.85s, y: 840 -> 340)
        for i in range(35):
            t_s = frame / 60.0
            y = 840.0 - (500.0 * i / 34.0)
            pts.append(ShuttlePoint(frame, t_s, 960.0, y, 1, 0.9, "observed"))
            frame += 1

        crossings = count_net_crossings(pts, net, width=1920, height=1080, court_polygon=court_poly)
        self.assertGreaterEqual(crossings, 2)
        self.assertLessEqual(crossings, 4)


class AudioAnalysisTests(unittest.TestCase):
    def test_detects_hit_transients_rally_burst_and_post_rally_cheer(self):
        sr = 16000
        duration_s = 12.0
        n = int(sr * duration_s)
        rng = np.random.default_rng(42)
        wave = rng.normal(0.0, 0.005, size=n).astype(np.float32)

        # Inject 5 crisp shuttle strikes (3.2 kHz exponential decay burst) during t=2.0..5.2s
        hit_times = [2.0, 2.8, 3.5, 4.3, 5.0]
        for idx, t_hit in enumerate(hit_times):
            start = int(t_hit * sr)
            burst_len = int(0.035 * sr)
            t = np.arange(burst_len, dtype=np.float32) / sr
            amp = 0.65 if idx == 4 else 0.25  # loud smash on final strike
            env = np.exp(-t / 0.008)
            wave[start : start + burst_len] += amp * env * np.sin(2 * np.pi * 3200.0 * t)

        # Inject sustained post-rally cheer/applause (bandpass-like sum of mid frequencies) at t=5.8..7.6s
        c_start, c_end = int(5.8 * sr), int(7.6 * sr)
        t_c = np.arange(c_end - c_start, dtype=np.float32) / sr
        cheer = 0.08 * (
            np.sin(2 * np.pi * 800.0 * t_c)
            + np.sin(2 * np.pi * 1350.0 * t_c)
            + 0.6 * rng.normal(0.0, 1.0, size=len(t_c))
        )
        wave[c_start:c_end] += cheer.astype(np.float32)

        analysis = analyze_audio_waveform(wave, sample_rate=sr)
        self.assertTrue(analysis["has_audio"])
        self.assertGreaterEqual(analysis["summary"]["hit_count"], 4)
        self.assertGreaterEqual(analysis["summary"]["rally_burst_count"], 1)
        self.assertGreaterEqual(analysis["summary"]["cheer_count"], 1)

        feats = audio_features_for_interval(analysis, 1.5, 5.5)
        self.assertGreaterEqual(feats["audio_hit_count"], 4)
        self.assertGreater(feats["audio_post_cheer_z"], 2.5)
        self.assertGreater(feats["audio_score"], 0.4)

        quiet_feats = audio_features_for_interval(analysis, 9.0, 11.5)
        self.assertLess(quiet_feats["audio_score"], feats["audio_score"])

    def test_handles_empty_and_silent_audio_gracefully(self):
        empty = analyze_audio_waveform(np.empty(0, dtype=np.float32))
        self.assertFalse(empty["has_audio"])
        self.assertEqual(audio_features_for_interval(empty, 0.0, 5.0)["audio_score"], 0.0)

        silent = analyze_audio_waveform(np.zeros(16000 * 3, dtype=np.float32))
        self.assertTrue(silent["has_audio"])
        self.assertEqual(silent["summary"]["hit_count"], 0)
        self.assertEqual(silent["summary"]["cheer_count"], 0)

    def test_audio_adaptive_smash_gate_and_strict_post_rally_cheer_attribution(self):
        # 10 hits with varying intensities (z from 8..20): adaptive p85 gate must NOT label >30% as smash.
        sr = 16000
        n = sr * 16
        rng = np.random.default_rng(7)
        wave = rng.normal(0.0, 0.004, size=n).astype(np.float32)
        amps = [0.18, 0.20, 0.21, 0.19, 0.22, 0.20, 0.23, 0.21, 0.55, 0.75]
        for idx, amp in enumerate(amps):
            start = int((1.0 + idx * 1.2) * sr)
            blen = int(0.03 * sr)
            t = np.arange(blen, dtype=np.float32) / sr
            wave[start : start + blen] += amp * np.exp(-t / 0.008) * np.sin(2 * np.pi * 3200.0 * t)
        analysis = analyze_audio_waveform(wave, sample_rate=sr)
        hit_cnt = analysis["summary"]["hit_count"]
        smash_cnt = analysis["summary"]["smash_audio_count"]
        self.assertGreaterEqual(hit_cnt, 8)
        self.assertLessEqual(smash_cnt, max(2, math.ceil(hit_cnt * 0.25)))

        # A cheer happening during opening high-five (t=12s) of a 30s clip [10, 40] must NOT count as post-rally cheer!
        synthetic_audio = {
            "has_audio": True,
            "hits": [{"time_s": 18.0, "strength_z": 9.0, "high_band_energy": 0.4, "is_smash_audio": False}],
            "rally_bursts": [],
            "cheers": [
                {"start_s": 11.0, "end_s": 13.5, "peak_s": 12.0, "peak_z": 16.4, "mean_z": 12.0},
                {"start_s": 55.2, "end_s": 57.5, "peak_s": 56.0, "peak_z": 10.0, "mean_z": 8.0},
            ],
        }
        opening_cheer_clip = audio_features_for_interval(synthetic_audio, 10.0, 40.0)
        self.assertEqual(opening_cheer_clip["audio_post_cheer_z"], 0.0)
        ending_cheer_clip = audio_features_for_interval(synthetic_audio, 45.0, 55.0)
        self.assertAlmostEqual(ending_cheer_clip["audio_post_cheer_z"], 10.0, places=2)


class YoloEAndBatchedPoseTests(unittest.TestCase):
    def test_yoloe_caches_prompt_embeddings_and_returns_detections(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "yoloe-11s-seg.pt"
            ckpt.write_bytes(b"fake-yoloe")
            fake_box_cls = MagicMock()
            fake_box_cls.xyxy.float.return_value.cpu.return_value.numpy.return_value = np.array([[10.0, 20.0, 40.0, 50.0]])
            fake_box_cls.conf.float.return_value.cpu.return_value.numpy.return_value = np.array([0.88])
            fake_box_cls.cls.int.return_value.cpu.return_value.numpy.return_value = np.array([1])
            fake_box_cls.__len__.return_value = 1
            fake_result = MagicMock(boxes=fake_box_cls, names={0: "badminton racket", 1: "shuttlecock"})
            fake_model = MagicMock()
            seen_cwds = []

            def fake_text_pe(classes):
                seen_cwds.append(Path.cwd().resolve())
                return "pe-tensor"

            fake_model.get_text_pe.side_effect = fake_text_pe
            fake_model.predict.return_value = [fake_result]

            with patch("worker.highlight.objects.resolve_device", return_value="mps"), patch(
                "worker.highlight.objects.YOLOE", return_value=fake_model
            ):
                det = YoloEObjects(ckpt, device="mps")
                img = np.zeros((100, 100, 3), dtype=np.uint8)
                out1 = det.detect(img, ["badminton racket", "shuttlecock"])
                out2 = det.detect(img, ["badminton racket", "shuttlecock"])
                out3 = det.detect(img, ["shuttlecock"])

            self.assertEqual(det.calls, 3)
            self.assertEqual(out1[0].label, "shuttlecock")
            self.assertAlmostEqual(out1[0].conf, 0.88, places=2)
            # Prompt embeddings cached across out1 and out2, recomputed only for out3, inside models dir.
            self.assertEqual(fake_model.get_text_pe.call_count, 2)
            self.assertEqual(fake_model.set_classes.call_count, 2)
            self.assertEqual(seen_cwds, [Path(td).resolve(), Path(td).resolve()])
            # quantize=16 must NOT be passed to YOLOE.predict (caused 350 ms/call slowdown on RTX).
            for call in fake_model.predict.call_args_list:
                self.assertNotIn("quantize", call.kwargs)
            self.assertEqual(out2[0].label, "shuttlecock")
            self.assertEqual(len(out3), 1)

        with self.assertRaises(FileNotFoundError):
            require_yoloe_weights(Path("/nonexistent/yoloe-11s-seg.pt"))

    def test_pose_detector_batches_inference_and_tracks_chronologically(self):
        def make_fake_result(x_offset: float):
            boxes_np = MagicMock()
            boxes_np.conf = np.array([0.9], dtype=np.float32)
            boxes_np.xyxy = np.array([[10.0 + x_offset, 20.0, 50.0 + x_offset, 120.0]], dtype=np.float32)
            boxes_np.__len__.return_value = 1
            res = MagicMock()
            res.boxes.cpu.return_value.numpy.return_value = boxes_np
            res.keypoints.data.cpu.return_value.numpy.return_value = np.zeros((1, 17, 3), dtype=np.float32)
            return res

        fake_yolo = MagicMock()
        fake_yolo.predict.return_value = [make_fake_result(0), make_fake_result(10), make_fake_result(20)]
        seen_boxes = []

        class FakeTracker:
            def update(self, boxes):
                seen_boxes.append(float(boxes.xyxy[0, 0]))
                return np.array([[0, 0, 0, 0, 7, 0.9, 0, 0]], dtype=np.float32)

        with patch("worker.highlight.pose.resolve_device", return_value="mps"), patch(
            "worker.highlight.pose.YOLO", return_value=fake_yolo
        ), patch("worker.highlight.pose.TRACKER_MAP", {"bytetrack": lambda args: FakeTracker()}):
            detector = PoseDetector("yolo11s-pose.pt", input_width=640, device="mps")
            frames = [torch.zeros((360, 640, 3), dtype=torch.uint8) for _ in range(3)]
            outputs = detector.detect_batch(frames)

        self.assertEqual(fake_yolo.predict.call_count, 1)
        batch_tensor = fake_yolo.predict.call_args.args[0]
        self.assertEqual(tuple(batch_tensor.shape[:2]), (3, 3))
        self.assertEqual(seen_boxes, [10.0, 20.0, 30.0])
        self.assertEqual(len(outputs), 3)
        self.assertEqual(int(outputs[0].track_ids[0]), 7)

    def test_prefetch_batch_iterator_and_tensorrt_cuda_guard(self):
        frames = [Frame(i, i * 0.1, torch.zeros((4, 4, 3), dtype=torch.uint8)) for i in range(7)]
        sync_batches = [[f.index for f in b] for b in _iter_batches(iter(frames), batch_size=3, prefetch_batches=0)]
        async_batches = [[f.index for f in b] for b in _iter_batches(iter(frames), batch_size=3, prefetch_batches=2)]
        self.assertEqual(sync_batches, [[0, 1, 2], [3, 4, 5], [6]])
        self.assertEqual(async_batches, sync_batches)
        self.assertEqual(default_pose_batch_size("cuda:0"), 16)
        self.assertEqual(default_pose_batch_size("mps"), 1)
        with patch("worker.highlight.pose.resolve_device", return_value="mps"):
            with self.assertRaises(RuntimeError):
                export_pose_tensorrt(Path("yolo11s-pose.pt"), input_width=1280, device="mps")


class VlmRerankTests(unittest.TestCase):
    def test_url_and_decision_validation_enforces_safety_and_boundary_invariant(self):
        self.assertTrue(validate_vlm_api_url("https://api.openai.com/v1/chat/completions").startswith("https://"))
        self.assertTrue(validate_vlm_api_url("http://127.0.0.1:11434/v1/chat/completions").startswith("http://"))
        with self.assertRaises(ValueError):
            validate_vlm_api_url("http://remote-vlm.example.com/v1/chat/completions")

        review = validate_vlm_decision(
            {
                "decision": "highlight_candidate",
                "interest_score": 8.7,
                "reason": "Fast jump smash followed by diving return.",
                "tags": ["smash", "defense"],
                "evidence_refs": ["kf:0", "kf:2"],
                "boundary_verified": True,  # VLM attempt to claim boundary verification must be neutralized!
            },
            candidate_id="C01",
            known_refs={"kf:0", "kf:1", "kf:2"},
            keyframe_times_s=[1.0, 2.0, 3.0],
        )
        self.assertFalse(review.boundary_verified)
        self.assertEqual(review.decision, "highlight_candidate")

        with self.assertRaises(ValueError):
            validate_vlm_decision(
                {
                    "decision": "highlight_candidate",
                    "interest_score": 7.0,
                    "reason": "ok",
                    "evidence_refs": ["kf:999"],
                },
                candidate_id="C01",
                known_refs={"kf:0"},
                keyframe_times_s=[1.0],
            )

    def test_reranker_filters_rejects_reorders_and_hides_api_key(self):
        u1 = GameUnit(
            "badminton", "motion_candidate", 10.0, 18.0, 10.0, 18.0,
            "motion_lull", "motion_lull", False, False, "main", [], ranking_score=0.90, features={},
        )
        u2 = GameUnit(
            "badminton", "motion_candidate", 30.0, 42.0, 30.0, 42.0,
            "motion_lull", "motion_lull", False, False, "main", [], ranking_score=0.70, features={},
        )
        u3 = GameUnit(
            "badminton", "motion_candidate", 60.0, 70.0, 60.0, 70.0,
            "motion_lull", "motion_lull", False, False, "main", [], ranking_score=0.60, features={},
        )

        responses = [
            # C01 (u1): shuttle pickup -> rejected!
            {"decision": "reject", "interest_score": 1.0, "reason": "Players walking to pick up shuttle.", "tags": ["shuttle_pickup"], "evidence_refs": ["kf:0"], "boundary_verified": False},
            # C02 (u2): decent rally
            {"decision": "highlight_candidate", "interest_score": 6.0, "reason": "Steady mid-court exchange.", "tags": ["rally"], "evidence_refs": ["kf:0"], "boundary_verified": False},
            # C03 (u3): spectacular smash -> jumps ahead of u2!
            {"decision": "highlight_candidate", "interest_score": 9.6, "reason": "Explosive jump smash and dive save.", "tags": ["smash"], "evidence_refs": ["kf:1"], "boundary_verified": True},
        ]
        seen_headers = []

        def fake_post(url, payload, headers, timeout):
            seen_headers.append(dict(headers))
            idx = len(seen_headers) - 1
            return {"choices": [{"message": {"content": "```json\n" + json.dumps(responses[idx]) + "\n```"}}]}

        def fake_extract(video_path, times_s, **kwargs):
            return [(f"kf:{i}", t, "data:image/jpeg;base64,AAAA") for i, t in enumerate(times_s)]

        cfg = VlmConfig(
            api_url="http://127.0.0.1:11434/v1/chat/completions",
            model="qwen3-vl:8b",
            api_key="SUPER_SECRET_VLM_KEY",
            top_k=3,
            keyframes_per_candidate=3,
            vlm_weight=0.5,
        )
        reranked, report = rerank_candidates_with_vlm(
            Path("dummy.mp4"),
            [u1, u2, u3],
            cfg,
            http_post_json=fake_post,
            keyframe_extractor=fake_extract,
        )
        self.assertEqual(len(reranked), 2)
        self.assertEqual(reranked[0].play_start_s, 60.0)  # u3 promoted above u2!
        self.assertEqual(reranked[1].play_start_s, 30.0)
        self.assertEqual(report["rejected_count"], 1)
        self.assertFalse(reranked[0].features["vlm_review"]["boundary_verified"])
        self.assertEqual(seen_headers[0]["Authorization"], "Bearer SUPER_SECRET_VLM_KEY")
        self.assertNotIn("SUPER_SECRET_VLM_KEY", json.dumps(report))
        self.assertEqual(len(sample_candidate_times(10.0, 20.0, count=4, peak_s=15.0)), 4)


class WorkerUpgradeWiringTests(unittest.TestCase):
    def test_worker_job_spec_and_commands_wire_yoloe_shuttle_audio_batch_and_vlm(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "match.mp4"
            court = root / "court.json"
            detect_dir = root / "detect"
            plays_dir = root / "plays"
            models_dir = root / "models"
            for d in (detect_dir, plays_dir, models_dir):
                d.mkdir()
            video.write_bytes(b"video")
            court.write_text(json.dumps(VALID_COURT))
            pose_pt = models_dir / "yolo11s-pose.pt"
            yoloe_pt = models_dir / "yoloe-11s-seg.pt"
            shuttle_pt = models_dir / "tracknetv3.pt"
            for p in (pose_pt, yoloe_pt, shuttle_pt):
                p.write_bytes(b"weights")

            # Default detail_backend is sam3 (empirically superior recall & latency vs YOLOE).
            default_spec = WorkerJobSpec(
                job_id="job-default",
                court_config=VALID_COURT,
                input_file=video,
                output_tar=root / "default.tar",
            )
            self.assertEqual(default_spec.detail_backend, "sam3")

            spec = WorkerJobSpec(
                job_id="job-upg-1",
                court_config=VALID_COURT,
                input_file=video,
                output_tar=root / "result.tar",
                detail_backend="yoloe",
                shuttle_model=str(shuttle_pt),
                enable_audio=True,
                pose_batch_size=16,
                pose_tensorrt=True,
                video_encoder="h264_nvenc",
                vlm_api_url="http://127.0.0.1:11434/v1/chat/completions",
                vlm_model="qwen3-vl:8b",
                vlm_api_key="SECRET_TOKEN_XYZ",
                vlm_top_k=10,
            )
            self.assertEqual(spec.detail_backend, "yoloe")
            env = spec.to_worker_env(target="windows", device="cuda:0")
            env["HIGHLIGHT_MODELS_DIR"] = str(models_dir)
            cfg = parse_config([], env=env)
            require_local_checkpoints(cfg)

            detect_cmd = build_detect_command(cfg, video_path=video, court_path=court, detect_dir=detect_dir)
            self.assertIn("yoloe", detect_cmd)
            self.assertIn("--yoloe-model", detect_cmd)
            self.assertIn("--shuttle-model", detect_cmd)
            self.assertIn("--batch-size", detect_cmd)
            self.assertIn("--tensorrt", detect_cmd)

            (detect_dir / "match_poses.npz").write_bytes(b"npz")
            (detect_dir / "match_highlights.json").write_text("{}")
            (detect_dir / "match_shuttle.json").write_text("{}")
            plays_cmd = build_plays_command(cfg, video_path=video, court_path=court, detect_dir=detect_dir, plays_dir=plays_dir)
            self.assertIn("--sam-evidence", plays_cmd)
            self.assertIn("--shuttle-evidence", plays_cmd)
            self.assertIn("--video-encoder", plays_cmd)
            self.assertIn("h264_nvenc", plays_cmd)
            self.assertIn("--vlm-api-url", plays_cmd)
            self.assertIn("--vlm-model", plays_cmd)
            self.assertNotIn("SECRET_TOKEN_XYZ", " ".join(plays_cmd))

            # Verify collect_output_files bundles shuttle, audio, and vlm review artifacts.
            (plays_dir / "match_plays.json").write_text(json.dumps({"selected_units": [], "reel": None}))
            (plays_dir / "review.html").write_text("<html></html>")
            (plays_dir / "match_audio.json").write_text("{}")
            (plays_dir / "vlm_review.json").write_text("{}")
            members, summary = collect_output_files(
                video_stem="match", court_path=court, detect_dir=detect_dir, plays_dir=plays_dir
            )
            arcs = {arc for arc, _ in members}
            self.assertIn("detect/match_shuttle.json", arcs)
            self.assertIn("plays/match_audio.json", arcs)
            self.assertIn("plays/vlm_review.json", arcs)
            self.assertEqual(summary["shuttle_json"], "detect/match_shuttle.json")
            self.assertEqual(summary["audio_json"], "plays/match_audio.json")
            self.assertEqual(summary["vlm_review_json"], "plays/vlm_review.json")

    def test_score_units_combines_pose_shuttle_and_audio_without_mutating_verification(self):
        u_quiet = GameUnit(
            "badminton", "motion_candidate", 0.0, 5.0, 0.0, 5.0,
            "motion_lull", "motion_lull", False, False, "main", [],
            features={"motion_seed_score": 0.65},
        )
        u_rich = GameUnit(
            "badminton", "motion_candidate", 10.0, 15.0, 10.0, 15.0,
            "motion_lull", "motion_lull", False, False, "main", [],
            features={"motion_seed_score": 0.65},
        )
        shuttle = {
            "width": 1920, "height": 1080, "net": [[0, 540], [1920, 540]],
            "points": [
                {"frame_index": 300, "time_s": 10.5, "x": 900, "y": 300, "visibility": 1, "confidence": 0.9, "observation_kind": "observed"},
                {"frame_index": 310, "time_s": 10.8, "x": 900, "y": 800, "visibility": 1, "confidence": 0.9, "observation_kind": "observed"},
                {"frame_index": 320, "time_s": 11.1, "x": 900, "y": 280, "visibility": 1, "confidence": 0.9, "observation_kind": "observed"},
            ],
            "hits": [{"frame_index": 310, "time_s": 10.8, "x": 900, "y": 800, "angle_change_deg": 170.0, "speed_before_px_s": 1000.0, "speed_after_px_s": 1600.0, "speed_ratio": 1.6, "is_smash_candidate": True, "confidence": 0.9}],
            "rallies": [],
        }
        audio = {
            "has_audio": True,
            "hits": [{"time_s": 10.8, "strength_z": 9.0, "high_band_energy": 0.5, "is_smash_audio": True}],
            "rally_bursts": [{"start_s": 10.5, "end_s": 13.0, "hit_count": 5, "hits_per_s": 2.0, "peak_strength_z": 9.0, "smash_hit_count": 1}],
            "cheers": [{"start_s": 15.2, "end_s": 16.8, "peak_s": 15.8, "peak_z": 5.2, "mean_z": 4.0}],
        }
        score_units([u_quiet, u_rich], [], shuttle_analysis=shuttle, audio_analysis=audio)
        selected = select_units([u_quiet, u_rich], max_highlights=1, budget_s=20.0)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].play_start_s, 10.0)
        self.assertEqual(selected[0].boundary_status, "estimated")

    def test_shuttle_refinement_dedups_and_trims_dead_time_and_ranks_crisp_rally_above_bloated_clip(self):
        # Reproduce Windows report bugs:
        # 1) Two motion units overlapping the same shuttle rally produced duplicates (395.91, 419.95) x2.
        # 2) Bloated 30s clip with 80% dead-time outscored a crisp 15s full-speed rally.
        samples = []
        for i in range(700):
            t = i * 0.5
            # Crisp active rally at 100..115s, short rally at 208..213s surrounded by dead time (200..207, 214..230).
            active = (100.0 <= t <= 115.0) or (208.0 <= t <= 213.0)
            samples.append({"time_s": t, "energy": 0.9 if active else 0.01})

        u_dup_a = GameUnit(
            "badminton", "motion_candidate", 206.0, 211.0, 206.0, 211.0,
            "motion_lull", "motion_lull", False, False, "main",
            [SportEvent(209.0, "motion_peak", "main", data={"energy": 0.9})],
            features={"motion_seed_score": 0.80},
        )
        u_dup_b = GameUnit(
            "badminton", "motion_candidate", 210.0, 215.0, 210.0, 215.0,
            "motion_lull", "motion_lull", False, False, "main",
            [SportEvent(211.0, "motion_peak", "main", data={"energy": 0.85})],
            features={"motion_seed_score": 0.72},
        )
        shuttle = {
            "width": 1920, "height": 1080, "net": [[0, 540], [1920, 540]],
            "points": [], "hits": [],
            "rallies": [{
                "start_s": 200.0, "end_s": 230.0, "start_frame": 6000, "end_frame": 6900,
                "hit_count": 4, "smash_candidate_count": 1, "net_crossings": 2,
                "observed_points": 30, "interpolated_points": 0, "peak_speed_px_s": 1000.0,
                "path_length_px": 1800.0, "verified": False,
            }],
        }
        refined = refine_motion_units_with_shuttle(
            [u_dup_a, u_dup_b], shuttle, duration_s=350.0, activity_samples=samples
        )
        # Duplicates collapsed to 1 unit AND leading/trailing dead time (200..207, 214..230) trimmed!
        self.assertEqual(len(refined), 1)
        self.assertGreaterEqual(refined[0].play_start_s, 206.5)
        self.assertLessEqual(refined[0].play_end_s, 215.0)

        # Scoring test: crisp 15s full-speed rally must strictly outscore bloated 30s 80%-dead-time clip.
        crisp = GameUnit(
            "badminton", "motion_candidate", 100.0, 115.0, 100.0, 115.0,
            "motion_lull", "motion_lull", False, False, "main", [],
            features={"motion_seed_score": 0.78},
        )
        bloated = GameUnit(
            "badminton", "motion_candidate", 200.0, 230.0, 200.0, 230.0,
            "shuttle_rally_refined", "shuttle_rally_refined", False, False, "main", [],
            features={"motion_seed_score": 0.85},
        )
        score_units([crisp, bloated], [], activity_samples=samples, shuttle_analysis=shuttle)
        self.assertGreater(crisp.ranking_score, bloated.ranking_score)

    def test_shuttle_refinement_applies_pre_post_padding_once_without_double_padding(self):
        # Active play occurs on [20.0, 30.0] (motion-seeded) and [80.0, 90.0] (shuttle-only),
        # inside wider raw TrackNetV3 rallies [15.0, 36.0] and [75.0, 96.0].
        samples = [
            {
                "time_s": i * 0.5,
                "energy": 0.9 if (20.0 <= i * 0.5 <= 30.0 or 80.0 <= i * 0.5 <= 90.0) else 0.01,
            }
            for i in range(240)
        ]
        seeded = GameUnit(
            "badminton", "motion_candidate", 21.0, 29.0, 21.0, 29.0,
            "motion_lull", "motion_lull", False, False, "main",
            [SportEvent(25.0, "motion_peak", "main", data={"energy": 0.9})],
            features={"motion_seed_score": 0.80},
        )
        shuttle = {
            "width": 1920, "height": 1080, "net": [[0, 540], [1920, 540]],
            "points": [], "hits": [],
            "rallies": [
                {
                    "start_s": 15.0, "end_s": 36.0, "start_frame": 450, "end_frame": 1080,
                    "hit_count": 4, "smash_candidate_count": 1, "net_crossings": 3,
                    "observed_points": 40, "interpolated_points": 0, "peak_speed_px_s": 1000.0,
                    "path_length_px": 1800.0, "verified": False,
                },
                {
                    "start_s": 75.0, "end_s": 96.0, "start_frame": 2250, "end_frame": 2880,
                    "hit_count": 4, "smash_candidate_count": 0, "net_crossings": 3,
                    "observed_points": 40, "interpolated_points": 0, "peak_speed_px_s": 900.0,
                    "path_length_px": 1600.0, "verified": False,
                },
            ],
        }
        refined = refine_motion_units_with_shuttle(
            [seeded],
            shuttle,
            duration_s=120.0,
            activity_samples=samples,
            pre_s=1.0,
            post_s=1.2,
        )
        self.assertEqual(len(refined), 2)
        u_seeded, u_shuttle = refined[0], refined[1]

        # play_start_s / play_end_s must capture pure active play; start_s / end_s pad once by pre_s / post_s.
        self.assertAlmostEqual(u_seeded.play_start_s, 20.0, places=2)
        self.assertAlmostEqual(u_seeded.play_end_s, 30.0, places=2)
        self.assertAlmostEqual(u_seeded.start_s, 19.0, places=2)
        self.assertAlmostEqual(u_seeded.end_s, 31.2, places=2)

        self.assertAlmostEqual(u_shuttle.play_start_s, 80.0, places=2)
        self.assertAlmostEqual(u_shuttle.play_end_s, 90.0, places=2)
        self.assertAlmostEqual(u_shuttle.start_s, 79.0, places=2)
        self.assertAlmostEqual(u_shuttle.end_s, 91.2, places=2)

    def test_clip_exporter_falls_back_once_when_encoder_unavailable_and_on_runtime_error(self):
        with self.assertRaises(ValueError):
            ClipExporter("invalid_encoder")

        # 1) Unavailable NVENC falls back to libx264, warns once across 3 clips, and probes once.
        warn_buf = io.StringIO()
        probe_calls: list[tuple[str, str]] = []
        run_cmds: list[list[str]] = []

        def fake_probe(binary: str, encoder: str) -> bool:
            probe_calls.append((binary, encoder))
            return False

        def fake_ok_run(cmd: list[str], check: bool = True) -> None:
            run_cmds.append(list(cmd))

        exporter = ClipExporter(
            "h264_nvenc",
            bundled_ffmpeg="/bundled/ffmpeg",
            system_ffmpeg=None,
            encoder_probe=fake_probe,
            runner=fake_ok_run,
            warn_stream=warn_buf,
        )
        for idx in range(3):
            exporter.cut_clip(Path("in.mp4"), float(idx), float(idx + 5), Path(f"out_{idx}.mp4"))
        self.assertEqual(len(probe_calls), 1)
        self.assertEqual(len(run_cmds), 3)
        self.assertTrue(all("libx264" in cmd and cmd[0] == "/bundled/ffmpeg" for cmd in run_cmds))
        warnings = [line for line in warn_buf.getvalue().splitlines() if "falling back to libx264" in line]
        self.assertEqual(len(warnings), 1)

        # 2) Supported system NVENC fails at runtime -> retries clip 1 with libx264, warns once,
        # and clip 2 goes straight to libx264 without repeating the failed NVENC invocation.
        rt_warn = io.StringIO()
        rt_cmds: list[list[str]] = []

        def fake_failing_nvenc(cmd: list[str], check: bool = True) -> None:
            rt_cmds.append(list(cmd))
            if "h264_nvenc" in cmd:
                raise subprocess.CalledProcessError(8, cmd)

        rt_exporter = ClipExporter(
            "h264_nvenc",
            bundled_ffmpeg="/bundled/ffmpeg",
            system_ffmpeg="/usr/bin/ffmpeg",
            encoder_probe=lambda binary, enc: binary == "/usr/bin/ffmpeg" and enc == "h264_nvenc",
            runner=fake_failing_nvenc,
            warn_stream=rt_warn,
        )
        rt_exporter.cut_clip(Path("in.mp4"), 1.0, 5.0, Path("out1.mp4"))
        rt_exporter.cut_clip(Path("in.mp4"), 6.0, 10.0, Path("out2.mp4"))
        self.assertEqual(len(rt_cmds), 3)
        self.assertEqual(rt_cmds[0][0], "/usr/bin/ffmpeg")
        self.assertIn("h264_nvenc", rt_cmds[0])
        self.assertEqual(rt_cmds[1][0], "/bundled/ffmpeg")
        self.assertIn("libx264", rt_cmds[1])
        self.assertEqual(rt_cmds[2][0], "/bundled/ffmpeg")
        self.assertIn("libx264", rt_cmds[2])
        rt_warnings = [line for line in rt_warn.getvalue().splitlines() if "retrying clip with libx264" in line]
        self.assertEqual(len(rt_warnings), 1)

        # 3) Opposite case: when NVENC succeeds, no fallback and no warning are emitted.
        ok_warn = io.StringIO()
        ok_cmds: list[list[str]] = []
        ok_exporter = ClipExporter(
            "h264_nvenc",
            bundled_ffmpeg="/bundled/ffmpeg",
            system_ffmpeg="/usr/bin/ffmpeg",
            encoder_probe=lambda binary, enc: binary == "/usr/bin/ffmpeg" and enc == "h264_nvenc",
            runner=lambda cmd, check=True: ok_cmds.append(list(cmd)),
            warn_stream=ok_warn,
        )
        ok_exporter.cut_clip(Path("in.mp4"), 1.0, 5.0, Path("ok.mp4"))
        self.assertEqual(len(ok_cmds), 1)
        self.assertIn("h264_nvenc", ok_cmds[0])
        self.assertEqual(ok_warn.getvalue(), "")
        self.assertEqual(exporter.resolved_encoder, "libx264")
        self.assertEqual(rt_exporter.resolved_encoder, "libx264")
        self.assertEqual(ok_exporter.resolved_encoder, "h264_nvenc")

    def test_run_job_auto_discovers_tracknetv3_and_respects_opt_out(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "yolo11s-pose.pt").write_bytes(b"pose")
            (models_dir / "sam3.pt").write_bytes(b"sam3")
            video = root / "match.mp4"
            video.write_bytes(b"mp4")
            court = root / "court.json"
            court.write_text(json.dumps(VALID_COURT))
            base_args = [
                "--input-file", str(video),
                "--court-file", str(court),
                "--output-dir", str(root / "out"),
            ]
            env = {"HIGHLIGHT_MODELS_DIR": str(models_dir)}

            # 1) No tracknetv3.pt present -> shuttle_model stays None.
            cfg_absent = parse_config(base_args, env=env)
            self.assertIsNone(cfg_absent.shuttle_model)

            # 2) Present models/tracknetv3.pt -> auto-discovered without needing SHUTTLE_MODEL env.
            tracknet = models_dir / "tracknetv3.pt"
            tracknet.write_bytes(b"tracknet")
            cfg_auto = parse_config(base_args, env=env)
            self.assertEqual(cfg_auto.shuttle_model, tracknet)

            # 3) Explicit opt-out via --no-shuttle or SHUTTLE_MODEL=none disables TrackNetV3.
            cfg_flag_off = parse_config([*base_args, "--no-shuttle"], env=env)
            self.assertIsNone(cfg_flag_off.shuttle_model)
            cfg_env_off = parse_config(base_args, env={**env, "SHUTTLE_MODEL": "none"})
            self.assertIsNone(cfg_env_off.shuttle_model)

    def test_write_json_atomic_replaces_cleanly_and_preserves_existing_file_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "nested" / "cache.json"
            write_json_atomic(target, {"version": 1, "items": [1, 2]})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"version": 1, "items": [1, 2]})
            self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["cache.json"])

            # Idempotent overwrite converges cleanly to the new payload with no temp leftovers.
            write_json_atomic(target, {"version": 2, "label": "배드민턴"}, ensure_ascii=False)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"version": 2, "label": "배드민턴"})
            self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["cache.json"])

            # Serialization failure (NaN rejected by allow_nan=False) preserves existing file and leaves no .tmp file.
            with self.assertRaises(ValueError):
                write_json_atomic(target, {"bad": float("nan")})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"version": 2, "label": "배드민턴"})
            self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["cache.json"])

    def test_asymmetric_tail_trim_and_shuttle_hit_clamp_cut_post_rally_walking(self):
        # 10 Hz samples with 3 distinct energy levels:
        # dead time (0.15), walking/serve-prep (0.80), active rally (2.20).
        # Rally 1 [10.0..18.0]: serve prep [10.0..11.0] (0.80), active play [11.0..18.0] (2.20),
        #   followed by post-rally walking [18.1..24.0] (0.80 with one single-frame spike 1.35 at 21.0s)
        #   and late shuttle-toss hits at 22.0s.
        # Rally 2 [90.0..98.0]: active play [90.0..98.0] (2.20) with shuttle hits ending at 97.5s,
        #   followed by energetic side-change walking [98.1..103.0] (1.80) with NO shuttle hits.
        samples = []
        for i in range(1500):  # 0.0 .. 149.9s at 10 Hz
            t = round(i * 0.1, 2)
            if 10.0 <= t < 11.0:
                energy = 0.80
            elif 11.0 <= t <= 18.0:
                energy = 2.20
            elif 18.0 < t <= 24.0:
                energy = 1.35 if abs(t - 21.0) < 0.05 else 0.80
            elif 90.0 <= t <= 98.0:
                energy = 2.20
            elif 98.0 < t <= 103.0:
                energy = 1.80
            elif 40.0 <= t <= 58.0:
                # Extra background rallies so p35 sits in dead/walking and p60 sits above walking (~0.80).
                energy = 2.10 if (int(t) % 2 == 0) else 0.90
            else:
                energy = 0.15 if (i % 2 == 0) else 0.55
            samples.append({"time_s": t, "energy": energy})

        u1 = GameUnit(
            "badminton", "motion_candidate", 10.5, 22.0, 10.5, 22.0,
            "local_motion_lull", "local_motion_lull", False, False, "main",
            [SportEvent(15.0, "motion_peak", "main", data={"energy": 2.2})],
            features={"motion_seed_score": 0.82},
        )
        u2 = GameUnit(
            "badminton", "motion_candidate", 90.5, 102.0, 90.5, 102.0,
            "local_motion_lull", "local_motion_lull", False, False, "main",
            [SportEvent(94.0, "motion_peak", "main", data={"energy": 2.2})],
            features={"motion_seed_score": 0.80},
        )
        shuttle = {
            "width": 1920, "height": 1080, "net": [[0, 540], [1920, 540]],
            "points": [],
            "hits": [
                {"time_s": 12.0}, {"time_s": 14.5}, {"time_s": 17.5},
                {"time_s": 22.0},  # bogus shuttle toss while walking back
                {"time_s": 91.0}, {"time_s": 94.0}, {"time_s": 97.5},
            ],
            "rallies": [
                {
                    "start_s": 9.0, "end_s": 25.0, "start_frame": 270, "end_frame": 750,
                    "hit_count": 4, "smash_candidate_count": 1, "net_crossings": 3,
                    "observed_points": 40, "interpolated_points": 0, "peak_speed_px_s": 1000.0,
                    "path_length_px": 1800.0, "verified": False,
                },
                {
                    "start_s": 89.0, "end_s": 104.0, "start_frame": 2670, "end_frame": 3120,
                    "hit_count": 3, "smash_candidate_count": 1, "net_crossings": 2,
                    "observed_points": 40, "interpolated_points": 0, "peak_speed_px_s": 1000.0,
                    "path_length_px": 1800.0, "verified": False,
                },
            ],
        }
        refined = refine_motion_units_with_shuttle(
            [u1, u2], shuttle, duration_s=150.0, activity_samples=samples
        )
        self.assertEqual(len(refined), 2)
        r1, r2 = refined[0], refined[1]

        # Rally 1: serve prep at 10.0s is preserved, while 18.1..24.0s walking tail (and 21.0s spike) is trimmed.
        self.assertLessEqual(r1.play_start_s, 10.5)
        self.assertGreaterEqual(r1.play_end_s, 17.8)
        self.assertLessEqual(r1.play_end_s, 19.0)
        # Tighter default padding (0.65s pre, 0.75s post).
        self.assertAlmostEqual(r1.start_s, r1.play_start_s - 0.65, places=2)
        self.assertAlmostEqual(r1.end_s, r1.play_end_s + 0.75, places=2)

        # Rally 2: energetic no-hit side-change walking (98.1..103.0s) is clamped near last shuttle hit (97.5s).
        self.assertGreaterEqual(r2.play_end_s, 97.5)
        self.assertLessEqual(r2.play_end_s, 99.0)
        self.assertEqual(r1.boundary_status, "estimated")
        self.assertEqual(r2.boundary_status, "estimated")

    def test_marathon_context_limit_extends_only_when_rally_continues(self):
        # 10 Hz samples:
        # Marathon rally [10.0..36.0] (2.20 energy) truncated at 28.0s by context_limit inside a huge 120s shuttle blob.
        # Ended rally [60.0..71.0] (2.20 energy) with context_limit at 74.0s, followed by dead time [71.5..85.0] (0.15)
        # and a separate rally [86.0..95.0] (2.20).
        samples = []
        for i in range(1400):
            t = round(i * 0.1, 2)
            if 10.0 <= t <= 36.0:
                energy = 2.20
            elif 60.0 <= t <= 71.0:
                energy = 2.20
            elif 86.0 <= t <= 95.0:
                energy = 2.20
            else:
                energy = 0.15
            samples.append({"time_s": t, "energy": energy})

        marathon = GameUnit(
            "badminton", "motion_candidate", 10.0, 28.0, 10.0, 28.0,
            "local_motion_lull", "context_limit", False, False, "main",
            [
                SportEvent(14.0, "motion_peak", "main", data={"energy": 2.2}),
                SportEvent(20.0, "motion_peak", "main", data={"energy": 2.2}),
            ],
            features={"motion_seed_score": 0.90},
        )
        already_ended = GameUnit(
            "badminton", "motion_candidate", 60.0, 74.0, 60.0, 74.0,
            "local_motion_lull", "context_limit", False, False, "main",
            [SportEvent(66.0, "motion_peak", "main", data={"energy": 2.2})],
            features={"motion_seed_score": 0.85},
        )
        shuttle = {
            "width": 1920, "height": 1080, "net": [[0, 540], [1920, 540]],
            "points": [], "hits": [],
            "rallies": [{
                "start_s": 5.0, "end_s": 115.0, "start_frame": 150, "end_frame": 3450,
                "hit_count": 40, "smash_candidate_count": 3, "net_crossings": 20,
                "observed_points": 400, "interpolated_points": 0, "peak_speed_px_s": 1200.0,
                "path_length_px": 15000.0, "verified": False,
            }],
        }
        refined = refine_motion_units_with_shuttle(
            [marathon, already_ended], shuttle, duration_s=140.0, activity_samples=samples
        )
        self.assertEqual(len(refined), 2)
        m_out, e_out = refined[0], refined[1]

        # Marathon rally extends cleanly past 28s to ~36s without falsely verifying the boundary.
        self.assertGreaterEqual(m_out.play_end_s, 35.5)
        self.assertLessEqual(m_out.play_end_s, 37.0)
        self.assertEqual(m_out.end_reason, "marathon_pose_continuation")
        self.assertFalse(m_out.end_verified)
        self.assertTrue(m_out.features.get("marathon_extended"))

        # Opposite case: already-ended context_limit unit does NOT extend into the 86s rally and trims dead tail.
        self.assertLessEqual(e_out.play_end_s, 72.5)
        self.assertFalse(e_out.features.get("marathon_extended"))

    def test_plays_cli_rejects_negative_pre_or_post_seconds(self):
        from contextlib import redirect_stderr
        from worker.highlight import plays as plays_mod

        for bad_flag, bad_val in (("--pre-seconds", "-0.1"), ("--post-seconds", "-1")):
            buf = io.StringIO()
            with redirect_stderr(buf), self.assertRaises(SystemExit):
                plays_mod.main([
                    "dummy.mp4", "--sport", "badminton", "--motion-seeds",
                    "--poses", "p.npz", "--court", "c.json", bad_flag, bad_val,
                ])
            self.assertNotIn("unrecognized arguments", buf.getvalue())
            self.assertIn("nonnegative", buf.getvalue())

    def test_plays_debug_overlay_exports_only_selected_clips_and_respects_opt_in(self):
        from contextlib import redirect_stderr
        import cv2
        from worker.highlight import plays as plays_mod
        from worker.highlight.pose import FramePoses, file_identity, save_poses

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "match.mp4"
            width, height, fps, n_frames = 320, 240, 30.0, 120  # 4.0s synthetic match
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            for f in range(n_frames):
                frame = np.full((height, width, 3), 40, dtype=np.uint8)
                cv2.rectangle(frame, (30, 30), (290, 210), (70, 110, 70), 2)
                writer.write(frame)
            writer.release()

            court = root / "court.json"
            court.write_text(json.dumps({
                "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
                "net": [[0.1, 0.5], [0.9, 0.5]],
                "normalized": True,
            }))

            # Poses: Track 1 inside court + Track 2 outside court (bystander).
            sampled = []
            for f in range(0, n_frames, 2):
                t = f / fps
                k1 = np.zeros((17, 3), dtype=np.float32)
                k1[:, 2] = 0.9
                cx = 160.0 + (20.0 * np.sin(t * 6.0) if 1.0 <= t <= 3.0 else 0.0)
                k1[5] = [cx - 10, 100, 0.9]
                k1[6] = [cx + 10, 100, 0.9]
                k1[11] = [cx - 8, 140, 0.9]
                k1[12] = [cx + 8, 140, 0.9]
                k1[15] = [cx - 8, 180, 0.9]
                k1[16] = [cx + 8, 180, 0.9]
                k2 = k1.copy()
                k2[:, 0] = 10.0  # outside court (x=10 < 32)
                fp = FramePoses(
                    track_ids=np.array([1, 2], dtype=np.int32),
                    boxes=np.array([[cx - 20, 80, cx + 20, 185], [2, 80, 20, 185]], dtype=np.float32),
                    scores=np.array([0.95, 0.90], dtype=np.float32),
                    keypoints=np.stack([k1, k2], axis=0),
                )
                sampled.append((f, t, fp))
            poses_path = root / "match_poses.npz"
            save_poses(poses_path, sampled, {
                "video": str(video.resolve()),
                "source_identity": file_identity(video),
                "width": width,
                "height": height,
                "fps": fps,
                "frames": n_frames,
            })

            events_path = root / "events.json"
            events_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "sport": "badminton",
                "events": [
                    {"time_s": 1.0, "kind": "serve", "verified": True},
                    {"time_s": 3.0, "kind": "shuttle_landed", "verified": True},
                ],
            }))

            shuttle_path = root / "shuttle.json"
            shuttle_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "source_identity": file_identity(video),
                "width": width,
                "height": height,
                "fps": fps,
                "frames": n_frames,
                "net": [[32, 120], [288, 120]],
                "points": [
                    {"frame_index": 36, "time_s": 1.2, "x": 120, "y": 80, "visibility": 1, "confidence": 0.9, "observation_kind": "observed"},
                    {"frame_index": 45, "time_s": 1.5, "x": 160, "y": 140, "visibility": 1, "confidence": 0.8, "observation_kind": "interpolated"},
                    {"frame_index": 54, "time_s": 1.8, "x": 200, "y": 90, "visibility": 1, "confidence": 0.9, "observation_kind": "observed"},
                ],
                "hits": [
                    {"frame_index": 45, "time_s": 1.5, "x": 160, "y": 140, "angle_change_deg": 165.0, "speed_before_px_s": 500.0, "speed_after_px_s": 900.0, "speed_ratio": 1.8, "is_smash_candidate": True, "confidence": 0.9},
                ],
                "rallies": [],
                "summary": {"hit_count": 1},
            }))

            audio_path = root / "audio.json"
            audio_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "source_identity": file_identity(video),
                "has_audio": True,
                "hits": [{"time_s": 1.5, "strength_z": 8.0, "high_band_energy": 0.5, "is_smash_audio": True}],
                "rally_bursts": [],
                "cheers": [{"start_s": 3.0, "end_s": 3.8, "peak_s": 3.4, "peak_z": 4.2, "mean_z": 3.5}],
                "summary": {"hit_count": 1, "smash_count": 1, "cheer_count": 1},
            }))

            # 1) Guard: --debug-overlay requires clip export (--no-clips rejected).
            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit):
                plays_mod.main([
                    str(video), "--sport", "badminton", "--events", str(events_path),
                    "--poses", str(poses_path), "--court", str(court),
                    "--no-audio", "--no-clips", "--debug-overlay",
                ])
            self.assertNotIn("unrecognized arguments", err_buf.getvalue())

            # 2) Opposite case: without --debug-overlay, NO *_debug.mp4 files are produced.
            out_plain = root / "out_plain"
            plays_mod.main([
                str(video), "--sport", "badminton", "--events", str(events_path),
                "--poses", str(poses_path), "--court", str(court),
                "--shuttle-evidence", str(shuttle_path), "--audio-evidence", str(audio_path),
                "--out-dir", str(out_plain), "--reel",
            ])
            plain_report = json.loads((out_plain / "match_plays.json").read_text())
            self.assertEqual(len(plain_report["selected_units"]), 1)
            self.assertIsNone(plain_report["debug_reel"])
            self.assertNotIn("debug_clip", plain_report["selected_units"][0])
            self.assertEqual(list(out_plain.rglob("*_debug.mp4")), [])
            self.assertEqual(list(out_plain.rglob("*.concat.txt")), [])

            # 3) Opt-in --debug-overlay renders decodable debug clip + debug reel and links review.html.
            out_dbg = root / "out_dbg"
            plays_mod.main([
                str(video), "--sport", "badminton", "--events", str(events_path),
                "--poses", str(poses_path), "--court", str(court),
                "--shuttle-evidence", str(shuttle_path), "--audio-evidence", str(audio_path),
                "--out-dir", str(out_dbg), "--reel", "--debug-overlay",
            ])
            dbg_report = json.loads((out_dbg / "match_plays.json").read_text())
            self.assertEqual(dbg_report["video_encoder_actual"], "libx264")
            self.assertEqual(dbg_report["debug_reel"], "match_plays_debug.mp4")
            dbg_clip_name = dbg_report["selected_units"][0]["debug_clip"]
            self.assertTrue(dbg_clip_name.endswith("_debug.mp4"))
            dbg_clip_path = out_dbg / dbg_clip_name
            dbg_reel_path = out_dbg / "match_plays_debug.mp4"
            self.assertTrue(dbg_clip_path.is_file() and dbg_clip_path.stat().st_size > 1000)
            self.assertTrue(dbg_reel_path.is_file() and dbg_reel_path.stat().st_size > 1000)
            review_html = (out_dbg / "review.html").read_text()
            self.assertIn(dbg_clip_name, review_html)

            # Verify exported debug MP4 is decodable and actually drew overlay pixels (differs from plain flat gray).
            cap = cv2.VideoCapture(str(dbg_clip_path))
            try:
                self.assertTrue(cap.isOpened())
                ok, first_frame = cap.read()
                self.assertTrue(ok)
                self.assertGreater(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 10)
                self.assertGreater(float(first_frame.std()), 15.0)
            finally:
                cap.release()

    def test_plays_exports_wider_candidate_pool_under_clips_dir_and_packages_manifest(self):
        import cv2
        from worker.highlight import plays as plays_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "match.mp4"
            width, height, fps, n_frames = 160, 120, 15.0, 180  # 12.0s synthetic match with 5 rallies
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            for _ in range(n_frames):
                writer.write(np.full((height, width, 3), 60, dtype=np.uint8))
            writer.release()

            # 5 distinct verified rallies in a 12s match; recommend only top 2, but export wider pool (all 5).
            events_path = root / "events.json"
            events_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "sport": "badminton",
                "events": [
                    {"time_s": 0.5, "kind": "serve", "verified": True},
                    {"time_s": 2.0, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 2.6, "kind": "serve", "verified": True},
                    {"time_s": 4.2, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 4.8, "kind": "serve", "verified": True},
                    {"time_s": 6.4, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 7.0, "kind": "serve", "verified": True},
                    {"time_s": 8.6, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 9.2, "kind": "serve", "verified": True},
                    {"time_s": 11.2, "kind": "shuttle_landed", "verified": True},
                ],
            }))

            out_dir = root / "plays"
            plays_mod.main([
                str(video), "--sport", "badminton", "--events", str(events_path),
                "--no-audio", "--max-highlights", "2", "--highlight-budget", "60",
                "--out-dir", str(out_dir), "--reel",
            ])
            report = json.loads((out_dir / "match_plays.json").read_text())

            # Recommended subset = 2, while candidate_clips pool exports ALL 5 clips under plays/clips/.
            self.assertEqual(len(report["selected_units"]), 2)
            self.assertEqual(len(report["candidate_clips"]), 5)
            self.assertEqual(sum(1 for c in report["candidate_clips"] if c["recommended"]), 2)
            self.assertEqual(report["selection_policy"]["recommended_count"], 2)
            self.assertEqual(report["selection_policy"]["exported_candidate_count"], 5)
            for cand in report["candidate_clips"]:
                self.assertTrue(cand["clip"].startswith("clips/"))
                self.assertTrue((out_dir / cand["clip"]).is_file())
            self.assertTrue((out_dir / report["reel"]).is_file())

            # collect_output_files preserves plays/clips/... paths and exposes compact candidate metadata.
            detect_dir = root / "detect"
            detect_dir.mkdir()
            (detect_dir / "match_poses.npz").write_bytes(b"npz")
            (detect_dir / "match_highlights.json").write_text("{}")
            court_path = root / "court.json"
            court_path.write_text(json.dumps(VALID_COURT))
            members, summary = collect_output_files(
                video_stem="match", court_path=court_path, detect_dir=detect_dir, plays_dir=out_dir
            )
            arcs = {arc for arc, _ in members}
            self.assertEqual(summary["selected_unit_count"], 2)
            self.assertEqual(summary["candidate_clip_count"], 5)
            self.assertEqual(len(summary["clips"]), 2)
            self.assertEqual(len(summary["candidate_clips"]), 5)
            for cand_meta in summary["candidate_clips"]:
                self.assertTrue(cand_meta["path"].startswith("plays/clips/"))
                self.assertIn(cand_meta["path"], arcs)

            # Opposite case: --max-candidate-clips -1 exports ONLY recommended clips.
            out_min = root / "plays_min"
            plays_mod.main([
                str(video), "--sport", "badminton", "--events", str(events_path),
                "--no-audio", "--max-highlights", "2", "--highlight-budget", "60",
                "--max-candidate-clips", "-1", "--out-dir", str(out_min),
            ])
            min_report = json.loads((out_min / "match_plays.json").read_text())
            self.assertEqual(len(min_report["selected_units"]), 2)
            self.assertEqual(len(min_report["candidate_clips"]), 2)
            self.assertEqual(min_report["candidate_clips"][0]["id"], "c001")
            self.assertIn("_clip001_", min_report["candidate_clips"][0]["clip"])

    def test_local_dispatcher_parity_for_tracknetv3_auto_discovery_and_none_opt_out(self):
        from worker.dispatch import LocalWorkerDispatcher

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "yolo11s-pose.pt").write_bytes(b"pose")
            (models_dir / "sam3.pt").write_bytes(b"sam")
            tracknet = models_dir / "tracknetv3.pt"
            tracknet.write_bytes(b"tracknet")
            video = root / "match.mp4"
            video.write_bytes(b"video")

            def run_and_capture(spec: WorkerJobSpec) -> list[list[str]]:
                cmds: list[list[str]] = []

                def fake_runner(cmd: list[str]) -> None:
                    cmds.append(list(cmd))
                    out_dir = Path(cmd[cmd.index("--out-dir") + 1])
                    if cmd[2] == "worker.highlight.detect":
                        (out_dir / "match_poses.npz").write_bytes(b"npz")
                        (out_dir / "match_highlights.json").write_text("{}")
                    elif cmd[2] == "worker.highlight.plays":
                        (out_dir / "match_plays.json").write_text(json.dumps({"selected_units": [], "reel": None}))
                        (out_dir / "review.html").write_text("<html></html>")

                dispatcher = LocalWorkerDispatcher(
                    device="mps", models_dir=models_dir, command_runner=fake_runner, verify_checkpoints=True
                )
                dispatcher.submit(spec)
                return cmds

            # 1) Unset shuttle_model auto-discovers models/tracknetv3.pt just like remote parse_config().
            spec_auto = WorkerJobSpec(
                job_id="local-auto-shuttle",
                court_config=VALID_COURT,
                input_file=video,
                output_tar=root / "auto.tar",
            )
            auto_cmds = run_and_capture(spec_auto)
            detect_cmd = next(c for c in auto_cmds if c[2] == "worker.highlight.detect")
            self.assertIn("--shuttle-model", detect_cmd)
            self.assertIn(str(tracknet), detect_cmd)

            # 2) Explicit shuttle_model="none" disables TrackNetV3 cleanly without FileNotFoundError.
            spec_none = WorkerJobSpec(
                job_id="local-no-shuttle",
                court_config=VALID_COURT,
                input_file=video,
                output_tar=root / "none.tar",
                shuttle_model="none",
            )
            none_cmds = run_and_capture(spec_none)
            detect_none = next(c for c in none_cmds if c[2] == "worker.highlight.detect")
            self.assertNotIn("--shuttle-model", detect_none)

            # 3) WorkerJobSpec rejects invalid negative limits at dispatch boundary.
            for bad_kwargs in (
                {"max_highlights": -1},
                {"highlight_budget": -5.0},
                {"max_candidate_clips": -2},
            ):
                with self.assertRaises(ValueError):
                    WorkerJobSpec(
                        job_id="bad-limits",
                        court_config=VALID_COURT,
                        input_file=video,
                        output_tar=root / "bad.tar",
                        **bad_kwargs,
                    )

    def test_pose_only_tail_trim_and_marathon_extension_run_without_shuttle_rallies(self):
        # 60s match: rally 1 at [5..15s] with 5s walking tail [15..20s];
        # marathon rally 2 at [25..52s] initially cut at 45s by context_limit.
        samples = []
        for i in range(600):
            t = i * 0.1
            if 5.0 <= t <= 15.0 or 25.0 <= t <= 51.0:
                energy = 0.85
            elif 15.0 < t <= 20.0:
                energy = 0.18  # low walking tail
            else:
                energy = 0.02
            samples.append({"time_s": t, "energy": energy})

        u_tail = GameUnit(
            "badminton", "motion_candidate", 5.0, 20.0, 4.0, 21.0,
            "local_motion_lull", "local_motion_lull", False, False, "main",
            [SportEvent(10.0, "motion_peak", "main", data={"energy": 0.9})],
            features={"motion_seed_score": 0.8},
        )
        u_marathon = GameUnit(
            "badminton", "motion_candidate", 25.0, 45.0, 24.0, 46.0,
            "local_motion_lull", "context_limit", False, False, "main",
            [SportEvent(35.0, "motion_peak", "main", data={"energy": 0.9})],
            features={"motion_seed_score": 0.85},
        )

        # Even with shuttle_analysis=None (TrackNetV3 disabled), tail trim & marathon extension still run!
        refined = refine_motion_units_with_shuttle(
            [u_tail, u_marathon],
            None,
            duration_s=60.0,
            activity_samples=samples,
            pre_s=0.65,
            post_s=0.75,
        )
        self.assertLessEqual(refined[0].play_end_s, 16.0)
        self.assertAlmostEqual(refined[0].start_s, refined[0].play_start_s - 0.65, places=2)
        self.assertGreaterEqual(refined[1].play_end_s, 50.0)
        self.assertTrue(refined[1].features.get("marathon_extended"))
        self.assertEqual(refined[1].end_reason, "marathon_pose_continuation")

        # When shuttle hits exist ONLY early in a marathon rally (missed late hits), extension must not be undone.
        u_marathon2 = GameUnit(
            "badminton", "motion_candidate", 25.0, 45.0, 24.0, 46.0,
            "local_motion_lull", "context_limit", False, False, "main",
            [SportEvent(35.0, "motion_peak", "main", data={"energy": 0.9})],
            features={"motion_seed_score": 0.85},
        )
        shuttle_early_hits = {
            "rallies": [],
            "hits": [{"time_s": 28.0}, {"time_s": 33.0}, {"time_s": 37.0}],
        }
        refined2 = refine_motion_units_with_shuttle(
            [u_marathon2],
            shuttle_early_hits,
            duration_s=60.0,
            activity_samples=samples,
            pre_s=0.65,
            post_s=0.75,
        )
        self.assertGreaterEqual(refined2[0].play_end_s, 50.0)
        self.assertTrue(refined2[0].features.get("marathon_extended"))

    def test_debug_overlay_passes_score_rank_not_chronological_seq_and_packaging_rejects_traversal(self):
        import cv2
        from worker.highlight import plays as plays_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "match.mp4"
            width, height, fps, n_frames = 160, 120, 15.0, 180  # 12s
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            for _ in range(n_frames):
                writer.write(np.full((height, width, 3), 50, dtype=np.uint8))
            writer.release()

            # Rally 1 (short 1.5s) vs Rally 2 (long 5.0s -> higher score, rank #1!)
            events_path = root / "events.json"
            events_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "sport": "badminton",
                "events": [
                    {"time_s": 1.0, "kind": "serve", "verified": True},
                    {"time_s": 2.5, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 4.0, "kind": "serve", "verified": True},
                    {"time_s": 9.0, "kind": "shuttle_landed", "verified": True},
                ],
            }))

            recorded_ranks: list[int] = []
            orig_render = plays_mod.DebugOverlayRenderer.render_unit

            def spy_render(self_renderer, unit, destination, *, rank):
                recorded_ranks.append(rank)
                return orig_render(self_renderer, unit, destination, rank=rank)

            out_dir = root / "plays"
            # Select BOTH rallies so chronological index of Rally 1 is rec_seq=1 while its score rank is #2!
            with patch.object(plays_mod.DebugOverlayRenderer, "render_unit", new=spy_render):
                plays_mod.main([
                    str(video), "--sport", "badminton", "--events", str(events_path),
                    "--no-audio", "--max-highlights", "2", "--highlight-budget", "60",
                    "--out-dir", str(out_dir), "--reel", "--debug-overlay",
                ])
            report = json.loads((out_dir / "match_plays.json").read_text())
            expected_ranks = [u["rank"] for u in report["selected_units"]]
            self.assertEqual(expected_ranks, [2, 1])
            self.assertEqual(recorded_ranks, [2, 1])
            self.assertEqual(list(out_dir.rglob("*.concat.txt")), [])

            # collect_output_files must reject path-traversal clip entries in plays.json.
            bad_plays = root / "bad_plays"
            bad_plays.mkdir()
            (bad_plays / "review.html").write_text("<html></html>")
            (bad_plays / "match_plays.json").write_text(json.dumps({
                "selected_units": [{"id": "c001", "clip": "../escape.mp4"}],
                "reel": None,
            }))
            detect_dir = root / "detect"
            detect_dir.mkdir()
            (detect_dir / "match_poses.npz").write_bytes(b"npz")
            (detect_dir / "match_highlights.json").write_text("{}")
            court_path = root / "court.json"
            court_path.write_text(json.dumps(VALID_COURT))
            with self.assertRaises(ValueError):
                collect_output_files(
                    video_stem="match", court_path=court_path, detect_dir=detect_dir, plays_dir=bad_plays
                )

    def test_shuttle_auto_stride_interpolation_and_fast_heatmap_peak_parity(self):
        from worker.highlight.shuttle import resolve_shuttle_stride

        # 1) Auto stride targets ~30fps: 30fps -> 1, 60fps -> 2, 120fps -> 4; explicit overrides preserved.
        self.assertEqual(resolve_shuttle_stride(30.0, 0), 1)
        self.assertEqual(resolve_shuttle_stride(29.97, 0), 1)
        self.assertEqual(resolve_shuttle_stride(59.87, 0), 2)
        self.assertEqual(resolve_shuttle_stride(60.0, 0), 2)
        self.assertEqual(resolve_shuttle_stride(120.0, 0), 4)
        self.assertEqual(resolve_shuttle_stride(60.0, 1), 1)
        self.assertEqual(resolve_shuttle_stride(30.0, 3), 3)
        with self.assertRaises(ValueError):
            resolve_shuttle_stride(60.0, -1)

        # 2) Stride-aware interpolation: stride=2 adjacent frames (0, 2, 4) must NOT invent odd frames,
        # while a 1-step gap (4 -> 8) fills frame 6 and a 5-step gap (8 -> 20) stays unfilled.
        obs = [
            ShuttlePoint(0, 0.0, 100.0, 100.0, 1, 0.9, "observed"),
            ShuttlePoint(2, 2 / 60.0, 120.0, 110.0, 1, 0.9, "observed"),
            ShuttlePoint(4, 4 / 60.0, 140.0, 120.0, 1, 0.9, "observed"),
            ShuttlePoint(8, 8 / 60.0, 180.0, 140.0, 1, 0.9, "observed"),
            ShuttlePoint(20, 20 / 60.0, 300.0, 200.0, 1, 0.9, "observed"),
        ]
        filled = interpolate_short_gaps(obs, max_gap_frames=4, fps=30.0, stride=2)
        interp = [p for p in filled if p.observation_kind == "interpolated"]
        self.assertEqual([p.frame_index for p in interp], [6])
        self.assertAlmostEqual(interp[0].x, 160.0, places=2)
        self.assertAlmostEqual(interp[0].y, 130.0, places=2)

        # 3) Fast connected-component peak extraction selects the brighter blob and exact weighted centroid.
        hm = np.zeros((288, 512), dtype=np.float32)
        # Smaller decoy blob around (50, 50) peak 0.72
        hm[49:52, 49:52] = 0.72
        # Brighter true blob around (120, 200) with asymmetric weights
        hm[120, 200] = 0.95
        hm[120, 201] = 0.65
        hm[121, 200] = 0.55
        found, x, y, conf = extract_heatmap_peak(hm, src_width=1920, src_height=1080, threshold=0.5)
        self.assertTrue(found)
        self.assertAlmostEqual(conf, 0.95, places=4)
        exp_cx = (200 * 0.95 + 201 * 0.65 + 200 * 0.55) / (0.95 + 0.65 + 0.55)
        exp_cy = (120 * 0.95 + 120 * 0.65 + 121 * 0.55) / (0.95 + 0.65 + 0.55)
        self.assertAlmostEqual(x, (exp_cx + 0.5) * (1920 / 512), places=3)
        self.assertAlmostEqual(y, (exp_cy + 0.5) * (1080 / 288), places=3)

    def test_clip_exporter_thread_safe_and_parallel_plays_export_preserves_order(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import cv2
        from worker.highlight import plays as plays_mod
        from worker.highlight.patterns import export_clips, recommended_export_workers

        # 1) Recommended worker count scales deterministically by CPU count and encoder type.
        with patch("os.cpu_count", return_value=12):
            self.assertEqual(recommended_export_workers("libx264", 1), 1)
            self.assertEqual(recommended_export_workers("libx264", 20), 4)
            self.assertEqual(recommended_export_workers("libx264", 2), 2)
            self.assertEqual(recommended_export_workers("h264_nvenc", 20), 2)
            self.assertEqual(recommended_export_workers("h264_videotoolbox", 20), 2)
        with patch("os.cpu_count", return_value=2):
            self.assertEqual(recommended_export_workers("libx264", 20), 1)

        # 2) Concurrent runtime NVENC failures warn once and settle cleanly to libx264.
        warn_buf = io.StringIO()
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str], check: bool = True) -> None:
            calls.append(list(cmd))
            if "h264_nvenc" in cmd:
                raise subprocess.CalledProcessError(1, cmd)

        exporter = ClipExporter(
            "h264_nvenc",
            bundled_ffmpeg="/bundled/ffmpeg",
            system_ffmpeg="/usr/bin/ffmpeg",
            encoder_probe=lambda b, e: b == "/usr/bin/ffmpeg" and e == "h264_nvenc",
            runner=fake_runner,
            warn_stream=warn_buf,
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(exporter.cut_clip, Path("in.mp4"), float(i), float(i + 2), Path(f"out_{i}.mp4"))
                for i in range(6)
            ]
            for f in futs:
                f.result()
        self.assertEqual(exporter.resolved_encoder, "libx264")
        rt_warnings = [ln for ln in warn_buf.getvalue().splitlines() if "retrying clip with libx264" in ln]
        self.assertEqual(len(rt_warnings), 1)

        # 3) export_clips propagates failures cleanly and cancels unstarted jobs.
        started_clips: list[str] = []
        started_lock = threading.Lock()
        gate = threading.Event()

        def failing_runner(cmd: list[str], check: bool = True) -> None:
            out_name = Path(cmd[-1]).name
            with started_lock:
                started_clips.append(out_name)
            if out_name == "fail_1.mp4":
                gate.set()
                raise subprocess.CalledProcessError(1, cmd)
            gate.wait(timeout=2.0)

        fail_exporter = ClipExporter(
            "libx264",
            bundled_ffmpeg="/bundled/ffmpeg",
            system_ffmpeg=None,
            runner=failing_runner,
        )
        jobs = [(Path("in.mp4"), float(i), float(i + 1), Path(f"fail_{i}.mp4")) for i in range(8)]
        with self.assertRaises(subprocess.CalledProcessError):
            export_clips(fail_exporter, jobs, max_workers=2)
        self.assertIn("fail_1.mp4", started_clips)
        self.assertLess(len(started_clips), len(jobs))

        # 4) plays.main auto-parallelizes candidate clip export without adding extra CLI flags,
        # preserving chronological clip IDs (c001..c004) and a valid concatenated reel.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            video = root / "match.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (160, 120))
            for _ in range(180):
                writer.write(np.full((120, 160, 3), 70, dtype=np.uint8))
            writer.release()

            events_path = root / "events.json"
            events_path.write_text(json.dumps({
                "video": str(video.resolve()),
                "sport": "badminton",
                "events": [
                    {"time_s": 0.5, "kind": "serve", "verified": True},
                    {"time_s": 2.0, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 2.8, "kind": "serve", "verified": True},
                    {"time_s": 4.5, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 5.3, "kind": "serve", "verified": True},
                    {"time_s": 7.0, "kind": "shuttle_landed", "verified": True},
                    {"time_s": 7.8, "kind": "serve", "verified": True},
                    {"time_s": 10.5, "kind": "shuttle_landed", "verified": True},
                ],
            }))

            out_dir = root / "plays_par"
            with patch("os.cpu_count", return_value=8):
                plays_mod.main([
                    str(video), "--sport", "badminton", "--events", str(events_path),
                    "--no-audio", "--max-highlights", "2", "--highlight-budget", "60",
                    "--out-dir", str(out_dir), "--reel",
                ])
            report = json.loads((out_dir / "match_plays.json").read_text())
            self.assertEqual([c["id"] for c in report["candidate_clips"]], ["c001", "c002", "c003", "c004"])
            self.assertEqual(len(report["selected_units"]), 2)
            for cand in report["candidate_clips"]:
                self.assertTrue((out_dir / cand["clip"]).is_file())
            self.assertTrue((out_dir / report["reel"]).is_file())
            self.assertEqual(report["timing"]["export_workers"], 4)



if __name__ == "__main__":
    unittest.main()
