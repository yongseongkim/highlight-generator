"""Render selected-clips-only diagnostic MP4 overlays for highlight-plays.

Overlays court geometry, in-court vs outside-court YOLO Pose skeletons, TrackNetV3
shuttle trails/hits, SAM 3 / YOLOE detail boxes, live pose-energy thresholds, and
audio hit/cheer badges without re-running any GPU inference.
"""

from __future__ import annotations

import bisect
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from worker.contracts import DEFAULT_VIDEO_ENCODER
from worker.highlight.badminton_events import player_foot
from worker.highlight.court import Court
from worker.highlight.game_units import (
    GameUnit,
    _pose_active_threshold,
    _pose_tail_threshold,
    _sample_energy,
    _smoothed_activity,
)
from worker.highlight.patterns import ClipExporter
from worker.highlight.pose import FramePoses
from worker.highlight.viz import draw_poses

COURT_COLOR = (60, 230, 80)
NET_COLOR = (0, 235, 255)
OUTSIDE_COLOR = (135, 135, 135)
SHUTTLE_OBSERVED_COLOR = (255, 230, 40)
SHUTTLE_INTERP_COLOR = (0, 165, 255)
HIT_COLOR = (220, 80, 255)
SMASH_COLOR = (40, 40, 255)
SAM_COLOR = (0, 255, 255)


def _blend_rect(canvas: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int], alpha: float) -> None:
    h, w = canvas.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = canvas[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _nearest_index(sorted_times: list[float], target: float) -> int | None:
    if not sorted_times:
        return None
    pos = bisect.bisect_left(sorted_times, target)
    if pos == 0:
        return 0
    if pos >= len(sorted_times):
        return len(sorted_times) - 1
    before = sorted_times[pos - 1]
    after = sorted_times[pos]
    return pos - 1 if (target - before) <= (after - target) else pos


class DebugOverlayRenderer:
    """Render 720p30 H.264/AAC diagnostic clips for selected highlight units."""

    def __init__(
        self,
        *,
        video: Path,
        exporter: ClipExporter,
        poses: dict[str, np.ndarray] | None = None,
        court: Court | None = None,
        shuttle_analysis: dict | None = None,
        audio_analysis: dict | None = None,
        sam_details: list[dict] | None = None,
        activity_samples: list[dict] | None = None,
        target_width: int = 1280,
        target_fps: float = 30.0,
    ) -> None:
        self.video = Path(video)
        self.exporter = exporter
        self.poses = poses
        self.court = court
        self.target_width = target_width
        self.target_fps = target_fps

        cap = cv2.VideoCapture(str(self.video))
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open source video for debug overlay: {self.video}")
            self.src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            self.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        if self.src_w <= 0 or self.src_h <= 0 or self.src_fps <= 0:
            raise RuntimeError(f"Invalid source video geometry/fps for debug overlay: {self.video}")

        raw_w = min(self.target_width, self.src_w)
        self.out_w = max(2, raw_w - (raw_w % 2))
        raw_h = round(self.src_h * self.out_w / self.src_w)
        self.out_h = max(2, raw_h - (raw_h % 2))
        self.sx = self.out_w / self.src_w
        self.sy = self.out_h / self.src_h
        self.out_fps = min(self.target_fps, self.src_fps)

        # Activity / energy curves + thresholds matching game_units.py.
        self.pose_thresh = _pose_active_threshold(activity_samples)
        self.tail_thresh = _pose_tail_threshold(activity_samples)
        raw_act = sorted((float(s["time_s"]), _sample_energy(s)) for s in (activity_samples or []))
        self.raw_act_times = [t for t, _ in raw_act]
        self.raw_act_vals = [e for _, e in raw_act]
        smooth = _smoothed_activity(activity_samples)
        self.smooth_times = [t for t, _ in smooth]
        self.smooth_vals = [e for _, e in smooth]

        # TrackNetV3 shuttle points and hits.
        pts = [p for p in (shuttle_analysis or {}).get("points", []) if int(p.get("visibility", 0)) == 1]
        pts.sort(key=lambda p: float(p["time_s"]))
        self.shuttle_points = pts
        self.shuttle_point_times = [float(p["time_s"]) for p in pts]
        hits = sorted((shuttle_analysis or {}).get("hits", []), key=lambda h: float(h["time_s"]))
        self.shuttle_hits = hits
        self.shuttle_hit_times = [float(h["time_s"]) for h in hits]

        # Audio hits and cheers.
        audio_hits = sorted((audio_analysis or {}).get("hits", []), key=lambda h: float(h["time_s"]))
        self.audio_hits = audio_hits
        self.audio_hit_times = [float(h["time_s"]) for h in audio_hits]
        self.audio_cheers = list((audio_analysis or {}).get("cheers", []))

        # SAM 3 / YOLOE cached detail frames.
        indexed_details: list[tuple[float, dict]] = []
        for detail in sam_details or []:
            t = detail.get("decoder_time_s")
            if t is None and detail.get("frame_index") is not None:
                t = float(detail["frame_index"]) / self.src_fps
            if t is not None and math.isfinite(float(t)):
                indexed_details.append((float(t), detail))
        indexed_details.sort(key=lambda item: item[0])
        self.sam_times = [t for t, _ in indexed_details]
        self.sam_details = [d for _, d in indexed_details]

    def _slice_poses_for_window(self, start_s: float, end_s: float) -> tuple[list[float], list[tuple[FramePoses, list[np.ndarray], list[tuple[int, int]]]]]:
        """Pre-slice and scale pose detections inside [start_s - 0.5, end_s + 0.5]."""
        if self.poses is None or len(self.poses.get("sampled_time_s", [])) == 0:
            return [], []
        sampled_times = self.poses["sampled_time_s"]
        sampled_frames = self.poses["sampled_frame_index"]
        win_mask = (sampled_times >= start_s - 0.5) & (sampled_times <= end_s + 0.5)
        win_indices = np.flatnonzero(win_mask)
        if len(win_indices) == 0:
            return [], []

        all_frames = self.poses["frame_index"]
        all_tids = self.poses["track_id"]
        all_boxes = self.poses["box"]
        all_scores = self.poses["score"]
        all_kpts = self.poses["keypoints"]

        times_out: list[float] = []
        frames_out: list[tuple[FramePoses, list[np.ndarray], list[tuple[int, int]]]] = []
        scale_xy = np.array([self.sx, self.sy], dtype=np.float32)
        scale_box = np.array([self.sx, self.sy, self.sx, self.sy], dtype=np.float32)

        for idx in win_indices:
            frame_id = int(sampled_frames[idx])
            rows = np.flatnonzero(all_frames == frame_id)
            in_rows: list[int] = []
            out_boxes: list[np.ndarray] = []
            in_feet: list[tuple[int, int]] = []
            for row in rows:
                foot = player_foot(all_kpts[row], all_boxes[row])
                if self.court is None or self.court.contains(foot, margin=0.0):
                    in_rows.append(int(row))
                    in_feet.append((int(round(float(foot[0]) * self.sx)), int(round(float(foot[1]) * self.sy))))
                else:
                    out_boxes.append(all_boxes[row] * scale_box)
            if in_rows:
                sel = np.asarray(in_rows, dtype=np.int64)
                scaled_kpts = all_kpts[sel].astype(np.float32).copy()
                scaled_kpts[:, :, :2] *= scale_xy
                fp = FramePoses(
                    track_ids=all_tids[sel],
                    boxes=all_boxes[sel] * scale_box,
                    scores=all_scores[sel],
                    keypoints=scaled_kpts,
                )
            else:
                fp = FramePoses(
                    track_ids=np.zeros((0,), dtype=np.int32),
                    boxes=np.zeros((0, 4), dtype=np.float32),
                    scores=np.zeros((0,), dtype=np.float32),
                    keypoints=np.zeros((0, 17, 3), dtype=np.float32),
                )
            times_out.append(float(sampled_times[idx]))
            frames_out.append((fp, out_boxes, in_feet))
        return times_out, frames_out

    def _draw_court(self, canvas: np.ndarray) -> None:
        if self.court is None:
            return
        if self.court.polygon:
            pts = np.array(
                [[int(round(x * self.sx)), int(round(y * self.sy))] for x, y in self.court.polygon],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], True, COURT_COLOR, 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(canvas, (int(px), int(py)), 4, COURT_COLOR, -1, cv2.LINE_AA)
        if self.court.net:
            (ax, ay), (bx, by) = self.court.net
            p1 = (int(round(ax * self.sx)), int(round(ay * self.sy)))
            p2 = (int(round(bx * self.sx)), int(round(by * self.sy)))
            cv2.line(canvas, p1, p2, NET_COLOR, 2, cv2.LINE_AA)

    def _draw_poses_at(
        self,
        canvas: np.ndarray,
        t: float,
        pose_times: list[float],
        pose_frames: list[tuple[FramePoses, list[np.ndarray], list[tuple[int, int]]]],
    ) -> None:
        idx = _nearest_index(pose_times, t)
        if idx is None or abs(pose_times[idx] - t) > 0.16:
            return
        fp, out_boxes, in_feet = pose_frames[idx]
        for box in out_boxes:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), OUTSIDE_COLOR, 1, cv2.LINE_AA)
            cv2.putText(canvas, "OUT", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, OUTSIDE_COLOR, 1, cv2.LINE_AA)
        if len(fp.track_ids):
            draw_poses(canvas, fp)
            for fx, fy in in_feet:
                cv2.circle(canvas, (fx, fy), 4, COURT_COLOR, -1, cv2.LINE_AA)

    def _draw_shuttle_at(self, canvas: np.ndarray, t: float) -> tuple[bool, bool]:
        """Draw TrackNetV3 trail and recent hits; return (hit_active, smash_active)."""
        lo = bisect.bisect_left(self.shuttle_point_times, t - 0.70)
        hi = bisect.bisect_right(self.shuttle_point_times, t + 0.02)
        recent = self.shuttle_points[lo:hi]
        prev_xy: tuple[int, int] | None = None
        prev_t = -1e9
        for pt in recent:
            pt_t = float(pt["time_s"])
            x = int(round(float(pt["x"]) * self.sx))
            y = int(round(float(pt["y"]) * self.sy))
            interp = pt.get("observation_kind") == "interpolated"
            color = SHUTTLE_INTERP_COLOR if interp else SHUTTLE_OBSERVED_COLOR
            if prev_xy is not None and (pt_t - prev_t) <= 0.18:
                cv2.line(canvas, prev_xy, (x, y), color, 2, cv2.LINE_AA)
            if interp:
                cv2.circle(canvas, (x, y), 4, color, 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (x, y), 3, color, -1, cv2.LINE_AA)
            prev_xy = (x, y)
            prev_t = pt_t
        if recent and abs(t - float(recent[-1]["time_s"])) <= 0.08:
            lx = int(round(float(recent[-1]["x"]) * self.sx))
            ly = int(round(float(recent[-1]["y"]) * self.sy))
            ring_color = (
                SHUTTLE_INTERP_COLOR
                if recent[-1].get("observation_kind") == "interpolated"
                else SHUTTLE_OBSERVED_COLOR
            )
            cv2.circle(canvas, (lx, ly), 8, ring_color, 2, cv2.LINE_AA)

        h_lo = bisect.bisect_left(self.shuttle_hit_times, t - 0.35)
        h_hi = bisect.bisect_right(self.shuttle_hit_times, t + 0.05)
        hit_active = False
        smash_active = False
        for hit in self.shuttle_hits[h_lo:h_hi]:
            hit_active = True
            is_smash = bool(hit.get("is_smash_candidate"))
            smash_active = smash_active or is_smash
            hx = int(round(float(hit["x"]) * self.sx))
            hy = int(round(float(hit["y"]) * self.sy))
            age = max(0.0, t - float(hit["time_s"]))
            radius = int(12 + age * 45)
            color = SMASH_COLOR if is_smash else HIT_COLOR
            cv2.circle(canvas, (hx, hy), radius, color, 2, cv2.LINE_AA)
            tag = "SMASH" if is_smash else "HIT"
            cv2.putText(canvas, tag, (hx + 10, max(hy - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        return hit_active, smash_active

    def _draw_sam_at(self, canvas: np.ndarray, t: float) -> None:
        idx = _nearest_index(self.sam_times, t)
        if idx is None or abs(self.sam_times[idx] - t) > 0.15:
            return
        detail = self.sam_details[idx]
        short = {"badminton racket": "racket", "shuttlecock": "shuttle"}
        for obj in detail.get("objects", []):
            box = obj.get("box")
            if not box or len(box) != 4:
                continue
            x1 = int(round(float(box[0]) * self.sx))
            y1 = int(round(float(box[1]) * self.sy))
            x2 = int(round(float(box[2]) * self.sx))
            y2 = int(round(float(box[3]) * self.sy))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), SAM_COLOR, 2, cv2.LINE_AA)
            raw_lbl = str(obj.get("label", "obj"))
            label = f"{short.get(raw_lbl, raw_lbl)} {float(obj.get('confidence', 0.0)):.2f}"
            cv2.putText(canvas, label, (x1, max(y1 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, SAM_COLOR, 1, cv2.LINE_AA)

    def _audio_flags_at(self, t: float) -> tuple[bool, bool, bool]:
        lo = bisect.bisect_left(self.audio_hit_times, t - 0.25)
        hi = bisect.bisect_right(self.audio_hit_times, t + 0.08)
        hit = lo < hi
        smash = any(bool(h.get("is_smash_audio")) for h in self.audio_hits[lo:hi])
        cheer = any(float(c["start_s"]) <= t <= float(c["end_s"]) for c in self.audio_cheers)
        return hit, smash, cheer

    def _draw_hud(
        self,
        canvas: np.ndarray,
        unit: GameUnit,
        rank: int,
        t: float,
        *,
        peak_times: list[float],
        shuttle_hit: bool,
        shuttle_smash: bool,
        audio_hit: bool,
        audio_smash: bool,
        audio_cheer: bool,
    ) -> None:
        h, w = canvas.shape[:2]
        scale = max(0.36, min(1.0, w / 1280.0))
        top_h = max(36, int(round(62 * scale)))
        bot_h = max(34, int(round(58 * scale)))
        _blend_rect(canvas, 0, 0, w, top_h, (12, 16, 22), 0.72)
        _blend_rect(canvas, 0, h - bot_h, w, h, (12, 16, 22), 0.72)

        feats = unit.features or {}
        pose_s = float(feats.get("pose_ranking_score", unit.ranking_score))
        shuttle_s = float(feats.get("shuttle_score", 0.0))
        audio_s = float(feats.get("audio_score", 0.0))
        active_ratio = feats.get("pose_active_ratio")
        active_str = f"{active_ratio * 100:.0f}%" if active_ratio is not None else "n/a"
        line1 = (
            f"#{rank} {unit.unit_type} | Score {unit.ranking_score:.3f} | "
            f"Pose {pose_s:.2f}  Shuttle {shuttle_s:.2f} "
            f"({feats.get('shuttle_hit_count', 0)}h/{feats.get('shuttle_smash_count', 0)}sm/{feats.get('shuttle_net_crossings', 0)}net)  "
            f"Audio {audio_s:.2f} ({feats.get('audio_hit_count', 0)}h/{feats.get('audio_smash_count', 0)}sm "
            f"z={float(feats.get('audio_post_cheer_z', 0.0)):.1f})  Active {active_str}"
        )
        play_dur = unit.play_end_s - unit.play_start_s
        line2 = (
            f"Play {unit.play_start_s:.2f}-{unit.play_end_s:.2f}s ({play_dur:.1f}s) | "
            f"Clip {unit.start_s:.2f}-{unit.end_s:.2f}s | "
            f"{unit.start_reason} -> {unit.end_reason} [{unit.boundary_status}]"
        )
        pad_x = max(8, int(round(14 * scale)))
        cv2.putText(
            canvas, line1, (pad_x, int(round(24 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56 * scale, (245, 248, 252), max(1, int(round(1.6 * scale))), cv2.LINE_AA,
        )
        cv2.putText(
            canvas, line2, (pad_x, int(round(49 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (190, 204, 220), 1, cv2.LINE_AA,
        )

        # Bottom phase pill + timestamp.
        if t < unit.play_start_s:
            phase, phase_color = "PRE", (185, 130, 65)
        elif t <= unit.play_end_s:
            phase, phase_color = "PLAY", (45, 195, 70)
        else:
            phase, phase_color = "POST", (35, 145, 240)
        pill_w = max(36, int(round(72 * scale)))
        pill_h = max(18, int(round(30 * scale)))
        by = h - bot_h + (bot_h - pill_h) // 2
        cv2.rectangle(canvas, (pad_x, by), (pad_x + pill_w, by + pill_h), phase_color, -1)
        cv2.putText(
            canvas, phase, (pad_x + max(4, int(round(10 * scale))), by + int(round(21 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.56 * scale, (10, 12, 16), max(1, int(round(1.8 * scale))), cv2.LINE_AA,
        )

        tx = pad_x + pill_w + max(8, int(round(14 * scale)))
        cv2.putText(
            canvas, f"t={t:6.2f}s", (tx, by + int(round(21 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58 * scale, (255, 255, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA,
        )

        # Live pose energy bar with start (p35) & tail (p60) threshold ticks.
        raw_i = _nearest_index(self.raw_act_times, t)
        sm_i = _nearest_index(self.smooth_times, t)
        raw_e = self.raw_act_vals[raw_i] if (raw_i is not None and abs(self.raw_act_times[raw_i] - t) <= 0.35) else 0.0
        sm_e = self.smooth_vals[sm_i] if (sm_i is not None and abs(self.smooth_times[sm_i] - t) <= 0.35) else 0.0

        bar_x = tx + max(56, int(round(126 * scale)))
        bar_w = max(60, int(round(260 * scale)))
        bar_h = max(10, int(round(16 * scale)))
        bar_y = by + max(1, (pill_h - bar_h) // 2)
        e_max = max(3.0, self.tail_thresh * 2.5, 0.5)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 56, 68), -1)
        fill_w = int(round(min(1.0, sm_e / e_max) * bar_w))
        if self.tail_thresh > 0.0 and sm_e >= self.tail_thresh:
            fill_color = (50, 215, 85)
        elif self.pose_thresh > 0.0 and sm_e >= self.pose_thresh:
            fill_color = (40, 210, 245)
        else:
            fill_color = (120, 128, 140)
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)
        if self.pose_thresh > 0.0:
            px = bar_x + int(round(min(1.0, self.pose_thresh / e_max) * bar_w))
            cv2.line(canvas, (px, bar_y - 3), (px, bar_y + bar_h + 3), (40, 225, 255), 2)
        if self.tail_thresh > 0.0:
            qx = bar_x + int(round(min(1.0, self.tail_thresh / e_max) * bar_w))
            cv2.line(canvas, (qx, bar_y - 3), (qx, bar_y + bar_h + 3), (255, 220, 40), 2)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (160, 175, 195), 1)

        info_x = bar_x + bar_w + max(6, int(round(12 * scale)))
        energy_label = f"E={raw_e:.2f} (avg {sm_e:.2f}) | p35={self.pose_thresh:.2f} tail={self.tail_thresh:.2f}"
        cv2.putText(
            canvas, energy_label, (info_x, by + int(round(20 * scale))),
            cv2.FONT_HERSHEY_SIMPLEX, 0.47 * scale, (220, 230, 240), 1, cv2.LINE_AA,
        )

        # Live flashing badges on bottom-right.
        badges: list[tuple[str, tuple[int, int, int]]] = []
        if any(abs(p - t) <= 0.35 for p in peak_times):
            badges.append(("PEAK", (215, 70, 245)))
        if shuttle_smash:
            badges.append(("S-SMASH", SMASH_COLOR))
        elif shuttle_hit:
            badges.append(("S-HIT", HIT_COLOR))
        if audio_smash:
            badges.append(("A-SMASH", (30, 110, 255)))
        elif audio_hit:
            badges.append(("A-HIT", (40, 175, 245)))
        if audio_cheer:
            badges.append(("CHEER", (245, 210, 40)))

        cursor_x = w - pad_x
        for label, bcol in reversed(badges):
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, 1)
            bw = tw + max(8, int(round(14 * scale)))
            if cursor_x - bw < info_x + int(round(200 * scale)):
                break
            cursor_x -= bw
            cv2.rectangle(canvas, (cursor_x, by), (cursor_x + bw, by + pill_h), bcol, -1)
            cv2.putText(
                canvas, label, (cursor_x + max(4, int(round(7 * scale))), by + int(round(20 * scale))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (10, 12, 16), 1, cv2.LINE_AA,
            )
            cursor_x -= max(4, int(round(8 * scale)))

    def _encode_unit(
        self,
        unit: GameUnit,
        destination: Path,
        *,
        rank: int,
        ffmpeg_bin: str,
        enc_args: list[str],
        pose_times: list[float],
        pose_frames: list[tuple[FramePoses, list[np.ndarray], list[tuple[int, int]]]],
        peak_times: list[float],
    ) -> None:
        clip_dur = max(0.05, unit.end_s - unit.start_s)
        n_out = max(1, int(round(clip_dur * self.out_fps)))
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.out_w}x{self.out_h}", "-r", f"{self.out_fps:.6f}", "-i", "pipe:0",
            "-ss", f"{unit.start_s:.6f}", "-t", f"{clip_dur:.6f}", "-i", str(self.video),
            "-map", "0:v:0", "-map", "1:a?",
            *enc_args, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", "-movflags", "+faststart",
            str(destination),
        ]
        cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open source video for debug clip: {self.video}")
        # Drain FFmpeg stderr into a temporary file instead of a bounded OS pipe so writing
        # raw 720p frames to stdin can never deadlock when FFmpeg emits >64 KB of warnings.
        stderr_file = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_file)
        stderr_bytes = b""
        frames_written = 0
        try:
            start_frame = max(0, int(math.floor(unit.start_s * self.src_fps)) - 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            cur_idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
            if start_frame > 0 and cur_idx == 0:
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                cur_idx = int(round((pos_ms / 1000.0) * self.src_fps)) if pos_ms > 0 else start_frame
            if cur_idx > int(round(unit.start_s * self.src_fps)):
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, unit.start_s - 0.1) * 1000.0)
                cur_idx = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                if start_frame > 0 and cur_idx == 0:
                    cur_idx = start_frame

            last_frame: np.ndarray | None = None
            last_idx = -1
            max_frame = max(0, self.total_frames - 1) if self.total_frames > 0 else 10**9
            assert proc.stdin is not None
            for k in range(n_out):
                t_k = unit.start_s + k / self.out_fps
                want_idx = min(max_frame, max(0, int(round(t_k * self.src_fps))))
                while last_frame is None or last_idx < want_idx:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    last_frame = frame
                    last_idx = cur_idx
                    cur_idx += 1
                if last_frame is None:
                    break
                if (last_frame.shape[1], last_frame.shape[0]) != (self.out_w, self.out_h):
                    canvas = cv2.resize(last_frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
                else:
                    canvas = last_frame.copy()

                self._draw_court(canvas)
                self._draw_poses_at(canvas, t_k, pose_times, pose_frames)
                s_hit, s_smash = self._draw_shuttle_at(canvas, t_k)
                self._draw_sam_at(canvas, t_k)
                a_hit, a_smash, a_cheer = self._audio_flags_at(t_k)
                self._draw_hud(
                    canvas,
                    unit,
                    rank,
                    t_k,
                    peak_times=peak_times,
                    shuttle_hit=s_hit,
                    shuttle_smash=s_smash,
                    audio_hit=a_hit,
                    audio_smash=a_smash,
                    audio_cheer=a_cheer,
                )
                try:
                    proc.stdin.write(canvas.tobytes())
                    frames_written += 1
                except BrokenPipeError:
                    break
        finally:
            cap.release()
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            returncode = proc.wait()
            stderr_file.seek(0)
            stderr_bytes = stderr_file.read()
            stderr_file.close()
        if frames_written == 0:
            raise RuntimeError(f"Decoded 0 source frames for debug overlay clip {destination.name}")
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, cmd, stderr=stderr_bytes.decode("utf-8", errors="replace"))

    def render_unit(self, unit: GameUnit, destination: Path, *, rank: int) -> Path:
        """Render a single selected highlight unit with full debug overlays."""
        pose_times, pose_frames = self._slice_poses_for_window(unit.start_s, unit.end_s)
        peak_times = [float(e.time_s) for e in unit.events if e.kind == "motion_peak"]
        ffmpeg_bin, enc_args, active_encoder = self.exporter.resolve()
        try:
            self._encode_unit(
                unit,
                destination,
                rank=rank,
                ffmpeg_bin=ffmpeg_bin,
                enc_args=enc_args,
                pose_times=pose_times,
                pose_frames=pose_frames,
                peak_times=peak_times,
            )
        except subprocess.CalledProcessError:
            if active_encoder == DEFAULT_VIDEO_ENCODER:
                raise
            fallback_bin, fallback_flags, _ = self.exporter.fallback_to_default(active_encoder)
            self._encode_unit(
                unit,
                destination,
                rank=rank,
                ffmpeg_bin=fallback_bin,
                enc_args=fallback_flags,
                pose_times=pose_times,
                pose_frames=pose_frames,
                peak_times=peak_times,
            )
        return destination
