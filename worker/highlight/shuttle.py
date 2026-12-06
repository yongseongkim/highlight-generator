"""TrackNetV3 shuttlecock tracking and badminton rally/hit analysis.

Implements the official TrackNetV3 (MIT, qaz812345/TrackNetV3) UNet architecture
for GPU shuttlecock heatmap tracking plus deterministic trajectory analysis
(direct hit detection, net crossings, and rally segmentation).

Invariants:
- Direct heatmap detections (`observation_kind="observed"`) are strictly
  separated from gap-filled points (`observation_kind="interpolated"`).
- Interpolated points never verify hits, net crossings, or landings.
- Tracking loss or stillness never marks a rally boundary as `verified=True`.
- GPU inference never falls back silently to CPU.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from worker.highlight.court import load_net, load_polygon
from worker.highlight.extract_pose import MODELS_DIR
from worker.highlight.game_units import SportEvent
from worker.highlight.io_utils import write_json_atomic
from worker.highlight.pose import file_identity
from worker.highlight.video import open_video, resolve_device

TRACKNET_HEIGHT = 288
TRACKNET_WIDTH = 512
DEFAULT_TRACKNET_MODEL = "tracknetv3.pt"
DEFAULT_SHUTTLE_TARGET_FPS = 30.0


def resolve_shuttle_stride(
    fps: float,
    requested_stride: int = 0,
    *,
    target_fps: float = DEFAULT_SHUTTLE_TARGET_FPS,
) -> int:
    """Resolve effective TrackNetV3 frame stride (0 = auto ~30fps matching TrackNetV3 training rate)."""
    if requested_stride < 0:
        raise ValueError("stride must be nonnegative (0 = auto ~30fps)")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video FPS must be finite and positive")
    if requested_stride > 0:
        return int(requested_stride)
    return max(1, int(round(fps / max(target_fps, 1.0))))


class Conv2DBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU block matching official TrackNetV3 state_dict keys."""

    def __init__(self, in_dim: int, out_dim: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=kernel_size, padding="same", bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Double2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(self.conv_1(x))


class Triple2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNetV3Net(nn.Module):
    """Official TrackNetV3 UNet predicting per-frame shuttlecock probability heatmaps."""

    def __init__(self, in_dim: int = 27, out_dim: int = 8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.down_block_1 = Double2DConv(in_dim, 64)
        self.down_block_2 = Double2DConv(64, 128)
        self.down_block_3 = Triple2DConv(128, 256)
        self.bottleneck = Triple2DConv(256, 512)
        self.up_block_1 = Triple2DConv(768, 256)
        self.up_block_2 = Double2DConv(384, 128)
        self.up_block_3 = Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, kernel_size=(1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.down_block_1(x)
        x = nn.functional.max_pool2d(x1, kernel_size=2, stride=2)
        x2 = self.down_block_2(x)
        x = nn.functional.max_pool2d(x2, kernel_size=2, stride=2)
        x3 = self.down_block_3(x)
        x = nn.functional.max_pool2d(x3, kernel_size=2, stride=2)
        x = self.bottleneck(x)
        x = torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x3], dim=1)
        x = self.up_block_1(x)
        x = torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x2], dim=1)
        x = self.up_block_2(x)
        x = torch.cat([nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x1], dim=1)
        x = self.up_block_3(x)
        return self.sigmoid(self.predictor(x))


def _extract_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "net", "model_state_dict"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict):
        raise ValueError("Unsupported TrackNetV3 checkpoint format; expected state_dict mapping")
    cleaned = {}
    for k, v in payload.items():
        if isinstance(v, torch.Tensor):
            cleaned[k[7:] if k.startswith("module.") else k] = v
    return cleaned


def infer_tracknet_dims(state_dict: dict[str, torch.Tensor]) -> tuple[int, int, str]:
    """Infer (in_dim, seq_len, bg_mode) directly from TrackNetV3 checkpoint tensor shapes."""
    first_key = "down_block_1.conv_1.conv.weight"
    last_key = "predictor.weight"
    if first_key not in state_dict or last_key not in state_dict:
        raise ValueError(
            "Checkpoint is missing TrackNetV3 layers "
            f"({first_key}, {last_key}); verify it is a TrackNetV3 weight file"
        )
    in_dim = int(state_dict[first_key].shape[1])
    seq_len = int(state_dict[last_key].shape[0])
    if in_dim == (seq_len + 1) * 3:
        bg_mode = "concat"
    elif in_dim == seq_len * 3:
        bg_mode = ""
    else:
        raise ValueError(f"Unsupported TrackNetV3 input channels {in_dim} for seq_len={seq_len}")
    return in_dim, seq_len, bg_mode


def load_tracknetv3(checkpoint_path: str | Path, device: str | None = None) -> tuple[TrackNetV3Net, dict[str, Any]]:
    """Load a TrackNetV3 PyTorch checkpoint strictly on the requested GPU device."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"TrackNetV3 checkpoint not found: {path}. "
            f"Place an official TrackNetV3 .pt weight file (MIT, qaz812345/TrackNetV3) at {path}."
        )
    resolved = resolve_device(device)
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(raw)
    in_dim, seq_len, bg_mode = infer_tracknet_dims(state_dict)
    model = TrackNetV3Net(in_dim=in_dim, out_dim=seq_len)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(resolved)
    return model, {"in_dim": in_dim, "seq_len": seq_len, "bg_mode": bg_mode, "device": resolved}


@dataclass(frozen=True)
class ShuttlePoint:
    frame_index: int
    time_s: float
    x: float
    y: float
    visibility: int
    confidence: float
    observation_kind: str = "observed"  # "observed" | "interpolated"


@dataclass(frozen=True)
class ShuttleHit:
    frame_index: int
    time_s: float
    x: float
    y: float
    angle_change_deg: float
    speed_before_px_s: float
    speed_after_px_s: float
    speed_ratio: float
    is_smash_candidate: bool
    confidence: float


@dataclass(frozen=True)
class ShuttleRally:
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    hit_count: int
    smash_candidate_count: int
    net_crossings: int
    observed_points: int
    interpolated_points: int
    peak_speed_px_s: float
    path_length_px: float
    verified: bool = False  # Tracking alone never verifies official service/ground landing


def extract_heatmap_peak(
    heatmap: np.ndarray,
    *,
    src_width: int,
    src_height: int,
    threshold: float = 0.5,
) -> tuple[bool, float, float, float]:
    """Decode one (H, W) probability heatmap into source pixel coordinates and confidence."""
    if heatmap.ndim != 2 or heatmap.size == 0:
        return False, 0.0, 0.0, 0.0
    max_val = float(np.max(heatmap))
    if not math.isfinite(max_val) or max_val < threshold:
        return False, 0.0, 0.0, max(0.0, max_val) if math.isfinite(max_val) else 0.0
    mask = (heatmap >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        py, px = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
        x = (float(px) + 0.5) * (src_width / heatmap.shape[1])
        y = (float(py) + 0.5) * (src_height / heatmap.shape[0])
        return True, x, y, max_val
    # Choose the connected component containing the global heatmap peak via its bounding ROI.
    py, px = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    best_label = int(labels[py, px])
    if best_label <= 0:
        x = (float(px) + 0.5) * (src_width / heatmap.shape[1])
        y = (float(py) + 0.5) * (src_height / heatmap.shape[0])
        return True, x, y, max_val
    left = int(stats[best_label, cv2.CC_STAT_LEFT])
    top = int(stats[best_label, cv2.CC_STAT_TOP])
    bw = int(stats[best_label, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_label, cv2.CC_STAT_HEIGHT])
    roi_labels = labels[top : top + bh, left : left + bw]
    roi_hm = heatmap[top : top + bh, left : left + bw]
    ry, rx = np.nonzero(roi_labels == best_label)
    weights = roi_hm[ry, rx].astype(np.float64)
    total = float(weights.sum())
    if total <= 0:
        return False, 0.0, 0.0, 0.0
    cx = float(np.dot(rx + left, weights) / total)
    cy = float(np.dot(ry + top, weights) / total)
    x = (cx + 0.5) * (src_width / heatmap.shape[1])
    y = (cy + 0.5) * (src_height / heatmap.shape[0])
    return True, x, y, max_val


def interpolate_short_gaps(
    points: list[ShuttlePoint],
    *,
    max_gap_frames: int = 4,
    fps: float = 30.0,
    stride: int = 1,
) -> list[ShuttlePoint]:
    """Fill short missing spans linearly as strictly separate `interpolated` records.

    Direct observations (`observed`) remain unchanged. Interpolated coordinates
    are for continuity inspection only and must never be used to verify hits,
    net crossings, or landings.
    """
    if stride < 1:
        raise ValueError("stride must be positive")
    if max_gap_frames <= 0 or len(points) < 2:
        return list(points)
    observed = sorted(
        (p for p in points if p.visibility == 1 and p.observation_kind == "observed"),
        key=lambda p: p.frame_index,
    )
    if len(observed) < 2:
        return list(observed)
    result: list[ShuttlePoint] = [observed[0]]
    for prev_pt, next_pt in zip(observed, observed[1:]):
        frame_gap = next_pt.frame_index - prev_pt.frame_index
        step_count = int(round(frame_gap / stride))
        if 1 < step_count <= max_gap_frames + 1:
            dt = next_pt.time_s - prev_pt.time_s
            for step in range(1, step_count):
                alpha = step / step_count
                frame_idx = prev_pt.frame_index + step * stride
                time_s = prev_pt.time_s + (dt * alpha if dt > 0 else step / max(fps, 1e-6))
                result.append(
                    ShuttlePoint(
                        frame_index=frame_idx,
                        time_s=time_s,
                        x=prev_pt.x + (next_pt.x - prev_pt.x) * alpha,
                        y=prev_pt.y + (next_pt.y - prev_pt.y) * alpha,
                        visibility=1,
                        confidence=min(prev_pt.confidence, next_pt.confidence) * 0.5,
                        observation_kind="interpolated",
                    )
                )
        result.append(next_pt)
    return result


def _court_corridor_corners(court_polygon: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (top_left, top_right, bot_left, bot_right) sorted by y then x."""
    pts = np.asarray(court_polygon, dtype=float)
    order = np.argsort(pts[:, 1])
    top = pts[order[:2]]
    bot = pts[order[2:]]
    top = top[np.argsort(top[:, 0])]
    bot = bot[np.argsort(bot[:, 0])]
    return top[0], top[1], bot[0], bot[1]


def point_in_court_airborne_volume(
    x: float,
    y: float,
    court_polygon: list[list[float]] | None,
    *,
    side_margin_ratio: float = 0.10,
    airborne_side_margin_ratio: float = 0.05,
    bottom_margin_ratio: float = 0.06,
) -> bool:
    """Return True if (x, y) lies inside the main court's vertical airborne corridor.

    Allows high clears/smashes rising all the way to the top of the frame (y=0)
    above the main court while blocking shuttles flying on adjacent left/right courts.
    """
    if not court_polygon or len(court_polygon) != 4:
        return True
    tl, tr, bl, br = _court_corridor_corners(court_polygon)
    top_y = 0.5 * (tl[1] + tr[1])
    bot_y = 0.5 * (bl[1] + br[1])
    court_h = max(bot_y - top_y, 1.0)
    if y > max(bl[1], br[1]) + bottom_margin_ratio * court_h:
        return False
    if y >= top_y:
        t = min(1.0, max(0.0, (y - top_y) / court_h))
        xl = float(tl[0] + t * (bl[0] - tl[0]))
        xr = float(tr[0] + t * (br[0] - tr[0]))
        margin = side_margin_ratio * max(xr - xl, 1.0)
        return (xl - margin) <= x <= (xr + margin)
    # High airborne shuttle above the far baseline: allow vertical rise from anywhere
    # inside the main court's horizontal span while excluding adjacent side courts.
    min_x = float(min(tl[0], bl[0]))
    max_x = float(max(tr[0], br[0]))
    near_w = max(max_x - min_x, 1.0)
    margin = airborne_side_margin_ratio * near_w
    return (min_x - margin) <= x <= (max_x + margin)


def filter_points_to_court_volume(
    points: list[ShuttlePoint],
    court_polygon: list[list[float]] | None,
) -> tuple[list[ShuttlePoint], int]:
    """Filter shuttle observations to the main court airborne volume; return (kept, excluded_count)."""
    if not court_polygon or len(court_polygon) != 4:
        return list(points), 0
    kept = [p for p in points if point_in_court_airborne_volume(p.x, p.y, court_polygon)]
    return kept, len(points) - len(kept)


def _filter_static_shuttle_points(
    observed: list[ShuttlePoint],
    *,
    frame_diag: float,
    window_s: float = 1.0,
    static_radius_ratio: float = 0.008,
    global_span_s: float = 2.0,
    global_min_count: int = 3,
) -> list[ShuttlePoint]:
    """Exclude stationary floor/spare shuttles using both local window and global spatial clusters.

    Fast-flying shuttles passing over a cell are never suppressed; only repeated
    low-velocity/isolated detections anchored at the same spot across >= global_span_s
    (or barely moving within a local window) are removed.
    """
    if len(observed) < 3:
        return list(observed)
    radius_px = max(6.0, frame_diag * static_radius_ratio)
    local_active: list[ShuttlePoint] = []
    n = len(observed)
    left = 0
    right = 0
    for i, pt in enumerate(observed):
        while left < i and pt.time_s - observed[left].time_s > window_s:
            left += 1
        while right + 1 < n and observed[right + 1].time_s - pt.time_s <= window_s:
            right += 1
        neighbors = observed[left : right + 1]
        if len(neighbors) >= 3 and (neighbors[-1].time_s - neighbors[0].time_s) >= window_s * 0.5:
            max_disp = max(math.hypot(p.x - pt.x, p.y - pt.y) for p in neighbors)
            if max_disp < radius_px:
                continue
        local_active.append(pt)

    if len(local_active) < global_min_count:
        return local_active

    # Global spatial cluster suppression catches intermittent spare shuttles sitting on the floor
    # that reappear whenever the live shuttle leaves the frame.
    slow_speed_thresh = frame_diag * 0.045
    cell_px = max(12.0, frame_diag * 0.012)
    m = len(local_active)
    local_speeds: list[float] = []
    for i, pt in enumerate(local_active):
        speeds: list[float] = []
        if i > 0:
            dt = pt.time_s - local_active[i - 1].time_s
            if 0.0 < dt <= 0.45:
                speeds.append(math.hypot(pt.x - local_active[i - 1].x, pt.y - local_active[i - 1].y) / dt)
        if i + 1 < m:
            dt = local_active[i + 1].time_s - pt.time_s
            if 0.0 < dt <= 0.45:
                speeds.append(math.hypot(local_active[i + 1].x - pt.x, local_active[i + 1].y - pt.y) / dt)
        local_speeds.append(min(speeds) if speeds else 0.0)

    slow_bins: dict[tuple[int, int], list[float]] = {}
    for pt, spd in zip(local_active, local_speeds):
        if spd < slow_speed_thresh:
            cell = (int(pt.x // cell_px), int(pt.y // cell_px))
            slow_bins.setdefault(cell, []).append(pt.time_s)

    static_cells: set[tuple[int, int]] = set()
    for cx, cy in slow_bins:
        times_in_neighborhood: list[float] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                times_in_neighborhood.extend(slow_bins.get((cx + dx, cy + dy), ()))
        if len(times_in_neighborhood) >= global_min_count and (
            max(times_in_neighborhood) - min(times_in_neighborhood)
        ) >= global_span_s:
            static_cells.add((cx, cy))

    if not static_cells:
        return local_active

    filtered: list[ShuttlePoint] = []
    for pt, spd in zip(local_active, local_speeds):
        cell = (int(pt.x // cell_px), int(pt.y // cell_px))
        if spd < slow_speed_thresh and cell in static_cells:
            continue
        filtered.append(pt)
    return filtered


def detect_shuttle_hits(
    points: list[ShuttlePoint],
    *,
    width: int = 1920,
    height: int = 1080,
    court_polygon: list[list[float]] | None = None,
    min_angle_deg: float = 42.0,
    min_speed_surge_ratio: float = 1.85,
    max_gap_s: float = 0.35,
    min_hit_gap_s: float = 0.20,
) -> list[ShuttleHit]:
    """Detect candidate racket-shuttle hit moments from direct in-court observed shuttle points only."""
    frame_diag = math.hypot(max(width, 1), max(height, 1))
    observed = sorted(
        (p for p in points if p.visibility == 1 and p.observation_kind == "observed"),
        key=lambda p: p.frame_index,
    )
    in_court, _ = filter_points_to_court_volume(observed, court_polygon)
    active = _filter_static_shuttle_points(in_court, frame_diag=frame_diag)
    if len(active) < 3:
        return []

    min_leg_px = max(5.0, frame_diag * 0.004)
    min_post_speed_px_s = frame_diag * 0.14
    base_smash_speed_px_s = frame_diag * 0.50
    raw_candidates: list[tuple[ShuttlePoint, float, float, float, float, float]] = []

    for p0, p1, p2 in zip(active, active[1:], active[2:]):
        dt1 = p1.time_s - p0.time_s
        dt2 = p2.time_s - p1.time_s
        if not (0.0 < dt1 <= max_gap_s and 0.0 < dt2 <= max_gap_s):
            continue
        dx1, dy1 = p1.x - p0.x, p1.y - p0.y
        dx2, dy2 = p2.x - p1.x, p2.y - p1.y
        d1 = math.hypot(dx1, dy1)
        d2 = math.hypot(dx2, dy2)
        if max(d1, d2) < min_leg_px:
            continue
        v1 = d1 / dt1
        v2 = d2 / dt2
        speed_ratio = v2 / max(v1, 1.0)
        if d1 > 1e-6 and d2 > 1e-6:
            cos_theta = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (d1 * d2)))
            angle_deg = math.degrees(math.acos(cos_theta))
        else:
            angle_deg = 0.0
        turned = angle_deg >= min_angle_deg and max(v1, v2) >= min_post_speed_px_s * 0.75
        surged = speed_ratio >= min_speed_surge_ratio and v2 >= min_post_speed_px_s
        if not (turned or surged):
            continue
        raw_candidates.append((p1, angle_deg, v1, v2, speed_ratio, dy2))

    # Non-maximum suppression across close frames keeping the strongest deflection/speed peak.
    nms: list[tuple[ShuttlePoint, float, float, float, float, float]] = []
    for cand in raw_candidates:
        if nms and (cand[0].time_s - nms[-1][0].time_s) < min_hit_gap_s:
            prev = nms[-1]
            cand_strength = cand[3] + cand[1] * 4.0
            prev_strength = prev[3] + prev[1] * 4.0
            if cand_strength > prev_strength:
                nms[-1] = cand
        else:
            nms.append(cand)

    if not nms:
        return []
    # Adaptive smash speed gate prevents flagging 60%+ of routine hits as smashes.
    post_speeds = [item[3] for item in nms]
    adaptive_smash_speed = (
        max(base_smash_speed_px_s, float(np.percentile(post_speeds, 80)))
        if len(post_speeds) >= 5
        else base_smash_speed_px_s
    )
    hits: list[ShuttleHit] = []
    for p1, angle_deg, v1, v2, speed_ratio, dy2 in nms:
        is_smash = v2 >= adaptive_smash_speed and (dy2 > 0 or angle_deg >= 60.0)
        hits.append(
            ShuttleHit(
                frame_index=p1.frame_index,
                time_s=p1.time_s,
                x=p1.x,
                y=p1.y,
                angle_change_deg=round(angle_deg, 2),
                speed_before_px_s=round(v1, 2),
                speed_after_px_s=round(v2, 2),
                speed_ratio=round(speed_ratio, 3),
                is_smash_candidate=bool(is_smash),
                confidence=round(float(p1.confidence), 4),
            )
        )
    return hits


def _default_net_segment(
    court_polygon: list[list[float]] | None,
    width: int,
    height: int,
) -> list[list[float]]:
    if court_polygon and len(court_polygon) == 4:
        tl, tr, bl, br = _court_corridor_corners(court_polygon)
        left_mid = 0.5 * (tl + bl)
        right_mid = 0.5 * (tr + br)
        return [[float(left_mid[0]), float(left_mid[1])], [float(right_mid[0]), float(right_mid[1])]]
    return [[0.0, height * 0.5], [float(width), height * 0.5]]


def _reject_single_frame_spikes(
    points: list[ShuttlePoint],
    *,
    frame_diag: float,
    max_step_s: float = 0.10,
) -> list[ShuttlePoint]:
    """Drop isolated 1-frame TrackNetV3 teleports that jump far away and snap right back."""
    if len(points) < 3:
        return list(points)
    min_jump_px = max(24.0, frame_diag * 0.03)
    kept: list[ShuttlePoint] = [points[0]]
    for idx in range(1, len(points) - 1):
        prev_pt = kept[-1]
        curr_pt = points[idx]
        next_pt = points[idx + 1]
        dt1 = curr_pt.time_s - prev_pt.time_s
        dt2 = next_pt.time_s - curr_pt.time_s
        if 0.0 < dt1 <= max_step_s and 0.0 < dt2 <= max_step_s:
            d1 = math.hypot(curr_pt.x - prev_pt.x, curr_pt.y - prev_pt.y)
            d2 = math.hypot(next_pt.x - curr_pt.x, next_pt.y - curr_pt.y)
            d_span = math.hypot(next_pt.x - prev_pt.x, next_pt.y - prev_pt.y)
            if min(d1, d2) >= min_jump_px and d_span <= 0.35 * min(d1, d2):
                continue
        kept.append(curr_pt)
    kept.append(points[-1])
    return kept


def _count_longitudinal_exchanges(
    active: list[ShuttlePoint],
    net_segment: list[list[float]],
    *,
    court_polygon: list[list[float]] | None,
    height: int,
    max_gap_s: float = 0.75,
    min_exchange_gap_s: float = 0.25,
) -> int:
    """Count sustained longitudinal depth reversals along the court axis.

    Catches high clears and jump smashes that stay above the 2D floor net line in
    rear-camera perspective and would otherwise register 0 floor-net crossings.
    """
    if len(active) < 3:
        return 0
    (ax, ay), (bx, by) = net_segment
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-6:
        return 0
    # Unit normal to the net segment points along court depth.
    nx, ny = -dy / seg_len, dx / seg_len
    if court_polygon and len(court_polygon) == 4:
        tl, tr, bl, br = _court_corridor_corners(court_polygon)
        top_mid = 0.5 * (tl + tr)
        bot_mid = 0.5 * (bl + br)
        court_depth_px = max(float(math.hypot(bot_mid[0] - top_mid[0], bot_mid[1] - top_mid[1])), 60.0)
    else:
        court_depth_px = max(height * 0.45, 60.0)
    min_travel_px = max(24.0, court_depth_px * 0.14)

    exchanges = 0
    direction = 0  # +1 increasing s, -1 decreasing s
    extreme = active[0].x * nx + active[0].y * ny
    anchor = extreme
    prev_t = active[0].time_s
    last_exchange_t = -math.inf
    for pt in active[1:]:
        s = pt.x * nx + pt.y * ny
        if (pt.time_s - prev_t) > max_gap_s:
            direction = 0
            anchor = extreme = s
            prev_t = pt.time_s
            continue
        prev_t = pt.time_s
        if direction == 0:
            if s - anchor >= min_travel_px:
                direction = 1
                extreme = s
            elif anchor - s >= min_travel_px:
                direction = -1
                extreme = s
        elif direction == 1:
            if s > extreme:
                extreme = s
            elif extreme - s >= min_travel_px:
                if (pt.time_s - last_exchange_t) >= min_exchange_gap_s:
                    exchanges += 1
                    last_exchange_t = pt.time_s
                direction = -1
                extreme = s
        else:
            if s < extreme:
                extreme = s
            elif s - extreme >= min_travel_px:
                if (pt.time_s - last_exchange_t) >= min_exchange_gap_s:
                    exchanges += 1
                    last_exchange_t = pt.time_s
                direction = 1
                extreme = s
    return exchanges


def count_net_crossings(
    points: list[ShuttlePoint],
    net_segment: list[list[float]] | None,
    *,
    width: int = 1920,
    height: int = 1080,
    court_polygon: list[list[float]] | None = None,
    max_gap_s: float = 0.55,
    min_crossing_gap_s: float = 0.25,
) -> int:
    """Count direct in-court shuttle exchanges via floor net line AND airborne longitudinal reversals."""
    frame_diag = math.hypot(max(width, 1), max(height, 1))
    observed = sorted(
        (p for p in points if p.visibility == 1 and p.observation_kind == "observed"),
        key=lambda p: p.frame_index,
    )
    in_court, _ = filter_points_to_court_volume(observed, court_polygon)
    active = _reject_single_frame_spikes(
        _filter_static_shuttle_points(in_court, frame_diag=frame_diag),
        frame_diag=frame_diag,
    )
    if len(active) < 2:
        return 0
    seg = net_segment if (net_segment and len(net_segment) == 2) else _default_net_segment(court_polygon, width, height)
    (ax, ay), (bx, by) = seg
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-6:
        return 0
    margin_px = max(12.0, frame_diag * 0.009)
    floor_crossings = 0
    prev_side = 0
    prev_t = -math.inf
    last_crossing_t = -math.inf
    for pt in active:
        signed_dist = ((pt.x - ax) * dy - (pt.y - ay) * dx) / seg_len
        if abs(signed_dist) < margin_px:
            continue
        side = 1 if signed_dist > 0 else -1
        if (
            prev_side != 0
            and side != prev_side
            and (pt.time_s - prev_t) <= max_gap_s
            and (pt.time_s - last_crossing_t) >= min_crossing_gap_s
        ):
            floor_crossings += 1
            last_crossing_t = pt.time_s
        prev_side = side
        prev_t = pt.time_s
    airborne_exchanges = _count_longitudinal_exchanges(
        active,
        seg,
        court_polygon=court_polygon,
        height=height,
        min_exchange_gap_s=min_crossing_gap_s,
    )
    return max(floor_crossings, airborne_exchanges)


def detect_shuttle_rallies(
    points: list[ShuttlePoint],
    duration_s: float,
    *,
    width: int = 1920,
    height: int = 1080,
    net_segment: list[list[float]] | None = None,
    court_polygon: list[list[float]] | None = None,
    max_inactive_gap_s: float = 1.35,
    min_duration_s: float = 1.2,
    min_observed_points: int = 4,
) -> tuple[list[ShuttleHit], list[ShuttleRally]]:
    """Segment active in-court shuttle flight intervals into unverified rally candidates and hits."""
    frame_diag = math.hypot(max(width, 1), max(height, 1))
    observed = sorted(
        (p for p in points if p.visibility == 1 and p.observation_kind == "observed"),
        key=lambda p: p.frame_index,
    )
    interpolated = [p for p in points if p.visibility == 1 and p.observation_kind == "interpolated"]
    in_court, _ = filter_points_to_court_volume(observed, court_polygon)
    active = _filter_static_shuttle_points(in_court, frame_diag=frame_diag)
    hits = detect_shuttle_hits(active, width=width, height=height, court_polygon=court_polygon)
    if len(active) < min_observed_points:
        return hits, []

    # Split groups both on missing-shuttle gaps (> max_inactive_gap_s) and sustained slow lulls
    # (e.g., walking/picking up shuttle without real flight velocity).
    slow_lull_speed = frame_diag * 0.04
    max_slow_lull_s = 1.4
    groups: list[list[ShuttlePoint]] = [[active[0]]]
    slow_run_start: float | None = None
    for pt in active[1:]:
        prev = groups[-1][-1]
        dt = pt.time_s - prev.time_s
        if dt > max_inactive_gap_s:
            groups.append([pt])
            slow_run_start = None
            continue
        spd = math.hypot(pt.x - prev.x, pt.y - prev.y) / max(dt, 1e-6)
        if spd < slow_lull_speed:
            if slow_run_start is None:
                slow_run_start = prev.time_s
            elif (pt.time_s - slow_run_start) >= max_slow_lull_s:
                groups.append([pt])
                slow_run_start = None
                continue
        else:
            slow_run_start = None
        groups[-1].append(pt)

    min_path_px = frame_diag * 0.12
    rallies: list[ShuttleRally] = []
    for group in groups:
        if len(group) < min_observed_points:
            continue
        start_s = max(0.0, group[0].time_s)
        end_s = min(duration_s, group[-1].time_s) if duration_s > 0 else group[-1].time_s
        if (end_s - start_s) < min_duration_s:
            continue
        path_len = 0.0
        peak_speed = 0.0
        for a, b in zip(group, group[1:]):
            dist = math.hypot(b.x - a.x, b.y - a.y)
            path_len += dist
            dt = b.time_s - a.time_s
            if 0.0 < dt <= 0.5:
                peak_speed = max(peak_speed, dist / dt)
        if path_len < min_path_px:
            continue
        group_hits = [h for h in hits if start_s <= h.time_s <= end_s]
        crossings = count_net_crossings(
            group,
            net_segment,
            width=width,
            height=height,
            court_polygon=court_polygon,
        )
        interp_count = sum(1 for p in interpolated if start_s <= p.time_s <= end_s)
        rallies.append(
            ShuttleRally(
                start_s=round(start_s, 4),
                end_s=round(end_s, 4),
                start_frame=group[0].frame_index,
                end_frame=group[-1].frame_index,
                hit_count=len(group_hits),
                smash_candidate_count=sum(1 for h in group_hits if h.is_smash_candidate),
                net_crossings=crossings,
                observed_points=len(group),
                interpolated_points=interp_count,
                peak_speed_px_s=round(peak_speed, 2),
                path_length_px=round(path_len, 2),
                verified=False,
            )
        )
    return hits, rallies


def shuttle_to_events(
    rallies: list[ShuttleRally],
    hits: list[ShuttleHit],
    *,
    court_id: str = "main",
) -> list[SportEvent]:
    """Convert TrackNetV3 rallies/hits into unverified SportEvent records."""
    events: list[SportEvent] = []
    for i, rally in enumerate(rallies, 1):
        events.append(
            SportEvent(
                time_s=rally.start_s,
                kind="shuttle_in_flight",
                court_id=court_id,
                source="tracknetv3",
                verified=False,
                event_id=f"tracknet-rally-{i}-start",
                data={"frame_index": rally.start_frame, "role": "rally_start_candidate"},
            )
        )
        events.append(
            SportEvent(
                time_s=rally.end_s,
                kind="shuttle_missing",
                court_id=court_id,
                source="tracknetv3",
                verified=False,
                event_id=f"tracknet-rally-{i}-end",
                data={"frame_index": rally.end_frame, "role": "rally_end_candidate"},
            )
        )
    for i, hit in enumerate(hits, 1):
        events.append(
            SportEvent(
                time_s=hit.time_s,
                kind="hit",
                court_id=court_id,
                source="tracknetv3",
                confidence=min(1.0, max(0.0, hit.confidence)),
                verified=False,
                event_id=f"tracknet-hit-{i}",
                data={
                    "frame_index": hit.frame_index,
                    "is_smash_candidate": hit.is_smash_candidate,
                    "speed_after_px_s": hit.speed_after_px_s,
                    "angle_change_deg": hit.angle_change_deg,
                },
            )
        )
    return sorted(events, key=lambda e: e.time_s)


def shuttle_features_for_interval(
    analysis: dict[str, Any] | None,
    start_s: float,
    end_s: float,
) -> dict[str, Any]:
    """Summarize in-court active TrackNetV3 density & flight ratio inside [start_s, end_s]."""
    empty = {
        "shuttle_observed_points": 0,
        "shuttle_interpolated_points": 0,
        "shuttle_hit_count": 0,
        "shuttle_hits_per_s": 0.0,
        "shuttle_smash_count": 0,
        "shuttle_net_crossings": 0,
        "shuttle_active_ratio": 0.0,
        "shuttle_peak_speed_px_s": 0.0,
        "shuttle_score": 0.0,
    }
    if not analysis or end_s <= start_s:
        return empty
    duration_s = max(end_s - start_s, 1e-6)
    width = int(analysis.get("width") or 1920)
    height = int(analysis.get("height") or 1080)
    frame_diag = math.hypot(max(width, 1), max(height, 1))
    court_polygon = analysis.get("court_polygon")

    raw_points = [
        ShuttlePoint(**p) if isinstance(p, dict) else p
        for p in analysis.get("points", [])
        if start_s <= (p["time_s"] if isinstance(p, dict) else p.time_s) <= end_s
    ]
    observed_all = [p for p in raw_points if p.visibility == 1 and p.observation_kind == "observed"]
    interpolated = [p for p in raw_points if p.visibility == 1 and p.observation_kind == "interpolated"]
    observed_in_court, _ = filter_points_to_court_volume(observed_all, court_polygon)
    active = _filter_static_shuttle_points(observed_in_court, frame_diag=frame_diag)

    hits = []
    for h in analysis.get("hits", []):
        ht = h["time_s"] if isinstance(h, dict) else h.time_s
        if not (start_s <= ht <= end_s):
            continue
        hx = h["x"] if isinstance(h, dict) else h.x
        hy = h["y"] if isinstance(h, dict) else h.y
        if not point_in_court_airborne_volume(float(hx), float(hy), court_polygon):
            continue
        hits.append(h)

    smash_count = sum(
        1 for h in hits if (h["is_smash_candidate"] if isinstance(h, dict) else h.is_smash_candidate)
    )
    peak_speed = max(
        ((h["speed_after_px_s"] if isinstance(h, dict) else h.speed_after_px_s) for h in hits),
        default=0.0,
    )
    active_flight_s = 0.0
    if len(active) >= 2:
        min_flight_spd = frame_diag * 0.04
        for a, b in zip(active, active[1:]):
            dt = b.time_s - a.time_s
            if 0.0 < dt <= 0.5:
                spd = math.hypot(b.x - a.x, b.y - a.y) / dt
                peak_speed = max(peak_speed, spd)
                if spd >= min_flight_spd:
                    active_flight_s += dt
    active_ratio = min(1.0, active_flight_s / duration_s)
    crossings = count_net_crossings(
        active,
        analysis.get("net"),
        width=width,
        height=height,
        court_polygon=court_polygon,
    )

    # Density-based terms prevent bloated 30s dead-time clips from outscoring crisp 15s rallies.
    hits_per_s = len(hits) / max(duration_s, 1.0)
    crossings_per_s = crossings / max(duration_s, 1.0)
    hit_density_term = -math.expm1(-hits_per_s / 0.45)
    cross_density_term = -math.expm1(-crossings_per_s / 0.35)
    smash_term = -math.expm1(-smash_count / 1.5)
    speed_norm = min(1.0, peak_speed / max(frame_diag * 0.65, 1.0))
    raw_quality = 0.35 * hit_density_term + 0.30 * cross_density_term + 0.20 * smash_term + 0.15 * speed_norm
    # Active-flight damper sharply penalizes clips that are mostly dead time/walking.
    active_factor = 0.25 + 0.75 * active_ratio
    score = raw_quality * active_factor
    return {
        "shuttle_observed_points": len(active),
        "shuttle_interpolated_points": len(interpolated),
        "shuttle_hit_count": len(hits),
        "shuttle_hits_per_s": round(float(hits_per_s), 3),
        "shuttle_smash_count": smash_count,
        "shuttle_net_crossings": crossings,
        "shuttle_active_ratio": round(float(active_ratio), 4),
        "shuttle_peak_speed_px_s": round(float(peak_speed), 2),
        "shuttle_score": round(float(max(0.0, min(1.0, score))), 4),
    }


def reanalyze_shuttle_analysis(
    analysis: dict[str, Any],
    *,
    court_polygon: list[list[float]] | None = None,
    net_segment: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Re-run court volume filtering, static suppression, hits, and rallies on cached points.

    Allows existing *_shuttle.json caches to pick up updated court boundaries and
    filtering rules in milliseconds without re-running GPU TrackNetV3 inference.
    """
    updated = dict(analysis)
    width = int(updated.get("width") or 1920)
    height = int(updated.get("height") or 1080)
    duration_s = float(updated.get("duration_s") or 0.0)
    if duration_s <= 0.0 and updated.get("fps") and updated.get("frames"):
        duration_s = float(updated["frames"]) / float(updated["fps"])
    poly = court_polygon if court_polygon is not None else updated.get("court_polygon")
    net = net_segment if net_segment is not None else updated.get("net")
    raw_points = [ShuttlePoint(**p) if isinstance(p, dict) else p for p in updated.get("points", [])]
    if not raw_points:
        return updated
    observed = [p for p in raw_points if p.visibility == 1 and p.observation_kind == "observed"]
    in_court, excluded_court = filter_points_to_court_volume(observed, poly)
    frame_diag = math.hypot(max(width, 1), max(height, 1))
    active = _filter_static_shuttle_points(in_court, frame_diag=frame_diag)
    excluded_static = len(in_court) - len(active)
    hits, rallies = detect_shuttle_rallies(
        raw_points,
        duration_s,
        width=width,
        height=height,
        net_segment=net,
        court_polygon=poly,
    )
    updated["court_polygon"] = poly
    updated["net"] = net
    updated["hits"] = [asdict(h) for h in hits]
    updated["rallies"] = [asdict(r) for r in rallies]
    updated["summary"] = {
        **dict(updated.get("summary") or {}),
        "observed_points": len(observed),
        "in_court_active_points": len(active),
        "excluded_outside_court_points": excluded_court,
        "excluded_static_points": excluded_static,
        "hit_count": len(hits),
        "smash_candidate_count": sum(1 for h in hits if h.is_smash_candidate),
        "rally_count": len(rallies),
    }
    return updated


def compute_median_background(
    video_path: Path,
    *,
    sample_count: int = 16,
    width: int = TRACKNET_WIDTH,
    height: int = TRACKNET_HEIGHT,
) -> np.ndarray:
    """Estimate static court background as (3, H, W) float32 in [0, 1] for TrackNetV3 bg_mode='concat'."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video for TrackNetV3 background estimation: {video_path}")
    try:
        total = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        indices = np.linspace(0, max(total - 1, 0), num=min(sample_count, total), dtype=int)
        samples: list[np.ndarray] = []
        for idx in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = capture.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(cv2.resize(bgr, (width, height)), cv2.COLOR_BGR2RGB)
            samples.append(rgb)
        if not samples:
            raise RuntimeError(f"Could not decode any frames from {video_path}")
        median_rgb = np.median(np.stack(samples, axis=0), axis=0).astype(np.float32) / 255.0
        return np.transpose(median_rgb, (2, 0, 1))
    finally:
        capture.release()


def track_video_shuttle(
    video_path: Path,
    checkpoint_path: Path,
    *,
    device: str | None = None,
    court_path: Path | None = None,
    stride: int = 0,
    threshold: float = 0.5,
    batch_size: int = 4,
    interpolate_max_gap: int = 4,
    progress_every_s: float = 30.0,
) -> dict[str, Any]:
    """Run TrackNetV3 on GPU over a video and return JSON-serializable shuttle observations & rallies."""
    if stride < 0:
        raise ValueError("stride must be nonnegative (0 = auto ~30fps)")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    t_start = time.perf_counter()
    model, model_meta = load_tracknetv3(checkpoint_path, device=device)
    seq_len = int(model_meta["seq_len"])
    bg_mode = str(model_meta["bg_mode"])
    resolved_device = str(model_meta["device"])
    use_cuda_fp16 = resolved_device.startswith("cuda")
    t_loaded = time.perf_counter()

    bg_np = compute_median_background(video_path) if bg_mode == "concat" else None
    bg_gpu = torch.from_numpy(bg_np).to(resolved_device, dtype=torch.float32) if bg_np is not None else None
    t_bg = time.perf_counter()

    reader = open_video(str(video_path), resolved_device)
    width = reader.info.width
    height = reader.info.height
    fps = float(reader.info.fps)
    if fps <= 0:
        raise ValueError(f"Video has invalid FPS: {video_path}")
    effective_stride = resolve_shuttle_stride(fps, stride)
    court_polygon = load_polygon(court_path, width, height) if court_path else None
    net_segment = load_net(court_path, width, height) if court_path else None
    print(
        f"shuttle  device {resolved_device}; decoder {type(reader).__name__}; "
        f"stride {effective_stride} ({fps / effective_stride:.1f} fps); "
        f"batch {batch_size}; precision {'fp16' if use_cuda_fp16 else 'fp32'}",
        flush=True,
    )

    direct_points: list[ShuttlePoint] = []
    pending_windows: list[tuple[list[tuple[int, float]], torch.Tensor]] = []
    buf_meta: list[tuple[int, float]] = []
    buf_imgs: list[torch.Tensor] = []
    inference_s = 0.0
    postprocess_s = 0.0
    decode_s = 0.0
    resize_s = 0.0
    batches_run = 0
    sampled_count = 0
    next_progress_s = progress_every_s if progress_every_s > 0 else math.inf

    def _sync_gpu() -> None:
        if use_cuda_fp16:
            torch.cuda.synchronize(resolved_device)

    def flush_windows() -> None:
        nonlocal inference_s, postprocess_s, batches_run
        if not pending_windows:
            return
        x_t = torch.stack([item[1] for item in pending_windows], dim=0)
        _sync_gpu()
        t0 = time.perf_counter()
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16) if use_cuda_fp16 else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            preds = model(x_t)
        # Pre-filter empty heatmaps on GPU so only frames containing a peak >= threshold copy to CPU.
        peak_vals = preds.amax(dim=(2, 3))
        hit_coords = torch.nonzero(peak_vals >= threshold, as_tuple=False).cpu().tolist()
        hit_heatmaps = None
        if hit_coords:
            b_idx = [b for b, _ in hit_coords]
            s_idx = [s for _, s in hit_coords]
            hit_heatmaps = preds[b_idx, s_idx].to(dtype=torch.float32).cpu().numpy()
        _sync_gpu()
        inference_s += time.perf_counter() - t0
        batches_run += 1

        if hit_heatmaps is not None:
            t_post = time.perf_counter()
            for (b, s), hm in zip(hit_coords, hit_heatmaps):
                meta_seq = pending_windows[b][0]
                if s >= len(meta_seq):
                    continue
                f_idx, f_time = meta_seq[s]
                found, px, py, conf = extract_heatmap_peak(
                    hm,
                    src_width=width,
                    src_height=height,
                    threshold=threshold,
                )
                if found:
                    direct_points.append(
                        ShuttlePoint(
                            frame_index=f_idx,
                            time_s=round(f_time, 6),
                            x=round(px, 2),
                            y=round(py, 2),
                            visibility=1,
                            confidence=round(conf, 4),
                            observation_kind="observed",
                        )
                    )
            postprocess_s += time.perf_counter() - t_post
        pending_windows.clear()

    def enqueue_sequence(meta_seq: list[tuple[int, float]], imgs_seq: list[torch.Tensor]) -> None:
        padded_imgs = list(imgs_seq)
        while len(padded_imgs) < seq_len:
            padded_imgs.append(padded_imgs[-1])
        channels = [bg_gpu] if bg_gpu is not None else []
        channels.extend(padded_imgs)
        stacked = torch.cat(channels, dim=0)
        pending_windows.append((list(meta_seq), stacked))
        if len(pending_windows) >= batch_size:
            flush_windows()

    try:
        t_dec = time.perf_counter()
        for frame in reader.frames(stride=effective_stride):
            decode_s += time.perf_counter() - t_dec
            t_res = time.perf_counter()
            chw = frame.rgb.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) * (1.0 / 255.0)
            resized = F.interpolate(
                chw,
                size=(TRACKNET_HEIGHT, TRACKNET_WIDTH),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            resize_s += time.perf_counter() - t_res
            buf_meta.append((frame.index, frame.time_s))
            buf_imgs.append(resized)
            sampled_count += 1
            if len(buf_meta) == seq_len:
                enqueue_sequence(buf_meta, buf_imgs)
                buf_meta.clear()
                buf_imgs.clear()
            if frame.time_s >= next_progress_s:
                print(
                    f"progress shuttle {frame.time_s:.1f} s of video, {sampled_count} sampled frames, "
                    f"{time.perf_counter() - t_start:.1f} s elapsed",
                    flush=True,
                )
                next_progress_s = frame.time_s + progress_every_s
            t_dec = time.perf_counter()
        if buf_meta:
            enqueue_sequence(buf_meta, buf_imgs)
        flush_windows()
    finally:
        pending_windows.clear()
        buf_imgs.clear()
        del model
        if bg_gpu is not None:
            del bg_gpu
        if use_cuda_fp16:
            torch.cuda.empty_cache()

    frame_index = reader.frames_decoded
    duration_s = frame_index / fps if frame_index > 0 else 0.0
    in_court_direct, excluded_outside_court = filter_points_to_court_volume(direct_points, court_polygon)
    frame_diag = math.hypot(max(width, 1), max(height, 1))
    active_direct = _filter_static_shuttle_points(in_court_direct, frame_diag=frame_diag)
    excluded_static = len(in_court_direct) - len(active_direct)
    all_points = interpolate_short_gaps(
        direct_points,
        max_gap_frames=interpolate_max_gap,
        fps=fps / effective_stride,
        stride=effective_stride,
    )
    hits, rallies = detect_shuttle_rallies(
        all_points,
        duration_s,
        width=width,
        height=height,
        net_segment=net_segment,
        court_polygon=court_polygon,
    )
    total_s = time.perf_counter() - t_start
    return {
        "video": str(video_path.resolve()),
        "source_identity": file_identity(video_path),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_identity": file_identity(checkpoint_path),
        "model": {
            "name": "tracknetv3",
            "seq_len": seq_len,
            "bg_mode": bg_mode,
            "input_size": [TRACKNET_WIDTH, TRACKNET_HEIGHT],
            "device": resolved_device,
            "decoder": type(reader).__name__,
            "precision": "fp16" if use_cuda_fp16 else "fp32",
        },
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frame_index,
        "stride": effective_stride,
        "requested_stride": stride,
        "duration_s": round(duration_s, 4),
        "court_polygon": court_polygon,
        "net": net_segment,
        "timing": {
            "load_s": round(t_loaded - t_start, 4),
            "background_s": round(t_bg - t_loaded, 4),
            "decode_s": round(decode_s, 4),
            "resize_s": round(resize_s, 4),
            "inference_s": round(inference_s, 4),
            "postprocess_s": round(postprocess_s, 4),
            "total_s": round(total_s, 4),
            "batches": batches_run,
        },
        "summary": {
            "observed_points": len(direct_points),
            "in_court_active_points": len(active_direct),
            "excluded_outside_court_points": excluded_outside_court,
            "excluded_static_points": excluded_static,
            "interpolated_points": len(all_points) - len(direct_points),
            "hit_count": len(hits),
            "smash_candidate_count": sum(1 for h in hits if h.is_smash_candidate),
            "rally_count": len(rallies),
        },
        "points": [asdict(p) for p in all_points],
        "hits": [asdict(h) for h in hits],
        "rallies": [asdict(r) for r in rallies],
        "note": (
            "TrackNetV3 observations separate direct heatmap detections (`observed`) from "
            "short-gap linear fills (`interpolated`). Rally boundaries are unverified estimates."
        ),
    }


def load_shuttle_evidence(path: Path, video: Path) -> dict[str, Any]:
    """Load and validate saved TrackNetV3 evidence against the target source video."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if Path(data["video"]).resolve() != video.resolve():
        raise ValueError("Shuttle evidence belongs to a different source video")
    if data.get("source_identity") is not None and data["source_identity"] != file_identity(video):
        raise ValueError("Source video changed since shuttle tracking")
    return data


def to_model_evidence_stream(analysis: dict[str, Any], video_path: Path) -> dict[str, Any]:
    """Convert TrackNetV3 output into the standard `model_evidence.py` external stream schema."""
    width = int(analysis["width"])
    height = int(analysis["height"])
    half_box = max(4.0, min(width, height) * 0.006)
    rows = []
    for p in sorted(analysis.get("points", []), key=lambda item: int(item["frame_index"])):
        if p.get("visibility", 0) != 1:
            continue
        px = min(max(0.0, float(p["x"])), float(width - 1))
        py = min(max(0.0, float(p["y"])), float(height - 1))
        x1 = max(0.0, px - half_box)
        y1 = max(0.0, py - half_box)
        x2 = min(float(width), max(x1 + 1.0, px + half_box))
        y2 = min(float(height), max(y1 + 1.0, py + half_box))
        rows.append(
            {
                "frame_index": int(p["frame_index"]),
                "time_s": float(p["time_s"]),
                "time_basis": "source_decoder",
                "crop": [0, 0, width, height],
                "objects": [
                    {
                        "label": "shuttlecock",
                        "confidence": float(p["confidence"]),
                        "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "point": [round(px, 2), round(py, 2)],
                        "geometry_kind": "point",
                        "observation_kind": str(p.get("observation_kind", "observed")),
                    }
                ],
            }
        )
    ckpt_name = Path(str(analysis.get("checkpoint", DEFAULT_TRACKNET_MODEL))).name or DEFAULT_TRACKNET_MODEL
    device_name = str(analysis.get("model", {}).get("device", "gpu"))
    return {
        "schema_version": 1,
        "video": str(video_path.resolve()),
        "source_identity": analysis.get("source_identity", file_identity(video_path)),
        "model": {
            "name": "tracknetv3",
            "checkpoint_id": ckpt_name,
            "backend": f"pytorch:{device_name}",
            "run_id": f"tracknetv3-{ckpt_name}",
            "role": "ball_shuttle_tracker",
            "checkpoint_identity": analysis.get("checkpoint_identity"),
        },
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / DEFAULT_TRACKNET_MODEL,
        help=f"TrackNetV3 checkpoint path (default: models/{DEFAULT_TRACKNET_MODEL})",
    )
    parser.add_argument("--court", type=Path, help="optional court.json with polygon and net segment")
    parser.add_argument("--device", help="GPU device (cuda:0 or mps; default: auto)")
    parser.add_argument("--stride", type=int, default=0, help="frame stride (0 = auto ~30fps matching TrackNetV3 training rate)")
    parser.add_argument("--threshold", type=float, default=0.5, help="heatmap peak probability threshold in (0, 1]")
    parser.add_argument("--batch-size", type=int, default=4, help="TrackNetV3 sequence batch size")
    parser.add_argument("--interpolate-gap", type=int, default=4, help="max missing frames to interpolate for continuity")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/shuttle"))
    args = parser.parse_args(argv)
    if args.stride < 0 or args.batch_size < 1 or args.interpolate_gap < 0:
        parser.error("--stride and --interpolate-gap must be nonnegative; --batch-size positive")
    if not math.isfinite(args.threshold) or not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")

    result = track_video_shuttle(
        args.video,
        args.model,
        device=args.device,
        court_path=args.court,
        stride=args.stride,
        threshold=args.threshold,
        batch_size=args.batch_size,
        interpolate_max_gap=args.interpolate_gap,
    )
    out_path = write_json_atomic(args.out_dir / f"{args.video.stem}_shuttle.json", result)
    summary = result["summary"]
    print(
        f"shuttle  {summary['observed_points']} observed (+{summary['interpolated_points']} interpolated), "
        f"{summary['hit_count']} hit(s) ({summary['smash_candidate_count']} smash candidates), "
        f"{summary['rally_count']} rally candidate(s) in {result['timing']['total_s']:.2f} s"
    )
    print(f"saved    {out_path}")


if __name__ == "__main__":
    main()
