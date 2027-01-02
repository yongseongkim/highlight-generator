"""Court pre-validation and uncompressed result.tar packaging for worker runs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tarfile
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
MIN_NORMALIZED_COURT_AREA = 0.005
MIN_NORMALIZED_NET_LENGTH = 0.05


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _polygon_area(points: list[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return 0.5 * abs(total)


def _is_strictly_convex_quad(points: list[tuple[float, float]]) -> bool:
    crosses: list[float] = []
    for i in range(4):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % 4]
        x2, y2 = points[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        crosses.append(cross)
    return all(c > 0 for c in crosses) or all(c < 0 for c in crosses)


def validate_court_config(config: Any) -> dict[str, Any]:
    """Validate court.json before downloading video or booting GPU inference.

    Matches `worker.highlight.court.load_polygon` and `worker.highlight.court.load_net` rules
    without requiring OpenCV so both backend and worker can reject bad polygons fast.
    """
    if not isinstance(config, dict):
        raise ValueError("court.json must be a JSON object")
    raw_polygon = config.get("polygon")
    if not isinstance(raw_polygon, list) or len(raw_polygon) != 4:
        raise ValueError("court.json 'polygon' must contain four [x, y] corners in perimeter order")
    points: list[tuple[float, float]] = []
    for corner in raw_polygon:
        if not isinstance(corner, list) or len(corner) != 2 or not all(_is_finite_number(v) for v in corner):
            raise ValueError("Each court polygon corner must be two finite numbers [x, y]")
        points.append((float(corner[0]), float(corner[1])))

    normalized = config.get("normalized", False)
    if not isinstance(normalized, bool):
        raise ValueError("court.json 'normalized' must be a boolean")

    if normalized:
        if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in points):
            raise ValueError("Normalized court corners must lie within [0, 1]")
        if not _is_strictly_convex_quad(points) or _polygon_area(points) < MIN_NORMALIZED_COURT_AREA:
            raise ValueError("Normalized court corners must form a convex quadrilateral with area >= 0.5%")
    else:
        if any(x < 0.0 or y < 0.0 for x, y in points):
            raise ValueError("Pixel court corners must be nonnegative")
        if not _is_strictly_convex_quad(points) or _polygon_area(points) <= 0.0:
            raise ValueError("Pixel court corners must form a convex quadrilateral with positive area")

    raw_net = config.get("net")
    if raw_net is not None:
        if not isinstance(raw_net, list) or len(raw_net) != 2:
            raise ValueError("court.json 'net' must contain two [x, y] endpoints")
        net_pts: list[tuple[float, float]] = []
        for pt in raw_net:
            if not isinstance(pt, list) or len(pt) != 2 or not all(_is_finite_number(v) for v in pt):
                raise ValueError("Each net endpoint must be two finite numbers [x, y]")
            net_pts.append((float(pt[0]), float(pt[1])))
        (ax, ay), (bx, by) = net_pts
        length = math.hypot(bx - ax, by - ay)
        if normalized:
            if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in net_pts):
                raise ValueError("Normalized net endpoints must lie within [0, 1]")
            if length < MIN_NORMALIZED_NET_LENGTH:
                raise ValueError("Normalized net segment length must be >= 0.05")
        else:
            if any(x < 0.0 or y < 0.0 for x, y in net_pts) or length <= 0.0:
                raise ValueError("Pixel net endpoints must be nonnegative with positive length")

    return config


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_plays_relpath(plays_dir: Path, raw_rel: str) -> tuple[str, Path]:
    """Safely resolve a relative artifact path inside plays_dir (e.g. 'clips/foo.mp4')."""
    rel_path = Path(raw_rel)
    if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
        raise ValueError(f"Unsafe plays artifact path: {raw_rel!r}")
    plays_root = plays_dir.resolve()
    resolved = (plays_root / rel_path).resolve()
    if not resolved.is_relative_to(plays_root):
        raise ValueError(f"plays artifact escapes plays_dir: {raw_rel!r}")
    return f"plays/{rel_path.as_posix()}", resolved


def collect_output_files(
    *,
    video_stem: str,
    court_path: Path,
    detect_dir: Path,
    plays_dir: Path,
) -> tuple[list[tuple[str, Path]], dict[str, Any]]:
    """Collect expected detect/plays artifacts and verify required files exist."""
    poses_path = detect_dir / f"{video_stem}_poses.npz"
    highlights_path = detect_dir / f"{video_stem}_highlights.json"
    plays_json_path = plays_dir / f"{video_stem}_plays.json"
    review_html_path = plays_dir / "review.html"

    required = [
        ("court.json", court_path),
        (f"detect/{poses_path.name}", poses_path),
        (f"detect/{highlights_path.name}", highlights_path),
        (f"plays/{plays_json_path.name}", plays_json_path),
        ("plays/review.html", review_html_path),
    ]
    missing = [str(src) for _, src in required if not src.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required worker output artifact(s): {', '.join(missing)}")

    plays_report = json.loads(plays_json_path.read_text(encoding="utf-8"))
    members: list[tuple[str, Path]] = list(required)
    seen_arcnames = {arc for arc, _ in members}

    def _add_member(arc: str, src: Path) -> None:
        if arc not in seen_arcnames:
            members.append((arc, src))
            seen_arcnames.add(arc)

    reel_arc: str | None = None
    reel_name = plays_report.get("reel")
    if reel_name:
        reel_arc, reel_path = _resolve_plays_relpath(plays_dir, str(reel_name))
        if not reel_path.is_file():
            raise FileNotFoundError(f"plays.json references missing reel: {reel_path}")
        _add_member(reel_arc, reel_path)

    debug_reel_arc: str | None = None
    debug_reel_name = plays_report.get("debug_reel")
    if debug_reel_name:
        debug_reel_arc, debug_reel_path = _resolve_plays_relpath(plays_dir, str(debug_reel_name))
        if debug_reel_path.is_file():
            _add_member(debug_reel_arc, debug_reel_path)
        else:
            debug_reel_arc = None

    raw_candidates = plays_report.get("candidate_clips")
    if not isinstance(raw_candidates, list):
        raw_candidates = plays_report.get("selected_units", [])

    clip_arcs: list[str] = []
    candidate_clips_meta: list[dict[str, Any]] = []
    for idx, unit in enumerate(raw_candidates, 1):
        clip_name = unit.get("clip")
        if not clip_name:
            continue
        clip_arc, clip_path = _resolve_plays_relpath(plays_dir, str(clip_name))
        if not clip_path.is_file():
            raise FileNotFoundError(f"plays.json references missing clip: {clip_path}")
        _add_member(clip_arc, clip_path)

        debug_clip_arc: str | None = None
        if unit.get("debug_clip"):
            d_arc, d_path = _resolve_plays_relpath(plays_dir, str(unit["debug_clip"]))
            if d_path.is_file():
                _add_member(d_arc, d_path)
                debug_clip_arc = d_arc

        thumb_arc: str | None = None
        if unit.get("thumbnail"):
            t_arc, t_path = _resolve_plays_relpath(plays_dir, str(unit["thumbnail"]))
            if t_path.is_file():
                _add_member(t_arc, t_path)
                thumb_arc = t_arc

        recommended = bool(unit.get("recommended", True))
        if recommended:
            clip_arcs.append(clip_arc)
        feats = unit.get("features") or {}
        start_s = float(unit.get("start_s", 0.0))
        end_s = float(unit.get("end_s", 0.0))
        thumb_time_raw = unit.get("thumbnail_time_s")
        candidate_clips_meta.append({
            "id": str(unit.get("id") or f"c{idx:03d}"),
            "rank": int(unit.get("rank", idx)),
            "recommended": recommended,
            "path": clip_arc,
            "clip_name": clip_path.name,
            "debug_path": debug_clip_arc,
            "thumbnail_path": thumb_arc,
            "thumbnail_time_s": round(float(thumb_time_raw), 2) if _is_finite_number(thumb_time_raw) else None,
            "thumbnail_source": str(unit["thumbnail_source"]) if unit.get("thumbnail_source") else None,
            "unit_type": str(unit.get("unit_type", "motion_candidate")),
            "play_start_s": round(float(unit.get("play_start_s", start_s)), 2),
            "play_end_s": round(float(unit.get("play_end_s", end_s)), 2),
            "start_s": round(start_s, 2),
            "end_s": round(end_s, 2),
            "duration_s": round(max(0.0, end_s - start_s), 2),
            "ranking_score": round(float(unit.get("ranking_score", 0.0)), 4),
            "start_reason": str(unit.get("start_reason", "")),
            "end_reason": str(unit.get("end_reason", "")),
            "boundary_status": str(unit.get("boundary_status", "estimated")),
            "pose_active_ratio": feats.get("pose_active_ratio"),
            "shuttle_hit_count": int(feats.get("shuttle_hit_count", 0) or 0),
            "shuttle_smash_count": int(feats.get("shuttle_smash_count", 0) or 0),
            "shuttle_net_crossings": int(feats.get("shuttle_net_crossings", 0) or 0),
            "audio_hit_count": int(feats.get("audio_hit_count", 0) or 0),
            "audio_smash_count": int(feats.get("audio_smash_count", 0) or 0),
            "audio_post_cheer_z": round(float(feats.get("audio_post_cheer_z", 0.0) or 0.0), 2),
        })

    # Optional court diagnostic, TrackNetV3 shuttle, audio DSP, and VLM review artifacts
    shuttle_arc: str | None = None
    for extra_name in (f"{video_stem}_court.json", f"{video_stem}_court.jpg", f"{video_stem}_shuttle.json"):
        extra_path = detect_dir / extra_name
        if extra_path.is_file():
            arc = f"detect/{extra_name}"
            if extra_name.endswith("_shuttle.json"):
                shuttle_arc = arc
            _add_member(arc, extra_path)

    audio_arc: str | None = None
    vlm_arc: str | None = None
    for extra_name in (f"{video_stem}_audio.json", "vlm_review.json"):
        extra_path = plays_dir / extra_name
        if extra_path.is_file():
            arc = f"plays/{extra_name}"
            if extra_name.endswith("_audio.json"):
                audio_arc = arc
            elif extra_name == "vlm_review.json":
                vlm_arc = arc
            _add_member(arc, extra_path)

    summary = {
        "reel": reel_arc,
        "debug_reel": debug_reel_arc,
        "clips": clip_arcs,
        "candidate_clips": candidate_clips_meta,
        "candidate_clip_count": len(candidate_clips_meta),
        "selected_unit_count": len(plays_report.get("selected_units", [])),
        "selection_policy": plays_report.get("selection_policy"),
        "review_html": "plays/review.html",
        "plays_json": f"plays/{plays_json_path.name}",
        "poses_npz": f"detect/{poses_path.name}",
        "highlights_json": f"detect/{highlights_path.name}",
        "court_json": "court.json",
        "shuttle_json": shuttle_arc,
        "audio_json": audio_arc,
        "vlm_review_json": vlm_arc,
    }
    return members, summary


def build_result_tar(
    *,
    tar_path: Path,
    job_id: str,
    sport: str,
    video_name: str,
    device: str,
    detail_backend: str,
    timings_s: dict[str, float],
    members: list[tuple[str, Path]],
    summary: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    """Write worker_manifest.json and pack all outputs into an uncompressed result.tar."""
    file_entries = [
        {
            "path": arcname,
            "size_bytes": src.stat().st_size,
            "sha256": _sha256_file(src),
        }
        for arcname, src in members
    ]
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "job_id": job_id,
        "sport": sport,
        "video_name": video_name,
        "device": device,
        "detail_backend": detail_backend,
        **summary,
        "timings_s": {k: round(float(v), 3) for k, v in timings_s.items()},
        "files": file_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_suffix(tar_path.suffix + ".part")
    try:
        with tarfile.open(tmp_tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
            archive.add(manifest_path, arcname="worker_manifest.json")
            for arcname, src in members:
                if arcname.startswith("/") or ".." in Path(arcname).parts:
                    raise ValueError(f"Unsafe tar member path: {arcname}")
                archive.add(src, arcname=arcname)
        tmp_tar.replace(tar_path)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        raise
    return manifest
