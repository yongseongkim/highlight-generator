"""Select full rallies or scoring plays from sport-event observations.

Boundary observations come from a detector or annotation file. Motion seeds offer
bounded context proposals without requiring complete event/rally detection, and
can be enriched with TrackNetV3 shuttle trajectories, CPU audio DSP events, and
optional OpenAI-compatible Vision API reranking.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import html
import json
import math
import os
from pathlib import Path
import time

from worker.contracts import (
    DEFAULT_VIDEO_ENCODER,
    VIDEO_ENCODERS,
    resolve_candidate_pool_limit,
    resolve_recommended_limits,
    validate_vlm_pair,
)
from worker.highlight.activity import activity_events, court_activity
from worker.highlight.audio import analyze_video_audio, load_audio_evidence
from worker.highlight.court import Court, load_net, load_polygon
from worker.highlight.debug_overlay import DebugOverlayRenderer
from worker.highlight.io_utils import write_json_atomic
from worker.highlight.game_units import (
    SportEvent,
    badminton_units,
    refine_motion_units_with_shuttle,
    score_units,
    scoring_units,
    select_units,
)
from worker.highlight.motion import expand_seeds, find_seeds, motion_samples
from worker.highlight.pattern_signals import highlight_candidates, mine_actions, sam_support
from worker.highlight.patterns import ClipExporter, _reel, export_clips, export_thumbnails, load_evidence
from worker.highlight.pose import file_identity, load_poses
from worker.highlight.shuttle import load_shuttle_evidence, reanalyze_shuttle_analysis
from worker.highlight.vlm_rerank import VlmConfig, rerank_candidates_with_vlm


def resolve_candidate_thumbnail_time(unit) -> tuple[float, str]:
    """Choose a representative peak timestamp and source label inside a candidate clip.

    Priority:
    1. Explicit scoring/outcome event (`basket_made`, `goal`)
    2. Highest-energy `motion_peak` event
    3. Mid-play action event (`smash`, `hit`, `serve`)
    4. Midpoint fallback between `play_start_s` and `play_end_s`
    """
    start_s = float(getattr(unit, "start_s", 0.0))
    end_s = float(getattr(unit, "end_s", start_s))
    play_start = float(getattr(unit, "play_start_s", start_s))
    play_end = float(getattr(unit, "play_end_s", end_s))
    hi = max(start_s, end_s - 0.05)

    def _clamp(t: float) -> float:
        return max(start_s, min(hi, float(t)))

    events = list(getattr(unit, "events", None) or [])
    outcomes = [e for e in events if getattr(e, "kind", None) in {"basket_made", "goal"}]
    if outcomes:
        return _clamp(outcomes[-1].time_s), "event_peak"

    motion_peaks = [e for e in events if getattr(e, "kind", None) == "motion_peak"]
    if motion_peaks:
        best_peak = max(
            motion_peaks,
            key=lambda e: float((getattr(e, "data", None) or {}).get("energy", 0.0) or 0.0),
        )
        return _clamp(best_peak.time_s), "motion_peak"

    action_events = [e for e in events if getattr(e, "kind", None) in {"smash", "hit", "serve"}]
    if action_events:
        mid = 0.5 * (play_start + play_end)
        nearest = min(action_events, key=lambda e: abs(float(e.time_s) - mid))
        return _clamp(nearest.time_s), "event_peak"

    return _clamp(0.5 * (play_start + play_end)), "midpoint_fallback"


def read_events(path: Path, video: Path, sport: str) -> list[SportEvent]:
    data = json.loads(path.read_text())
    if data.get("sport") != sport:
        raise ValueError("Event file sport does not match --sport")
    source = Path(data["video"])
    if not source.is_absolute():
        source = path.parent / source
    if source.resolve() != video.resolve():
        raise ValueError("Event observations belong to a different video")
    result = []
    for item in data["events"]:
        values = dict(item)
        values.setdefault("court_id", data.get("court_id", "main"))
        values.setdefault("source", data.get("source", "external"))
        result.append(SportEvent(**values))
    return result


def write_review(path: Path, report: dict) -> None:
    esc = html.escape
    items = report.get("candidate_clips") or report.get("selected_units", [])
    selected_count = len(report.get("selected_units", []))
    total_units = len(report.get("units", items))
    note = ("Strong motion peaks anchor these bounded context proposals. Local lulls and search limits are editorial cuts, not verified rally boundaries or scores."
            if report["mode"] == "motion_seed_expansion" else
            "Pose activity alone cannot establish service or ground contact. These are activity-boundary proposals."
            if report["mode"] == "pose_activity_estimates" else
            "Units follow the supplied sport events. Verification flags come from the event source, independently of highlight ranking.")

    reels_html = []
    if report.get("reel"):
        reels_html.append(
            f'<div class="reel-card"><h3>추천 하이라이트 합본 ({selected_count}개)</h3>'
            f'<video controls preload="none" src="{esc(report["reel"], quote=True)}"></video></div>'
        )
    if report.get("debug_reel"):
        reels_html.append(
            f'<div class="reel-card"><h3>추천 디버그 오버레이 합본</h3>'
            f'<video controls preload="none" src="{esc(report["debug_reel"], quote=True)}"></video></div>'
        )
    reels_section = f'<section class="reels">{"".join(reels_html)}</section>' if reels_html else ""

    cards = []
    for idx, unit in enumerate(items, 1):
        rank = int(unit.get("rank", idx))
        recommended = bool(unit.get("recommended", True))
        poster_attr = f' poster="{esc(unit["thumbnail"], quote=True)}"' if unit.get("thumbnail") else ""
        media = (
            f'<video controls preload="none"{poster_attr} src="{esc(unit["clip"], quote=True)}"></video>'
            if unit.get("clip")
            else ""
        )
        debug_media = (
            f'<details><summary>Debug overlay (pose / shuttle / audio HUD)</summary>'
            f'<video controls preload="none" src="{esc(unit["debug_clip"], quote=True)}"></video></details>'
            if unit.get("debug_clip")
            else ""
        )
        seeds = [event for event in unit.get("events", []) if event["kind"] == "motion_peak"]
        seed_note = ('<p class="meta">Motion peaks: ' + ', '.join(f'{event["time_s"]:.2f}s (energy {event["data"]["energy"]:.2f})' for event in seeds)
                     + '.</p>') if seeds else ""
        feats = unit.get("features", {})
        extras = []
        if feats.get("pose_active_ratio") is not None:
            extras.append(f'Active: {float(feats["pose_active_ratio"]) * 100:.0f}%')
        if feats.get("shuttle_hit_count") or feats.get("shuttle_net_crossings"):
            extras.append(
                f'Shuttle: {feats.get("shuttle_hit_count", 0)}h / '
                f'{feats.get("shuttle_smash_count", 0)}sm / '
                f'{feats.get("shuttle_net_crossings", 0)}net'
            )
        if feats.get("audio_hit_count") or feats.get("audio_post_cheer_z", 0) > 0:
            extras.append(
                f'Audio: {feats.get("audio_hit_count", 0)}h / '
                f'{feats.get("audio_smash_count", 0)}sm / '
                f'cheer z={feats.get("audio_post_cheer_z", 0.0):.1f}'
            )
        vlm = feats.get("vlm_review")
        if isinstance(vlm, dict):
            extras.append(
                f'VLM ({esc(str(vlm.get("decision", "")))}, {float(vlm.get("interest_score", 0)):.1f}/10): '
                f'{esc(str(vlm.get("reason", "")))}'
            )
        extra_html = f'<p class="meta">{" · ".join(extras)}</p>' if extras else ""
        rec_badge = '<span class="badge rec">추천</span>' if recommended else '<span class="badge">후보</span>'
        b_status = str(unit.get("boundary_status", "estimated"))
        boundary_badge = (
            '<span class="badge verified">경계 확인</span>'
            if b_status == "verified"
            else '<span class="badge partial">일부 확인</span>'
            if b_status == "partially_observed"
            else '<span class="badge est">ESTIMATED · 추정 경계</span>'
        )
        dur = max(0.0, float(unit["end_s"]) - float(unit["start_s"]))
        cards.append(
            f'<article class="card{" is-rec" if recommended else ""}" '
            f'data-rank="{rank}" data-chrono="{idx}" data-rec="{"1" if recommended else "0"}">'
            f'<h3>{rec_badge} <span class="badge score">#{rank}위 · {unit["ranking_score"]:.3f}</span> '
            f'{boundary_badge} '
            f'{esc(unit["unit_type"])} · {unit["play_start_s"]:.2f}–{unit["play_end_s"]:.2f}s ({dur:.1f}s)</h3>'
            f'{media}{debug_media}'
            f'<p class="meta">Boundary: {esc(unit["boundary_status"])} ({esc(unit["start_reason"])} → {esc(unit["end_reason"])}) · '
            f'Actions: {feats.get("action_match_count", 0)}</p>'
            f'{seed_note}{extra_html}</article>'
        )

    controls = (
        '<div class="controls">'
        '<button type="button" class="btn active" data-sort="rank">순위순</button>'
        '<button type="button" class="btn" data-sort="chrono">경기 시간순</button>'
        '<span class="sep"></span>'
        '<button type="button" class="btn active" data-filter="all">전체 후보</button>'
        '<button type="button" class="btn" data-filter="rec">추천만</button>'
        '<button type="button" class="btn" data-filter="top10">상위 10개</button>'
        '<button type="button" class="btn" data-filter="top20">상위 20개</button>'
        f'<span class="summary">추천 {selected_count}개 · 후보 클립 {len(items)}개 / 전체 탐지 {total_units}개</span>'
        '</div>'
    ) if cards else ""

    script = (
        '<script>'
        '(function(){var grid=document.getElementById("cards");if(!grid)return;'
        'var sort="rank",filter="all";'
        'function apply(){var els=[].slice.call(grid.children);'
        'els.sort(function(a,b){return sort==="rank"?(+a.dataset.rank)-(+b.dataset.rank):(+a.dataset.chrono)-(+b.dataset.chrono);});'
        'els.forEach(function(el){grid.appendChild(el);var r=+el.dataset.rank,rec=el.dataset.rec==="1";'
        'var show=filter==="all"||(filter==="rec"&&rec)||(filter==="top10"&&r<=10)||(filter==="top20"&&r<=20);'
        'el.style.display=show?"":"none";});}'
        'document.querySelectorAll("[data-sort]").forEach(function(b){b.onclick=function(){sort=b.dataset.sort;'
        'document.querySelectorAll("[data-sort]").forEach(function(x){x.classList.toggle("active",x===b);});apply();};});'
        'document.querySelectorAll("[data-filter]").forEach(function(b){b.onclick=function(){filter=b.dataset.filter;'
        'document.querySelectorAll("[data-filter]").forEach(function(x){x.classList.toggle("active",x===b);});apply();};});'
        'apply();})();</script>'
    ) if cards else ""

    path.write_text(
        '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Highlight review</title><style>'
        'body{font:15px/1.5 system-ui,-apple-system,sans-serif;max-width:1240px;margin:24px auto;padding:0 18px 48px;background:#0f1419;color:#e7edf3}'
        'h1{font-size:22px;margin:0 0 8px}p.note{color:#9ab0c4;margin:0 0 16px}'
        '.reels{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;margin:0 0 18px}'
        '.reel-card,.card{background:#182028;border:1px solid #26323f;border-radius:12px;padding:14px}'
        '.card.is-rec{border-color:#2f6b4f}.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 16px;padding:10px 12px;background:#182028;border:1px solid #26323f;border-radius:10px}'
        '.btn{background:#1c2733;color:#e7edf3;border:1px solid #26323f;border-radius:999px;padding:6px 12px;cursor:pointer;font-size:13px;font-weight:600}'
        '.btn.active{background:#1f4f7a;border-color:#4ea8ee;color:#fff}.sep{width:1px;height:20px;background:#26323f}'
        '.summary{margin-left:auto;color:#9ab0c4;font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}'
        'h3{font-size:14.5px;margin:0 0 8px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}'
        '.badge{font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:999px;background:#242f3a;color:#9ab0c4}'
        '.badge.rec{background:#144a32;color:#7ef2b8}.badge.score{background:#1a3f63;color:#8fd3ff}'
        '.badge.verified{background:#144a32;color:#7ef2b8}.badge.partial{background:#3b3216;color:#f6d365}.badge.est{background:#3d2515;color:#fdba74}'
        'video{width:100%;border-radius:8px;background:#000}p.meta{color:#9ab0c4;font-size:12.5px;margin:8px 0 0}'
        'details{margin-top:8px}summary{cursor:pointer;color:#6bc1ff;font-size:13px}'
        '</style>'
        f'<h1>경기 장면 후보 및 추천 하이라이트</h1><p class="note">{esc(note)}</p>'
        f'{reels_section}{controls}'
        + (f'<section class="grid" id="cards">{"".join(cards)}</section>{script}'
           if cards else '<p>No whole units fit the current selection criteria. No rally was shortened to fit the budget.</p>')
        + '</html>',
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--sport", required=True, choices=["badminton", "basketball", "football"])
    boundary = parser.add_mutually_exclusive_group(required=True)
    boundary.add_argument("--events", type=Path, help="timestamped serve/end or goal observations")
    boundary.add_argument("--estimate-from-poses", action="store_true", help="diagnostic activity proposals; not detected serves/landings")
    boundary.add_argument("--motion-seeds", action="store_true", help="expand dramatic motion peaks into bounded context candidates")
    parser.add_argument("--poses", type=Path, help="optional cached poses for activity or within-unit interest ranking")
    parser.add_argument("--sam-evidence", type=Path, help="reuse saved badminton detail evidence (YOLOE or SAM 3) for within-unit ranking")
    parser.add_argument("--shuttle-evidence", type=Path, help="reuse saved TrackNetV3 shuttle JSON for rally refinement and ranking")
    parser.add_argument("--audio-evidence", type=Path, help="reuse saved audio DSP event JSON (otherwise computed on CPU unless --no-audio)")
    parser.add_argument("--no-audio", action="store_true", help="skip automatic CPU audio hit/cheer DSP analysis")
    parser.add_argument("--court", type=Path, help="required whenever poses contribute")
    parser.add_argument("--court-id", default="main", help="ignore observations assigned to other courts")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/plays"))
    parser.add_argument("--max-highlights", type=int, default=0, help="recommended clip count (0 = auto duration-proportional ~0.5/min)")
    parser.add_argument("--highlight-budget", type=float, default=0.0, help="recommended reel duration budget in seconds (0 = auto 20%% of duration)")
    parser.add_argument(
        "--max-candidate-clips",
        type=int,
        default=0,
        help="candidate scene clip pool cap (0 = auto duration-proportional ~4/min, -1 = recommended clips only)",
    )
    parser.add_argument("--verified-only", action="store_true", help="only select units with both boundary observations verified")
    parser.add_argument("--idle-seconds", type=float, default=2.5)
    parser.add_argument("--motion-before", type=float, default=12, help="maximum motion context before a peak, seconds")
    parser.add_argument("--motion-after", type=float, default=8, help="maximum motion context after a peak, seconds")
    parser.add_argument("--pre-seconds", type=float, default=0.65, help="clip lead-in padding before play_start_s, seconds (default: 0.65)")
    parser.add_argument("--post-seconds", type=float, default=0.75, help="clip follow-through padding after play_end_s, seconds (default: 0.75)")
    parser.add_argument("--seed-percentile", type=float, default=95, help="video-relative motion gate in [50, 100)")
    parser.add_argument("--vlm-api-url", help="optional OpenAI-compatible Vision API URL (e.g. Gemini/OpenAI/local Qwen3-VL)")
    parser.add_argument("--vlm-model", help="VLM model ID for candidate reranking")
    parser.add_argument("--vlm-api-key", help="optional API key (prefer VLM_API_KEY env var over CLI arg)")
    parser.add_argument("--vlm-top-k", type=int, default=12, help="max top candidates sent to VLM reranker (default: 12)")
    parser.add_argument("--vlm-keyframes", type=int, default=4, help="keyframes per candidate sent to VLM (default: 4)")
    parser.add_argument("--vlm-weight", type=float, default=0.5, help="blend weight for VLM score in [0, 1] (default: 0.5)")
    parser.add_argument(
        "--video-encoder",
        choices=list(VIDEO_ENCODERS),
        default=DEFAULT_VIDEO_ENCODER,
        help=f"FFmpeg H.264 encoder for review clips (default: {DEFAULT_VIDEO_ENCODER})",
    )
    parser.add_argument("--no-clips", action="store_true")
    parser.add_argument("--reel", action="store_true")
    parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help="export selected highlight clips with pose, court, shuttle, audio, and energy HUD overlays",
    )
    args = parser.parse_args(argv)
    if args.max_highlights < 0 or not math.isfinite(args.highlight_budget) or args.highlight_budget < 0:
        parser.error("Counts and duration budget must be nonnegative")
    if args.max_candidate_clips < -1:
        parser.error("--max-candidate-clips must be -1 (recommended only), 0 (auto), or positive")
    if not math.isfinite(args.idle_seconds) or args.idle_seconds <= 0:
        parser.error("--idle-seconds must be finite and positive")
    if args.reel and args.no_clips:
        parser.error("--reel requires clip export")
    if args.debug_overlay and args.no_clips:
        parser.error("--debug-overlay requires clip export")
    if args.estimate_from_poses and (args.sport != "badminton" or args.poses is None):
        parser.error("Activity estimates require badminton and --poses")
    if args.motion_seeds and args.poses is None:
        parser.error("--motion-seeds requires --poses")
    if not all(math.isfinite(v) and v > 0 for v in (args.motion_before, args.motion_after)):
        parser.error("Motion context limits must be finite and positive")
    if not all(math.isfinite(v) and v >= 0 for v in (args.pre_seconds, args.post_seconds)):
        parser.error("--pre-seconds and --post-seconds must be finite and nonnegative")
    if not math.isfinite(args.seed_percentile) or not 50 <= args.seed_percentile < 100:
        parser.error("--seed-percentile must be in [50, 100)")
    if args.poses is not None and args.court is None:
        parser.error("--poses requires --court so other courts cannot contribute")
    if args.sam_evidence and (args.sport != "badminton" or args.poses is None):
        parser.error("--sam-evidence requires badminton and --poses")
    try:
        validate_vlm_pair(args.vlm_api_url, args.vlm_model)
    except ValueError as exc:
        parser.error(str(exc))

    vlm_config: VlmConfig | None = None
    if args.vlm_api_url and args.vlm_model:
        try:
            vlm_config = VlmConfig(
                api_url=args.vlm_api_url,
                model=args.vlm_model,
                api_key=args.vlm_api_key or os.environ.get("VLM_API_KEY") or None,
                top_k=args.vlm_top_k,
                keyframes_per_candidate=args.vlm_keyframes,
                vlm_weight=args.vlm_weight,
            )
        except ValueError as exc:
            parser.error(str(exc))

    started = time.perf_counter()
    timings = {"yolo_calls": 0, "sam_calls": 0}
    poses = meta = court = None
    if args.poses is not None:
        poses, meta = load_poses(args.poses)
        if Path(meta["video"]).resolve() != args.video.resolve():
            parser.error("Pose archive belongs to another video")
        if meta.get("source_identity") is not None and meta["source_identity"] != file_identity(args.video):
            parser.error("Source video changed since pose extraction")
        if not math.isfinite(meta["fps"]) or meta["fps"] <= 0 or meta["frames"] <= 0:
            parser.error("Pose archive must have a positive frame rate and frame count")
        duration = meta["frames"] / meta["fps"]
        court = Court(meta["width"], meta["height"], meta["fps"],
                      load_polygon(args.court, meta["width"], meta["height"]), [], "manual",
                      "Only players inside the selected court contribute.", load_net(args.court, meta["width"], meta["height"]))
    else:
        import cv2
        capture = cv2.VideoCapture(str(args.video))
        try:
            if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) <= 0:
                parser.error("Cannot read source video duration")
            duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
        finally:
            capture.release()

    shuttle_analysis = None
    if args.shuttle_evidence is not None:
        try:
            shuttle_analysis = load_shuttle_evidence(args.shuttle_evidence, args.video)
            if court is not None:
                shuttle_analysis = reanalyze_shuttle_analysis(
                    shuttle_analysis,
                    court_polygon=court.polygon,
                    net_segment=court.net,
                )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))

    audio_analysis = None
    audio_saved_name = None
    t_audio = time.perf_counter()
    if args.audio_evidence is not None:
        try:
            audio_analysis = load_audio_evidence(args.audio_evidence, args.video)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
    elif not args.no_audio:
        audio_analysis = analyze_video_audio(args.video)
    timings["audio_stage_s"] = time.perf_counter() - t_audio

    samples = []
    diagnostics = {}
    t0 = time.perf_counter()
    if args.motion_seeds:
        samples, diagnostics = motion_samples(poses, court)
        events, threshold = find_seeds(samples, args.court_id, args.seed_percentile)
        units = expand_seeds(samples, events, duration, args.sport, args.court_id,
                             before_s=args.motion_before, after_s=args.motion_after)
        if args.sport == "badminton" and (shuttle_analysis is not None or samples):
            units = refine_motion_units_with_shuttle(
                units,
                shuttle_analysis,
                duration,
                court_id=args.court_id,
                activity_samples=samples,
                pre_s=args.pre_seconds,
                post_s=args.post_seconds,
            )
            diagnostics["shuttle_rallies_available"] = len(shuttle_analysis.get("rallies", [])) if shuttle_analysis else 0
            diagnostics["clip_pre_seconds"] = args.pre_seconds
            diagnostics["clip_post_seconds"] = args.post_seconds
        diagnostics.update(seed_threshold=threshold, seed_count=len(events), context_candidates=len(units))
        mode = "motion_seed_expansion"
    elif args.estimate_from_poses:
        samples = court_activity(poses, court)
        events = activity_events(samples, args.court_id, idle_s=args.idle_seconds)
        mode = "pose_activity_estimates"
    else:
        try:
            events = read_events(args.events, args.video, args.sport)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
        mode = "sport_events"
    if args.motion_seeds:
        pass  # Motion contexts remain separate from event-defined rallies/scores.
    elif args.sport == "badminton":
        units = badminton_units(
            events,
            duration,
            args.court_id,
            pre_s=args.pre_seconds,
            post_s=args.post_seconds,
            allow_activity_estimates=args.estimate_from_poses,
        )
    else:
        units = scoring_units(events, args.sport, duration, args.court_id, post_s=args.post_seconds)
    timings["unit_detection_s"] = time.perf_counter() - t0
    # Pose patterns, shuttle physics, and audio peaks are auxiliary ranking signals;
    # they cannot verify an official boundary or manufacture a basketball/football goal.
    t0 = time.perf_counter()
    actions = []
    details = []
    if poses is not None and args.sport == "badminton":
        if args.sam_evidence:
            try:
                evidence, details = load_evidence(args.sam_evidence, args.video)
                if evidence.get("court") and (evidence["court"]["width"], evidence["court"]["height"]) != (meta["width"], meta["height"]):
                    parser.error("SAM evidence and pose archive use different image geometry")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                parser.error(str(exc))
        matches, _ = mine_actions(poses, court, duration)
        actions = highlight_candidates(matches)
        for action in actions:
            action.sam = sam_support(action, poses, details, court)

    score_units(
        units,
        actions,
        shuttle_analysis=shuttle_analysis,
        audio_analysis=audio_analysis,
        activity_samples=samples if args.motion_seeds else None,
    )

    vlm_report = None
    candidates_for_selection = units
    if vlm_config is not None and units:
        t_vlm = time.perf_counter()
        candidates_for_selection, vlm_report = rerank_candidates_with_vlm(args.video, units, vlm_config)
        timings["vlm_rerank_s"] = time.perf_counter() - t_vlm
    eff_max_highlights, eff_budget_s = resolve_recommended_limits(
        duration,
        max_highlights=args.max_highlights,
        highlight_budget=args.highlight_budget,
    )
    selected = select_units(
        candidates_for_selection,
        max_highlights=eff_max_highlights,
        budget_s=eff_budget_s,
        verified_only=args.verified_only,
    )
    eligible_for_ranking = [
        u for u in candidates_for_selection if not args.verified_only or u.boundary_status == "verified"
    ]
    ranked_all = sorted(eligible_for_ranking, key=lambda u: (-u.ranking_score, u.play_start_s))
    rank_map = {id(u): rank for rank, u in enumerate(ranked_all, 1)}
    selected_ids = {id(u) for u in selected}
    pool_limit = resolve_candidate_pool_limit(
        duration,
        max_candidate_clips=args.max_candidate_clips,
        min_required=len(selected),
    )
    exported_pool = list(selected)
    for unit in ranked_all:
        if len(exported_pool) >= pool_limit:
            break
        if id(unit) in selected_ids:
            continue
        if args.verified_only and unit.boundary_status != "verified":
            continue
        if unit.end_s <= unit.start_s:
            continue
        exported_pool.append(unit)
    exported_pool.sort(key=lambda u: (u.play_start_s, u.play_end_s))

    timings["interest_ranking_s"] = time.perf_counter() - t0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if audio_analysis is not None and args.audio_evidence is None:
        audio_out = write_json_atomic(args.out_dir / f"{args.video.stem}_audio.json", audio_analysis)
        audio_saved_name = audio_out.name
    vlm_saved_name = None
    if vlm_report is not None:
        vlm_out = write_json_atomic(args.out_dir / "vlm_review.json", vlm_report, ensure_ascii=False)
        vlm_saved_name = vlm_out.name

    t0 = time.perf_counter()
    clips, debug_clips, candidate_windows, selected_windows = [], [], [], []
    exporter = None if args.no_clips else ClipExporter(args.video_encoder)
    clips_dir = args.out_dir / "clips"
    if exporter is not None and exported_pool:
        clips_dir.mkdir(parents=True, exist_ok=True)
    debug_renderer = (
        DebugOverlayRenderer(
            video=args.video,
            exporter=exporter,
            poses=poses,
            court=court,
            shuttle_analysis=shuttle_analysis,
            audio_analysis=audio_analysis,
            sam_details=details,
            activity_samples=samples if args.motion_seeds else None,
        )
        if args.debug_overlay and exporter is not None and selected
        else None
    )
    debug_elapsed = 0.0
    clip_jobs: list[tuple[Path, float, float, Path]] = []
    thumb_jobs: list[tuple[Path, float, Path]] = []
    thumb_window_map: list[tuple[dict, Path]] = []
    debug_jobs: list[tuple[object, Path, int]] = []
    for i, unit in enumerate(exported_pool, 1):
        is_recommended = id(unit) in selected_ids
        rank = rank_map.get(id(unit), i)
        thumb_time_s, thumb_source = resolve_candidate_thumbnail_time(unit)
        window = {
            **asdict(unit),
            "id": f"c{i:03d}",
            "rank": rank,
            "recommended": is_recommended,
            "boundary_status": unit.boundary_status,
            "thumbnail_time_s": round(thumb_time_s, 2),
            "thumbnail_source": thumb_source,
        }
        if exporter is not None:
            clip = clips_dir / f"{args.video.stem}_clip{i:03d}_{unit.unit_type}.mp4"
            clip_jobs.append((args.video, unit.start_s, unit.end_s, clip))
            window["clip"] = f"clips/{clip.name}"
            thumb = clips_dir / f"{args.video.stem}_clip{i:03d}_{unit.unit_type}.jpg"
            thumb_jobs.append((args.video, thumb_time_s, thumb))
            thumb_window_map.append((window, thumb))
            if is_recommended:
                clips.append(clip)
        if is_recommended:
            if debug_renderer is not None:
                debug_clip = clips_dir / f"{args.video.stem}_clip{i:03d}_{unit.unit_type}_debug.mp4"
                debug_jobs.append((unit, debug_clip, rank))
                window["debug_clip"] = f"clips/{debug_clip.name}"
                debug_clips.append(debug_clip)
            selected_windows.append(window)
        candidate_windows.append(window)

    export_workers = export_clips(exporter, clip_jobs) if (exporter is not None and clip_jobs) else 0
    if exporter is not None and thumb_jobs:
        written_thumbs = export_thumbnails(exporter, thumb_jobs)
        for window, thumb in thumb_window_map:
            if thumb in written_thumbs:
                window["thumbnail"] = f"clips/{thumb.name}"

    if debug_renderer is not None and debug_jobs:
        t_dbg = time.perf_counter()
        for unit, debug_clip, rank in debug_jobs:
            debug_renderer.render_unit(unit, debug_clip, rank=rank)
        debug_elapsed += time.perf_counter() - t_dbg

    reel = args.out_dir / f"{args.video.stem}_plays.mp4"
    if args.reel and clips:
        _reel(clips, reel)
    debug_reel = args.out_dir / f"{args.video.stem}_plays_debug.mp4"
    if args.reel and debug_clips:
        t_dbg = time.perf_counter()
        _reel(debug_clips, debug_reel)
        debug_elapsed += time.perf_counter() - t_dbg
    timings["export_s"] = time.perf_counter() - t0
    if exporter is not None and clip_jobs:
        timings["export_workers"] = export_workers
    if args.debug_overlay:
        timings["debug_overlay_s"] = debug_elapsed
    timings["total_before_json_s"] = time.perf_counter() - started
    selection_policy = {
        "duration_s": round(float(duration), 2),
        "requested_max_highlights": args.max_highlights,
        "effective_max_highlights": eff_max_highlights,
        "requested_highlight_budget_s": args.highlight_budget,
        "effective_highlight_budget_s": eff_budget_s,
        "requested_max_candidate_clips": args.max_candidate_clips,
        "effective_candidate_clip_limit": pool_limit,
        "exported_candidate_count": len(candidate_windows),
        "recommended_count": len(selected_windows),
    }
    report = {
        "video": str(args.video.resolve()),
        "sport": args.sport,
        "mode": mode,
        "court_id": args.court_id,
        "duration_s": duration,
        "court": asdict(court) if court else None,
        "events_source": str(args.events.resolve()) if args.events else None,
        "poses_source": str(args.poses.resolve()) if args.poses else None,
        "sam_evidence": str(args.sam_evidence.resolve()) if args.sam_evidence else None,
        "sam_evidence_frames_reused": len(details),
        "shuttle_evidence": str(args.shuttle_evidence.resolve()) if args.shuttle_evidence else None,
        "shuttle_summary": shuttle_analysis.get("summary") if shuttle_analysis else None,
        "audio_evidence": str(args.audio_evidence.resolve()) if args.audio_evidence else audio_saved_name,
        "audio_summary": audio_analysis.get("summary") if audio_analysis else None,
        "vlm_review": vlm_saved_name,
        "vlm_summary": (
            {
                "model": vlm_report["model"],
                "reviewed_count": vlm_report["reviewed_count"],
                "accepted_count": vlm_report["accepted_count"],
                "rejected_count": vlm_report["rejected_count"],
            }
            if vlm_report
            else None
        ),
        "video_encoder": args.video_encoder,
        "video_encoder_actual": exporter.resolved_encoder if exporter is not None else None,
        "timing": timings,
        "events": [asdict(e) for e in events],
        "activity_samples": samples,
        "diagnostics": diagnostics,
        "selection_policy": selection_policy,
        "units": [{**asdict(u), "boundary_status": u.boundary_status} for u in units],
        "candidate_clips": candidate_windows,
        "selected_units": selected_windows,
        "reel": reel.name if args.reel and clips else None,
        "debug_reel": debug_reel.name if args.reel and debug_clips else None,
        "note": (
            "Motion seed cuts are bounded context proposals around strong motion peaks; local lulls or search limits do not verify rally boundaries."
            if mode == "motion_seed_expansion" else
            "Pose activity estimates do not verify serves or shuttle landings."
            if mode == "pose_activity_estimates" else
            "Whole-unit selection never cuts a rally to fit a budget; verification is separate from ranking."
        ),
    }
    json_path = write_json_atomic(args.out_dir / f"{args.video.stem}_plays.json", report)
    write_review(args.out_dir / "review.html", report)
    print(
        f"units    {len(selected)} recommended / {len(exported_pool)} exported / {len(units)} total "
        f"(rec {sum(u.end_s - u.start_s for u in selected):.1f}s)"
    )
    print(f"saved    {json_path}")


if __name__ == "__main__":
    main()
