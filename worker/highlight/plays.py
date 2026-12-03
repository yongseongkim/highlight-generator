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

from worker.contracts import DEFAULT_VIDEO_ENCODER, VIDEO_ENCODERS, validate_vlm_pair
from worker.highlight.activity import activity_events, court_activity
from worker.highlight.audio import analyze_video_audio, load_audio_evidence
from worker.highlight.court import Court, load_net, load_polygon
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
from worker.highlight.patterns import ClipExporter, _reel, load_evidence
from worker.highlight.pose import file_identity, load_poses
from worker.highlight.shuttle import load_shuttle_evidence, reanalyze_shuttle_analysis
from worker.highlight.vlm_rerank import VlmConfig, rerank_candidates_with_vlm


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
    cards = []
    esc = html.escape
    for i, unit in enumerate(report["selected_units"], 1):
        media = f'<video controls preload="none" src="{esc(unit["clip"], quote=True)}"></video>' if unit.get("clip") else ""
        seeds = [event for event in unit["events"] if event["kind"] == "motion_peak"]
        seed_note = ('<p>Motion peaks: ' + ', '.join(f'{event["time_s"]:.2f}s (energy {event["data"]["energy"]:.2f})' for event in seeds)
                     + '. Movement intensity is a ranking signal, not a confidence probability.</p>') if seeds else ""
        feats = unit["features"]
        extras = []
        if feats.get("shuttle_hit_count") or feats.get("shuttle_net_crossings"):
            extras.append(
                f'Shuttle (TrackNetV3): {feats.get("shuttle_hit_count", 0)} hit(s), '
                f'{feats.get("shuttle_net_crossings", 0)} net crossing(s), '
                f'{feats.get("shuttle_smash_count", 0)} smash candidate(s).'
            )
        if feats.get("audio_hit_count") or feats.get("audio_post_cheer_z", 0) > 0:
            extras.append(
                f'Audio: {feats.get("audio_hit_count", 0)} hit peak(s), '
                f'{feats.get("audio_smash_count", 0)} smash audio peak(s), '
                f'post-rally cheer z={feats.get("audio_post_cheer_z", 0.0):.2f}.'
            )
        vlm = feats.get("vlm_review")
        if isinstance(vlm, dict):
            extras.append(
                f'VLM ({esc(str(vlm.get("decision", "")))}, {float(vlm.get("interest_score", 0)):.1f}/10): '
                f'{esc(str(vlm.get("reason", "")))}'
            )
        extra_html = "".join(f"<p>{line}</p>" for line in extras)
        cards.append(f'<article><h2>{i}. {esc(unit["unit_type"])} · {unit["play_start_s"]:.2f}–{unit["play_end_s"]:.2f}s</h2>'
                     f'{media}<p>Boundary status: {esc(unit["boundary_status"])}. '
                     f'Start: {esc(unit["start_reason"])}. End: {esc(unit["end_reason"])}.</p>'
                     f'<p>Interest score: {unit["ranking_score"]:.3f}; action pattern matches: {feats["action_match_count"]}.</p>'
                     f'{seed_note}{extra_html}</article>')
    note = ("Strong motion peaks anchor these bounded context proposals. Local lulls and search limits are editorial cuts, not verified rally boundaries or scores."
            if report["mode"] == "motion_seed_expansion" else
            "Pose activity alone cannot establish service or ground contact. These are activity-boundary proposals."
            if report["mode"] == "pose_activity_estimates" else
            "Units follow the supplied sport events. Verification flags come from the event source, independently of highlight ranking.")
    path.write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Game-unit highlight review</title><style>body{font:17px system-ui;max-width:1050px;margin:30px auto;padding:0 20px;background:#f4f6f8;color:#19232d}article{background:white;padding:20px;margin:20px 0;border-radius:12px}video{width:100%}p{line-height:1.5}</style>
<h1>Rallies and scoring plays</h1><p>''' + esc(note) + '</p>' + ''.join(cards) +
                    ('<p>No whole units fit the current selection criteria. No rally was shortened to fit the budget.</p>' if not cards else '') + '</html>')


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
    parser.add_argument("--max-highlights", type=int, default=5)
    parser.add_argument("--highlight-budget", type=float, default=120)
    parser.add_argument("--verified-only", action="store_true", help="only select units with both boundary observations verified")
    parser.add_argument("--idle-seconds", type=float, default=2.5)
    parser.add_argument("--motion-before", type=float, default=12, help="maximum motion context before a peak, seconds")
    parser.add_argument("--motion-after", type=float, default=8, help="maximum motion context after a peak, seconds")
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
    args = parser.parse_args(argv)
    if args.max_highlights < 0 or not math.isfinite(args.highlight_budget) or args.highlight_budget < 0:
        parser.error("Counts and duration budget must be nonnegative")
    if not math.isfinite(args.idle_seconds) or args.idle_seconds <= 0:
        parser.error("--idle-seconds must be finite and positive")
    if args.reel and args.no_clips:
        parser.error("--reel requires clip export")
    if args.estimate_from_poses and (args.sport != "badminton" or args.poses is None):
        parser.error("Activity estimates require badminton and --poses")
    if args.motion_seeds and args.poses is None:
        parser.error("--motion-seeds requires --poses")
    if not all(math.isfinite(v) and v > 0 for v in (args.motion_before, args.motion_after)):
        parser.error("Motion context limits must be finite and positive")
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
        if shuttle_analysis is not None and args.sport == "badminton":
            units = refine_motion_units_with_shuttle(
                units,
                shuttle_analysis,
                duration,
                court_id=args.court_id,
                activity_samples=samples,
            )
            diagnostics["shuttle_rallies_available"] = len(shuttle_analysis.get("rallies", []))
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
        units = badminton_units(events, duration, args.court_id, allow_activity_estimates=args.estimate_from_poses)
    else:
        units = scoring_units(events, args.sport, duration, args.court_id)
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
    selected = select_units(
        candidates_for_selection,
        max_highlights=args.max_highlights,
        budget_s=args.highlight_budget,
        verified_only=args.verified_only,
    )
    timings["interest_ranking_s"] = time.perf_counter() - t0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if audio_analysis is not None and args.audio_evidence is None:
        audio_out = args.out_dir / f"{args.video.stem}_audio.json"
        audio_out.write_text(json.dumps(audio_analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        audio_saved_name = audio_out.name
    vlm_saved_name = None
    if vlm_report is not None:
        vlm_out = args.out_dir / "vlm_review.json"
        vlm_out.write_text(json.dumps(vlm_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        vlm_saved_name = vlm_out.name

    t0 = time.perf_counter()
    clips, windows = [], []
    exporter = None if args.no_clips else ClipExporter(args.video_encoder)
    for i, unit in enumerate(selected, 1):
        window = {**asdict(unit), "boundary_status": unit.boundary_status}
        if exporter is not None:
            clip = args.out_dir / f"{args.video.stem}_play{i}_{unit.unit_type}.mp4"
            exporter.cut_clip(args.video, unit.start_s, unit.end_s, clip)
            window["clip"] = clip.name
            clips.append(clip)
        windows.append(window)
    reel = args.out_dir / f"{args.video.stem}_plays.mp4"
    if args.reel and clips:
        _reel(clips, reel)
    timings["export_s"] = time.perf_counter() - t0
    timings["total_before_json_s"] = time.perf_counter() - started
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
        "timing": timings,
        "events": [asdict(e) for e in events],
        "activity_samples": samples,
        "diagnostics": diagnostics,
        "units": [{**asdict(u), "boundary_status": u.boundary_status} for u in units],
        "selected_units": windows,
        "reel": reel.name if args.reel and clips else None,
        "note": (
            "Motion seed cuts are bounded context proposals around strong motion peaks; local lulls or search limits do not verify rally boundaries."
            if mode == "motion_seed_expansion" else
            "Pose activity estimates do not verify serves or shuttle landings."
            if mode == "pose_activity_estimates" else
            "Whole-unit selection never cuts a rally to fit a budget; verification is separate from ranking."
        ),
    }
    json_path = args.out_dir / f"{args.video.stem}_plays.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_review(args.out_dir / "review.html", report)
    print(f"units    {len(selected)} selected / {len(units)} total ({sum(u.end_s - u.start_s for u in selected):.1f}s)")
    print(f"saved    {json_path}")


if __name__ == "__main__":
    main()
