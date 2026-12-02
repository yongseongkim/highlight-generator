"""Sport events define candidate plays; pose/action scores rank those plays.

A pose pause or a lost shuttle is not a ground-contact observation. Boundary
verification is preserved independently from the interest score of a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class SportEvent:
    time_s: float
    kind: str
    court_id: str = "main"
    source: str = "external"
    confidence: float | None = None
    verified: bool = False
    event_id: str | None = None
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.verified, bool):
            raise ValueError("Event verified must be a boolean")
        if not math.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Event timestamps must be finite and nonnegative")
        if self.confidence is not None and (not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1):
            raise ValueError("Event confidence must be in [0, 1] or unknown")


@dataclass
class GameUnit:
    sport: str
    unit_type: str
    play_start_s: float
    play_end_s: float
    start_s: float
    end_s: float
    start_reason: str
    end_reason: str
    start_verified: bool
    end_verified: bool
    court_id: str
    events: list[SportEvent]
    ranking_score: float = 0.0
    features: dict = field(default_factory=dict)

    @property
    def boundary_status(self) -> str:
        if self.start_verified and self.end_verified:
            return "verified"
        if self.start_verified or self.end_verified:
            return "partially_observed"
        return "estimated"


RALLY_ENDS = {"shuttle_landed", "shuttle_landed_out", "net_fault", "fault", "let", "point_end"}
RALLY_ACTIVITY = {"hit", "shuttle_in_flight", "in_play", "pose_activity"}


def badminton_units(events: list[SportEvent], duration_s: float, court_id: str = "main",
                    pre_s: float = 0.75, post_s: float = 1.0,
                    allow_activity_estimates: bool = False) -> list[GameUnit]:
    """Serve -> in play -> explicit terminal event, without losing brief occlusions.

    Pose-only start/pause events are accepted only in the opt-in estimate path.
    A new serve without an observed ending closes an incomplete preceding unit;
    it never fabricates a landing. Padding never merges neighboring rallies.
    """
    if not math.isfinite(duration_s) or duration_s <= 0 or not all(math.isfinite(v) and v >= 0 for v in (pre_s, post_s)):
        raise ValueError("Duration must be positive and padding finite/nonnegative")
    observations = sorted((event for event in events if event.court_id == court_id and event.time_s <= duration_s), key=lambda e: e.time_s)
    units = []
    active: list[SportEvent] = []

    def finish(end: SportEvent, reason: str | None = None):
        nonlocal active
        if not active:
            return
        start = active[0]
        if end.time_s <= start.time_s:
            active = []
            return
        start_known = start.kind == "serve" and start.verified
        end_known = end.kind in RALLY_ENDS and end.verified
        units.append(GameUnit("badminton", "rally" if start_known and end_known else "rally_candidate",
                              start.time_s, end.time_s, max(0, start.time_s - pre_s), min(duration_s, end.time_s + post_s),
                              start.kind, reason or end.kind, start_known, end_known, court_id,
                              [*active, end]))
        active = []

    for event in observations:
        if event.kind == "serve":
            if active:
                previous_count = len(units)
                finish(event, "next_serve_without_terminal")
                # The second serve bounds the clip, but does not verify its end.
                if len(units) > previous_count:
                    units[-1].end_verified = False
                    units[-1].unit_type = "rally_candidate"
                    units[-1].end_s = min(units[-1].end_s, event.time_s)
            active = [event]
        elif event.kind == "activity_start" and allow_activity_estimates:
            if not active:
                active = [event]
        elif event.kind in RALLY_ACTIVITY:
            if not active and event.kind != "pose_activity":
                active = [event]
            elif active:
                active.append(event)
        elif event.kind in RALLY_ENDS:
            if not active:
                if units:
                    continue  # duplicate terminal observations do not start a new rally
                # A clip that begins mid-rally has an unknown opening boundary.
                active = [SportEvent(0.0, "video_start_unknown", court_id, source="video_boundary")]
            finish(event)
        elif event.kind == "activity_pause" and allow_activity_estimates:
            # A visible pause may end an estimate, never a serve-observed rally.
            if active and active[0].kind == "activity_start":
                finish(event, "pose_pause_estimate")
        elif active and event.kind in {"shuttle_missing", "occluded", "tracking_resumed"}:
            active.append(event)
    if active:
        finish(SportEvent(duration_s, "video_end_unknown", court_id, source="video_boundary"))
    return units


def scoring_units(events: list[SportEvent], sport: str, duration_s: float, court_id: str = "main",
                  lead_s: float | None = None, post_s: float = 3.0) -> list[GameUnit]:
    """Anchor basketball/football candidates on outcome events, with lead-up context.

    Goal detection is supplied by an upstream detector/annotation; pose movement
    cannot manufacture a goal. Explicit attack starts take precedence over padding.
    """
    policies = {"basketball": ({"basket_made"}, 8.0), "football": ({"goal"}, 15.0)}
    if sport not in policies:
        raise ValueError("Scoring units support basketball or football")
    accepted, default_lead = policies[sport]
    lead_s = default_lead if lead_s is None else lead_s
    if not math.isfinite(duration_s) or duration_s <= 0 or not all(math.isfinite(v) and v >= 0 for v in (lead_s, post_s)):
        raise ValueError("Duration must be positive and padding finite/nonnegative")
    observations = sorted((e for e in events if e.court_id == court_id and e.time_s <= duration_s), key=lambda e: e.time_s)
    units, seen = [], set()
    attack = None
    previous_goal = -math.inf
    for event in observations:
        if event.kind in {"attack_start", "possession_start"}:
            attack = event
        elif event.kind in accepted:
            # Explicit IDs distinguish two real scores close together. Repeated
            # frames of an un-IDed detection are collapsed within one second.
            key = event.event_id
            if (key is not None and key in seen) or (key is None and event.time_s - previous_goal < 1):
                continue
            if key is not None:
                seen.add(key)
            start = attack.time_s if attack is not None else max(0, event.time_s - lead_s)
            start_known = attack is not None and attack.verified
            unit_events = [attack, event] if attack is not None else [event]
            units.append(GameUnit(sport, "scoring_play", start, event.time_s, start, min(duration_s, event.time_s + post_s),
                                  attack.kind if attack else "lead_up_context", event.kind,
                                  start_known, event.verified, court_id, unit_events,
                                  ranking_score=1.0, features={"outcome_event": event.kind}))
            previous_goal = event.time_s
            attack = None
    return units


def _sample_energy(sample: dict) -> float:
    value = sample.get("energy")
    if value is None:
        return 0.0
    val = float(value)
    return val if math.isfinite(val) else 0.0


def _pose_active_threshold(activity_samples: list[dict] | None) -> float:
    if not activity_samples:
        return 0.0
    energies = sorted(_sample_energy(s) for s in activity_samples if _sample_energy(s) > 0.0)
    if not energies:
        return 0.0
    idx = min(len(energies) - 1, int(len(energies) * 0.35))
    return max(0.05, energies[idx])


def _pose_active_ratio(
    activity_samples: list[dict] | None,
    start_s: float,
    end_s: float,
    threshold: float,
) -> float | None:
    if not activity_samples or end_s <= start_s or threshold <= 0.0:
        return None
    inside = [s for s in activity_samples if start_s <= float(s.get("time_s", -1.0)) <= end_s]
    if not inside:
        return None
    active = sum(1 for s in inside if _sample_energy(s) >= threshold)
    return active / len(inside)


def _trim_interval_to_pose_activity(
    start_s: float,
    end_s: float,
    activity_samples: list[dict] | None,
    threshold: float,
    *,
    pad_before_s: float = 1.0,
    pad_after_s: float = 1.2,
    anchor_s: float | None = None,
    max_internal_lull_s: float = 3.0,
) -> tuple[float, float]:
    """Trim leading/trailing pose dead-time and isolate the active segment around anchor_s."""
    if not activity_samples or threshold <= 0.0 or end_s <= start_s:
        return start_s, end_s
    inside = [s for s in activity_samples if start_s <= float(s.get("time_s", -1.0)) <= end_s]
    active_times = [float(s["time_s"]) for s in inside if _sample_energy(s) >= threshold]
    if not active_times:
        return start_s, end_s

    # Split active pose samples across long internal dead-time pauses (>= max_internal_lull_s)
    # so two separate rallies separated by walking/high-fives are not merged into one clip.
    segments: list[tuple[float, float]] = []
    seg_start = active_times[0]
    seg_end = active_times[0]
    for t in active_times[1:]:
        if (t - seg_end) > max_internal_lull_s:
            segments.append((seg_start, seg_end))
            seg_start = t
        seg_end = t
    segments.append((seg_start, seg_end))

    chosen = segments[0]
    if anchor_s is not None:
        # Prefer the active pose segment containing or closest to the motion peak anchor.
        chosen = min(
            segments,
            key=lambda seg: (0.0 if seg[0] <= anchor_s <= seg[1] else min(abs(seg[0] - anchor_s), abs(seg[1] - anchor_s))),
        )
    else:
        chosen = max(segments, key=lambda seg: seg[1] - seg[0])

    trimmed_start = max(start_s, chosen[0] - pad_before_s)
    trimmed_end = min(end_s, chosen[1] + pad_after_s)
    if trimmed_end <= trimmed_start:
        return start_s, end_s
    return trimmed_start, trimmed_end


def _merge_overlapping_units(units: list[GameUnit], *, overlap_ratio_threshold: float = 0.50) -> list[GameUnit]:
    """Collapse duplicate or heavily overlapping candidate units into single unique intervals."""
    if len(units) < 2:
        return list(units)
    ordered = sorted(units, key=lambda u: (u.play_start_s, u.play_end_s))
    merged: list[GameUnit] = [ordered[0]]
    for cand in ordered[1:]:
        prev = merged[-1]
        overlap = min(prev.play_end_s, cand.play_end_s) - max(prev.play_start_s, cand.play_start_s)
        min_len = min(prev.play_end_s - prev.play_start_s, cand.play_end_s - cand.play_start_s)
        if min_len > 0 and (overlap / min_len) >= overlap_ratio_threshold:
            prev_seed = float(prev.features.get("motion_seed_score", 0.0))
            cand_seed = float(cand.features.get("motion_seed_score", 0.0))
            winner, loser = (prev, cand) if prev_seed >= cand_seed else (cand, prev)
            seen_keys = {(round(e.time_s, 3), e.kind) for e in winner.events}
            combined_events = list(winner.events)
            for ev in loser.events:
                key = (round(ev.time_s, 3), ev.kind)
                if key not in seen_keys:
                    combined_events.append(ev)
                    seen_keys.add(key)
            winner.events = sorted(combined_events, key=lambda e: e.time_s)
            winner.features["motion_seed_score"] = max(prev_seed, cand_seed)
            merged[-1] = winner
        else:
            merged.append(cand)
    return merged


def refine_motion_units_with_shuttle(
    units: list[GameUnit],
    shuttle_analysis: dict | None,
    duration_s: float,
    *,
    court_id: str = "main",
    activity_samples: list[dict] | None = None,
    pre_s: float = 1.0,
    post_s: float = 1.2,
    max_clip_s: float = 24.0,
    max_expand_without_pose_s: float = 3.5,
) -> list[GameUnit]:
    """Refine motion-seed bounds using TrackNetV3 shuttle rallies, pose-activity trimming, and dedup.

    Boundary verification remains strictly False (`boundary_status="estimated"`);
    TrackNetV3 observations never claim official serve/ground-contact verification.
    """
    if not shuttle_analysis or not shuttle_analysis.get("rallies"):
        return list(units)
    rallies = sorted(shuttle_analysis["rallies"], key=lambda r: float(r["start_s"]))
    pose_thresh = _pose_active_threshold(activity_samples)
    refined: list[GameUnit] = []
    used_rally_indices: set[int] = set()

    for unit in units:
        peaks = [e.time_s for e in unit.events if e.kind == "motion_peak"]
        anchor_s = peaks[0] if peaks else 0.5 * (unit.play_start_s + unit.play_end_s)
        overlapping = [
            (idx, r)
            for idx, r in enumerate(rallies)
            if float(r["end_s"]) >= unit.play_start_s and float(r["start_s"]) <= unit.play_end_s
        ]
        if not overlapping:
            refined.append(unit)
            continue

        # Choose the single best overlapping rally (preferring the one containing anchor_s,
        # otherwise maximum overlap) instead of blindly spanning across separate rallies.
        best_idx, best_rally = max(
            overlapping,
            key=lambda item: (
                1 if float(item[1]["start_s"]) <= anchor_s <= float(item[1]["end_s"]) else 0,
                min(unit.play_end_s, float(item[1]["end_s"])) - max(unit.play_start_s, float(item[1]["start_s"])),
            ),
        )
        used_rally_indices.add(best_idx)
        r_start = max(0.0, float(best_rally["start_s"]))
        r_end = min(duration_s, float(best_rally["end_s"])) if duration_s > 0 else float(best_rally["end_s"])

        # Intersect/trim shuttle bounds with in-court pose activity so leading/trailing wait & high-fives are dropped.
        if activity_samples and pose_thresh > 0.0:
            r_start, r_end = _trim_interval_to_pose_activity(
                r_start,
                r_end,
                activity_samples,
                pose_thresh,
                pad_before_s=pre_s,
                pad_after_s=post_s,
                anchor_s=anchor_s,
            )
        else:
            # Without pose activity samples, cap blind outward expansion around the motion unit.
            r_start = max(r_start, unit.play_start_s - max_expand_without_pose_s)
            r_end = min(r_end, unit.play_end_s + max_expand_without_pose_s)

        if 1.0 <= (r_end - r_start) <= max_clip_s:
            unit.play_start_s = r_start
            unit.play_end_s = r_end
            unit.start_s = max(0.0, r_start - pre_s)
            unit.end_s = min(duration_s, r_end + post_s) if duration_s > 0 else r_end + post_s
            unit.start_reason = "shuttle_rally_refined"
            unit.end_reason = "shuttle_rally_refined"
            unit.start_verified = False
            unit.end_verified = False
            unit.features["shuttle_refined_boundary"] = True
        refined.append(unit)

    # Add strong TrackNetV3 rallies missed by pose motion (e.g. compact net/hairpin exchanges).
    for idx, rally in enumerate(rallies):
        if idx in used_rally_indices:
            continue
        if int(rally.get("hit_count", 0)) < 2 and int(rally.get("net_crossings", 0)) < 2:
            continue
        r_start = max(0.0, float(rally["start_s"]))
        r_end = min(duration_s, float(rally["end_s"])) if duration_s > 0 else float(rally["end_s"])
        if activity_samples and pose_thresh > 0.0:
            r_start, r_end = _trim_interval_to_pose_activity(
                r_start, r_end, activity_samples, pose_thresh, pad_before_s=pre_s, pad_after_s=post_s
            )
            ratio = _pose_active_ratio(activity_samples, r_start, r_end, pose_thresh)
            if ratio is not None and ratio < 0.25:
                continue
        if r_end <= r_start or (r_end - r_start) > max_clip_s:
            continue
        refined.append(
            GameUnit(
                sport="badminton",
                unit_type="rally_candidate",
                play_start_s=r_start,
                play_end_s=r_end,
                start_s=max(0.0, r_start - pre_s),
                end_s=min(duration_s, r_end + post_s) if duration_s > 0 else r_end + post_s,
                start_reason="tracknetv3_flight_start",
                end_reason="tracknetv3_flight_end",
                start_verified=False,
                end_verified=False,
                court_id=court_id,
                events=[
                    SportEvent(r_start, "shuttle_in_flight", court_id, source="tracknetv3", verified=False),
                    SportEvent(r_end, "shuttle_missing", court_id, source="tracknetv3", verified=False),
                ],
                features={"shuttle_only_candidate": True},
            )
        )

    # Collapse duplicates (e.g. two motion seeds snapped to the same TrackNetV3 rally).
    refined = _merge_overlapping_units(refined, overlap_ratio_threshold=0.50)

    # Keep padded clip intervals disjoint so clips/reels never duplicate frames.
    refined.sort(key=lambda u: (u.play_start_s, u.play_end_s))
    for prev_u, next_u in zip(refined, refined[1:]):
        if prev_u.end_s > next_u.start_s:
            mid = 0.5 * (prev_u.play_end_s + next_u.play_start_s)
            prev_u.end_s = max(prev_u.play_end_s, min(prev_u.end_s, mid))
            next_u.start_s = min(next_u.play_start_s, max(next_u.start_s, prev_u.end_s))
    return refined


def score_units(
    units: list[GameUnit],
    actions: list,
    *,
    shuttle_analysis: dict | None = None,
    audio_analysis: dict | None = None,
    activity_samples: list[dict] | None = None,
) -> list[GameUnit]:
    """Compute multi-signal interest scores for all candidate units without trimming to budget."""
    shuttle_fn = None
    audio_fn = None
    if shuttle_analysis:
        from worker.highlight.shuttle import shuttle_features_for_interval
        shuttle_fn = shuttle_features_for_interval
    if audio_analysis and audio_analysis.get("has_audio"):
        from worker.highlight.audio import audio_features_for_interval
        audio_fn = audio_features_for_interval
    pose_thresh = _pose_active_threshold(activity_samples)

    for unit in units:
        inside = [a for a in actions if unit.play_start_s <= a.time_s <= unit.play_end_s]
        duration = unit.play_end_s - unit.play_start_s
        pose_ratio = _pose_active_ratio(activity_samples, unit.play_start_s, unit.play_end_s, pose_thresh)
        effective_duration = duration * pose_ratio if pose_ratio is not None else duration
        unit.features.update(
            action_match_count=len(inside),
            action_types=sorted({a.pattern for a in inside}),
            sam_supported_action_count=sum(bool(a.sam.get("ranking_bonus", 0)) for a in inside),
            play_duration_s=duration,
            peak_action_score=max((a.ranking_score for a in inside), default=0),
        )
        if pose_ratio is not None:
            unit.features["pose_active_ratio"] = round(float(pose_ratio), 4)
        # Duration/activity are interest signals, not boundary or point confidence.
        base_score = (
            0.35 * -math.expm1(-effective_duration / 20)
            + 0.4 * -math.expm1(-len(inside) / 8)
            + 0.25 * min(unit.features["peak_action_score"], 1)
        )
        if unit.unit_type == "scoring_play":
            base_score += 1
        elif unit.unit_type == "motion_candidate":
            base_score = 0.55 * unit.features["motion_seed_score"] + 0.45 * base_score

        total_score = base_score
        # Dampen auxiliary bonuses on clips dominated by dead time / walking between rallies.
        dead_time_damper = (0.35 + 0.65 * pose_ratio) if pose_ratio is not None else 1.0
        if shuttle_fn is not None:
            s_feats = shuttle_fn(shuttle_analysis, unit.play_start_s, unit.play_end_s)
            unit.features.update(s_feats)
            total_score += 0.35 * s_feats["shuttle_score"] * dead_time_damper
        if audio_fn is not None:
            a_feats = audio_fn(audio_analysis, unit.play_start_s, unit.play_end_s)
            unit.features.update(a_feats)
            total_score += 0.20 * a_feats["audio_score"] * dead_time_damper
        if pose_ratio is not None and (shuttle_fn is not None or audio_fn is not None):
            total_score *= 0.45 + 0.55 * pose_ratio
        if shuttle_fn is not None or audio_fn is not None:
            unit.features["pose_ranking_score"] = round(float(base_score), 6)
        unit.ranking_score = total_score
    return units


def select_units(
    units: list[GameUnit],
    max_highlights: int = 5,
    budget_s: float = 120,
    verified_only: bool = False,
) -> list[GameUnit]:
    """Greedily pick whole units by descending ranking_score within count and duration budgets."""
    if max_highlights < 0 or not math.isfinite(budget_s) or budget_s < 0:
        raise ValueError("Selection budgets must be finite and nonnegative")
    selected, used = [], 0.0
    for unit in sorted(units, key=lambda u: (-u.ranking_score, u.play_start_s)):
        if len(selected) >= max_highlights:
            break
        if verified_only and unit.boundary_status != "verified":
            continue
        length = unit.end_s - unit.start_s
        if length <= 0 or used + length > budget_s + 1e-8:
            continue
        selected.append(unit)
        used += length
    return sorted(selected, key=lambda u: u.play_start_s)


def rank_units(
    units: list[GameUnit],
    actions: list,
    max_highlights: int = 5,
    budget_s: float = 120,
    verified_only: bool = False,
    *,
    shuttle_analysis: dict | None = None,
    audio_analysis: dict | None = None,
) -> list[GameUnit]:
    """Rank entire units; a duration budget never cuts a rally in half."""
    if max_highlights < 0 or not math.isfinite(budget_s) or budget_s < 0:
        raise ValueError("Selection budgets must be finite and nonnegative")
    score_units(units, actions, shuttle_analysis=shuttle_analysis, audio_analysis=audio_analysis)
    return select_units(units, max_highlights=max_highlights, budget_s=budget_s, verified_only=verified_only)
