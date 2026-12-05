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


def _pose_tail_threshold(activity_samples: list[dict] | None) -> float:
    """Higher pose-energy threshold distinguishing active rally play from post-rally walking."""
    base = _pose_active_threshold(activity_samples)
    if not activity_samples or base <= 0.0:
        return base
    energies = sorted(_sample_energy(s) for s in activity_samples if _sample_energy(s) > 0.0)
    if not energies:
        return base
    p60 = energies[min(len(energies) - 1, int(len(energies) * 0.60))]
    p90 = energies[min(len(energies) - 1, int(len(energies) * 0.90))]
    return max(base, p60, 0.45 * p90)


def _smoothed_activity(
    activity_samples: list[dict] | None,
    *,
    window_s: float = 0.75,
) -> list[tuple[float, float]]:
    """Return time-sorted (time_s, smoothed_energy) pairs via an O(N) sliding window."""
    if not activity_samples:
        return []
    pts = sorted((float(s.get("time_s", -1.0)), _sample_energy(s)) for s in activity_samples)
    half = max(0.0, window_s) * 0.5
    out: list[tuple[float, float]] = []
    lo = 0
    hi = 0
    acc = 0.0
    n = len(pts)
    for t, _ in pts:
        while hi < n and pts[hi][0] <= t + half:
            acc += pts[hi][1]
            hi += 1
        while lo < hi and pts[lo][0] < t - half:
            acc -= pts[lo][1]
            lo += 1
        count = hi - lo
        out.append((t, acc / count if count > 0 else 0.0))
    return out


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
    tail_threshold: float | None = None,
    anchor_s: float | None = None,
    anchor_end_s: float | None = None,
    max_internal_lull_s: float = 1.8,
    tail_hold_s: float = 0.55,
    smoothed_samples: list[tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Return the active play span inside [start_s, end_s] around anchor_s (unpadded).

    Starts stay conservative (`threshold`, typically p35) to keep serve prep, while tails
    trim backward to the last intense burst (`tail_threshold`, typically p60) to drop
    post-rally walking and shuttle tossing without splitting mid-rally lobs.
    """
    if threshold <= 0.0 or end_s <= start_s:
        return start_s, end_s
    series = smoothed_samples if smoothed_samples is not None else _smoothed_activity(activity_samples)
    if not series:
        return start_s, end_s
    inside = [(t, e) for t, e in series if start_s <= t <= end_s]
    active_times = [t for t, e in inside if e >= threshold]
    if not active_times:
        return start_s, end_s

    # Split active pose samples across long internal dead-time pauses (> max_internal_lull_s)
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

    if anchor_s is not None:
        # Prefer the active pose segment containing or closest to the motion peak anchor.
        chosen = min(
            segments,
            key=lambda seg: (0.0 if seg[0] <= anchor_s <= seg[1] else min(abs(seg[0] - anchor_s), abs(seg[1] - anchor_s))),
        )
    else:
        chosen = max(segments, key=lambda seg: seg[1] - seg[0])

    trimmed_start = max(start_s, chosen[0])
    trimmed_end = min(end_s, chosen[1])
    if tail_threshold is not None and tail_threshold > threshold:
        intense_times = [t for t, e in inside if trimmed_start <= t <= trimmed_end and e >= tail_threshold]
        if intense_times:
            last_intense = intense_times[-1]
            floor = anchor_end_s if anchor_end_s is not None else anchor_s
            if floor is not None and trimmed_start <= floor <= trimmed_end:
                last_intense = max(last_intense, floor)
            trimmed_end = min(trimmed_end, last_intense + tail_hold_s)
    if trimmed_end <= trimmed_start:
        return start_s, end_s
    return trimmed_start, trimmed_end


def _clamp_tail_to_shuttle_hits(
    start_s: float,
    end_s: float,
    hits: list[dict] | None,
    *,
    anchor_end_s: float | None = None,
    max_gap_after_hit_s: float = 1.2,
    hit_tail_s: float = 0.85,
) -> float:
    """Trim no-hit walking tails after TrackNetV3 shuttle hits stop inside a rally."""
    if not hits or end_s <= start_s:
        return end_s
    in_hits = sorted(float(h["time_s"]) for h in hits if start_s <= float(h.get("time_s", -1.0)) <= end_s)
    if len(in_hits) < 2:
        return end_s
    last_hit_s = in_hits[-1]
    if (end_s - last_hit_s) <= max_gap_after_hit_s:
        return end_s
    floor = start_s
    if anchor_end_s is not None and start_s <= anchor_end_s <= end_s:
        floor = max(floor, anchor_end_s)
    return min(end_s, max(floor, last_hit_s + hit_tail_s))


def _extend_marathon_context_end(
    play_start_s: float,
    play_end_s: float,
    smoothed_samples: list[tuple[float, float]],
    pose_thresh: float,
    tail_thresh: float,
    duration_s: float,
    *,
    max_marathon_s: float = 32.0,
    max_extend_s: float = 12.0,
    tail_hold_s: float = 0.55,
) -> tuple[float, bool]:
    """Extend a context_limit motion candidate while rally play clearly continues past play_end_s."""
    if not smoothed_samples or pose_thresh <= 0.0 or tail_thresh <= 0.0:
        return play_end_s, False
    near_end = [e for t, e in smoothed_samples if play_end_s - 1.0 <= t <= play_end_s + 0.3]
    if not near_end or max(near_end) < tail_thresh:
        return play_end_s, False
    limit = play_start_s + max_marathon_s
    limit = min(limit, play_end_s + max_extend_s)
    if duration_s > 0:
        limit = min(limit, duration_s)
    if limit <= play_end_s + 0.5:
        return play_end_s, False
    last_active = play_end_s
    last_intense = play_end_s
    for t, e in smoothed_samples:
        if t < play_end_s:
            continue
        if t > limit:
            break
        if e >= pose_thresh:
            if (t - last_active) > 1.2:
                break
            last_active = t
        if e >= tail_thresh:
            if (t - last_intense) > 2.2:
                break
            last_intense = t
        elif (t - last_intense) > 2.2:
            break
    if last_intense > play_end_s + 0.5:
        return min(limit, last_intense + tail_hold_s), True
    return play_end_s, False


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
    pre_s: float = 0.65,
    post_s: float = 0.75,
    max_clip_s: float = 24.0,
    max_expand_without_pose_s: float = 3.5,
) -> list[GameUnit]:
    """Refine motion-seed bounds using TrackNetV3 shuttle rallies, pose-activity trimming, and dedup.

    Boundary verification remains strictly False (`boundary_status="estimated"`);
    TrackNetV3 observations never claim official serve/ground-contact verification.
    """
    rallies = sorted(shuttle_analysis.get("rallies", []), key=lambda r: float(r["start_s"])) if shuttle_analysis else []
    shuttle_hits = shuttle_analysis.get("hits", []) if shuttle_analysis else []
    if not rallies and not shuttle_hits and not activity_samples:
        return list(units)
    pose_thresh = _pose_active_threshold(activity_samples)
    tail_thresh = _pose_tail_threshold(activity_samples)
    smoothed = _smoothed_activity(activity_samples) if activity_samples else []
    refined: list[GameUnit] = []
    used_rally_indices: set[int] = set()

    for unit in units:
        peaks = [e.time_s for e in unit.events if e.kind == "motion_peak"]
        anchor_s = peaks[0] if peaks else 0.5 * (unit.play_start_s + unit.play_end_s)
        anchor_end_s = max(peaks) if peaks else anchor_s
        overlapping = [
            (idx, r)
            for idx, r in enumerate(rallies)
            if float(r["end_s"]) >= unit.play_start_s and float(r["start_s"]) <= unit.play_end_s
        ]
        shuttle_applied = False
        if overlapping:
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

            # Intersect/trim shuttle bounds with in-court pose activity so leading/trailing wait & walking are dropped.
            if smoothed and pose_thresh > 0.0:
                r_start, r_end = _trim_interval_to_pose_activity(
                    r_start,
                    r_end,
                    activity_samples,
                    pose_thresh,
                    tail_threshold=tail_thresh,
                    anchor_s=anchor_s,
                    anchor_end_s=anchor_end_s,
                    smoothed_samples=smoothed,
                )
            else:
                # Without pose activity samples, cap blind outward expansion around the motion unit.
                r_start = max(r_start, unit.play_start_s - max_expand_without_pose_s)
                r_end = min(r_end, unit.play_end_s + max_expand_without_pose_s)
            r_end = _clamp_tail_to_shuttle_hits(r_start, r_end, shuttle_hits, anchor_end_s=anchor_end_s)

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
                shuttle_applied = True

        if not shuttle_applied:
            # Protect 20s+ marathon rallies from premature context_limit cuts when sustained play continues,
            # and trim trailing dead walking off unrefined motion candidates.
            orig_play_end_s = unit.play_end_s
            orig_end_reason = unit.end_reason
            marathon_extended = False
            if unit.end_reason == "context_limit" and smoothed and tail_thresh > 0.0:
                ext_end, extended = _extend_marathon_context_end(
                    unit.play_start_s,
                    unit.play_end_s,
                    smoothed,
                    pose_thresh,
                    tail_thresh,
                    duration_s,
                )
                if extended:
                    unit.play_end_s = ext_end
                    unit.end_reason = "marathon_pose_continuation"
                    unit.end_verified = False
                    unit.features["marathon_extended"] = True
                    marathon_extended = True
            if smoothed and pose_thresh > 0.0:
                _, trimmed_end = _trim_interval_to_pose_activity(
                    unit.play_start_s,
                    unit.play_end_s,
                    activity_samples,
                    pose_thresh,
                    tail_threshold=tail_thresh,
                    anchor_s=anchor_s,
                    anchor_end_s=max(anchor_end_s, unit.play_end_s if marathon_extended else anchor_end_s),
                    smoothed_samples=smoothed,
                )
                if trimmed_end < unit.play_end_s - 0.1:
                    unit.play_end_s = trimmed_end
                    if not marathon_extended or unit.play_end_s <= orig_play_end_s + 0.1:
                        unit.end_reason = "pose_tail_trimmed"
                        unit.features.pop("marathon_extended", None)
                        marathon_extended = False
            # Avoid letting missed TrackNetV3 hits in the late extension undo a pose-verified marathon continuation.
            has_extension_hit = (
                marathon_extended
                and any(orig_play_end_s < float(h.get("time_s", -1.0)) <= unit.play_end_s for h in shuttle_hits)
            )
            if not marathon_extended or has_extension_hit:
                clamped_end = _clamp_tail_to_shuttle_hits(
                    unit.play_start_s, unit.play_end_s, shuttle_hits, anchor_end_s=anchor_end_s
                )
                if clamped_end < unit.play_end_s - 0.05:
                    unit.play_end_s = clamped_end
                    if not marathon_extended or unit.play_end_s <= orig_play_end_s + 0.1:
                        unit.end_reason = "shuttle_hit_tail_clamped"
                        unit.features.pop("marathon_extended", None)
                        marathon_extended = False
            if marathon_extended and unit.play_end_s <= orig_play_end_s + 0.1:
                unit.end_reason = orig_end_reason
                unit.features.pop("marathon_extended", None)
            unit.start_s = max(0.0, unit.play_start_s - pre_s)
            unit.end_s = min(duration_s, unit.play_end_s + post_s) if duration_s > 0 else unit.play_end_s + post_s
        refined.append(unit)

    # Add strong TrackNetV3 rallies missed by pose motion (e.g. compact net/hairpin exchanges).
    for idx, rally in enumerate(rallies):
        if idx in used_rally_indices:
            continue
        if int(rally.get("hit_count", 0)) < 2 and int(rally.get("net_crossings", 0)) < 2:
            continue
        r_start = max(0.0, float(rally["start_s"]))
        r_end = min(duration_s, float(rally["end_s"])) if duration_s > 0 else float(rally["end_s"])
        if smoothed and pose_thresh > 0.0:
            r_start, r_end = _trim_interval_to_pose_activity(
                r_start,
                r_end,
                activity_samples,
                pose_thresh,
                tail_threshold=tail_thresh,
                smoothed_samples=smoothed,
            )
            ratio = _pose_active_ratio(activity_samples, r_start, r_end, pose_thresh)
            if ratio is not None and ratio < 0.25:
                continue
        r_end = _clamp_tail_to_shuttle_hits(r_start, r_end, shuttle_hits)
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
