"""Lightweight OpenAI-compatible Vision API reranker for shortlisted highlight candidates.

Supports any OpenAI-compatible `/chat/completions` vision endpoint using Python
stdlib HTTP only (no heavy `transformers` dependency):
- Local Qwen3-VL-4B / 8B via Ollama (`http://127.0.0.1:11434/v1/chat/completions`)
  or vLLM / LM Studio (`http://127.0.0.1:8000/v1/chat/completions`)
- Google Gemini OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`)
- OpenAI Vision API (`https://api.openai.com/v1/chat/completions`)

Invariants:
- Only inspects the top-K pre-ranked candidates (3-5 resized keyframes each).
- Never modifies or verifies rally boundaries (`boundary_verified` is always False).
- API keys are never logged or written into JSON outputs.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import cv2
import numpy as np

from worker.highlight.game_units import GameUnit

VALID_DECISIONS = frozenset({"highlight_candidate", "reject", "needs_review"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

HttpPostJson = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


@dataclass(frozen=True)
class VlmConfig:
    api_url: str
    model: str
    api_key: str | None = None
    top_k: int = 12
    keyframes_per_candidate: int = 4
    max_image_width: int = 768
    jpeg_quality: int = 80
    timeout_s: float = 45.0
    vlm_weight: float = 0.50

    def __post_init__(self) -> None:
        validate_vlm_api_url(self.api_url)
        if not self.model or not self.model.strip():
            raise ValueError("VLM model name must be non-empty")
        if not 1 <= self.top_k <= 30:
            raise ValueError("vlm top_k must be in [1, 30]")
        if not 1 <= self.keyframes_per_candidate <= 6:
            raise ValueError("keyframes_per_candidate must be in [1, 6]")
        if not 128 <= self.max_image_width <= 1920:
            raise ValueError("max_image_width must be in [128, 1920]")
        if not 30 <= self.jpeg_quality <= 98:
            raise ValueError("jpeg_quality must be in [30, 98]")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if not math.isfinite(self.vlm_weight) or not 0.0 <= self.vlm_weight <= 1.0:
            raise ValueError("vlm_weight must be in [0, 1]")


@dataclass(frozen=True)
class VlmCandidateReview:
    candidate_id: str
    decision: str
    interest_score: float
    reason: str
    tags: list[str]
    evidence_refs: list[str]
    boundary_verified: bool = False
    keyframe_times_s: list[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.keyframe_times_s is None:
            object.__setattr__(self, "keyframe_times_s", [])


def validate_vlm_api_url(url: str) -> str:
    """Require HTTPS for remote VLM endpoints; allow HTTP only on local loopback."""
    parsed = urllib_parse.urlsplit(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return url.strip()
    if parsed.scheme == "http" and host in LOOPBACK_HOSTS:
        return url.strip()
    raise ValueError(
        f"VLM API URL must use HTTPS (or HTTP on localhost/127.0.0.1 for local Qwen3-VL), got {url!r}"
    )


def sample_candidate_times(start_s: float, end_s: float, *, count: int = 4, peak_s: float | None = None) -> list[float]:
    """Choose evenly spaced timestamps across [start_s, end_s], anchoring on peak_s if provided."""
    if count <= 1 or end_s <= start_s:
        return [round(max(0.0, start_s), 3)]
    span = end_s - start_s
    margin = min(span * 0.12, 0.5)
    lo = start_s + margin
    hi = max(lo, end_s - margin)
    pts = [lo + (hi - lo) * i / (count - 1) for i in range(count)]
    if peak_s is not None and start_s <= peak_s <= end_s:
        closest = min(range(len(pts)), key=lambda idx: abs(pts[idx] - peak_s))
        pts[closest] = peak_s
    return sorted({round(t, 3) for t in pts})


def extract_keyframes_base64(
    video_path: Path,
    times_s: list[float],
    *,
    max_width: int = 768,
    jpeg_quality: int = 80,
) -> list[tuple[str, float, str]]:
    """Decode requested timestamps and return (ref_id, time_s, data_url) tuples."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video for VLM keyframe extraction: {video_path}")
    results: list[tuple[str, float, str]] = []
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise ValueError(f"Video has invalid FPS: {video_path}")
        for idx, t in enumerate(times_s):
            frame_idx = min(max(0, round(t * fps)), max(0, total_frames - 1))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = capture.read()
            if not ok or bgr is None:
                continue
            h, w = bgr.shape[:2]
            if w > max_width:
                new_h = max(1, round(h * (max_width / w)))
                bgr = cv2.resize(bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok_enc:
                continue
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            results.append((f"kf:{idx}", float(t), f"data:image/jpeg;base64,{b64}"))
    finally:
        capture.release()
    return results


def _default_http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib_request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        # Never leak Authorization headers; keep error body bounded.
        detail = ""
        try:
            detail = exc.read(400).decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        raise RuntimeError(f"VLM API HTTP {exc.code} from {urllib_parse.urlsplit(url).netloc}: {detail}") from None
    except urllib_error.URLError as exc:
        raise RuntimeError(f"VLM API connection failed ({urllib_parse.urlsplit(url).netloc}): {exc.reason}") from None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("VLM API response must be a JSON object")
    return parsed


def _parse_json_content(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("VLM response did not contain a valid JSON object")
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("VLM JSON payload must be an object")
    return data


def validate_vlm_decision(
    raw: dict[str, Any],
    *,
    candidate_id: str,
    known_refs: set[str],
    keyframe_times_s: list[float],
) -> VlmCandidateReview:
    """Validate and normalize one VLM response without ever trusting boundary verification."""
    decision = str(raw.get("decision", "")).strip()
    if decision not in VALID_DECISIONS:
        raise ValueError(f"Invalid VLM decision for {candidate_id}: {decision!r}")
    score_val = raw.get("interest_score")
    if isinstance(score_val, bool) or not isinstance(score_val, (int, float)) or not math.isfinite(score_val):
        raise ValueError(f"Invalid VLM interest_score for {candidate_id}: {score_val!r}")
    interest_score = max(0.0, min(10.0, float(score_val)))
    reason = str(raw.get("reason", "")).strip()
    if not reason:
        raise ValueError(f"VLM review for {candidate_id} requires a non-empty reason")
    tags_raw = raw.get("tags", [])
    if not isinstance(tags_raw, list) or not all(isinstance(t, str) for t in tags_raw):
        raise ValueError(f"VLM tags for {candidate_id} must be a list of strings")
    tags = [t.strip() for t in tags_raw if t.strip()][:8]
    refs_raw = raw.get("evidence_refs", [])
    if not isinstance(refs_raw, list) or not all(isinstance(r, str) for r in refs_raw):
        raise ValueError(f"VLM evidence_refs for {candidate_id} must be a list of strings")
    valid_refs = [r for r in refs_raw if r in known_refs]
    if refs_raw and not valid_refs:
        raise ValueError(f"VLM evidence_refs for {candidate_id} cited unknown evidence IDs: {refs_raw}")
    if not valid_refs and known_refs:
        valid_refs = sorted(known_refs)[:2]
    # Hard invariant: VLM interest judgment never verifies rally start/end boundaries.
    return VlmCandidateReview(
        candidate_id=candidate_id,
        decision=decision,
        interest_score=round(interest_score, 3),
        reason=reason,
        tags=tags,
        evidence_refs=valid_refs,
        boundary_verified=False,
        keyframe_times_s=list(keyframe_times_s),
    )


def _build_candidate_prompt(candidate_id: str, unit: GameUnit, keyframe_refs: list[tuple[str, float]]) -> str:
    features = {
        "sport": unit.sport,
        "interval_s": [round(unit.play_start_s, 2), round(unit.play_end_s, 2)],
        "duration_s": round(unit.play_end_s - unit.play_start_s, 2),
        "boundary_status": unit.boundary_status,
        "heuristic_score": round(float(unit.ranking_score), 4),
        "action_types": unit.features.get("action_types", []),
        "action_match_count": unit.features.get("action_match_count", 0),
        "shuttle_hit_count": unit.features.get("shuttle_hit_count", 0),
        "shuttle_smash_count": unit.features.get("shuttle_smash_count", 0),
        "shuttle_net_crossings": unit.features.get("shuttle_net_crossings", 0),
        "audio_hit_count": unit.features.get("audio_hit_count", 0),
        "audio_smash_count": unit.features.get("audio_smash_count", 0),
        "audio_post_cheer_z": unit.features.get("audio_post_cheer_z", 0.0),
    }
    kf_desc = ", ".join(f"{ref}@{t:.2f}s" for ref, t in keyframe_refs)
    return (
        f"You are reviewing candidate {candidate_id} from a {unit.sport} match highlight pipeline.\n"
        f"Signals: {json.dumps(features, ensure_ascii=False)}\n"
        f"Attached keyframes in chronological order: {kf_desc}.\n"
        "Judge whether this clip shows genuine exciting gameplay (e.g. smash, long rally, diving defense, "
        "sharp net exchange) or should be rejected (e.g. picking up shuttlecock, walking between rallies, "
        "warmup, dead time).\n"
        "Respond with ONLY a JSON object with keys:\n"
        '- "decision": one of "highlight_candidate", "reject", "needs_review"\n'
        '- "interest_score": float from 0.0 to 10.0\n'
        '- "reason": concise grounded explanation\n'
        '- "tags": array of short labels\n'
        f'- "evidence_refs": array citing one or more of {[ref for ref, _ in keyframe_refs]}\n'
        '- "boundary_verified": false (visual review never verifies official rally boundaries)\n'
    )


def rerank_candidates_with_vlm(
    video_path: Path,
    units: list[GameUnit],
    config: VlmConfig,
    *,
    http_post_json: HttpPostJson = _default_http_post_json,
    keyframe_extractor: Callable[..., list[tuple[str, float, str]]] = extract_keyframes_base64,
) -> tuple[list[GameUnit], dict[str, Any]]:
    """Review the top-K candidates via an OpenAI-compatible Vision API and rerank them."""
    started = time.perf_counter()
    ordered = sorted(units, key=lambda u: (-u.ranking_score, u.play_start_s))
    shortlisted = ordered[: config.top_k]
    unreviewed = ordered[config.top_k :]

    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    reviews: list[VlmCandidateReview] = []
    kept: list[GameUnit] = []
    rejected_ids: list[str] = []

    for idx, unit in enumerate(shortlisted, 1):
        cid = f"C{idx:02d}"
        peak_events = [e for e in unit.events if e.kind in {"motion_peak", "hit"}]
        peak_s = peak_events[0].time_s if peak_events else None
        times = sample_candidate_times(
            unit.play_start_s,
            unit.play_end_s,
            count=config.keyframes_per_candidate,
            peak_s=peak_s,
        )
        keyframes = keyframe_extractor(
            video_path,
            times,
            max_width=config.max_image_width,
            jpeg_quality=config.jpeg_quality,
        )
        if not keyframes:
            raise RuntimeError(f"Could not extract any keyframes for VLM review of {cid}")

        known_refs = {ref for ref, _, _ in keyframes}
        prompt = _build_candidate_prompt(cid, unit, [(ref, t) for ref, t, _ in keyframes])
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for _, _, data_url in keyframes:
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        payload = {
            "model": config.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict sports highlight reviewer. Output valid JSON only.",
                },
                {"role": "user", "content": content},
            ],
        }
        response = http_post_json(config.api_url, payload, headers, config.timeout_s)
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"VLM response missing choices for {cid}")
        message = choices[0].get("message", {})
        raw_content = message.get("content", "")
        if isinstance(raw_content, list):
            raw_content = "".join(part.get("text", "") for part in raw_content if isinstance(part, dict))
        parsed = _parse_json_content(str(raw_content))
        review = validate_vlm_decision(
            parsed,
            candidate_id=cid,
            known_refs=known_refs,
            keyframe_times_s=[t for _, t, _ in keyframes],
        )
        reviews.append(review)

        heuristic = float(unit.ranking_score)
        unit.features["heuristic_ranking_score"] = round(heuristic, 4)
        unit.features["vlm_review"] = asdict(review)
        if review.decision == "reject":
            rejected_ids.append(cid)
            continue
        vlm_norm = review.interest_score / 10.0
        if review.decision == "needs_review":
            vlm_norm = max(0.0, vlm_norm - 0.15)
        w = config.vlm_weight
        unit.ranking_score = round((1.0 - w) * heuristic + w * vlm_norm, 6)
        kept.append(unit)

    # Unreviewed tail keeps original heuristic score after shortlisted reviewed items if budget allows.
    for unit in unreviewed:
        unit.features.setdefault("heuristic_ranking_score", round(float(unit.ranking_score), 4))
    combined = sorted(kept + unreviewed, key=lambda u: (-u.ranking_score, u.play_start_s))

    report = {
        "model": config.model,
        "api_host": urllib_parse.urlsplit(config.api_url).netloc,
        "reviewed_count": len(reviews),
        "accepted_count": sum(1 for r in reviews if r.decision == "highlight_candidate"),
        "needs_review_count": sum(1 for r in reviews if r.decision == "needs_review"),
        "rejected_count": len(rejected_ids),
        "rejected_candidate_ids": rejected_ids,
        "vlm_weight": config.vlm_weight,
        "elapsed_s": round(time.perf_counter() - started, 4),
        "reviews": [asdict(r) for r in reviews],
        "note": "VLM interest judgments rerank/filter candidates and never verify rally boundaries or scores.",
    }
    return combined, report
