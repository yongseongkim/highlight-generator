"""Fast CPU audio event analysis for sports highlights (hits, rally tempo, cheers).

Extracts mono 16 kHz PCM via bundled FFmpeg (`imageio_ffmpeg`) and runs pure
NumPy STFT/DSP to detect:
- Impulsive racket/shuttle hit transients (`1.5–7.5 kHz` spectral flux peaks)
- Rally tempo bursts (>= 3 hits with badminton rally spacing)
- Sustained post-rally cheer / applause / vocal excitement (`0.45–4.0 kHz` RMS rises)

Audio signals are auxiliary highlight interest cues and never verify official
serves, landings, or scores.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import imageio_ffmpeg
import numpy as np

from worker.highlight.pose import file_identity

DEFAULT_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class AudioHit:
    time_s: float
    strength_z: float
    high_band_energy: float
    is_smash_audio: bool


@dataclass(frozen=True)
class AudioRallyBurst:
    start_s: float
    end_s: float
    hit_count: int
    hits_per_s: float
    peak_strength_z: float
    smash_hit_count: int


@dataclass(frozen=True)
class AudioCheer:
    start_s: float
    end_s: float
    peak_s: float
    peak_z: float
    mean_z: float


def extract_audio_pcm(video_path: Path, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Decode the first audio stream of a video to mono float32 PCM in [-1, 1].

    Returns an empty float32 array when the input has no audio track.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found for audio extraction: {video_path}")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return np.empty(0, dtype=np.float32)
    usable = (len(proc.stdout) // 4) * 4
    if usable == 0:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(proc.stdout[:usable], dtype="<f4").copy()
    return np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)


def _robust_z(values: np.ndarray, *, floor: float = 1e-5) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float64)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = max(1.4826 * mad, float(np.std(values)) * 0.15, floor)
    return (values - med) / scale


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0 or window <= 1:
        return values.astype(np.float64, copy=True)
    w = min(window, values.size)
    kernel = np.ones(w, dtype=np.float64) / w
    return np.convolve(values, kernel, mode="same")


def analyze_audio_waveform(
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    win_size: int = 512,
    hop_size: int = 160,
    hit_z_threshold: float = 4.2,
    smash_z_threshold: float = 7.5,
    min_hit_gap_s: float = 0.18,
    max_rally_hit_gap_s: float = 2.4,
    cheer_z_threshold: float = 2.5,
    min_cheer_s: float = 0.5,
) -> dict[str, Any]:
    """Detect hit transients, rally tempo bursts, and cheer/applause spans from mono PCM."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration_s = float(samples.size / sample_rate) if sample_rate > 0 else 0.0
    if samples.size < win_size:
        return {
            "has_audio": False,
            "sample_rate": sample_rate,
            "duration_s": round(duration_s, 4),
            "summary": {
                "hit_count": 0,
                "smash_audio_count": 0,
                "rally_burst_count": 0,
                "cheer_count": 0,
            },
            "hits": [],
            "rally_bursts": [],
            "cheers": [],
        }

    # Check whether track is effectively pure digital silence.
    if float(np.max(np.abs(samples))) < 1e-5:
        return {
            "has_audio": True,
            "sample_rate": sample_rate,
            "duration_s": round(duration_s, 4),
            "summary": {
                "hit_count": 0,
                "smash_audio_count": 0,
                "rally_burst_count": 0,
                "cheer_count": 0,
            },
            "hits": [],
            "rally_bursts": [],
            "cheers": [],
        }

    # Strided STFT frames via sliding_window_view (vectorized NumPy, no scipy needed).
    frames = np.lib.stride_tricks.sliding_window_view(samples, win_size)[::hop_size]
    window = np.hanning(win_size).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1)).astype(np.float64)
    freqs = np.fft.rfftfreq(win_size, d=1.0 / sample_rate)
    hop_s = hop_size / float(sample_rate)
    times = (np.arange(spec.shape[0], dtype=np.float64) * hop_size + win_size * 0.5) / float(sample_rate)

    # 1. Impulsive shuttle-hit peaks in crisp 1.5-7.5 kHz band.
    hit_mask = (freqs >= 1500.0) & (freqs <= min(7500.0, sample_rate * 0.49))
    hit_spec = spec[:, hit_mask]
    hit_band_energy = np.sqrt(np.mean(hit_spec * hit_spec, axis=1))
    # Positive spectral flux captures sharp percussive onset rather than steady background noise.
    spec_diff = np.maximum(0.0, np.diff(hit_spec, axis=0, prepend=hit_spec[:1]))
    flux = np.mean(spec_diff, axis=1)
    # Require impulse energy to also exceed a small local floor so near-silence doesn't spuriously peak.
    flux_z = _robust_z(flux, floor=1e-4)
    local_bg = _moving_average(hit_band_energy, max(3, round(0.4 / hop_s)))
    sharp_ratio = hit_band_energy / np.maximum(local_bg, 1e-5)

    radius_hops = max(1, round(0.06 / hop_s))
    raw_hits: list[AudioHit] = []
    n_frames = len(flux_z)
    for i in range(n_frames):
        z = float(flux_z[i])
        if z < hit_z_threshold or float(sharp_ratio[i]) < 1.35:
            continue
        lo = max(0, i - radius_hops)
        hi = min(n_frames, i + radius_hops + 1)
        if z < float(np.max(flux_z[lo:hi])):
            continue
        raw_hits.append(
            AudioHit(
                time_s=round(float(times[i]), 4),
                strength_z=round(z, 3),
                high_band_energy=round(float(hit_band_energy[i]), 5),
                is_smash_audio=bool(z >= smash_z_threshold),
            )
        )

    hits: list[AudioHit] = []
    for candidate in raw_hits:
        if hits and (candidate.time_s - hits[-1].time_s) < min_hit_gap_s:
            if candidate.strength_z > hits[-1].strength_z:
                hits[-1] = candidate
        else:
            hits.append(candidate)

    # Video-relative smash gate (top ~15% loudest strikes, floored by smash_z_threshold)
    # prevents reverberant gyms from labeling 60-75% of routine clears as smashes.
    if len(hits) >= 5:
        effective_smash_z = max(smash_z_threshold, float(np.percentile([h.strength_z for h in hits], 85)))
    else:
        effective_smash_z = smash_z_threshold
    hits = [
        AudioHit(
            time_s=h.time_s,
            strength_z=h.strength_z,
            high_band_energy=h.high_band_energy,
            is_smash_audio=bool(h.strength_z >= effective_smash_z),
        )
        for h in hits
    ]

    # 2. Rally tempo bursts (>= 3 hits spaced like a continuous rally).
    rally_bursts: list[AudioRallyBurst] = []
    if hits:
        cluster: list[AudioHit] = [hits[0]]
        for h in hits[1:]:
            if (h.time_s - cluster[-1].time_s) <= max_rally_hit_gap_s:
                cluster.append(h)
            else:
                if len(cluster) >= 3:
                    span = max(cluster[-1].time_s - cluster[0].time_s, hop_s)
                    rally_bursts.append(
                        AudioRallyBurst(
                            start_s=cluster[0].time_s,
                            end_s=cluster[-1].time_s,
                            hit_count=len(cluster),
                            hits_per_s=round(len(cluster) / span, 3),
                            peak_strength_z=round(max(x.strength_z for x in cluster), 3),
                            smash_hit_count=sum(1 for x in cluster if x.is_smash_audio),
                        )
                    )
                cluster = [h]
        if len(cluster) >= 3:
            span = max(cluster[-1].time_s - cluster[0].time_s, hop_s)
            rally_bursts.append(
                AudioRallyBurst(
                    start_s=cluster[0].time_s,
                    end_s=cluster[-1].time_s,
                    hit_count=len(cluster),
                    hits_per_s=round(len(cluster) / span, 3),
                    peak_strength_z=round(max(x.strength_z for x in cluster), 3),
                    smash_hit_count=sum(1 for x in cluster if x.is_smash_audio),
                )
            )

    # 3. Sustained cheer / applause / vocal excitement in 450-4000 Hz band.
    cheer_mask = (freqs >= 450.0) & (freqs <= min(4000.0, sample_rate * 0.49))
    cheer_rms = np.sqrt(np.mean(spec[:, cheer_mask] ** 2, axis=1))
    smooth_hops = max(3, round(0.5 / hop_s))
    cheer_smooth = _moving_average(cheer_rms, smooth_hops)
    cheer_z = _robust_z(cheer_smooth, floor=1e-4)
    above = cheer_z >= cheer_z_threshold
    cheers: list[AudioCheer] = []
    start_idx: int | None = None
    for i in range(n_frames + 1):
        active = bool(above[i]) if i < n_frames else False
        if active and start_idx is None:
            start_idx = i
        elif not active and start_idx is not None:
            end_idx = i - 1
            seg_start = float(times[start_idx])
            seg_end = float(times[end_idx])
            if (seg_end - seg_start) >= min_cheer_s:
                seg_slice = cheer_z[start_idx : end_idx + 1]
                rel_peak = int(np.argmax(seg_slice))
                cheers.append(
                    AudioCheer(
                        start_s=round(seg_start, 4),
                        end_s=round(seg_end, 4),
                        peak_s=round(float(times[start_idx + rel_peak]), 4),
                        peak_z=round(float(seg_slice[rel_peak]), 3),
                        mean_z=round(float(np.mean(seg_slice)), 3),
                    )
                )
            start_idx = None

    return {
        "has_audio": True,
        "sample_rate": sample_rate,
        "duration_s": round(duration_s, 4),
        "summary": {
            "hit_count": len(hits),
            "smash_audio_count": sum(1 for h in hits if h.is_smash_audio),
            "smash_z_effective": round(float(effective_smash_z), 3),
            "rally_burst_count": len(rally_bursts),
            "cheer_count": len(cheers),
        },
        "hits": [asdict(h) for h in hits],
        "rally_bursts": [asdict(b) for b in rally_bursts],
        "cheers": [asdict(c) for c in cheers],
    }


def analyze_video_audio(video_path: Path, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> dict[str, Any]:
    """Extract PCM audio from a video file and return JSON-serializable audio event analysis."""
    t0 = time.perf_counter()
    samples = extract_audio_pcm(video_path, sample_rate=sample_rate)
    t1 = time.perf_counter()
    analysis = analyze_audio_waveform(samples, sample_rate=sample_rate)
    t2 = time.perf_counter()
    return {
        "video": str(video_path.resolve()),
        "source_identity": file_identity(video_path),
        **analysis,
        "timing": {
            "extract_s": round(t1 - t0, 4),
            "dsp_s": round(t2 - t1, 4),
            "total_s": round(t2 - t0, 4),
        },
        "note": (
            "Audio hit peaks, rally tempo bursts, and cheer spans are auxiliary "
            "highlight interest signals; they never verify official boundaries or scores."
        ),
    }


def load_audio_evidence(path: Path, video: Path) -> dict[str, Any]:
    """Load and validate saved audio analysis against the target source video."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if Path(data["video"]).resolve() != video.resolve():
        raise ValueError("Audio evidence belongs to a different source video")
    if data.get("source_identity") is not None and data["source_identity"] != file_identity(video):
        raise ValueError("Source video changed since audio analysis")
    return data


def audio_features_for_interval(
    analysis: dict[str, Any] | None,
    start_s: float,
    end_s: float,
    *,
    post_cheer_window_s: float = 3.0,
) -> dict[str, Any]:
    """Compute density-normalized audio ranking features for [start_s, end_s]."""
    empty = {
        "audio_hit_count": 0,
        "audio_hits_per_s": 0.0,
        "audio_smash_count": 0,
        "audio_peak_hit_z": 0.0,
        "audio_rally_burst_hits": 0,
        "audio_burst_coverage": 0.0,
        "audio_post_cheer_z": 0.0,
        "audio_score": 0.0,
    }
    if not analysis or not analysis.get("has_audio") or end_s <= start_s:
        return empty
    duration_s = max(end_s - start_s, 1e-6)
    all_hits = analysis.get("hits", [])
    hits = [h for h in all_hits if start_s <= h["time_s"] <= end_s]
    smash_count = sum(1 for h in hits if h.get("is_smash_audio"))
    peak_hit_z = max((float(h["strength_z"]) for h in hits), default=0.0)

    burst_hits = 0
    burst_overlap_s = 0.0
    for b in analysis.get("rally_bursts", []):
        ov = min(end_s, float(b["end_s"])) - max(start_s, float(b["start_s"]))
        if ov > 0.0:
            burst_overlap_s += ov
            burst_hits = max(burst_hits, int(b["hit_count"]))
    burst_coverage = min(1.0, burst_overlap_s / duration_s)

    # Attribute cheers strictly to the end of THIS rally (peak near or shortly after end_s),
    # never letting a prior rally's opening high-five/cheer inflate a dead-time clip.
    all_cheers = analysis.get("cheers", [])
    cheer_lo = end_s - 0.75
    cheer_hi = end_s + post_cheer_window_s
    post_cheer_z = max(
        (
            float(c["peak_z"])
            for c in all_cheers
            if cheer_lo <= float(c.get("peak_s", c["start_s"])) <= cheer_hi
            and float(c["start_s"]) >= max(start_s, end_s - 1.5)
        ),
        default=0.0,
    )

    # Normalize densities and peaks smoothly so gym reverb doesn't saturate every clip near 1.0.
    hits_per_s = len(hits) / max(duration_s, 1.0)
    smash_per_s = smash_count / max(duration_s, 1.0)
    hit_density_term = -math.expm1(-hits_per_s / 0.9)
    smash_term = -math.expm1(-smash_per_s / 0.25)
    burst_term = 0.6 * burst_coverage + 0.4 * (-math.expm1(-burst_hits / 8.0))
    cheer_scale = (
        max(6.0, float(np.percentile([float(c["peak_z"]) for c in all_cheers], 90)))
        if len(all_cheers) >= 5
        else 7.0
    )
    cheer_term = min(1.0, max(0.0, (post_cheer_z - 2.0) / max(cheer_scale - 2.0, 2.0))) if post_cheer_z > 2.0 else 0.0
    score = 0.30 * hit_density_term + 0.30 * smash_term + 0.20 * burst_term + 0.20 * cheer_term
    return {
        "audio_hit_count": len(hits),
        "audio_hits_per_s": round(float(hits_per_s), 3),
        "audio_smash_count": smash_count,
        "audio_peak_hit_z": round(peak_hit_z, 3),
        "audio_rally_burst_hits": burst_hits,
        "audio_burst_coverage": round(float(burst_coverage), 4),
        "audio_post_cheer_z": round(post_cheer_z, 3),
        "audio_score": round(float(max(0.0, min(1.0, score))), 4),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/audio"))
    args = parser.parse_args(argv)
    if args.sample_rate < 4000:
        parser.error("--sample-rate must be >= 4000")
    result = analyze_video_audio(args.video, sample_rate=args.sample_rate)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.video.stem}_audio.json"
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = result["summary"]
    print(
        f"audio    has_audio={result['has_audio']}, {summary['hit_count']} hit(s) "
        f"({summary['smash_audio_count']} smash), {summary['rally_burst_count']} burst(s), "
        f"{summary['cheer_count']} cheer(s) in {result['timing']['total_s']:.2f} s"
    )
    print(f"saved    {out_path}")


if __name__ == "__main__":
    main()
