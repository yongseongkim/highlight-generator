"""Controlled, repeatable benchmark for TrackNetV3, parallel clip export, and SAM 3 VRAM release.

Measures matched idle-GPU trials (n >= 2) to eliminate GPU-contention confounders and
separate NVDEC+FP16+ROI gains from 60fps->30fps auto-stride gains.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import torch

from worker.highlight.patterns import ClipExporter, export_clips
from worker.highlight.shuttle import (
    TRACKNET_HEIGHT,
    TRACKNET_WIDTH,
    compute_median_background,
    load_tracknetv3,
    track_video_shuttle,
)
from worker.highlight.video import resolve_device


def gpu_snapshot() -> dict[str, Any]:
    """Read current GPU memory/utilization via nvidia-smi to detect external contention."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"available": False}
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "available": True,
        "name": parts[0],
        "memory_used_mib": int(parts[1]),
        "memory_free_mib": int(parts[2]),
        "gpu_util_pct": int(parts[3]),
    }


def _baseline_extract_peak_legacy(heatmap: np.ndarray, width: int, height: int, threshold: float) -> tuple[bool, float, float, float]:
    """Exact pre-optimization connected-component scan from master d3f95d7."""
    max_val = float(np.max(heatmap))
    if max_val < threshold:
        return False, 0.0, 0.0, max_val
    mask = (heatmap >= threshold).astype(np.uint8)
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        py, px = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
        return True, (px + 0.5) * (width / heatmap.shape[1]), (py + 0.5) * (height / heatmap.shape[0]), max_val
    best_label = 1
    best_peak = -1.0
    for label_idx in range(1, num_labels):
        comp_peak = float(np.max(heatmap[labels == label_idx]))
        if comp_peak > best_peak:
            best_peak = comp_peak
            best_label = label_idx
    ys, xs = np.nonzero(labels == best_label)
    weights = heatmap[ys, xs].astype(np.float64)
    total = float(weights.sum())
    if total <= 0:
        return False, 0.0, 0.0, 0.0
    return (
        True,
        (float(np.dot(xs, weights) / total) + 0.5) * (width / heatmap.shape[1]),
        (float(np.dot(ys, weights) / total) + 0.5) * (height / heatmap.shape[0]),
        best_peak,
    )


def run_legacy_tracknetv3(video_path: Path, checkpoint_path: Path, *, device: str, stride: int = 1, batch_size: int = 4) -> dict[str, Any]:
    """Reference pre-optimization TrackNetV3 loop (CPU OpenCV + FP32 + full D2H copy)."""
    t_start = time.perf_counter()
    model, meta = load_tracknetv3(checkpoint_path, device=device)
    seq_len = int(meta["seq_len"])
    resolved = str(meta["device"])
    bg = compute_median_background(video_path) if meta["bg_mode"] == "concat" else None

    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pending: list[np.ndarray] = []
    buf: list[np.ndarray] = []
    idx = 0
    decode_resize_s = 0.0
    inference_s = 0.0
    postprocess_s = 0.0
    observed = 0

    def flush() -> None:
        nonlocal inference_s, postprocess_s, observed
        if not pending:
            return
        x_t = torch.from_numpy(np.stack(pending, axis=0)).to(resolved, dtype=torch.float32)
        if resolved.startswith("cuda"):
            torch.cuda.synchronize(resolved)
        t0 = time.perf_counter()
        with torch.inference_mode():
            preds = model(x_t).detach().cpu().numpy()
        if resolved.startswith("cuda"):
            torch.cuda.synchronize(resolved)
        inference_s += time.perf_counter() - t0
        t1 = time.perf_counter()
        for seq_hm in preds:
            for hm in seq_hm:
                found, _, _, _ = _baseline_extract_peak_legacy(hm, width, height, 0.5)
                if found:
                    observed += 1
        postprocess_s += time.perf_counter() - t1
        pending.clear()

    try:
        t_dec = time.perf_counter()
        while cap.grab():
            cur = idx
            idx += 1
            if cur % stride:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(bgr, (TRACKNET_WIDTH, TRACKNET_HEIGHT)), cv2.COLOR_BGR2RGB)
            buf.append(np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1)))
            decode_resize_s += time.perf_counter() - t_dec
            if len(buf) == seq_len:
                ch = [bg, *buf] if bg is not None else list(buf)
                pending.append(np.concatenate(ch, axis=0))
                buf.clear()
                if len(pending) >= batch_size:
                    flush()
            t_dec = time.perf_counter()
        if buf:
            while len(buf) < seq_len:
                buf.append(buf[-1])
            ch = [bg, *buf] if bg is not None else list(buf)
            pending.append(np.concatenate(ch, axis=0))
        flush()
    finally:
        cap.release()
        del model
        if resolved.startswith("cuda"):
            gc.collect()
            torch.cuda.empty_cache()

    return {
        "total_s": round(time.perf_counter() - t_start, 3),
        "decode_resize_s": round(decode_resize_s, 3),
        "inference_s": round(inference_s, 3),
        "postprocess_s": round(postprocess_s, 3),
        "observed_points": observed,
        "frames": idx,
    }


def _summarize(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    spread = (max(values) - min(values)) * 0.5 if len(values) > 1 else 0.0
    return {"mean_s": round(mean, 3), "min_s": round(min(values), 3), "max_s": round(max(values), 3), "half_spread_s": round(spread, 3)}


def make_slice(video: Path, dest: Path, duration_s: float) -> Path:
    """Stream-copy an exact leading slice of the source match for controlled repeated trials."""
    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y", "-loglevel", "error",
        "-i", str(video),
        "-t", f"{duration_s:.3f}",
        "-c", "copy",
        str(dest),
    ]
    subprocess.run(cmd, check=True)
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("videos_in/yt_0dj21Djz180/0dj21Djz180.mp4"))
    parser.add_argument("--court", type=Path, default=Path("outputs/win-quality-eval/yt_0dj21Djz180/court.json"))
    parser.add_argument("--shuttle-model", type=Path, default=Path("models/tracknetv3.pt"))
    parser.add_argument("--sam-model", type=Path, default=Path("models/sam3.pt"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--slice-seconds", type=float, default=120.0, help="seconds of source video to benchmark (0 = full)")
    parser.add_argument("--trials", type=int, default=2, help="number of trials per condition (default: 2)")
    parser.add_argument("--clip-count", type=int, default=16, help="number of 6s clips to export per clip-export trial")
    parser.add_argument("--skip-sam-vram", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("outputs/worker-perf-benchmark.json"))
    args = parser.parse_args(argv)

    resolved_device = resolve_device(args.device)
    pre_gpu = gpu_snapshot()
    print("GPU before benchmark:", json.dumps(pre_gpu), flush=True)

    with tempfile.TemporaryDirectory(prefix="hl_perf_bench_") as td:
        tmp = Path(td)
        bench_video = args.video
        if args.slice_seconds > 0:
            bench_video = make_slice(args.video, tmp / f"slice_{int(args.slice_seconds)}s.mp4", args.slice_seconds)

        # 1) TrackNetV3 controlled comparison (legacy cv2+fp32+s1 vs opt nvdec+fp16+s1 vs opt nvdec+fp16+auto)
        legacy_runs, opt_s1_runs, opt_auto_runs = [], [], []
        for trial in range(1, args.trials + 1):
            print(f"\n[Trial {trial}/{args.trials}] legacy TrackNetV3 (cv2 + fp32 + stride=1)...", flush=True)
            legacy_runs.append(run_legacy_tracknetv3(bench_video, args.shuttle_model, device=resolved_device, stride=1))
            print("  ->", legacy_runs[-1], flush=True)

            print(f"[Trial {trial}/{args.trials}] optimized TrackNetV3 (Nvdec + fp16 + stride=1)...", flush=True)
            res_s1 = track_video_shuttle(
                bench_video, args.shuttle_model, device=resolved_device, court_path=args.court, stride=1, progress_every_s=0
            )
            opt_s1_runs.append({**res_s1["timing"], "summary": res_s1["summary"], "stride": res_s1["stride"]})
            print("  ->", opt_s1_runs[-1]["total_s"], "s | timing:", res_s1["timing"], flush=True)

            print(f"[Trial {trial}/{args.trials}] optimized TrackNetV3 (Nvdec + fp16 + auto stride=0)...", flush=True)
            res_auto = track_video_shuttle(
                bench_video, args.shuttle_model, device=resolved_device, court_path=args.court, stride=0, progress_every_s=0
            )
            opt_auto_runs.append({**res_auto["timing"], "summary": res_auto["summary"], "stride": res_auto["stride"]})
            print("  ->", opt_auto_runs[-1]["total_s"], "s | stride:", res_auto["stride"], "| timing:", res_auto["timing"], flush=True)

        # 2) Clip export controlled comparison (1 worker vs auto parallel workers on identical clips)
        seq_times, par_times = [], []
        par_workers_used = 0
        for trial in range(1, args.trials + 1):
            clip_dir = tmp / f"clips_t{trial}"
            clip_dir.mkdir(parents=True, exist_ok=True)
            jobs_seq = [(bench_video, float(i * 6), float(i * 6 + 6), clip_dir / f"seq_{i:02d}.mp4") for i in range(args.clip_count)]
            jobs_par = [(bench_video, float(i * 6), float(i * 6 + 6), clip_dir / f"par_{i:02d}.mp4") for i in range(args.clip_count)]

            t0 = time.perf_counter()
            export_clips(ClipExporter("libx264"), jobs_seq, max_workers=1)
            seq_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            par_workers_used = export_clips(ClipExporter("libx264"), jobs_par, max_workers=0)
            par_times.append(time.perf_counter() - t0)
            print(f"[Clip Export Trial {trial}/{args.trials}] seq(1)={seq_times[-1]:.2f}s vs par({par_workers_used})={par_times[-1]:.2f}s", flush=True)

        # 3) SAM 3 VRAM release measurement (matching badminton.py del detector + empty_cache)
        sam_vram: dict[str, Any] = {"skipped": True}
        if not args.skip_sam_vram and resolved_device.startswith("cuda") and args.sam_model.is_file():
            from worker.highlight.sam import Sam3

            torch.cuda.empty_cache()
            before_mb = round(torch.cuda.memory_reserved(resolved_device) / (1024 * 1024), 1)
            detector = Sam3(args.sam_model, device=resolved_device)
            detector.detect(np.zeros((644, 644, 3), dtype=np.uint8), ["person"])
            loaded_alloc_mb = round(torch.cuda.memory_allocated(resolved_device) / (1024 * 1024), 1)
            loaded_res_mb = round(torch.cuda.memory_reserved(resolved_device) / (1024 * 1024), 1)
            del detector
            gc.collect()
            torch.cuda.empty_cache()
            after_alloc_mb = round(torch.cuda.memory_allocated(resolved_device) / (1024 * 1024), 1)
            after_res_mb = round(torch.cuda.memory_reserved(resolved_device) / (1024 * 1024), 1)
            sam_vram = {
                "skipped": False,
                "before_reserved_mib": before_mb,
                "loaded_allocated_mib": loaded_alloc_mb,
                "loaded_reserved_mib": loaded_res_mb,
                "after_release_allocated_mib": after_alloc_mb,
                "after_release_reserved_mib": after_res_mb,
                "freed_reserved_mib": round(loaded_res_mb - after_res_mb, 1),
            }
            print("SAM 3 VRAM release:", json.dumps(sam_vram), flush=True)

    post_gpu = gpu_snapshot()
    legacy_sum = _summarize([r["total_s"] for r in legacy_runs])
    opt_s1_sum = _summarize([r["total_s"] for r in opt_s1_runs])
    opt_auto_sum = _summarize([r["total_s"] for r in opt_auto_runs])
    seq_sum = _summarize(seq_times)
    par_sum = _summarize(par_times)

    report = {
        "video": str(args.video),
        "slice_seconds": args.slice_seconds,
        "trials": args.trials,
        "device": resolved_device,
        "gpu_before": pre_gpu,
        "gpu_after": post_gpu,
        "tracknetv3": {
            "legacy_cv2_fp32_stride1": {"summary": legacy_sum, "trials": legacy_runs},
            "opt_nvdec_fp16_stride1": {"summary": opt_s1_sum, "trials": opt_s1_runs},
            "opt_nvdec_fp16_auto_stride": {"summary": opt_auto_sum, "trials": opt_auto_runs},
            "speedup_same_stride": round(legacy_sum["mean_s"] / opt_s1_sum["mean_s"], 2),
            "speedup_with_auto_stride": round(legacy_sum["mean_s"] / opt_auto_sum["mean_s"], 2),
        },
        "clip_export": {
            "clip_count": args.clip_count,
            "sequential_1": {"summary": seq_sum, "trials": [round(t, 3) for t in seq_times]},
            "parallel_auto": {"workers": par_workers_used, "summary": par_sum, "trials": [round(t, 3) for t in par_times]},
            "speedup": round(seq_sum["mean_s"] / par_sum["mean_s"], 2),
        },
        "sam3_vram_release": sam_vram,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== CONTROLLED BENCHMARK SUMMARY ===")
    print(f"TrackNetV3 (n={args.trials}): legacy={legacy_sum['mean_s']:.2f}±{legacy_sum['half_spread_s']:.2f}s | opt(s=1)={opt_s1_sum['mean_s']:.2f}±{opt_s1_sum['half_spread_s']:.2f}s ({report['tracknetv3']['speedup_same_stride']}x) | opt(auto s={opt_auto_runs[0]['stride']})={opt_auto_sum['mean_s']:.2f}±{opt_auto_sum['half_spread_s']:.2f}s ({report['tracknetv3']['speedup_with_auto_stride']}x)")
    print(f"Clip export {args.clip_count}x6s (n={args.trials}): seq(1)={seq_sum['mean_s']:.2f}±{seq_sum['half_spread_s']:.2f}s | par({par_workers_used})={par_sum['mean_s']:.2f}±{par_sum['half_spread_s']:.2f}s ({report['clip_export']['speedup']}x)")
    print(f"Saved: {args.out_json}")


if __name__ == "__main__":
    main()
