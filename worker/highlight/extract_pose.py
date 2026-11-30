"""Detect people and their 2D pose in a video with CUDA or Apple MPS.

    highlight-pose path/to/video.mp4 --stride 3

Writes <out-dir>/<video>_poses.npz (see pose.save_poses) and, unless --no-overlay,
<out-dir>/<video>_pose.mp4 with skeletons drawn on the sampled frames.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import queue
import threading
import time
from typing import Iterator

import cv2

from worker.highlight.pose import (
    PoseDetector,
    default_pose_batch_size,
    export_pose_tensorrt,
    file_identity,
    save_poses,
)
from worker.highlight.video import Frame, open_video, resolve_device
from worker.highlight.viz import draw_poses

MODELS_DIR = (
    Path(os.environ["HIGHLIGHT_MODELS_DIR"])
    if os.environ.get("HIGHLIGHT_MODELS_DIR")
    else Path(__file__).resolve().parents[2] / "models"
)


def model_path(value: str | Path) -> Path:
    model = Path(value)
    return MODELS_DIR / model if model.parent == Path(".") else model


def _iter_batches(frames: Iterator[Frame], batch_size: int, prefetch_batches: int) -> Iterator[list[Frame]]:
    """Group decoded frames into fixed-size batches, optionally prefetching on a worker thread."""
    if prefetch_batches <= 0:
        batch: list[Frame] = []
        for frame in frames:
            batch.append(frame)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
        return

    sentinel = object()
    q: queue.Queue = queue.Queue(maxsize=prefetch_batches)
    stop_event = threading.Event()

    def producer() -> None:
        batch: list[Frame] = []
        try:
            for frame in frames:
                if stop_event.is_set():
                    break
                batch.append(frame)
                if len(batch) >= batch_size:
                    q.put(("batch", batch))
                    batch = []
            if batch and not stop_event.is_set():
                q.put(("batch", batch))
        except BaseException as exc:  # pragma: no cover - surfaced to consumer
            q.put(("error", exc))
        finally:
            q.put(("done", sentinel))

    thread = threading.Thread(target=producer, name="pose-frame-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            kind, payload = q.get()
            if kind == "batch":
                yield payload
            elif kind == "error":
                raise payload
            else:
                break
    finally:
        stop_event.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--stride", type=int, default=3, help="run pose on every Nth frame (default: 3, ~10 fps for 30 fps video)")
    parser.add_argument("--model", default="yolo11s-pose.pt", help="YOLO pose weights (.pt or TensorRT .engine); bare names resolve in models/")
    parser.add_argument("--input-width", type=int, default=1920, help="model input width, multiple of 32 (default: 1920; smaller misses distant players)")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum person confidence")
    parser.add_argument("--batch-size", type=int, default=0, help="GPU pose batch size (default: 0 -> 16 on CUDA, 1 on MPS)")
    parser.add_argument("--prefetch", type=int, default=2, help="decoded batch prefetch queue size (0 disables threaded prefetch)")
    parser.add_argument("--tensorrt", action="store_true", help="CUDA only: export/reuse a dynamic-batch FP16 TensorRT engine")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--device", choices=["mps", "cuda", "cuda:0", "cuda:1"], help="default: CUDA when available, otherwise Apple MPS")
    parser.add_argument("--no-overlay", action="store_true", help="skip writing the skeleton overlay video")
    args = parser.parse_args(argv)
    if args.stride < 1:
        parser.error("--stride must be positive")
    if args.input_width < 32 or args.input_width % 32:
        parser.error("--input-width must be a positive multiple of 32")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be in (0, 1]")
    if args.batch_size < 0:
        parser.error("--batch-size must be nonnegative")
    if args.prefetch < 0:
        parser.error("--prefetch must be nonnegative")
    device = resolve_device(args.device, args.gpu)
    batch_size = args.batch_size if args.batch_size > 0 else default_pose_batch_size(device)

    source_model = model_path(args.model)
    runtime_model = source_model
    if args.tensorrt:
        runtime_model = export_pose_tensorrt(
            source_model,
            input_width=args.input_width,
            batch_size=batch_size,
            device=device,
        )
    source_identity = file_identity(args.video)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / f"{args.video.stem}_poses.npz"
    overlay_path = args.out_dir / f"{args.video.stem}_pose.mp4"

    t_start = time.perf_counter()
    reader = open_video(str(args.video), device)
    detector = PoseDetector(runtime_model, input_width=args.input_width, device=device, conf=args.conf)
    print(
        f"device   {device}; decoder {type(reader).__name__}; batch {batch_size}; "
        f"runtime {'tensorrt-fp16' if detector.is_engine else 'pytorch-fp16'}",
        flush=True,
    )
    info = reader.info
    writer = None
    if not args.no_overlay:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(overlay_path), fourcc, info.fps / args.stride, (info.width, info.height))
    t_loaded = time.perf_counter()

    # The first batch pays for GPU/model warmup, so per-frame timings skip it.
    sampled = []
    t_decode = t_pose = t_overlay = 0.0
    t_first = 0.0
    first_batch_frames = 0
    batch_iter = _iter_batches(reader.frames(args.stride), batch_size=batch_size, prefetch_batches=args.prefetch)
    batch_count = 0
    next_log_at = 300
    while True:
        t0 = time.perf_counter()
        batch = next(batch_iter, None)
        t1 = time.perf_counter()
        if batch is None:
            break
        poses_batch = detector.detect_batch([frame.rgb for frame in batch])
        t2 = time.perf_counter()
        for frame, poses in zip(batch, poses_batch):
            if writer is not None:
                bgr = frame.rgb.cpu().numpy()[..., ::-1].copy()
                writer.write(draw_poses(bgr, poses))
            sampled.append((frame.index, frame.time_s, poses))
        t3 = time.perf_counter()
        batch_count += 1
        if batch_count == 1:
            t_first = t3 - t0
            first_batch_frames = len(batch)
        else:
            t_decode += t1 - t0
            t_pose += t2 - t1
            t_overlay += t3 - t2
        if len(sampled) >= next_log_at:
            print(
                f"progress {batch[-1].time_s:.1f} s of video, {len(sampled)} sampled frames, "
                f"{time.perf_counter() - t_start:.1f} s elapsed",
                flush=True,
            )
            next_log_at = ((len(sampled) // 300) + 1) * 300
    if writer is not None:
        writer.release()
    t_end = time.perf_counter()

    # Preserve cache identity against the source checkpoint passed by the user so
    # TensorRT engine reuse matches existing pose caches seamlessly.
    cache_model = source_model if source_model.is_file() else runtime_model
    save_poses(
        npz_path,
        sampled,
        meta={
            "video": str(args.video.resolve()),
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "frames": reader.frames_decoded,
            "stride": args.stride,
            "model": cache_model.name,
            "runtime_model": runtime_model.name,
            "source_identity": source_identity,
            "model_identity": file_identity(cache_model),
            "input_width": args.input_width,
            "conf": args.conf,
            "batch_size": batch_size,
            "tensorrt": bool(detector.is_engine),
            "device": device,
            "decoder": type(reader).__name__,
            "quantize": 16,
            "timing": {
                "load_s": t_loaded - t_start,
                "first_frame_s": t_first if sampled else 0.0,
                "processing_s": t_end - t_start,
                "steady_decode_s": t_decode,
                "steady_pose_s": t_pose,
                "steady_overlay_s": t_overlay,
            },
        },
    )

    n = len(sampled)
    if n == 0:
        print(f"No frames decoded from {args.video}")
        return
    people = [len(p.track_ids) for _, _, p in sampled]
    track_ids = {int(i) for _, _, p in sampled for i in p.track_ids if i >= 0}
    untracked = sum(int((p.track_ids < 0).sum()) for _, _, p in sampled)
    duration = reader.frames_decoded / info.fps
    steady = max(n - first_batch_frames, 1)
    print(f"video    {info.width}x{info.height} @ {info.fps:.2f} fps, {reader.frames_decoded} frames ({duration:.1f} s)")
    print(
        f"pose     {n} frames (every {args.stride}), {sum(people) / n:.1f} people/frame (min {min(people)}, max {max(people)}),"
        f" {len(track_ids)} track IDs, {untracked}/{sum(people)} detections without an ID"
    )
    print(
        f"per sampled frame  decode {t_decode / steady * 1000:.1f} ms (incl. {args.stride - 1} skipped)"
        f" | pose {t_pose / steady * 1000:.1f} ms | overlay {t_overlay / steady * 1000:.1f} ms"
    )
    steady_speed = duration * (n - first_batch_frames) / n / max(t_decode + t_pose + t_overlay, 1e-9)
    print(
        f"total    {t_end - t_start:.2f} s = load {t_loaded - t_start:.2f} s + warmup {t_first:.2f} s"
        f" + rest {t_end - t_loaded - t_first:.2f} s ({steady_speed:.1f}x realtime after warmup)"
    )
    print(f"saved    {npz_path}" + ("" if writer is None else f"\n         {overlay_path}"))


if __name__ == "__main__":
    main()
