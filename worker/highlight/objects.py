"""Interchangeable detail detectors, run only on shortlisted keyframes."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time
from typing import Iterator

import numpy as np
from ultralytics import YOLO, YOLOE

from worker.highlight.sam import Detection
from worker.highlight.video import resolve_device

DEFAULT_YOLOE_MODEL = "yoloe-11s-seg.pt"
_CHDIR_LOCK = threading.Lock()


@contextmanager
def _temp_working_dir(directory: Path) -> Iterator[None]:
    """Run Ultralytics asset helpers inside `directory` so weights never pollute repo root."""
    directory.mkdir(parents=True, exist_ok=True)
    with _CHDIR_LOCK:
        previous = Path.cwd()
        os.chdir(directory)
        try:
            yield
        finally:
            os.chdir(previous)


def require_yoloe_weights(model: str | Path) -> None:
    path = Path(model)
    if not path.is_file():
        raise FileNotFoundError(
            f"YOLOE checkpoint not found: {path}. "
            f"Download a promptable YOLOE checkpoint (e.g. {DEFAULT_YOLOE_MODEL}) into models/."
        )


class YoloObjects:
    """Use a local detection/segmentation checkpoint, including a trained shuttle model.

    Ordinary COCO weights do not have a badminton shuttlecock class. Class names
    come from the checkpoint, rather than relabeling a sports ball as a shuttle.
    """

    def __init__(self, model: Path, device: str, imgsz: int = 640):
        if not model.is_file():
            raise FileNotFoundError(f"Object checkpoint not found: {model}")
        self.device = resolve_device(device)
        self.model_path = Path(model)
        self.model = YOLO(str(model))
        if self.model.task not in {"detect", "segment"}:
            raise ValueError("--object-model must be a YOLO detection or segmentation checkpoint")
        self.imgsz = imgsz
        self.calls = 0
        self.inference_s = 0.0

    def detect(self, bgr: np.ndarray, prompts: list[str]) -> list[Detection]:
        # Closed-set YOLO uses its trained classes; text prompts apply to open-vocabulary backends.
        started = time.perf_counter()
        predict_kwargs = {"imgsz": self.imgsz, "device": self.device, "verbose": False}
        if self.model_path.suffix.lower() != ".engine":
            predict_kwargs["quantize"] = 16
        result = self.model.predict(bgr, **predict_kwargs)[0]
        boxes = result.boxes
        found = [
            Detection(result.names[int(label)], float(conf), box)
            for box, conf, label in zip(
                boxes.xyxy.float().cpu().numpy(),
                boxes.conf.float().cpu().numpy(),
                boxes.cls.int().cpu().numpy(),
            )
        ]
        self.calls += 1
        self.inference_s += time.perf_counter() - started
        return found


class YoloEObjects:
    """Opt-in experimental open-vocabulary detector via Ultralytics YOLOE on GPU.

    Note: RTX 4060 Ti evaluation on badminton crops showed 0% recall for tiny
    shuttlecocks/rackets compared to SAM 3 (52/60 frames), so SAM 3 remains the
    recommended badminton default. Prompt embedding assets (mobileclip_blt.ts)
    are kept inside the checkpoint's parent directory rather than repo root.
    """

    def __init__(self, model: str | Path, device: str, imgsz: int = 640, conf: float = 0.25):
        require_yoloe_weights(model)
        self.model_path = Path(model).resolve()
        self.device = resolve_device(device)
        self.model = YOLOE(str(self.model_path))
        self.imgsz = imgsz
        self.conf = conf
        self._prompts: tuple[str, ...] | None = None
        self.calls = 0
        self.inference_s = 0.0

    def _ensure_prompts(self, prompts: list[str]) -> list[str]:
        cleaned = [p.strip() for p in prompts if p and p.strip()]
        if not cleaned:
            raise ValueError("YOLOE requires at least one non-empty text prompt")
        key = tuple(cleaned)
        if key != self._prompts:
            # Keep MobileCLIP text encoder weights in models/ instead of polluting repo root.
            with _temp_working_dir(self.model_path.parent):
                embeddings = self.model.get_text_pe(cleaned)
                self.model.set_classes(cleaned, embeddings)
            self._prompts = key
        return cleaned

    def detect(self, bgr: np.ndarray, prompts: list[str]) -> list[Detection]:
        cleaned = self._ensure_prompts(prompts)
        started = time.perf_counter()
        # Omit `quantize=16` on YOLOE: Ultralytics re-quantization adds ~350 ms/call overhead.
        result = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        found: list[Detection] = []
        if boxes is not None and len(boxes):
            names = result.names if isinstance(result.names, dict) else {}
            for box, conf, label in zip(
                boxes.xyxy.float().cpu().numpy(),
                boxes.conf.float().cpu().numpy(),
                boxes.cls.int().cpu().numpy(),
            ):
                idx = int(label)
                name = cleaned[idx] if 0 <= idx < len(cleaned) else str(names.get(idx, idx))
                found.append(Detection(name, float(conf), box))
        self.calls += 1
        self.inference_s += time.perf_counter() - started
        return found
