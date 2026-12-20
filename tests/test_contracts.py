"""Architectural boundary and cross-layer contract guard tests.

Enforces invariants from AGENTS.md via automated checks rather than prose alone:
1. Top-level `worker/*.py` modules stay stdlib-only (no GPU/web/cloud SDK imports).
2. `backend/app/**/*.py` stays free of PyTorch/CUDA/OpenCV/Ultralytics imports.
3. Shared option defaults and enums stay consistent across worker, backend, SQL, and frontend.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
import unittest

from worker.contracts import (
    CLI_DETAIL_BACKENDS,
    DEFAULT_CANDIDATE_CLIPS_PER_MINUTE,
    DEFAULT_DETAIL_BACKEND,
    DEFAULT_RECOMMENDED_PER_MINUTE,
    DEFAULT_SPORT,
    DEFAULT_VIDEO_ENCODER,
    VIDEO_ENCODER_FFMPEG_FLAGS,
    VIDEO_ENCODERS,
    WORKER_DETAIL_BACKENDS,
    WORKER_SPORTS,
    resolve_candidate_pool_limit,
    resolve_recommended_limits,
    validate_vlm_pair,
)
from worker.dispatch import WorkerJobSpec
from worker.run_job import parse_config

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = REPO_ROOT / "worker"
BACKEND_APP_DIR = REPO_ROOT / "backend" / "app"
FORBIDDEN_GPU_MODULES = frozenset({
    "torch",
    "torchvision",
    "cv2",
    "ultralytics",
    "numpy",
    "imageio_ffmpeg",
    "tensorrt",
    "onnx",
})


def _top_level_imports(path: Path) -> set[tuple[str, str]]:
    """Return {(root_module, full_module)} for module-level imports in `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[tuple[str, str]] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                imports.add((root, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            imports.add((root, node.module))
    return imports


def _all_imports(path: Path) -> set[tuple[str, str]]:
    """Return {(root_module, full_module)} for all imports anywhere in `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                imports.add((root, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            imports.add((root, node.module))
    return imports


class BoundaryAndContractTests(unittest.TestCase):
    def test_top_level_worker_modules_are_stdlib_only(self):
        stdlib = sys.stdlib_module_names | {"__future__"}
        worker_py_files = sorted(WORKER_DIR.glob("*.py"))
        self.assertGreater(len(worker_py_files), 0)
        for path in worker_py_files:
            for root, full in _top_level_imports(path):
                self.assertFalse(
                    full == "worker.highlight" or full.startswith("worker.highlight."),
                    f"{path.name} must not import GPU engine {full!r} at top level",
                )
                self.assertIn(
                    root,
                    stdlib | {"worker"},
                    f"{path.name} imports non-stdlib module {full!r}; keep worker/*.py stdlib-only",
                )

    def test_backend_app_is_free_of_gpu_and_vision_dependencies(self):
        backend_files = sorted(BACKEND_APP_DIR.rglob("*.py"))
        self.assertGreater(len(backend_files), 0)
        for path in backend_files:
            for root, full in _all_imports(path):
                self.assertNotIn(
                    root,
                    FORBIDDEN_GPU_MODULES,
                    f"{path.relative_to(REPO_ROOT)} must not import GPU/vision package {full!r}",
                )
                self.assertFalse(
                    full == "worker.highlight" or full.startswith("worker.highlight."),
                    f"{path.relative_to(REPO_ROOT)} must not import {full!r}",
                )

    def test_standalone_dispatcher_does_not_import_fastapi_or_web_app(self):
        dispatcher_path = BACKEND_APP_DIR / "dispatcher.py"
        self.assertTrue(dispatcher_path.is_file())
        for root, full in _all_imports(dispatcher_path):
            self.assertNotEqual(root, "fastapi", "app/dispatcher.py must stay decoupled from FastAPI")
            self.assertNotEqual(full, "app.main", "app/dispatcher.py must not import app.main")

    def test_contract_constants_are_internally_consistent(self):
        self.assertIn(DEFAULT_SPORT, WORKER_SPORTS)
        self.assertIn(DEFAULT_DETAIL_BACKEND, WORKER_DETAIL_BACKENDS)
        self.assertTrue(set(WORKER_DETAIL_BACKENDS).issubset(set(CLI_DETAIL_BACKENDS)))
        self.assertIn(DEFAULT_VIDEO_ENCODER, VIDEO_ENCODERS)
        self.assertEqual(set(VIDEO_ENCODERS), set(VIDEO_ENCODER_FFMPEG_FLAGS))

        validate_vlm_pair(None, None)
        validate_vlm_pair("http://127.0.0.1:11434/v1/chat/completions", "qwen3-vl:8b")
        with self.assertRaises(ValueError):
            validate_vlm_pair("http://127.0.0.1:11434/v1/chat/completions", None)
        with self.assertRaises(ValueError):
            validate_vlm_pair(None, "qwen3-vl:8b")

    def test_worker_spec_and_cli_defaults_match_shared_contracts(self):
        court = {
            "normalized": True,
            "polygon": [[0.2, 0.2], [0.8, 0.2], [0.85, 0.9], [0.15, 0.9]],
            "net": [[0.2, 0.55], [0.8, 0.55]],
        }
        spec = WorkerJobSpec(
            job_id="contract-check",
            court_config=court,
            input_file=Path("dummy.mp4"),
            output_tar=Path("out.tar"),
        )
        self.assertEqual(spec.sport, DEFAULT_SPORT)
        self.assertEqual(spec.detail_backend, DEFAULT_DETAIL_BACKEND)
        self.assertEqual(spec.video_encoder, DEFAULT_VIDEO_ENCODER)

        cfg = parse_config(
            [],
            env={
                "INPUT_FILE": "dummy.mp4",
                "OUTPUT_TAR": "out.tar",
                "COURT_JSON": '{"normalized":true,"polygon":[[0.2,0.2],[0.8,0.2],[0.85,0.9],[0.15,0.9]]}',
            },
        )
        self.assertEqual(cfg.sport, DEFAULT_SPORT)
        self.assertEqual(cfg.detail_backend, DEFAULT_DETAIL_BACKEND)
        self.assertEqual(cfg.video_encoder, DEFAULT_VIDEO_ENCODER)

    def test_sql_schema_and_frontend_types_match_shared_contracts(self):
        schema_sql = (REPO_ROOT / "backend" / "app" / "db" / "schema.sql").read_text(encoding="utf-8")
        self.assertRegex(
            schema_sql,
            rf"detail_backend\s+TEXT\s+NOT\s+NULL\s+DEFAULT\s+'{re.escape(DEFAULT_DETAIL_BACKEND)}'",
        )

        ts_types = (REPO_ROOT / "frontend" / "src" / "types.ts").read_text(encoding="utf-8")
        match = re.search(r"detail_backend:\s*([^;\n]+);", ts_types)
        self.assertIsNotNone(match, "detail_backend union missing in frontend/src/types.ts")
        ts_backends = set(re.findall(r'"([^"]+)"', match.group(1)))
        self.assertEqual(ts_backends, set(WORKER_DETAIL_BACKENDS))

        wizard_tsx = (REPO_ROOT / "frontend" / "src" / "components" / "NewJobWizard.tsx").read_text(encoding="utf-8")
        self.assertIn(f'("{DEFAULT_DETAIL_BACKEND}")', wizard_tsx)

    def test_duration_proportional_recommended_and_candidate_pool_limits(self):
        self.assertGreater(DEFAULT_CANDIDATE_CLIPS_PER_MINUTE, DEFAULT_RECOMMENDED_PER_MINUTE)

        # Recommended limits scale smoothly with video duration when auto (0 / None).
        self.assertEqual(resolve_recommended_limits(180.0), (3, 60.0))
        self.assertEqual(resolve_recommended_limits(600.0), (5, 120.0))
        self.assertEqual(resolve_recommended_limits(1200.0), (10, 240.0))
        self.assertEqual(resolve_recommended_limits(1800.0), (15, 360.0))
        self.assertEqual(resolve_recommended_limits(3600.0), (25, 600.0))
        # Explicit overrides are preserved verbatim.
        self.assertEqual(resolve_recommended_limits(1800.0, max_highlights=7, highlight_budget=90.0), (7, 90.0))
        with self.assertRaises(ValueError):
            resolve_recommended_limits(600.0, max_highlights=-1)
        with self.assertRaises(ValueError):
            resolve_recommended_limits(600.0, highlight_budget=-10.0)

        # Candidate clip pool scales ~4 clips/min (clamped [10, 120]), never below min_required.
        self.assertEqual(resolve_candidate_pool_limit(60.0), 10)
        self.assertEqual(resolve_candidate_pool_limit(180.0), 12)
        self.assertEqual(resolve_candidate_pool_limit(600.0), 40)
        self.assertEqual(resolve_candidate_pool_limit(720.0), 48)
        self.assertEqual(resolve_candidate_pool_limit(1200.0), 80)
        self.assertEqual(resolve_candidate_pool_limit(2400.0), 120)
        self.assertEqual(resolve_candidate_pool_limit(600.0, max_candidate_clips=25), 25)
        self.assertEqual(resolve_candidate_pool_limit(600.0, max_candidate_clips=4, min_required=6), 6)
        self.assertEqual(resolve_candidate_pool_limit(600.0, max_candidate_clips=-1, min_required=5), 5)
        with self.assertRaises(ValueError):
            resolve_candidate_pool_limit(600.0, max_candidate_clips=-2)


if __name__ == "__main__":
    unittest.main()
