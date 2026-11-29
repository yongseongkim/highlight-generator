"""Outbound HTTPS pull agent for running a home Windows PC (or WSL2) as a worker.

No inbound ports or home router port-forwarding are required: the Windows PC
periodically sends outbound HTTPS requests to the OCI backend to report a
heartbeat, claim queued jobs, execute `worker.run_job` locally on CUDA, upload
`result.tar` via the job's write PAR URL, and report completion.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import sys
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request

from worker.par_io import redact_url, validate_par_url
from worker.run_job import WorkerConfig, parse_config, run_job

_URL_IN_TEXT = re.compile(r"https?://\S+")

HttpPostJsonFn = Callable[[str, dict[str, Any], dict[str, str], float], tuple[int, dict[str, Any] | None]]
JobExecutorFn = Callable[[WorkerConfig], dict[str, Any]]


@dataclass(frozen=True)
class PollAgentConfig:
    backend_url: str
    worker_token: str
    worker_id: str
    device: str = "cuda:0"
    gpu_name: str = ""
    models_dir: Path | None = None
    poll_interval_s: float = 10.0
    http_timeout_s: float = 30.0
    once: bool = False
    allow_http: bool = False


def redact_text_urls(text: str) -> str:
    """Mask any PAR URLs that might appear inside an exception message."""
    return _URL_IN_TEXT.sub(lambda m: redact_url(m.group(0)), text)


def _default_post_json(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, dict[str, Any] | None]:
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "User-Agent": "highlight-windows-agent/1",
            **headers,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            data = resp.read()
            if status == 204 or not data:
                return status, None
            return status, json.loads(data.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Backend HTTP {exc.code} at {redact_url(url)}: {redact_text_urls(detail)}") from None


def parse_agent_config(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> PollAgentConfig:
    environ = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend-url", default=environ.get("BACKEND_URL", ""))
    parser.add_argument("--worker-token", default=environ.get("WORKER_TOKEN", ""))
    parser.add_argument("--worker-id", default=environ.get("WORKER_ID", socket.gethostname()))
    parser.add_argument("--device", default=environ.get("DEVICE", "cuda:0"))
    parser.add_argument("--gpu-name", default=environ.get("GPU_NAME", ""))
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(environ["HIGHLIGHT_MODELS_DIR"]) if environ.get("HIGHLIGHT_MODELS_DIR") else None,
    )
    parser.add_argument("--poll-interval", type=float, default=float(environ.get("POLL_INTERVAL_S", "10")))
    parser.add_argument("--http-timeout", type=float, default=float(environ.get("HTTP_TIMEOUT_S", "30")))
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--allow-http", action="store_true", default=environ.get("ALLOW_HTTP", "").lower() in {"1", "true", "yes"})
    args = parser.parse_args(argv)

    if not args.backend_url.strip():
        raise ValueError("Provide --backend-url (or BACKEND_URL)")
    if not args.worker_token.strip():
        raise ValueError("Provide --worker-token (or WORKER_TOKEN)")
    if args.poll_interval <= 0 or args.http_timeout <= 0:
        raise ValueError("--poll-interval and --http-timeout must be positive")
    validate_par_url(args.backend_url, allow_http=args.allow_http)

    return PollAgentConfig(
        backend_url=args.backend_url.rstrip("/"),
        worker_token=args.worker_token.strip(),
        worker_id=args.worker_id.strip() or socket.gethostname(),
        device=args.device,
        gpu_name=args.gpu_name.strip(),
        models_dir=args.models_dir,
        poll_interval_s=args.poll_interval,
        http_timeout_s=args.http_timeout,
        once=args.once,
        allow_http=args.allow_http,
    )


def run_poll_once(
    config: PollAgentConfig,
    *,
    http_post_json: HttpPostJsonFn = _default_post_json,
    job_executor: JobExecutorFn = run_job,
) -> dict[str, Any] | None:
    """Send heartbeat, claim at most one job, execute it, and report completion."""
    auth_headers = {"Authorization": f"Bearer {config.worker_token}"}

    http_post_json(
        f"{config.backend_url}/api/worker/heartbeat",
        {
            "worker_id": config.worker_id,
            "target": "windows",
            "device": config.device,
            "gpu_name": config.gpu_name,
            "platform": platform.platform(),
        },
        auth_headers,
        config.http_timeout_s,
    )

    status, claimed = http_post_json(
        f"{config.backend_url}/api/worker/claim",
        {
            "worker_id": config.worker_id,
            "target": "windows",
            "device": config.device,
        },
        auth_headers,
        config.http_timeout_s,
    )
    if status == 204 or not claimed:
        return None

    job_id = str(claimed["job_id"])
    raw_env = claimed.get("env")
    if not isinstance(raw_env, dict):
        raise ValueError(f"Claimed job {job_id} is missing 'env' mapping")

    job_env = {str(k): str(v) for k, v in raw_env.items()}
    job_env["JOB_ID"] = job_id
    job_env["WORKER_TARGET"] = "windows"
    job_env["DEVICE"] = config.device
    if config.models_dir is not None:
        job_env["HIGHLIGHT_MODELS_DIR"] = str(config.models_dir)
    if config.allow_http:
        job_env["ALLOW_HTTP"] = "true"

    print(f"[windows-agent] claimed job={job_id} on {config.device}", flush=True)
    try:
        worker_cfg = parse_config([], env=job_env)
        manifest = job_executor(worker_cfg)
    except Exception as exc:
        safe_error = redact_text_urls(f"{type(exc).__name__}: {exc}")
        print(f"[windows-agent] job={job_id} failed: {safe_error}", file=sys.stderr, flush=True)
        http_post_json(
            f"{config.backend_url}/api/worker/complete",
            {
                "job_id": job_id,
                "worker_id": config.worker_id,
                "status": "failed",
                "error": safe_error,
            },
            auth_headers,
            config.http_timeout_s,
        )
        return {"job_id": job_id, "status": "failed", "error": safe_error}

    http_post_json(
        f"{config.backend_url}/api/worker/complete",
        {
            "job_id": job_id,
            "worker_id": config.worker_id,
            "status": "succeeded",
            "manifest": manifest,
        },
        auth_headers,
        config.http_timeout_s,
    )
    print(f"[windows-agent] job={job_id} succeeded", flush=True)
    return {"job_id": job_id, "status": "succeeded", "manifest": manifest}


def main(argv: list[str] | None = None) -> int:
    try:
        config = parse_agent_config(argv)
    except Exception as exc:
        print(f"[windows-agent] CONFIG ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    stop = False

    def _handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    print(
        f"[windows-agent] started worker_id={config.worker_id} device={config.device} "
        f"backend={redact_url(config.backend_url)}",
        flush=True,
    )
    while not stop:
        try:
            outcome = run_poll_once(config)
        except Exception as exc:
            print(f"[windows-agent] poll error: {redact_text_urls(str(exc))}", file=sys.stderr, flush=True)
            outcome = None
        if config.once:
            return 1 if outcome and outcome.get("status") == "failed" else 0
        if outcome is None and not stop:
            time.sleep(config.poll_interval_s)
    print("[windows-agent] stopped cleanly", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
