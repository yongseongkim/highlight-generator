"""Stdlib-only local development launcher for dashboard, worker, and all-in-one dev.

Provides three `uv run` entrypoints configured in `pyproject.toml`:
- `uv run dev`: Start local PostgreSQL, frontend static bundle, FastAPI backend,
  and a local polling worker together in one terminal.
- `uv run dashboard`: Start local PostgreSQL, frontend static bundle, and FastAPI
  backend (local, LAN-shared for remote PC/WSL workers, or local + cloud Spot).
- `uv run worker`: Start `worker.poll_agent` with auto-detected or preset
  `mac` / `pc` / `wsl` defaults.

This module uses Python stdlib and `worker.poll_agent` only so top-level
`worker/*.py` dependency isolation stays intact.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from worker.par_io import LOOPBACK_HOSTS, redact_url
from worker.poll_agent import main as poll_agent_main

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
FRONTEND_DIR = REPO_ROOT / "frontend"
DEFAULT_ENV_FILE = BACKEND_DIR / ".env"
DOCKER_COMPOSE_FILE = BACKEND_DIR / "docker-compose.yml"

DEFAULT_DATABASE_URL = "postgresql://highlight:highlight_dev_password@127.0.0.1:5432/highlight"
DEFAULT_WORKER_TOKEN = "dev-worker-token"
DEFAULT_POLL_INTERVAL_S = 5.0

WORKER_PROFILES = ("auto", "mac", "pc", "wsl")
DASHBOARD_PROFILES = ("local", "lan", "spot")
DEV_PROFILES = ("auto", "mac", "pc", "wsl", "lan", "spot")


@dataclass(frozen=True)
class ManagedCommand:
    name: str
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]


def is_wsl(
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    proc_version: str | None = None,
) -> bool:
    """Return True when running inside Windows Subsystem for Linux (WSL)."""
    plat = sys.platform if platform_name is None else platform_name
    if not plat.startswith("linux"):
        return False
    environ = os.environ if env is None else env
    if environ.get("WSL_DISTRO_NAME") or environ.get("WSL_INTEROP"):
        return True
    if proc_version is None:
        try:
            proc_version = Path("/proc/version").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
    return "microsoft" in proc_version.lower()


def detect_host_profile(
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    proc_version: str | None = None,
) -> str:
    """Detect the current host worker profile: `mac`, `wsl`, or `pc`."""
    plat = sys.platform if platform_name is None else platform_name
    if plat == "darwin":
        return "mac"
    if is_wsl(platform_name=plat, env=env, proc_version=proc_version):
        return "wsl"
    return "pc"


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE `.env` file without external dependencies."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and "=" in line[7:]:
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if val and val[0] in {"'", '"'}:
            quote = val[0]
            end_idx = val.find(quote, 1)
            if end_idx != -1:
                val = val[1:end_idx]
        else:
            for idx, ch in enumerate(val):
                if ch == "#" and idx > 0 and val[idx - 1].isspace():
                    val = val[:idx].rstrip()
                    break
        values[key] = val
    return values


def detect_lan_ip() -> str:
    """Best-effort LAN IPv4 address for sharing a local dashboard with another PC."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    return "127.0.0.1"


def detect_nvidia_gpu_name() -> str:
    """Return the first NVIDIA GPU model name via `nvidia-smi`, or empty string."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return ""
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    for line in proc.stdout.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return ""


def _resolve_env_file(env_file: Path | None) -> Path | None:
    if env_file is not None:
        if not env_file.is_file():
            raise FileNotFoundError(f"Env file not found: {env_file}")
        return env_file.resolve()
    return DEFAULT_ENV_FILE if DEFAULT_ENV_FILE.is_file() else None


def _clean_hostname() -> str:
    raw = socket.gethostname().split(".", 1)[0].strip().lower()
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in raw).strip("-_")
    return cleaned or "host"


def _configured_spot_targets(env: Mapping[str, str]) -> list[str]:
    targets: list[str] = []
    if (
        env.get("GCP_PROJECT_ID", "").strip()
        and env.get("GCP_BATCH_IMAGE_URI", "").strip()
        and env.get("GCP_WORKER_SA_EMAIL", "").strip()
        and (env.get("GCP_SA_JSON_B64", "").strip() or env.get("GCP_SA_JSON_FILE", "").strip())
    ):
        targets.append("gcp")
    if (
        env.get("TENCENT_IMAGE_ID", "").strip()
        and env.get("TENCENT_CONTAINER_IMAGE", "").strip()
        and env.get("TENCENT_VPC_ID", "").strip()
        and env.get("TENCENT_SUBNET_ID", "").strip()
        and env.get("TENCENT_SECRET_ID", "").strip()
        and env.get("TENCENT_SECRET_KEY", "").strip()
    ):
        targets.append("tencent")
    return targets


def validate_spot_environment(env: Mapping[str, str]) -> list[str]:
    """Return a list of missing configuration items required for `--profile spot`."""
    errors: list[str] = []
    storage_mode = env.get("STORAGE_MODE", "").strip().lower()
    if storage_mode != "oci":
        errors.append("STORAGE_MODE=oci (required so cloud Spot workers can access PAR URLs)")
    if not env.get("OCI_NAMESPACE", "").strip():
        errors.append("OCI_NAMESPACE")
    if not env.get("OCI_BUCKET_NAME", "").strip():
        errors.append("OCI_BUCKET_NAME")

    spot_targets = _configured_spot_targets(env)
    if not spot_targets:
        errors.append(
            "GCP Spot (GCP_PROJECT_ID, GCP_BATCH_IMAGE_URI, GCP_WORKER_SA_EMAIL, "
            "GCP_SA_JSON_B64 or GCP_SA_JSON_FILE) or Tencent Spot "
            "(TENCENT_IMAGE_ID, TENCENT_CONTAINER_IMAGE, TENCENT_VPC_ID, "
            "TENCENT_SUBNET_ID, TENCENT_SECRET_ID, TENCENT_SECRET_KEY)"
        )
    return errors


def build_dashboard_env(
    *,
    profile: str,
    host: str,
    port: int,
    public_url: str | None = None,
    target: str | None = None,
    worker_token: str | None = None,
    dotenv: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    lan_ip: str | None = None,
) -> tuple[dict[str, str], str]:
    """Assemble backend process env and resolved bind host for `dashboard`/`dev`."""
    if profile not in DASHBOARD_PROFILES:
        raise ValueError(f"Unsupported dashboard profile: {profile!r}")

    env_in = dict(os.environ if base_env is None else base_env)
    dotenv_map = dict(dotenv or {})
    explicit_keys = set(env_in.keys())

    # Precedence: CLI flags > shell env > backend/.env > local defaults.
    merged: dict[str, str] = {
        "DATABASE_URL": DEFAULT_DATABASE_URL,
        "AUTH_MODE": "local",
        "STORAGE_MODE": "local",
        "PUBLISHER_MODE": "local",
        "ENABLE_IN_PROCESS_DISPATCHER": "true",
        "WORKER_DEFAULT_TARGET": "windows",
        "WORKER_TOKEN": DEFAULT_WORKER_TOKEN,
    }
    merged.update(dotenv_map)
    merged.update(env_in)

    bind_host = host
    if profile == "lan" and bind_host == "127.0.0.1":
        bind_host = "0.0.0.0"

    if public_url:
        resolved_public_url = public_url.rstrip("/")
    elif profile == "lan":
        resolved_ip = lan_ip or detect_lan_ip()
        resolved_public_url = f"http://{resolved_ip}:{port}"
    elif "PUBLIC_BASE_URL" in explicit_keys or "PUBLIC_BASE_URL" in dotenv_map:
        resolved_public_url = merged["PUBLIC_BASE_URL"].rstrip("/")
    else:
        url_host = "127.0.0.1" if bind_host in {"0.0.0.0", "::"} else bind_host
        resolved_public_url = f"http://{url_host}:{port}"
    merged["PUBLIC_BASE_URL"] = resolved_public_url

    if worker_token is not None:
        merged["WORKER_TOKEN"] = worker_token
    elif not merged.get("WORKER_TOKEN", "").strip():
        merged["WORKER_TOKEN"] = DEFAULT_WORKER_TOKEN

    if profile == "spot":
        if "STORAGE_MODE" not in explicit_keys and dotenv_map.get("STORAGE_MODE", "").strip().lower() != "oci":
            merged["STORAGE_MODE"] = "oci"
        # Local machines outside OCI VMs cannot use instance_principal auth.
        if "OCI_AUTH_MODE" not in explicit_keys and "OCI_AUTH_MODE" not in dotenv_map:
            merged["OCI_AUTH_MODE"] = "config_file"
        if "ENABLE_IN_PROCESS_DISPATCHER" not in explicit_keys and "ENABLE_IN_PROCESS_DISPATCHER" not in dotenv_map:
            merged["ENABLE_IN_PROCESS_DISPATCHER"] = "true"
        if target is None and "WORKER_DEFAULT_TARGET" not in explicit_keys:
            current_target = merged.get("WORKER_DEFAULT_TARGET", "").strip().lower()
            if current_target in {"", "local", "windows"}:
                spot_targets = _configured_spot_targets(merged)
                merged["WORKER_DEFAULT_TARGET"] = spot_targets[0] if spot_targets else "gcp"

    if target is not None:
        merged["WORKER_DEFAULT_TARGET"] = target

    # Prepend repo root so backend imports top-level `worker.*` across OSes.
    existing_pythonpath = merged.get("PYTHONPATH", "")
    repo_root_str = str(REPO_ROOT)
    parts = [p for p in existing_pythonpath.split(os.pathsep) if p]
    if repo_root_str not in parts:
        parts.insert(0, repo_root_str)
    merged["PYTHONPATH"] = os.pathsep.join(parts)
    merged.setdefault("PYTHONUNBUFFERED", "1")

    return merged, bind_host


def build_worker_argv(
    *,
    profile: str = "auto",
    backend_url: str | None = None,
    worker_token: str | None = None,
    worker_id: str | None = None,
    device: str | None = None,
    gpu_name: str | None = None,
    models_dir: Path | None = None,
    poll_interval: float | None = None,
    http_timeout: float | None = None,
    once: bool = False,
    allow_http: bool = False,
    dotenv: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    detected_profile: str | None = None,
    detected_gpu_name: str | None = None,
    hostname: str | None = None,
) -> tuple[list[str], str]:
    """Build CLI argv for `worker.poll_agent.main()` and return `(argv, resolved_profile)`."""
    if profile not in WORKER_PROFILES:
        raise ValueError(f"Unsupported worker profile: {profile!r}")

    env_in = os.environ if base_env is None else base_env
    dotenv_map = dotenv or {}
    resolved_profile = (
        (detected_profile or detect_host_profile(env=env_in))
        if profile == "auto"
        else profile
    )

    resolved_url = (
        backend_url
        or env_in.get("BACKEND_URL", "").strip()
        or dotenv_map.get("PUBLIC_BASE_URL", "").strip()
        or "http://127.0.0.1:8000"
    ).rstrip("/")

    resolved_token = (
        worker_token
        or env_in.get("WORKER_TOKEN", "").strip()
        or dotenv_map.get("WORKER_TOKEN", "").strip()
        or DEFAULT_WORKER_TOKEN
    )

    default_device = "mps" if resolved_profile == "mac" else "cuda:0"
    resolved_device = device or env_in.get("DEVICE", "").strip() or default_device

    host_slug = hostname or _clean_hostname()
    resolved_worker_id = (
        worker_id
        or env_in.get("WORKER_ID", "").strip()
        or f"{resolved_profile}-{host_slug}"
    )

    resolved_gpu_name = gpu_name if gpu_name is not None else env_in.get("GPU_NAME", "").strip()
    if not resolved_gpu_name and resolved_profile in {"pc", "wsl"}:
        resolved_gpu_name = (
            detect_nvidia_gpu_name() if detected_gpu_name is None else detected_gpu_name
        )

    resolved_poll_interval = (
        poll_interval
        if poll_interval is not None
        else float(env_in.get("POLL_INTERVAL_S", str(DEFAULT_POLL_INTERVAL_S)))
    )

    argv = [
        "--backend-url",
        resolved_url,
        "--worker-token",
        resolved_token,
        "--worker-id",
        resolved_worker_id,
        "--device",
        resolved_device,
        "--poll-interval",
        str(resolved_poll_interval),
    ]
    if resolved_gpu_name:
        argv.extend(["--gpu-name", resolved_gpu_name])
    if models_dir is not None:
        argv.extend(["--models-dir", str(models_dir)])
    if http_timeout is not None:
        argv.extend(["--http-timeout", str(http_timeout)])
    if once:
        argv.append("--once")
    if allow_http:
        argv.append("--allow-http")
    return argv, resolved_profile


def build_uvicorn_command(
    *,
    bind_host: str,
    port: int,
    reload: bool,
    storage_mode: str,
    uv_bin: str | None = None,
) -> tuple[str, ...]:
    """Construct the `uv run --directory backend uvicorn ...` command."""
    uv_exe = uv_bin or shutil.which("uv") or "uv"
    cmd: list[str] = [uv_exe, "run", "--directory", str(BACKEND_DIR)]
    if storage_mode == "oci":
        cmd.extend(["--extra", "oci"])
    cmd.extend([
        "uvicorn",
        "app.main:create_app",
        "--factory",
        "--host",
        bind_host,
        "--port",
        str(port),
    ])
    if reload:
        cmd.append("--reload")
    return tuple(cmd)


def _tcp_port_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _parse_database_host_port(database_url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlsplit(database_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    return host, port


def ensure_local_postgres(database_url: str, *, timeout_s: float = 30.0) -> None:
    """Start local docker-compose PostgreSQL when pointing at loopback and not yet listening."""
    host, port = _parse_database_host_port(database_url)
    if host not in LOOPBACK_HOSTS:
        print(f"[db] Using external PostgreSQL at {host}:{port}", flush=True)
        return
    if _tcp_port_open(host, port):
        print(f"[db] PostgreSQL already listening on {host}:{port}", flush=True)
        return
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError(
            f"PostgreSQL is not listening on {host}:{port} and `docker` was not found. "
            "Start PostgreSQL manually or pass --no-db."
        )
    print(f"[db] Starting local PostgreSQL via {DOCKER_COMPOSE_FILE.relative_to(REPO_ROOT)}...", flush=True)
    proc = subprocess.run(
        [docker_bin, "compose", "-f", str(DOCKER_COMPOSE_FILE), "up", "-d"],
        cwd=REPO_ROOT,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("`docker compose up -d` failed. Make sure Docker Desktop/daemon is running.")

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready = subprocess.run(
            [
                docker_bin,
                "compose",
                "-f",
                str(DOCKER_COMPOSE_FILE),
                "exec",
                "-T",
                "postgres",
                "pg_isready",
                "-U",
                "highlight",
                "-d",
                "highlight",
            ],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if ready.returncode == 0 and _tcp_port_open(host, port):
            print(f"[db] PostgreSQL ready on {host}:{port}", flush=True)
            return
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for PostgreSQL on {host}:{port}")


def ensure_frontend_dist(*, force_build: bool = False) -> None:
    """Ensure `frontend/dist/index.html` exists so backend serves the Same-Origin web UI."""
    dist_index = FRONTEND_DIR / "dist" / "index.html"
    if dist_index.is_file() and not force_build:
        return
    npm_bin = shutil.which("npm")
    if not npm_bin:
        raise RuntimeError("`npm` not found; install Node.js 20+ to build frontend/dist/")
    if not (FRONTEND_DIR / "node_modules").is_dir():
        print("[web] Installing frontend dependencies (npm install)...", flush=True)
        subprocess.run([npm_bin, "--prefix", str(FRONTEND_DIR), "install"], cwd=REPO_ROOT, check=True)
    print("[web] Building frontend static bundle (frontend/dist/)...", flush=True)
    subprocess.run([npm_bin, "--prefix", str(FRONTEND_DIR), "run", "build"], cwd=REPO_ROOT, check=True)


def build_watch_web_command(env: Mapping[str, str]) -> ManagedCommand:
    """Build a Same-Origin `vite build --watch` command that updates `frontend/dist/`."""
    npm_bin = shutil.which("npm")
    if not npm_bin:
        raise RuntimeError("`npm` not found; install Node.js 20+ for --watch-web")
    if not (FRONTEND_DIR / "node_modules").is_dir():
        print("[web] Installing frontend dependencies (npm install)...", flush=True)
        subprocess.run([npm_bin, "--prefix", str(FRONTEND_DIR), "install"], cwd=REPO_ROOT, check=True)
    return ManagedCommand(
        name="web",
        argv=(npm_bin, "--prefix", str(FRONTEND_DIR), "exec", "--", "vite", "build", "--watch"),
        cwd=REPO_ROOT,
        env=dict(env),
    )


def wait_for_backend_health(
    base_url: str,
    *,
    timeout_s: float = 30.0,
    process: subprocess.Popen[str] | None = None,
) -> bool:
    """Poll `/api/health` until the backend is ready or exits early."""
    health_url = f"{base_url.rstrip('/')}/api/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if 200 <= getattr(resp, "status", 200) < 300:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.4)
    return False


def _stream_output(name: str, pipe: Any) -> None:
    if pipe is None:
        return
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            sys.stdout.write(f"[{name}] {line}")
            sys.stdout.flush()
    except ValueError:
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def _terminate_processes(procs: Sequence[tuple[str, subprocess.Popen[str]]]) -> None:
    for _name, proc in procs:
        if proc.poll() is not None:
            continue
        try:
            proc.terminate()
        except OSError:
            pass

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if all(proc.poll() is not None for _, proc in procs):
            return
        time.sleep(0.1)

    for _name, proc in procs:
        if proc.poll() is not None:
            continue
        try:
            proc.kill()
        except OSError:
            pass


def run_managed_commands(
    commands: Sequence[ManagedCommand],
    *,
    wait_after_first_url: str | None = None,
) -> int:
    """Launch child processes with prefixed logs and tear down cleanly on Ctrl+C or exit."""
    procs: list[tuple[str, subprocess.Popen[str]]] = []
    threads: list[threading.Thread] = []
    stop_requested = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal) if hasattr(signal, "SIGTERM") else None

    try:
        for idx, cmd in enumerate(commands):
            if stop_requested:
                break
            proc = subprocess.Popen(
                list(cmd.argv),
                cwd=cmd.cwd,
                env=cmd.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            procs.append((cmd.name, proc))
            t = threading.Thread(target=_stream_output, args=(cmd.name, proc.stdout), daemon=True)
            t.start()
            threads.append(t)

            if idx == 0 and wait_after_first_url and len(commands) > 1:
                print(f"[dev] Waiting for backend at {wait_after_first_url} ...", flush=True)
                ready = wait_for_backend_health(wait_after_first_url, timeout_s=30.0, process=proc)
                if not ready:
                    if proc.poll() is not None:
                        print(
                            f"[dev] {cmd.name} exited before becoming ready (code={proc.returncode})",
                            file=sys.stderr,
                            flush=True,
                        )
                        return proc.returncode or 1
                    print(
                        "[dev] Backend health check timed out; starting remaining processes anyway.",
                        file=sys.stderr,
                        flush=True,
                    )

        exit_code = 0
        while not stop_requested:
            for name, proc in procs:
                rc = proc.poll()
                if rc is not None:
                    if rc != 0:
                        print(f"[dev] Process `{name}` exited with status {rc}; shutting down.", file=sys.stderr, flush=True)
                        exit_code = rc
                    else:
                        print(f"[dev] Process `{name}` exited cleanly; shutting down.", flush=True)
                    stop_requested = True
                    break
            if not stop_requested:
                time.sleep(0.2)
        return exit_code
    finally:
        _terminate_processes(procs)
        for t in threads:
            t.join(timeout=1.0)
        signal.signal(signal.SIGINT, prev_sigint)
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def _add_common_dashboard_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; 0.0.0.0 in lan profile)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    parser.add_argument("--public-url", default=None, help="Override PUBLIC_BASE_URL")
    parser.add_argument(
        "--target",
        choices=("local", "windows", "auto", "gcp", "tencent"),
        default=None,
        help="Override WORKER_DEFAULT_TARGET",
    )
    parser.add_argument("--worker-token", default=None, help="Override WORKER_TOKEN")
    parser.add_argument("--env-file", type=Path, default=None, help="Path to backend .env file (default: backend/.env)")
    parser.add_argument("--no-db", action="store_true", help="Skip starting local docker-compose PostgreSQL")
    parser.add_argument("--build-web", action="store_true", help="Rebuild frontend/dist before starting")
    parser.add_argument("--watch-web", action="store_true", help="Run `vite build --watch` alongside backend")
    parser.add_argument("--no-reload", action="store_true", help="Disable uvicorn --reload")


def _print_lan_worker_hint(public_url: str, worker_token: str) -> None:
    token_part = "" if worker_token == DEFAULT_WORKER_TOKEN else " --worker-token <WORKER_TOKEN>"
    print(
        "[dashboard] Connect a Windows/WSL PC worker on the same LAN with:\n"
        f"  uv run worker --option pc --backend-url {public_url} --allow-http{token_part}",
        flush=True,
    )


def main_dashboard(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dashboard",
        description="Start local PostgreSQL, frontend static bundle, and FastAPI backend.",
    )
    parser.add_argument(
        "--profile",
        "--option",
        "-p",
        dest="profile",
        choices=DASHBOARD_PROFILES,
        default="local",
        help="Dashboard preset: local (default), lan (bind 0.0.0.0 for PC/WSL worker), spot (local UI + cloud Spot).",
    )
    _add_common_dashboard_args(parser)
    args = parser.parse_args(argv)

    try:
        env_path = _resolve_env_file(args.env_file)
        dotenv = parse_dotenv_file(env_path) if env_path else {}
        backend_env, bind_host = build_dashboard_env(
            profile=args.profile,
            host=args.host,
            port=args.port,
            public_url=args.public_url,
            target=args.target,
            worker_token=args.worker_token,
            dotenv=dotenv,
        )
        if args.profile == "spot":
            missing = validate_spot_environment(backend_env)
            if missing:
                bullet_list = "\n  - ".join(missing)
                print(
                    "[dashboard] Spot profile requires the following settings in backend/.env or environment:\n"
                    f"  - {bullet_list}",
                    file=sys.stderr,
                    flush=True,
                )
                return 2
            if backend_env.get("OCI_AUTH_MODE", "").strip().lower() == "instance_principal":
                print(
                    "[dashboard] Note: OCI_AUTH_MODE=instance_principal only works on OCI VMs; "
                    "use OCI_AUTH_MODE=config_file (~/.oci/config) for local + Spot runs.",
                    file=sys.stderr,
                    flush=True,
                )

        if not args.no_db:
            ensure_local_postgres(backend_env["DATABASE_URL"])
        ensure_frontend_dist(force_build=args.build_web)

        uvicorn_cmd = build_uvicorn_command(
            bind_host=bind_host,
            port=args.port,
            reload=not args.no_reload,
            storage_mode=backend_env.get("STORAGE_MODE", "local").strip().lower(),
        )
        commands = [ManagedCommand(name="api", argv=uvicorn_cmd, cwd=REPO_ROOT, env=backend_env)]
        if args.watch_web:
            commands.append(build_watch_web_command(backend_env))

        print(
            f"[dashboard] profile={args.profile} url={backend_env['PUBLIC_BASE_URL']} "
            f"storage={backend_env['STORAGE_MODE']} target={backend_env['WORKER_DEFAULT_TARGET']}",
            flush=True,
        )
        if args.profile == "lan":
            _print_lan_worker_hint(backend_env["PUBLIC_BASE_URL"], backend_env["WORKER_TOKEN"])

        return run_managed_commands(commands)
    except Exception as exc:
        print(f"[dashboard] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


def main_worker(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="worker",
        description="Start local or remote polling worker (`worker.poll_agent`) with preset defaults.",
    )
    parser.add_argument(
        "--profile",
        "--option",
        "-p",
        dest="profile",
        choices=WORKER_PROFILES,
        default="auto",
        help="Host preset: auto (default), mac (MPS), pc (Windows/Linux CUDA), wsl (WSL2 CUDA).",
    )
    parser.add_argument("--backend-url", "--url", dest="backend_url", default=None, help="Backend base URL")
    parser.add_argument("--worker-token", "--token", dest="worker_token", default=None, help="Bearer WORKER_TOKEN")
    parser.add_argument("--worker-id", default=None, help="Worker identifier shown in dashboard")
    parser.add_argument("--device", default=None, help="Inference device override (e.g. mps, cuda:0)")
    parser.add_argument("--gpu-name", default=None, help="GPU label shown in dashboard")
    parser.add_argument("--models-dir", type=Path, default=None, help="Local models directory")
    parser.add_argument("--poll-interval", type=float, default=None, help="Polling interval in seconds (default: 5)")
    parser.add_argument("--http-timeout", type=float, default=None, help="HTTP timeout in seconds")
    parser.add_argument("--once", action="store_true", help="Poll once and exit")
    parser.add_argument("--allow-http", action="store_true", help="Allow non-loopback http:// backend URL (LAN)")
    parser.add_argument("--env-file", type=Path, default=None, help="Path to backend .env file (default: backend/.env)")
    args = parser.parse_args(argv)

    try:
        env_path = _resolve_env_file(args.env_file)
        dotenv = parse_dotenv_file(env_path) if env_path else {}
        poll_argv, resolved_profile = build_worker_argv(
            profile=args.profile,
            backend_url=args.backend_url,
            worker_token=args.worker_token,
            worker_id=args.worker_id,
            device=args.device,
            gpu_name=args.gpu_name,
            models_dir=args.models_dir,
            poll_interval=args.poll_interval,
            http_timeout=args.http_timeout,
            once=args.once,
            allow_http=args.allow_http,
            dotenv=dotenv,
        )
    except Exception as exc:
        print(f"[worker] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    url_idx = poll_argv.index("--backend-url") + 1
    backend_url = poll_argv[url_idx]
    parsed = urllib.parse.urlsplit(backend_url)
    if parsed.scheme == "http" and parsed.hostname not in LOOPBACK_HOSTS and not args.allow_http:
        print(
            f"[worker] Non-loopback HTTP URL ({redact_url(backend_url)}) requires --allow-http (for LAN testing) "
            "or an https:// URL.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    print(
        f"[worker] profile={resolved_profile} platform={platform.system()} "
        f"backend={redact_url(backend_url)}",
        flush=True,
    )
    return poll_agent_main(poll_argv)


def main_dev(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dev",
        description="Start local PostgreSQL, frontend static bundle, FastAPI backend, and local polling worker together.",
    )
    parser.add_argument(
        "--profile",
        "--option",
        "-p",
        dest="profile",
        choices=DEV_PROFILES,
        default="auto",
        help=(
            "Dev preset: auto (default: mac/wsl/pc), mac, pc, wsl, "
            "lan (bind 0.0.0.0 + local worker), spot (local dashboard + cloud Spot)."
        ),
    )
    _add_common_dashboard_args(parser)
    parser.add_argument("--device", default=None, help="Override worker inference device (e.g. mps, cuda:0)")
    parser.add_argument("--worker-id", default=None, help="Override worker ID")
    parser.add_argument("--gpu-name", default=None, help="Override worker GPU display name")
    parser.add_argument("--poll-interval", type=float, default=None, help="Worker poll interval in seconds (default: 5)")
    worker_toggle = parser.add_mutually_exclusive_group()
    worker_toggle.add_argument("--no-worker", action="store_true", help="Do not launch local polling worker")
    worker_toggle.add_argument(
        "--with-worker",
        action="store_true",
        help="Also launch local polling worker (useful with `--profile spot` for hybrid auto testing)",
    )
    args = parser.parse_args(argv)

    dashboard_profile = args.profile if args.profile in DASHBOARD_PROFILES else "local"
    worker_profile = args.profile if args.profile in WORKER_PROFILES else "auto"
    start_worker = not args.no_worker and (args.profile != "spot" or args.with_worker)

    try:
        env_path = _resolve_env_file(args.env_file)
        dotenv = parse_dotenv_file(env_path) if env_path else {}
        backend_env, bind_host = build_dashboard_env(
            profile=dashboard_profile,
            host=args.host,
            port=args.port,
            public_url=args.public_url,
            target=args.target,
            worker_token=args.worker_token,
            dotenv=dotenv,
        )
        if dashboard_profile == "spot":
            missing = validate_spot_environment(backend_env)
            if missing:
                bullet_list = "\n  - ".join(missing)
                print(
                    "[dev] Spot profile requires the following settings in backend/.env or environment:\n"
                    f"  - {bullet_list}",
                    file=sys.stderr,
                    flush=True,
                )
                return 2

        if not args.no_db:
            ensure_local_postgres(backend_env["DATABASE_URL"])
        ensure_frontend_dist(force_build=args.build_web)

        uvicorn_cmd = build_uvicorn_command(
            bind_host=bind_host,
            port=args.port,
            reload=not args.no_reload,
            storage_mode=backend_env.get("STORAGE_MODE", "local").strip().lower(),
        )
        commands: list[ManagedCommand] = [
            ManagedCommand(name="api", argv=uvicorn_cmd, cwd=REPO_ROOT, env=backend_env)
        ]

        local_health_url = f"http://127.0.0.1:{args.port}"
        if start_worker:
            worker_env = dict(os.environ)
            worker_env["PYTHONUNBUFFERED"] = "1"
            poll_argv, resolved_worker_profile = build_worker_argv(
                profile=worker_profile,
                backend_url=local_health_url,
                worker_token=backend_env["WORKER_TOKEN"],
                worker_id=args.worker_id,
                device=args.device,
                gpu_name=args.gpu_name,
                poll_interval=args.poll_interval,
                allow_http=False,
                dotenv=dotenv,
            )
            commands.append(
                ManagedCommand(
                    name="worker",
                    argv=(sys.executable, "-m", "worker.poll_agent", *poll_argv),
                    cwd=REPO_ROOT,
                    env=worker_env,
                )
            )
        else:
            resolved_worker_profile = "disabled"

        if args.watch_web:
            commands.append(build_watch_web_command(backend_env))

        print(
            f"[dev] dashboard={dashboard_profile} worker={resolved_worker_profile} "
            f"url={backend_env['PUBLIC_BASE_URL']} storage={backend_env['STORAGE_MODE']} "
            f"target={backend_env['WORKER_DEFAULT_TARGET']}",
            flush=True,
        )
        if dashboard_profile == "lan":
            _print_lan_worker_hint(backend_env["PUBLIC_BASE_URL"], backend_env["WORKER_TOKEN"])
        if dashboard_profile == "spot" and not start_worker:
            print(
                "[dev] Running local dashboard + cloud Spot (pass --with-worker to also run a local polling worker).",
                flush=True,
            )

        return run_managed_commands(
            commands,
            wait_after_first_url=local_health_url if start_worker else None,
        )
    except Exception as exc:
        print(f"[dev] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
