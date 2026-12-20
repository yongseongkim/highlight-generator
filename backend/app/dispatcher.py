"""Standalone cloud dispatcher and reconciler daemon/cron entry point.

Run this separately from the FastAPI web server (`ENABLE_IN_PROCESS_DISPATCHER=false` on the
web container, plus `ENABLED_TARGETS=windows,gcp`) when you want the web API to hold zero
GCP/Tencent credentials while this process periodically polls PostgreSQL for pending jobs.

Usage:
    PYTHONPATH=. uv run --directory backend python -m app.dispatcher --once
    PYTHONPATH=. uv run --directory backend python -m app.dispatcher --interval 15
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
from typing import Sequence

from app.config import Settings
from app.db.postgres import PostgresJobRepository
from app.db.repository import JobRepository
from app.publisher import build_publisher
from app.runner import (
    CloudControlLoop,
    CloudJobDispatcher,
    GcpBatchHttpClient,
    GcpJobReconciler,
    build_worker_router,
    finalize_job_result,
)
from app.storage import build_storage

logger = logging.getLogger(__name__)


def build_control_loop(
    settings: Settings,
    *,
    repo: JobRepository,
    storage=None,
    publisher=None,
    gcp_client=None,
    tencent_client=None,
) -> CloudControlLoop:
    """Assemble a standalone CloudControlLoop sharing only PostgreSQL and Storage."""
    storage_adapter = storage or build_storage(settings)
    result_publisher = publisher or build_publisher(settings)
    active_gcp_client = (
        gcp_client
        if gcp_client is not None
        else (
            GcpBatchHttpClient(settings)
            if (settings.gcp_project_id and settings.gcp_batch_image_uri and settings.gcp_worker_sa_email)
            else None
        )
    )
    router = build_worker_router(
        settings,
        repo,
        gcp_client=active_gcp_client,
        tencent_client=tencent_client,
    )
    has_cloud = any(t not in {"windows", "local"} for t in router.dispatchers)
    dispatcher = (
        CloudJobDispatcher(
            settings=settings,
            repo=repo,
            storage=storage_adapter,
            router=router,
        )
        if storage_adapter.mode != "local" and has_cloud
        else None
    )
    reconciler = (
        GcpJobReconciler(
            settings=settings,
            repo=repo,
            storage=storage_adapter,
            router=router,
            gcp_client=active_gcp_client,
            finalize_job_result=lambda job_id: finalize_job_result(
                job_id,
                repo=repo,
                storage=storage_adapter,
                publisher=result_publisher,
            ),
        )
        if active_gcp_client is not None and "gcp" in router.dispatchers
        else None
    )
    return CloudControlLoop(dispatcher=dispatcher, reconciler=reconciler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Periodic PostgreSQL -> Cloud Spot dispatcher & reconciler.")
    parser.add_argument("--once", action="store_true", help="Run a single reconcile+dispatch tick and exit.")
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Polling interval in seconds (defaults to GCP_POLL_INTERVAL_S).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.from_env()
    interval_s = max(1.0, args.interval if args.interval is not None else settings.gcp_poll_interval_s)

    repo = PostgresJobRepository(settings.database_url)
    repo.init_schema()
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        loop = build_control_loop(settings, repo=repo)
        if args.once:
            dispatched, reconciled = loop.run_once()
            logger.info("Tick complete: dispatched=%d reconciled=%d", dispatched, reconciled)
            return 0

        logger.info("Starting cloud dispatcher loop (interval=%.1fs)", interval_s)
        while not stop_event.is_set():
            dispatched, reconciled = loop.run_once()
            if dispatched or reconciled:
                logger.info("Tick complete: dispatched=%d reconciled=%d", dispatched, reconciled)
            stop_event.wait(interval_s)
        return 0
    finally:
        repo.close()


if __name__ == "__main__":
    raise SystemExit(main())
