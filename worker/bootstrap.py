"""Composition root for the worker process (ADR-019 SS3), mirroring
`api/bootstrap.py`: the one module in `worker/` allowed to import
`storage.postgres` directly. Constructs one `PostgresStorageBackend` and
one `Verifier` per process, validates the database is reachable before
polling for work, and stops both the job and outbox-delivery loops on
SIGTERM/SIGINT.

A6 of the 2026-10-14 ADR-020 review: this process does NOT run the
execution-input expiry-cleanup sweep -- that is
`worker/expiry_cleanup_bootstrap.py`'s own, separately deployed process,
precisely so stopping every instance of *this* process does not also stop
cleanup. A deployment running only this module has no execution-input
retention guarantee; see that module's docstring.
"""

import asyncio
import contextlib
import logging
import signal
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from sqlalchemy.ext.asyncio import AsyncEngine

from core.execution_storage import enforce_retired_keys_are_absent
from core.interaction_storage import (
    enforce_retired_keys_are_absent as enforce_interaction_store_retired_keys_are_absent,
)
from core.logging_config import configure_logging
from core.selective_verification import SelectiveVerifier
from core.verifier import Verifier
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.engine import check_ready, close_engine, create_storage_engine
from storage.postgres.registry import PostgresRevocationRegistry
from worker.outbox_delivery import DeliverFn, run_outbox_delivery_loop, unconfigured_deliver
from worker.outbox_http_delivery import build_http_deliver
from worker.runner import run_poll_loop
from worker.settings import WorkerSettings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _outbox_deliver(settings: WorkerSettings) -> AsyncIterator[DeliverFn]:
    """G6 handoff: a real HTTP `deliver` when Observability's ingress is
    configured, else `unconfigured_deliver`, which leaves every event
    unacked rather than silently dropping it -- a P1 found by the
    2026-10-22 independent review (`review-evidence/g6-2026-10-22/REVIEW.md`):
    the previous `log_only_deliver` fallback acknowledged events without
    sending them, so configuring the ingress later could never recover
    them."""
    if settings.observability_ingress_url is None:
        logger.warning(
            "FACTLAMA_OBSERVABILITY_INGRESS_URL is not set; outbox events will accumulate "
            "unacked until it is configured"
        )
        yield unconfigured_deliver
        return
    async with httpx.AsyncClient(
        base_url=settings.observability_ingress_url,
        timeout=settings.observability_ingress_timeout_seconds,
    ) as client:
        yield build_http_deliver(client, settings)


def _install_shutdown_handlers(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        # NotImplementedError: signal handlers aren't supported on Windows'
        # default event loop -- this worker is a POSIX/container target,
        # but failing to install a signal handler should not itself crash
        # startup on a platform where it just isn't available.
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)


async def run(
    *, selective_factory: Callable[[AsyncEngine], SelectiveVerifier] | None = None
) -> None:
    configure_logging()
    settings = WorkerSettings()
    # ADR-020 section 5's mandatory restore procedure: refuse to start
    # (never mind claim a job) against a restored database before any
    # key_id named in FACTLAMA_EXECUTION_STORAGE_RETIRED_KEY_IDS is
    # actually gone from the configured keyring. Checked before the
    # database is even touched, since this is pure configuration.
    enforce_retired_keys_are_absent(
        settings.execution_storage_keyring,
        settings.retired_execution_storage_key_ids,
        settings.execution_storage_restore_mode,
    )
    # ADR-024: a second, independent restore-safety gate for
    # InteractionStore's own keyring -- in addition to, never instead of,
    # the ADR-020 call above.
    enforce_interaction_store_retired_keys_are_absent(
        settings.interaction_storage_keyring,
        settings.retired_interaction_store_key_ids,
        settings.interaction_store_restore_mode,
    )
    engine = create_storage_engine(settings.database_url)
    # ADR-019 SS3: fail startup explicitly rather than polling against a
    # database that was never reachable in the first place.
    await check_ready(engine)
    backend = PostgresStorageBackend(
        engine,
        execution_storage_keyring=settings.execution_storage_keyring,
        interaction_storage_keyring=settings.interaction_storage_keyring,
        default_interaction_store_ttl_seconds=settings.interaction_store_ttl_seconds,
    )
    registry = PostgresRevocationRegistry(engine)
    verifier = Verifier()
    stop_event = asyncio.Event()
    _install_shutdown_handlers(stop_event)

    logger.info("worker %s starting", settings.worker_id)
    try:
        selective = selective_factory(engine) if selective_factory is not None else None
        async with _outbox_deliver(settings) as deliver:
            await asyncio.gather(
                run_poll_loop(
                    backend, verifier, settings, stop_event, registry, selective=selective
                )
                if selective is not None
                else run_poll_loop(backend, verifier, settings, stop_event, registry),
                run_outbox_delivery_loop(backend, settings, stop_event, deliver=deliver),
            )
    finally:
        await close_engine(engine)
        logger.info("worker %s stopped", settings.worker_id)
