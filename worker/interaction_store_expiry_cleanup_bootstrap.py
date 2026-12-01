"""Composition root for a standalone interaction-snapshot expiry-cleanup
service, mirroring `worker/expiry_cleanup_bootstrap.py` exactly -- its own
process, independent of every dispatch worker's and every execution-input
cleanup service's lifecycle. `python -m worker.interaction_store_expiry_cleanup_bootstrap`
alongside `python -m worker` and `python -m worker.expiry_cleanup_bootstrap`
as a third, separately deployed/scaled/restarted process or container.
Deploying only the other two no longer provides any InteractionSnapshot
retention guarantee; it must be run alongside at least one instance of
this module. `read_interaction_snapshot`'s own read-time behavior remains
the real confidentiality backstop regardless of whether this sweep is
currently healthy.
"""

import asyncio
import contextlib
import logging
import signal

from core.interaction_storage import enforce_retired_keys_are_absent
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.engine import check_ready, close_engine, create_storage_engine
from worker.interaction_store_expiry_cleanup import run_interaction_store_expiry_loop
from worker.settings import WorkerSettings

logger = logging.getLogger(__name__)


def _install_shutdown_handlers(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        # NotImplementedError: signal handlers aren't supported on Windows'
        # default event loop -- this service is a POSIX/container target,
        # but failing to install a signal handler should not itself crash
        # startup on a platform where it just isn't available.
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)


async def run() -> None:
    settings = WorkerSettings()
    # ADR-024's own mandatory restore procedure: this process also touches
    # a possibly-restored database (it deletes rows), so it is gated the
    # same way the API and dispatch worker are.
    enforce_retired_keys_are_absent(
        settings.interaction_storage_keyring,
        settings.retired_interaction_store_key_ids,
        settings.interaction_store_restore_mode,
    )
    engine = create_storage_engine(settings.database_url)
    # ADR-019 SS3: fail startup explicitly rather than sweeping against a
    # database that was never reachable in the first place.
    await check_ready(engine)
    backend = PostgresStorageBackend(
        engine, interaction_storage_keyring=settings.interaction_storage_keyring
    )

    stop_event = asyncio.Event()
    _install_shutdown_handlers(stop_event)

    logger.info("interaction-store expiry-cleanup service %s starting", settings.worker_id)
    try:
        await run_interaction_store_expiry_loop(backend, settings, stop_event)
    finally:
        await close_engine(engine)
        logger.info("interaction-store expiry-cleanup service %s stopped", settings.worker_id)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())


if __name__ == "__main__":
    main()
