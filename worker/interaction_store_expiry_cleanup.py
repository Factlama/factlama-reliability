"""ADR-024 Phase 2: an independent expiry-cleanup loop for
`interaction_snapshots` rows -- runs on its own schedule, bounding
retention regardless of any other process's state. Mirrors
`worker/expiry_cleanup.py`'s exact shape; simpler than it, since a
snapshot has no owning job/lease to reconcile the way an execution input
does.
"""

import asyncio
import contextlib

from storage.backend import StorageBackend
from worker.settings import WorkerSettings


async def run_interaction_store_expiry_loop(
    backend: StorageBackend,
    settings: WorkerSettings,
    stop_event: asyncio.Event,
) -> None:
    """Purges every `interaction_snapshots` row past its absolute
    `expires_at`. This loop never makes expired content *readable* --
    `read_interaction_snapshot`'s own tenant-scoped lookup is the real
    confidentiality backstop regardless of whether this sweep is currently
    healthy; a stalled sweep is a retention-bound/monitoring problem, not a
    confidentiality one."""
    while not stop_event.is_set():
        await backend.purge_expired_interaction_snapshots()
        await _sleep_or_stop(settings.interaction_store_sweep_interval_seconds, stop_event)


async def _sleep_or_stop(seconds: float, stop_event: asyncio.Event) -> None:
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(stop_event.wait(), timeout=seconds)
