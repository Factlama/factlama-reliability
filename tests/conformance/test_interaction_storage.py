"""ADR-024 Phase 2: InteractionStore (`interaction_snapshots`) against real
PostgreSQL -- capture-mode gating, governed writes, round-trip decryption,
tamper detection, idempotency/conflict, tenant scoping, deletion and the
expiry sweep. Mirrors `tests/conformance/test_execution_storage.py`'s own
shape and discipline (real Postgres via testcontainers, not mocks).
"""

import asyncio
from contextlib import asynccontextmanager
from copy import copy
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from schemas.claims import ClaimVerdict
from schemas.interaction_snapshot import (
    AttemptSnapshot,
    ContentAvailability,
    EvidenceSnapshotItem,
    SnapshotEvidence,
)
from schemas.policy import CaptureMode
from storage.errors import (
    InteractionCaptureNotAuthorized,
    InteractionSnapshotConflict,
    InteractionSnapshotCorrupted,
)
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.tables import interaction_snapshots
from tests.conformance.conftest import make_interaction_snapshot, make_tenant


async def test_full_mode_round_trips_real_content(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-1",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    read_back = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-1", claim_id="c1"
    )
    assert read_back is not None
    assert read_back.claim_text == "PRIVATE_SENTINEL_CLAIM_TEXT"
    assert read_back.final_verdict == ClaimVerdict.SUPPORTED


async def test_full_mode_write_stores_no_plaintext_in_raw_row(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-2",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                select(interaction_snapshots.c.ciphertext).where(
                    interaction_snapshots.c.tenant_id == tenant.tenant_id,
                    interaction_snapshots.c.evaluation_id == "eval-2",
                    interaction_snapshots.c.claim_id == "c1",
                )
            )
        ).one()
    assert b"PRIVATE_SENTINEL_CLAIM_TEXT" not in row.ciphertext


async def test_redacted_mode_stores_no_real_content(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.REDACTED)
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-3",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.REDACTED,
    )
    read_back = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-3", claim_id="c1"
    )
    assert read_back is not None
    assert read_back.claim_text is None
    assert read_back.claim_text_status.value == "REDACTED"
    # Metadata tier survives redaction -- ADR-022's own allowance.
    assert read_back.final_verdict == ClaimVerdict.SUPPORTED


async def test_none_and_metadata_only_are_rejected_before_any_insert(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    for mode in (CaptureMode.NONE, CaptureMode.METADATA_ONLY):
        tenant = make_tenant(interaction_store_capture_grant=mode)
        with pytest.raises(InteractionCaptureNotAuthorized):
            await backend.write_interaction_snapshot(
                tenant,
                evaluation_id=f"eval-rejected-{mode.value}",
                claim_id="c1",
                project_id=tenant.project_id,
                application_id=tenant.application_id,
                snapshot=make_interaction_snapshot(),
                requested_capture_mode=CaptureMode.FULL,
            )
    async with engine.connect() as conn:
        rows = (await conn.execute(select(interaction_snapshots.c.claim_id))).all()
    assert rows == []


async def test_requesting_full_without_a_tenant_grant_is_rejected(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """Mirrors `test_requesting_durable_encrypted_without_a_tenant_grant_is_rejected`:
    the request asks for FULL, but the tenant itself is only granted
    METADATA_ONLY -- the effective mode must be the intersection, never
    the request's ask alone."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.METADATA_ONLY)
    with pytest.raises(InteractionCaptureNotAuthorized):
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-4",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=make_interaction_snapshot(),
            requested_capture_mode=CaptureMode.FULL,
        )


async def test_identical_rewrite_is_a_no_op(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    snapshot = make_interaction_snapshot()
    for _ in range(2):
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-5",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=snapshot,
            requested_capture_mode=CaptureMode.FULL,
        )
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(interaction_snapshots.c.claim_id).where(
                    interaction_snapshots.c.evaluation_id == "eval-5"
                )
            )
        ).all()
    assert len(rows) == 1


async def test_tampered_ciphertext_fails_authenticated_decryption(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-7",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    async with engine.begin() as conn:
        await conn.execute(
            update(interaction_snapshots)
            .where(
                interaction_snapshots.c.tenant_id == tenant.tenant_id,
                interaction_snapshots.c.evaluation_id == "eval-7",
                interaction_snapshots.c.claim_id == "c1",
            )
            .values(ciphertext=b"not-the-real-ciphertext-at-all-tampered")
        )
    with pytest.raises(InteractionSnapshotCorrupted):
        await backend.read_interaction_snapshot(tenant, evaluation_id="eval-7", claim_id="c1")


async def test_cross_tenant_read_returns_none(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    owner = make_tenant(tenant_id="tenant-owner", interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        owner,
        evaluation_id="eval-8",
        claim_id="c1",
        project_id=owner.project_id,
        application_id=owner.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    attacker = make_tenant(tenant_id="tenant-attacker")
    result = await backend.read_interaction_snapshot(
        attacker, evaluation_id="eval-8", claim_id="c1"
    )
    assert result is None


async def test_delete_removes_the_row(backend: PostgresStorageBackend, engine: AsyncEngine) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-9",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    deleted = await backend.delete_interaction_snapshot(
        tenant, evaluation_id="eval-9", claim_id="c1"
    )
    assert deleted is True
    assert (
        await backend.read_interaction_snapshot(tenant, evaluation_id="eval-9", claim_id="c1")
        is None
    )
    # A second delete of the same (already-gone) identity is not an error.
    assert (
        await backend.delete_interaction_snapshot(tenant, evaluation_id="eval-9", claim_id="c1")
        is False
    )


async def test_purge_removes_only_expired_rows(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-10",
        claim_id="c-expired",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-10",
        claim_id="c-fresh",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    async with engine.begin() as conn:
        await conn.execute(
            update(interaction_snapshots)
            .where(
                interaction_snapshots.c.tenant_id == tenant.tenant_id,
                interaction_snapshots.c.claim_id == "c-expired",
            )
            .values(expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    purged = await backend.purge_expired_interaction_snapshots()
    assert purged == 1
    assert (
        await backend.read_interaction_snapshot(
            tenant, evaluation_id="eval-10", claim_id="c-expired"
        )
        is None
    )
    assert (
        await backend.read_interaction_snapshot(tenant, evaluation_id="eval-10", claim_id="c-fresh")
        is not None
    )


async def test_expired_content_is_not_readable_before_the_purge_sweep_runs(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 1: reads never checked expires_at --
    expired content stayed decryptable/readable until the independent
    cleanup sweep physically deleted the row. Expiry must be enforced at
    read time, before decryption is even attempted (CONTRACTS.md: "EXPIRED
    are read-time semantics only... never an attestation of physical
    deletion")."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-expired-read",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    async with engine.begin() as conn:
        await conn.execute(
            update(interaction_snapshots)
            .where(
                interaction_snapshots.c.tenant_id == tenant.tenant_id,
                interaction_snapshots.c.evaluation_id == "eval-expired-read",
            )
            .values(expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        )
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-expired-read", claim_id="c1"
    )
    assert result is None


async def test_delete_is_rejected_for_a_credential_scoped_to_a_different_project_or_application(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 2 (delete half): `delete_interaction_snapshot`
    only filtered by tenant_id, so a credential scoped to a *different*
    project/application within the *same* tenant could delete a snapshot
    outside its own authorized scope."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-scoped-delete",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )
    narrower = make_tenant(project_id="other-project", application_id="other-app")
    deleted = await backend.delete_interaction_snapshot(
        narrower, evaluation_id="eval-scoped-delete", claim_id="c1"
    )
    assert deleted is False
    assert (
        await backend.read_interaction_snapshot(
            tenant, evaluation_id="eval-scoped-delete", claim_id="c1"
        )
        is not None
    ), "the snapshot must survive an unauthorized delete attempt"


async def test_write_is_rejected_for_a_credential_scoped_to_a_different_project_or_application(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 2 (write half): writes never checked
    that the supplied project_id/application_id fall within what the
    calling tenant is actually authorized for."""
    narrower = make_tenant(
        project_id="only-this-project",
        application_id="only-this-app",
        interaction_store_capture_grant=CaptureMode.FULL,
    )
    with pytest.raises(InteractionCaptureNotAuthorized):
        await backend.write_interaction_snapshot(
            narrower,
            evaluation_id="eval-scoped-write",
            claim_id="c1",
            project_id="a-different-project",
            application_id="a-different-app",
            snapshot=make_interaction_snapshot(),
            requested_capture_mode=CaptureMode.FULL,
        )
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(interaction_snapshots.c.claim_id).where(
                    interaction_snapshots.c.evaluation_id == "eval-scoped-write"
                )
            )
        ).all()
    assert rows == []


async def test_reused_evaluation_and_claim_ids_across_tenants_each_read_their_own_row(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 4: the read query selected by
    evaluation_id/claim_id without a tenant_id predicate in SQL, then
    filtered by tenant in Python after `.first()` already picked an
    arbitrary row -- with two tenants legitimately reusing the same
    evaluation_id/claim_id pair, one of them could fail to read its own,
    genuinely-existing snapshot."""
    tenant_a = make_tenant(
        tenant_id="tenant-a-reuse", interaction_store_capture_grant=CaptureMode.FULL
    )
    tenant_b = make_tenant(
        tenant_id="tenant-b-reuse", interaction_store_capture_grant=CaptureMode.FULL
    )
    await backend.write_interaction_snapshot(
        tenant_a,
        evaluation_id="eval-reused",
        claim_id="c1",
        project_id=tenant_a.project_id,
        application_id=tenant_a.application_id,
        snapshot=make_interaction_snapshot(claim_text="tenant a's own content"),
        requested_capture_mode=CaptureMode.FULL,
    )
    await backend.write_interaction_snapshot(
        tenant_b,
        evaluation_id="eval-reused",
        claim_id="c1",
        project_id=tenant_b.project_id,
        application_id=tenant_b.application_id,
        snapshot=make_interaction_snapshot(claim_text="tenant b's own content"),
        requested_capture_mode=CaptureMode.FULL,
    )
    result_a = await backend.read_interaction_snapshot(
        tenant_a, evaluation_id="eval-reused", claim_id="c1"
    )
    result_b = await backend.read_interaction_snapshot(
        tenant_b, evaluation_id="eval-reused", claim_id="c1"
    )
    assert result_a is not None and result_a.claim_text == "tenant a's own content"
    assert result_b is not None and result_b.claim_text == "tenant b's own content"


async def test_pending_capture_completes_without_raising_a_conflict(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 5: CONTRACTS.md's completion-update
    carve-out (a field legitimately moving from PENDING_CAPTURE to a
    resolved state across two writes) was not actually implemented --
    every write with different content for an existing identity raised
    InteractionSnapshotConflict, including this legitimate case."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    full = make_interaction_snapshot()
    pending = full.model_copy(
        update={"claim_text_status": ContentAvailability.PENDING_CAPTURE, "claim_text": None}
    )
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-pending-completion",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=pending,
        requested_capture_mode=CaptureMode.FULL,
    )
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-pending-completion",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=full,
        requested_capture_mode=CaptureMode.FULL,
    )
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-pending-completion", claim_id="c1"
    )
    assert result is not None
    assert result.claim_text == full.claim_text


async def test_a_resolved_field_rejects_a_later_conflicting_write(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """The conflict half of finding 5's fix: a field that was already
    PRESENT (not pending) must still reject a later write asserting
    different content for it -- the completion carve-out must not become
    a silent "last write wins" for genuinely conflicting data."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-resolved-conflict",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(claim_text="first, already resolved"),
        requested_capture_mode=CaptureMode.FULL,
    )
    with pytest.raises(InteractionSnapshotConflict):
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-resolved-conflict",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=make_interaction_snapshot(claim_text="different, conflicting"),
            requested_capture_mode=CaptureMode.FULL,
        )


async def test_deleted_identity_cannot_be_revived_by_a_later_identical_write(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 3: physical deletion alone did not
    stop a later, delayed/replayed capture write from resurrecting the
    exact same content under the same identity. A durable tombstone must
    permanently reject any later write for a deleted identity -- silently,
    the same existence-privacy treatment every other tenant-scoped
    operation here gives a revoked/missing identity."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.FULL)
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-deleted-retry",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    assert await backend.delete_interaction_snapshot(
        tenant, evaluation_id="eval-deleted-retry", claim_id="c1"
    )
    await backend.write_interaction_snapshot(  # must not raise -- silent no-op
        tenant,
        evaluation_id="eval-deleted-retry",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-deleted-retry", claim_id="c1"
    )
    assert result is None


async def test_capture_provenance_is_persisted_and_reconstructed_on_read(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 review finding 6: neither the content model nor the
    table stored snapshot_id/capture_version, and created_at (row insertion
    time) stood in for a real, supplied captured_at -- so later API wiring
    could not reconstruct the original capture policy/version. All three
    must round-trip through a real write/read cycle."""
    tenant = make_tenant(interaction_store_capture_grant=CaptureMode.REDACTED)
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-provenance",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.REDACTED,
    )
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-provenance", claim_id="c1"
    )
    assert result is not None
    assert result.snapshot_id == snapshot.snapshot_id
    assert result.captured_at == snapshot.captured_at
    # capture_version/capture_mode are authoritatively stamped by
    # core.interaction_governance, not trusted from the caller's own
    # snapshot object -- REDACTED here, regardless of what `snapshot`
    # itself claimed (its own default is FULL).
    assert result.capture_mode == CaptureMode.REDACTED
    assert result.capture_version  # non-empty; exact value is internal
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                select(
                    interaction_snapshots.c.snapshot_id,
                    interaction_snapshots.c.capture_version,
                    interaction_snapshots.c.captured_at,
                ).where(interaction_snapshots.c.evaluation_id == "eval-provenance")
            )
        ).one()
    assert row.snapshot_id == snapshot.snapshot_id
    assert row.capture_version == result.capture_version
    assert row.captured_at == snapshot.captured_at


class _PausedEngine:
    """ADR-024 Phase 2 followup review (test_followup.py): a thin wrapper
    around a real `AsyncEngine` that pauses the FIRST statement whose SQL
    text matches `predicate`, right after that statement has actually
    executed against real PostgreSQL but before control returns to the
    caller -- letting a test drive a second, independent transaction
    through the unpaused `backend`/`engine` fixtures while the first is
    stalled mid-transaction. This is how the four races below are
    reproduced for real, not simulated with mocks."""

    def __init__(self, engine: AsyncEngine, predicate: Any) -> None:
        self.engine = engine
        self.predicate = predicate
        self.reached = asyncio.Event()
        self.resume = asyncio.Event()

    @asynccontextmanager
    async def begin(self) -> Any:
        async with self.engine.begin() as conn:
            owner = self

            class _Connection:
                async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
                    result = await conn.execute(statement, *args, **kwargs)
                    if owner.predicate(str(statement)) and not owner.reached.is_set():
                        owner.reached.set()
                        await asyncio.wait_for(owner.resume.wait(), 10)
                    return result

            yield _Connection()


async def test_expiry_purge_retry_cannot_revive(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 followup review finding 2: `purge_expired_interaction_snapshots`
    deleted expired rows without writing a tombstone -- a retry of the
    exact same write after purge recreated the snapshot with a fresh
    retention window, defeating the whole point of the TTL. A tombstone
    written atomically with the purge must permanently block that retry,
    the same as explicit deletion already does."""
    tenant = make_tenant()
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-purge-retry",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    async with engine.begin() as conn:
        await conn.execute(
            update(interaction_snapshots).values(
                expires_at=datetime.now(timezone.utc) - timedelta(seconds=1)
            )
        )
    await backend.purge_expired_interaction_snapshots()
    await backend.write_interaction_snapshot(  # must not raise -- silent no-op
        tenant,
        evaluation_id="eval-purge-retry",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-purge-retry", claim_id="c1"
    )
    assert result is None


async def test_delete_racing_writer_cannot_revive(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 followup review finding 1: a writer's tombstone
    check and its own later insert are not, by themselves, serialized
    against a concurrent `delete_interaction_snapshot` committing its
    tombstone in the gap between the two -- a plain check-then-act under
    READ COMMITTED lets the writer insert readable content for an identity
    that was deleted (and tombstoned) while the writer's own check had
    already run. SERIALIZABLE isolation with retry (both methods) must
    make PostgreSQL itself detect this write-skew and force the writer to
    retry, re-observe the now-present tombstone, and no-op."""
    tenant = make_tenant()
    snapshot = make_interaction_snapshot()
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-delete-race",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=snapshot,
        requested_capture_mode=CaptureMode.FULL,
    )
    gate = _PausedEngine(
        engine, lambda sql: sql.startswith("SELECT") and "interaction_snapshot_tombstones" in sql
    )
    writer = copy(backend)
    writer._engine = gate  # type: ignore[attr-defined]
    task = asyncio.create_task(
        writer.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-delete-race",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=snapshot,
            requested_capture_mode=CaptureMode.FULL,
        )
    )
    try:
        await asyncio.wait_for(gate.reached.wait(), 10)
        assert await backend.delete_interaction_snapshot(
            tenant, evaluation_id="eval-delete-race", claim_id="c1"
        )
    finally:
        gate.resume.set()
    await asyncio.wait_for(task, 10)
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-delete-race", claim_id="c1"
    )
    assert result is None


async def test_parallel_completions_do_not_lose_content(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """ADR-024 Phase 2 followup review finding 3: two writers independently
    completing *different* pending fields of the same snapshot must not
    race their own read-merge-write sequences -- a stale read by the
    later writer must not silently overwrite the earlier writer's
    already-committed completion back to PENDING_CAPTURE. SERIALIZABLE
    with retry forces the later writer to re-read the fresh row (carrying
    the first writer's completion) before merging its own.

    This also exercises the fix to `_merge_field`'s own completion rule
    (uncovered while reproducing this race): a retried write's incoming
    payload can still carry a stale PENDING_CAPTURE for a field it never
    touched -- that must preserve whatever the field already resolved to,
    not be treated as a conflicting assertion."""
    tenant = make_tenant()
    full = make_interaction_snapshot()
    pending = full.model_copy(
        update={
            "claim_text_status": ContentAvailability.PENDING_CAPTURE,
            "claim_text": None,
            "caller_citations_status": ContentAvailability.PENDING_CAPTURE,
            "caller_citations": None,
        }
    )
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-parallel-completions",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=pending,
        requested_capture_mode=CaptureMode.FULL,
    )
    completes_claim_text = pending.model_copy(
        update={"claim_text_status": ContentAvailability.PRESENT, "claim_text": "completed claim"}
    )
    completes_caller_citations = pending.model_copy(
        update={"caller_citations_status": ContentAvailability.PRESENT, "caller_citations": []}
    )
    gate = _PausedEngine(
        engine, lambda sql: sql.startswith("SELECT") and "interaction_snapshots.content_hash" in sql
    )
    writer = copy(backend)
    writer._engine = gate  # type: ignore[attr-defined]
    task = asyncio.create_task(
        writer.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-parallel-completions",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=completes_claim_text,
            requested_capture_mode=CaptureMode.FULL,
        )
    )
    try:
        await asyncio.wait_for(gate.reached.wait(), 10)
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-parallel-completions",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=completes_caller_citations,
            requested_capture_mode=CaptureMode.FULL,
        )
    finally:
        gate.resume.set()
    await asyncio.wait_for(task, 10)
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-parallel-completions", claim_id="c1"
    )
    assert result is not None
    assert result.claim_text == "completed claim"
    assert result.caller_citations_status == ContentAvailability.PRESENT


async def test_pending_evidence_item_can_complete(backend: PostgresStorageBackend) -> None:
    """ADR-024 Phase 2 followup review finding 4: `evidence_sent`'s own
    items each carry an independent availability status -- a list already
    PRESENT overall, containing one individually PENDING_CAPTURE item, must
    allow that one item to complete without the whole list being rejected
    as a conflict over the surrounding (unchanged) PRESENT status."""
    tenant = make_tenant()
    base = make_interaction_snapshot()
    pending_attempt = AttemptSnapshot(
        attempt_id="a1",
        verdict=ClaimVerdict.SUPPORTED,
        evidence_sent_status=ContentAvailability.PRESENT,
        evidence_sent=[
            EvidenceSnapshotItem(evidence_id="doc-1", status=ContentAvailability.PENDING_CAPTURE)
        ],
        evidence_cited_status=ContentAvailability.PRESENT,
        evidence_cited_ids=["doc-1"],
    )
    pending = base.model_copy(update={"attempts": [pending_attempt]})
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-pending-item",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=pending,
        requested_capture_mode=CaptureMode.FULL,
    )
    completed_attempt = pending_attempt.model_copy(
        update={
            "evidence_sent": [
                EvidenceSnapshotItem(
                    evidence_id="doc-1",
                    status=ContentAvailability.PRESENT,
                    evidence=SnapshotEvidence(evidence_id="doc-1", content="actual evidence"),
                )
            ]
        }
    )
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id="eval-pending-item",
        claim_id="c1",
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=base.model_copy(update={"attempts": [completed_attempt]}),
        requested_capture_mode=CaptureMode.FULL,
    )
    result = await backend.read_interaction_snapshot(
        tenant, evaluation_id="eval-pending-item", claim_id="c1"
    )
    assert result is not None
    assert result.attempts[0].evidence_sent[0].status == ContentAvailability.PRESENT


async def test_cross_project_writer_cannot_complete_another_projects_snapshot(
    backend: PostgresStorageBackend,
) -> None:
    """ADR-024 Phase 2 followup review round 3 (scope finding): the initial
    `tenant.authorizes(project_id, application_id)` check in
    `write_interaction_snapshot` only validates the *supplied* scope against
    this credential's grant -- a tenant-wide credential (unset project_id/
    application_id on `TenantContext`) authorizes any project, so it would
    pass that check regardless of which project an *existing* row for the
    same `tenant_id`/`evaluation_id`/`claim_id` actually belongs to. Without
    checking the stored row's own scope before merging, a writer correctly
    authorized for project "other" could complete or overwrite a pending
    snapshot that was actually captured under project "owner", since both
    tenants here share the same `tenant_id` and reused evaluation/claim IDs.
    The fix requires the supplied scope to equal the existing row's stored
    scope before any decrypt or merge; a mismatch is rejected (as
    `InteractionCaptureNotAuthorized`) without revealing or changing the
    other project's content."""
    owner = make_tenant(project_id="project-owner", application_id="app-owner")
    other = make_tenant(project_id="project-other", application_id="app-other")
    pending = make_interaction_snapshot().model_copy(
        update={"claim_text_status": ContentAvailability.PENDING_CAPTURE, "claim_text": None}
    )
    await backend.write_interaction_snapshot(
        owner,
        evaluation_id="shared-eval",
        claim_id="shared-claim",
        project_id=owner.project_id,
        application_id=owner.application_id,
        snapshot=pending,
        requested_capture_mode=CaptureMode.FULL,
    )
    incoming = pending.model_copy(
        update={
            "claim_text_status": ContentAvailability.PRESENT,
            "claim_text": "CONTENT_FROM_OTHER_PROJECT",
        }
    )
    with pytest.raises((InteractionCaptureNotAuthorized, InteractionSnapshotConflict)):
        await backend.write_interaction_snapshot(
            other,
            evaluation_id="shared-eval",
            claim_id="shared-claim",
            project_id=other.project_id,
            application_id=other.application_id,
            snapshot=incoming,
            requested_capture_mode=CaptureMode.FULL,
        )
    result = await backend.read_interaction_snapshot(
        owner, evaluation_id="shared-eval", claim_id="shared-claim"
    )
    assert result is not None
    assert result.claim_text_status == ContentAvailability.PENDING_CAPTURE
