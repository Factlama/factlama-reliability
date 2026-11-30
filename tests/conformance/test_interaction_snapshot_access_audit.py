"""ADR-024 Phase 4: the authorized content-read API's own storage
primitive, `PostgresStorageBackend.read_interaction_snapshot_with_audit`,
against real PostgreSQL -- scope authorization, the atomic read+audit
transaction, and the append-only `interaction_snapshot_access_audit` table.
Mirrors `tests/conformance/test_interaction_storage.py`'s own fixtures and
discipline (real Postgres via testcontainers, not mocks).
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from schemas.policy import CaptureMode
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.tables import interaction_snapshot_access_audit
from tests.conformance.conftest import make_interaction_snapshot, make_tenant


async def _write(
    backend: PostgresStorageBackend, tenant, evaluation_id: str, claim_id: str
) -> None:
    await backend.write_interaction_snapshot(
        tenant,
        evaluation_id=evaluation_id,
        claim_id=claim_id,
        project_id=tenant.project_id,
        application_id=tenant.application_id,
        snapshot=make_interaction_snapshot(),
        requested_capture_mode=CaptureMode.FULL,
    )


async def test_granted_read_returns_content_and_inserts_one_audit_row(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_read_grant=True)
    await _write(backend, tenant, "eval-audit-1", "c1")

    result = await backend.read_interaction_snapshot_with_audit(
        tenant,
        evaluation_id="eval-audit-1",
        claim_id="c1",
        credential_fingerprint="fp-1",
        request_id="req-1",
    )
    assert result is not None
    snapshot, project_id, application_id = result
    assert snapshot.claim_text == "PRIVATE_SENTINEL_CLAIM_TEXT"
    assert project_id == tenant.project_id
    assert application_id == tenant.application_id

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(interaction_snapshot_access_audit).where(
                    interaction_snapshot_access_audit.c.tenant_id == tenant.tenant_id,
                    interaction_snapshot_access_audit.c.evaluation_id == "eval-audit-1",
                    interaction_snapshot_access_audit.c.claim_id == "c1",
                )
            )
        ).all()
    assert len(rows) == 1
    row = rows[0]
    assert row.outcome == "CONTENT_RELEASED"
    assert row.snapshot_id == snapshot.snapshot_id
    assert row.credential_fingerprint == "fp-1"
    assert row.request_id == "req-1"
    assert row.project_id == tenant.project_id
    assert row.application_id == tenant.application_id


async def test_cross_project_read_returns_none_and_inserts_no_audit_row(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    owner = make_tenant(
        tenant_id="tenant-shared", project_id="proj-owner", interaction_store_read_grant=True
    )
    other = make_tenant(
        tenant_id="tenant-shared", project_id="proj-other", interaction_store_read_grant=True
    )
    await _write(backend, owner, "eval-audit-2", "c1")

    result = await backend.read_interaction_snapshot_with_audit(
        other,
        evaluation_id="eval-audit-2",
        claim_id="c1",
        credential_fingerprint="fp-2",
        request_id="req-2",
    )
    assert result is None

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(interaction_snapshot_access_audit).where(
                    interaction_snapshot_access_audit.c.evaluation_id == "eval-audit-2",
                )
            )
        ).all()
    assert rows == []


async def test_nonexistent_identity_returns_none_and_inserts_no_audit_row(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    tenant = make_tenant(interaction_store_read_grant=True)

    result = await backend.read_interaction_snapshot_with_audit(
        tenant,
        evaluation_id="eval-does-not-exist",
        claim_id="c1",
        credential_fingerprint="fp-3",
        request_id="req-3",
    )
    assert result is None

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(interaction_snapshot_access_audit).where(
                    interaction_snapshot_access_audit.c.evaluation_id == "eval-does-not-exist",
                )
            )
        ).all()
    assert rows == []


async def test_two_reads_insert_two_independent_audit_rows(
    backend: PostgresStorageBackend, engine: AsyncEngine
) -> None:
    """Auditing is append-only -- repeated legitimate access accumulates
    records rather than upserting a single one."""
    tenant = make_tenant(interaction_store_read_grant=True)
    await _write(backend, tenant, "eval-audit-4", "c1")

    await backend.read_interaction_snapshot_with_audit(
        tenant,
        evaluation_id="eval-audit-4",
        claim_id="c1",
        credential_fingerprint="fp-4",
        request_id="req-4a",
    )
    await backend.read_interaction_snapshot_with_audit(
        tenant,
        evaluation_id="eval-audit-4",
        claim_id="c1",
        credential_fingerprint="fp-4",
        request_id="req-4b",
    )

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(interaction_snapshot_access_audit).where(
                    interaction_snapshot_access_audit.c.evaluation_id == "eval-audit-4",
                )
            )
        ).all()
    assert len(rows) == 2
    assert {row.request_id for row in rows} == {"req-4a", "req-4b"}
