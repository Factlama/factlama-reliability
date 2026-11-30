"""ADR-024 Phase 2: InteractionStore key-management acceptance evidence
against real PostgreSQL -- outage (no silent plaintext fallback), rotation
(old ciphertext stays decryptable, new writes use the new key), the
mandatory restore procedure (`enforce_retired_keys_are_absent`), and a
backup/restore simulation proving a restored row's content is not revived
when that procedure is actually followed -- and naming, not hiding, what
happens when it is not.

Mirrors `tests/conformance/test_execution_storage_key_management.py`'s own
shape, simplified for InteractionStore's own lifecycle: a plain tenant-
scoped store with no job-claim/lease/dispatch concept to reconcile.
"""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from core.interaction_storage import (
    InteractionStorageConfigurationError,
    InteractionStorageKeyring,
    enforce_retired_keys_are_absent,
    parse_restore_mode,
    parse_retired_key_ids,
)
from schemas.policy import CaptureMode
from storage.postgres.backend import PostgresStorageBackend
from storage.postgres.tables import interaction_snapshots
from tests.conformance.conftest import make_interaction_snapshot, make_tenant

KEY_V1 = b"\x11" * 32
KEY_V2 = b"\x22" * 32


class TestOutageHasNoSilentPlaintextFallback:
    async def test_no_keyring_configured_fails_loudly_not_plaintext(
        self, engine: AsyncEngine
    ) -> None:
        backend = PostgresStorageBackend(engine)  # no keyring at all
        tenant = make_tenant()
        with pytest.raises(InteractionStorageConfigurationError):
            await backend.write_interaction_snapshot(
                tenant,
                evaluation_id="eval-outage-1",
                claim_id="c1",
                project_id=tenant.project_id,
                application_id=tenant.application_id,
                snapshot=make_interaction_snapshot(),
                requested_capture_mode=CaptureMode.FULL,
            )
        async with engine.connect() as conn:
            rows = (await conn.execute(select(interaction_snapshots.c.claim_id))).all()
        assert rows == []

    async def test_keyring_with_no_active_key_fails_loudly_not_plaintext(
        self, engine: AsyncEngine
    ) -> None:
        keyring = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id=None)
        backend = PostgresStorageBackend(engine, interaction_storage_keyring=keyring)
        tenant = make_tenant()
        with pytest.raises(InteractionStorageConfigurationError):
            await backend.write_interaction_snapshot(
                tenant,
                evaluation_id="eval-outage-2",
                claim_id="c1",
                project_id=tenant.project_id,
                application_id=tenant.application_id,
                snapshot=make_interaction_snapshot(),
                requested_capture_mode=CaptureMode.FULL,
            )


class TestRotationPreservesOldCiphertextAccess:
    async def test_v1_encrypted_row_still_decrypts_after_v2_becomes_active(
        self, engine: AsyncEngine
    ) -> None:
        keyring_v1_active = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id="v1")
        backend_v1 = PostgresStorageBackend(engine, interaction_storage_keyring=keyring_v1_active)
        tenant = make_tenant()
        await backend_v1.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-rotate-1",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=make_interaction_snapshot(claim_text="encrypted under v1"),
            requested_capture_mode=CaptureMode.FULL,
        )
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    select(interaction_snapshots.c.key_id).where(
                        interaction_snapshots.c.evaluation_id == "eval-rotate-1"
                    )
                )
            ).one()
        assert row.key_id == "v1"

        # "Rotation": a new backend instance with v2 now active, but v1
        # still present -- rotation is not destruction.
        keyring_rotated = InteractionStorageKeyring(
            {"v1": KEY_V1, "v2": KEY_V2}, active_key_id="v2"
        )
        backend_rotated = PostgresStorageBackend(
            engine, interaction_storage_keyring=keyring_rotated
        )
        read_back = await backend_rotated.read_interaction_snapshot(
            tenant, evaluation_id="eval-rotate-1", claim_id="c1"
        )
        assert read_back is not None
        assert read_back.claim_text == "encrypted under v1"

    async def test_new_writes_after_rotation_use_the_new_active_key(
        self, engine: AsyncEngine
    ) -> None:
        keyring_rotated = InteractionStorageKeyring(
            {"v1": KEY_V1, "v2": KEY_V2}, active_key_id="v2"
        )
        backend = PostgresStorageBackend(engine, interaction_storage_keyring=keyring_rotated)
        tenant = make_tenant()
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-rotate-2",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=make_interaction_snapshot(),
            requested_capture_mode=CaptureMode.FULL,
        )
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    select(interaction_snapshots.c.key_id).where(
                        interaction_snapshots.c.evaluation_id == "eval-rotate-2"
                    )
                )
            ).one()
        assert row.key_id == "v2"


class TestMandatoryRestoreProcedure:
    """`enforce_retired_keys_are_absent` is pure configuration logic (no
    database involved) -- these three prove the gate itself, independent
    of any storage behavior."""

    def test_restore_mode_with_empty_manifest_refuses_to_start(self) -> None:
        keyring = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id="v1")
        with pytest.raises(InteractionStorageConfigurationError):
            enforce_retired_keys_are_absent(keyring, frozenset(), "RESTORE")

    def test_retired_key_still_present_refuses_to_start(self) -> None:
        keyring = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id="v1")
        with pytest.raises(InteractionStorageConfigurationError):
            enforce_retired_keys_are_absent(keyring, frozenset({"v1"}), "NORMAL")

    def test_normal_mode_with_nothing_declared_is_a_no_op(self) -> None:
        keyring = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id="v1")
        enforce_retired_keys_are_absent(keyring, frozenset(), "NORMAL")  # must not raise

    def test_parse_helpers_round_trip_env_values(self) -> None:
        assert parse_retired_key_ids("v1, v2 ,v3") == frozenset({"v1", "v2", "v3"})
        assert parse_retired_key_ids(None) == frozenset()
        assert parse_restore_mode(None) == "NORMAL"
        assert parse_restore_mode("restore") == "RESTORE"
        with pytest.raises(InteractionStorageConfigurationError):
            parse_restore_mode("not-a-real-mode")


class TestBackupRestoreCannotReviveContentWhenProcedureIsFollowed:
    async def test_retiring_the_key_before_restore_prevents_revival(
        self, engine: AsyncEngine
    ) -> None:
        keyring_v1 = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id="v1")
        backend = PostgresStorageBackend(engine, interaction_storage_keyring=keyring_v1)
        tenant = make_tenant()
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-restore-1",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=make_interaction_snapshot(claim_text="pre-deletion content"),
            requested_capture_mode=CaptureMode.FULL,
        )
        async with engine.connect() as conn:
            backed_up_row = (
                await conn.execute(
                    select(interaction_snapshots).where(
                        interaction_snapshots.c.evaluation_id == "eval-restore-1"
                    )
                )
            ).one()

        # The live row is deleted (e.g. normal retention/revocation delete,
        # or expiry sweep) -- simulating time passing in the live system.
        await backend.delete_interaction_snapshot(
            tenant, evaluation_id="eval-restore-1", claim_id="c1"
        )

        # "Restore from backup": reinsert the exact row as it was captured
        # above.
        async with engine.begin() as conn:
            await conn.execute(
                interaction_snapshots.insert().values(
                    tenant_id=backed_up_row.tenant_id,
                    evaluation_id=backed_up_row.evaluation_id,
                    claim_id=backed_up_row.claim_id,
                    project_id=backed_up_row.project_id,
                    application_id=backed_up_row.application_id,
                    key_id=backed_up_row.key_id,
                    payload_version=backed_up_row.payload_version,
                    capture_mode=backed_up_row.capture_mode,
                    snapshot_id=backed_up_row.snapshot_id,
                    capture_version=backed_up_row.capture_version,
                    captured_at=backed_up_row.captured_at,
                    content_hash=backed_up_row.content_hash,
                    nonce=backed_up_row.nonce,
                    ciphertext=backed_up_row.ciphertext,
                    created_at=backed_up_row.created_at,
                    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
                )
            )

        # The mandatory restore procedure: retire key_id "v1" (the only key
        # any row in this restored database could have been encrypted
        # under) before bringing a process back online against it. Pure
        # configuration -- no database state is touched by this step,
        # which is exactly why it survives the restore.
        enforce_retired_keys_are_absent(
            InteractionStorageKeyring({"v2": KEY_V2}, active_key_id="v2"),
            frozenset({"v1"}),
            "RESTORE",
        )  # must not raise -- v1 is genuinely absent from this keyring

        keyring_after_restore = InteractionStorageKeyring({"v2": KEY_V2}, active_key_id="v2")
        backend_after_restore = PostgresStorageBackend(
            engine, interaction_storage_keyring=keyring_after_restore
        )
        with pytest.raises(InteractionStorageConfigurationError):
            await backend_after_restore.read_interaction_snapshot(
                tenant, evaluation_id="eval-restore-1", claim_id="c1"
            )

    async def test_without_key_retirement_full_database_restore_revives_content(
        self, engine: AsyncEngine
    ) -> None:
        """Named limit, kept permanent: skipping the mandatory key-retirement
        step (restoring with the keyring left unchanged) is the one
        scenario this fix does not and cannot close from inside a single
        database -- same residual risk ADR-020 already names for its own
        equivalent, not hidden here either."""
        keyring = InteractionStorageKeyring({"v1": KEY_V1}, active_key_id="v1")
        backend = PostgresStorageBackend(engine, interaction_storage_keyring=keyring)
        tenant = make_tenant()
        await backend.write_interaction_snapshot(
            tenant,
            evaluation_id="eval-restore-2",
            claim_id="c1",
            project_id=tenant.project_id,
            application_id=tenant.application_id,
            snapshot=make_interaction_snapshot(claim_text="pre-deletion content"),
            requested_capture_mode=CaptureMode.FULL,
        )
        async with engine.connect() as conn:
            backed_up_row = (
                await conn.execute(
                    select(interaction_snapshots).where(
                        interaction_snapshots.c.evaluation_id == "eval-restore-2"
                    )
                )
            ).one()
        await backend.delete_interaction_snapshot(
            tenant, evaluation_id="eval-restore-2", claim_id="c1"
        )
        async with engine.begin() as conn:
            await conn.execute(
                interaction_snapshots.insert().values(
                    tenant_id=backed_up_row.tenant_id,
                    evaluation_id=backed_up_row.evaluation_id,
                    claim_id=backed_up_row.claim_id,
                    project_id=backed_up_row.project_id,
                    application_id=backed_up_row.application_id,
                    key_id=backed_up_row.key_id,
                    payload_version=backed_up_row.payload_version,
                    capture_mode=backed_up_row.capture_mode,
                    snapshot_id=backed_up_row.snapshot_id,
                    capture_version=backed_up_row.capture_version,
                    captured_at=backed_up_row.captured_at,
                    content_hash=backed_up_row.content_hash,
                    nonce=backed_up_row.nonce,
                    ciphertext=backed_up_row.ciphertext,
                    created_at=backed_up_row.created_at,
                    expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
                )
            )

        # Same unchanged keyring -- the mandatory procedure was skipped.
        revived = await backend.read_interaction_snapshot(
            tenant, evaluation_id="eval-restore-2", claim_id="c1"
        )
        assert revived is not None and revived.claim_text == "pre-deletion content", (
            "Named limit: without key retirement, a restore still revives deleted "
            "content -- this is why the retirement step is mandatory, not optional"
        )
