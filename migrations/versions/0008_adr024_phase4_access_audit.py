"""ADR-024 Phase 4: interaction_snapshot_access_audit

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-22

Mirrors `storage/postgres/tables.py` exactly; keep the two in lockstep by
hand (no autogenerate was run against a live database for this revision).

A durable, append-only record of every successful InteractionStore content
release, inserted in the same transaction as the read+decrypt that produced
it (`PostgresStorageBackend.read_interaction_snapshot_with_audit`). No
update/delete path is ever exposed through the application; retention is
indefinite in this phase (a stated, provisional policy -- no automated
purge sweep exists yet).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "interaction_snapshot_access_audit",
        sa.Column("audit_id", sa.String(64), primary_key=True),
        sa.Column("tenant_id", sa.String(128), nullable=False),
        sa.Column("project_id", sa.String(128), nullable=True),
        sa.Column("application_id", sa.String(128), nullable=True),
        sa.Column("evaluation_id", sa.String(128), nullable=False),
        sa.Column("claim_id", sa.String(128), nullable=False),
        sa.Column("snapshot_id", sa.String(128), nullable=False),
        sa.Column("credential_fingerprint", sa.String(64), nullable=False),
        sa.Column("request_id", sa.String(128), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
        sa.Column("accessed_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_interaction_snapshot_access_audit_tenant",
        "interaction_snapshot_access_audit",
        ["tenant_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_interaction_snapshot_access_audit_tenant",
        table_name="interaction_snapshot_access_audit",
    )
    op.drop_table("interaction_snapshot_access_audit")
