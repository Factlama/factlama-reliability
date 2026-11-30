"""ADR-024 Phase 2: interaction_snapshots, interaction_snapshot_tombstones

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-22

Mirrors `storage/postgres/tables.py` exactly; keep the two in lockstep by
hand (no autogenerate was run against a live database for this revision).
Revised same-day after independent review found snapshot_id/capture_version/
captured_at missing (finding 6) and a tombstone mechanism required (finding
3) -- edited in place rather than layered as a new revision, since nothing
has been deployed against this revision yet.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "interaction_snapshots",
        sa.Column("tenant_id", sa.String(128), primary_key=True),
        sa.Column("evaluation_id", sa.String(128), primary_key=True),
        sa.Column("claim_id", sa.String(128), primary_key=True),
        sa.Column("project_id", sa.String(128), nullable=False),
        sa.Column("application_id", sa.String(128), nullable=False),
        sa.Column("key_id", sa.String(64), nullable=False),
        sa.Column("payload_version", sa.Integer, nullable=False),
        sa.Column("capture_mode", sa.String(32), nullable=False),
        sa.Column("snapshot_id", sa.String(128), nullable=False),
        sa.Column("capture_version", sa.String(128), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("nonce", sa.LargeBinary, nullable=False),
        sa.Column("ciphertext", sa.LargeBinary, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_interaction_snapshots_expiry", "interaction_snapshots", ["expires_at"])

    op.create_table(
        "interaction_snapshot_tombstones",
        sa.Column("tenant_id", sa.String(128), primary_key=True),
        sa.Column("evaluation_id", sa.String(128), primary_key=True),
        sa.Column("claim_id", sa.String(128), primary_key=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("interaction_snapshot_tombstones")
    op.drop_index("ix_interaction_snapshots_expiry", table_name="interaction_snapshots")
    op.drop_table("interaction_snapshots")
