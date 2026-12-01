"""ADR-024 Phase 3: jobs.interaction_store_capture_grant

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-22

Mirrors `storage/postgres/tables.py` exactly; keep the two in lockstep by
hand (no autogenerate was run against a live database for this revision).

Persists the submitting tenant's trusted `interaction_store_capture_grant`
on the `jobs` row itself -- `claim_due_job` reconstructs `ClaimedJob.tenant`
from this row's bare columns only, with no other way to carry the real,
operator-configured grant forward to the async worker/commit path, and
`write_interaction_snapshot` deliberately re-checks that real grant on
every call rather than trusting a request's own self-asserted mode.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "jobs",
        sa.Column(
            "interaction_store_capture_grant",
            sa.String(32),
            nullable=False,
            server_default="METADATA_ONLY",
        ),
    )


def downgrade() -> None:
    op.drop_column("jobs", "interaction_store_capture_grant")
