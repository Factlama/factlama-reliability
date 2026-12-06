"""ADR-026's local evaluation grants and dispatch receipts.

Revision ID: 0009
Revises: 0008
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "jobs", sa.Column("judge_budget_principal", JSONB(none_as_null=True), nullable=True)
    )
    op.create_table(
        "judge_evaluation_grants",
        sa.Column("evaluation_id", sa.String(128), primary_key=True),
        sa.Column("grant_json", JSONB, nullable=False),
    )
    op.create_table(
        "judge_evaluation_routes",
        sa.Column("evaluation_id", sa.String(128), primary_key=True),
        sa.Column("routing_json", JSONB, nullable=False),
    )
    op.create_table(
        "judge_configuration_suspensions",
        sa.Column("tenant_id", sa.String(128), primary_key=True),
        sa.Column("application_id", sa.String(128), primary_key=True),
        sa.Column("profile_id", sa.String(128), primary_key=True),
        sa.Column("configuration_version", sa.String(128), primary_key=True),
        sa.Column("attempt_id", sa.String(128), nullable=False),
    )
    op.create_table(
        "judge_dispatch_attempts",
        sa.Column("attempt_id", sa.String(128), primary_key=True),
        sa.Column("evaluation_id", sa.String(128), nullable=False),
        sa.Column("permit_id", sa.String(128), unique=True),
        sa.Column("state", sa.String(32), nullable=False),
        sa.Column("attempt_json", JSONB, nullable=False),
    )
    op.create_index(
        "ix_judge_dispatch_attempts_evaluation", "judge_dispatch_attempts", ["evaluation_id"]
    )
    op.create_index(
        "ix_judge_dispatch_attempts_state_attempt",
        "judge_dispatch_attempts",
        ["state", "attempt_id"],
    )


def downgrade() -> None:
    op.drop_table("judge_dispatch_attempts")
    op.drop_table("judge_configuration_suspensions")
    op.drop_table("judge_evaluation_routes")
    op.drop_table("judge_evaluation_grants")
    op.drop_column("jobs", "judge_budget_principal")
