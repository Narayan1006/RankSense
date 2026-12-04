"""Milestone 5a: cached index metadata, async job timestamps, feature breakdown, and job feedback."""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_milestone_5a"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("candidate_pools") as batch:
        batch.add_column(sa.Column("content_hash", sa.String(length=64), nullable=True))
        batch.add_column(sa.Column("index_version", sa.String(length=32), nullable=True))

    with op.batch_alter_table("ranking_jobs") as batch:
        batch.add_column(sa.Column("top_n", sa.Integer(), nullable=False, server_default="100"))
        batch.add_column(sa.Column("started_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True))
        batch.drop_column("completed_at")

    with op.batch_alter_table("ranking_results") as batch:
        batch.add_column(
            sa.Column("feature_breakdown_json", sa.JSON(), nullable=False, server_default="{}")
        )

    op.drop_table("candidate_feedback")
    op.create_table(
        "candidate_feedback",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=False),
        sa.Column("jd_id", sa.Integer(), nullable=False),
        sa.Column("candidate_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["ranking_jobs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["jd_id"], ["job_descriptions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("job_id", "user_id", "candidate_id", name="uq_feedback_job_user_cand"),
    )
    op.create_index("ix_candidate_feedback_job_id", "candidate_feedback", ["job_id"])
    op.create_index("ix_candidate_feedback_jd_id", "candidate_feedback", ["jd_id"])
    op.create_index("ix_candidate_feedback_user_id", "candidate_feedback", ["user_id"])
    op.create_index("ix_candidate_feedback_candidate_id", "candidate_feedback", ["candidate_id"])


def downgrade() -> None:
    op.drop_table("candidate_feedback")
    op.create_table(
        "candidate_feedback",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("jd_id", sa.Integer(), nullable=False),
        sa.Column("candidate_id", sa.String(length=128), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column("relevance", sa.Integer(), nullable=True),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["jd_id"], ["job_descriptions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("jd_id", "candidate_id", "user_id", name="uq_feedback_jd_cand_user"),
    )
    with op.batch_alter_table("ranking_results") as batch:
        batch.drop_column("feature_breakdown_json")
    with op.batch_alter_table("ranking_jobs") as batch:
        batch.add_column(sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
        batch.drop_column("finished_at")
        batch.drop_column("started_at")
        batch.drop_column("top_n")
    with op.batch_alter_table("candidate_pools") as batch:
        batch.drop_column("index_version")
        batch.drop_column("content_hash")
