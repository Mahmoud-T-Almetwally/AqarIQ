"""agent core: chat_reports table, chat_messages.blocks

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-01

The Phase-3 agent layer's persistence (Project-Description §4, §5):

* ``chat_messages.blocks`` — the assistant turn's envelope blocks
  (text / properties / chart / survey / report), stored as the versioned
  JSON the SSE stream already emits, so a session reload replays the
  exact artifacts without re-running tools;
* ``chat_reports`` — generated market reports, persisted so downloads
  are quota-checked fetches by id, never regenerations (a report spends
  the deep-synthesis flagship budget; §4 Layer 4). ``user_key`` is the
  hashed caller identity (core/security.py), never raw PII.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID

revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "chat_messages",
        sa.Column(
            "blocks",
            JSONB(),
            nullable=True,
            comment=(
                "Assistant turn's envelope blocks (§5): "
                "text/properties/chart/survey/report"
            ),
        ),
    )
    op.add_column(
        "chat_sessions",
        sa.Column(
            "user_key",
            sa.String(length=64),
            server_default=sa.text("''"),
            nullable=False,
            comment="Hashed caller identity (core/security.py); '' = pre-0006 row",
        ),
    )
    op.create_index(
        "ix_chat_sessions_user_key",
        "chat_sessions",
        ["user_key"],
    )
    op.create_table(
        "chat_reports",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column(
            "session_id",
            PG_UUID(as_uuid=True),
            nullable=False,
        ),
        sa.Column(
            "user_key",
            sa.String(length=64),
            nullable=False,
            comment="Hashed caller identity (core/security.py)",
        ),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "context",
            JSONB(),
            nullable=True,
            comment="Stats/filters lineage the report was generated from",
        ),
        sa.Column(
            "version",
            sa.SmallInteger(),
            server_default=sa.text("1"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
            comment="Optional retention bound; NULL = keep while session exists",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["chat_sessions.id"],
            name="fk_chat_reports_session_id_chat_sessions",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_chat_reports"),
    )
    op.create_index(
        "ix_chat_reports_session_id",
        "chat_reports",
        ["session_id"],
    )
    op.create_index(
        "ix_chat_reports_user_created",
        "chat_reports",
        ["user_key", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_chat_reports_user_created", table_name="chat_reports")
    op.drop_index("ix_chat_reports_session_id", table_name="chat_reports")
    op.drop_table("chat_reports")
    op.drop_index("ix_chat_sessions_user_key", table_name="chat_sessions")
    op.drop_column("chat_sessions", "user_key")
    op.drop_column("chat_messages", "blocks")
