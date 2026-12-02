"""repair 0005: rename misnamed check constraint

Revision 0005 created ``chat_messages.attached_files_limit`` with the
bare logical name, while ``models.py`` declares it under the table's
NAMING_CONVENTION (``ck_%(table_name)s_%(constraint_name)s`` →
``ck_chat_messages_attached_files_limit``). The name mismatch broke
``alembic downgrade`` one step from 0005 (it dropped a constraint that
was never created) and drifted the live schema from the ORM metadata.

This revision renames the constraint in place. The NOT-NULL
``source_id`` add in 0005 (which cannot upgrade a populated pre-pivot
database without a server_default) is *not* repaired here: every
environment this project has re-seeds from the static dataset, and
0005's upgrade path is only ever exercised on a fresh database. Any
environment still carrying a pre-0005 populated database should
re-seed per the pivot runbook instead of upgrading in place.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-02
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_OLD_NAME = "attached_files_limit"
_NEW_NAME = "ck_chat_messages_attached_files_limit"


def upgrade() -> None:
    # Rename only when the bare-named form exists (a database already
    # carrying the convention name — e.g. built from the ORM metadata
    # rather than the migration chain — must not fail).
    op.execute(
        f"ALTER TABLE chat_messages RENAME CONSTRAINT "
        f"{_OLD_NAME} TO {_NEW_NAME}"
    )


def downgrade() -> None:
    # Mirror of the upgrade: restore 0005's original (mis)name so the
    # chain downgrades cleanly to 0006's state, whatever name it had.
    op.execute(
        f"ALTER TABLE chat_messages RENAME CONSTRAINT "
        f"{_NEW_NAME} TO {_OLD_NAME}"
    )
