"""Remember the last ingested session, and keep dated symbol classifications.

Revision ID: 0008_ingest_marker
Revises: 0007_algorithm_files
Create Date: 2027-01-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_ingest_marker"
down_revision: str | Sequence[str] | None = "0007_algorithm_files"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add both; today's classifications become the baseline from the start of the SIP history."""
    op.add_column("live_heartbeat", sa.Column("last_ingested_session", sa.Date(), nullable=True))
    op.create_table(
        "symbol_classifications",
        sa.Column("symbol_id", sa.BigInteger(), nullable=False),
        sa.Column("valid_from", sa.Date(), nullable=False),
        sa.Column("name", sa.Text(), nullable=True),
        sa.Column("sic", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["symbol_id"], ["symbols.id"], name=op.f("fk_symbol_classifications_symbol_id"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("symbol_id", "valid_from", name=op.f("pk_symbol_classifications")),
    )
    op.execute(
        "INSERT INTO symbol_classifications (symbol_id, valid_from, name, sic) "
        "SELECT s.id, DATE '2016-01-01', s.name, c.sic FROM symbols s LEFT JOIN sec_companies c ON c.cik = s.cik"
    )


def downgrade() -> None:
    """Drop both."""
    op.drop_table("symbol_classifications")
    op.drop_column("live_heartbeat", "last_ingested_session")
