"""Drop non-US equity_indexes (no Alpaca bars).

Revision ID: 0002_drop_non_us_equity_indexes
Revises: 0001_baseline
Create Date: 2026-03-18
"""

from typing import Sequence, Union

from alembic import op

revision: str = "0002_drop_non_us_equity_indexes"
down_revision: Union[str, Sequence[str], None] = "0001_baseline"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# Kept: DOWJONES, NASDAQ100, SP100, SP500, SP600 (see INDEX_SOURCE_TO_CODE).
_NON_US_CODES = (
    "AEX",
    "BEL20",
    "CAC40",
    "CACMID60",
    "DAX",
    "EUROSTOXX50",
    "FTSE100",
    "IBEX35",
    "MDAX",
    "NIKKEI225",
    "OMXHEL25",
    "OMXSTO30",
    "SDAX",
    "SWISS20",
    "TECDAX",
)


def upgrade() -> None:
    """Remove non-US catalog rows; memberships cascade."""
    op.execute(
        "DELETE FROM equity_indexes WHERE code IN ("
        + ", ".join(f"'{c}'" for c in _NON_US_CODES)
        + ")"
    )


def downgrade() -> None:
    """Re-insert non-US catalog rows (memberships are not restored)."""
    rows = (
        ("AEX", "AEX"),
        ("BEL20", "BEL 20"),
        ("CAC40", "CAC_40"),
        ("CACMID60", "CAC Mid 60"),
        ("DAX", "DAX"),
        ("EUROSTOXX50", "EURO STOXX 50"),
        ("FTSE100", "FTSE 100"),
        ("IBEX35", "IBEX 35"),
        ("MDAX", "MDAX"),
        ("NIKKEI225", "NIKKEI 225"),
        ("OMXHEL25", "OMX Helsinki 25"),
        ("OMXSTO30", "OMX Stockholm 30"),
        ("SDAX", "SDAX"),
        ("SWISS20", "Switzerland 20"),
        ("TECDAX", "TecDAX"),
    )
    values = ", ".join(f"('{code}', '{name}')" for code, name in rows)
    op.execute(
        f"INSERT INTO equity_indexes (code, display_name) VALUES {values} "
        "ON CONFLICT (code) DO NOTHING"
    )
