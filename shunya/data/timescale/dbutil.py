"""Connection helpers for the psycopg data layer."""

from __future__ import annotations

import os


def get_database_url() -> str:
    """Read ``DATABASE_URL`` or ``SHUNYA_DATABASE_URL`` or raise ``ValueError``."""
    url = os.environ.get("DATABASE_URL") or os.environ.get("SHUNYA_DATABASE_URL")
    if not url:
        raise ValueError(
            "Set DATABASE_URL or SHUNYA_DATABASE_URL (e.g. postgresql://postgres:postgres@localhost:5432/shunya)"
        )
    return url

