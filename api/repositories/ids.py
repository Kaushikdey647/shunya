"""Id parsing and error classification shared by the repositories (path ids arrive as strings)."""
from __future__ import annotations

from typing import Optional
from uuid import UUID

from sqlalchemy.exc import IntegrityError

_UNIQUE_VIOLATION = "23505"


def is_unique_violation(exc: IntegrityError) -> bool:
    """Whether ``exc`` is a Postgres unique-constraint violation (SQLSTATE 23505)."""
    return getattr(exc.orig, "sqlstate", None) == _UNIQUE_VIOLATION


def parse_uuid(value: object) -> Optional[UUID]:
    """``UUID`` for a valid id string (or UUID), else ``None``."""
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value).strip())
    except ValueError:
        return None
