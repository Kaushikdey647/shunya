"""Control / audit / heartbeat aggregate for the live store."""

from __future__ import annotations

from datetime import date
from typing import Any, cast
from collections.abc import Mapping

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from shunya.db.models import LiveAudit, LiveControl, LiveHeartbeat
from shunya.enums import ControlState, KillLevel

from .base import LiveStoreBase
from .types import AuditRow, Control, Heartbeat


class ControlStoreMixin(LiveStoreBase):
    """Kill switch, audit log and tick heartbeat."""

    def get_control(self) -> Control:
        """Read the kill-switch row."""
        C = LiveControl
        r = self._first(select(C.state, C.level, C.reason, C.actor, C.updated_at).where(C.id == 1))
        if r is None:
            return Control(state=ControlState.HALTED, reason="live_control row missing")
        return Control(**r)

    def set_control(self, *, state: ControlState, level: KillLevel | None, reason: str | None, actor: str) -> None:
        """Upsert the kill-switch row."""
        stmt = insert(LiveControl).values(id=1, state=state, level=level, reason=reason, actor=actor, updated_at=func.now())
        self._execute(
            stmt.on_conflict_do_update(
                index_elements=[LiveControl.id],
                set_={c: stmt.excluded[c] for c in ("state", "level", "reason", "actor")} | {"updated_at": func.now()},
            )
        )

    def audit(self, actor: str, action: str, detail: Mapping[str, Any] | None = None) -> None:
        """Append an audit row."""
        self._execute(insert(LiveAudit).values(actor=actor, action=action, detail=dict(detail or {})))

    def list_audit(self, limit: int = 50) -> list[AuditRow]:
        """Most recent audit rows first."""
        A = LiveAudit
        rows = self._execute(select(A.ts, A.actor, A.action, A.detail).order_by(A.id.desc()).limit(limit))
        return cast(list[AuditRow], [dict(r) for r in rows])

    def write_heartbeat(self, result: str) -> None:
        """Record the latest tick time and outcome."""
        self._execute(
            update(LiveHeartbeat).where(LiveHeartbeat.id == 1).values(last_tick_at=func.now(), last_result=result)
        )

    def get_ingested_session(self) -> date | None:
        """Latest session whose bars the scheduler ingested completely."""
        H = LiveHeartbeat
        row = self._first(select(H.last_ingested_session).where(H.id == 1))
        return row["last_ingested_session"] if row else None

    def set_ingested_session(self, day: date) -> None:
        """Record that the bars and corporate actions of ``day`` are stored."""
        self._execute(update(LiveHeartbeat).where(LiveHeartbeat.id == 1).values(last_ingested_session=day))

    def get_heartbeat(self) -> Heartbeat:
        """Latest tick time and outcome."""
        H = LiveHeartbeat
        return cast(Heartbeat, dict(self._first(select(H.last_tick_at, H.last_result).where(H.id == 1)) or {}))
