"""Kill switch: sticky flag in Postgres plus broker-side cancel / flatten."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional

from shunya.enums import ControlState, KillLevel
from shunya.live.store import Control

if TYPE_CHECKING:
    from shunya.live.broker import Broker
    from shunya.live.store import PostgresLiveStore

_log = logging.getLogger(__name__)

def read_control(store: "PostgresLiveStore") -> Control:
    """Fail closed: any error reading the flag reports ``halted``."""
    try:
        return store.get_control()
    except Exception as exc:  # noqa: BLE001 — fail closed on any error
        _log.exception("kill-switch state unreadable; treating as halted")
        return Control(state=ControlState.HALTED, level=KillLevel.HALT, reason=f"control unreadable: {exc}")


def engage_kill(
    store: "PostgresLiveStore",
    broker: Optional["Broker"],
    *,
    level: KillLevel | str,
    reason: str,
    actor: str,
) -> Dict[str, Any]:
    """Set the flag **first**, then cancel orders (``cancel``) and close positions (``flatten``).

    Broker steps run even when the flag write fails (DB down): stopping orders matters more.
    """
    level = KillLevel(level)  # ValueError on an unknown level
    out: Dict[str, Any] = {"level": level, "flag_set": False}
    try:
        store.set_control(state=ControlState.HALTED, level=level, reason=reason, actor=actor)
        out["flag_set"] = True
    except Exception as exc:  # noqa: BLE001 — broker steps must still run
        out["flag_error"] = str(exc)
        _log.exception("kill switch flag write failed")
    try:
        if level in (KillLevel.CANCEL, KillLevel.FLATTEN) and broker is not None:
            out["orders_cancelled"] = broker.cancel_all()
        if level is KillLevel.FLATTEN and broker is not None:
            out["positions_closed"] = broker.close_all()
    except Exception as exc:  # noqa: BLE001 — flag is already set; report broker failure
        out["broker_error"] = str(exc)
        _log.exception("kill switch broker step failed")
    try:
        store.audit(actor, "kill", {"reason": reason, **out})
    except Exception:  # noqa: BLE001 — audit is best effort; the kill already happened
        _log.exception("kill switch audit write failed")
    return out


def resume(store: "PostgresLiveStore", *, reason: str, actor: str) -> None:
    """Re-arm trading (only explicit operator action clears a kill)."""
    store.set_control(state=ControlState.ARMED, level=None, reason=reason, actor=actor)
    store.audit(actor, "resume", {"reason": reason})
