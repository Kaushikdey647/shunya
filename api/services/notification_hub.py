"""Notification publish API kept as a no-op after realtime fan-out removal (#16).

Call sites (backtests, alphas, universes, settings, worker) still import
:func:`publish_notification` / schedule via :mod:`api.services.notify_background`.
Browser push was removed; UI toasts come from client-side HTTP sinks only.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

_log = logging.getLogger(__name__)

NotificationLevel = Literal["error", "warning", "info"]


async def publish_notification(
    *,
    level: NotificationLevel,
    message: str,
    code: str | None = None,
    title: str | None = None,
    context: dict[str, Any] | None = None,
) -> None:
    """No-op publish (server push removed). Logs at debug for diagnostics."""
    _log.debug(
        "notification suppressed (no push hub): level=%s code=%s title=%s message=%s",
        level,
        code,
        title,
        message[:120] if message else "",
    )
