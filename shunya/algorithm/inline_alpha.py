"""Load algorithm files: trusted Python modules that define ``alpha(ctx)`` and their own settings."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

# Only trusted inputs (see README).
_MAX_SOURCE_BYTES = 512 * 1024


@dataclass(frozen=True)
class AlgorithmModule:
    """What an algorithm file defines: ``alpha``, the ``CONFIG`` and ``BACKTEST`` dicts, and its docstring."""

    alpha: Callable[[Any], Any]
    config: dict[str, Any]
    backtest: dict[str, Any] | None
    doc: str | None


def load_algorithm(source: str) -> AlgorithmModule:
    """Execute ``source`` and return what it defines. Raises ``ValueError`` with a readable reason."""
    if not source or not str(source).strip():
        raise ValueError("source_code is empty")
    code = str(source)
    if len(code.encode("utf-8")) > _MAX_SOURCE_BYTES:
        raise ValueError(f"source_code exceeds max size ({_MAX_SOURCE_BYTES} bytes)")

    ns: dict[str, Any] = {"jnp": jnp, "__name__": "shunya_algorithm", "__builtins__": __builtins__}
    try:
        exec(compile(code, "<alpha_source>", "exec"), ns, ns)  # noqa: S102 — trusted input; see module docstring
    except SyntaxError as exc:
        raise ValueError(f"source_code syntax error: {exc}") from exc
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        raise ValueError(f"source_code could not be executed: {type(exc).__name__}: {exc}") from exc

    alpha_fn = ns.get("alpha")
    if alpha_fn is None:
        raise ValueError("source_code must define a top-level function named alpha")
    if not callable(alpha_fn):
        raise ValueError("alpha must be callable")
    config, backtest = ns.get("CONFIG", {}), ns.get("BACKTEST")
    for name, value in (("CONFIG", config), ("BACKTEST", backtest)):
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f"{name} must be a dict")
    doc = ns.get("__doc__")
    return AlgorithmModule(
        alpha=alpha_fn,
        config=dict(config or {}),
        backtest=None if backtest is None else dict(backtest),
        doc=doc.strip() if isinstance(doc, str) else None,
    )


def resolve_alpha_from_source(source: str) -> Callable[[Any], Any]:
    """``alpha(ctx)`` defined by a Python source string."""
    return load_algorithm(source).alpha
