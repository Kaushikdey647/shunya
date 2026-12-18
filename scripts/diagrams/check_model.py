"""Validate curated YAML symbols and edge endpoints against the codebase."""

from __future__ import annotations

import importlib
from typing import Any


def _resolve(symbol: str) -> Any:
    mod_name, _, attr = symbol.rpartition(".")
    if not mod_name:
        raise ImportError(f"invalid symbol {symbol!r}")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)


def check_page(raw: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    node_ids = {n["id"] for n in raw.get("nodes") or []}
    for n in raw.get("nodes") or []:
        sym = n.get("symbol")
        if not sym:
            continue
        try:
            _resolve(sym)
        except Exception as exc:  # noqa: BLE001 — surface resolve failures to the CLI
            errors.append(f"{raw.get('id')}: node {n['id']}: cannot resolve {sym}: {exc}")
    for e in raw.get("edges") or []:
        for end in ("source", "target"):
            if e.get(end) not in node_ids:
                errors.append(f"{raw.get('id')}: edge {end}={e.get(end)!r} unknown")
    return errors
