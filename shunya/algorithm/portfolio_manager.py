"""Sleeve netting helpers for a live book that runs several strategies.

Each sleeve sizes its own USD targets; the book trades their sum and splits fills back.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def allocate_proportional_by_request(
    filled_usd: float,
    requests_by_strategy: Mapping[str, float],
) -> dict[str, float]:
    """
    Split a signed fill across sub-strategies in proportion to their signed requests.

    ``sum(output.values()) == filled_usd`` when ``sum(requests) != 0``.
    """
    if not requests_by_strategy:
        return {}
    s = float(sum(requests_by_strategy.values()))
    if abs(s) < 1e-18:
        n = len(requests_by_strategy)
        return {k: float(filled_usd) / n for k in requests_by_strategy}
    return {k: float(filled_usd * float(v) / s) for k, v in requests_by_strategy.items()}


def sum_target_maps(maps: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Elementwise sum of USD target maps (e.g. strategies each sized to a slice of capital)."""
    out: dict[str, float] = {}
    for m in maps:
        for sym, v in m.items():
            k = str(sym)
            out[k] = out.get(k, 0.0) + float(v)
    return out
