"""Static warnings about algorithm source."""

from __future__ import annotations

import ast

_PRICE_LEVELS = {"open", "high", "low", "close", "vwap"}
_LEVEL_MESSAGE = (
    "adjusted price levels change when a later split or dividend happens, so comparing them across stocks uses "
    "future information. Compare returns or ratios, or use ctx.raw_close for the price on the day."
)


def price_level_warnings(source: str) -> list[str]:
    """Warnings, with line numbers, where ``cs.*`` ranks, or ``alpha`` returns, a bare adjusted price."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    def is_level(node: ast.AST | None) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr in _PRICE_LEVELS
            and isinstance(node.value, ast.Name)
            and node.value.id == "ctx"
        )

    def is_cs(func: ast.AST) -> bool:
        owner = func.value if isinstance(func, ast.Attribute) else None
        return (isinstance(owner, ast.Name) and owner.id == "cs") or (isinstance(owner, ast.Attribute) and owner.attr == "cs")

    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and is_cs(node.func):
            lines.update(a.lineno for a in node.args if is_level(a))
        elif isinstance(node, ast.Return) and node.value is not None and is_level(node.value):
            lines.add(node.value.lineno)
    return [f"line {n}: {_LEVEL_MESSAGE}" for n in sorted(lines)]
