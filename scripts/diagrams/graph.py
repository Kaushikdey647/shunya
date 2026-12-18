"""Shared diagram graph types."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlacedNode:
    id: str
    kind: str
    title: str
    stereotype: str | None
    members: list[str]
    palette: str
    x: float
    y: float
    w: float
    h: float
    symbol: str | None = None


@dataclass
class PlacedEdge:
    source: str
    target: str
    kind: str
    label: str | None = None
    points: list[tuple[float, float]] = field(default_factory=list)
    exit_x: float = 0.5
    exit_y: float = 0.5
    entry_x: float = 0.5
    entry_y: float = 0.5


@dataclass
class PageLayout:
    id: str
    name: str
    nodes: list[PlacedNode]
    edges: list[PlacedEdge]
    width: float
    height: float
