"""Shared visual kit for draw.io + SVG emitters."""

from __future__ import annotations

from collections.abc import Mapping

# UML swimlane fill/stroke by domain palette.
PALETTES: Mapping[str, Mapping[str, str]] = {
    "algorithm": {"fill": "#dae8fc", "stroke": "#6c8ebf"},
    "data": {"fill": "#d5e8d4", "stroke": "#82b366"},
    "live": {"fill": "#fff2cc", "stroke": "#d6b656"},
    "api": {"fill": "#dae8fc", "stroke": "#6c8ebf"},
    "external": {"fill": "#f8cecc", "stroke": "#b85450"},
    "enum": {"fill": "#e1d5e7", "stroke": "#9673a6"},
    "interface": {"fill": "#f5f5f5", "stroke": "#666666"},
}

ROW_H = 26
HEADER_H = 30
CHAR_W = 7.2
PAD_X = 16
MIN_W = 140
MAX_W = 420
H_GAP = 100  # channel between columns for trunks / orthos
H_GAP_TIGHT = 28  # spacing inside an above-band row
V_GAP = 48
BAND_GAP = 56  # vertical gap between above / main / below bands
MARGIN = 48
TITLE_BAND = 40  # room for page title in SVG
GRID = 10


def colors_for(kind: str, palette: str) -> tuple[str, str]:
    if kind == "enum":
        p = PALETTES["enum"]
    elif kind == "interface":
        p = PALETTES["interface"]
    else:
        p = PALETTES.get(palette, PALETTES["algorithm"])
    return p["fill"], p["stroke"]


def measure(title: str, members: list[str], stereotype: str | None = None) -> tuple[int, int]:
    labels = [title, *(members or [])]
    if stereotype:
        labels.append(f"«{stereotype}»")
    width = int(max(MIN_W, min(MAX_W, max(len(s) for s in labels) * CHAR_W + PAD_X)))
    height = HEADER_H + ROW_H * max(1, len(members or []))
    if not members:
        height = HEADER_H + ROW_H
    return width, height
