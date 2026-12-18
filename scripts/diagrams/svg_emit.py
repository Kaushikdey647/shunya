"""Emit a self-contained SVG for one laid-out page."""

from __future__ import annotations

from xml.sax.saxutils import escape

from layout import PageLayout, PlacedNode
from styles import HEADER_H, ROW_H, colors_for


def _anchor(node: PlacedNode, other: PlacedNode) -> tuple[float, float]:
    """Side midpoints: prefer east/west when horizontally separated."""
    cx, cy = node.x + node.w / 2, node.y + node.h / 2
    ocx = other.x + other.w / 2
    if ocx >= cx:
        return node.x + node.w, cy
    return node.x, cy


def _ortho_path(
    x1: float, y1: float, x2: float, y2: float
) -> str:
    mx = (x1 + x2) / 2
    return f"M {x1:.1f},{y1:.1f} L {mx:.1f},{y1:.1f} L {mx:.1f},{y2:.1f} L {x2:.1f},{y2:.1f}"


def _marker_id(kind: str) -> str:
    return {
        "compose": "m-diamond",
        "inherit": "m-hollow",
        "dep": "m-open",
        "assoc": "m-open",
    }.get(kind, "m-open")


def emit_svg(page: PageLayout) -> str:
    by_id = {n.id: n for n in page.nodes}
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(page.width)}" '
        f'height="{int(page.height)}" viewBox="0 0 {int(page.width)} {int(page.height)}">',
        "<defs>",
        '<marker id="m-open" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto">'
        '<path d="M0,0 L9,3 L0,6" fill="none" stroke="#555" stroke-width="1.2"/></marker>',
        '<marker id="m-hollow" markerWidth="12" markerHeight="10" refX="11" refY="5" orient="auto">'
        '<path d="M0,0 L11,5 L0,10 Z" fill="#fff" stroke="#555" stroke-width="1.2"/></marker>',
        '<marker id="m-diamond" markerWidth="12" markerHeight="10" refX="11" refY="5" orient="auto">'
        '<path d="M0,5 L5,0 L11,5 L5,10 Z" fill="#555" stroke="#555"/></marker>',
        "</defs>",
        f'<rect width="100%" height="100%" fill="#fafafa"/>',
        f'<text x="24" y="28" font-family="IBM Plex Sans, Helvetica, Arial, sans-serif" '
        f'font-size="16" font-weight="600" fill="#222">{escape(page.name)}</text>',
    ]

    # edges under nodes
    for e in page.edges:
        a, b = by_id.get(e.source), by_id.get(e.target)
        if not a or not b:
            continue
        x1, y1 = _anchor(a, b)
        x2, y2 = _anchor(b, a)
        dash = ' stroke-dasharray="6 4"' if e.kind in {"dep", "inherit"} else ""
        parts.append(
            f'<path d="{_ortho_path(x1, y1, x2, y2)}" fill="none" stroke="#555" '
            f'stroke-width="1.25"{dash} marker-end="url(#{_marker_id(e.kind)})"/>'
        )
        if e.label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 - 4
            parts.append(
                f'<text x="{mx:.1f}" y="{my:.1f}" text-anchor="middle" '
                f'font-family="IBM Plex Sans, Helvetica, Arial, sans-serif" font-size="11" '
                f'fill="#444">{escape(e.label)}</text>'
            )

    for node in page.nodes:
        fill, stroke = colors_for(node.kind, node.palette)
        r = 6 if node.kind == "component" else 4
        parts.append(
            f'<rect x="{node.x}" y="{node.y}" width="{node.w}" height="{node.h}" '
            f'rx="{r}" ry="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
        )
        # header band for UML boxes
        if node.kind != "component":
            parts.append(
                f'<rect x="{node.x}" y="{node.y}" width="{node.w}" height="{HEADER_H}" '
                f'rx="{r}" ry="{r}" fill="{fill}" stroke="none"/>'
            )
            parts.append(
                f'<line x1="{node.x}" y1="{node.y + HEADER_H}" x2="{node.x + node.w}" '
                f'y2="{node.y + HEADER_H}" stroke="{stroke}" stroke-width="1"/>'
            )
            title = node.title
            sub = None
            if node.kind == "enum":
                sub = "«enumeration»"
            elif node.kind == "interface":
                sub = "«interface»"
            elif node.stereotype:
                sub = f"«{node.stereotype}»"
            ty = node.y + (18 if not sub else 12)
            if sub:
                parts.append(
                    f'<text x="{node.x + node.w / 2}" y="{node.y + 12}" text-anchor="middle" '
                    f'font-family="IBM Plex Sans, Helvetica, Arial, sans-serif" font-size="10" '
                    f'fill="#444">{escape(sub)}</text>'
                )
                ty = node.y + 24
            parts.append(
                f'<text x="{node.x + node.w / 2}" y="{ty}" text-anchor="middle" '
                f'font-family="IBM Plex Sans, Helvetica, Arial, sans-serif" font-size="12" '
                f'font-weight="600" fill="#111">{escape(title)}</text>'
            )
            for i, member in enumerate(node.members):
                my = node.y + HEADER_H + 18 + i * ROW_H
                parts.append(
                    f'<text x="{node.x + 8}" y="{my}" '
                    f'font-family="IBM Plex Mono, Menlo, monospace" font-size="11" '
                    f'fill="#222">{escape(member)}</text>'
                )
        else:
            lines = [node.title, *node.members]
            for i, line in enumerate(lines):
                weight = ' font-weight="600"' if i == 0 else ""
                parts.append(
                    f'<text x="{node.x + node.w / 2}" y="{node.y + 22 + i * 16}" '
                    f'text-anchor="middle" font-family="IBM Plex Sans, Helvetica, Arial, sans-serif" '
                    f'font-size="12"{weight} fill="#111">{escape(line)}</text>'
                )

    parts.append("</svg>\n")
    return "\n".join(parts)
