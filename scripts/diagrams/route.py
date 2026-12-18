"""Orthogonal edge routing with shared trunks for fan-out (no spurious crossings)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from graph import PlacedEdge, PlacedNode
from styles import GRID


def _snap(v: float) -> float:
    return round(v / GRID) * GRID


@dataclass
class _Port:
    x: float
    y: float
    exit_x: float  # 0..1 on source box
    exit_y: float
    entry_x: float
    entry_y: float


def _center(n: PlacedNode) -> tuple[float, float]:
    return n.x + n.w / 2, n.y + n.h / 2


def _rects_block_segment(
    nodes: list[PlacedNode],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    ignore: set[str],
    pad: float = 6.0,
) -> bool:
    """True if any node (except ignore) intersects the axis-aligned segment."""
    lo_x, hi_x = sorted((x1, x2))
    lo_y, hi_y = sorted((y1, y2))
    for n in nodes:
        if n.id in ignore:
            continue
        if hi_x < n.x - pad or lo_x > n.x + n.w + pad:
            continue
        if hi_y < n.y - pad or lo_y > n.y + n.h + pad:
            continue
        # horizontal segment: y fixed
        if abs(y1 - y2) < 1e-6:
            if n.y - pad <= y1 <= n.y + n.h + pad and not (
                hi_x < n.x - pad or lo_x > n.x + n.w + pad
            ):
                return True
        # vertical segment: x fixed
        if abs(x1 - x2) < 1e-6:
            if n.x - pad <= x1 <= n.x + n.w + pad and not (
                hi_y < n.y - pad or lo_y > n.y + n.h + pad
            ):
                return True
    return False


def _pick_canal_y(
    s: PlacedNode,
    t: PlacedNode,
    nodes: list[PlacedNode],
    prefer: str,
) -> float:
    north = min(s.y, t.y) - 36
    south = max(s.y + s.h, t.y + t.h) + 36
    if prefer == "north":
        return _snap(north)
    if prefer == "south":
        return _snap(south)
    # choose freer side
    return _snap(north if north > 20 else south)


def _direction(s: PlacedNode, t: PlacedNode) -> str:
    scx, scy = _center(s)
    tcx, tcy = _center(t)
    dx, dy = tcx - scx, tcy - scy
    # Prefer east/west when columns don't overlap — keeps the LR spine clean.
    if s.x + s.w <= t.x or t.x + t.w <= s.x:
        return "E" if dx > 0 else "W"
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "S" if dy > 0 else "N"


def _port_on(n: PlacedNode, side: str, frac: float) -> tuple[float, float, float, float]:
    """Return (x, y, box_frac_x, box_frac_y)."""
    frac = min(0.9, max(0.1, frac))
    if side == "E":
        return n.x + n.w, n.y + n.h * frac, 1.0, frac
    if side == "W":
        return n.x, n.y + n.h * frac, 0.0, frac
    if side == "S":
        return n.x + n.w * frac, n.y + n.h, frac, 1.0
    return n.x + n.w * frac, n.y, frac, 0.0


def _edge_segments(
    e: PlacedEdge, by_id: dict[str, PlacedNode]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    s, t = by_id[e.source], by_id[e.target]
    pts = [
        (s.x + s.w * e.exit_x, s.y + s.h * e.exit_y),
        *e.points,
        (t.x + t.w * e.entry_x, t.y + t.h * e.entry_y),
    ]
    return list(zip(pts, pts[1:]))


def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _proper_cross(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    if a in (c, d) or b in (c, d):
        return False
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def _edges_cross(e1: PlacedEdge, e2: PlacedEdge, by_id: dict[str, PlacedNode]) -> bool:
    if {e1.source, e1.target} & {e2.source, e2.target}:
        return False
    for a, b in _edge_segments(e1, by_id):
        for c, d in _edge_segments(e2, by_id):
            if _proper_cross(a, b, c, d):
                return True
    return False


def _route_south_canal(
    s: PlacedNode,
    t: PlacedNode,
    e: PlacedEdge,
    nodes: list[PlacedNode],
    *,
    lane: int = 0,
) -> PlacedEdge:
    ignore = {s.id, t.id}
    lo_x = min(s.x, t.x)
    hi_x = max(s.x + s.w, t.x + t.w)
    between = [n for n in nodes if n.id not in ignore and n.x < hi_x and n.x + n.w > lo_x]
    base = max((n.y + n.h for n in between), default=max(s.y + s.h, t.y + t.h)) + 40
    canal = _snap(base + lane * 20)
    sx, sy, ex, ey = _port_on(s, "S", 0.5)
    tx, ty, ix, iy = _port_on(t, "S", 0.5)
    e.points = [(_snap(sx), canal), (_snap(tx), canal)]
    e.exit_x, e.exit_y, e.entry_x, e.entry_y = ex, ey, ix, iy
    return e


def _uncross(nodes: list[PlacedNode], edges: list[PlacedEdge]) -> list[PlacedEdge]:
    """Re-route the longer edge of each crossing pair via a dedicated south canal lane."""
    by_id = {n.id: n for n in nodes}
    lane = 0
    for _ in range(12):
        moved = False
        for i, e1 in enumerate(edges):
            for e2 in edges[i + 1 :]:
                if not _edges_cross(e1, e2, by_id):
                    continue
                s1, t1 = by_id[e1.source], by_id[e1.target]
                s2, t2 = by_id[e2.source], by_id[e2.target]
                span1 = abs(_center(s1)[0] - _center(t1)[0]) + abs(_center(s1)[1] - _center(t1)[1])
                span2 = abs(_center(s2)[0] - _center(t2)[0]) + abs(_center(s2)[1] - _center(t2)[1])
                victim = e1 if span1 >= span2 else e2
                vs, vt = by_id[victim.source], by_id[victim.target]
                _route_south_canal(vs, vt, victim, nodes, lane=lane)
                lane += 1
                moved = True
        if not moved:
            break
    return edges


def route_edges(
    nodes: list[PlacedNode],
    edges: list[PlacedEdge],
) -> list[PlacedEdge]:
    """Fill ``points`` and port fractions on each edge for crossing-light orthos."""
    by_id = {n.id: n for n in nodes}
    # Group fan-outs that share source + primary direction for trunk bundling.
    groups: dict[tuple[str, str, str], list[PlacedEdge]] = defaultdict(list)
    for e in edges:
        s, t = by_id.get(e.source), by_id.get(e.target)
        if not s or not t:
            continue
        d = _direction(s, t)
        # Bundle only same relation kind on the same side (shared trunk → branch-out).
        groups[(e.source, d, e.kind)].append(e)

    routed: list[PlacedEdge] = []
    seen: set[tuple[str, str, str]] = set()

    for (src_id, d, _kind), group in groups.items():
        s = by_id[src_id]
        if len(group) == 1:
            continue
        # Sort by target position along the perpendicular axis for parallel branches.
        if d in {"E", "W"}:
            group.sort(key=lambda e: _center(by_id[e.target])[1])
        else:
            group.sort(key=lambda e: _center(by_id[e.target])[0])
        n = len(group)
        # Shared trunk in the channel just outside the source.
        if d == "E":
            trunk = _snap(s.x + s.w + 28)
        elif d == "W":
            trunk = _snap(s.x - 28)
        elif d == "S":
            trunk = _snap(s.y + s.h + 28)
        else:
            trunk = _snap(s.y - 28)

        for i, e in enumerate(group):
            t = by_id[e.target]
            frac = (i + 1) / (n + 1)
            if d == "E":
                sx, sy, ex, ey = _port_on(s, "E", frac)
                tx, ty, ix, iy = _port_on(t, "W", 0.5)
                # Shared vertical trunk, then branch horizontally — intentional overlap.
                pts = [(_snap(trunk), _snap(sy)), (_snap(trunk), _snap(ty))]
            elif d == "W":
                sx, sy, ex, ey = _port_on(s, "W", frac)
                tx, ty, ix, iy = _port_on(t, "E", 0.5)
                pts = [(_snap(trunk), _snap(sy)), (_snap(trunk), _snap(ty))]
            elif d == "S":
                sx, sy, ex, ey = _port_on(s, "S", frac)
                tx, ty, ix, iy = _port_on(t, "N", 0.5)
                pts = [(_snap(sx), _snap(trunk)), (_snap(tx), _snap(trunk))]
            else:
                sx, sy, ex, ey = _port_on(s, "N", frac)
                tx, ty, ix, iy = _port_on(t, "S", 0.5)
                pts = [(_snap(sx), _snap(trunk)), (_snap(tx), _snap(trunk))]
            e.points = pts
            e.exit_x, e.exit_y, e.entry_x, e.entry_y = ex, ey, ix, iy
            routed.append(e)
            seen.add((e.source, e.target, e.kind))

    for e in edges:
        key = (e.source, e.target, e.kind)
        if key in seen:
            continue
        s, t = by_id.get(e.source), by_id.get(e.target)
        if not s or not t:
            continue
        routed.append(_route_single(s, t, e, nodes))
        seen.add(key)

    # Keep YAML order for stable ids while applying uncross to the live objects.
    by_key = {(e.source, e.target, e.kind): e for e in routed}
    ordered = [by_key[(e.source, e.target, e.kind)] for e in edges if (e.source, e.target, e.kind) in by_key]
    return _uncross(nodes, ordered)


def _gap_trunk_x(s: PlacedNode, t: PlacedNode) -> float:
    """Vertical trunk in the horizontal gap between two non-overlapping columns."""
    if s.x + s.w <= t.x:
        return _snap((s.x + s.w + t.x) / 2)
    if t.x + t.w <= s.x:
        return _snap((t.x + t.w + s.x) / 2)
    return _snap((_center(s)[0] + _center(t)[0]) / 2)


def _route_single(
    s: PlacedNode,
    t: PlacedNode,
    e: PlacedEdge,
    nodes: list[PlacedNode],
) -> PlacedEdge:
    d = _direction(s, t)
    ignore = {s.id, t.id}
    if d in {"E", "W"}:
        out_side, in_side = ("E", "W") if d == "E" else ("W", "E")
        sx, sy, ex, ey = _port_on(s, out_side, 0.5)
        tx, ty, ix, iy = _port_on(t, in_side, 0.5)
        mid = _gap_trunk_x(s, t)
        # Try Z via column gap first.
        if not _rects_block_segment(nodes, mid, sy, mid, ty, ignore):
            pts = [(_snap(mid), _snap(sy)), (_snap(mid), _snap(ty))]
        else:
            # South canal under everything between the two boxes.
            lo_x, hi_x = sorted((min(s.x, t.x), max(s.x + s.w, t.x + t.w)))
            between = [
                n
                for n in nodes
                if n.id not in ignore and n.x < hi_x and n.x + n.w > lo_x
            ]
            canal = _snap(max((n.y + n.h for n in between), default=max(s.y + s.h, t.y + t.h)) + 40)
            sx, sy, ex, ey = _port_on(s, "S", 0.5)
            tx, ty, ix, iy = _port_on(t, "S", 0.5)
            pts = [(_snap(sx), _snap(canal)), (_snap(tx), _snap(canal))]
    elif d == "S":
        sx, sy, ex, ey = _port_on(s, "S", 0.5)
        tx, ty, ix, iy = _port_on(t, "N", 0.5)
        mid = _snap((sy + ty) / 2)
        pts = [(_snap(sx), _snap(mid)), (_snap(tx), _snap(mid))]
    else:
        sx, sy, ex, ey = _port_on(s, "N", 0.5)
        tx, ty, ix, iy = _port_on(t, "S", 0.5)
        mid = _snap((sy + ty) / 2)
        pts = [(_snap(sx), _snap(mid)), (_snap(tx), _snap(mid))]

    clean: list[tuple[float, float]] = []
    for p in pts:
        if not clean or abs(clean[-1][0] - p[0]) > 1 or abs(clean[-1][1] - p[1]) > 1:
            clean.append(p)
    e.points = clean
    e.exit_x, e.exit_y, e.entry_x, e.entry_y = ex, ey, ix, iy
    return e
