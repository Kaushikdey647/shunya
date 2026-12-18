"""Layered left-to-right layout with band stacking and routed edges."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from graph import PageLayout, PlacedEdge, PlacedNode
from route import route_edges
from styles import BAND_GAP, GRID, H_GAP, H_GAP_TIGHT, MARGIN, TITLE_BAND, V_GAP, measure


def _snap(v: float) -> float:
    return round(v / GRID) * GRID


def _sizes(raw: dict[str, Any], page_palette: str) -> dict[str, tuple[int, int, dict[str, Any]]]:
    out: dict[str, tuple[int, int, dict[str, Any]]] = {}
    for n in raw["nodes"]:
        members = list(n.get("members") or [])
        w, h = measure(n["title"], members, n.get("stereotype"))
        if n.get("width"):
            w = int(n["width"])
        meta = {
            **n,
            "palette": n.get("palette") or page_palette,
            "members": members,
            "band": n.get("band", "main"),
        }
        out[n["id"]] = (w, h, meta)
    return out


def _ranks(
    node_ids: list[str],
    edges: list[dict[str, Any]],
    forced: dict[str, int] | None = None,
) -> dict[str, int]:
    forced = forced or {}
    preds: dict[str, set[str]] = defaultdict(set)
    succs: dict[str, set[str]] = defaultdict(set)
    ids = set(node_ids)
    for e in edges:
        s, t = e["source"], e["target"]
        if s not in ids or t not in ids or s == t:
            continue
        if e.get("kind") == "dep":
            continue
        preds[s].add(t)
        succs[t].add(s)

    indeg = {n: len(preds[n]) for n in node_ids}
    q = deque(sorted(n for n in node_ids if indeg[n] == 0))
    order: list[str] = []
    while q:
        n = q.popleft()
        order.append(n)
        for m in sorted(succs[n]):
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    for n in node_ids:
        if n not in order:
            order.append(n)

    rank = {n: 0 for n in node_ids}
    for n in order:
        if preds[n]:
            rank[n] = max(rank[p] for p in preds[n]) + 1
    for n, r in forced.items():
        if n in rank:
            rank[n] = int(r)
    changed = True
    while changed:
        changed = False
        for n in order:
            if n in forced:
                continue
            if preds[n]:
                need = max(rank[p] for p in preds[n]) + 1
                if rank[n] < need:
                    rank[n] = need
                    changed = True
    return rank


def _barycentric_order(
    layers: list[list[str]],
    edges: list[dict[str, Any]],
) -> list[list[str]]:
    adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        adj[e["source"]].append(e["target"])
        adj[e["target"]].append(e["source"])

    for _ in range(6):
        for li in range(1, len(layers)):
            prev_pos = {n: i for i, n in enumerate(layers[li - 1])}

            def key(n: str, pp=prev_pos, a=adj) -> float:
                nbrs = [pp[x] for x in a[n] if x in pp]
                return sum(nbrs) / len(nbrs) if nbrs else 0.0

            layers[li] = sorted(layers[li], key=key)
        for li in range(len(layers) - 2, -1, -1):
            next_pos = {n: i for i, n in enumerate(layers[li + 1])}

            def key2(n: str, np=next_pos, a=adj) -> float:
                nbrs = [np[x] for x in a[n] if x in np]
                return sum(nbrs) / len(nbrs) if nbrs else 0.0

            layers[li] = sorted(layers[li], key=key2)
    return layers


def _place_band_grid(
    ids: list[str],
    sizes: dict[str, tuple[int, int, dict[str, Any]]],
    x0: float,
    y: float,
    placed: dict[str, PlacedNode],
    *,
    max_width: float | None = None,
) -> tuple[float, float]:
    """Place nodes in a wrapping grid; return (width_used, height_used)."""
    if not ids:
        return 0.0, 0.0
    # Prefer a 2-column grid when there are 3+ satellites and a width budget.
    cols = 2 if len(ids) >= 3 and max_width is not None else len(ids)
    if max_width is not None and cols > 1:
        # Cap columns so each cell fits the budget roughly.
        cell = max((sizes[n][0] for n in ids), default=140) + H_GAP_TIGHT
        cols = max(1, min(cols, int(max_width // cell) or 1))
    cols = max(1, min(cols, len(ids)))

    # Build rows
    rows: list[list[str]] = [ids[i : i + cols] for i in range(0, len(ids), cols)]
    y_cur = y
    used_w = 0.0
    for row in rows:
        x = x0
        row_h = 0.0
        for nid in row:
            w, h, meta = sizes[nid]
            placed[nid] = PlacedNode(
                id=nid,
                kind=meta.get("kind", "class"),
                title=meta["title"],
                stereotype=meta.get("stereotype"),
                members=meta["members"],
                palette=meta["palette"],
                x=_snap(x),
                y=_snap(y_cur),
                w=w,
                h=h,
                symbol=meta.get("symbol"),
            )
            x += w + H_GAP_TIGHT
            row_h = max(row_h, h)
        used_w = max(used_w, x - x0 - H_GAP_TIGHT)
        y_cur += row_h + H_GAP_TIGHT
    return used_w, max(0.0, y_cur - y - H_GAP_TIGHT)


def _place_band_stack(
    ids: list[str],
    sizes: dict[str, tuple[int, int, dict[str, Any]]],
    x0: float,
    y: float,
    placed: dict[str, PlacedNode],
) -> tuple[float, float]:
    """Place nodes in a vertical stack; return (max_width, height_used)."""
    y_cur = y
    max_w = 0.0
    for nid in ids:
        w, h, meta = sizes[nid]
        placed[nid] = PlacedNode(
            id=nid,
            kind=meta.get("kind", "class"),
            title=meta["title"],
            stereotype=meta.get("stereotype"),
            members=meta["members"],
            palette=meta["palette"],
            x=_snap(x0),
            y=_snap(y_cur),
            w=w,
            h=h,
            symbol=meta.get("symbol"),
        )
        y_cur += h + V_GAP
        max_w = max(max_w, w)
    height = max(0.0, y_cur - y - V_GAP) if ids else 0.0
    return max_w, height


def _fallback_layout(raw: dict[str, Any]) -> PageLayout:
    page_palette = raw.get("palette", "algorithm")
    sizes = _sizes(raw, page_palette)
    node_ids = [n["id"] for n in raw["nodes"]]
    # Preserve YAML order as a stable tie-breaker inside bands.
    order_index = {n["id"]: i for i, n in enumerate(raw["nodes"])}
    edges = list(raw.get("edges") or [])
    forced = {n["id"]: int(n["rank"]) for n in raw["nodes"] if "rank" in n}
    ranks = _ranks(node_ids, edges, forced)
    max_r = max(ranks.values()) if ranks else 0
    layers: list[list[str]] = [[] for _ in range(max_r + 1)]
    for nid in node_ids:
        layers[ranks[nid]].append(nid)
    layers = _barycentric_order(layers, edges)
    for layer in layers:
        layer.sort(key=lambda nid: order_index.get(nid, 0))

    placed: dict[str, PlacedNode] = {}
    x = MARGIN
    y0 = MARGIN + TITLE_BAND
    for layer in layers:
        if not layer:
            continue
        above = [n for n in layer if sizes[n][2].get("band") == "above"]
        below = [n for n in layer if sizes[n][2].get("band") == "below"]
        main = [n for n in layer if sizes[n][2].get("band", "main") == "main"]

        main_w = max((sizes[n][0] for n in main), default=160) if main else 160
        # Place above as a compact grid sized to the main stack, then main, then below.
        y = y0
        col_w = float(main_w)
        if above:
            grid_w, grid_h = _place_band_grid(
                above,
                sizes,
                x,
                y,
                placed,
                max_width=max(main_w * 2 + H_GAP_TIGHT, 400),
            )
            col_w = max(col_w, grid_w)
            y += grid_h + BAND_GAP
        if main:
            stack_w, stack_h = _place_band_stack(main, sizes, x, y, placed)
            col_w = max(col_w, stack_w)
            y += stack_h + (BAND_GAP if below else 0)
        if below:
            stack_w, stack_h = _place_band_stack(below, sizes, x, y, placed)
            col_w = max(col_w, stack_w)

        x += col_w + H_GAP

    raw_edges = [
        PlacedEdge(
            source=e["source"],
            target=e["target"],
            kind=e.get("kind", "assoc"),
            label=e.get("label"),
        )
        for e in edges
        if e["source"] in placed and e["target"] in placed
    ]
    pe = route_edges(list(placed.values()), raw_edges)

    width = max((p.x + p.w for p in placed.values()), default=400) + MARGIN
    height = max((p.y + p.h for p in placed.values()), default=300) + MARGIN
    # South-canal waypoints can sit below the lowest box — grow the canvas.
    for e in pe:
        for _x, y in e.points:
            height = max(height, y + MARGIN)
    return PageLayout(
        id=raw["id"],
        name=raw["name"],
        nodes=list(placed.values()),
        edges=pe,
        width=_snap(width),
        height=_snap(height),
    )


def layout_page(raw: dict[str, Any]) -> PageLayout:
    # Pure-Python layout + explicit routing (draw.io auto-route is what made edges tangle).
    return _fallback_layout(raw)
