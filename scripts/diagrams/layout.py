"""Layered left-to-right layout with optional Graphviz `dot`."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from styles import GRID, H_GAP, MARGIN, TITLE_BAND, V_GAP, measure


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


@dataclass
class PageLayout:
    id: str
    name: str
    nodes: list[PlacedNode]
    edges: list[PlacedEdge]
    width: float
    height: float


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
        }
        out[n["id"]] = (w, h, meta)
    return out


def _ranks(
    node_ids: list[str],
    edges: list[dict[str, Any]],
    forced: dict[str, int] | None = None,
) -> dict[str, int]:
    """Rank so that edge target is left of source (dependency points left)."""
    forced = forced or {}
    preds: dict[str, set[str]] = defaultdict(set)
    succs: dict[str, set[str]] = defaultdict(set)
    ids = set(node_ids)
    for e in edges:
        s, t = e["source"], e["target"]
        if s not in ids or t not in ids or s == t:
            continue
        # Dashed deps are decorative (enums to the side); they must not force rank.
        if e.get("kind") == "dep":
            continue
        # source uses/points at target → target earlier (left)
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
    # push dependents right of forced parents when needed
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
    """One-pass barycentric ordering to cut crossings."""
    index = {n: (li, i) for li, layer in enumerate(layers) for i, n in enumerate(layer)}
    adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        adj[e["source"]].append(e["target"])
        adj[e["target"]].append(e["source"])

    for _ in range(4):
        for li in range(1, len(layers)):
            prev_pos = {n: i for i, n in enumerate(layers[li - 1])}

            def key(n: str, pp=prev_pos, a=adj) -> float:
                nbrs = [pp[x] for x in a[n] if x in pp]
                return sum(nbrs) / len(nbrs) if nbrs else float(prev_pos.get(n, 0))

            layers[li] = sorted(layers[li], key=key)
        for li in range(len(layers) - 2, -1, -1):
            next_pos = {n: i for i, n in enumerate(layers[li + 1])}

            def key2(n: str, np=next_pos, a=adj) -> float:
                nbrs = [np[x] for x in a[n] if x in np]
                return sum(nbrs) / len(nbrs) if nbrs else 0.0

            layers[li] = sorted(layers[li], key=key2)
    return layers


def _fallback_layout(raw: dict[str, Any]) -> PageLayout:
    page_palette = raw.get("palette", "algorithm")
    sizes = _sizes(raw, page_palette)
    node_ids = [n["id"] for n in raw["nodes"]]
    edges = list(raw.get("edges") or [])
    forced = {n["id"]: int(n["rank"]) for n in raw["nodes"] if "rank" in n}
    ranks = _ranks(node_ids, edges, forced)
    max_r = max(ranks.values()) if ranks else 0
    layers: list[list[str]] = [[] for _ in range(max_r + 1)]
    for nid in node_ids:
        layers[ranks[nid]].append(nid)
    layers = _barycentric_order(layers, edges)

    col_w = [max((sizes[n][0] for n in layer), default=160) for layer in layers]
    # place
    placed: dict[str, PlacedNode] = {}
    x = MARGIN
    y0 = MARGIN + TITLE_BAND
    for li, layer in enumerate(layers):
        y = y0
        for nid in layer:
            w, h, meta = sizes[nid]
            placed[nid] = PlacedNode(
                id=nid,
                kind=meta.get("kind", "class"),
                title=meta["title"],
                stereotype=meta.get("stereotype"),
                members=meta["members"],
                palette=meta["palette"],
                x=_snap(x),
                y=_snap(y),
                w=w,
                h=h,
                symbol=meta.get("symbol"),
            )
            y += h + V_GAP
        x += col_w[li] + H_GAP

    # vertical align columns to top; optional center short columns
    max_h = max((p.y + p.h for p in placed.values()), default=MARGIN) + MARGIN
    for li, layer in enumerate(layers):
        if not layer:
            continue
        col_bottom = max(placed[n].y + placed[n].h for n in layer)
        shift = (max_h - MARGIN - col_bottom) / 2
        if shift > V_GAP:
            for n in layer:
                placed[n].y = _snap(placed[n].y + shift)

    pe: list[PlacedEdge] = []
    for e in edges:
        if e["source"] not in placed or e["target"] not in placed:
            continue
        pe.append(
            PlacedEdge(
                source=e["source"],
                target=e["target"],
                kind=e.get("kind", "assoc"),
                label=e.get("label"),
            )
        )

    width = max((p.x + p.w for p in placed.values()), default=400) + MARGIN
    height = max((p.y + p.h for p in placed.values()), default=300) + MARGIN
    return PageLayout(
        id=raw["id"],
        name=raw["name"],
        nodes=list(placed.values()),
        edges=pe,
        width=_snap(width),
        height=_snap(height),
    )


def _dot_layout(raw: dict[str, Any]) -> PageLayout | None:
    if not shutil.which("dot"):
        return None
    page_palette = raw.get("palette", "algorithm")
    sizes = _sizes(raw, page_palette)
    lines = [
        "digraph G {",
        "  graph [rankdir=LR, nodesep=0.6, ranksep=1.1, splines=ortho];",
        '  node [shape=box, fixedsize=true];',
    ]
    for nid, (w, h, _) in sizes.items():
        # graphviz inches; 72 pt/inch
        lines.append(f'  "{nid}" [width={w / 72:.3f}, height={h / 72:.3f}, label="{nid}"];')
    for e in raw.get("edges") or []:
        if e["source"] in sizes and e["target"] in sizes:
            # reverse for LR dependency visual: target ← source
            lines.append(f'  "{e["source"]}" -> "{e["target"]}";')
    lines.append("}")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "g.dot"
        src.write_text("\n".join(lines), encoding="utf-8")
        try:
            out = subprocess.run(
                ["dot", "-Tsvg", str(src)],
                check=True,
                capture_output=True,
                text=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        svg = out.stdout
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return None

    ns = {"svg": "http://www.w3.org/2000/svg"}
    # Graphviz SVG: g[id=nodeN] with title child = node id, ellipse/polygon for shape
    positions: dict[str, tuple[float, float]] = {}
    for g in root.findall(".//svg:g[@class='node']", ns) or root.findall(".//{http://www.w3.org/2000/svg}g[@class='node']"):
        title_el = None
        for child in g:
            tag = child.tag.split("}")[-1]
            if tag == "title":
                title_el = child
                break
        if title_el is None or title_el.text is None:
            continue
        nid = title_el.text.strip()
        # use transform translate or first shape cx/cy
        transform = g.attrib.get("transform", "")
        tx = ty = None
        if "translate" in transform:
            inner = transform.split("translate(")[1].split(")")[0]
            parts = inner.replace(",", " ").split()
            tx, ty = float(parts[0]), float(parts[1])
        if tx is None:
            for child in g:
                tag = child.tag.split("}")[-1]
                if tag in {"ellipse", "polygon", "rect"}:
                    if "cx" in child.attrib:
                        tx, ty = float(child.attrib["cx"]), float(child.attrib["cy"])
                    elif "x" in child.attrib:
                        tx = float(child.attrib["x"]) + float(child.attrib.get("width", 0)) / 2
                        ty = float(child.attrib["y"]) + float(child.attrib.get("height", 0)) / 2
                    break
        if tx is not None and ty is not None and nid in sizes:
            positions[nid] = (tx, ty)

    if len(positions) < len(sizes):
        return None

    # Graphviz coords are centers; convert to top-left and normalize to MARGIN origin
    xs = [positions[n][0] - sizes[n][0] / 2 for n in positions]
    ys = [positions[n][1] - sizes[n][1] / 2 for n in positions]
    min_x, min_y = min(xs), min(ys)
    placed: list[PlacedNode] = []
    for nid, (w, h, meta) in sizes.items():
        cx, cy = positions[nid]
        x = _snap(cx - w / 2 - min_x + MARGIN)
        y = _snap(cy - h / 2 - min_y + MARGIN)
        placed.append(
            PlacedNode(
                id=nid,
                kind=meta.get("kind", "class"),
                title=meta["title"],
                stereotype=meta.get("stereotype"),
                members=meta["members"],
                palette=meta["palette"],
                x=x,
                y=y,
                w=w,
                h=h,
                symbol=meta.get("symbol"),
            )
        )
    pe = [
        PlacedEdge(
            source=e["source"],
            target=e["target"],
            kind=e.get("kind", "assoc"),
            label=e.get("label"),
        )
        for e in raw.get("edges") or []
        if e["source"] in sizes and e["target"] in sizes
    ]
    width = max(p.x + p.w for p in placed) + MARGIN
    height = max(p.y + p.h for p in placed) + MARGIN
    return PageLayout(
        id=raw["id"],
        name=raw["name"],
        nodes=placed,
        edges=pe,
        width=_snap(width),
        height=_snap(height),
    )


def layout_page(raw: dict[str, Any]) -> PageLayout:
    laid = _dot_layout(raw)
    if laid is not None:
        return laid
    return _fallback_layout(raw)
