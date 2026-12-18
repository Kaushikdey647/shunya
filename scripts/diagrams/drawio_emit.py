"""Emit a multi-page diagrams.net (.drawio) mxfile."""

from __future__ import annotations

from xml.sax.saxutils import escape as _xml_escape

from graph import PageLayout, PlacedEdge, PlacedNode
from styles import HEADER_H, ROW_H, colors_for

_ATTR_ENTITIES = {'"': "&quot;", "'": "&apos;"}


def escape(text: str) -> str:
    return _xml_escape(text, _ATTR_ENTITIES)


def _node_value(node: PlacedNode) -> str:
    if node.kind == "component":
        lines = [f"&lt;b&gt;{escape(node.title)}&lt;/b&gt;"]
        lines.extend(escape(m) for m in node.members)
        return "&lt;br&gt;".join(lines)
    if node.kind == "enum":
        return f"«enumeration»&lt;br&gt;&lt;b&gt;{escape(node.title)}&lt;/b&gt;"
    if node.kind == "interface":
        return f"«interface»&lt;br&gt;&lt;b&gt;{escape(node.title)}&lt;/b&gt;"
    if node.stereotype:
        return f"«{escape(node.stereotype)}»&lt;br&gt;&lt;b&gt;{escape(node.title)}&lt;/b&gt;"
    return escape(node.title)


def _edge_style(edge: PlacedEdge) -> str:
    base = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "fontSize=11;defaultLabelBackgroundColor=page;labelPadding=0 4;startSize=8;endSize=8;"
        f"exitX={edge.exit_x:.3f};exitY={edge.exit_y:.3f};exitPerimeter=1;"
        f"entryX={edge.entry_x:.3f};entryY={edge.entry_y:.3f};entryPerimeter=1;"
    )
    if edge.kind == "compose":
        return base + "endArrow=diamond;endFill=1;"
    if edge.kind == "inherit":
        return base + "endArrow=block;endFill=0;dashed=1;"
    if edge.kind == "dep":
        return base + "endArrow=open;endFill=0;dashed=1;"
    return base + "endArrow=open;endFill=0;"


def _node_style(node: PlacedNode) -> str:
    fill, stroke = colors_for(node.kind, node.palette)
    if node.kind == "component":
        return (
            f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
            "align=center;verticalAlign=middle;fontSize=12;"
        )
    return (
        "swimlane;swimlaneCorners=1;fontStyle=0;childLayout=stackLayout;horizontal=1;"
        f"startSize={HEADER_H};fillColor={fill};strokeColor={stroke};horizontalStack=0;"
        "resizeParent=1;resizeParentMax=0;resizeLast=0;collapsible=0;marginBottom=0;"
        "whiteSpace=wrap;html=1;fontSize=12;"
    )


def _geometry_with_points(edge: PlacedEdge) -> str:
    if not edge.points:
        return '          <mxGeometry relative="1" as="geometry" />'
    pts = "\n".join(
        f'            <mxPoint x="{int(x)}" y="{int(y)}" />' for x, y in edge.points
    )
    return (
        '          <mxGeometry relative="1" as="geometry">\n'
        '            <Array as="points">\n'
        f"{pts}\n"
        "            </Array>\n"
        "          </mxGeometry>"
    )


def _emit_page(page: PageLayout, page_index: int) -> str:
    cells: list[str] = [
        '        <mxCell id="0" />',
        '        <mxCell id="1" parent="0" />',
    ]
    for node in page.nodes:
        cells.append(
            f'        <mxCell id="{escape(node.id)}" parent="1" style="{_node_style(node)}" '
            f'value="{_node_value(node)}" vertex="1">'
        )
        cells.append(
            f'          <mxGeometry height="{int(node.h)}" width="{int(node.w)}" '
            f'x="{int(node.x)}" y="{int(node.y)}" as="geometry" />'
        )
        cells.append("        </mxCell>")
        if node.kind == "component":
            continue
        for i, member in enumerate(node.members):
            mid = f"{node.id}-r{i}"
            y = HEADER_H + i * ROW_H
            mstyle = (
                "text;strokeColor=none;fillColor=none;align=left;verticalAlign=middle;"
                "spacingLeft=4;spacingRight=4;overflow=hidden;rotatable=0;"
                "points=[[0,0.5],[1,0.5]];portConstraint=eastwest;whiteSpace=wrap;html=1;fontSize=11;"
            )
            cells.append(
                f'        <mxCell id="{escape(mid)}" parent="{escape(node.id)}" style="{mstyle}" '
                f'value="{escape(member)}" vertex="1">'
            )
            cells.append(
                f'          <mxGeometry height="{ROW_H}" width="{int(node.w)}" y="{y}" as="geometry" />'
            )
            cells.append("        </mxCell>")

    for i, e in enumerate(page.edges):
        eid = f"e{page_index}-{i}"
        cells.append(
            f'        <mxCell id="{eid}" edge="1" parent="1" source="{escape(e.source)}" '
            f'target="{escape(e.target)}" style="{_edge_style(e)}">'
        )
        cells.append(_geometry_with_points(e))
        cells.append("        </mxCell>")
        if e.label:
            cells.append(
                f'        <mxCell id="{eid}-l" connectable="0" parent="{eid}" '
                'style="edgeLabel;html=1;align=center;verticalAlign=middle;resizable=0;points=[];'
                f'fontSize=11;defaultLabelBackgroundColor=page;" value="{escape(e.label)}" vertex="1">'
            )
            cells.append('          <mxGeometry relative="1" x="-0.1" as="geometry" />')
            cells.append("        </mxCell>")

    pw = max(827, int(page.width))
    ph = max(1169, int(page.height))
    body = "\n".join(cells)
    return (
        f'  <diagram name="{escape(page.name)}" id="shunya-page-{page_index}">\n'
        f'    <mxGraphModel dx="1200" dy="900" grid="1" gridSize="10" guides="1" tooltips="1" '
        f'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{pw}" '
        f'pageHeight="{ph}" math="0" shadow="0">\n'
        f"      <root>\n{body}\n      </root>\n"
        f"    </mxGraphModel>\n"
        f"  </diagram>"
    )


def emit_drawio(pages: list[PageLayout]) -> str:
    parts = [_emit_page(p, i) for i, p in enumerate(pages)]
    return f'<mxfile host="app.diagrams.net" pages="{len(pages)}">\n' + "\n".join(parts) + "\n</mxfile>\n"
