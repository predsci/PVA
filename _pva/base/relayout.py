"""Block layout for shipped graph files: lay out a session or template,
check the layout invariants, preview it as SVG, and rewrite only the
``position:`` lines of the file.

Qt-free.  The canvas metrics the layout depends on are copied below as
named constants (a test pins them to ``style.METRICS``), so the tool
runs without a display.

The layout is a compact block on a 300 x 120 grid:

- A column is the longest path over horizontal edges.  An edge whose
  source output side is ``bottom`` (``top``) and whose destination input
  side is ``top`` (``bottom``) is *vertical*: both ends share a column,
  the destination directly below (above) the source.  Every other edge,
  including Plotter circles, advances one column.  Event edges (a
  Plotter's pick and camera events feeding holder nodes) do not take
  part in layering.
- A group is one unit sized by its **expanded** frame, so expanding a
  collapsed group never covers a neighbor.  Group units sit last in
  their column.
- Nodes sit on the 10-px grid; the minimum corner over the top-level
  units (cards and expanded group frames) is (0, 0), snapped to the grid;
  free notes keep their saved positions.

Entry points: :func:`load_document`, :func:`layout_document`,
:func:`check_document`, :func:`render_svg`, :func:`rewrite_positions`
and :func:`main` (``python -m _pva.relayout``).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "RelayoutError",
    "LNode",
    "LGroup",
    "LEdge",
    "LayoutDoc",
    "card_size",
    "group_card_size",
    "expanded_frame",
    "edge_kind",
    "load_document",
    "layout_document",
    "check_document",
    "fill_ratio",
    "pair_positions",
    "rewrite_positions",
    "render_svg",
    "main",
]

# ---------------------------------------------------------------------------
# Canvas metrics (mirrors of ``_pva.views.style.METRICS`` / ``shadow_margin``)
# ---------------------------------------------------------------------------

NODE_WIDTH = 192
TITLE_H = 26
PORT_SLOT = 20
BODY_MIN_H = 28
TOGGLE_H = 16
GROUP_CARD_WIDTH = 220
GROUP_PAD = 16
SHADOW_HALO = 16
PLOTTER_DIAMETER = 96

#: Expanded-frame padding beyond the member extent: left, right and
#: bottom; the top adds the title band.
FRAME_SIDE = GROUP_PAD + SHADOW_HALO
FRAME_TOP = FRAME_SIDE + TITLE_H

# ---------------------------------------------------------------------------
# Layout grid
# ---------------------------------------------------------------------------

GRID = 10
COL_PITCH = 300
ROW_PITCH = 120
#: Vertical clearance reserved under a unit when counting its rows.
ROW_GAP = 20
#: Horizontal clearance between a wide unit and the next column.
COL_GAP = 60
#: Where a group's members sit inside its unit: the frame padding
#: rounded up to the 10-px grid.
MEMBER_OFFSET = (40, 60)
#: A free note's reserved box, and the highest row it may start on.
NOTE_SIZE = (200, 320)
NOTE_TOP = -320


class RelayoutError(ValueError):
    """A file the tool cannot lay out or rewrite."""


Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LNode:
    """One node: its card size, port sides and saved position."""

    id: int
    title: str
    width: float
    height: float
    input_side: str = "left"
    output_side: str = "right"
    position: tuple[float, float] = (0.0, 0.0)
    #: Per-input side overrides (input name -> side).
    port_sides: dict[str, str] = field(default_factory=dict)

    def effective_input_side(self, name: str) -> str:
        """The side input ``name`` sits on."""
        return self.port_sides.get(name, self.input_side)


@dataclass(slots=True)
class LGroup:
    """One group: direct members, parent, collapsed-card size and sides."""

    id: int
    name: str
    members: tuple[int, ...]
    parent: int | None = None
    collapsed: bool = False
    input_side: str = "left"
    output_side: str = "right"
    card_height: float = TITLE_H + BODY_MIN_H


@dataclass(slots=True)
class LEdge:
    """One edge between two nodes; ``event`` marks an event edge."""

    src: int
    dst: int
    event: bool = False
    #: The destination input port the edge feeds.
    port: str | None = None


@dataclass(slots=True)
class LayoutDoc:
    """The plain data the layout works on.

    ``order`` lists node ids in file order (the writer's key);
    ``notes`` holds the saved positions of the free notes.
    """

    nodes: dict[int, LNode]
    edges: list[LEdge] = field(default_factory=list)
    groups: dict[int, LGroup] = field(default_factory=dict)
    notes: list[tuple[float, float]] = field(default_factory=list)
    order: list[int] = field(default_factory=list)

    def positions(self) -> dict[int, tuple[float, float]]:
        """The saved node positions."""
        return {nid: node.position for nid, node in self.nodes.items()}

    def children_of(self, group_id: int | None) -> list[int]:
        """Ids of the groups whose parent is ``group_id``, sorted."""
        return sorted(g.id for g in self.groups.values() if g.parent == group_id)

    def top_nodes(self) -> list[int]:
        """Ids of the nodes that belong to no group, sorted."""
        owned = {m for g in self.groups.values() for m in g.members}
        return sorted(set(self.nodes) - owned)

    def all_members(self, group_id: int) -> set[int]:
        """Every node id under ``group_id`` (transitive)."""
        out = set(self.groups[group_id].members)
        for child in self.children_of(group_id):
            out |= self.all_members(child)
        return out


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def card_size(rows: int, plotter: bool = False) -> tuple[float, float]:
    """A node card's ``(width, height)``.

    ``rows`` is the busier of the left/right sides, counting the visible
    inputs on their side and the output on its side.  A Plotter draws as
    a fixed circle.
    """
    if plotter:
        return (float(PLOTTER_DIAMETER), float(PLOTTER_DIAMETER))
    body = max(BODY_MIN_H, PORT_SLOT * rows)
    return (float(NODE_WIDTH), float(TITLE_H + body + TOGGLE_H))


def group_card_size(rows: int) -> tuple[float, float]:
    """A collapsed group card's ``(width, height)`` for ``rows`` boundary
    rows on its busier left/right side (at least one)."""
    body = max(BODY_MIN_H, PORT_SLOT * max(rows, 1))
    return (float(GROUP_CARD_WIDTH), float(TITLE_H + body))


def expanded_frame(extent: Rect) -> Rect:
    """The expanded group frame around a member ``extent``."""
    x0, y0, x1, y1 = extent
    return (x0 - FRAME_SIDE, y0 - FRAME_TOP, x1 + FRAME_SIDE, y1 + FRAME_SIDE)


def edge_kind(src: Any, dst: Any, event: bool = False, port: str | None = None) -> str:
    """``"vertical"`` or ``"horizontal"`` for an edge from ``src`` to
    ``dst`` (anything with ``output_side`` / ``input_side``; a ``dst``
    with ``effective_input_side`` is asked about ``port`` first).

    Vertical means the source output sits on the bottom (top) and the
    destination input on the top (bottom); everything else, events
    included, is horizontal.
    """
    if event:
        return "horizontal"
    if port is not None and hasattr(dst, "effective_input_side"):
        in_side = dst.effective_input_side(port)
    else:
        in_side = dst.input_side
    pair = (src.output_side, in_side)
    if pair in (("bottom", "top"), ("top", "bottom")):
        return "vertical"
    return "horizontal"


def _intersects(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _union(rects: Iterable[Rect]) -> Rect:
    rects = list(rects)
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _node_rect(doc: LayoutDoc, nid: int, pos: dict[int, tuple[float, float]]) -> Rect:
    node = doc.nodes[nid]
    x, y = pos[nid]
    return (x, y, x + node.width, y + node.height)


def _frame_rect(
    doc: LayoutDoc, gid: int, pos: dict[int, tuple[float, float]]
) -> Rect:
    """The expanded frame of group ``gid``: its direct member cards and
    child frames, padded."""
    group = doc.groups[gid]
    rects = [_node_rect(doc, m, pos) for m in group.members]
    rects += [_frame_rect(doc, c, pos) for c in doc.children_of(gid)]
    return expanded_frame(_union(rects))


def _card_rect(doc: LayoutDoc, gid: int, pos: dict[int, tuple[float, float]]) -> Rect:
    """The collapsed card of group ``gid``: at the minimum corner of its
    transitive members."""
    members = doc.all_members(gid)
    x = min(pos[m][0] for m in members)
    y = min(pos[m][1] for m in members)
    return (x, y, x + GROUP_CARD_WIDTH, y + doc.groups[gid].card_height)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _group_card_rows(graph: Any, group: Any) -> int:
    """Boundary rows on a collapsed card's busier left/right side."""
    from .groups import boundary_ports

    boundary = boundary_ports(graph, group)
    seen: set[int] = set()
    n_out = 0
    for member_id, port in boundary.outputs:
        if port is None:
            n_out += 1
        elif member_id not in seen:
            seen.add(member_id)
            n_out += 1
    counts = {"left": 0, "right": 0, "top": 0, "bottom": 0}
    counts[group.input_side] += len(boundary.inputs)
    counts[group.output_side] += n_out
    return max(counts["left"], counts["right"], 1)


def _template_as_session(doc: dict[str, Any]) -> dict[str, Any]:
    """A ``.pyvt`` document reshaped as a session document (ids are the
    list indices) so one loader builds the graph."""
    nodes = []
    for index, entry in enumerate(doc.get("nodes") or []):
        nodes.append({"id": index, **entry})
    groups = []
    for index, entry in enumerate(doc.get("groups") or []):
        groups.append({"id": index, **entry})
    return {
        "version": doc.get("version"),
        "nodes": nodes,
        "edges": doc.get("edges") or [],
        "groups": groups,
        "notes": [],
        "camera": None,
        "plotter": None,
    }


def load_document(path: str | Path) -> LayoutDoc:
    """Read a ``.pyv`` / ``.pyvt`` file into a :class:`LayoutDoc`.

    Card sizes come from the live graph (visible inputs per node,
    boundary ports per group).
    """
    from .nodes.plotter import PlotterNode
    from .session import graph_from_document, read_session_document

    source = Path(path)
    if source.suffix == ".pyvt":
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise RelayoutError(f"{source}: top level must be a mapping")
        doc = _template_as_session(raw)
    else:
        doc = read_session_document(source)
    graph = graph_from_document(doc, source=source)

    nodes: dict[int, LNode] = {}
    for node in graph.nodes():
        plotter = isinstance(node, PlotterNode)
        input_side, output_side = ("left", "right")
        if not plotter:
            input_side, output_side = node.input_side, node.output_side
        left = right = 0
        overrides = {} if plotter else dict(node.port_sides)
        for name in graph.visible_inputs(node.id):
            side = overrides.get(name, input_side)
            left += 1 if side == "left" else 0
            right += 1 if side == "right" else 0
        if node.output_kind() is not None:
            left += 1 if output_side == "left" else 0
            right += 1 if output_side == "right" else 0
        width, height = card_size(max(left, right), plotter)
        nodes[node.id] = LNode(
            id=node.id,
            title=node.title,
            width=width,
            height=height,
            input_side=input_side,
            output_side=output_side,
            position=(float(node.position[0]), float(node.position[1])),
            port_sides=overrides,
        )
    groups: dict[int, LGroup] = {}
    for group in graph.groups():
        groups[group.id] = LGroup(
            id=group.id,
            name=group.name,
            members=tuple(sorted(group.members)),
            parent=group.parent,
            collapsed=group.collapsed,
            input_side=group.input_side,
            output_side=group.output_side,
            card_height=group_card_size(_group_card_rows(graph, group))[1],
        )
    edges = [
        LEdge(e.src, e.dst, e.src_port is not None, e.port) for e in graph.data_edges()
    ]
    notes = [
        (float(n["position"][0]), float(n["position"][1]))
        for n in doc["notes"]
        if "position" in n
    ]
    order = [int(entry["id"]) for entry in doc["nodes"]]
    return LayoutDoc(nodes, edges, groups, notes, order)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Unit:
    """One placeable thing at a level: a node card or a whole group."""

    key: tuple[str, int]
    width: float
    height: float
    input_side: str
    output_side: str
    is_group: bool
    #: Node positions relative to the unit's top-left (a node unit: its
    #: own id at (0, 0)).
    nodes: dict[int, tuple[float, float]]

    @property
    def rows(self) -> int:
        return max(1, math.ceil((self.height + ROW_GAP) / ROW_PITCH))


def _floor10(value: float) -> int:
    return int(math.floor(value / GRID) * GRID)


def _ceil10(value: float) -> int:
    return int(math.ceil(value / GRID) * GRID)


def _node_unit(doc: LayoutDoc, nid: int) -> _Unit:
    node = doc.nodes[nid]
    return _Unit(
        ("n", nid), node.width, node.height, node.input_side, node.output_side,
        False, {nid: (0.0, 0.0)},
    )


def _group_unit(doc: LayoutDoc, gid: int) -> _Unit:
    group = doc.groups[gid]
    units = [_node_unit(doc, m) for m in sorted(group.members)]
    units += [_group_unit(doc, c) for c in doc.children_of(gid)]
    slots, _ = _layout_level(doc, units)
    pos: dict[int, tuple[float, float]] = {}
    for unit, (ux, uy) in zip(units, slots):
        for nid, (nx, ny) in unit.nodes.items():
            pos[nid] = (ux + nx + MEMBER_OFFSET[0], uy + ny + MEMBER_OFFSET[1])
    frame = _frame_rect(doc, gid, pos)
    card = _card_rect(doc, gid, pos)
    x0, y0, x1, y1 = _union([frame, card])
    shift = (_floor10(x0), _floor10(y0))
    return _Unit(
        ("g", gid),
        x1 - shift[0],
        y1 - shift[1],
        group.input_side,
        group.output_side,
        True,
        {nid: (x - shift[0], y - shift[1]) for nid, (x, y) in pos.items()},
    )


def _unit_of(doc: LayoutDoc, units: Sequence[_Unit]) -> dict[int, int]:
    """Node id -> index of the unit (at this level) that holds it."""
    out: dict[int, int] = {}
    for index, unit in enumerate(units):
        for nid in unit.nodes:
            out[nid] = index
    return out


def _layout_level(
    doc: LayoutDoc, units: Sequence[_Unit]
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    """Place ``units`` on the grid; return each one's top-left and the
    total extent.  The minimum corner is (0, 0)."""
    n = len(units)
    if n == 0:
        return [], (0.0, 0.0)
    owner = _unit_of(doc, units)

    vertical: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
    horizontal: set[tuple[int, int]] = set()
    for edge in doc.edges:
        if edge.event or edge.src not in owner or edge.dst not in owner:
            continue
        a, b = owner[edge.src], owner[edge.dst]
        if a == b:
            continue
        dst = units[b] if units[b].is_group else doc.nodes[edge.dst]
        if edge_kind(units[a], dst, port=edge.port) == "vertical":
            step = 1 if units[a].output_side == "bottom" else -1
            vertical[a].append((b, step))
            vertical[b].append((a, -step))
        else:
            horizontal.add((a, b))

    # Vertical chains: members share a column, stacked in flow order.
    chain_of: dict[int, int] = {}
    offset: dict[int, int] = {}
    chains: dict[int, list[int]] = {}
    for root in range(n):
        if root in chain_of:
            continue
        chain_of[root] = root
        offset[root] = 0
        queue = [root]
        while queue:
            cur = queue.pop(0)
            for other, step in sorted(vertical[cur]):
                if other not in chain_of:
                    chain_of[other] = root
                    offset[other] = offset[cur] + step
                    queue.append(other)
        chains[root] = []
    for i in range(n):
        chains[chain_of[i]].append(i)
    for members in chains.values():
        members.sort(key=lambda i: (offset[i], i))

    chain_edges: dict[int, set[int]] = {c: set() for c in chains}
    for a, b in sorted(horizontal):
        ca, cb = chain_of[a], chain_of[b]
        if ca != cb:
            chain_edges[ca].add(cb)

    # Topological order, dropping back edges.
    state: dict[int, int] = {}
    post: list[int] = []
    dropped: set[tuple[int, int]] = set()

    def visit(c: int) -> None:
        state[c] = 1
        for d in sorted(chain_edges[c]):
            if state.get(d) == 1:
                dropped.add((c, d))
            elif d not in state:
                visit(d)
        state[c] = 2
        post.append(c)

    for c in sorted(chains):
        if c not in state:
            visit(c)
    order = list(reversed(post))
    column: dict[int, int] = {c: 0 for c in chains}
    for c in order:
        for d in chain_edges[c]:
            if (c, d) not in dropped:
                column[d] = max(column[d], column[c] + 1)

    # Rows: left to right, aligned with feeders, groups last.
    chain_rows = {
        c: sum(units[i].rows for i in members) for c, members in chains.items()
    }
    row_off: dict[int, int] = {}
    for members in chains.values():
        acc = 0
        for i in members:
            row_off[i] = acc
            acc += units[i].rows
    incoming: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n)}
    for a, b in horizontal:
        if (chain_of[a], chain_of[b]) not in dropped and chain_of[a] != chain_of[b]:
            incoming[b].append((a, b))

    row: dict[int, int] = {}
    for col in sorted(set(column.values())):
        in_col = [c for c in chains if column[c] == col]

        def desired(c: int) -> int:
            targets = [
                row[a] - row_off[b]
                for i in chains[c]
                for a, b in incoming[i]
                if a in row
            ]
            if not targets:
                return 0
            return max(0, int(round(sum(targets) / len(targets))))

        has_group = {c: any(units[i].is_group for i in chains[c]) for c in in_col}
        want = {c: desired(c) for c in in_col}
        in_col.sort(key=lambda c: (has_group[c], want[c], c))
        free = 0
        for c in in_col:
            start = max(free, want[c])
            for i in chains[c]:
                row[i] = start + row_off[i]
            free = start + chain_rows[c]

    width_of: dict[int, float] = {}
    for i in range(n):
        width_of[column[chain_of[i]]] = max(
            width_of.get(column[chain_of[i]], 0.0), units[i].width
        )
    col_x: dict[int, int] = {}
    x = 0
    for col in range(max(width_of) + 1):
        col_x[col] = x
        x += max(COL_PITCH, _ceil10(width_of.get(col, 0.0) + COL_GAP))

    slots = [(float(col_x[column[chain_of[i]]]), float(row[i] * ROW_PITCH)) for i in range(n)]
    extent = _union(
        (sx, sy, sx + u.width, sy + u.height) for (sx, sy), u in zip(slots, units)
    )
    return slots, (extent[2], extent[3])


def layout_document(doc: LayoutDoc) -> dict[int, tuple[int, int]]:
    """Node id -> ``(x, y)`` for the block layout of ``doc``.

    Deterministic: the same document always yields the same positions.
    """
    units = [_node_unit(doc, nid) for nid in doc.top_nodes()]
    units += [_group_unit(doc, gid) for gid in doc.children_of(None)]
    slots, _ = _layout_level(doc, units)
    pos: dict[int, tuple[float, float]] = {}
    for unit, (ux, uy) in zip(units, slots):
        for nid, (nx, ny) in unit.nodes.items():
            pos[nid] = (ux + nx, uy + ny)
    if not pos:
        return {}
    x0, y0, _, _ = _union(_top_unit_rects(doc, pos))
    shift = (_floor10(x0), _floor10(y0))
    return {
        nid: (int(x - shift[0]), int(y - shift[1])) for nid, (x, y) in pos.items()
    }


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


def _top_unit_rects(
    doc: LayoutDoc, pos: dict[int, tuple[float, float]]
) -> list[Rect]:
    """Rects of the top-level units: node cards and expanded group
    frames."""
    rects = [_node_rect(doc, nid, pos) for nid in doc.top_nodes()]
    rects += [_frame_rect(doc, gid, pos) for gid in doc.children_of(None)]
    return rects


def check_document(
    doc: LayoutDoc, positions: dict[int, tuple[float, float]] | None = None
) -> list[str]:
    """Layout violations of ``doc`` (at ``positions``, default the saved
    ones); an empty list means clean.

    Checks sibling overlap with every group expanded, sibling overlap
    with each group collapsed, grid alignment, no negative unit corner
    (cards and expanded frames; :func:`layout_document` puts the minimum
    at (0, 0)), y >= 0 for every unit, and clearance of every unit
    under every free note.
    """
    pos = dict(positions) if positions is not None else doc.positions()
    problems: list[str] = []

    for nid, (x, y) in sorted(pos.items()):
        if x != int(x) or y != int(y) or int(x) % GRID or int(y) % GRID:
            problems.append(f"node {nid} ({doc.nodes[nid].title}): off-grid position {x, y}")
    if pos:
        x0, y0, _, _ = _union(_top_unit_rects(doc, pos))
        if x0 < 0 or y0 < 0:
            problems.append(f"minimum unit corner {(x0, y0)} is negative")
        for gid in sorted(doc.groups):
            if _frame_rect(doc, gid, pos)[1] < 0:
                problems.append(f"group {gid} ({doc.groups[gid].name}): frame y < 0")
        for nid in sorted(pos):
            if pos[nid][1] < 0:
                problems.append(f"node {nid} ({doc.nodes[nid].title}): y < 0")

    def title(nid: int) -> str:
        return f"node {nid} ({doc.nodes[nid].title})"

    def level(parent: int | None, label: str) -> None:
        nodes = (
            doc.top_nodes() if parent is None else sorted(doc.groups[parent].members)
        )
        kids = doc.children_of(parent)
        items: list[tuple[str, Rect, Rect | None]] = []
        for nid in nodes:
            rect = _node_rect(doc, nid, pos)
            items.append((title(nid), rect, None))
        for gid in kids:
            name = f"group {gid} ({doc.groups[gid].name})"
            items.append(
                (name, _frame_rect(doc, gid, pos), _card_rect(doc, gid, pos))
            )
        for i, (name_a, frame_a, card_a) in enumerate(items):
            for name_b, frame_b, card_b in items[i + 1:]:
                if _intersects(frame_a, frame_b):
                    problems.append(f"{label}{name_a} overlaps {name_b} (expanded)")
                    continue
                if card_a is not None and _intersects(card_a, frame_b):
                    problems.append(f"{label}collapsed {name_a} overlaps {name_b}")
                elif card_b is not None and _intersects(card_b, frame_a):
                    problems.append(f"{label}collapsed {name_b} overlaps {name_a}")
                elif (
                    card_a is not None
                    and card_b is not None
                    and _intersects(card_a, card_b)
                ):
                    problems.append(f"{label}collapsed {name_a} overlaps collapsed {name_b}")
        for gid in kids:
            level(gid, f"in {doc.groups[gid].name!r}: ")

    level(None, "")

    for nx, ny in doc.notes:
        if ny > NOTE_TOP:
            problems.append(f"free note at {(nx, ny)} starts below y = {NOTE_TOP}")
        note_rect = (nx, ny, nx + NOTE_SIZE[0], ny + NOTE_SIZE[1])
        for nid in sorted(pos):
            if _intersects(note_rect, _node_rect(doc, nid, pos)):
                problems.append(f"{title(nid)} intersects the free note at {(nx, ny)}")
        for gid in sorted(doc.groups):
            if _intersects(note_rect, _frame_rect(doc, gid, pos)):
                problems.append(
                    f"group {gid} ({doc.groups[gid].name}) frame intersects the "
                    f"free note at {(nx, ny)}"
                )
    return problems


def fill_ratio(
    doc: LayoutDoc, positions: dict[int, tuple[float, float]] | None = None
) -> float:
    """Sum of the top-level unit areas (group frames expanded) over the
    bounding box of those units; 1.0 for an empty document."""
    pos = dict(positions) if positions is not None else doc.positions()
    rects = [_node_rect(doc, nid, pos) for nid in doc.top_nodes()]
    rects += [_frame_rect(doc, gid, pos) for gid in doc.children_of(None)]
    if not rects:
        return 1.0
    x0, y0, x1, y1 = _union(rects)
    area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)
    box = (x1 - x0) * (y1 - y0)
    return area / box if box else 1.0


def pair_positions(
    solved: dict[int, tuple[float, float]], starter: LayoutDoc
) -> dict[int, tuple[int, int]]:
    """Positions for ``starter``'s nodes copied from ``solved`` by node id.

    Raises
    ------
    RelayoutError
        If the starter holds a node id the solved file lacks.
    """
    missing = sorted(set(starter.nodes) - set(solved))
    if missing:
        raise RelayoutError(f"starter node ids {missing} are not in the solved file")
    return {nid: (int(solved[nid][0]), int(solved[nid][1])) for nid in starter.nodes}


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

_POSITION_LINE = re.compile(r"^(  position: )\[[^\]\n]*\]([ \t]*)$")
_SECTION_LINE = re.compile(r"^([A-Za-z_][\w-]*):")


def rewrite_positions(
    path: str | Path,
    positions: dict[int, tuple[float, float]],
    order: Sequence[int],
) -> None:
    """Replace each node's ``position:`` line in ``path`` by text
    substitution, leaving every other byte untouched.

    ``order`` is the node ids in file order.  Only lines in the
    top-level ``nodes:`` section count; their number must equal
    ``len(order)``.

    Raises
    ------
    RelayoutError
        If the file's position lines do not match ``order`` (nothing is
        written).
    """
    source = Path(path)
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    section = None
    hits: list[int] = []
    for index, raw in enumerate(lines):
        line = raw.rstrip("\r\n")
        match = _SECTION_LINE.match(line)
        if match:
            section = match.group(1)
            continue
        if section == "nodes" and _POSITION_LINE.match(line):
            hits.append(index)
    if len(hits) != len(order):
        raise RelayoutError(
            f"{source}: found {len(hits)} node position lines, expected {len(order)}"
        )
    for index, nid in zip(hits, order):
        x, y = positions[nid]
        raw = lines[index]
        tail = raw[len(raw.rstrip("\r\n")):]
        match = _POSITION_LINE.match(raw.rstrip("\r\n"))
        assert match is not None
        lines[index] = f"{match.group(1)}[{int(x)}, {int(y)}]{match.group(2)}{tail}"
    source.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# SVG preview
# ---------------------------------------------------------------------------


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _anchor(rect: Rect, side: str) -> tuple[float, float]:
    x0, y0, x1, y1 = rect
    return {
        "left": (x0, (y0 + y1) / 2),
        "right": (x1, (y0 + y1) / 2),
        "top": ((x0 + x1) / 2, y0),
        "bottom": ((x0 + x1) / 2, y1),
    }[side]


def render_svg(
    doc: LayoutDoc, positions: dict[int, tuple[float, float]] | None = None
) -> str:
    """An SVG preview: node cards, collapsed group cards, dashed
    expanded frames (always drawn), free-note reserves and straight
    edges."""
    pos = dict(positions) if positions is not None else doc.positions()
    out: list[str] = []
    rects: list[Rect] = []

    for gid in sorted(doc.groups):
        frame = _frame_rect(doc, gid, pos)
        rects.append(frame)
        out.append(
            f'<rect x="{frame[0]}" y="{frame[1]}" width="{frame[2] - frame[0]}" '
            f'height="{frame[3] - frame[1]}" rx="10" fill="none" stroke="#c2975a" '
            f'stroke-width="2" stroke-dasharray="8 6"/>'
            f'<text x="{frame[0] + 10}" y="{frame[1] + 20}" font-size="14" '
            f'fill="#c2975a">{_esc(doc.groups[gid].name)}</text>'
        )
    for nx, ny in doc.notes:
        note = (nx, ny, nx + NOTE_SIZE[0], ny + NOTE_SIZE[1])
        rects.append(note)
        out.append(
            f'<rect x="{note[0]}" y="{note[1]}" width="{NOTE_SIZE[0]}" '
            f'height="{NOTE_SIZE[1]}" fill="#eee" stroke="#bbb"/>'
            f'<text x="{note[0] + 8}" y="{note[1] + 20}" font-size="14" fill="#999">note</text>'
        )
    edges: list[str] = []
    for edge in doc.edges:
        a = _node_rect(doc, edge.src, pos)
        b = _node_rect(doc, edge.dst, pos)
        p = _anchor(a, doc.nodes[edge.src].output_side)
        dst_node = doc.nodes[edge.dst]
        q = _anchor(
            b,
            dst_node.effective_input_side(edge.port)
            if edge.port is not None
            else dst_node.input_side,
        )
        dash = ' stroke-dasharray="3 4"' if edge.event else ""
        edges.append(
            f'<line x1="{p[0]}" y1="{p[1]}" x2="{q[0]}" y2="{q[1]}" '
            f'stroke="#557" stroke-width="2"{dash}/>'
        )
    for nid in sorted(doc.nodes):
        rect = _node_rect(doc, nid, pos)
        rects.append(rect)
        node = doc.nodes[nid]
        if node.width == node.height == PLOTTER_DIAMETER:
            cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
            out.append(
                f'<circle cx="{cx}" cy="{cy}" r="{PLOTTER_DIAMETER / 2}" '
                f'fill="#dde" stroke="#446"/>'
                f'<text x="{cx}" y="{cy + 5}" font-size="14" text-anchor="middle">'
                f"{_esc(node.title[:14])}</text>"
            )
        else:
            out.append(
                f'<rect x="{rect[0]}" y="{rect[1]}" width="{node.width}" '
                f'height="{node.height}" rx="6" fill="#fff" stroke="#446"/>'
                f'<text x="{rect[0] + 8}" y="{rect[1] + 18}" font-size="14">'
                f"{_esc(node.title[:22])}</text>"
                f'<text x="{rect[0] + 8}" y="{rect[1] + node.height - 6}" '
                f'font-size="10" fill="#889">#{nid}</text>'
            )
    for gid in sorted(doc.groups):
        card = _card_rect(doc, gid, pos)
        out.append(
            f'<rect x="{card[0]}" y="{card[1]}" width="{card[2] - card[0]}" '
            f'height="{card[3] - card[1]}" rx="6" fill="#c2975a" fill-opacity="0.25" '
            f'stroke="#a07030" stroke-width="2"/>'
            f'<text x="{card[0] + 8}" y="{card[1] + 18}" font-size="12" '
            f'fill="#a07030">[collapsed] {_esc(doc.groups[gid].name[:18])}</text>'
        )
    if rects:
        x0, y0, x1, y1 = _union(rects)
    else:
        x0 = y0 = x1 = y1 = 0
    margin = 30
    vx, vy = x0 - margin, y0 - margin
    vw, vh = x1 - x0 + 2 * margin, y1 - y0 + 2 * margin
    body = "".join(edges) + "".join(out)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx} {vy} {vw} {vh}" '
        f'width="{vw / 2}" height="{vh / 2}" font-family="sans-serif">'
        f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" fill="#fafafa"/>{body}</svg>\n'
    )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m _pva.relayout",
        description="Block-layout session and template files.",
    )
    parser.add_argument("files", nargs="+", metavar="FILE")
    parser.add_argument("--check", action="store_true", help="report violations of the saved layout")
    parser.add_argument("--write", action="store_true", help="rewrite node positions in place")
    parser.add_argument("--svg", metavar="DIR", help="write one SVG per file")
    parser.add_argument(
        "--pair-starter",
        metavar="STARTER",
        help="copy the (single) FILE's laid-out positions by node id onto STARTER",
    )
    return parser


def _svg_name(path: Path) -> str:
    return re.sub(r"[^\w.-]+", "_", f"{path.parent.name}__{path.stem}") + ".svg"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status (1 when ``--check``
    finds a violation)."""
    args = _parser().parse_args(argv)
    if args.pair_starter and len(args.files) != 1:
        print("--pair-starter takes exactly one FILE (the solved file)", file=sys.stderr)
        return 2
    svg_dir = Path(args.svg) if args.svg else None
    if svg_dir is not None:
        svg_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for name in args.files:
        path = Path(name)
        doc = load_document(path)
        if args.check:
            problems = check_document(doc)
            ratio = fill_ratio(doc)
            xs = len({x for x, _ in doc.positions().values()})
            ys = len({y for _, y in doc.positions().values()})
            print(f"{path}: violations={len(problems)} fill={ratio:.2f} cols={xs} rows={ys}")
            for problem in problems:
                print(f"  {problem}")
            failed = failed or bool(problems)
        if args.write or args.pair_starter or (svg_dir and not args.check):
            positions = layout_document(doc)
        else:
            positions = None
        if args.write and positions is not None:
            rewrite_positions(path, positions, doc.order)
        if args.pair_starter and positions is not None:
            starter_path = Path(args.pair_starter)
            starter = load_document(starter_path)
            paired = pair_positions(positions, starter)
            if args.write:
                rewrite_positions(starter_path, paired, starter.order)
            if svg_dir is not None:
                (svg_dir / _svg_name(starter_path)).write_text(
                    render_svg(starter, paired), encoding="utf-8"
                )
        if svg_dir is not None:
            shown = positions if positions is not None else doc.positions()
            (svg_dir / _svg_name(path)).write_text(
                render_svg(doc, shown), encoding="utf-8"
            )
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
