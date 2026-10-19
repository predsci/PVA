"""Pure geometry for a node card's body/toggle-strip/payload stack
(SCHEMA, "Node representation"): no ``QGraphicsItem`` is involved and
only the style tables are read.

Kept separate from :mod:`.node_item` so the vertical layout math
:class:`~.node_item.NodeItem` paints from is headless-testable, mirroring
the ``grouping.py`` / ``group_item.py`` split for group cards (whose own,
unrelated ``CardLayout`` / ``card_layout`` describe a collapsed group
card's geometry instead).

A card stacks, top to bottom: the title band, the port body, a **toggle
strip** carrying the centerc expand/collapse chevron -- always reserved,
so a payload's arrival never resizes a collapsed card, though the
chevron itself only draws once the node has ever produced a describable
payload -- and, expanded only, the nested payload box with a gap above
and below.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from dataclasses import dataclass

from ..style import APP, METRICS

__all__ = [
    "CardLayout",
    "body_height",
    "payload_box_height",
    "component_offset",
    "card_layout",
    "port_positions",
    "port_positions_by_side",
    "side_normal",
    "elbow_points",
    "ElbowRoute",
    "elbow_route",
    "interior_segments",
    "shift_segment",
    "insert_waypoint",
    "remove_waypoint",
    "segments_intersect",
    "polyline_crosses",
    "snap_value",
    "snap_point",
    "grid_snap",
]

#: The four legal port-placement sides, and each one's outward unit
#: normal (``(nx, ny)``, scene-local: +x right, +y down) -- an edge's
#: cubic-tangent direction leaves an anchor along its own side's
#: normal (:mod:`.edge_item`'s :func:`~.edge_item.cubic_path`).
_SIDE_NORMALS: dict[str, tuple[float, float]] = {
    "left": (-1.0, 0.0),
    "top": (0.0, -1.0),
    "right": (1.0, 0.0),
    "bottom": (0.0, 1.0),
}


@dataclass(frozen=True)
class CardLayout:
    """One card's vertical geometry, in card-local coordinates (title
    band at the top).

    Parameters
    ----------
    title_h : float
        The title band's height.
    body_h : float
        The port body's height (:func:`body_height`).
    payload_gap : float
        The gap above and below the payload box; ``0`` when the box is
        not drawn (collapsed, or no payload).
    box_h : float
        The nested payload box's height (:func:`payload_box_height`);
        ``0`` when not drawn.
    toggle_h : float
        The toggle strip's height -- always reserved, so a payload's
        arrival never resizes a collapsed card.
    """

    title_h: float
    body_h: float
    payload_gap: float
    box_h: float
    toggle_h: float

    @property
    def payload_area_h(self) -> float:
        """The payload box plus its surrounding gap (``0`` when the box
        is not drawn -- the factory zeroes ``payload_gap`` alongside
        ``box_h`` in that case)."""
        return 2 * self.payload_gap + self.box_h

    @property
    def toggle_top(self) -> float:
        """The toggle strip's top y (directly below the port body)."""
        return self.title_h + self.body_h

    @property
    def box_top(self) -> float:
        """The payload box's top y (below the toggle strip and its
        leading gap)."""
        return self.title_h + self.body_h + self.toggle_h + self.payload_gap

    @property
    def height(self) -> float:
        """The card's total height."""
        return self.toggle_top + self.toggle_h + self.payload_area_h


def body_height(n_ports: int, metrics: Mapping[str, float]) -> float:
    """The port body's height: one ``port_slot`` per input port, floored
    at ``body_min_h`` (mirrors the pre-B1 ``NodeItem._body_h``)."""
    return max(float(metrics["body_min_h"]), n_ports * float(metrics["port_slot"]))


def payload_box_height(n_components: int, metrics: Mapping[str, float]) -> float:
    """The nested payload box's height for ``n_components`` component
    rows (``0`` for a primitive payload, which has none): the header
    line plus one ``component_h + component_gap`` step per component
    (a trailing gap below the last row matches the ones between rows),
    inset ``payload_inset`` on top and bottom."""
    return (
        2 * float(metrics["payload_inset"])
        + float(metrics["payload_header_h"])
        + n_components
        * (float(metrics["component_h"]) + float(metrics["component_gap"]))
    )


def component_offset(i: int, metrics: Mapping[str, float]) -> float:
    """The ``i``-th component row's top y, relative to the payload box's
    *header* origin (``box_top + payload_inset``) -- the header itself
    occupies the first ``payload_header_h`` of that span."""
    return float(metrics["payload_header_h"]) + i * (
        float(metrics["component_h"]) + float(metrics["component_gap"])
    )


def card_layout(
    n_ports: int,
    n_components: int,
    *,
    expanded: bool,
    has_payload: bool,
    metrics: Mapping[str, float],
) -> CardLayout:
    """The full card layout for a node with ``n_ports`` input ports.

    The toggle strip's height is always reserved, whether or not the
    node has a describable payload -- only the chevron glyph it may
    carry depends on ``has_payload`` (:class:`~.node_item.NodeItem`
    paints it conditionally).  ``n_components`` and ``expanded`` only
    matter when ``has_payload``: the payload box (and its surrounding
    gap) draws only while expanded.
    """
    body_h = body_height(n_ports, metrics)
    if expanded and has_payload:
        box_h = payload_box_height(n_components, metrics)
        gap = float(metrics["payload_gap"])
    else:
        box_h = 0.0
        gap = 0.0
    toggle_h = float(metrics["toggle_h"])
    return CardLayout(float(metrics["title_h"]), body_h, gap, box_h, toggle_h)


def side_normal(side: str) -> tuple[float, float]:
    """The outward unit normal for a port placement side.

    Raises
    ------
    ValueError
        If ``side`` is not one of ``"left"`` / ``"top"`` / ``"right"`` /
        ``"bottom"``.
    """
    try:
        return _SIDE_NORMALS[side]
    except KeyError:
        raise ValueError(
            f"unknown port side {side!r}; expected one of {tuple(_SIDE_NORMALS)}"
        ) from None


def port_positions(
    n_inputs: int,
    input_side: str,
    output_side: str,
    body_h: float,
    card_h: float,
    metrics: Mapping[str, float],
) -> tuple[tuple[tuple[float, float], ...], tuple[float, float]]:
    """Every input dot's position plus the output dot's position, for a
    card whose inputs sit on ``input_side`` and whose output sits on
    ``output_side`` (any of the four sides, for either kind).

    When inputs and the output share a side, the inputs come first (in
    their declared order) and the output is last -- top-to-bottom on
    ``"left"``/``"right"``, left-to-right on ``"top"``/``"bottom"``.

    - **left/right**: spread vertically over the port body (``n <= 1``
      on that side -> the body's vertical centerc, ``title_h + body_h /
      2``; else ``title_h + port_slot / 2 + i * port_slot`` -- exactly
      the ``NodeItem._port_y`` rule, ``i`` counting
      across every port sharing the side).  ``x`` is ``0`` (left) or
      ``node_width`` (right).
    - **top/bottom**: spread horizontally, centerc on ``node_width /
      2``, with spacing ``min(port_slot, (node_width - 2 * pad) / n)``
      (``n`` = the side's total port count) so a busy side still fits
      within the card's width.  ``y`` is ``0`` (top) or ``card_h``
      (bottom).

    Parameters
    ----------
    n_inputs : int
        The number of input ports (in declared order).
    input_side, output_side : str
        Each port kind's placement side.
    body_h : float
        The port body's height (:func:`body_height`, already sized for
        the busiest side -- see ``NodeItem._body_h``).
    card_h : float
        The card's total height (for a bottom-side placement).
    metrics : Mapping
        The metrics table (``node_width`` / ``pad`` / ``port_slot`` /
        ``title_h``).

    Returns
    -------
    (input_positions, output_position)
        ``input_positions`` is an ``n_inputs``-tuple of ``(x, y)``
        pairs, in input order; ``output_position`` is the output dot's
        single ``(x, y)``.

    Raises
    ------
    ValueError
        If ``input_side`` or ``output_side`` is not a legal side.
    """
    for side in (input_side, output_side):
        if side not in _SIDE_NORMALS:
            raise ValueError(
                f"unknown port side {side!r}; expected one of {tuple(_SIDE_NORMALS)}"
            )
    names = [f"i{i}" for i in range(n_inputs)]
    placed = port_positions_by_side(
        {
            side: [
                *(name for name in names if side == input_side),
                *(["out"] if side == output_side else []),
            ]
            for side in _SIDE_NORMALS
        },
        body_h,
        card_h,
        metrics,
    )
    return tuple(placed[name] for name in names), placed["out"]


def port_positions_by_side(
    sides: Mapping[str, Sequence[str]],
    body_h: float,
    card_h: float,
    metrics: Mapping[str, float],
) -> dict[str, tuple[float, float]]:
    """Every port dot's position, given the ordered port names on each
    side (``sides[side]`` lists the ports sitting on ``side``, top to
    bottom on ``"left"``/``"right"``, left to right on ``"top"``/
    ``"bottom"``).  The slot math is that of :func:`port_positions`.

    Parameters
    ----------
    sides : Mapping of str to sequence of str
        Port names per side; a missing side holds none.  Every name
        must be unique across the mapping.
    body_h, card_h : float
        The port body's and the card's total height.
    metrics : Mapping
        The metrics table.

    Returns
    -------
    dict of str to (float, float)
        Each port name's ``(x, y)``.

    Raises
    ------
    ValueError
        If a key of ``sides`` is not a legal side.
    """
    for side in sides:
        if side not in _SIDE_NORMALS:
            raise ValueError(
                f"unknown port side {side!r}; expected one of {tuple(_SIDE_NORMALS)}"
            )

    node_width = float(metrics["node_width"])
    pad = float(metrics["pad"])
    port_slot = float(metrics["port_slot"])
    title_h = float(metrics["title_h"])

    out: dict[str, tuple[float, float]] = {}
    for side, names in sides.items():
        n = len(names)
        if n == 0:
            continue
        if side in ("left", "right"):
            x = 0.0 if side == "left" else node_width
            for slot, name in enumerate(names):
                y = (
                    title_h + body_h / 2
                    if n <= 1
                    else title_h + port_slot / 2 + slot * port_slot
                )
                out[name] = (x, y)
        else:  # top or bottom
            y = 0.0 if side == "top" else card_h
            spacing = min(port_slot, (node_width - 2 * pad) / n)
            for slot, name in enumerate(names):
                out[name] = (node_width / 2 + (slot - (n - 1) / 2) * spacing, y)
    return out


def _is_collinear(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> bool:
    """True when ``b`` sits on the straight line through ``a`` and
    ``c`` (a zero cross product) -- an orthogonal-route waypoint that
    adds no turn."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) == 0.0


Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class ElbowRoute:
    """An angled route's polyline with its stub ends marked.

    ``points`` runs ``p1 ... p2`` with consecutive duplicates dropped
    and every collinear point dropped *except* the two stub ends;
    ``a1`` / ``a2`` index the points where the legs leave ``p1`` and
    arrive at ``p2``.  The segments from ``a1`` to ``a2`` are the ones a
    user may drag.
    """

    points: tuple[Point, ...]
    a1: int
    a2: int


def _bend(a: Point, w: Point, horizontal: bool) -> Point:
    """The corner joining stub end ``a`` and waypoint ``w`` so the leg
    touching ``a`` runs along the port's own axis (it coincides with
    ``a`` or ``w`` when they already share that axis)."""
    return (w[0], a[1]) if horizontal else (a[0], w[1])


def _stub_ends(
    p1: Point, n1: Point, p2: Point, n2: Point, stub: float
) -> tuple[Point, Point]:
    return (
        (p1[0] + n1[0] * stub, p1[1] + n1[1] * stub),
        (p2[0] + n2[0] * stub, p2[1] + n2[1] * stub),
    )


def _auto_mids(a1: Point, a2: Point, h1: bool, h2: bool) -> list[Point]:
    """The automatic route's corners between the two stub ends."""
    if h1 and h2:
        mx = (a1[0] + a2[0]) / 2.0
        return [(mx, a1[1]), (mx, a2[1])]
    if not h1 and not h2:
        my = (a1[1] + a2[1]) / 2.0
        return [(a1[0], my), (a2[0], my)]
    if h1 and not h2:
        return [(a2[0], a1[1])]
    return [(a1[0], a2[1])]  # vertical n1, horizontal n2


def _waypoint_mids(
    a1: Point,
    a2: Point,
    h1: bool,
    h2: bool,
    waypoints: Sequence[Point],
) -> list[Point]:
    """The corners between the stub ends for a user route: a bend onto
    the port's axis, the waypoints (an orthogonal corner between any two
    that are not axis-aligned), and a bend onto the arriving axis."""
    first, last = waypoints[0], waypoints[-1]
    mids: list[Point] = [_bend(a1, first, h1)]
    for prev, point in zip(waypoints, waypoints[1:], strict=False):
        mids.append(prev)
        if prev[0] != point[0] and prev[1] != point[1]:
            mids.append((point[0], prev[1]))
    mids.append(last)
    mids.append(_bend(a2, last, h2))
    return mids


def elbow_route(
    p1: Point,
    n1: Point,
    p2: Point,
    n2: Point,
    stub: float,
    waypoints: Sequence[Point] = (),
) -> ElbowRoute:
    """The angled route as an :class:`ElbowRoute` (see
    :func:`elbow_points` for the geometry)."""
    a1, a2 = _stub_ends(p1, n1, p2, n2, stub)
    h1 = n1[0] != 0.0
    h2 = n2[0] != 0.0
    if waypoints:
        mids = _waypoint_mids(a1, a2, h1, h2, waypoints)
    else:
        mids = _auto_mids(a1, a2, h1, h2)

    sequence: list[tuple[Point, set[str]]] = []
    for point, tags in (
        (p1, set()),
        (a1, {"a1"}),
        *((m, set()) for m in mids),
        (a2, {"a2"}),
        (p2, set()),
    ):
        if sequence and point == sequence[-1][0]:
            sequence[-1][1].update(tags)
        else:
            sequence.append((point, set(tags)))
    i = 1
    while i < len(sequence) - 1:
        if not sequence[i][1] and _is_collinear(
            sequence[i - 1][0], sequence[i][0], sequence[i + 1][0]
        ):
            del sequence[i]
        else:
            i += 1
    points = tuple(point for point, _ in sequence)
    a1_index = next(k for k, (_, tags) in enumerate(sequence) if "a1" in tags)
    a2_index = next(k for k, (_, tags) in enumerate(sequence) if "a2" in tags)
    return ElbowRoute(points, a1_index, a2_index)


def elbow_points(
    p1: Point,
    n1: Point,
    p2: Point,
    n2: Point,
    stub: float,
    waypoints: Sequence[Point] = (),
) -> list[Point]:
    """The angled (orthogonal, draw.io-style) route's waypoints, pure
    tuples -- the Qt-free geometry :func:`~.edge_item.elbow_path` turns
    into a :class:`~PySide6.QtGui.QPainterPath`.

    ``n1`` / ``n2`` are each endpoint's outward unit normal (``n2``
    points *away* from the destination, same contract as
    :func:`~.edge_item.cubic_path`).  The route leaves each endpoint
    along its own normal for ``stub`` scene units (``a1`` / ``a2``).
    With no ``waypoints`` it then turns toward the other stub -- by
    normal orientation (``nx != 0`` is horizontal):

    - both horizontal: one vertical jog at the horizontal midpoint
      between the two stubs.
    - both vertical: one horizontal jog at the vertical midpoint.
    - one horizontal, one vertical: a single corner.

    With ``waypoints`` (absolute scene points, in order from the source
    side) the route runs ``a1``, one corner so the first leg leaves
    along the port's own axis, the waypoints, one corner so the last
    leg arrives along the destination port's axis, then ``a2``.

    The full polyline (``p1, a1, ..., a2, p2``) has every consecutive
    duplicate and every collinear middle point dropped -- a degenerate
    stub (or an already-aligned pair) never leaves a zero-length or
    redundant leg for :func:`~.edge_item.elbow_path` to round.
    """
    route = elbow_route(p1, n1, p2, n2, stub, waypoints)
    out = list(route.points)
    i = 1
    while i < len(out) - 1:
        if _is_collinear(out[i - 1], out[i], out[i + 1]):
            del out[i]
        else:
            i += 1
    return out


def interior_segments(route: ElbowRoute) -> list[tuple[int, str]]:
    """The draggable segments: every one between the stub ends, as
    ``(index, "h" | "v")`` where segment ``i`` joins ``points[i]`` and
    ``points[i + 1]``.  Zero-length and diagonal segments are skipped."""
    found: list[tuple[int, str]] = []
    for i in range(route.a1, route.a2):
        (x0, y0), (x1, y1) = route.points[i], route.points[i + 1]
        if y0 == y1 and x0 != x1:
            found.append((i, "h"))
        elif x0 == x1 and y0 != y1:
            found.append((i, "v"))
    return found


def _span(route: ElbowRoute) -> list[Point]:
    """The polyline from stub end ``a1`` to stub end ``a2`` inclusive."""
    return list(route.points[route.a1 : route.a2 + 1])


def _orientation(route: ElbowRoute, seg_index: int) -> str:
    for i, orientation in interior_segments(route):
        if i == seg_index:
            return orientation
    raise ValueError(f"segment {seg_index} is not draggable")


def shift_segment(
    waypoints: Sequence[Point],
    route: ElbowRoute,
    seg_index: int,
    dx: float,
    dy: float,
) -> list[Point]:
    """The waypoints after dragging polyline segment ``seg_index`` by
    ``(dx, dy)``.

    The route's own interior (every point strictly between the stub
    ends) is materialized as the waypoint list; a segment that starts
    or ends at a stub end keeps a copy of that stub point as a waypoint
    so the stub itself stays put.  Both segment endpoints then move by
    the delta component perpendicular to the segment (``"h"`` moves in
    y, ``"v"`` in x).  ``waypoints`` only documents the prior state --
    the result derives from ``route``, which already includes them.
    """
    orientation = _orientation(route, seg_index)
    span = _span(route)
    local = seg_index - route.a1
    moved = list(span)
    for k in (local, local + 1):
        x, y = moved[k]
        moved[k] = (x, y + dy) if orientation == "h" else (x + dx, y)
    lo = 0 if local == 0 else 1
    hi = len(moved) if local + 1 == len(moved) - 1 else len(moved) - 1
    return moved[lo:hi]


def insert_waypoint(
    waypoints: Sequence[Point],
    route: ElbowRoute,
    seg_index: int,
    point: Point,
) -> list[Point]:
    """The waypoints with a break point added on segment ``seg_index``,
    ``point`` projected onto the segment so the line stays straight."""
    orientation = _orientation(route, seg_index)
    start = route.points[seg_index]
    projected = (point[0], start[1]) if orientation == "h" else (start[0], point[1])
    interior = _span(route)[1:-1]
    local = seg_index - route.a1
    interior.insert(local, projected)
    return interior


def remove_waypoint(waypoints: Sequence[Point], index: int) -> list[Point]:
    """The waypoints without entry ``index``."""
    return [w for k, w in enumerate(waypoints) if k != index]


def _side(a: Point, b: Point, c: Point) -> int:
    value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (value > 0) - (value < 0)


def _within(a: Point, b: Point, c: Point) -> bool:
    """``c`` (known collinear with ``a``-``b``) lies in their box."""
    return (
        min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
    )


def segments_intersect(a0: Point, a1: Point, b0: Point, b1: Point) -> bool:
    """True when segment ``a0``-``a1`` meets ``b0``-``b1`` (crossing,
    touching at an endpoint, or collinear overlap all count)."""
    d1 = _side(a0, a1, b0)
    d2 = _side(a0, a1, b1)
    d3 = _side(b0, b1, a0)
    d4 = _side(b0, b1, a1)
    if d1 != d2 and d3 != d4:
        return True
    return (
        (d1 == 0 and _within(a0, a1, b0))
        or (d2 == 0 and _within(a0, a1, b1))
        or (d3 == 0 and _within(b0, b1, a0))
        or (d4 == 0 and _within(b0, b1, a1))
    )


def polyline_crosses(points: Sequence[Point], c0: Point, c1: Point) -> bool:
    """True when any segment of ``points`` meets the cut segment
    ``c0``-``c1``."""
    return any(
        segments_intersect(a, b, c0, c1)
        for a, b in zip(points, points[1:], strict=False)
    )


def snap_value(value: float, spacing: float) -> float:
    """``value`` rounded to the nearest multiple of ``spacing`` (half
    cells round up)."""
    return math.floor(value / spacing + 0.5) * spacing


def snap_point(x: float, y: float, spacing: float) -> tuple[float, float]:
    """``(x, y)`` with each coordinate snapped to the grid."""
    return snap_value(x, spacing), snap_value(y, spacing)


def grid_snap(kind: str) -> float | None:
    """The grid spacing when snapping is active for ``kind`` (``"nodes"``
    or ``"links"``), else ``None``.  Active means the grid is shown and
    the matching ``snap_<kind>`` switch is on; read live from the style
    tables at call time."""
    if APP["show_grid"] and APP[f"snap_{kind}"]:
        return float(METRICS["grid_spacing"])
    return None
