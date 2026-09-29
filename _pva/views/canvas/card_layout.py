"""Pure, Qt-free geometry for a node card's body/toggle-strip/payload
stack (SCHEMA, "Node representation").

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

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CardLayout",
    "body_height",
    "payload_box_height",
    "component_offset",
    "card_layout",
    "port_positions",
    "side_normal",
    "elbow_points",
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

    #: Per side, the ordered list of (is_output, input_index) slots --
    #: inputs first (declared order), the output last.
    sides: dict[str, list[tuple[bool, int]]] = {
        "left": [],
        "top": [],
        "right": [],
        "bottom": [],
    }
    for i in range(n_inputs):
        sides[input_side].append((False, i))
    sides[output_side].append((True, -1))

    node_width = float(metrics["node_width"])
    pad = float(metrics["pad"])
    port_slot = float(metrics["port_slot"])
    title_h = float(metrics["title_h"])

    input_positions: list[tuple[float, float] | None] = [None] * n_inputs
    output_position: tuple[float, float] | None = None

    for side, entries in sides.items():
        n = len(entries)
        if n == 0:
            continue
        if side in ("left", "right"):
            x = 0.0 if side == "left" else node_width
            for slot, (is_output, i) in enumerate(entries):
                y = (
                    title_h + body_h / 2
                    if n <= 1
                    else title_h + port_slot / 2 + slot * port_slot
                )
                if is_output:
                    output_position = (x, y)
                else:
                    input_positions[i] = (x, y)
        else:  # top or bottom
            y = 0.0 if side == "top" else card_h
            spacing = min(port_slot, (node_width - 2 * pad) / n)
            for slot, (is_output, i) in enumerate(entries):
                x = node_width / 2 + (slot - (n - 1) / 2) * spacing
                if is_output:
                    output_position = (x, y)
                else:
                    input_positions[i] = (x, y)

    assert output_position is not None  # every call assigns exactly one
    return tuple(input_positions), output_position  # type: ignore[return-value]


def _is_collinear(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> bool:
    """True when ``b`` sits on the straight line through ``a`` and
    ``c`` (a zero cross product) -- an orthogonal-route waypoint that
    adds no turn."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) == 0.0


def elbow_points(
    p1: tuple[float, float],
    n1: tuple[float, float],
    p2: tuple[float, float],
    n2: tuple[float, float],
    stub: float,
) -> list[tuple[float, float]]:
    """The angled (orthogonal, draw.io-style) route's waypoints, pure
    tuples -- the Qt-free geometry :func:`~.edge_item.elbow_path` turns
    into a :class:`~PySide6.QtGui.QPainterPath`.

    ``n1`` / ``n2`` are each endpoint's outward unit normal (``n2``
    points *away* from the destination, same contract as
    :func:`~.edge_item.cubic_path`).  The route leaves each endpoint
    along its own normal for ``stub`` scene units (``a1`` / ``a2``),
    then turns toward the other stub -- by normal orientation
    (``nx != 0`` is horizontal):

    - both horizontal: one vertical jog at the horizontal midpoint
      between the two stubs.
    - both vertical: one horizontal jog at the vertical midpoint.
    - one horizontal, one vertical: a single corner.

    The full polyline (``p1, a1, ..., a2, p2``) has every consecutive
    duplicate and every collinear middle point dropped -- a degenerate
    stub (or an already-aligned pair) never leaves a zero-length or
    redundant leg for :func:`~.edge_item.elbow_path` to round.
    """
    a1 = (p1[0] + n1[0] * stub, p1[1] + n1[1] * stub)
    a2 = (p2[0] + n2[0] * stub, p2[1] + n2[1] * stub)
    h1 = n1[0] != 0.0
    h2 = n2[0] != 0.0
    if h1 and h2:
        mx = (a1[0] + a2[0]) / 2.0
        mids = [(mx, a1[1]), (mx, a2[1])]
    elif not h1 and not h2:
        my = (a1[1] + a2[1]) / 2.0
        mids = [(a1[0], my), (a2[0], my)]
    elif h1 and not h2:
        mids = [(a2[0], a1[1])]
    else:  # vertical n1, horizontal n2
        mids = [(a1[0], a2[1])]

    points = [p1, a1, *mids, a2, p2]
    out: list[tuple[float, float]] = []
    for point in points:
        if not out or point != out[-1]:
            out.append(point)
    i = 1
    while i < len(out) - 1:
        if _is_collinear(out[i - 1], out[i], out[i + 1]):
            del out[i]
        else:
            i += 1
    return out
