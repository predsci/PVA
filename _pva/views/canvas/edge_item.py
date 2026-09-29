"""Edge canvas items: data/component edges and the drag-to-connect
ghost.

Per SCHEMA's edge vocabulary: currency is shown on the **ports**, so
data and component edges are neutral gray paths in the current link
style (SCHEMA § Links); component edges anchor to inner component boxes
while the source node is expanded and rejoin the node body when
collapsed.

Endpoints are resolved through an injected ``resolver(node_id)``
callable returning the current *display* item for a node -- its
:class:`~.node_item.NodeItem`, or a member proxy on its
:class:`~.group_item.GroupCardItem` while collapsed into a group
(SCHEMA, "Groups") -- so edges reroute to groups without holding item
references.

:class:`GhostEdge` is the drag-to-connect rubber edge: it follows the
cursor and tints green/red with the live validation verdict.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QPainterPath, QPainterPathStroker, QPen
from PySide6.QtWidgets import QGraphicsPathItem

from ...base.graph import DataEdge
from ..style import (
    CANVAS_COLORS,
    EDGE_STYLES,
    FEEDBACK,
    METRICS,
    Z_EDGE,
    Z_GHOST,
    edge_pen,
)
from .card_layout import elbow_points

__all__ = [
    "EDGE_STYLE_CHOICES",
    "EdgeAnchor",
    "EventAnchorItem",
    "cubic_path",
    "straight_path",
    "elbow_path",
    "edge_path",
    "EdgeItem",
    "GhostEdge",
]

#: The Canvas tab's Links combo vocabulary (SCHEMA, "Links"): the
#: default cubic curve, an angled (orthogonal, draw.io-style) route, or
#: a straight line -- :func:`edge_path`'s dispatch key.
EDGE_STYLE_CHOICES: tuple[str, ...] = ("curved", "angled", "straight")


@runtime_checkable
class EdgeAnchor(Protocol):
    """The display-item surface :class:`EdgeItem` needs to route one
    edge's endpoints -- satisfied by :class:`~.node_item.NodeItem`,
    :class:`~.plotter_item.PlotterItem`, and :class:`~.group_item.
    GroupCardItem`'s member proxy alike, so ``GraphScene.
    display_item`` and :data:`Resolver` no longer need a bare ``Any``.

    Each ``*_anchor`` has a matching ``*_normal`` (per-node port
    sides): the anchor's outward unit normal, the direction its
    edge's cubic tangent leaves along (:func:`cubic_path`)."""

    node_id: int

    def output_anchor(self) -> QPointF: ...

    def output_normal(self) -> QPointF: ...

    def input_anchor(self, port: str) -> QPointF: ...

    def input_normal(self, port: str) -> QPointF: ...

    def component_anchor(self, component: str | None) -> QPointF: ...

    def component_normal(self, component: str | None) -> QPointF: ...


@runtime_checkable
class EventAnchorItem(Protocol):
    """The subset of :class:`EdgeAnchor` items (:class:`~.plotter_item.
    PlotterItem` and a :class:`~.group_item.GroupCardItem` member
    proxy standing in for one) that additionally resolve a named event
    port's anchor -- an explicit, typed replacement for the
    ``getattr(src, "event_anchor", None)`` duck-typing this module used
    to need."""

    def event_anchor(self, name: str) -> QPointF: ...

    def event_normal(self, name: str) -> QPointF: ...


#: A resolver returns the display item (NodeItem, PlotterItem, or a
#: GroupCardItem member proxy) anchoring a node id, or None while the
#: item is being torn down.
Resolver = Callable[[int], "EdgeAnchor | None"]


def cubic_path(p1: QPointF, n1: QPointF, p2: QPointF, n2: QPointF) -> QPainterPath:
    """The side-aware cubic between two anchors (per-node port sides).

    ``n1`` / ``n2`` are each anchor's outward unit normal (``n2``
    points *away* from the destination card, so the curve enters it
    from outside) -- a horizontal left-output/right-input pair
    (``n1 = (1, 0)``, ``n2 = (-1, 0)``) reproduces a plain
    horizontal-tangent cubic exactly.
    """
    d = max(
        float(EDGE_STYLES["min_tangent"]),
        float(METRICS["edge_tangent"]) * math.hypot(p2.x() - p1.x(), p2.y() - p1.y()),
    )
    c1 = QPointF(p1.x() + n1.x() * d, p1.y() + n1.y() * d)
    c2 = QPointF(p2.x() + n2.x() * d, p2.y() + n2.y() * d)
    path = QPainterPath(p1)
    path.cubicTo(c1, c2, p2)
    return path


def straight_path(p1: QPointF, p2: QPointF) -> QPainterPath:
    """The "Straight" link style: a single line, endpoint to endpoint --
    no tangents, unlike :func:`cubic_path`."""
    path = QPainterPath(p1)
    path.lineTo(p2)
    return path


def _round_polyline(points: list[tuple[float, float]], radius: float) -> QPainterPath:
    """Turn a pure-tuple polyline into a :class:`QPainterPath`, each
    interior corner rounded to ``radius`` (clamped to half of each
    adjacent segment's length) via ``quadTo`` -- ``radius <= 0`` gives
    sharp corners (a plain ``lineTo`` at every point)."""
    path = QPainterPath(QPointF(*points[0]))
    for i in range(1, len(points) - 1):
        prev, corner, nxt = points[i - 1], points[i], points[i + 1]
        seg1 = math.hypot(corner[0] - prev[0], corner[1] - prev[1])
        seg2 = math.hypot(nxt[0] - corner[0], nxt[1] - corner[1])
        r = min(radius, seg1 / 2.0, seg2 / 2.0)
        if r <= 0.0:
            path.lineTo(*corner)
            continue
        before = (
            corner[0] + (prev[0] - corner[0]) / seg1 * r,
            corner[1] + (prev[1] - corner[1]) / seg1 * r,
        )
        after = (
            corner[0] + (nxt[0] - corner[0]) / seg2 * r,
            corner[1] + (nxt[1] - corner[1]) / seg2 * r,
        )
        path.lineTo(*before)
        path.quadTo(QPointF(*corner), QPointF(*after))
    path.lineTo(*points[-1])
    return path


def elbow_path(p1: QPointF, n1: QPointF, p2: QPointF, n2: QPointF) -> QPainterPath:
    """The "Angled" link style: a draw.io-style orthogonal route (no
    obstacle avoidance, draw.io's own default behavior either) --
    :func:`~.card_layout.elbow_points` computes the pure-tuple
    waypoints, rounded here to ``EDGE_STYLES["elbow_radius"]`` via
    ``quadTo`` (``0`` gives sharp corners)."""
    points = elbow_points(
        (p1.x(), p1.y()),
        (n1.x(), n1.y()),
        (p2.x(), p2.y()),
        (n2.x(), n2.y()),
        float(EDGE_STYLES["elbow_stub"]),
    )
    return _round_polyline(points, float(EDGE_STYLES["elbow_radius"]))


def edge_path(
    p1: QPointF, n1: QPointF, p2: QPointF, n2: QPointF, style: str
) -> QPainterPath:
    """Dispatch to the path builder for ``style`` (a member of
    :data:`EDGE_STYLE_CHOICES`).

    Raises
    ------
    ValueError
        On a style outside :data:`EDGE_STYLE_CHOICES`.
    """
    if style == "curved":
        return cubic_path(p1, n1, p2, n2)
    if style == "angled":
        return elbow_path(p1, n1, p2, n2)
    if style == "straight":
        return straight_path(p1, p2)
    raise ValueError(
        f"unknown edge style {style!r}; expected one of {EDGE_STYLE_CHOICES}"
    )


class _GrabbablePathItem(QGraphicsPathItem):
    """A path item whose hit shape is a widened stroke of the path."""

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        stroker = QPainterPathStroker()
        stroker.setWidth(float(EDGE_STYLES["hit_width"]))
        return stroker.createStroke(self.path())


class EdgeItem(_GrabbablePathItem):
    """A data or component edge over one base :class:`DataEdge`.

    Parameters
    ----------
    edge : DataEdge
        The rendered edge (source id, destination id + port, optional
        component key).
    resolver : callable
        ``resolver(node_id) -> item`` returning the display item whose
        anchors this edge attaches to.
    edge_style : callable, optional
        ``() -> str`` -- the current link style (a member of
        :data:`EDGE_STYLE_CHOICES`), read fresh on every
        :meth:`update_path` so a live Links-combo change rebuilds the
        path; defaults to always ``"curved"``.
    """

    def __init__(
        self,
        edge: DataEdge,
        resolver: Resolver,
        edge_style: Callable[[], str] = lambda: "curved",
    ) -> None:
        super().__init__()
        self.edge = edge
        self._resolver = resolver
        self._edge_style = edge_style
        if edge.src_port is not None:
            self._style = "event"
        elif edge.component is not None:
            self._style = "component"
        else:
            self._style = "data"
        self._base_pen = edge_pen(self._style)
        #: The traveling evaluation-feedback pen: built once per
        #: ``begin_node`` (:meth:`set_feedback`'s first non-``None``
        #: call after a ``None`` clear), then only its dash offset is
        #: updated per animation tick -- a fresh ``QPen`` no longer
        #: allocated on every 40 ms tick for every animated edge.
        self._feedback_pen: QPen | None = None
        self.setPen(self._base_pen)
        # construction default; GraphScene.apply_stacking owns the live value
        self.setZValue(Z_EDGE)
        self.update_path()

    @property
    def key(self) -> tuple[int, int, str, str | None, str | None]:
        """The scene registry key ``(src, dst, port, component,
        src_port)`` -- ``src_port`` included so an event
        edge's registry entry is keyed distinctly from an ordinary
        data/component edge sharing the same ``(src, dst, port,
        component)`` (a Plotter dropped onto a holder whose ``event``
        port also happens to accept a plain data wire, e.g. via a
        session hand-edit)."""
        e = self.edge
        return (e.src, e.dst, e.port, e.component, e.src_port)

    def update_path(self) -> None:
        """Recompute the path in the current link style from the
        current display anchors and their outward normals (per-node
        port sides).

        An event edge (``edge.src_port`` set, SCHEMA § Plotter) anchors
        at the source's named event dot (:meth:`~.node_item.
        PlotterItem.event_anchor`) rather than the whole-payload output.
        """
        src = self._resolver(self.edge.src)
        dst = self._resolver(self.edge.dst)
        if src is None or dst is None:
            return
        if self.edge.src_port is not None:
            if isinstance(src, EventAnchorItem):
                p1 = src.event_anchor(self.edge.src_port)
                n1 = src.event_normal(self.edge.src_port)
            else:
                p1 = src.output_anchor()
                n1 = src.output_normal()
        else:
            p1 = src.component_anchor(self.edge.component)
            n1 = src.component_normal(self.edge.component)
        p2 = dst.input_anchor(self.edge.port)
        n2 = dst.input_normal(self.edge.port)
        self.setPath(edge_path(p1, n1, p2, n2, self._edge_style()))

    # -- evaluation feedback -------------------------------------------------

    def set_feedback(self, offset: float | None) -> None:
        """Apply (or clear) the traveling feedback dash (the feedback
        hue, ``FEEDBACK['hue']``).

        Parameters
        ----------
        offset : float or None
            The animated dash offset; ``None`` restores the base pen.
            The feedback pen itself is built once per animation
            run -- restarted by a ``None`` clear -- and only its dash
            offset is updated on every subsequent tick.
        """
        if offset is None:
            self._feedback_pen = None
            self.setPen(self._base_pen)
            return
        if self._feedback_pen is None:
            self._feedback_pen = QPen(
                QColor(str(FEEDBACK["hue"])),
                float(FEEDBACK["width"]),  # type: ignore[arg-type]
            )
            self._feedback_pen.setDashPattern(
                [float(FEEDBACK["dash_on"]), float(FEEDBACK["dash_off"])]  # type: ignore[arg-type]
            )
        # QPen is an implicitly-shared value type -- QGraphicsPathItem
        # keeps its own copy, so the retained pen's mutated dash offset
        # must still be re-applied via setPen() every tick; only the
        # QColor/QPen construction and dash-pattern parsing are cached.
        self._feedback_pen.setDashOffset(-offset)
        self.setPen(self._feedback_pen)

    # -- live style refresh (the Settings window's Style page) --------------

    def refresh_style(self) -> None:
        """Rebuild :attr:`_base_pen` from the (possibly just-edited)
        live :data:`~.style.EDGE_STYLES` table and repaint -- called by
        ``views/style_refresh.py``'s ``refresh_style`` after a Style
        page commit; a live feedback pen is left alone (it clears on
        its own, :meth:`set_feedback`)."""
        self._base_pen = edge_pen(self._style)
        if self._feedback_pen is None:
            self.setPen(self._base_pen)
        self.update()


class GhostEdge(QGraphicsPathItem):
    """The drag-to-connect rubber edge.

    Anchored at the drag's source port; :meth:`set_free_end` follows the
    cursor and :meth:`set_verdict` tints the edge with the live
    validation verdict (green = would connect, red = rejected, gray =
    over nothing).  The free end's normal mirrors the source's (points
    the opposite way) -- the destination port's real side is not known
    until the drop, so the curve simply enters symmetrically.

    Parameters
    ----------
    source, source_normal : QPointF
        The drag's source anchor and its outward unit normal.
    edge_style : callable, optional
        ``() -> str`` -- the current link style (see
        :class:`EdgeItem`); defaults to always ``"curved"``.
    """

    def __init__(
        self,
        source: QPointF,
        source_normal: QPointF,
        edge_style: Callable[[], str] = lambda: "curved",
    ) -> None:
        super().__init__()
        self._source = QPointF(source)
        self._source_normal = QPointF(source_normal)
        self._free_end = QPointF(source)
        self._edge_style = edge_style
        self.setZValue(Z_GHOST)
        self.set_verdict(None)

    def set_free_end(self, point: QPointF) -> None:
        """Track the cursor's scene position."""
        self._free_end = QPointF(point)
        self.setPath(self._path())

    def set_verdict(self, verdict: bool | None) -> None:
        """Tint by live validation: True green, False red, None neutral."""
        if verdict is None:
            color = CANVAS_COLORS["edge_ghost_neutral"]
        elif verdict:
            color = CANVAS_COLORS["edge_ghost_ok"]
        else:
            color = FEEDBACK["error"]
        pen = QPen(QColor(str(color)), float(EDGE_STYLES["ghost_width"]))  # type: ignore[arg-type]
        pen.setDashPattern(
            [float(EDGE_STYLES["ghost_dash_on"]), float(EDGE_STYLES["ghost_dash_off"])]  # type: ignore[arg-type]
        )
        self.setPen(pen)
        self.setPath(self._path())

    def _path(self) -> QPainterPath:
        return edge_path(
            self._source,
            self._source_normal,
            self._free_end,
            -self._source_normal,
            self._edge_style(),
        )
