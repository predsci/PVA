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
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsPathItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ...base.graph import DataEdge
from ..style import (
    CANVAS_COLORS,
    EDGE_STYLES,
    FEEDBACK,
    METRICS,
    Z_EDGE,
    Z_GHOST,
    edge_pen,
    qta_icon,
)
from .card_layout import ElbowRoute, elbow_points, elbow_route, interior_segments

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
    "CutLineItem",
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


def elbow_path(
    p1: QPointF,
    n1: QPointF,
    p2: QPointF,
    n2: QPointF,
    waypoints: Sequence[tuple[float, float]] = (),
) -> QPainterPath:
    """The "Angled" link style: a draw.io-style orthogonal route (no
    obstacle avoidance, draw.io's own default behavior either) --
    :func:`~.card_layout.elbow_points` computes the pure-tuple
    waypoints, rounded here to ``EDGE_STYLES["elbow_radius"]`` via
    ``quadTo`` (``0`` gives sharp corners).  ``waypoints`` are the
    user's break points (absolute scene points), forwarded to the
    route."""
    points = elbow_points(
        (p1.x(), p1.y()),
        (n1.x(), n1.y()),
        (p2.x(), p2.y()),
        (n2.x(), n2.y()),
        float(EDGE_STYLES["elbow_stub"]),
        waypoints,
    )
    return _round_polyline(points, float(EDGE_STYLES["elbow_radius"]))


def edge_path(
    p1: QPointF,
    n1: QPointF,
    p2: QPointF,
    n2: QPointF,
    style: str,
    waypoints: Sequence[tuple[float, float]] = (),
) -> QPainterPath:
    """Dispatch to the path builder for ``style`` (a member of
    :data:`EDGE_STYLE_CHOICES`).  ``waypoints`` shape only the
    ``"angled"`` route; the other styles ignore them.

    Raises
    ------
    ValueError
        On a style outside :data:`EDGE_STYLE_CHOICES`.
    """
    if style == "curved":
        return cubic_path(p1, n1, p2, n2)
    if style == "angled":
        return elbow_path(p1, n1, p2, n2, waypoints)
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
    route : callable, optional
        ``() -> waypoints or None`` -- this edge's saved break points,
        read fresh on every :meth:`update_path` (honored by the angled
        style only); defaults to always ``None``.
    """

    def __init__(
        self,
        edge: DataEdge,
        resolver: Resolver,
        edge_style: Callable[[], str] = lambda: "curved",
        route: Callable[[], Sequence[tuple[float, float]] | None] = lambda: None,
    ) -> None:
        super().__init__()
        self.edge = edge
        self._resolver = resolver
        self._edge_style = edge_style
        self._route = route
        #: The angled route's polyline with stub ends (``None`` under
        #: the other styles) and the straight/angled drawn polyline the
        #: cut test crosses; refreshed by :meth:`update_path`.
        self._geometry: ElbowRoute | None = None
        self._cut_polyline: list[tuple[float, float]] | None = None
        self._hovered = False
        self._cut_preview = False
        self.setAcceptHoverEvents(True)
        if edge.src_port is not None:
            self._style = "event"
        elif edge.component is not None:
            self._style = "component"
        else:
            self._style = "data"
        self._base_pen = edge_pen(self._style)
        #: The traveling evaluation-feedback pen: built once per
        #: animation run (:meth:`set_feedback`'s first non-``None``
        #: call after a ``None`` clear; dash style only), then only its
        #: dash offset is updated per animation tick.
        self._feedback_pen: QPen | None = None
        #: Animation position (0..1) while evaluating, else ``None``,
        #: and the shared pulse level the dot's halo follows.
        self._progress: float | None = None
        self._level = 1.0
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
        style = self._edge_style()
        waypoints = tuple(self._route() or ()) if style == "angled" else ()
        self.setPath(edge_path(p1, n1, p2, n2, style, waypoints))
        a, b = (p1.x(), p1.y()), (p2.x(), p2.y())
        if style == "angled":
            args = (a, (n1.x(), n1.y()), b, (n2.x(), n2.y()))
            stub = float(EDGE_STYLES["elbow_stub"])
            self._geometry = elbow_route(*args, stub, waypoints)
            self._cut_polyline = elbow_points(*args, stub, waypoints)
        else:
            self._geometry = None
            self._cut_polyline = [a, b] if style == "straight" else None
        # A break point added on a straight segment leaves the painted
        # path identical, so ``setPath`` alone schedules no repaint; the
        # hovered handles still have to be redrawn.
        self.update()

    # -- route editing geometry ----------------------------------------------

    def waypoints(self) -> tuple[tuple[float, float], ...]:
        """The break points currently applied (angled style only)."""
        if self._geometry is None:
            return ()
        return tuple(self._route() or ())

    @property
    def geometry(self) -> ElbowRoute | None:
        """The angled route with its stub ends marked, or ``None``
        under another link style."""
        return self._geometry

    @property
    def cut_polyline(self) -> list[tuple[float, float]] | None:
        """The drawn polyline for straight and angled links (what a cut
        line is tested against); ``None`` for a curve."""
        return self._cut_polyline

    def segment_at(self, scene_pos: QPointF) -> tuple[int, str] | None:
        """The draggable ``(segment index, "h" | "v")`` under
        ``scene_pos`` (within the edge hit width), or ``None``."""
        route = self._geometry
        if route is None:
            return None
        reach = float(EDGE_STYLES["hit_width"]) / 2.0
        x, y = scene_pos.x(), scene_pos.y()
        for index, orientation in interior_segments(route):
            (x0, y0), (x1, y1) = route.points[index], route.points[index + 1]
            if orientation == "h":
                inside = abs(y - y0) <= reach and min(x0, x1) - reach <= x <= max(x0, x1) + reach
            else:
                inside = abs(x - x0) <= reach and min(y0, y1) - reach <= y <= max(y0, y1) + reach
            if inside:
                return index, orientation
        return None

    def waypoint_at(self, scene_pos: QPointF) -> int | None:
        """The index of the break point under ``scene_pos``, or ``None``."""
        reach = float(EDGE_STYLES["hit_width"]) / 2.0
        for index, (px, py) in enumerate(self.waypoints()):
            if abs(scene_pos.x() - px) <= reach and abs(scene_pos.y() - py) <= reach:
                return index
        return None

    def set_cut_preview(self, on: bool) -> None:
        """Tint the edge with the error color while a cut line would
        remove it."""
        if on == self._cut_preview:
            return
        self._cut_preview = on
        self._apply_pen()
        self.update()

    def _apply_pen(self) -> None:
        if self._cut_preview:
            pen = QPen(self._base_pen)
            pen.setColor(QColor(str(FEEDBACK["error"])))
            self.setPen(pen)
        elif self._feedback_pen is not None:
            self.setPen(self._feedback_pen)
        else:
            self.setPen(self._base_pen)

    def _handles_visible(self) -> bool:
        return self._hovered and self._geometry is not None

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.prepareGeometryChange()
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        hit = self.segment_at(event.scenePos())
        if hit is None or self.waypoint_at(event.scenePos()) is not None:
            self.unsetCursor()
        elif hit[1] == "h":
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        super().hoverMoveEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.prepareGeometryChange()
        self._hovered = False
        self.unsetCursor()
        self.update()
        super().hoverLeaveEvent(event)

    # -- evaluation feedback -------------------------------------------------

    def set_feedback(self, progress: float | None, level: float = 1.0) -> None:
        """Apply (or clear) the evaluation animation on this edge.

        Parameters
        ----------
        progress : float or None
            The animation position along the path (0..1, wrapping);
            ``None`` restores the base look.
        level : float, optional
            The shared pulse level (0..1) the traveling dot's halo
            follows (``edge_style = "dot"`` only).

        Under ``FEEDBACK["edge_style"] == "dash"`` the pen becomes the
        dashed feedback pen whose offset travels with ``progress``;
        under ``"dot"`` the base pen is kept and :meth:`paint` adds a
        glowing dot at ``progress``.
        """
        if progress is None:
            # The glow halo leaves the bounding rect: tell the scene index
            # before the rect shrinks, never after.
            if self._progress is not None and self._dot_style():
                self.prepareGeometryChange()
            self._progress = None
            self._feedback_pen = None
            self.setPen(self._base_pen)
            self.update()
            return
        if self._dot_style():
            if self._progress is None:
                self.prepareGeometryChange()
            self._progress = float(progress) % 1.0
            self._level = float(level)
            self.update()
            return
        self._progress = float(progress) % 1.0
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
        self._feedback_pen.setDashOffset(-self._dash_offset(self._progress))
        self.setPen(self._feedback_pen)

    @staticmethod
    def _dot_style() -> bool:
        return str(FEEDBACK["edge_style"]) != "dash"

    @staticmethod
    def _dash_offset(progress: float) -> float:
        """The dash offset (pen-width units) for ``progress``: the
        whole number of dash cycles a nominal run of ``1 / dot_speed``
        ticks would travel at ``dash_step`` per tick, so the wrap at
        ``progress == 1`` is seamless."""
        cycle = float(FEEDBACK["dash_on"]) + float(FEEDBACK["dash_off"])  # type: ignore[arg-type]
        speed = max(float(FEEDBACK["dot_speed"]), 1e-6)  # type: ignore[arg-type]
        cycles = max(1, round(float(FEEDBACK["dash_step"]) / speed / cycle))  # type: ignore[arg-type]
        return progress * cycles * cycle

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        rect = super().boundingRect()
        if self._handles_visible():
            size = float(EDGE_STYLES["waypoint_size"])
            rect = rect.adjusted(-size, -size, size, size)
        if self._progress is not None and self._dot_style():
            grow = float(FEEDBACK["dot_glow_radius"])  # type: ignore[arg-type]
            return rect.adjusted(-grow, -grow, grow, grow)
        return rect

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        super().paint(painter, option, widget)
        if self._handles_visible():
            self._paint_handles(painter)
        if self._progress is None or not self._dot_style() or self.path().isEmpty():
            return
        center = self.path().pointAtPercent(self._progress)
        halo = float(FEEDBACK["dot_glow_radius"])  # type: ignore[arg-type]
        core = float(FEEDBACK["dot_radius"])  # type: ignore[arg-type]
        color = QColor(str(FEEDBACK["glow"]))
        edge = QColor(color)
        edge.setAlpha(0)
        color.setAlphaF(max(0.0, min(1.0, float(FEEDBACK["glow_alpha"]) * self._level)))  # type: ignore[arg-type]
        gradient = QRadialGradient(center, halo)
        gradient.setColorAt(0.0, color)
        gradient.setColorAt(1.0, edge)
        painter.save()
        try:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(gradient))
            painter.drawEllipse(center, halo, halo)
            painter.setBrush(QBrush(QColor(str(FEEDBACK["glow"]))))
            painter.drawEllipse(center, core, core)
        finally:
            painter.restore()

    def _paint_handles(self, painter: QPainter) -> None:
        """A small square at each break point of a hovered angled link."""
        size = float(EDGE_STYLES["waypoint_size"])
        painter.save()
        try:
            painter.setPen(QPen(self._base_pen.color(), 1.0))
            painter.setBrush(QBrush(QColor(str(CANVAS_COLORS["edge_ghost_neutral"]))))
            for x, y in self.waypoints():
                painter.drawRect(QRectF(x - size / 2, y - size / 2, size, size))
        finally:
            painter.restore()

    # -- live style refresh (the Settings window's Style page) --------------

    def refresh_style(self) -> None:
        """Rebuild :attr:`_base_pen` from the (possibly just-edited)
        live :data:`~.style.EDGE_STYLES` table and repaint -- called by
        ``views/style_refresh.py``'s ``refresh_style`` after a Style
        page commit; a live feedback pen is left alone (it clears on
        its own, :meth:`set_feedback`)."""
        self._base_pen = edge_pen(self._style)
        if self._feedback_pen is None:
            self._apply_pen()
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


class CutLineItem(QGraphicsLineItem):
    """The Cut Connections line: dashed, in the error color, from the
    press position to the cursor, with a knife icon riding at its
    midpoint, turned along the line (``EDGE_STYLES["cut_icon_size"]``;
    no icon when qtawesome is unavailable)."""

    def __init__(self, start: QPointF) -> None:
        super().__init__()
        self._start = QPointF(start)
        pen = QPen(QColor(str(FEEDBACK["error"])), float(EDGE_STYLES["cut_width"]))  # type: ignore[arg-type]
        pen.setDashPattern(
            [float(EDGE_STYLES["cut_dash_on"]), float(EDGE_STYLES["cut_dash_off"])]  # type: ignore[arg-type]
        )
        self.setPen(pen)
        self.setZValue(Z_GHOST)
        self._icon_size = float(EDGE_STYLES["cut_icon_size"])  # type: ignore[arg-type]
        size = max(1, int(round(self._icon_size)))
        self._icon = qta_icon("mdi.knife", color=str(FEEDBACK["error"])).pixmap(QSize(size, size))
        self.set_end(start)

    @property
    def start(self) -> QPointF:
        return QPointF(self._start)

    def set_end(self, point: QPointF) -> None:
        """Track the cursor's scene position."""
        self.prepareGeometryChange()
        self.setLine(
            self._start.x(), self._start.y(), point.x(), point.y()
        )

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        # The knife at the midpoint may stick out of a short or thin line.
        grow = self._icon_size
        return super().boundingRect().adjusted(-grow, -grow, grow, grow)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        super().paint(painter, option, widget)
        if self._icon.isNull():
            return
        line = self.line()
        center = line.center()
        painter.save()
        try:
            painter.translate(center)
            painter.rotate(-line.angle())
            half = self._icon_size / 2.0
            painter.drawPixmap(QRectF(-half, -half, self._icon_size, self._icon_size), self._icon, QRectF(self._icon.rect()))
        finally:
            painter.restore()

    def end(self) -> QPointF:
        line = self.line()
        return QPointF(line.x2(), line.y2())
