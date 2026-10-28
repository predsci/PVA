"""The group canvas items (SCHEMA, "Groups"), split out of
:mod:`.node_item` (mirroring the ``PlotterItem`` split) since a
group stands in for a member set, not one node:

- :class:`GroupCardItem` -- the collapsed black-box card: a name title
  bar, an aggregate badge over the members' states, an expand control,
  and one :class:`~.node_item.PortDot` per boundary input/output
  (``base.groups.boundary_ports``) -- each dot is constructed with the
  **member's** real node id and port/event name, so drag-to-connect and
  edge routing need no scene-layer changes (see the proxy-anchor design
  note in the Groups plan).  :meth:`GroupCardItem.proxy` returns a
  small :class:`_MemberProxy` implementing the :class:`~.edge_item.
  EdgeAnchor` / :class:`~.edge_item.EventAnchorItem` protocols by
  forwarding to those dots -- ``GraphScene.display_item`` hands this
  out for a member hidden inside a collapsed group.  A collapsed
  card's boundary dots (and the proxy's normals) sit on the **card's
  own** ``input_side``/``output_side`` (``GroupModel.set_port_sides``,
  default left/right), independent of any member's
  own ``input_side``/``output_side`` -- per-node port sides are a
  display-side placement on the expanded card only.
- :class:`GroupBoxItem` -- the expanded frame: a title band (rename via
  double-click) plus a collapse control, constructed at :data:`~.style.
  Z_GROUP` (under edges and nodes) -- the scene's :meth:`~.scene.
  GraphScene.apply_stacking` owns the live z-value from there on
  (SCHEMA, "Groups" -- Stacking order).  Not movable/selectable itself --
  it accepts mouse only inside its title band (dragging shifts every
  member via an injected callable; pressing selects them), and
  *ignores* events everywhere else so edges and the rubber band
  underneath still work.  Its frame is the union of the members'
  ``sceneBoundingRect()`` plus padding and a title band
  (``views.canvas.grouping.group_frame``); the scene refits it
  whenever a member moves or expands.  Its fill is translucent
  (``METRICS["group_fill_opacity"]`` via ``QColor.setAlphaF`` --
  edges now always sit at the constant ``Z_EDGE``
  beneath everything, so a translucent box keeps one crossing under it
  visible); the collapsed :class:`GroupCardItem` stays opaque.

Both share the card-chrome painting on :class:`~.node_item.
_CardPaintMixin` and the inline-rename editor on :class:`~.node_item.
_TitleEditor` (generalized off ``NodeItem`` for this).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ...base.groups import BoundaryPorts, port_label
from ...base.nodes.abc import Kind
from .. import style
from ..style import (
    METRICS,
    Z_GROUP,
    Z_NODE,
    aggregate_badge,
    paint_card_shadow,
    shadow_margin,
)
from .card_layout import grid_snap, side_normal, snap_point
from .grouping import card_layout, card_origin, group_frame
from .node_item import (
    PortDot,
    _CardPaintMixin,
    _TitleEditor,
    port_tooltip,
    tooltip_text,
)
from .plotter_item import _EVENTS_DOC

if TYPE_CHECKING:
    from ...models.group import GroupModel
    from ...models.node import NodeModel

__all__ = ["GroupCardItem", "GroupBoxItem"]

#: Short alias for the canvas metrics table, matching ``node_item.py``'s
#: ``_M`` convention (a by-value binding still tracks stylesheet
#: overrides -- the dict is mutated in place, never reassigned).
_M = METRICS
_C = style.CANVAS_COLORS


# ---------------------------------------------------------------------------
# The collapsed card
# ---------------------------------------------------------------------------


class _MemberProxy:
    """``EdgeAnchor`` + ``EventAnchorItem`` for one member hidden inside
    a collapsed :class:`GroupCardItem` -- forwards to the card's own
    per-member dots, falling back to the card's center point for a
    member/port with no boundary dot (a fully internal edge, hidden and
    never actually drawn, but still resolved on every ``update_path``
    sweep)."""

    __slots__ = ("card", "node_id")

    def __init__(self, card: GroupCardItem, member_id: int) -> None:
        self.card = card
        self.node_id = member_id

    def output_anchor(self) -> QPointF:
        dot = self.card.out_dots.get((self.node_id, None))
        return dot.anchor() if dot is not None else self.card.fallback_anchor()

    def output_normal(self) -> QPointF:
        return QPointF(*side_normal(self.card.output_side))

    def component_anchor(self, component: str | None) -> QPointF:
        return self.output_anchor()

    def component_normal(self, component: str | None) -> QPointF:
        return QPointF(*side_normal(self.card.output_side))

    def input_anchor(self, port: str) -> QPointF:
        dot = self.card.in_dots.get((self.node_id, port))
        return dot.anchor() if dot is not None else self.card.fallback_anchor()

    def input_normal(self, port: str) -> QPointF:
        return QPointF(*side_normal(self.card.input_side))

    def event_anchor(self, name: str) -> QPointF:
        dot = self.card.out_dots.get((self.node_id, name))
        return dot.anchor() if dot is not None else self.card.fallback_anchor()

    def event_normal(self, name: str) -> QPointF:
        return QPointF(*side_normal(self.card.output_side))


class GroupCardItem(_CardPaintMixin, QGraphicsObject):
    """The collapsed black-box card for one group.

    Parameters
    ----------
    group_model : GroupModel
        The wrapped group.
    members : sequence of NodeModel
        Every **transitive** member, sorted by id (``Graph.
        all_members``, SCHEMA "Groups": a collapsed card stands in for
        its whole nested subtree, however deep) -- boundary dots and
        the aggregate badge both need the full set, not just this
        group's own direct members.
    boundary : BoundaryPorts
        The derived boundary ports (``base.groups.boundary_ports``,
        itself over ``all_members``).

    Signals
    -------
    moved(int)
        Emitted on any position change (drag or member-sync); carries
        the group id.
    expandClicked(int)
        The expand control was pressed; carries the group id.
    dragStarted(int) / dragEnded()
        A press that may start a drag, and the matching release --
        mirrors ``NodeItem``'s pair; the scene relays these into its
        own move-coalescing signals.
    """

    moved = Signal(int)
    expandClicked = Signal(int)
    dragStarted = Signal(int)
    dragEnded = Signal()

    def __init__(
        self,
        group_model: GroupModel,
        members: Sequence[NodeModel],
        boundary: BoundaryPorts,
    ) -> None:
        super().__init__()
        self.group_model = group_model
        self.group_id = group_model.group_id
        self.members = tuple(members)
        self._member_by_id = {m.node_id: m for m in self.members}
        self.input_side = group_model.input_side
        self.output_side = group_model.output_side
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(Z_NODE)
        self._syncing_pos = False
        self._shifting_members = False
        self._editor: _TitleEditor | None = None
        self._icon = QIcon()  # no type icon: "Group" is not a registered type
        self.in_dots: dict[tuple[int, str], PortDot] = {}
        self.out_dots: dict[tuple[int, str | None], PortDot] = {}
        self._layout = card_layout(
            boundary, METRICS, input_side=self.input_side, output_side=self.output_side
        )
        self._build_ports(boundary)

        for member in self.members:
            member.stateChanged.connect(self._on_member_state)
            member.positionChanged.connect(self._on_member_position)
        group_model.nameChanged.connect(self._on_name_changed)

        self._last_pos = card_origin(m.position for m in self.members)
        self._syncing_pos = True
        try:
            self.setPos(*self._last_pos)
        finally:
            self._syncing_pos = False
        self.setToolTip(tooltip_text("Group", self.group_id))

    # -- construction --------------------------------------------------------

    def _build_ports(self, boundary: BoundaryPorts) -> None:
        for member_id, port in boundary.inputs:
            member = self._member_by_id[member_id]
            node = member.base
            port_obj = node.inputs[port]
            kind = port_obj.accepted[0] if port_obj.accepted else None
            dot = PortDot(
                self, member_id, "input", port, kind, optional=port_obj.optional
            )
            dot.setToolTip(port_tooltip(port_label(member.title, port), port_obj.doc))
            self.in_dots[(member_id, port)] = dot
        for i, key in enumerate(self.in_dots):
            self.in_dots[key].setPos(*self._layout.input_pos[i])

        # A member's several event boundary outputs share one rendered
        # `events` dot (mirrors ``PlotterItem.out_port``) --
        # ``base.groups.boundary_ports`` still lists one (member,
        # event) entry per consumed-outside event; the card merges
        # them here and registers the same dot under every one of that
        # member's event keys so ``_MemberProxy.event_anchor`` keeps
        # resolving each event name.
        rendered: list[PortDot] = []
        event_dot_by_member: dict[int, PortDot] = {}
        for member_id, port in boundary.outputs:
            member = self._member_by_id[member_id]
            node = member.base
            if port is None:
                kind = node.output_kind()
                dot = PortDot(self, member_id, "output", "out", kind)
                dot.setToolTip(
                    port_tooltip(
                        port_label(member.title, "out"),
                        "The node's whole output payload",
                    )
                )
                self.out_dots[(member_id, port)] = dot
                rendered.append(dot)
                continue
            dot = event_dot_by_member.get(member_id)
            if dot is None:
                dot = PortDot(
                    self, member_id, "output", "events", Kind("dataset", "stack")
                )
                dot.setToolTip(
                    port_tooltip(port_label(member.title, "events"), _EVENTS_DOC)
                )
                event_dot_by_member[member_id] = dot
                rendered.append(dot)
            self.out_dots[(member_id, port)] = dot
        for i, dot in enumerate(rendered):
            dot.setPos(*self._layout.output_pos[i])

    def proxy(self, member_id: int) -> _MemberProxy:
        """The :class:`_MemberProxy` standing in for ``member_id`` in
        the edge-routing pathway (``GraphScene.display_item``)."""
        return _MemberProxy(self, member_id)

    def refresh_style(self) -> None:
        """Pick up a live Style-page color/font edit and repaint (no
        type icon to drop -- "Group" is not a registered type,
        :attr:`_icon` stays null); the cached boundary-port
        :attr:`_layout` itself is not rebuilt here, so a Layout-tab
        size/spacing edit needs a group rebuild (member add/remove or
        collapse toggle) to actually resize this card."""
        self.prepareGeometryChange()
        self.update()

    # -- geometry ------------------------------------------------------------

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        halo = max(_M["bound_halo"], shadow_margin())
        w, h = self._layout.width, self._layout.height
        return QRectF(-halo, -halo, w + 2 * halo, h + 2 * halo)

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        """Hit-testing / rubber-band-selection geometry: the card rect
        grown by ``bound_halo`` only -- excludes the painted shadow's
        extra margin (mirrors :meth:`~.node_item.NodeItem.shape`)."""
        halo = _M["bound_halo"]
        path = QPainterPath()
        path.addRect(self._card_rect().adjusted(-halo, -halo, halo, halo))
        return path

    def _card_rect(self) -> QRectF:
        return QRectF(0, 0, self._layout.width, self._layout.height)

    def _badge_rect(self) -> QRectF:
        size = _M["badge_size"]
        return QRectF(
            self._layout.width - _M["badge_inset"],
            _M["title_h"] / 2 - size / 2,
            size,
            size,
        )

    def _expand_rect(self) -> QRectF:
        size = _M["control_size"]
        return QRectF(
            self._layout.width - _M["control_inset"],
            _M["title_h"] / 2 - size / 2,
            size,
            size,
        )

    def _title_rect(self) -> QRectF:
        return QRectF(
            _M["title_gutter"],
            0,
            self._layout.width - _M["title_gutter"] - _M["title_reserve"],
            _M["title_h"],
        )

    def fallback_anchor(self) -> QPointF:
        """The card's generic anchor point, used by :class:`_MemberProxy`
        for a member/port with no boundary dot (a hidden internal edge,
        never actually drawn)."""
        return self.mapToScene(self._card_rect().center())

    # -- anchors (only ever reached via a member's own port dot; kept
    #    for completeness / a card-level fallback) ---------------------------

    def output_anchor(self) -> QPointF:
        return self.fallback_anchor()

    def output_normal(self) -> QPointF:
        return QPointF(*side_normal(self.output_side))

    def input_anchor(self, port: str) -> QPointF:
        return self.fallback_anchor()

    def input_normal(self, port: str) -> QPointF:
        return QPointF(*side_normal(self.input_side))

    def component_anchor(self, component: str | None) -> QPointF:
        return self.fallback_anchor()

    def component_normal(self, component: str | None) -> QPointF:
        return QPointF(*side_normal(self.output_side))

    # -- badge -----------------------------------------------------------

    def badge(self) -> str:
        """The aggregate badge over the members' states."""
        return aggregate_badge(m.badge for m in self.members)

    # -- position sync (SCHEMA, "Groups": derived, never stored) --------------

    def sync_to_members(self) -> None:
        """Recompute this card's position from its members' current
        positions (:func:`~.grouping.card_origin`), guarded so the
        resulting ``itemChange`` does not re-shift the members it was
        derived from."""
        origin = card_origin(m.position for m in self.members)
        if origin != (self.x(), self.y()):
            self._syncing_pos = True
            try:
                self.setPos(*origin)
            finally:
                self._syncing_pos = False
        self._last_pos = origin

    # -- lifecycle -------------------------------------------------------

    def detach(self) -> None:
        """Disconnect this card's model-signal connections:
        called by the scene before dropping the item so nothing
        outlives it via a member's or the group's own signal list."""
        for member in self.members:
            with contextlib.suppress(RuntimeError, TypeError):
                member.stateChanged.disconnect(self._on_member_state)
            with contextlib.suppress(RuntimeError, TypeError):
                member.positionChanged.disconnect(self._on_member_position)
        with contextlib.suppress(RuntimeError, TypeError):
            self.group_model.nameChanged.disconnect(self._on_name_changed)

    # -- painting -----------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        selected = self.isSelected()
        rect = self._card_rect()
        paint_card_shadow(painter, rect, _M["card_radius"])
        painter.setPen(self._border_pen(selected))
        painter.setBrush(QBrush(QColor(_C["card_fill"])))
        painter.drawRoundedRect(rect, _M["card_radius"], _M["card_radius"])

        self._paint_title_bar(
            painter,
            rect,
            "Group",
            None if self._editor is not None else self.group_model.name,
            selected,
            icon=False,
        )
        self._paint_badge(painter, self._badge_rect(), self.badge())
        self._paint_control(painter, self._expand_rect(), plus=True)

    # -- interaction ---------------------------------------------------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._expand_rect().contains(event.pos()):
            self.expandClicked.emit(self.group_id)
            event.accept()
            return
        super().mousePressEvent(event)
        self.dragStarted.emit(self.group_id)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        self.dragEnded.emit()

    def mouseDoubleClickEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        """Double-click on the title text renames; anywhere else on the
        collapsed card expands the group."""
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        if self._title_rect().contains(event.pos()) and self._editor is None:
            self._editor = _TitleEditor(self, self.group_model.name)
            self._editor.setPos(
                self._title_rect().topLeft() + QPointF(-_M["editor_nudge"], 0)
            )
            self._editor.setTextWidth(self._title_rect().width())
            self._editor.setFocus()
            self.update()
        elif not self._expand_rect().contains(event.pos()):
            self.expandClicked.emit(self.group_id)
        event.accept()

    def _drop_editor(self) -> _TitleEditor | None:
        editor, self._editor = self._editor, None
        if editor is not None:
            if editor.scene() is not None:
                editor.scene().removeItem(editor)
            editor.setParentItem(None)
        return editor

    def _commit_title(self, text: str) -> None:
        self._drop_editor()
        text = text.strip()
        if text:
            self.group_model.name = text
        self.update()

    def _abort_title_edit(self) -> None:
        self._drop_editor()
        self.update()

    def itemChange(  # noqa: N802 (Qt API)
        self, change: QGraphicsItem.GraphicsItemChange, value: object
    ) -> object:
        if (
            change == QGraphicsItem.GraphicsItemChange.ItemPositionChange
            and not self._syncing_pos
        ):
            spacing = grid_snap("nodes")
            if spacing is not None:
                x, y = snap_point(value.x(), value.y(), spacing)
                return QPointF(x, y)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            new_pos = (self.x(), self.y())
            if not self._syncing_pos:
                dx = new_pos[0] - self._last_pos[0]
                dy = new_pos[1] - self._last_pos[1]
                if dx or dy:
                    self._shifting_members = True
                    try:
                        for member in self.members:
                            mx, my = member.position
                            member.set_position(mx + dx, my + dy)
                    finally:
                        self._shifting_members = False
            self._last_pos = new_pos
            self.moved.emit(self.group_id)
        return super().itemChange(change, value)

    # -- model signal handlers -----------------------------------------------

    def _on_member_state(self, *_args: object) -> None:
        self.update()

    def _on_member_position(self, _x: float, _y: float) -> None:
        # A member repositioned by something other than our own drag
        # (session load, external code) -- keep the derived card
        # position in sync; guarded against the reentrant call our own
        # drag's member shift would otherwise trigger.
        if not self._syncing_pos and not self._shifting_members:
            self.sync_to_members()

    def _on_name_changed(self, _name: str) -> None:
        self.update()


# ---------------------------------------------------------------------------
# The expanded box
# ---------------------------------------------------------------------------


class GroupBoxItem(_CardPaintMixin, QGraphicsObject):
    """The expanded frame around a group's members.

    Parameters
    ----------
    group_model : GroupModel
        The wrapped group.
    members : sequence of NodeModel
        Every member.
    member_rects : iterable of (x, y, w, h)
        The members' current scene bounding rects, for the initial
        frame (:meth:`refit` recomputes it later).
    on_select : callable
        ``on_select(group_id)`` -- a title-band press (before any
        drag): the scene selects every member.
    on_drag : callable
        ``on_drag(group_id, dx, dy)`` -- a title-band drag delta, in
        scene units: the scene shifts every member's position.
    on_drag_end : callable, optional
        ``on_drag_end(group_id)`` -- the drag's release: closes the
        scene's move coalesce.  ``None`` (default) is a no-op.

    Notes
    -----
    Neither movable nor selectable itself (no such item flags): mouse
    events are accepted only inside the title band
    (:meth:`_title_rect`); everywhere else they are ignored so edges
    and the rubber band underneath still work.
    """

    collapseClicked = Signal(int)

    def __init__(
        self,
        group_model: GroupModel,
        members: Sequence[NodeModel],
        member_rects: Iterable[tuple[float, float, float, float]],
        *,
        on_select: Callable[[int], None],
        on_drag: Callable[[int, float, float], None],
        on_drag_end: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__()
        self.group_model = group_model
        self.group_id = group_model.group_id
        self.members = tuple(members)
        self._on_select = on_select
        self._on_drag = on_drag
        self._on_drag_end = on_drag_end
        # construction default; GraphScene.apply_stacking owns the live value
        self.setZValue(Z_GROUP)
        self._editor: _TitleEditor | None = None
        self._icon = QIcon()  # no type icon: "Group" is not a registered type
        self._drag_anchor: QPointF | None = None
        self._frame = (0.0, 0.0, 0.0, 0.0)

        for member in self.members:
            member.stateChanged.connect(self._on_member_state)
        group_model.nameChanged.connect(self._on_name_changed)

        self.refit(member_rects)
        self.setToolTip(tooltip_text("Group", self.group_id))

    # -- geometry ------------------------------------------------------------

    def refit(self, member_rects: Iterable[tuple[float, float, float, float]]) -> None:
        """Recompute the frame from the members' current
        ``sceneBoundingRect()`` rects (scene-coordinate tuples) --
        called by the scene whenever a member moves or its expansion
        state changes."""
        pad = float(_M["group_pad"])
        title_h = float(_M["title_h"])
        x, y, w, h = group_frame(member_rects, pad, title_h)
        self.prepareGeometryChange()
        self._frame = (0.0, 0.0, w, h)
        self.setPos(x, y)
        self.update()

    def refresh_style(self) -> None:
        """Pick up a live Style-page color/font edit and repaint (no
        type icon to drop -- see :meth:`GroupCardItem.refresh_style`);
        a ``group_pad``/``title_h`` edit needs the scene's next
        :meth:`~.scene.GraphScene.refit` (member move/expand toggle) to
        actually resize this frame, since :meth:`refit` needs fresh
        member rects this method does not have."""
        self.prepareGeometryChange()
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        _, _, w, h = self._frame
        halo = shadow_margin()
        return QRectF(-halo, -halo, w + 2 * halo, h + 2 * halo)

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        """Hit-testing geometry: the frame rect grown by ``bound_halo``
        only (for consistency with the other card items' ``shape()``)
        -- excludes the painted shadow's extra margin."""
        _, _, w, h = self._frame
        halo = _M["bound_halo"]
        path = QPainterPath()
        path.addRect(QRectF(0.0, 0.0, w, h).adjusted(-halo, -halo, halo, halo))
        return path

    def _card_rect(self) -> QRectF:
        """The frame's own rect, local origin (mirrors ``NodeItem.
        _card_rect`` / ``GroupCardItem._card_rect`` -- shares
        ``_CardPaintMixin._note_corner``'s default top-right hook, SCHEMA
        "Notes")."""
        _, _, w, h = self._frame
        return QRectF(0.0, 0.0, w, h)

    def _title_rect(self) -> QRectF:
        _, _, w, _ = self._frame
        return QRectF(
            _M["title_gutter"],
            0,
            w - _M["title_gutter"] - _M["title_reserve"],
            _M["title_h"],
        )

    def _band_rect(self) -> QRectF:
        """The full header strip (``_title_rect`` is only its text area)."""
        _, _, w, _ = self._frame
        return QRectF(0, 0, w, _M["title_h"])

    def _collapse_rect(self) -> QRectF:
        size = _M["control_size"]
        _, _, w, _ = self._frame
        return QRectF(w - _M["control_inset"], _M["title_h"] / 2 - size / 2, size, size)

    # -- lifecycle -------------------------------------------------------

    def detach(self) -> None:
        """Disconnect this box's model-signal connections (mirrors
        :meth:`GroupCardItem.detach`)."""
        for member in self.members:
            with contextlib.suppress(RuntimeError, TypeError):
                member.stateChanged.disconnect(self._on_member_state)
        with contextlib.suppress(RuntimeError, TypeError):
            self.group_model.nameChanged.disconnect(self._on_name_changed)

    # -- painting -----------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        _, _, w, h = self._frame
        rect = QRectF(0, 0, w, h)
        paint_card_shadow(painter, rect, _M["card_radius"])
        painter.setPen(self._border_pen(False, group=True))
        fill = QColor(_C["group_fill"])
        fill.setAlphaF(float(_M["group_fill_opacity"]))
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(rect, _M["card_radius"], _M["card_radius"])
        self._paint_title_bar(
            painter,
            rect,
            "Group",
            None if self._editor is not None else self.group_model.name,
            False,
            icon=False,
        )
        self._paint_control(painter, self._collapse_rect(), plus=False)

    # -- interaction: title band only -----------------------------------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._collapse_rect().contains(event.pos()):
            self.collapseClicked.emit(self.group_id)
            event.accept()
            return
        if self._title_rect().contains(event.pos()):
            self._on_select(self.group_id)
            self._drag_anchor = event.scenePos()
            event.accept()
            return
        event.ignore()

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._drag_anchor is not None:
            delta = event.scenePos() - self._drag_anchor
            self._drag_anchor = event.scenePos()
            self._on_drag(self.group_id, delta.x(), delta.y())
            event.accept()
            return
        event.ignore()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._drag_anchor is not None:
            self._drag_anchor = None
            if self._on_drag_end is not None:
                self._on_drag_end(self.group_id)
            event.accept()
            return
        event.ignore()

    def mouseDoubleClickEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        """Double-click on the title text renames; elsewhere in the
        title band (outside the minus control) collapses the group.
        Points below the band are left to the scene."""
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        if self._title_rect().contains(event.pos()) and self._editor is None:
            self._editor = _TitleEditor(self, self.group_model.name)
            self._editor.setPos(
                self._title_rect().topLeft() + QPointF(-_M["editor_nudge"], 0)
            )
            self._editor.setTextWidth(self._title_rect().width())
            self._editor.setFocus()
            self.update()
        elif self._band_rect().contains(event.pos()):
            if not self._collapse_rect().contains(event.pos()):
                self.collapseClicked.emit(self.group_id)
        else:
            event.ignore()
            return
        event.accept()

    def _drop_editor(self) -> _TitleEditor | None:
        editor, self._editor = self._editor, None
        if editor is not None:
            if editor.scene() is not None:
                editor.scene().removeItem(editor)
            editor.setParentItem(None)
        return editor

    def _commit_title(self, text: str) -> None:
        self._drop_editor()
        text = text.strip()
        if text:
            self.group_model.name = text
        self.update()

    def _abort_title_edit(self) -> None:
        self._drop_editor()
        self.update()

    # -- model signal handlers -----------------------------------------------

    def _on_member_state(self, *_args: object) -> None:
        self.update()

    def _on_name_changed(self, _name: str) -> None:
        self.update()
