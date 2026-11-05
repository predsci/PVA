"""Node canvas items: the node card, its ports and nested payload box.

:class:`NodeItem` renders one node per SCHEMA "Node representation
(graphical)": a rounded card with a **top bar** (type icon, editable
title, state badge), input ports on one of the four card edges
(``NodeModel.input_side``, colored by their first accepted kind's
currency hue; optional ports outlined circles) and a **single output
port** on one of the four edges (``NodeModel.output_side``, colored by
the output kind; nodes whose ``output_kind()`` is ``None`` get no
output port) -- both default left/right (:mod:`.card_layout`'s
:func:`~.card_layout.port_positions`); an input renders as a circle, an
output (or a component mini-port) as a diamond, so the two read as
distinct regardless of side.  A node
whose last payload is describable (SCHEMA, "Node representation")
becomes **expandable** -- the scene feeds a
:class:`~_pva.models.payload.PayloadSummary` via
:meth:`NodeItem.set_payload` after evaluation -- revealing a nested
payload box: for a dataset, inner component boxes each with their own
mini output port; for a primitive, the payload box alone (no mini
port -- primitives have no addressable components).

Items render models and write back **only through models**
(``NodeModel.title`` / ``set_position``); base is read via
``NodeModel.base`` strictly read-only (ports, output kind, type name).

The card-chrome painting shared with the sibling item modules
(:mod:`.plotter_item`'s ``PlotterItem``, :mod:`.group_item`'s
``GroupCardItem`` / ``GroupBoxItem``) lives on :class:`_CardPaintMixin`
(:meth:`~_CardPaintMixin._border_pen` /
:meth:`~_CardPaintMixin._paint_title_bar` /
:meth:`~_CardPaintMixin._paint_badge` /
:meth:`~_CardPaintMixin._paint_control`); the shared non-port
construction bookkeeping lives on :meth:`NodeItem._init_state`, which
:class:`~.plotter_item.PlotterItem` also calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFocusEvent,
    QFontMetrics,
    QIcon,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsSceneMouseEvent,
    QGraphicsTextItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ...base.nodes.abc import Kind
from .. import style
from ..style import (
    CANVAS_COLORS,
    METRICS,
    Z_NODE,
    Z_PORT,
    paint_card_glow,
    paint_card_shadow,
    port_color,
    qta_icon,
    resolved_fonts,
    resolved_pens,
    shadow_margin,
    state_color,
    state_glyph,
    type_icon,
)
from .card_layout import (
    CardLayout,
    body_height,
    card_layout,
    component_offset,
    grid_snap,
    port_positions_by_side,
    side_normal,
    snap_point,
)

if TYPE_CHECKING:
    from ...models.node import NodeModel
    from ...models.payload import ComponentSummary, PayloadSummary

__all__ = [
    "PortDot",
    "ComponentBoxItem",
    "TableIconItem",
    "NodeItem",
]

#: Payload kind -> currency, for the nested payload box's kind-colored
#: accent (SCHEMA, "Node representation": dataset blue / primitive
#: green, keyed by ``style.CURRENCY_COLORS``).
_PAYLOAD_CURRENCY: dict[str, str] = {
    "grid": "dataset",
    "stack": "dataset",
    "fieldlines": "dataset",
    "array": "primitive",
    "number": "primitive",
    "audio": "primitive",
    #: A directory-set generator handle -- it lands on a wire as
    #: ``generator(reader)``, same as a single-file reader.
    "fileset": "generator",
    #: A Spacecraft generator handle (the merged Spacecraft
    #: generator) -- lands on a wire as ``generator(spacecraft)``.
    "spacecraft": "generator",
    #: A Vector Field generator handle -- lands on
    #: a wire as ``generator(reader)``, same subtype as a single-file
    #: reader or a fileset.
    "vector_field": "generator",
    #: A `~_pva.base.primitives.TimeStamp` (the DateTime controller's
    #: payload, and a reader's ``time`` drive port).
    "time": "primitive",
}


def _component_caption(comp: ComponentSummary) -> str:
    """The right-aligned caption text for one component box (elided
    against the box width at paint time): ``comp.caption`` when the
    summary provides one (a fileset quantity dot's own pattern-derived
    text, which carries no shape/unit at all), else the default
    "<shape> · <unit>" rendering."""
    if comp.caption:
        return comp.caption
    return f"{tuple(comp.shape)} · {comp.unit or '—'}"


def payload_dim(badge: str) -> float:
    """The nested payload box's opacity for a node badge.

    A non-clean node (dirty / evaluating / pending / error) holds a
    payload description that no longer matches its inputs, so the box
    stays visible but dimmed — the same stale-content convention as the
    viewport's pending actors (``METRICS['pending_opacity']``).  The
    metrics pane makes the same call via its "not evaluated" row.
    """
    return 1.0 if badge == "clean" else float(_M["pending_opacity"])


def tooltip_text(type_name: str, node_id: int) -> str:
    """The card tooltip text (SCHEMA, "Node representation": "the type
    remains identifiable by its icon (with type name and id in the
    tooltip)") -- a plain function so it tests headless without a
    ``QGraphicsItem``."""
    return f"{type_name} · id {node_id}"


def port_tooltip(identifier: str, doc: str) -> str:
    """A port's hover tooltip text: ``"<identifier> — <doc>"``, or just
    ``identifier`` when ``doc`` is blank -- painted port labels are gone
    (SCHEMA, "Node representation"), so this is the only place an
    identifier and its description are shown."""
    return f"{identifier} — {doc}" if doc else identifier


def component_tooltip(name: str) -> str:
    """A component row's hover tooltip text (SCHEMA, "Node
    representation": click a row to select it; the table icon that
    then appears shows its values)."""
    return f"{name} — click to select; the table icon shows its values"


#: Short alias for the canvas metrics table -- a by-value binding still
#: tracks stylesheet overrides (the dict is mutated in place, never
#: reassigned; see ``style.load_stylesheet``).
_M = METRICS
_C = CANVAS_COLORS


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


def _diamond(r: float) -> QPolygonF:
    """A square rotated 45°, circumradius ``r``, centerc at the
    origin -- the output/component port glyph."""
    return QPolygonF(
        [QPointF(0.0, -r), QPointF(r, 0.0), QPointF(0.0, r), QPointF(-r, 0.0)]
    )


class PortDot(QGraphicsItem):
    """A connection point on a node card.

    Parameters
    ----------
    parent : QGraphicsItem
        The owning card (or component box).
    node_id : int
        The owning node's id.
    role : str
        ``'input'`` | ``'output'`` | ``'component'``. Component ports
        are the mini output ports of inner component boxes; dragging
        from one performs component selection. A Plotter's plain
        ``events`` output dot (:attr:`~.plotter_item.PlotterItem.
        out_port`) is role ``'output'`` too, distinguished only
        by ``name == 'events'`` (:meth:`paint`'s fill-color override)
        -- it starts an ordinary drag-to-connect ghost like any other
        output, resolved at connect time
        (:func:`~_pva.base.arming.resolve_event_edge`) rather than by a
        dedicated role.
    name : str
        The input-port name, ``'out'``, or the component name.
    kind : Kind or None
        The kind coloring the dot (first accepted kind for inputs, the
        output kind otherwise); currency keys the hue.
    optional : bool, optional
        Optional input ports render outlined instead of filled.
    doc : str, optional
        The port's description, shown in the hover tooltip alongside
        ``name`` (:func:`port_tooltip`); default "".
    """

    def __init__(
        self,
        parent: QGraphicsItem,
        node_id: int,
        role: str,
        name: str,
        kind: Kind | None,
        optional: bool = False,
        doc: str = "",
    ) -> None:
        super().__init__(parent)
        self.node_id = node_id
        self.role = role
        self.name = name
        self.kind = kind
        self.optional = optional
        self.highlighted = False
        self.selected = False
        self.setZValue(Z_PORT)
        self.setToolTip(port_tooltip(name, doc))

    def _radius(self) -> float:
        """The dot's base radius (components are scaled)."""
        return _M["port_r"] * (
            _M["component_port_scale"] if self.role == "component" else 1.0
        )

    def ring_path(self) -> QPainterPath:
        """The selection ring outline: a circle for inputs, a diamond
        for outputs and components (matching the dot glyph)."""
        path = QPainterPath()
        halo = _M["port_halo"] / 2
        if self.role in ("output", "component"):
            ring = _diamond(self._radius() * float(_M["port_diamond_scale"]) + halo)
            path.addPolygon(ring)
            path.closeSubpath()
        else:
            ring_r = self._radius() + halo
            path.addEllipse(QPointF(0, 0), ring_r, ring_r)
        return path

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        # The larger of the circle-sized halo and the selection ring's
        # circumradius plus half its pen, read live so a style change
        # never leaves a stale (clipping) rect.
        reach = self._radius() + _M["port_halo"] / 2
        if self.role in ("output", "component"):
            reach = (
                self._radius() * float(_M["port_diamond_scale"]) + _M["port_halo"] / 2
            )
        pen_w = float(_M["selection_border_width"])
        m = max(_M["port_r"] + _M["port_halo"], reach + pen_w / 2)
        return QRectF(-m, -m, 2 * m, 2 * m)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        # The Plotter's ``events`` output dot (SCHEMA § Plotter) keeps
        # its own distinguishing hue (``event_port``) rather than the
        # ordinary Kind-derived one -- it connects only to a holder,
        # never to an arbitrary dataset(stack) input, so it must read
        # as visually special even though it shares role 'output'
        # (and a dataset(stack) Kind, for Rule 1 purposes) with every
        # ordinary output dot.
        if self.role == "output" and self.name == "events":
            color = QColor(_C["event_port"])
        else:
            color = port_color(self.kind)
        radius = self._radius()
        pens = resolved_pens()
        painter.setPen(pens.port_highlight if self.highlighted else pens.port_outline)
        if self.optional:
            painter.setBrush(QBrush(QColor(_C["port_optional_fill"])))
        else:
            painter.setBrush(QBrush(color))
        # Outputs/components draw as a diamond (square rotated 45°) so
        # they read as distinct from an input's circle even at a
        # glance, independent of which side a port sits on;
        # optional is an input-only flag.
        if self.role in ("output", "component"):
            painter.drawPolygon(_diamond(radius * float(_M["port_diamond_scale"])))
        else:
            painter.drawEllipse(QPointF(0, 0), radius, radius)
        if self.optional:
            # Outlined variant: a colored ring marks the accepted kind.
            painter.setPen(QPen(color, _M["port_ring_width"]))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            inset = _M["port_ring_inset"]
            painter.drawEllipse(QPointF(0, 0), radius - inset, radius - inset)
        if self.selected:
            # Selection ring just outside the dot.
            painter.setPen(pens.selection_border)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self.ring_path())

    def set_selected(self, on: bool) -> None:
        """Toggle the selected-port ring (the Canvas tab's Port card
        edits the selected port)."""
        if on != self.selected:
            self.selected = on
            self.update()

    def set_highlight(self, on: bool) -> None:
        """Toggle the drag-to-connect compatibility highlight."""
        if on != self.highlighted:
            self.highlighted = on
            self.update()

    def anchor(self) -> QPointF:
        """The scene-coordinate anchor point for edges."""
        return self.scenePos()


# ---------------------------------------------------------------------------
# Component boxes
# ---------------------------------------------------------------------------


class ComponentBoxItem(QGraphicsItem):
    """One inner component box of an expanded dataset's nested payload
    box.

    Carries its own mini output port (:class:`PortDot`,
    role ``'component'``); dragging from it is the graphical form of
    component selection (SCHEMA, Node representation).  Nested one
    ``payload_inset`` deeper than the outer payload box, whose own
    margin from the card sides is one ``pad`` -- see
    :meth:`NodeItem._payload_box_rect`.

    A plain (left-button) click instead **selects** the row
    (:meth:`~NodeItem.select_component`) -- the same name deselects --
    which shows the table icon at this box's top-left corner; a right
    button click is left untouched (``super().mousePressEvent``), so
    it still reaches the card/scene context menu.
    """

    def __init__(
        self, parent: NodeItem, node_id: int, name: str, caption: str = ""
    ) -> None:
        super().__init__(parent)
        self.name = name
        self.caption = caption
        self.selected = False
        self.setToolTip(component_tooltip(name))
        self.port = PortDot(
            self,
            node_id,
            "component",
            name,
            Kind("dataset"),
            optional=False,
            doc="One component of the output payload",
        )
        self.port.setPos(self._box_width(), _M["component_h"] / 2)

    @staticmethod
    def _box_width() -> float:
        return _M["node_width"] - 2 * _M["pad"] - 2 * _M["payload_inset"]

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        return QRectF(0, 0, self._box_width(), _M["component_h"])

    def set_selected(self, selected: bool) -> None:
        """Toggle the row-selection highlight (not Qt's own
        ``QGraphicsItem`` selection -- component boxes are not
        ``ItemIsSelectable``; this is the card-level component
        selection, :attr:`NodeItem.selected_component`)."""
        if selected != self.selected:
            self.selected = selected
            self.update()

    def mousePressEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        parent = self.parentItem()
        parent.select_component(self.name)
        if not parent.isSelected():
            scene = self.scene()
            if scene is not None:
                scene.clearSelection()
            parent.setSelected(True)
        event.accept()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        rect = self.boundingRect().adjusted(0, 1, -_M["port_r"], -1)
        pens = resolved_pens()
        painter.setPen(pens.component_selected if self.selected else pens.box_border)
        fill = _C["component_selected_fill"] if self.selected else _C["component_fill"]
        painter.setBrush(QBrush(QColor(fill)))
        painter.drawRoundedRect(rect, _M["component_radius"], _M["component_radius"])
        name_font = resolved_fonts().component_label
        painter.setFont(name_font)
        painter.setPen(QColor(_C["component_text"]))
        inset = _M["component_text_inset"]
        name_rect = rect.adjusted(inset, 0, -inset, 0)
        painter.drawText(
            name_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.name,
        )
        if self.caption:
            cap_font = resolved_fonts().payload_caption
            name_width = QFontMetrics(name_font).horizontalAdvance(self.name)
            avail_left = name_rect.left() + name_width + inset
            avail_width = max(0.0, name_rect.right() - avail_left)
            cap_rect = QRectF(
                avail_left, name_rect.top(), avail_width, name_rect.height()
            )
            elided = QFontMetrics(cap_font).elidedText(
                self.caption, Qt.TextElideMode.ElideRight, avail_width
            )
            painter.setFont(cap_font)
            painter.setPen(QColor(_C["caption_text"]))
            painter.drawText(
                cap_rect,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                elided,
            )

    def anchor(self) -> QPointF:
        """The scene-coordinate anchor of this box's mini output port."""
        return self.port.anchor()


# ---------------------------------------------------------------------------
# The table icon
# ---------------------------------------------------------------------------


class TableIconItem(QGraphicsItem):
    """The table icon: a child of :class:`NodeItem` that pops out a
    read-only values window for the currently selected component
    (SCHEMA, "Node representation").

    Anchored at the top-left corner of the selected row (a
    :class:`ComponentBoxItem`, or the payload header for a selected
    primitive), offset by half its own size in both x and y so it
    sits *on* that corner -- the same convention as a hosted note's
    corner icon (:class:`~.host_note_item.HostNoteItem`); ``setVisible``
    tracks whether anything is currently selected.
    """

    def __init__(self, parent: NodeItem) -> None:
        super().__init__(parent)
        self.setZValue(Z_PORT)  # above the row/header it sits on
        self.setToolTip("View values as a table")
        self.setVisible(False)
        self._icon = qta_icon("mdi.table", color=_C["table_icon"])

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        size = _M["table_icon_size"]
        return QRectF(0, 0, size, size)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        icon = self._icon
        if icon.isNull():
            # Re-resolved lazily, same discipline as
            # ``_CardPaintMixin._resolved_icon`` -- a headless/qtawesome-
            # less construction does not stick forever.
            icon = qta_icon("mdi.table", color=_C["table_icon"])
            self._icon = icon
        rect = self.boundingRect()
        if not icon.isNull():
            icon.paint(painter, rect.toRect())
            return
        # Fallback: a painted 3x3 grid glyph -- unlike the title icon
        # (which simply skips when null), this icon is the only way to
        # reach the values window, so it never goes fully invisible.
        painter.setPen(QPen(QColor(_C["table_icon"]), 1.0))
        step = rect.width() / 3.0
        for i in range(4):
            x = rect.left() + i * step
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            y = rect.top() + i * step
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

    def mousePressEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        parent = self.parentItem()
        parent.tableRequested.emit(parent.node_id, parent.selected_component or "")
        event.accept()

    def reposition(self) -> None:
        """Move to the current selection's anchor
        (:meth:`NodeItem._icon_anchor`), or hide when nothing is
        selected -- called whenever the selection or the boxes it
        anchors to change."""
        anchor = self.parentItem()._icon_anchor()
        if anchor is None:
            self.setVisible(False)
            return
        size = _M["table_icon_size"]
        self.setPos(anchor.x() - size / 2.0, anchor.y() - size / 2.0)
        self.setVisible(True)

    def refresh_style(self) -> None:
        self._icon = qta_icon("mdi.table", color=_C["table_icon"])
        self.prepareGeometryChange()
        self.reposition()
        self.update()


# ---------------------------------------------------------------------------
# Title editing
# ---------------------------------------------------------------------------


@runtime_checkable
class _TitleEditOwner(Protocol):
    """The owner surface :class:`_TitleEditor` needs -- satisfied by
    :class:`NodeItem`, :class:`~.plotter_item.PlotterItem`, and
    :class:`~.group_item.GroupBoxItem` alike, so the editor is not
    pinned to one card class (generalized off ``NodeItem`` for the
    Groups feature's inline box rename)."""

    def _commit_title(self, text: str) -> None: ...

    def _abort_title_edit(self) -> None: ...


class _TitleEditor(QGraphicsTextItem):
    """A transient inline title editor (double-click -> edit -> commit)."""

    def __init__(self, owner: _TitleEditOwner, text: str) -> None:
        super().__init__(text, owner)  # type: ignore[arg-type]
        self._owner = owner
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextEditorInteraction)
        self.setZValue(Z_PORT + 1)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._owner._commit_title(self.toPlainText())
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self._owner._abort_title_edit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt API)
        super().focusOutEvent(event)
        self._owner._commit_title(self.toPlainText())


# ---------------------------------------------------------------------------
# Shared card-chrome painting (NodeItem / PlotterItem / GroupCardItem /
# GroupBoxItem)
# ---------------------------------------------------------------------------


class _CardPaintMixin:
    """Card-chrome painting shared by :class:`NodeItem`,
    :class:`~.plotter_item.PlotterItem`, and :class:`~.group_item.
    GroupCardItem` / :class:`~.group_item.GroupBoxItem`: the
    selection/feedback border pen, the title band + icon + title text,
    the state-badge glyph, and the collapse/expand control -- each item
    still owns its own geometry (:meth:`~NodeItem._badge_rect` etc.)
    and calls these with its own rects.

    Mixed onto a :class:`~PySide6.QtWidgets.QGraphicsObject` subclass;
    ``self._error_outline`` is read via ``getattr`` with a ``False``
    default so a group item (which does not track it -- a group never
    itself evaluates) can share :meth:`_border_pen` unchanged.
    """

    def _border_pen(
        self,
        selected: bool,
        *,
        group: bool = False,
    ) -> QPen:
        """The card border pen: persistent error red > selection > the
        plain border (``group`` picks ``group_border`` over
        ``card_border``)."""
        pens = resolved_pens()
        if getattr(self, "_error_outline", False):
            return pens.feedback_error
        if selected:
            return pens.selection_border
        return pens.group_border if group else pens.card_border

    def _resolved_icon(self, type_name: str) -> QIcon:
        """The per-item cached type icon: resolved once at
        construction (``self._icon``, set by ``_init_state`` / a group
        item's own ``__init__``) rather than on every repaint --
        ``qta_icon`` is a registry lookup plus a fresh qtawesome
        ``QIcon`` build.  A headless-null icon (constructed before a
        ``QApplication``/qtawesome was ready) does not stick: it is
        re-resolved lazily here so a later paint can still pick up a
        now-available icon."""
        icon: QIcon = self._icon  # type: ignore[attr-defined]
        if icon.isNull():
            icon = type_icon(type_name, color=_C["title_icon"])
            self._icon = icon  # type: ignore[attr-defined]
        return icon

    def _paint_title_bar(
        self,
        painter: QPainter,
        rect: QRectF,
        type_name: str,
        title: str | None,
        selected: bool,
        *,
        icon: bool = True,
    ) -> None:
        """The title band (family-colored fill, clipped to the card's
        rounded corners), type icon, and title text (skipped when
        ``title`` is ``None`` -- NodeItem hides it while its inline
        editor is up).  ``icon=False`` skips the icon entirely -- the
        group items pass it, since ``"Group"`` is not a registered
        type and :meth:`_resolved_icon`'s null-icon retry would
        otherwise repeat a doomed registry lookup on every repaint."""
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(style.title_color(type_name, selected)))
        clip = QPainterPath()
        clip.addRoundedRect(rect, _M["card_radius"], _M["card_radius"])
        painter.setClipPath(clip)
        painter.drawRect(QRectF(0, 0, rect.width(), _M["title_h"]))
        painter.setClipping(False)

        resolved = self._resolved_icon(type_name) if icon else QIcon()
        if not resolved.isNull():
            pos, size = _M["icon_pos"], _M["icon_size"]
            resolved.paint(painter, QRectF(pos, pos, size, size).toRect())

        if title is not None:
            painter.setFont(resolved_fonts().title)
            painter.setPen(QColor(_C["title_text"]))
            painter.drawText(
                self._title_rect(),  # type: ignore[attr-defined]
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                title,
            )

    def _paint_badge(self, painter: QPainter, rect: QRectF, badge: str) -> None:
        """The colored state-badge glyph (a *shape*, not just a hue, so
        it cannot be confused with the colored port dots)."""
        painter.setFont(resolved_fonts().badge)
        painter.setPen(state_color(badge))
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextDontClip,
            state_glyph(badge),
        )

    def _paint_cache_marks(self, painter: QPainter) -> None:
        """The cache-override radio and cached-payload dot (SCHEMA,
        "Node representation (graphical)"): a standard radio ring
        (hollow while ``auto``, filled centerc while ``always``,
        muted-filled on a pinned node) plus a small solid dot while the
        node currently holds a cached payload.  Geometry stays on the
        item (:meth:`~NodeItem._cache_toggle_rect` /
        :meth:`~NodeItem._cache_mark_rect`); this drawing is shared
        with any future card that grows the toggle."""
        model = self.model  # type: ignore[attr-defined]
        pens = resolved_pens()
        if model.cache_pinned:
            ring_pen = pens.cache_ring_pinned
            filled = True
        elif model.force_cache:
            ring_pen = pens.cache_ring_active
            filled = True
        else:
            ring_pen = pens.cache_ring
            filled = False
        toggle = self._cache_toggle_rect()  # type: ignore[attr-defined]
        painter.setPen(ring_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(toggle)
        if filled:
            scale = _M["cache_toggle_dot_scale"]
            inset = toggle.width() * (1.0 - scale) / 2.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(ring_pen.color()))
            painter.drawEllipse(toggle.adjusted(inset, inset, -inset, -inset))
        if model.has_cache:
            mark = self._cache_mark_rect()  # type: ignore[attr-defined]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(_C["cache_mark"])))
            painter.drawEllipse(mark)

    def _paint_control(self, painter: QPainter, rect: QRectF, *, plus: bool) -> None:
        """The expand/collapse control: a rounded square with a
        horizontal glyph line, plus a vertical one (a '+') when
        ``plus``."""
        pens = resolved_pens()
        painter.setPen(pens.control_border)
        painter.setBrush(QBrush(QColor(_C["control_fill"])))
        painter.drawRoundedRect(rect, _M["control_radius"], _M["control_radius"])
        painter.setPen(pens.control_glyph)
        glyph = _M["glyph_inset"]
        cy = rect.center().y()
        painter.drawLine(
            QPointF(rect.left() + glyph, cy), QPointF(rect.right() - glyph, cy)
        )
        if plus:
            cx = rect.center().x()
            painter.drawLine(
                QPointF(cx, rect.top() + glyph), QPointF(cx, rect.bottom() - glyph)
            )

    def _note_corner(self) -> QPointF:
        """The card-local point a hosted note's icon anchors to
        (SCHEMA, "Notes"): the card rect's top-right corner by default
        -- :class:`~.plotter_item.PlotterItem` overrides this for its
        circular card's own 45°-point geometry."""
        return self._card_rect().topRight()  # type: ignore[attr-defined]

    def note_corner_scene(self) -> QPointF:
        """:meth:`_note_corner` mapped to scene coordinates -- the
        scene re-resolves this on every call (:meth:`~.canvas.scene.
        GraphScene._host_corner`), so it always reflects the item's
        current position/geometry."""
        return self.mapToScene(self._note_corner())  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# The node card
# ---------------------------------------------------------------------------


class NodeItem(_CardPaintMixin, QGraphicsObject):
    """A draggable, selectable node card over one :class:`NodeModel`.

    Input ports place along ``model.input_side`` and the output port
    along ``model.output_side`` (either "left",
    "top", "right", or "bottom" -- :func:`~.card_layout.port_positions`
    does the geometry).  When both kinds share a side, inputs come
    first and the output is last; the port body grows to fit whichever
    of the left/right sides is busiest (:meth:`_body_h`).  A
    :attr:`~_pva.models.node.NodeModel.portSidesChanged` signal
    re-places every dot in place, no reconstruction needed.

    Parameters
    ----------
    model : NodeModel
        The wrapped node model.  Base node attributes (ports, output
        kind, type name) are read via ``model.base`` strictly
        read-only; every write goes through the model.

    Signals
    -------
    moved(int)
        Emitted whenever the item's scene position changed (drag or
        model-driven); the scene refreshes touching edges.
    expandedChanged(int, bool)
        The component-box expansion toggled; component edges re-anchor.
    cacheToggled(int, bool)
        The cache-override radio was pressed on an unpinned node: (this
        node's id, the requested ``force_cache`` state).
    dragStarted(int)
        A press that may start a drag -- this
        node's id; the scene relays this into its own
        ``dragStarted(ids)`` (the current selection, or just this
        node) for move-coalescing.  Harmless when the press turns out
        to be a plain click (no ``moved`` ever follows, so nothing gets
        recorded).
    dragEnded()
        The matching release -- closes the scene's move coalesce.
    """

    moved = Signal(int)
    expandedChanged = Signal(int, bool)
    cacheToggled = Signal(int, bool)
    dragStarted = Signal(int)
    dragEnded = Signal()
    #: The table icon was pressed for the current selection: (this
    #: node's id, the selected component name -- ``""`` for a
    #: primitive's own value).
    tableRequested = Signal(int, str)

    def __init__(self, model: NodeModel) -> None:
        super().__init__()
        self._init_state(model)
        node = model.base

        # Input ports, colored per accepted kind (first accepted
        # kind's hue); optional ports outlined.  Placed by
        # _layout_ports() below, alongside the output dot -- their
        # positions interact whenever the two kinds share a side
        # (SCHEMA, "Node representation").
        self.in_ports: dict[str, PortDot] = {}
        self._build_in_ports()

        # Single output port (whole payload, at its currency); absent
        # when the node has no output (Leaves).
        out_kind = node.output_kind()
        self.out_port: PortDot | None = None
        if out_kind is not None:
            self.out_port = PortDot(
                self,
                self.node_id,
                "output",
                "out",
                out_kind,
                doc="The node's whole output payload",
            )
        self._layout_ports()

        self._syncing_pos = True
        try:
            self.setPos(*model.position)
        finally:
            self._syncing_pos = False
        self.setToolTip(tooltip_text(type(node).type_name, self.node_id))

    # -- shared construction bookkeeping (also used by PlotterItem) --------

    def _init_state(self, model: NodeModel) -> None:
        """The construction bookkeeping shared with
        :class:`~.plotter_item.PlotterItem`: item flags, z-value,
        the drag-sync guard, payload/expansion state, the title-editor
        slot, feedback flags, and the model signal connects.  Port
        layout (per-node side placement vs. the Plotter's fixed
        circular arrangement) is deliberately not part of this -- each
        ``__init__`` builds its own ports after calling this.
        """
        self.model = model
        self.node_id = model.node_id
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        # construction default; GraphScene.apply_stacking owns the live value
        self.setZValue(Z_NODE)
        self._syncing_pos = False
        self._payload: PayloadSummary | None = None
        self._expanded = False
        self._boxes: dict[str, ComponentBoxItem] = {}
        #: The selected component row's name, ``""`` for a selected
        #: primitive's header, or ``None`` for no selection (SCHEMA §
        #: Node representation -- the table icon pop-out).
        self._selected_component: str | None = None
        self._table_icon = TableIconItem(self)
        self._editor: _TitleEditor | None = None
        self._glow = 0.0
        self._error_outline = False
        self._icon: QIcon = type_icon(
            type(model.base).type_name, color=_C["title_icon"]
        )
        model.titleChanged.connect(self._on_title_changed)
        model.stateChanged.connect(self._on_state_changed)
        model.positionChanged.connect(self._on_model_position)
        model.portSidesChanged.connect(self._on_port_sides)
        model.forceCacheChanged.connect(self._on_cache_marks_changed)
        model.cacheChanged.connect(self._on_cache_marks_changed)
        model.portsChanged.connect(self._on_ports_changed)

    # -- geometry ----------------------------------------------------------

    def _busiest_side_count(self) -> int:
        """The port body's sizing count: the busier of the left/right
        sides, each counting its inputs plus the output when it lands
        there too (a side with everything on
        top/bottom needs no vertical body at all, hence ``max`` rather
        than a sum of every side).  Counts the *drawn* input dots
        (``model.visible_inputs()``): a quiet port is drawn only while
        it is relevant, wired or pinned."""
        sides = self._port_names_by_side(include_output=self.out_port is not None)
        return max(len(sides["left"]), len(sides["right"]))

    def _port_names_by_side(
        self, *, include_output: bool = True
    ) -> dict[str, list[str]]:
        """The port names on each side: the drawn inputs, in declared
        order, at their effective sides,
        then the output (named ``"output"``, which no input port can
        be) at its own."""
        sides: dict[str, list[str]] = {"left": [], "top": [], "right": [], "bottom": []}
        for name in self.in_ports:
            sides[self.model.effective_input_side(name)].append(name)
        if include_output:
            sides[self.model.output_side].append("output")
        return sides

    def _body_h(self) -> float:
        return body_height(self._busiest_side_count(), _M)

    def _layout(self) -> CardLayout:
        """The card's full vertical layout (:mod:`.card_layout`),
        rebuilt from the current port count / payload / expansion state
        on every call -- cheap, pure geometry, not worth caching."""
        n_components = len(self._payload.components) if self._payload is not None else 0
        return card_layout(
            self._busiest_side_count(),
            n_components,
            expanded=self._expanded,
            has_payload=self._payload is not None,
            metrics=_M,
        )

    def _payload_area_h(self) -> float:
        return self._layout().payload_area_h

    def _height(self) -> float:
        return self._layout().height

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        halo = max(_M["bound_halo"], shadow_margin())
        return QRectF(
            -halo, -halo, _M["node_width"] + 2 * halo, self._height() + 2 * halo
        )

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        """Hit-testing / rubber-band-selection geometry: the card rect
        grown by ``bound_halo`` only -- unlike :meth:`boundingRect`
        (which also grows for the painted shadow's margin), the
        shadow itself is decoration and must stay unclickable/
        unselectable."""
        halo = _M["bound_halo"]
        path = QPainterPath()
        path.addRect(self._card_rect().adjusted(-halo, -halo, halo, halo))
        return path

    def _card_rect(self) -> QRectF:
        return QRectF(0, 0, _M["node_width"], self._height())

    def _badge_rect(self) -> QRectF:
        size = _M["badge_size"]
        return QRectF(
            _M["node_width"] - _M["badge_inset"],
            _M["title_h"] / 2 - size / 2,
            size,
            size,
        )

    def _cache_toggle_rect(self) -> QRectF:
        """The cache-override radio's square, right of the badge, in
        the title band (SCHEMA, "Node representation (graphical)")."""
        size = _M["cache_toggle_size"]
        return QRectF(
            _M["node_width"] - _M["cache_toggle_inset"] - size,
            _M["title_h"] / 2 - size / 2,
            size,
            size,
        )

    def _cache_mark_rect(self) -> QRectF:
        """The cached-payload dot's square, one ``cache_mark_gap`` left
        of :meth:`_cache_toggle_rect`."""
        size = _M["cache_mark_size"]
        toggle = self._cache_toggle_rect()
        return QRectF(
            toggle.left() - _M["cache_mark_gap"] - size,
            _M["title_h"] / 2 - size / 2,
            size,
            size,
        )

    def _toggle_rect(self) -> QRectF:
        """The full-width toggle strip directly below the port body --
        the chevron's hit zone (:meth:`mousePressEvent`); always
        present (so a payload's arrival never resizes a collapsed
        card), but only hit-tested while the node has a describable
        payload."""
        layout = self._layout()
        return QRectF(0, layout.toggle_top, _M["node_width"], layout.toggle_h)

    def _chevron_rect(self) -> QRectF:
        """The chevron glyph's square, centerc in :meth:`_toggle_rect`."""
        strip = self._toggle_rect()
        size = _M["chevron_size"]
        return QRectF(
            strip.center().x() - size / 2,
            strip.center().y() - size / 2,
            size,
            size,
        )

    def _title_rect(self) -> QRectF:
        return QRectF(
            _M["title_gutter"],
            0,
            _M["node_width"] - _M["title_gutter"] - _M["title_reserve"],
            _M["title_h"],
        )

    def _payload_box_rect(self) -> QRectF:
        """The outer nested-payload box: margin ``pad`` from the card's
        sides, one ``payload_gap`` below the toggle strip
        (:mod:`.card_layout`)."""
        layout = self._layout()
        return QRectF(
            _M["pad"], layout.box_top, _M["node_width"] - 2 * _M["pad"], layout.box_h
        )

    def _payload_header_rect(self) -> QRectF:
        """The header line inside the payload box, inset by
        ``payload_inset`` from the box's border."""
        box = self._payload_box_rect()
        inset = _M["payload_inset"]
        return QRectF(
            box.left() + inset,
            box.top() + inset,
            box.width() - 2 * inset,
            _M["payload_header_h"],
        )

    def _layout_ports(self) -> None:
        """Re-place every input dot and the output dot from
        :func:`~.card_layout.port_positions_by_side`:
        called on construction and whenever anything that shifts a
        port's slot changes -- the port/output side themselves
        (:meth:`_on_port_sides`), the card's height (payload arrival/
        expand-collapse, :meth:`set_payload` / :meth:`set_expanded`),
        since a bottom-side port's ``y`` tracks the card height -- or
        the input-port set itself (:meth:`rebuild_in_ports`, SCHEMA §
        parameter ports).  Every drawn port is a real dot; which ports are
        drawn is decided by :meth:`_build_in_ports`.
        """
        placed = port_positions_by_side(
            self._port_names_by_side(include_output=self.out_port is not None),
            self._body_h(),
            self._height(),
            _M,
        )
        for name, dot in self.in_ports.items():
            dot.setPos(*placed[name])
        if self.out_port is not None:
            self.out_port.setPos(*placed["output"])

    def _build_in_ports(self) -> None:
        """(Re)build :attr:`in_ports` from the live node's currently
        visible inputs (``model.visible_inputs()`` -- a quiet port is
        drawn only while relevant, wired or pinned): one
        hollow-when-``optional`` dot per entry,
        colored per accepted kind (first accepted kind's hue).  Shared
        by ``__init__`` and :meth:`rebuild_in_ports` (SCHEMA § parameter
        ports) -- assumes :attr:`in_ports` is already empty
        (the caller tears down any prior dots first)."""
        node = self.model.base
        for name in self.model.visible_inputs():
            port = node.inputs[name]
            dot = PortDot(
                self,
                self.node_id,
                "input",
                port.name,
                port.accepted[0] if port.accepted else None,
                optional=port.optional,
                doc=port.doc,
            )
            self.in_ports[port.name] = dot

    def rebuild_in_ports(self) -> None:
        """Rebuild every input dot from scratch after a catalog port
        was exposed or unexposed, or a quiet port appeared or went away
        (``model.portsChanged``, SCHEMA § parameter ports): removes the
        old :class:`PortDot` items, re-derives :attr:`in_ports` from the node's visible
        inputs via :meth:`_build_in_ports`, then re-lays out the
        card (the payload boxes too -- adding/removing a port can
        change the body height they sit below).  Emits
        ``expandedChanged`` unconditionally, reusing the existing
        signal exactly like :meth:`set_expanded`, so the scene re-paths
        every edge touching this node and refits any enclosing group's
        boundary dots."""
        # The card height follows the port count: announce the geometry
        # change before the old dots go, so the scene index drops the
        # old outline rather than the shrunken one.
        self.prepareGeometryChange()
        for dot in self.in_ports.values():
            if dot.scene() is not None:
                dot.scene().removeItem(dot)
            dot.setParentItem(None)
        self.in_ports = {}
        self._build_in_ports()
        self._rebuild_boxes()
        self._layout_ports()
        self.update()
        self.expandedChanged.emit(self.node_id, self._expanded)

    def _on_ports_changed(self) -> None:
        self.rebuild_in_ports()

    # -- live style refresh (the Settings window's Style page) --------------

    def refresh_style(self) -> None:
        """Pick up a live Style-page edit: drop the cached type icon
        (:meth:`_resolved_icon` re-resolves it against a possibly
        changed ``title_icon`` tint) and re-derive geometry/port
        placement from the (possibly changed) live ``METRICS`` --
        called by ``views/style_refresh.py``'s ``refresh_style`` after
        a commit."""
        self._icon = QIcon()
        self._table_icon.refresh_style()
        self.prepareGeometryChange()
        self._layout_ports()
        self.update()

    # -- anchors (scene coordinates) -----------------------------------------

    def output_anchor(self) -> QPointF:
        """The whole-payload output anchor (fallback position when
        portless -- where the dot would sit if this node had one)."""
        if self.out_port is not None:
            return self.out_port.anchor()
        out_pos = port_positions_by_side(
            self._port_names_by_side(),
            self._body_h(),
            self._height(),
            _M,
        )["output"]
        return self.mapToScene(QPointF(*out_pos))

    def output_normal(self) -> QPointF:
        """The output anchor's outward unit normal (``model.output_
        side``)."""
        return QPointF(*side_normal(self.model.output_side))

    def input_anchor(self, port: str) -> QPointF:
        """The anchor of input port ``port``: the dot's own anchor when
        the port has one; otherwise the body midpoint of the port's
        effective side -- where it would sit alone (:func:`~.card_layout.
        port_positions_by_side` with that port only) -- covering a port that
        is not currently exposed (an unexposed catalog port, SCHEMA §
        parameter ports) or otherwise not declared at all."""
        dot = self.in_ports.get(port)
        if dot is not None:
            return dot.anchor()
        side = self.model.effective_input_side(port)
        pos = port_positions_by_side(
            {side: [port]}, self._body_h(), self._height(), _M
        )[port]
        return self.mapToScene(QPointF(*pos))

    def input_normal(self, port: str) -> QPointF:
        """Input ``port``'s outward unit normal (its effective side)."""
        return QPointF(*side_normal(self.model.effective_input_side(port)))

    def component_anchor(self, component: str | None) -> QPointF:
        """A component edge's source anchor: the inner box when expanded,
        the node body (output anchor) when collapsed (SCHEMA, Edge
        vocabulary)."""
        if component is not None and self._expanded:
            box = self._boxes.get(component)
            if box is not None:
                return box.anchor()
        return self.output_anchor()

    def component_normal(self, component: str | None) -> QPointF:
        """A component mini-port's outward normal: fixed right (the
        inner box's own mini dot always sits at its right edge,
        independent of ``output_side``), else the output's own normal
        when collapsed."""
        if component is not None and self._expanded and component in self._boxes:
            return QPointF(*side_normal("right"))
        return self.output_normal()

    # -- nested payload box --------------------------------------------------

    def set_payload(self, summary: PayloadSummary | None) -> None:
        """Install the node's payload description.

        Called by the scene after evaluation, with
        :func:`~_pva.models.payload.payload_summary` of the node's
        last payload; ``None`` (a non-data payload, or nothing cached
        yet) always collapses the node (SCHEMA § parameter ports:
        card expansion is payload boxes only -- ports are
        real, always-visible dots, never hidden/revealed by
        expanding).
        """
        if summary == self._payload:
            return
        was_expanded = self._expanded
        self.prepareGeometryChange()
        self._payload = summary
        if summary is None:
            self._expanded = False
        self._rebuild_boxes()
        self._layout_ports()
        self.update()
        # A collapsed card that stays collapsed moves no anchors, so
        # skip the scene's edge re-path sweep (a session load feeds
        # every cached node through here).
        if was_expanded or self._expanded:
            self.expandedChanged.emit(self.node_id, self._expanded)

    @property
    def payload(self) -> PayloadSummary | None:
        """The current payload description (``None`` = collapsed-only)."""
        return self._payload

    @property
    def expanded(self) -> bool:
        """Whether the card is expanded (the nested payload box shows
        -- payload boxes only, SCHEMA § parameter ports)."""
        return self._expanded

    @property
    def expandable(self) -> bool:
        """Whether the chevron applies at all: a describable payload to
        show -- payload boxes only (SCHEMA § parameter ports:
        every input port is a real, always-visible dot, never
        hidden/revealed by expanding; gates :meth:`set_expanded`, the
        chevron's paint, and its hit test)."""
        return self._payload is not None

    def set_expanded(self, expanded: bool) -> None:
        """Expand/collapse the card (no-op unless :attr:`expandable`)."""
        expanded = bool(expanded) and self.expandable
        if expanded == self._expanded:
            return
        self.prepareGeometryChange()
        self._expanded = expanded
        self._rebuild_boxes()
        self._layout_ports()
        self.update()
        self.expandedChanged.emit(self.node_id, expanded)

    def _rebuild_boxes(self) -> None:
        for box in self._boxes.values():
            if box.scene() is not None:
                box.scene().removeItem(box)
            box.setParentItem(None)
        self._boxes = {}
        if self._expanded and self._payload is not None:
            box_rect = self._payload_box_rect()
            x = box_rect.left() + _M["payload_inset"]
            origin_y = box_rect.top() + _M["payload_inset"]
            for i, comp in enumerate(self._payload.components):
                box = ComponentBoxItem(
                    self, self.node_id, comp.name, _component_caption(comp)
                )
                box.setPos(x, origin_y + component_offset(i, _M))
                box.setOpacity(payload_dim(self.model.badge))
                box.set_selected(comp.name == self._selected_component)
                self._boxes[comp.name] = box
        self._sync_selected_component()

    # -- component row selection (SCHEMA § Node representation) -------------

    @property
    def selected_component(self) -> str | None:
        """The selected component's name, ``""`` for a selected
        primitive's own value, or ``None`` for no selection."""
        return self._selected_component

    def select_component(self, name: str | None) -> None:
        """Toggle component-row selection: selecting the already-
        selected ``name`` deselects it. Updates every row's
        ``selected`` flag and the table icon's position/visibility."""
        if name == self._selected_component:
            name = None
        self._selected_component = name
        for comp_name, box in self._boxes.items():
            box.set_selected(comp_name == name)
        self._table_icon.reposition()
        self.update()

    def _icon_anchor(self) -> QPointF | None:
        """The table icon's card-local anchor point for the current
        selection: a selected component box's top-left corner, or the
        payload header's top-left corner for a selected primitive
        (``""``); ``None`` while nothing is selected."""
        name = self._selected_component
        if name is None:
            return None
        if name == "":
            if self._payload is not None and self._payload.shape is not None:
                return self._payload_header_rect().topLeft()
            return None
        box = self._boxes.get(name)
        return box.pos() if box is not None else None

    def _sync_selected_component(self) -> None:
        """Drop the selection when it no longer names anything on the
        (possibly just-rebuilt) payload -- called at the end of
        :meth:`_rebuild_boxes`, so every path that can change the
        payload/expansion/box set funnels through here."""
        name = self._selected_component
        if name is not None:
            valid = (
                self._expanded
                and self._payload is not None
                and (
                    (name == "" and self._payload.shape is not None)
                    or name in self._boxes
                )
            )
            if not valid:
                self._selected_component = None
        self._table_icon.reposition()

    # -- feedback styling ---------------------------------------------------

    def set_glow(self, level: float) -> None:
        """Set the evaluation glow's level (0..1, ``0`` = none); repaints
        only when the level changes."""
        level = max(0.0, min(1.0, float(level)))
        if level != self._glow:
            self._glow = level
            self.update()

    def set_error_outline(self, on: bool) -> None:
        """Toggle the persistent red failure border (cleared on
        re-dirty or the next evaluation begin)."""
        if on != self._error_outline:
            self._error_outline = on
            self.update()

    # -- painting -----------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        rect = self._card_rect()
        selected = self.isSelected()

        if self._glow > 0:
            paint_card_glow(painter, rect, _M["card_radius"], self._glow)
        paint_card_shadow(painter, rect, _M["card_radius"])
        painter.setPen(self._border_pen(selected))
        body = QPainterPath()
        body.addRoundedRect(rect, _M["card_radius"], _M["card_radius"])
        painter.setBrush(QBrush(QColor(_C["card_fill"])))
        painter.drawPath(body)

        # Top bar (icon, title -- hidden while the inline editor is up).
        type_name = type(self.model.base).type_name
        self._paint_title_bar(
            painter,
            rect,
            type_name,
            None if self._editor is not None else self.model.title,
            selected,
        )

        # State badge: a colored glyph -- shape, not just hue,
        # separates it from the port dots.
        self._paint_badge(painter, self._badge_rect(), self.model.badge)

        # Cache-override radio + cached-payload dot, right of the badge.
        self._paint_cache_marks(painter)

        # Expand toggle: a centerc chevron in the toggle strip below
        # the body (only for expandable nodes) -- down while collapsed
        # (a pull handle to open), up while expanded (a pull handle to
        # close).
        if self.expandable:
            crect = self._chevron_rect()
            painter.setPen(resolved_pens().chevron)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            inset = _M["chevron_inset"]
            if self._expanded:  # chevron up
                path.moveTo(crect.left(), crect.bottom() - inset)
                path.lineTo(crect.center().x(), crect.top() + inset)
                path.lineTo(crect.right(), crect.bottom() - inset)
            else:  # chevron down
                path.moveTo(crect.left(), crect.top() + inset)
                path.lineTo(crect.center().x(), crect.bottom() - inset)
                path.lineTo(crect.right(), crect.top() + inset)
            painter.drawPath(path)

        # Nested payload box (dataset/primitive payload, expanded only).
        if self._expanded and self._payload is not None:
            self._paint_payload_box(painter)

    def _paint_payload_box(self, painter: QPainter) -> None:
        """The nested payload box: a mini-card-like rounded rect with a
        kind-colored left accent and header line (SCHEMA, "Node
        representation"), containing the component boxes (drawn as
        child items) inset one ``payload_inset`` deeper.  A non-clean
        node's box is dimmed (:func:`payload_dim` — the description is
        stale until the next pass)."""
        summary = self._payload
        assert summary is not None
        painter.save()
        painter.setOpacity(painter.opacity() * payload_dim(self.model.badge))
        box = self._payload_box_rect()
        currency = _PAYLOAD_CURRENCY.get(summary.kind)
        accent = QColor(style.CURRENCY_COLORS.get(currency, style.FALLBACK_COLOR))

        painter.setPen(resolved_pens().payload_border)
        painter.setBrush(QBrush(QColor(_C["payload_fill"])))
        painter.drawRoundedRect(box, _M["component_radius"], _M["component_radius"])
        accent_stripe = QRectF(
            box.left(), box.top(), _M["payload_inset"] / 2.0, box.height()
        )
        painter.fillRect(accent_stripe, accent)

        header = self._payload_header_rect()
        if summary.shape is not None:
            # Primitive: no addressable components -- the header line
            # itself is the selectable "row" (SCHEMA § Node
            # representation), carrying shape/unit/dtype.
            unit = summary.unit or "—"
            header_text = f"{summary.shape} · {unit} · {summary.dtype}"
            if self._selected_component == "":
                painter.fillRect(header, QColor(_C["component_selected_fill"]))
        else:
            header_text = summary.caption
        painter.setFont(resolved_fonts().payload_caption)
        painter.setPen(accent)
        painter.drawText(
            header.adjusted(_M["component_text_inset"], 0, 0, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            header_text,
        )
        painter.restore()

    # -- interaction ---------------------------------------------------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._cache_toggle_rect().contains(event.pos()):
            event.accept()
            if not self.model.cache_pinned:
                self.cacheToggled.emit(self.node_id, not self.model.force_cache)
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._expanded
            and self._payload is not None
            and self._payload.shape is not None
            and self._payload_header_rect().contains(event.pos())
        ):
            # A primitive payload has no component rows -- the header
            # line itself is the selectable "row" (SCHEMA § Node
            # representation).
            self.select_component("")
            if not self.isSelected():
                scene = self.scene()
                if scene is not None:
                    scene.clearSelection()
                self.setSelected(True)
            event.accept()
            return
        if self.expandable and self._toggle_rect().contains(event.pos()):
            self.set_expanded(not self._expanded)
            event.accept()
            return
        super().mousePressEvent(event)
        self.dragStarted.emit(self.node_id)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        self.dragEnded.emit()

    def mouseDoubleClickEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        """Double-click on the title text renames; anywhere else on the
        card (except the cache radio) toggles the payload dropdown."""
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        if self._title_rect().contains(event.pos()) and self._editor is None:
            self._editor = _TitleEditor(self, self.model.title)
            self._editor.setPos(
                self._title_rect().topLeft() + QPointF(-_M["editor_nudge"], 0)
            )
            self._editor.setTextWidth(self._title_rect().width())
            self._editor.setFocus()
            self.update()
            event.accept()
            return
        if not self._cache_toggle_rect().contains(event.pos()) and self.expandable:
            self.set_expanded(not self._expanded)
        event.accept()

    def _drop_editor(self) -> _TitleEditor | None:
        """Detach (and return) the current inline title editor, if any
        -- the teardown shared by :meth:`_commit_title` and
        :meth:`_abort_title_edit`."""
        editor, self._editor = self._editor, None
        if editor is not None:
            if editor.scene() is not None:
                editor.scene().removeItem(editor)
            editor.setParentItem(None)
        return editor

    def _commit_title(self, text: str) -> None:
        """Write the edited title through the model, then drop the editor."""
        self._drop_editor()
        text = text.strip()
        if text:
            self.model.title = text
        self.update()

    def _abort_title_edit(self) -> None:
        self._drop_editor()
        self.update()

    def itemChange(  # noqa: N802 (Qt API)
        self, change: QGraphicsItem.GraphicsItemChange, value: Any
    ) -> Any:
        if (
            change == QGraphicsItem.GraphicsItemChange.ItemPositionChange
            and not self._syncing_pos
        ):
            spacing = grid_snap("nodes")
            if spacing is not None:
                x, y = snap_point(value.x(), value.y(), spacing)
                return QPointF(x, y)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            if not self._syncing_pos:
                # Position drags write back through the model.
                self.model.set_position(self.x(), self.y())
            self.moved.emit(self.node_id)
        return super().itemChange(change, value)

    # -- model signal handlers -----------------------------------------------

    def _on_title_changed(self, _title: str) -> None:
        self.update()

    def _on_state_changed(self, badge: str) -> None:
        # Re-dim the nested payload display: a non-clean node's
        # description is stale until the next pass.
        dim = payload_dim(badge)
        for box in self._boxes.values():
            box.setOpacity(dim)
        self.update()

    def _on_model_position(self, x: float, y: float) -> None:
        if (x, y) != (self.x(), self.y()):
            self._syncing_pos = True
            try:
                self.setPos(x, y)
            finally:
                self._syncing_pos = False

    def _on_cache_marks_changed(self, _value: bool) -> None:
        # Same geometry either way -- a plain repaint, no
        # prepareGeometryChange.
        self.update()

    def _on_port_sides(self, _input_side: str, _output_side: str) -> None:
        """The canvas bar (or a session/template restore) moved this
        node's ports: rebuild the component boxes (a side change can
        move ``_body_h()``, hence ``_payload_box_rect()``, out from
        under their fixed positions -- same as ``set_payload`` /
        ``set_expanded``), re-place every dot, then let the scene
        re-path touching edges (the ``moved`` signal it already
        listens to for drags)."""
        self.prepareGeometryChange()
        self._rebuild_boxes()
        self._layout_ports()
        self.update()
        self.moved.emit(self.node_id)

    def refresh_output_kind(self) -> None:
        """Re-read the base node's :meth:`~_pva.base.nodes.abc.Node.
        output_kind` and update the output dot's color when it
        changed: a node whose output
        kind depends on its own parameters (Read's ``method``/
        ``scales``) must repaint its out-dot after an edit, not just
        after a fresh evaluation.  A cheap no-op when the kind is
        unchanged or this card has no output dot at all (a Leaf);
        overridden to a no-op on :class:`~.plotter_item.PlotterItem`,
        whose ``events`` dot's kind never depends on evaluation."""
        if self.out_port is None:
            return
        kind = self.model.base.output_kind()
        if kind != self.out_port.kind:
            self.out_port.kind = kind
            self.out_port.update()
