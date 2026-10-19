"""The Plotter card: a viewport as a node (SCHEMA § Plotter), split out
of :mod:`.node_item` since its circular geometry shares only
construction bookkeeping and border-pen selection with :class:`~.
node_item.NodeItem`, not its card painting.

The "+" dot is gone -- a plain ``events`` **output** dot
(:attr:`PlotterItem.out_port`, role ``'output'``) sits at 3 o'clock,
same diamond glyph as every other output port (just a distinguishing
fill hue, ``CANVAS_COLORS["event_port"]``).  Dragging from it starts an
ordinary ghost edge (the scene never special-cases it); the drop
resolves at connect time (``controllers/editing.py``, ``base/arming.
py``'s ``resolve_event_edge``): only a Pick Point / Pick Mesh / Track
Camera holder is accepted, refusing anything else with a terminal
reason -- an explicit ``src_port`` edge (templates, sessions,
``_add_batch``) still loads and draws normally, so a hand-wired
Plotter -> Accumulator edge from an old file survives, just cannot be
*drawn* fresh from the dot.  The Plotter's ``events`` dict is unchanged
(three named events still exist for edge routing/session
compatibility) -- :meth:`PlotterItem.event_anchor` resolves every name
to the same ``events`` dot, so an existing session's event edges still
route correctly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QGraphicsObject,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ...base.nodes.abc import Kind
from .. import style
from ..style import (
    METRICS,
    paint_card_glow,
    paint_card_shadow,
    resolved_fonts,
    shadow_margin,
)
from .card_layout import side_normal
from .node_item import NodeItem, PortDot, tooltip_text

if TYPE_CHECKING:
    from ...models.node import NodeModel

__all__ = ["PlotterItem"]

#: Short alias for the canvas metrics table, matching ``node_item.py``'s
#: ``_M`` convention (a by-value binding still tracks stylesheet
#: overrides -- the dict is mutated in place, never reassigned).
_M = METRICS

#: The ``events`` dot's hover tooltip (:func:`~.node_item.port_tooltip`
#: renders it as ``"events — <this text>"``).
_EVENTS_DOC = "Interaction events — connect to a Pick Point, Pick Mesh, or Track Camera"


#: The frame caption painted near the bottom of each Plotter card, by
#: node type name (:func:`frame_caption`).
_FRAME_CAPTIONS: dict[str, str] = {"XYZ Plotter": "XYZ", "RTP Plotter": "RTP"}


def frame_caption(type_name: str) -> str | None:
    """The caption a Plotter card of ``type_name`` paints beneath its
    title ("XYZ" / "RTP"), or ``None`` for a type with no frame cue."""
    return _FRAME_CAPTIONS.get(type_name)


class PlotterItem(NodeItem):
    """A Plotter node's circular card (SCHEMA, Plotter).

    A circle (TOML metric ``plotter_diameter``), family-colored fill,
    centerc title, the ``scene`` input dot at 9 o'clock, and a plain
    ``events`` output dot (:attr:`out_port`) at 3 o'clock -- dragging
    from it connects to a Pick Point / Pick Mesh / Track Camera holder.
    No expand toggle or nested payload box -- a Plotter is
    never evaluated and has no payload.

    Deliberately does not call :meth:`NodeItem.__init__` (its per-node
    side-placed port layout and payload-box bookkeeping do not apply to
    a circular card); :meth:`NodeItem._init_state` provides the shared
    construction bookkeeping (flags, z-value, feedback state, model
    signal connects) both classes need.
    """

    def __init__(self, model: NodeModel) -> None:
        QGraphicsObject.__init__(self)
        self._init_state(model)
        node = model.base

        diameter = _M["plotter_diameter"]
        scene_port = node.inputs["scene"]
        self.in_ports: dict[str, PortDot] = {
            "scene": PortDot(
                self,
                self.node_id,
                "input",
                "scene",
                scene_port.accepted[0] if scene_port.accepted else None,
                optional=scene_port.optional,
                doc=scene_port.doc,
            )
        }
        self.in_ports["scene"].setPos(0, diameter / 2)  # 9 o'clock

        self.out_port = PortDot(
            self,
            self.node_id,
            "output",
            "events",
            Kind("dataset", "stack"),
            doc=_EVENTS_DOC,
        )
        self._place_out_port()

        self._syncing_pos = True
        try:
            self.setPos(*model.position)
        finally:
            self._syncing_pos = False
        self.setToolTip(tooltip_text(type(node).type_name, self.node_id))

    # -- geometry ------------------------------------------------------------

    def _place_out_port(self) -> None:
        """The ``events`` dot sits at 3 o'clock (the old "+" dot's own
        spot -- a Plotter has no whole-payload output, so the point was
        free)."""
        diameter = _M["plotter_diameter"]
        self.out_port.setPos(diameter, diameter / 2)

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        halo = max(_M["bound_halo"], shadow_margin())
        d = _M["plotter_diameter"]
        return QRectF(-halo, -halo, d + 2 * halo, d + 2 * halo)

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        """Hit-testing / rubber-band-selection geometry: the circle
        grown by ``bound_halo`` only -- excludes the painted shadow's
        extra margin (mirrors :meth:`~.node_item.NodeItem.shape`)."""
        halo = _M["bound_halo"]
        path = QPainterPath()
        path.addEllipse(self._circle_rect().adjusted(-halo, -halo, halo, halo))
        return path

    def _circle_rect(self) -> QRectF:
        d = _M["plotter_diameter"]
        return QRectF(0, 0, d, d)

    def _note_corner(self) -> QPointF:
        """The circle's own 45°-above-right point (SCHEMA, "Notes") --
        overrides ``NodeItem._note_corner``'s rectangular-card top-right
        hook, which is wrong for a circular card."""
        d = _M["plotter_diameter"]
        r = d / 2.0
        half_root2 = 0.5**0.5
        return QPointF(r + r * half_root2, r - r * half_root2)

    def _title_rect(self) -> QRectF:
        return self._circle_rect()

    def _badge_rect(self) -> QRectF:
        size = _M["badge_size"]
        d = _M["plotter_diameter"]
        return QRectF(d / 2 - size / 2, _M["glyph_inset"], size, size)

    def _cache_toggle_rect(self) -> QRectF:
        """No cache toggle on a Plotter -- its cache is viewport-managed
        (``controllers/viewport.py`` force-clears a clean Plot's cache
        on every render). Empty for defensive parity with
        :meth:`~.node_item.NodeItem._cache_toggle_rect`."""
        return QRectF()

    # -- anchors (scene coordinates) ------------------------------------------

    def output_anchor(self) -> QPointF:
        """A Plotter has no whole-payload output; same spot as the
        ``events`` dot (3 o'clock) -- unused now that
        :meth:`event_anchor` never falls back to it, kept for interface
        parity with :class:`~.node_item.NodeItem`."""
        d = _M["plotter_diameter"]
        return self.mapToScene(QPointF(d, d / 2))

    def event_anchor(self, name: str) -> QPointF:
        """The scene-coordinate anchor for event ``name`` -- the plain
        ``events`` dot, for every name (one dot represents all three
        declared events; existing session event edges still route)."""
        return self.out_port.anchor()

    # -- normals (port sides) --------------------------------------------------
    #
    # A Plotter's circular card keeps its fixed 9/3 o'clock ports
    # regardless of the model's declared input_side/output_side
    # (``supports_port_sides = False``) -- these are hardcoded rather
    # than delegating to ``side_normal(model.input_side)`` so a
    # corrupted/hand-edited session's stray sides on a Plotter node
    # can never desync its normals from its actually-fixed geometry.

    def input_normal(self, port: str) -> QPointF:
        return QPointF(*side_normal("left"))

    def output_normal(self) -> QPointF:
        return QPointF(*side_normal("right"))

    def event_normal(self, name: str) -> QPointF:
        return QPointF(*side_normal("right"))

    def component_normal(self, component: str | None) -> QPointF:
        return QPointF(*side_normal("right"))

    def _on_port_sides(self, _input_side: str, _output_side: str) -> None:
        """No-op: the circular card's ports never move (see the normals
        note above) -- overrides ``NodeItem._on_port_sides``, whose
        ``_layout_ports()`` call assumes the rectangular, side-placed
        card layout this class does not use."""

    def refresh_output_kind(self) -> None:
        """No-op: overrides ``NodeItem.refresh_output_kind`` -- a
        Plotter has no output (``output_kind()`` is always ``None``);
        :attr:`out_port` is the fixed-kind ``events`` dot, never
        recolored by node dirtying."""

    # -- live style refresh (the Settings window's Style page) --------------

    def refresh_style(self) -> None:
        """Circular-card override of :meth:`~.node_item.NodeItem.
        refresh_style`: that one's ``_layout_ports()`` assumes the
        rectangular, side-placed layout (see :meth:`_on_port_sides`) --
        re-place this card's own fixed 9/3 o'clock ports from the
        (possibly changed) ``plotter_diameter`` instead."""
        self._icon = QIcon()
        self.prepareGeometryChange()
        diameter = _M["plotter_diameter"]
        self.in_ports["scene"].setPos(0, diameter / 2)
        self._place_out_port()
        self.update()

    # -- painting -----------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        rect = self._circle_rect()
        selected = self.isSelected()

        if self._glow > 0:
            paint_card_glow(painter, rect, 0.0, self._glow, ellipse=True)
        paint_card_shadow(painter, rect, 0.0, ellipse=True)
        painter.setPen(self._border_pen(selected))
        type_name = type(self.model.base).type_name
        painter.setBrush(QBrush(style.title_color(type_name, selected)))
        painter.drawEllipse(rect)

        if self._editor is None:
            painter.setFont(resolved_fonts().title)
            painter.setPen(QColor(style.CANVAS_COLORS["title_text"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.model.title)

        caption = frame_caption(type_name)
        if caption is not None:
            self._paint_frame_caption(painter, rect, caption)

        self._paint_badge(painter, self._badge_rect(), self.model.badge)

    def _paint_frame_caption(
        self, painter: QPainter, rect: QRectF, caption: str
    ) -> None:
        """A small frame caption ("XYZ" / "RTP") near the bottom of the
        circle -- the one visible cue to which frame this card renders
        in: Cartesian through the viewport transform, or ``(r, t, p)``
        raw."""
        painter.setFont(resolved_fonts().caption)
        painter.setPen(QColor(style.CANVAS_COLORS["caption_text"]))
        caption_rect = rect.adjusted(0, 0, 0, -_M["plotter_caption_gap"])
        painter.drawText(
            caption_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
            caption,
        )

    # -- interaction (no expand toggle, no cache toggle on a Plotter: its
    # cache is viewport-managed) ----------------------------------------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        QGraphicsObject.mousePressEvent(self, event)
