"""Hosted sticky note canvas item (SCHEMA, "Notes"): :class:`HostNoteItem`.

A note hosted on a node or group renders as a small circular icon
sitting just outside its host's corner, plus a fixed post-it that pops
up above and to the right of the icon when expanded -- pressing the
icon toggles between the two; the post-it is never draggable, and
always follows its host (:meth:`HostNoteItem.reanchor`, called by the
scene whenever the host's own geometry changes).

Unlike a free :class:`~.note_item.NoteItem`, this item is
**Selectable only** (no move flag, no position write-back: its scene
position is entirely derived from its host, via the injected
``host_corner`` callable re-resolved on every :meth:`reanchor` call --
never cached across a group rebuild).  Inline title/body editing reuses
:class:`~.note_item._NoteEditMixin` verbatim.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ..style import (
    CANVAS_COLORS,
    METRICS,
    Z_NOTE,
    icon_glyph,
    paint_card_shadow,
    resolved_fonts,
    resolved_pens,
    shadow_margin,
)
from .note_item import _NoteEditMixin
from .note_layout import HostNoteLayout, host_note_layout

if TYPE_CHECKING:
    from ...models.note import NoteModel

__all__ = ["HostNoteItem"]

_M = METRICS
_C = CANVAS_COLORS

#: ``() -> QPointF | None`` -- the host's current corner point in scene
#: coordinates (:meth:`~.node_item._CardPaintMixin.note_corner_scene`),
#: or ``None`` while the host has no live item (hidden inside a
#: collapsed ancestor, or torn down mid-rebuild) -- re-resolved fresh
#: on every :meth:`HostNoteItem.reanchor` call.
HostCorner = Callable[[], QPointF | None]


class HostNoteItem(_NoteEditMixin, QGraphicsObject):
    """One hosted note: a corner icon, plus its expand-only post-it.

    Parameters
    ----------
    model : NoteModel
        The wrapped note model (``model.host`` names the node/group).
    host_corner : callable
        ``() -> QPointF | None`` -- the host's current corner point in
        scene coordinates; re-resolved on every :meth:`reanchor` call
        rather than cached (survives a group rebuild tearing down and
        recreating the host's own card/box item).
    """

    def __init__(self, model: NoteModel, host_corner: HostCorner) -> None:
        super().__init__()
        self.model = model
        self.note_id = model.note_id
        self._host_corner = host_corner
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        # construction default; GraphScene.apply_stacking owns the live value
        self.setZValue(Z_NOTE)
        self._title_editor = None
        self._body_editor = None
        model.titleChanged.connect(self._on_title_changed)
        model.bodyChanged.connect(self._on_body_changed)
        model.collapsedChanged.connect(self._on_collapsed_changed)
        self.reanchor()

    # -- geometry ----------------------------------------------------------

    def reanchor(self) -> None:
        """Re-resolve :attr:`_host_corner` and move to it, offset by
        ``sticky_icon_offset`` up and to the right -- a no-op while the
        host has no live item (the scene hides this item instead,
        :meth:`~.canvas.scene.GraphScene._apply_note_visibility`)."""
        corner = self._host_corner()
        if corner is None:
            return
        off = float(_M["sticky_icon_offset"])
        self.setPos(corner.x() + off, corner.y() - off)

    def refresh_style(self) -> None:
        """Pick up a live Style-page color/font/metrics edit: no cache
        of its own to drop (:meth:`_layout` already reads ``METRICS``
        fresh on every call) beyond the anchor offset itself, which
        :meth:`reanchor` re-derives."""
        self.reanchor()
        self.prepareGeometryChange()
        self.update()

    def _layout(self) -> HostNoteLayout:
        """The item's full layout (:mod:`.note_layout`), rebuilt from
        the current body text / collapsed state on every call (mirrors
        ``NoteItem._layout``)."""
        return host_note_layout(
            self._measure_body_h(), collapsed=self.model.collapsed, metrics=_M
        )

    def _icon_rect(self) -> QRectF:
        r = self._layout().icon_r
        return QRectF(-r, -r, 2 * r, 2 * r)

    def _popup_rect(self) -> QRectF:
        layout = self._layout()
        return QRectF(layout.popup_x, layout.popup_y, layout.popup_w, layout.popup_h)

    def _title_rect(self) -> QRectF:
        layout = self._layout()
        pad = float(_M["sticky_pad"])
        return QRectF(
            layout.popup_x + pad,
            layout.popup_y,
            layout.popup_w - 2 * pad,
            layout.title_h,
        )

    def _body_rect(self) -> QRectF:
        layout = self._layout()
        return QRectF(layout.body_x, layout.body_y, layout.body_w, layout.body_h)

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        halo = max(_M["bound_halo"], shadow_margin())
        icon = self._icon_rect().adjusted(-halo, -halo, halo, halo)
        if self.model.collapsed:
            return icon
        popup = self._popup_rect().adjusted(-halo, -halo, halo, halo)
        return icon.united(popup)

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        """Hit-testing / rubber-band-selection geometry: the icon
        ellipse alone while collapsed, else its **union**
        (:meth:`QPainterPath.united`, never an odd-even combined path,
        which would punch a hole) with the popup rect."""
        path = QPainterPath()
        path.addEllipse(self._icon_rect())
        if not self.model.collapsed:
            popup_path = QPainterPath()
            popup_path.addRect(self._popup_rect())
            path = path.united(popup_path)
        return path

    # -- painting -----------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        pens = resolved_pens()
        if not self.model.collapsed:
            layout = self._layout()
            popup_rect = self._popup_rect()
            paint_card_shadow(painter, popup_rect, _M["sticky_radius"])
            painter.setPen(pens.sticky_border)
            painter.setBrush(QBrush(QColor(_C["sticky_fill"])))
            painter.drawRoundedRect(
                popup_rect, _M["sticky_radius"], _M["sticky_radius"]
            )

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(_C["sticky_title_fill"])))
            clip = QPainterPath()
            clip.addRoundedRect(popup_rect, _M["sticky_radius"], _M["sticky_radius"])
            painter.setClipPath(clip)
            painter.drawRect(
                QRectF(
                    popup_rect.x(), popup_rect.y(), popup_rect.width(), layout.title_h
                )
            )
            painter.setClipping(False)

            if self._title_editor is None:
                painter.setFont(resolved_fonts().sticky_title)
                painter.setPen(QColor(_C["sticky_title_text"]))
                painter.drawText(
                    self._title_rect(),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    self.model.title,
                )

            if self._body_editor is None:
                painter.setFont(resolved_fonts().sticky_body)
                painter.setPen(QColor(_C["sticky_text"]))
                painter.drawText(
                    self._body_rect(),
                    int(Qt.TextFlag.TextWordWrap)
                    | Qt.AlignmentFlag.AlignLeft
                    | Qt.AlignmentFlag.AlignTop,
                    self.model.body,
                )

        icon_rect = self._icon_rect()
        painter.setPen(
            pens.selection_border if self.isSelected() else pens.sticky_icon_border
        )
        painter.setBrush(QBrush(QColor(_C["sticky_icon_fill"])))
        painter.drawEllipse(icon_rect)
        painter.setFont(resolved_fonts().sticky_icon)
        painter.setPen(QColor(_C["sticky_icon_glyph"]))
        painter.drawText(
            icon_rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextDontClip,
            icon_glyph("note"),
        )

    # -- interaction ---------------------------------------------------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._icon_rect().contains(event.pos()):
            self._drop_editors()
            self.model.collapsed = not self.model.collapsed
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if not self.model.collapsed:
            if self._title_rect().contains(event.pos()) and self._title_editor is None:
                self._open_title_editor(self._title_rect())
                event.accept()
                return
            if self._body_rect().contains(event.pos()) and self._body_editor is None:
                self._open_body_editor(self._body_rect())
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    # -- model signal handlers ---------------------------------------------

    def _on_title_changed(self, _title: str) -> None:
        self.prepareGeometryChange()
        self.update()

    def _on_body_changed(self, _body: str) -> None:
        self.prepareGeometryChange()
        self.update()

    def _on_collapsed_changed(self, _collapsed: bool) -> None:
        self.prepareGeometryChange()
        self.update()

    # -- lifecycle -------------------------------------------------------

    def detach(self) -> None:
        """Disconnect every model signal connection (mirrors
        :meth:`~.note_item.NoteItem.detach`): called by the scene
        before dropping the item."""
        for signal, handler in (
            (self.model.titleChanged, self._on_title_changed),
            (self.model.bodyChanged, self._on_body_changed),
            (self.model.collapsedChanged, self._on_collapsed_changed),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(handler)
