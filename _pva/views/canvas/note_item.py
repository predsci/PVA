"""Free sticky note canvas item (SCHEMA, "Notes"): :class:`NoteItem`.

A free note renders as a small card: a title band (always drawn -- the
only region surviving collapse) plus, expanded only, a padded, word-
wrapped body area that grows to fit its text.  It carries its own
absolute scene position, dragged freely like any other item.  A
*hosted* note (:mod:`.host_note_item`'s :class:`~.host_note_item.
HostNoteItem`) is a different item entirely -- a small corner icon plus
a fixed, non-draggable post-it -- sharing only the inline title/body
editing machinery, factored out here as :class:`_NoteEditMixin`.  Notes
never evaluate and carry no ports.

Painting reuses the shared shadow/chevron idioms from :mod:`.node_item`
(:func:`~..style.paint_card_shadow`, the up/down chevron path) but not
its ``_CardPaintMixin`` title-bar painter -- a note has no family
color or type icon, just the fixed ``sticky_*`` style tokens.  Inline
editing reuses :class:`~.node_item._TitleEditor` for the title
verbatim (single-line, Return commits) and adds :class:`_BodyEditor`
for the multi-line body (only Escape aborts; Return inserts a normal
line break).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Protocol

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFocusEvent,
    QFontMetricsF,
    QKeyEvent,
    QPainter,
    QPainterPath,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsSceneMouseEvent,
    QGraphicsTextItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from ..style import (
    CANVAS_COLORS,
    METRICS,
    Z_NOTE,
    Z_PORT,
    paint_card_shadow,
    resolved_fonts,
    resolved_pens,
    shadow_margin,
)
from .node_item import _TitleEditor
from .note_layout import NoteLayout, body_wrap_width, note_layout

if TYPE_CHECKING:
    from ...models.note import NoteModel

__all__ = ["NoteItem"]

_M = METRICS
_C = CANVAS_COLORS


class _BodyEditOwner(Protocol):
    """The owner surface :class:`_BodyEditor` needs (mirrors
    :class:`~.node_item._TitleEditOwner`)."""

    def _commit_body(self, text: str) -> None: ...

    def _abort_body_edit(self) -> None: ...


class _BodyEditor(QGraphicsTextItem):
    """A transient inline body editor (double-click -> edit -> commit),
    multi-line: only Escape aborts -- Return (and every other key)
    inserts normally, so a note's body can hold line breaks."""

    def __init__(self, owner: _BodyEditOwner, text: str) -> None:
        super().__init__(text, owner)  # type: ignore[arg-type]
        self._owner = owner
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextEditorInteraction)
        self.setZValue(Z_PORT + 1)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape:
            self._owner._abort_body_edit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt API)
        super().focusOutEvent(event)
        self._owner._commit_body(self.toPlainText())


class _NoteEditMixin:
    """Inline title/body editing, shared by :class:`NoteItem` (free)
    and :class:`~.host_note_item.HostNoteItem` (hosted): opening either
    transient editor at a caller-supplied rect, committing/aborting
    both, and the shared teardown.

    Mixed onto a :class:`~PySide6.QtWidgets.QGraphicsObject` subclass
    that owns a ``model`` (:class:`~_pva.models.note.NoteModel`) and
    sets ``self._title_editor`` / ``self._body_editor`` to ``None`` in
    its own ``__init__`` before either is ever opened.
    """

    def _open_title_editor(self, rect: QRectF) -> None:
        """Drop any open editor, then open the title editor at
        ``rect`` (its owner's own :meth:`_title_rect`)."""
        self._drop_editors()
        self._title_editor = _TitleEditor(self, self.model.title)  # type: ignore[attr-defined]
        self._title_editor.setPos(rect.topLeft() + QPointF(-_M["editor_nudge"], 0))
        self._title_editor.setTextWidth(rect.width())
        self._title_editor.setFocus()
        self.update()  # type: ignore[attr-defined]

    def _open_body_editor(self, rect: QRectF) -> None:
        """Drop any open editor, then open the body editor at ``rect``
        (its owner's own :meth:`_body_rect`)."""
        self._drop_editors()
        self._body_editor = _BodyEditor(self, self.model.body)  # type: ignore[attr-defined]
        self._body_editor.setPos(rect.topLeft())
        self._body_editor.setTextWidth(rect.width())
        self._body_editor.setFocus()
        self.update()  # type: ignore[attr-defined]

    def _drop_editors(self) -> None:
        """Detach whichever inline editor (title or body) is currently
        up -- the shared teardown for both commit and abort paths, and
        for a host icon press (which must drop an open editor before
        toggling collapse, SCHEMA "Notes")."""
        for attr in ("_title_editor", "_body_editor"):
            editor = getattr(self, attr, None)
            if editor is not None:
                if editor.scene() is not None:
                    editor.scene().removeItem(editor)
                editor.setParentItem(None)
                setattr(self, attr, None)

    def _commit_title(self, text: str) -> None:
        self._drop_editors()
        text = text.strip()
        if text:
            self.model.title = text  # type: ignore[attr-defined]
        self.update()  # type: ignore[attr-defined]

    def _abort_title_edit(self) -> None:
        self._drop_editors()
        self.update()  # type: ignore[attr-defined]

    def _commit_body(self, text: str) -> None:
        self._drop_editors()
        self.model.body = text  # type: ignore[attr-defined]
        self.update()  # type: ignore[attr-defined]

    def _abort_body_edit(self) -> None:
        self._drop_editors()
        self.update()  # type: ignore[attr-defined]

    def _measure_body_h(self) -> float:
        """The wrapped body text's height at :func:`~.note_layout.
        body_wrap_width`, via :class:`QFontMetricsF` (no live
        :class:`QGraphicsTextItem` needed while the body editor is
        closed)."""
        metrics = QFontMetricsF(resolved_fonts().sticky_body)
        width = body_wrap_width(_M)
        rect = metrics.boundingRect(
            QRectF(0, 0, width, 1_000_000.0),
            int(Qt.TextFlag.TextWordWrap),
            self.model.body,  # type: ignore[attr-defined]
        )
        return rect.height()


class NoteItem(_NoteEditMixin, QGraphicsObject):
    """One free sticky note, at its own absolute scene position.

    Parameters
    ----------
    model : NoteModel
        The wrapped note model.

    Signals
    -------
    moved(int)
        The note's scene position changed (drag or model-driven) --
        this note's id.
    dragStarted(int) / dragEnded()
        A press that may start a drag, and the matching release --
        mirrors ``NodeItem``'s pair; the
        scene relays these into its own move-coalescing signals.
    """

    moved = Signal(int)
    dragStarted = Signal(int)
    dragEnded = Signal()

    def __init__(self, model: NoteModel) -> None:
        super().__init__()
        self.model = model
        self.note_id = model.note_id
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        # construction default; GraphScene.apply_stacking owns the live value
        self.setZValue(Z_NOTE)
        self._syncing_pos = False
        self._title_editor: _TitleEditor | None = None
        self._body_editor: _BodyEditor | None = None
        model.titleChanged.connect(self._on_title_changed)
        model.bodyChanged.connect(self._on_body_changed)
        model.collapsedChanged.connect(self._on_collapsed_changed)
        model.positionChanged.connect(self._on_model_position)
        self._syncing_pos = True
        try:
            self.setPos(*model.position)
        finally:
            self._syncing_pos = False

    # -- live style refresh (the Settings window's Style page) --------------

    def refresh_style(self) -> None:
        """Pick up a live Style-page color/font/metrics edit: no cache
        of its own to drop (:meth:`_layout` already reads ``METRICS``
        fresh on every call), just a geometry/repaint notification."""
        self.prepareGeometryChange()
        self.update()

    # -- geometry ----------------------------------------------------------

    def _layout(self) -> NoteLayout:
        """The note's full layout (:mod:`.note_layout`), rebuilt from
        the current body text / collapsed state on every call -- cheap,
        pure geometry, not worth caching (mirrors ``NodeItem._layout``)."""
        return note_layout(
            self._measure_body_h(), collapsed=self.model.collapsed, metrics=_M
        )

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt API)
        halo = max(_M["bound_halo"], shadow_margin())
        layout = self._layout()
        return QRectF(-halo, -halo, layout.width + 2 * halo, layout.height + 2 * halo)

    def shape(self) -> QPainterPath:  # noqa: N802 (Qt API)
        """Hit-testing / rubber-band-selection geometry: the card rect
        grown by ``bound_halo`` only (mirrors ``NodeItem.shape``)."""
        halo = _M["bound_halo"]
        layout = self._layout()
        path = QPainterPath()
        path.addRect(
            QRectF(0, 0, layout.width, layout.height).adjusted(-halo, -halo, halo, halo)
        )
        return path

    def _title_rect(self) -> QRectF:
        layout = self._layout()
        pad = _M["sticky_pad"]
        right = layout.chevron_x - pad
        return QRectF(pad, 0, max(0.0, right - pad), layout.title_h)

    def _chevron_rect(self) -> QRectF:
        layout = self._layout()
        return QRectF(
            layout.chevron_x, layout.chevron_y, layout.chevron_size, layout.chevron_size
        )

    def _body_rect(self) -> QRectF:
        layout = self._layout()
        return QRectF(layout.body_x, layout.body_y, layout.body_w, layout.body_h)

    # -- painting ------------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        layout = self._layout()
        rect = QRectF(0, 0, layout.width, layout.height)
        pens = resolved_pens()

        paint_card_shadow(painter, rect, _M["sticky_radius"])
        painter.setPen(
            pens.selection_border if self.isSelected() else pens.sticky_border
        )
        painter.setBrush(QBrush(QColor(_C["sticky_fill"])))
        painter.drawRoundedRect(rect, _M["sticky_radius"], _M["sticky_radius"])

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(_C["sticky_title_fill"])))
        clip = QPainterPath()
        clip.addRoundedRect(rect, _M["sticky_radius"], _M["sticky_radius"])
        painter.setClipPath(clip)
        painter.drawRect(QRectF(0, 0, layout.width, layout.title_h))
        painter.setClipping(False)

        if self._title_editor is None:
            painter.setFont(resolved_fonts().sticky_title)
            painter.setPen(QColor(_C["sticky_title_text"]))
            painter.drawText(
                self._title_rect(),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.model.title,
            )

        crect = self._chevron_rect()
        painter.setPen(pens.chevron)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        inset = _M["chevron_inset"]
        if self.model.collapsed:  # chevron down -- a pull handle to open
            path.moveTo(crect.left(), crect.top() + inset)
            path.lineTo(crect.center().x(), crect.bottom() - inset)
            path.lineTo(crect.right(), crect.top() + inset)
        else:  # chevron up -- a pull handle to close
            path.moveTo(crect.left(), crect.bottom() - inset)
            path.lineTo(crect.center().x(), crect.top() + inset)
            path.lineTo(crect.right(), crect.bottom() - inset)
        painter.drawPath(path)

        if not self.model.collapsed and self._body_editor is None:
            painter.setFont(resolved_fonts().sticky_body)
            painter.setPen(QColor(_C["sticky_text"]))
            painter.drawText(
                self._body_rect(),
                int(Qt.TextFlag.TextWordWrap)
                | Qt.AlignmentFlag.AlignLeft
                | Qt.AlignmentFlag.AlignTop,
                self.model.body,
            )

    # -- interaction ---------------------------------------------------------

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        if self._chevron_rect().contains(event.pos()):
            self.model.collapsed = not self.model.collapsed
            event.accept()
            return
        super().mousePressEvent(event)
        self.dragStarted.emit(self.note_id)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        self.dragEnded.emit()

    def mouseDoubleClickEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if self._title_rect().contains(event.pos()) and self._title_editor is None:
            self._open_title_editor(self._title_rect())
            event.accept()
            return
        if (
            not self.model.collapsed
            and self._body_rect().contains(event.pos())
            and self._body_editor is None
        ):
            self._open_body_editor(self._body_rect())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def itemChange(  # noqa: N802 (Qt API)
        self, change: QGraphicsItem.GraphicsItemChange, value: object
    ) -> object:
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            if not self._syncing_pos:
                self.model.set_position(self.x(), self.y())
            self.moved.emit(self.note_id)
        return super().itemChange(change, value)

    # -- model signal handlers ---------------------------------------------

    def _on_model_position(self, x: float, y: float) -> None:
        if (x, y) != (self.x(), self.y()):
            self._syncing_pos = True
            try:
                self.setPos(x, y)
            finally:
                self._syncing_pos = False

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
        :meth:`~.group_item.GroupCardItem.detach`): called by the scene
        before dropping the item."""
        for signal, handler in (
            (self.model.titleChanged, self._on_title_changed),
            (self.model.bodyChanged, self._on_body_changed),
            (self.model.collapsedChanged, self._on_collapsed_changed),
            (self.model.positionChanged, self._on_model_position),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(handler)
