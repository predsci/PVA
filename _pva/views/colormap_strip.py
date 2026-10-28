"""``ColormapStrip``: the interactive gradient-stop colormap editor.

A hand-rolled :class:`QWidget` painting the colormap as a horizontal
gradient band, a grayscale (Oklab lightness) band directly under it and
a track of draggable color stops beneath both.

- Drag a stop to move it along the scalar range; the first and last
  stops keep their position (only their color changes) and an interior
  stop stays strictly between its neighbors.
- Click a stop to select it (drawn with a selection ring); click empty
  space to clear the selection.  Delete or Backspace removes the
  selected interior stop.
- Double-click empty space to add a stop (colored from the gradient at
  that position, and selected); double-click a stop to ask for a new
  color (:attr:`stopActivated` -- the widget never opens a picker
  itself); right-click an interior stop to delete it.
- A small readout follows the mouse over the bands, showing the
  position and ``#rrggbb`` color under the cursor (snapped to a stop
  while one is within reach or being dragged).
- :attr:`changed` fires after every edit that alters the stops or the
  interpolation; :attr:`selectionChanged` fires when the selected stop
  changes.

The hit-testing and edit primitives (:meth:`ColormapStrip.to_widget`,
:meth:`~ColormapStrip.from_widget`, :meth:`~ColormapStrip.stop_at`,
:meth:`~ColormapStrip.add_stop`, :meth:`~ColormapStrip.move_stop`,
:meth:`~ColormapStrip.set_color`, :meth:`~ColormapStrip.remove_stop`)
are public so tests drive the same paths the mouse handlers use.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..base.custom_colormaps import (
    INTERPOLATIONS,
    SAMPLES,
    CustomColormap,
    lightness,
    normalize_stop_color,
)
from . import style

__all__ = ["ColormapStrip"]

#: Smallest position gap kept between neighboring stops.
MIN_GAP = 1e-3

_DEFAULT_STOPS: tuple[tuple[float, str], ...] = ((0.0, "#000000"), (1.0, "#ffffff"))


def _row_image(rgba: np.ndarray) -> QImage:
    """A ``(n, 4)`` float RGBA table as an ``n`` x 1 image."""
    data = (np.clip(np.asarray(rgba), 0.0, 1.0) * 255).astype(np.uint8)
    data = np.ascontiguousarray(data[None, :, :4])
    width = data.shape[1]
    image = QImage(data.data, width, 1, width * 4, QImage.Format.Format_RGBA8888)
    return image.copy()


class ColormapStrip(QWidget):
    """The gradient-stop colormap editor (see the module docstring)."""

    #: Emitted after the stops or the interpolation change.
    changed = Signal()

    #: Emitted when the selected stop changes.
    selectionChanged = Signal()

    #: Emitted with the stop's index on a double-click on a stop.
    stopActivated = Signal(int)

    #: Horizontal and top margins, and the heights (pixels) of the
    #: lightness band, the gap above it and the stop track plus labels
    #: below the gradient.
    _SIDE = 14
    _TOP = 8
    _LIGHT_H = 8
    _GAP = 3
    _TRACK_H = 30

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stops: list[list] = [list(s) for s in _DEFAULT_STOPS]
        self._interp = "linear"
        self._drag: int | None = None
        self._selected: int | None = None
        self._hover: QPointF | None = None
        self.setMinimumSize(260, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def sizeHint(self) -> QSize:
        return QSize(380, 160)

    # -- state ---------------------------------------------------------------

    def stops(self) -> tuple[tuple[float, str], ...]:
        """The color stops, left to right."""
        return tuple((s[0], s[1]) for s in self._stops)

    def set_stops(self, stops: Sequence[tuple[float, str]]) -> None:
        """Replace the stops (validated like
        :class:`~_pva.base.custom_colormaps.CustomColormap`); emits
        :attr:`changed` once when they differ.

        Raises
        ------
        ~_pva.base.errors.ValidationError
            If ``stops`` is not a legal colormap.
        """
        cmap = CustomColormap("_", tuple(stops), self._interp)  # type: ignore[arg-type]
        new = [list(s) for s in cmap.stops]
        if new == self._stops:
            return
        self._stops = new
        self._drag = None
        self._clear_selection()
        self.update()
        self.changed.emit()

    def selected(self) -> int | None:
        """The selected stop's index, or None."""
        return self._selected

    def set_selected(self, index: int | None) -> None:
        """Select stop ``index`` (None clears; an unknown index is
        ignored); emits :attr:`selectionChanged` on a change."""
        if index is not None and not 0 <= index < len(self._stops):
            return
        if index == self._selected:
            return
        self._selected = index
        self.update()
        self.selectionChanged.emit()

    def _clear_selection(self) -> None:
        self.set_selected(None)

    def interp(self) -> str:
        """The interpolation mode."""
        return self._interp

    def set_interp(self, interp: str) -> None:
        """Set the interpolation mode (one of ``INTERPOLATIONS``)."""
        if interp not in INTERPOLATIONS:
            raise ValueError(f"unknown interpolation {interp!r}")
        if interp == self._interp:
            return
        self._interp = interp
        self.update()
        self.changed.emit()

    def colormap(self, name: str = "_") -> CustomColormap:
        """The strip as a :class:`CustomColormap` called ``name``."""
        return CustomColormap(name, self.stops(), self._interp)  # type: ignore[arg-type]

    # -- geometry ------------------------------------------------------------

    def strip_rect(self) -> QRectF:
        """The gradient band in widget coordinates."""
        below = self._GAP + self._LIGHT_H + self._TRACK_H
        return QRectF(
            self._SIDE,
            self._TOP,
            max(1.0, self.width() - 2 * self._SIDE),
            max(1.0, self.height() - self._TOP - below),
        )

    def lightness_rect(self) -> QRectF:
        """The grayscale lightness band directly under the gradient."""
        rect = self.strip_rect()
        return QRectF(rect.left(), rect.bottom() + self._GAP, rect.width(), self._LIGHT_H)

    def track_y(self) -> float:
        """The widget y of the stop markers' track."""
        radius = float(style.METRICS["curve_point_r"])
        return self.lightness_rect().bottom() + 4 + radius + 1

    def to_widget(self, x: float) -> float:
        """The widget x of scalar position ``x``."""
        rect = self.strip_rect()
        return rect.left() + x * rect.width()

    def from_widget(self, pos: QPointF) -> float:
        """The scalar position of widget position ``pos`` (clamped to
        0..1)."""
        rect = self.strip_rect()
        return min(1.0, max(0.0, (pos.x() - rect.left()) / rect.width()))

    def stop_at(self, pos: QPointF, radius: float | None = None) -> int | None:
        """The index of the stop marker within ``radius`` pixels of
        ``pos`` (the nearest), or None.  ``radius`` defaults to
        ``style.METRICS["curve_hit_r"]``."""
        if radius is None:
            radius = float(style.METRICS["curve_hit_r"])
        track = self.track_y()
        best: tuple[float, int] | None = None
        for index, (x, _color) in enumerate(self._stops):
            dist = float(np.hypot(self.to_widget(x) - pos.x(), track - pos.y()))
            if dist <= radius and (best is None or dist < best[0]):
                best = (dist, index)
        return None if best is None else best[1]

    def marker_pos(self, index: int) -> QPointF:
        """The widget position of stop ``index``'s marker."""
        return QPointF(self.to_widget(self._stops[index][0]), self.track_y())

    # -- editing -------------------------------------------------------------

    def add_stop(self, x: float, color: str | None = None) -> int | None:
        """Insert a stop at ``x``; the new index, or None when ``x`` is
        within :data:`MIN_GAP` of an existing stop or at either end.
        ``color`` defaults to the gradient's color at ``x``."""
        xs = [s[0] for s in self._stops]
        if any(abs(px - x) < MIN_GAP for px in xs):
            return None
        slot = bisect.bisect(xs, x)
        if slot == 0 or slot == len(xs):
            return None
        if color is None:
            color = self.colormap().color_at(x)
        else:
            color = normalize_stop_color(color)
        self._stops.insert(slot, [float(x), color])
        self.update()
        self.changed.emit()
        return slot

    def move_stop(self, index: int, x: float) -> bool:
        """Move stop ``index`` toward ``x``: an interior stop clamps
        between its neighbors, an endpoint keeps its position.  True
        when something changed."""
        if not 0 < index < len(self._stops) - 1:
            return False
        lo = self._stops[index - 1][0] + MIN_GAP
        hi = self._stops[index + 1][0] - MIN_GAP
        x = min(hi, max(lo, float(x)))
        if self._stops[index][0] == x:
            return False
        self._stops[index][0] = x
        self.update()
        self.changed.emit()
        return True

    def set_color(self, index: int, color: str) -> bool:
        """Recolor stop ``index`` (normalized to ``#rrggbb``).  True
        when the color changed.

        Raises
        ------
        ~_pva.base.errors.ValidationError
            If ``color`` is not a color.
        """
        normalized = normalize_stop_color(color)
        if not 0 <= index < len(self._stops):
            return False
        if self._stops[index][1] == normalized:
            return False
        self._stops[index][1] = normalized
        self.update()
        self.changed.emit()
        return True

    def remove_stop(self, index: int) -> bool:
        """Delete interior stop ``index``; False for an endpoint or an
        unknown index."""
        if not 0 < index < len(self._stops) - 1:
            return False
        del self._stops[index]
        self._drag = None
        self._clear_selection()
        self.update()
        self.changed.emit()
        return True

    # -- hover ---------------------------------------------------------------

    def _hover_area(self) -> QRectF:
        rect = self.strip_rect()
        return QRectF(
            rect.left(), rect.top(), rect.width(), self.track_y() + 10 - rect.top()
        )

    def hover_coords(self) -> tuple[float, str] | None:
        """The ``(position, "#rrggbb")`` the readout shows, or None when
        the mouse is not over the bands.  Snaps to a stop's exact values
        while one is being dragged or within the hit radius; otherwise
        it is the gradient color under the cursor."""
        if self._hover is None or not self._hover_area().contains(self._hover):
            return None
        index = self._drag if self._drag is not None else self.stop_at(self._hover)
        if index is not None and 0 <= index < len(self._stops):
            x, color = self._stops[index]
            return x, color
        x = self.from_widget(self._hover)
        return x, self.colormap().color_at(x)

    @staticmethod
    def readout_text(x: float, color: str) -> str:
        """The readout label for position ``x`` and ``color``."""
        return f"{x:.3f}  {color}"

    # -- mouse ---------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        hit = self.stop_at(pos)
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_selected(hit)
            self._drag = hit
            self.setFocus()
        elif event.button() == Qt.MouseButton.RightButton and hit is not None:
            self.remove_stop(hit)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover = event.position()
        if self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move_stop(self._drag, self.from_widget(event.position()))
        self.update()
        event.accept()

    def leaveEvent(self, event) -> None:
        self._hover = None
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag = None
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            hit = self.stop_at(pos)
            if hit is not None:
                self.stopActivated.emit(hit)
            else:
                self._drag = self.add_stop(self.from_widget(pos))
                self.set_selected(self._drag)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._selected is not None:
                self.remove_stop(self._selected)
            event.accept()
            return
        super().keyPressEvent(event)

    # -- painting ------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        text = palette.windowText().color()
        accent = palette.highlight().color()
        rect = self.strip_rect()
        gray_rect = self.lightness_rect()

        table = self.colormap().sample(SAMPLES)
        painter.drawImage(rect, _row_image(table))
        level = lightness(table)
        gray = np.repeat(np.clip(level, 0.0, 1.0)[:, None], 3, axis=1)
        gray = np.concatenate([gray, np.ones((len(gray), 1))], axis=1)
        painter.drawImage(gray_rect, _row_image(gray))

        painter.setPen(QPen(text, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        painter.drawRect(gray_rect)

        track = self.track_y()
        radius = float(style.METRICS["curve_point_r"])
        halo = QColor(style.CANVAS_COLORS["curve_point_selected"])
        for index, (x, color) in enumerate(self._stops):
            center = QPointF(self.to_widget(x), track)
            if index == self._selected:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(halo)
                painter.drawEllipse(center, radius + 3, radius + 3)
                painter.setBrush(QColor(color))
                painter.setPen(QPen(QColor(style.SELECTION_COLOR), 2))
                painter.drawEllipse(center, radius + 1, radius + 1)
            else:
                painter.setBrush(QColor(color))
                painter.setPen(QPen(accent, 1.5))
                painter.drawEllipse(center, radius, radius)

        painter.setPen(QPen(text, 1))
        metrics = painter.fontMetrics()
        base = track + radius + 4 + metrics.ascent()
        painter.drawText(QPointF(rect.left(), base), "0")
        painter.drawText(
            QPointF(rect.right() - metrics.horizontalAdvance("1"), base), "1"
        )
        self._paint_readout(painter, rect)
        painter.end()

    def _paint_readout(self, painter: QPainter, rect: QRectF) -> None:
        coords = self.hover_coords()
        if coords is None or self._hover is None:
            return
        palette = self.palette()
        painter.setFont(style.canvas_font("caption"))
        text = self.readout_text(*coords)
        metrics = painter.fontMetrics()
        pad = 3.0
        width = metrics.horizontalAdvance(text) + 2 * pad
        height = metrics.height() + 2 * pad
        left = self._hover.x() + 12
        top = self._hover.y() - 8 - height
        if left + width > rect.right():
            left = self._hover.x() - 12 - width
        if top < rect.top():
            top = self._hover.y() + 8
        box = QRectF(left, top, width, height)
        back = QColor(palette.base().color())
        back.setAlpha(210)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(back)
        painter.drawRoundedRect(box, 3.0, 3.0)
        painter.setPen(QPen(palette.windowText().color(), 1))
        painter.drawText(
            QPointF(box.left() + pad, box.top() + pad + metrics.ascent()), text
        )
