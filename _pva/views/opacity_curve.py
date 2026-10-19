"""``OpacityCurve``: the interactive opacity transfer-function editor.

A hand-rolled :class:`QWidget` painting a framed plot of opacity (0..1,
vertical) against the normalized scalar (0..1, horizontal, labeled
with the Plot's ``clim`` when one is known), an optional colormap strip
under the axis, the sampled curve and its draggable control points.

- Drag a point to move it; the first and last points keep ``x = 0`` /
  ``x = 1`` (only their opacity moves) and an interior point stays
  strictly between its neighbors.
- Click a point to select it (drawn with a white fill and a selection
  ring); click empty space to clear the selection.  Delete or Backspace
  removes the selected interior point.
- Double-click empty space to add a point (it becomes selected);
  right-click an interior point to delete it.
- A small readout follows the mouse over the plot, showing the
  normalized ``x, y`` under the cursor (snapped to a control point
  while one is within reach or being dragged).
- :attr:`changed` fires after every edit that alters the points or the
  interpolation; :attr:`selectionChanged` fires when the selected point
  changes.

The hit-testing and edit primitives (:meth:`OpacityCurve.to_widget`,
:meth:`~OpacityCurve.from_widget`, :meth:`~OpacityCurve.point_at`,
:meth:`~OpacityCurve.add_point`, :meth:`~OpacityCurve.move_point`,
:meth:`~OpacityCurve.remove_point`) are public so tests drive the same
paths the mouse handlers use.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..base.opacity_functions import INTERPOLATIONS, OpacityFunction
from . import style

__all__ = ["OpacityCurve"]

#: Smallest x gap kept between neighboring control points.
MIN_GAP = 1e-3

#: Samples of the drawn curve.
CURVE_SAMPLES = 256

_DEFAULT_POINTS: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0))


class OpacityCurve(QWidget):
    """The control-point curve editor (see the module docstring)."""

    #: Emitted after the points or the interpolation change.
    changed = Signal()

    #: Emitted when the selected control point changes.
    selectionChanged = Signal()

    #: Frame margins (pixels): left, top, right, bottom (the bottom
    #: holds the colormap strip and the x-axis labels).
    _MARGINS = (36, 8, 12, 40)
    _STRIP_H = 8

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[list[float]] = [list(p) for p in _DEFAULT_POINTS]
        self._interp = "linear"
        self._drag: int | None = None
        self._selected: int | None = None
        self._hover: QPointF | None = None
        self._strip: QImage | None = None
        self._clim: tuple[float, float] | None = None
        self.setMinimumSize(260, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def sizeHint(self) -> QSize:
        return QSize(380, 260)

    # -- state ---------------------------------------------------------------

    def points(self) -> tuple[tuple[float, float], ...]:
        """The control points, left to right."""
        return tuple((p[0], p[1]) for p in self._points)

    def set_points(self, points: Sequence[tuple[float, float]]) -> None:
        """Replace the control points (validated like
        :class:`~_pva.base.opacity_functions.OpacityFunction`); emits
        :attr:`changed` when they differ.

        Raises
        ------
        ~_pva.base.errors.ValidationError
            If ``points`` is not a legal opacity function.
        """
        fn = OpacityFunction("_", tuple(points), self._interp)  # type: ignore[arg-type]
        new = [list(p) for p in fn.points]
        if new == self._points:
            return
        self._points = new
        self._drag = None
        self._clear_selection()
        self.update()
        self.changed.emit()

    def selected(self) -> int | None:
        """The selected control point's index, or None."""
        return self._selected

    def set_selected(self, index: int | None) -> None:
        """Select control point ``index`` (None clears; an unknown index
        is ignored); emits :attr:`selectionChanged` on a change."""
        if index is not None and not 0 <= index < len(self._points):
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

    def function(self, name: str = "_") -> OpacityFunction:
        """The curve as an :class:`OpacityFunction` called ``name``."""
        return OpacityFunction(
            name, self.points(), self._interp  # type: ignore[arg-type]
        )

    def set_colormap(self, colors: np.ndarray | None) -> None:
        """Show ``colors`` (an ``(n, 4)`` float RGBA array) as the strip
        under the axis; None hides the strip."""
        if colors is None:
            self._strip = None
        else:
            rgba = (np.clip(np.asarray(colors), 0.0, 1.0) * 255).astype(np.uint8)
            rgba = np.ascontiguousarray(rgba[None, :, :4])
            width = rgba.shape[1]
            image = QImage(
                rgba.data, width, 1, width * 4, QImage.Format.Format_RGBA8888
            )
            self._strip = image.copy()
        self.update()

    def set_clim(self, clim: tuple[float, float] | None) -> None:
        """Label the horizontal axis with the color limits; None labels
        it with the normalized 0..1 scale."""
        self._clim = None if clim is None else (float(clim[0]), float(clim[1]))
        self.update()

    # -- geometry ------------------------------------------------------------

    def plot_rect(self) -> QRectF:
        """The plotting area in widget coordinates."""
        left, top, right, bottom = self._MARGINS
        return QRectF(
            left,
            top,
            max(1.0, self.width() - left - right),
            max(1.0, self.height() - top - bottom),
        )

    def to_widget(self, x: float, y: float) -> QPointF:
        """The widget position of curve coordinates ``(x, y)``."""
        rect = self.plot_rect()
        return QPointF(
            rect.left() + x * rect.width(), rect.bottom() - y * rect.height()
        )

    def from_widget(self, pos: QPointF) -> tuple[float, float]:
        """The curve coordinates of widget position ``pos`` (clamped to
        0..1 on both axes)."""
        rect = self.plot_rect()
        x = (pos.x() - rect.left()) / rect.width()
        y = (rect.bottom() - pos.y()) / rect.height()
        return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))

    def point_at(self, pos: QPointF, radius: float | None = None) -> int | None:
        """The index of the control point within ``radius`` pixels of
        ``pos`` (the nearest), or None.  ``radius`` defaults to
        ``style.METRICS["curve_hit_r"]``."""
        if radius is None:
            radius = float(style.METRICS["curve_hit_r"])
        best: tuple[float, int] | None = None
        for index, (x, y) in enumerate(self._points):
            target = self.to_widget(x, y)
            dist = float(np.hypot(target.x() - pos.x(), target.y() - pos.y()))
            if dist <= radius and (best is None or dist < best[0]):
                best = (dist, index)
        return None if best is None else best[1]

    # -- editing -------------------------------------------------------------

    def add_point(self, x: float, y: float) -> int | None:
        """Insert a control point at curve coordinates ``(x, y)``; the
        new index, or None when ``x`` is within :data:`MIN_GAP` of an
        existing point (or outside the open interval)."""
        y = min(1.0, max(0.0, y))
        xs = [p[0] for p in self._points]
        if any(abs(px - x) < MIN_GAP for px in xs):
            return None
        slot = bisect.bisect(xs, x)
        if slot == 0 or slot == len(xs):
            return None
        self._points.insert(slot, [float(x), float(y)])
        self.update()
        self.changed.emit()
        return slot

    def move_point(self, index: int, x: float, y: float) -> bool:
        """Move point ``index`` toward ``(x, y)``: y clamps to 0..1, x
        clamps between the neighbors (endpoints keep their x).  True
        when something changed."""
        if not 0 <= index < len(self._points):
            return False
        y = min(1.0, max(0.0, float(y)))
        if index in (0, len(self._points) - 1):
            x = self._points[index][0]
        else:
            lo = self._points[index - 1][0] + MIN_GAP
            hi = self._points[index + 1][0] - MIN_GAP
            x = min(hi, max(lo, float(x)))
        if self._points[index] == [x, y]:
            return False
        self._points[index] = [x, y]
        self.update()
        self.changed.emit()
        return True

    def remove_point(self, index: int) -> bool:
        """Delete interior point ``index``; False for an endpoint or an
        unknown index."""
        if not 0 < index < len(self._points) - 1:
            return False
        del self._points[index]
        self._drag = None
        self._clear_selection()
        self.update()
        self.changed.emit()
        return True

    # -- hover ---------------------------------------------------------------

    def hover_coords(self) -> tuple[float, float] | None:
        """The curve coordinates the readout shows, or None when the
        mouse is not over the plot.  Snaps to a control point's exact
        coordinates while one is being dragged or within the hit
        radius."""
        if self._hover is None or not self.plot_rect().contains(self._hover):
            return None
        index = self._drag if self._drag is not None else self.point_at(self._hover)
        if index is not None and 0 <= index < len(self._points):
            x, y = self._points[index]
            return x, y
        return self.from_widget(self._hover)

    @staticmethod
    def readout_text(x: float, y: float) -> str:
        """The readout label for coordinates ``(x, y)``."""
        return f"{x:.3f}, {y:.3f}"

    # -- mouse ---------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        hit = self.point_at(pos)
        if event.button() == Qt.MouseButton.LeftButton:
            self.set_selected(hit)
            self._drag = hit
            self.setFocus()
        elif event.button() == Qt.MouseButton.RightButton and hit is not None:
            self.remove_point(hit)
            self._clear_selection()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover = event.position()
        if self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
            x, y = self.from_widget(event.position())
            self.move_point(self._drag, x, y)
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
            if self.point_at(pos) is None:
                x, y = self.from_widget(pos)
                self._drag = self.add_point(x, y)
                self.set_selected(self._drag)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._selected is not None:
                self.remove_point(self._selected)
            event.accept()
            return
        super().keyPressEvent(event)

    # -- painting ------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        text = palette.windowText().color()
        grid = QColor(text)
        grid.setAlpha(60)
        accent = palette.highlight().color()
        rect = self.plot_rect()

        painter.fillRect(rect, palette.base())
        painter.setPen(QPen(grid, 1))
        for tick in (0.25, 0.5, 0.75):
            gx = rect.left() + tick * rect.width()
            gy = rect.bottom() - tick * rect.height()
            painter.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))

        if self._strip is not None:
            strip = QRectF(rect.left(), rect.bottom() + 4, rect.width(), self._STRIP_H)
            painter.drawImage(strip, self._strip)

        painter.setPen(QPen(text, 1))
        painter.drawRect(rect)
        self._paint_labels(painter, rect)

        samples = self.function().sample(CURVE_SAMPLES)
        grid_x = np.linspace(0.0, 1.0, CURVE_SAMPLES)
        path = QPainterPath(self.to_widget(float(grid_x[0]), float(samples[0])))
        for gx, gy in zip(grid_x[1:], samples[1:]):
            path.lineTo(self.to_widget(float(gx), float(gy)))
        painter.setPen(QPen(accent, 2))
        painter.drawPath(path)

        radius = float(style.METRICS["curve_point_r"])
        fill = QColor(style.CANVAS_COLORS["curve_point_fill"])
        chosen = QColor(style.CANVAS_COLORS["curve_point_selected"])
        for index, (x, y) in enumerate(self._points):
            if index == self._selected:
                painter.setBrush(chosen)
                painter.setPen(QPen(QColor(style.SELECTION_COLOR), 2))
                painter.drawEllipse(self.to_widget(x, y), radius + 1, radius + 1)
            else:
                painter.setBrush(fill)
                painter.setPen(QPen(accent, 1.5))
                painter.drawEllipse(self.to_widget(x, y), radius, radius)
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

    def _paint_labels(self, painter: QPainter, rect: QRectF) -> None:
        metrics = painter.fontMetrics()
        low, high = "0", "1"
        if self._clim is not None:
            low, high = f"{self._clim[0]:.3g}", f"{self._clim[1]:.3g}"
        label_y = rect.bottom() + (self._STRIP_H + 6 if self._strip else 4)
        base = label_y + metrics.ascent()
        painter.drawText(QPointF(rect.left(), base), low)
        painter.drawText(
            QPointF(rect.right() - metrics.horizontalAdvance(high), base), high
        )
        painter.drawText(QPointF(4, rect.bottom()), "0")
        painter.drawText(QPointF(4, rect.top() + metrics.ascent()), "1")
