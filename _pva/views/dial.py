"""A custom-painted rotary knob for bounded numeric parameters.

:class:`DialKnob` is the compact companion a bounded INT/FLOAT
parameter shows beside its spin box when the parameter opts in with
``editor="dial"`` (linear) or ``editor="dial:log"`` (geometric
interpolation, requires a positive lower bound).  The spin box stays
the value authority; the knob is a coarse, draggable second handle on
the same number (``views/editors.py`` wires the pair).

Interaction: a vertical drag turns the knob (up increases, a full
travel is :data:`DRAG_TRAVEL_PX`, Shift drags at a tenth of the speed),
the arrow keys step it when focused, the wheel steps only while Control
(Command on macOS) is held, and a double-click resets to the derived
default, else the parameter's declared default, else asks the owner
to blank the value.

The module is pyvista-free and imports only Qt and the style tables.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from .style import CHROME, METRICS

__all__ = [
    "DialKnob",
    "DIAL_COMMIT_INTERVAL_MS",
    "DRAG_TRAVEL_PX",
    "SWEEP_DEG",
    "parse_dial_hint",
]

#: Minimum spacing, in milliseconds, between the live commits a dragged
#: dial makes (about 25 per second).
DIAL_COMMIT_INTERVAL_MS = 40

#: Vertical pixels of drag for the pointer to cross the full range.
DRAG_TRAVEL_PX = 150.0

#: Total sweep of the knob in degrees (-135 .. +135 about straight up).
SWEEP_DEG = 270.0

#: Fraction of the range one arrow-key press or wheel notch moves.
_KEY_STEP = 0.01

#: Speed factor of a Shift drag.
_FINE = 0.1


def parse_dial_hint(editor: str | None) -> tuple[bool, bool]:
    """``(is_dial, log)`` for a :attr:`~_pva.base.params.Parameter.editor`
    hint: ``"dial"`` is linear, ``"dial:log"`` geometric; any other
    hint (or ``None``) is not a dial."""
    if editor == "dial":
        return True, False
    if editor == "dial:log":
        return True, True
    return False, False


class DialKnob(QWidget):
    """A rotary knob over a closed range (see the module docstring).

    Signals
    -------
    valueChanged(float)
        Emitted while the user drags, steps, or resets; never by
        :meth:`setValue`.
    editingFinished()
        Emitted when a gesture ends (mouse release, key press, wheel
        notch, reset) -- the point at which the owner makes its final
        commit (it may also commit live from :attr:`valueChanged`
        while a drag is in progress).
    cleared()
        Emitted by a double-click when no default is set, so the owner
        can blank the value.
    """

    valueChanged = Signal(float)
    editingFinished = Signal()
    cleared = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        minimum: float = 0.0,
        maximum: float = 1.0,
        log: bool = False,
        integer: bool = False,
        step: float | None = None,
    ) -> None:
        super().__init__(parent)
        self._lo = float(minimum)
        self._hi = float(maximum)
        self._log = bool(log)
        self._integer = bool(integer)
        self._value = self._lo
        self._default: float | None = None
        self._unit_step: float | None = None
        self.setUnitStep(step)
        self._blank = False
        self._hover = False
        self._drag_y: float | None = None
        self._drag_start = 0.0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setToolTip("Drag to adjust (Shift: fine). Double-click to reset.")

    # -- range / value -------------------------------------------------------

    @property
    def log(self) -> bool:
        """Whether interpolation is geometric (needs ``minimum > 0``)."""
        return self._log and self._lo > 0.0

    def minimum(self) -> float:
        return self._lo

    def maximum(self) -> float:
        return self._hi

    def setRange(self, lo: float, hi: float) -> None:  # noqa: N802 (Qt API)
        """Set the closed range; the value is clamped into it."""
        self._lo, self._hi = float(lo), float(hi)
        self._value = self._clamp(self._value)
        self.update()

    def value(self) -> float:
        return self._value

    def setValue(self, value: float) -> None:  # noqa: N802 (Qt API)
        """Set the value (clamped); never emits."""
        self._value = self._clamp(float(value))
        self._blank = False
        self.update()

    def setDefault(self, value: float | None) -> None:  # noqa: N802 (Qt API)
        """The value a double-click resets to -- the derived default,
        else the parameter's declared default (``None``: neither, a
        double-click emits :attr:`cleared`)."""
        self._default = None if value is None else float(value)
        self.update()

    def setUnitStep(self, step: float | None) -> None:  # noqa: N802 (Qt API)
        """Value units one arrow key or wheel notch moves (``None``:
        1/100 of the travel)."""
        self._unit_step = None if step is None or step <= 0 else float(step)

    def unitStep(self) -> float | None:  # noqa: N802 (Qt API)
        return self._unit_step

    def default(self) -> float | None:
        return self._default

    @property
    def dragging(self) -> bool:
        """True between mouse press and release."""
        return self._drag_y is not None

    def setBlank(self, blank: bool) -> None:  # noqa: N802 (Qt API)
        """Mark the value blank: the knob draws the derived default's
        position (or the current value's) muted."""
        self._blank = bool(blank)
        self.update()

    def isBlank(self) -> bool:  # noqa: N802 (Qt API)
        return self._blank

    def _clamp(self, value: float) -> float:
        if math.isnan(value):
            return self._lo
        lo, hi = min(self._lo, self._hi), max(self._lo, self._hi)
        value = max(lo, min(hi, value))
        return float(round(value)) if self._integer else value

    # -- value <-> fraction <-> angle ---------------------------------------

    def fraction_for(self, value: float) -> float:
        """The position of ``value`` along the travel, in [0, 1]."""
        span = self._hi - self._lo
        if span == 0.0:
            return 0.0
        value = max(min(self._lo, self._hi), min(max(self._lo, self._hi), value))
        if self.log:
            return math.log(value / self._lo) / math.log(self._hi / self._lo)
        return (value - self._lo) / span

    def value_for(self, fraction: float) -> float:
        """The value at ``fraction`` of the travel (clamped to [0, 1])."""
        fraction = max(0.0, min(1.0, fraction))
        if self.log:
            return self._lo * (self._hi / self._lo) ** fraction
        return self._lo + fraction * (self._hi - self._lo)

    def angle_for(self, value: float) -> float:
        """The pointer angle for ``value``, degrees clockwise from
        straight up (-135 at the minimum, +135 at the maximum)."""
        return (self.fraction_for(value) - 0.5) * SWEEP_DEG

    def _shown_value(self) -> float:
        if self._blank and self._default is not None:
            return self._clamp(self._default)
        return self._value

    # -- sizing ----------------------------------------------------------------

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        side = int(METRICS["dial_size"])
        return QSize(side, side)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return self.sizeHint()

    # -- interaction ----------------------------------------------------------------

    def _emit_value(self, value: float) -> None:
        value = self._clamp(value)
        self._blank = False
        if value != self._value:
            self._value = value
            self.update()
            self.valueChanged.emit(value)

    def drag_to(self, delta_px: float, *, fine: bool = False) -> None:
        """Apply a drag of ``delta_px`` (positive = upward) relative to
        the value at the start of the gesture."""
        speed = _FINE if fine else 1.0
        fraction = self._drag_start + speed * delta_px / DRAG_TRAVEL_PX
        self._emit_value(self.value_for(fraction))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._drag_y = event.position().y()
        self._drag_start = self.fraction_for(self._shown_value())
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_y is None:
            event.ignore()
            return
        fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.drag_to(self._drag_y - event.position().y(), fine=fine)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_y is None:
            event.ignore()
            return
        self._drag_y = None
        self.editingFinished.emit()
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self._drag_y = None
        if self._default is None:
            self.cleared.emit()
        else:
            self._blank = False
            self._value = self._clamp(self._default)
            self.update()
            self.valueChanged.emit(self._value)
            self.editingFinished.emit()
        event.accept()

    def _step(self, notches: int) -> None:
        if self._unit_step is not None:
            value = self._shown_value() + notches * self._unit_step
        else:
            fraction = self.fraction_for(self._shown_value()) + notches * _KEY_STEP
            value = self.value_for(fraction)
        if self._integer and round(value) == round(self._shown_value()):
            value = self._shown_value() + (1 if notches > 0 else -1)
        self._emit_value(value)
        self.editingFinished.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Right):
            self._step(1)
        elif key in (Qt.Key.Key_Down, Qt.Key.Key_Left):
            self._step(-1)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Steps only while Control (Command on macOS) is held, like
        every other value field (:mod:`~_pva.views.wheel_guard`)."""
        if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        self._step(1 if delta > 0 else -1)
        event.accept()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)

    # -- painting ---------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        enabled = self.isEnabled()
        track_w = float(METRICS["dial_track_px"])
        side = min(self.width(), self.height())
        rect = QRectF(
            (self.width() - side) / 2 + track_w,
            (self.height() - side) / 2 + track_w,
            side - 2 * track_w,
            side - 2 * track_w,
        )
        if rect.width() <= 0 or rect.height() <= 0:
            return
        track = QColor(CHROME["border_subtle"])
        value_color = QColor(CHROME["highlight"] if enabled else CHROME["text_disabled"])
        pointer = QColor(CHROME["text"] if enabled else CHROME["text_disabled"])
        if self._blank and enabled:
            value_color = QColor(CHROME["text_muted"])
            pointer = QColor(CHROME["text_muted"])
        if enabled and self.hasFocus():
            painter.setPen(QPen(QColor(CHROME["focus"]), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(rect.adjusted(-track_w, -track_w, track_w, track_w))
        elif enabled and self._hover:
            painter.setPen(QPen(QColor(CHROME["border"]), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(rect.adjusted(-track_w, -track_w, track_w, track_w))
        # Qt arc angles: 1/16 degree, counter-clockwise from 3 o'clock.
        start = int((90.0 + SWEEP_DEG / 2) * 16)
        pen = QPen(track, track_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, start, int(-SWEEP_DEG * 16))
        frac = self.fraction_for(self._shown_value())
        if frac > 0.0:
            pen.setColor(value_color)
            painter.setPen(pen)
            painter.drawArc(rect, start, int(-SWEEP_DEG * frac * 16))
        angle = math.radians(self.angle_for(self._shown_value()))
        center = rect.center()
        radius = rect.width() / 2
        tip = QPointF(
            center.x() + math.sin(angle) * radius * 0.85,
            center.y() - math.cos(angle) * radius * 0.85,
        )
        inner = QPointF(
            center.x() + math.sin(angle) * radius * 0.35,
            center.y() - math.cos(angle) * radius * 0.35,
        )
        painter.setPen(
            QPen(pointer, max(1.5, track_w * 0.6), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.drawLine(inner, tip)
        painter.end()
