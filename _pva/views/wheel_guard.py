"""Modifier-gated mouse-wheel stepping for every value field.

A spin box, combo box, or slider inside a scrolling pane steps its
value whenever the wheel passes over it -- scrolling the pane past a
field silently edits that field.  :class:`WheelGuard` is the
application-level event filter that stops this everywhere (parameter
pane, Camera tab, Settings, Animate editor alike): a wheel event on
any such field is consumed unaccepted -- ``QApplication::notify``
then propagates a spontaneous wheel up the parent chain, so the
enclosing scroll area scrolls instead -- unless the Control modifier
is held (Command on macOS, Ctrl elsewhere), in which case the field
steps as usual.  Scroll bars are not sliders in this sense
(``QScrollBar`` is a ``QAbstractSlider``, not a ``QSlider``) and keep
scrolling; a combo's popup list is a view, not the combo, and keeps
scrolling too.

Qt multiplies a spin box's wheel step by ten while Control is held
(``QStyle::SH_SpinBox_StepModifier``), so a modified wheel event on a
spin box is re-sent with the modifier stripped rather than let
through: Command-scroll steps once per notch, exactly like an
unmodified wheel did before the guard.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QSlider

from .dial import DialKnob

#: The modifier that lets a wheel event through to a field (Qt maps
#: Command to ``ControlModifier`` on macOS).
PASS_MODIFIER = Qt.KeyboardModifier.ControlModifier

#: Widget classes that step a value on an unmodified wheel.
WHEEL_REACTIVE = (QAbstractSpinBox, QComboBox, QSlider, DialKnob)


class WheelGuard(QObject):
    """The application-wide filter (see the module docstring).  Install
    once via :meth:`install`; the instance is parented to the
    application so it lives as long as the application does."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._resending = False

    @classmethod
    def install(cls, app: QApplication | None = None) -> WheelGuard | None:
        """Install one guard on ``app`` (default: the running
        application) and return it; idempotent.  ``None`` when no
        application exists (headless)."""
        app = app or QApplication.instance()
        if app is None:
            return None
        existing = app.findChild(
            cls, "wheel_guard", Qt.FindChildOption.FindDirectChildrenOnly
        )
        if existing is not None:
            return existing
        guard = cls(app)
        guard.setObjectName("wheel_guard")
        app.installEventFilter(guard)
        return guard

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() != QEvent.Type.Wheel or self._resending:
            return False
        if not isinstance(watched, WHEEL_REACTIVE):
            return False
        wheel: QWheelEvent = event  # type: ignore[assignment]
        if not (wheel.modifiers() & PASS_MODIFIER):
            # Not for this field: leave it unaccepted so the enclosing
            # scroll area receives it.
            event.ignore()
            return True
        if not isinstance(watched, QAbstractSpinBox):
            return False
        stripped = QWheelEvent(
            wheel.position(),
            wheel.globalPosition(),
            wheel.pixelDelta(),
            wheel.angleDelta(),
            wheel.buttons(),
            wheel.modifiers() & ~PASS_MODIFIER,
            wheel.phase(),
            wheel.inverted(),
            wheel.source(),
        )
        self._resending = True
        try:
            QApplication.sendEvent(watched, stripped)
        finally:
            self._resending = False
        event.setAccepted(stripped.isAccepted())
        return True
