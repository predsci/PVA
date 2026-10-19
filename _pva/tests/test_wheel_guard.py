"""Tests for _pva/views/wheel_guard.py: modifier-gated wheel stepping
on every value field (pyvista-free -- uses the ungated
``offscreen_qapp`` fixture).
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QSlider,
    QSpinBox,
    QWidget,
)

from _pva.views.wheel_guard import WheelGuard


def _wheel(
    widget: QWidget, notches: int, modifiers=Qt.KeyboardModifier.NoModifier
) -> QWheelEvent:
    pos = QPointF(widget.rect().center())
    return QWheelEvent(
        pos,
        widget.mapToGlobal(pos.toPoint()).toPointF(),
        QPoint(0, 0),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        modifiers,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture
def guard(offscreen_qapp) -> WheelGuard:
    return WheelGuard.install()


def _spin() -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(50)
    return spin


class TestInstall:
    def test_install_is_idempotent(self, offscreen_qapp) -> None:
        first = WheelGuard.install()
        second = WheelGuard.install()
        assert first is second
        assert first.parent() is QApplication.instance()


class TestSpinBox:
    def test_unmodified_wheel_does_not_step(self, guard) -> None:
        spin = _spin()
        event = _wheel(spin, 1)
        QApplication.sendEvent(spin, event)
        assert spin.value() == 50
        # Left unaccepted so ``QApplication::notify`` propagates a real
        # (spontaneous) wheel to the enclosing scroll area; a synthesized
        # event never propagates, so the flag is what can be asserted.
        assert not event.isAccepted()

    def test_control_wheel_steps_once_per_notch(self, guard) -> None:
        spin = _spin()
        event = _wheel(spin, 1, CTRL)
        QApplication.sendEvent(spin, event)
        assert spin.value() == 51  # not Qt's x10 step for Control
        assert event.isAccepted()
        QApplication.sendEvent(spin, _wheel(spin, -2, CTRL))
        assert spin.value() == 49

    def test_double_spin_is_guarded_too(self, guard) -> None:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.1)
        spin.setValue(0.5)
        QApplication.sendEvent(spin, _wheel(spin, 1))
        assert spin.value() == 0.5
        QApplication.sendEvent(spin, _wheel(spin, 1, CTRL))
        assert spin.value() == pytest.approx(0.6)


class TestComboBox:
    @pytest.fixture
    def combo(self, guard) -> QComboBox:
        combo = QComboBox()
        combo.addItems(["a", "b", "c"])
        combo.setCurrentIndex(1)
        return combo

    def test_unmodified_wheel_keeps_the_choice(self, combo) -> None:
        QApplication.sendEvent(combo, _wheel(combo, -1))
        assert combo.currentIndex() == 1

    def test_control_wheel_changes_the_choice(self, combo) -> None:
        QApplication.sendEvent(combo, _wheel(combo, -1, CTRL))
        assert combo.currentIndex() == 2


class TestSlider:
    def test_slider_steps_only_with_control(self, guard) -> None:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(50)
        QApplication.sendEvent(slider, _wheel(slider, 1))
        assert slider.value() == 50
        QApplication.sendEvent(slider, _wheel(slider, 1, CTRL))
        assert slider.value() != 50
