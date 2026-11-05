"""Tests for ``views/dial.py`` and the ``editor="dial"`` composite row
in ``views/editors.py`` (pyvista-free, offscreen)."""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.models.params import ParameterSetModel
from _pva.views.dial import DRAG_TRAVEL_PX, DialKnob, parse_dial_hint
from _pva.views.editors import make_editor
from _pva.views.spinboxes import OptionalDoubleSpinBox, OptionalSpinBox

CTRL = Qt.KeyboardModifier.ControlModifier


def _wheel(widget: QWidget, notches: int, modifiers=Qt.KeyboardModifier.NoModifier):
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


class TestMapping:
    def test_linear_value_angle(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=10.0)
        assert d.angle_for(0.0) == pytest.approx(-135.0)
        assert d.angle_for(5.0) == pytest.approx(0.0)
        assert d.angle_for(10.0) == pytest.approx(135.0)
        assert d.value_for(0.25) == pytest.approx(2.5)

    def test_log_value_angle(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=20.0, maximum=20000.0, log=True)
        assert d.angle_for(20.0) == pytest.approx(-135.0)
        assert d.angle_for(20000.0) == pytest.approx(135.0)
        assert d.angle_for(math.sqrt(20.0 * 20000.0)) == pytest.approx(0.0)
        assert d.value_for(0.5) == pytest.approx(math.sqrt(20.0 * 20000.0))

    def test_log_with_nonpositive_minimum_is_linear(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=10.0, log=True)
        assert not d.log
        assert d.value_for(0.5) == pytest.approx(5.0)

    def test_clamping(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=1.0)
        d.setValue(5.0)
        assert d.value() == 1.0
        d.setValue(-5.0)
        assert d.value() == 0.0
        assert d.value_for(2.0) == 1.0

    def test_hint_parsing(self) -> None:
        assert parse_dial_hint("dial") == (True, False)
        assert parse_dial_hint("dial:log") == (True, True)
        assert parse_dial_hint("fixed") == (False, False)
        assert parse_dial_hint(None) == (False, False)


class TestInteraction:
    def test_drag_delta_to_value(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=100.0)
        d.setValue(50.0)
        seen: list[float] = []
        d.valueChanged.connect(seen.append)
        d._drag_start = d.fraction_for(d.value())
        d.drag_to(DRAG_TRAVEL_PX / 10)
        assert d.value() == pytest.approx(60.0)
        assert seen == [pytest.approx(60.0)]

    def test_shift_drag_is_fine(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=100.0)
        d.setValue(50.0)
        d._drag_start = d.fraction_for(d.value())
        d.drag_to(DRAG_TRAVEL_PX / 10, fine=True)
        assert d.value() == pytest.approx(51.0)

    def test_set_value_does_not_emit(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=1.0)
        seen: list[float] = []
        d.valueChanged.connect(seen.append)
        d.setValue(0.3)
        assert seen == []

    def test_wheel_ignored_without_ctrl(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=1.0)
        d.setValue(0.5)
        ev = _wheel(d, 1)
        d.wheelEvent(ev)
        assert not ev.isAccepted()
        assert d.value() == 0.5

    def test_wheel_steps_with_ctrl(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=1.0)
        d.setValue(0.5)
        ev = _wheel(d, 1, CTRL)
        d.wheelEvent(ev)
        assert ev.isAccepted()
        assert d.value() == pytest.approx(0.51)

    def test_arrow_keys(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=1.0)
        d.setValue(0.5)
        d.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier.NoModifier)
        )
        assert d.value() == pytest.approx(0.49)

    def test_double_click_resets_to_default(self, offscreen_qapp, qtbot=None) -> None:
        from PySide6.QtGui import QMouseEvent

        d = DialKnob(minimum=0.0, maximum=10.0)
        d.setValue(9.0)
        d.setDefault(2.0)
        done: list[bool] = []
        d.editingFinished.connect(lambda: done.append(True))
        ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonDblClick,
            QPointF(5, 5),
            QPointF(5, 5),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        d.mouseDoubleClickEvent(ev)
        assert d.value() == 2.0
        assert done == [True]

    def test_unit_step_moves_keys_and_wheel(self, offscreen_qapp) -> None:
        d = DialKnob(minimum=0.0, maximum=100.0, step=5.0)
        d.setValue(50.0)
        d.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
        )
        assert d.value() == pytest.approx(55.0)
        d.wheelEvent(_wheel(d, -1, CTRL))
        assert d.value() == pytest.approx(50.0)
        d.setUnitStep(None)
        d.wheelEvent(_wheel(d, 1, CTRL))
        assert d.value() == pytest.approx(51.0)

    def test_double_click_without_default_clears(self, offscreen_qapp) -> None:
        from PySide6.QtGui import QMouseEvent

        d = DialKnob(minimum=0.0, maximum=10.0)
        cleared: list[bool] = []
        d.cleared.connect(lambda: cleared.append(True))
        ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonDblClick,
            QPointF(5, 5),
            QPointF(5, 5),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        d.mouseDoubleClickEvent(ev)
        assert cleared == [True]

    @pytest.mark.parametrize("blank", [False, True])
    def test_paint_does_not_raise(self, offscreen_qapp, blank) -> None:
        d = DialKnob(minimum=20.0, maximum=20000.0, log=True)
        d.setDefault(440.0)
        d.setBlank(blank)
        d.resize(d.sizeHint())
        assert not d.grab().isNull()
        d.setEnabled(False)
        assert not d.grab().isNull()


def _dbl():
    from PySide6.QtGui import QMouseEvent

    return QMouseEvent(
        QMouseEvent.Type.MouseButtonDblClick,
        QPointF(5, 5),
        QPointF(5, 5),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )


class _Stub(FunctionNode):
    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "amp", ParamKind.FLOAT, 0.5, minimum=0.0, maximum=1.0, editor="dial"
                ),
                Parameter("free", ParamKind.FLOAT, 0.5, editor="dial"),
                Parameter(
                    "n", ParamKind.INT, 10, minimum=8, maximum=100, editor="dial"
                ),
                Parameter("plain", ParamKind.FLOAT, 0.5, minimum=0.0, maximum=1.0),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs):
        return None


def _build(name: str):
    node = _Stub()
    model = ParameterSetModel(node.params)
    widget, update = make_editor(model.row(name), model, on_error=lambda m: None)
    return node, model, widget, update


class TestDialEditor:
    def test_bounded_dial_is_composite(self, offscreen_qapp) -> None:
        _n, _m, widget, _u = _build("amp")
        assert widget.findChild(DialKnob) is not None
        assert widget.findChild(OptionalDoubleSpinBox) is not None

    def test_integer_dial_uses_int_spin(self, offscreen_qapp) -> None:
        _n, _m, widget, _u = _build("n")
        assert widget.findChild(DialKnob) is not None
        assert widget.findChild(OptionalSpinBox) is not None

    def test_unbounded_falls_back_to_bare_spin(self, offscreen_qapp) -> None:
        _n, _m, widget, _u = _build("free")
        assert isinstance(widget, OptionalDoubleSpinBox)

    def test_no_hint_is_bare_spin(self, offscreen_qapp) -> None:
        _n, _m, widget, _u = _build("plain")
        assert isinstance(widget, OptionalDoubleSpinBox)

    def test_knob_edit_commits(self, offscreen_qapp) -> None:
        node, _m, widget, _u = _build("amp")
        dial = widget.findChild(DialKnob)
        dial._drag_start = dial.fraction_for(dial.value())
        dial.drag_to(DRAG_TRAVEL_PX / 5)
        assert node.params["amp"].value == 0.5  # live drag does not commit
        dial.editingFinished.emit()
        assert node.params["amp"].value == pytest.approx(0.7, abs=1e-6)

    def test_int_knob_edit_commits_int(self, offscreen_qapp) -> None:
        node, _m, widget, _u = _build("n")
        dial = widget.findChild(DialKnob)
        dial.valueChanged.emit(50.4)
        dial.editingFinished.emit()
        assert node.params["n"].value == 50
        assert isinstance(node.params["n"].value, int)

    def test_double_click_restores_declared_default(self, offscreen_qapp) -> None:
        node, _m, widget, _u = _build("amp")
        dial = widget.findChild(DialKnob)
        assert dial.default() == 0.5
        node.params.set("amp", 0.9)
        dial.valueChanged.emit(0.1)
        dial.setValue(0.1)
        dial.mouseDoubleClickEvent(_dbl())
        assert node.params["amp"].value == pytest.approx(0.5)

    def test_double_click_blanks_without_any_default(self, offscreen_qapp) -> None:
        node = _Stub()
        node.params.set("amp", None)
        model = ParameterSetModel(node.params)
        row = model.row("amp")
        import dataclasses

        row = dataclasses.replace(row, default=None, value=0.3)
        widget, _u = make_editor(row, model, on_error=lambda m: None)
        dial = widget.findChild(DialKnob)
        assert dial.default() is None
        dial.mouseDoubleClickEvent(_dbl())
        assert node.params["amp"].value is None

    def test_step_fed_from_row(self, offscreen_qapp) -> None:
        node = _Stub()
        model = ParameterSetModel(node.params)
        import dataclasses

        row = dataclasses.replace(model.row("amp"), step=0.1)
        widget, _u = make_editor(row, model, on_error=lambda m: None)
        assert widget.findChild(DialKnob).unitStep() == pytest.approx(0.1)

    def test_model_update_moves_knob(self, offscreen_qapp) -> None:
        node, model, widget, update = _build("amp")
        node.params.set("amp", 0.9)
        update(model.row("amp"))
        assert widget.findChild(DialKnob).value() == pytest.approx(0.9)

    def test_spin_edit_moves_knob(self, offscreen_qapp) -> None:
        _n, _m, widget, _u = _build("amp")
        spin = widget.findChild(OptionalDoubleSpinBox)
        spin.set_optional_value(0.25)
        spin.edited.emit(0.25)
        assert widget.findChild(DialKnob).value() == pytest.approx(0.25)


def _mouse(kind, y: float = 5.0):
    from PySide6.QtGui import QMouseEvent

    return QMouseEvent(
        kind,
        QPointF(5, y),
        QPointF(5, y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )


class TestLiveCommits:
    def _press(self, dial: DialKnob) -> None:
        dial.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress))

    def _release(self, dial: DialKnob) -> None:
        dial.mouseReleaseEvent(_mouse(QMouseEvent.Type.MouseButtonRelease))

    def test_burst_commits_once_per_interval(self, offscreen_qapp) -> None:
        node, model, widget, _u = _build("amp")
        commits: list[str] = []
        model.on_before_edit = commits.append
        dial = widget.findChild(DialKnob)
        self._press(dial)
        for step in range(1, 11):
            dial.drag_to(step * 3.0)
        assert commits == []  # nothing committed until the timer fires
        widget.flush_pending_commit()
        assert len(commits) == 1
        assert node.params["amp"].value == pytest.approx(dial.value(), abs=1e-6)
        widget.flush_pending_commit()  # nothing pending now
        assert len(commits) == 1

    def test_timer_fires_a_commit(self, offscreen_qapp) -> None:
        from PySide6.QtTest import QTest

        from _pva.views.dial import DIAL_COMMIT_INTERVAL_MS

        node, _m, widget, _u = _build("amp")
        dial = widget.findChild(DialKnob)
        self._press(dial)
        dial.drag_to(DRAG_TRAVEL_PX / 5)
        assert node.params["amp"].value == 0.5
        QTest.qWait(DIAL_COMMIT_INTERVAL_MS * 3)
        assert node.params["amp"].value == pytest.approx(0.7, abs=1e-6)

    def test_release_commits_final_value_and_cancels_timer(self, offscreen_qapp) -> None:
        node, _m, widget, _u = _build("amp")
        dial = widget.findChild(DialKnob)
        self._press(dial)
        dial.drag_to(DRAG_TRAVEL_PX / 5)
        self._release(dial)
        assert node.params["amp"].value == pytest.approx(0.7, abs=1e-6)
        assert not dial.dragging
        node.params.set("amp", 0.1)
        widget.flush_pending_commit()  # the timer was cancelled
        assert node.params["amp"].value == pytest.approx(0.1)

    def test_update_during_drag_leaves_the_knob(self, offscreen_qapp) -> None:
        node, model, widget, update = _build("amp")
        dial = widget.findChild(DialKnob)
        self._press(dial)
        dial.drag_to(DRAG_TRAVEL_PX / 5)
        placed = dial.value()
        node.params.set("amp", 0.05)  # an older echo
        update(model.row("amp"))
        assert dial.value() == pytest.approx(placed)
        assert dial.dragging

    def test_update_after_release_syncs(self, offscreen_qapp) -> None:
        node, model, widget, update = _build("amp")
        dial = widget.findChild(DialKnob)
        self._press(dial)
        dial.drag_to(DRAG_TRAVEL_PX / 5)
        self._release(dial)
        node.params.set("amp", 0.05)
        update(model.row("amp"))
        assert dial.value() == pytest.approx(0.05)

    def test_a_drag_records_one_undo_key(self, offscreen_qapp) -> None:
        _n, model, widget, _u = _build("amp")
        keys: list[str] = []
        model.on_before_edit = keys.append
        dial = widget.findChild(DialKnob)
        self._press(dial)
        for step in range(1, 4):
            dial.drag_to(step * 10.0)
            widget.flush_pending_commit()
        self._release(dial)
        assert len(keys) == 4 and set(keys) == {"amp"}  # one key per commit
