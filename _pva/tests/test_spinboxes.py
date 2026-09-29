"""Tests for _pva/views/spinboxes.py: the optional-value spin boxes
(pyvista-free -- uses the ungated ``offscreen_qapp`` fixture).
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from _pva.views.spinboxes import (
    CompactSpinBox,
    OptionalDoubleSpinBox,
    OptionalSpinBox,
)


class TestOptionalDoubleSpinBox:
    def test_starts_blank_with_empty_text(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        assert spin.lineEdit().text() == ""
        assert spin.optional_value() is None

    def test_set_optional_value_none_clears_text(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        spin.set_optional_value(2.5)
        assert spin.optional_value() == 2.5
        assert spin.lineEdit().text() != ""
        spin.set_optional_value(None)
        assert spin.optional_value() is None
        assert spin.lineEdit().text() == ""

    def test_typing_then_return_emits_value(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.lineEdit().setFocus()
        QTest.keyClicks(spin.lineEdit(), "0.5")
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert spin.optional_value() == 0.5
        assert got == [0.5]

    def test_clearing_then_return_emits_none(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.set_optional_value(0.3)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.lineEdit().selectAll()
        QTest.keyClick(spin.lineEdit(), Qt.Key.Key_Backspace)
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert spin.optional_value() is None
        assert got == [None]

    def test_step_from_blank_seeds_clamped_zero(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.1)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.stepBy(1)
        assert spin.optional_value() == 0.1
        assert got == [0.1]

        spin2 = OptionalDoubleSpinBox()
        spin2.setRange(2.0, 5.0)
        spin2.setSingleStep(1.0)
        got2: list[object] = []
        spin2.edited.connect(got2.append)
        spin2.stepBy(1)
        assert spin2.optional_value() == 3.0
        assert got2 == [3.0]

    def test_typing_zero_from_blank_emits_zero(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.lineEdit().setFocus()
        QTest.keyClicks(spin.lineEdit(), "0")
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert spin.optional_value() == 0.0
        assert got == [0.0]

    def test_block_signals_suppresses_edited(self, offscreen_qapp) -> None:
        spin = OptionalDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.blockSignals(True)
        spin.set_optional_value(0.7)
        spin.blockSignals(False)
        assert got == []
        assert spin.optional_value() == 0.7

    def test_no_double_commit_after_valuechanged_then_return(
        self, offscreen_qapp
    ) -> None:
        spin = OptionalDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.lineEdit().setText("0.4")
        spin.interpretText()
        spin.editingFinished.emit()
        assert got == [0.4]


class TestOptionalSpinBox:
    def test_integer_flavour_emits_int(self, offscreen_qapp) -> None:
        spin = OptionalSpinBox()
        spin.setRange(0, 10)
        got: list[object] = []
        spin.edited.connect(got.append)
        spin.lineEdit().setText("7")
        spin.interpretText()
        spin.editingFinished.emit()
        assert got == [7]
        assert isinstance(got[0], int)

    def test_starts_blank(self, offscreen_qapp) -> None:
        spin = OptionalSpinBox()
        assert spin.lineEdit().text() == ""
        assert spin.optional_value() is None


class TestCompactFieldSizeHint:
    """Unbounded spin boxes no longer size themselves from
    ``textFromValue(±1e12)`` at 6 decimals (198px) -- ``sizeHint()``/
    ``minimumSizeHint()`` are the fixed :func:`compact_field_width`
    instead, and the field expands horizontally to fill the form
    column."""

    def test_optional_double_spin_box_is_compact(self, applied_chrome) -> None:
        from PySide6.QtWidgets import QSizePolicy

        from _pva.views.style import METRICS, compact_field_width

        spin = OptionalDoubleSpinBox()
        spin.setDecimals(6)
        spin.setRange(-1e12, 1e12)
        expected = compact_field_width(spin.fontMetrics())
        assert spin.minimumSizeHint().width() == expected
        assert spin.sizeHint().width() == expected
        assert expected < 130
        assert spin.sizeHint().height() >= int(METRICS["field_min_h"])
        assert spin.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding

    def test_optional_spin_box_is_compact(self, applied_chrome) -> None:
        from PySide6.QtWidgets import QSizePolicy

        from _pva.views.style import METRICS, compact_field_width

        spin = OptionalSpinBox()
        spin.setRange(-2147483648, 2147483647)
        expected = compact_field_width(spin.fontMetrics())
        assert spin.minimumSizeHint().width() == expected
        assert spin.sizeHint().width() == expected
        assert expected < 130
        assert spin.sizeHint().height() >= int(METRICS["field_min_h"])
        assert spin.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding

    def test_compact_spin_box_is_compact(self, offscreen_qapp) -> None:
        """``CompactSpinBox`` -- the integer counterpart of
        ``CompactDoubleSpinBox`` (the Canvas tab's zoom-percent spin)."""
        from _pva.views.style import compact_field_width

        spin = CompactSpinBox()
        spin.setRange(10, 800)
        expected = compact_field_width(spin.fontMetrics())
        assert spin.minimumSizeHint().width() == expected
        assert spin.sizeHint().width() == expected
