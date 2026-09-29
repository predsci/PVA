"""Tests for _pva/views/datetime_edit.py: OptionalDateTimeEdit
(pyvista-free -- uses the ungated ``offscreen_qapp`` fixture).

Typing tests drive an already-``show()``\\ n, focused widget (Qt needs
a real "current section" established before ``QTest`` key events land
correctly on a ``QDateTimeEdit``); the get/set/step API is exercised
directly for the blank-state contract itself.
"""

from __future__ import annotations

from PySide6.QtCore import QDate, Qt
from PySide6.QtWidgets import QDateTimeEdit
from PySide6.QtTest import QTest

from _pva.views.datetime_edit import OptionalDateTimeEdit


class TestBlankState:
    def test_starts_blank_with_empty_text(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        assert edit.lineEdit().text() == ""
        assert edit.optional_value() is None

    def test_set_optional_value_round_trip(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2024-06-01T12:30:00")
        assert edit.optional_value() == "2024-06-01T12:30:00"
        assert edit.lineEdit().text() != ""
        edit.set_optional_value(None)
        assert edit.optional_value() is None
        assert edit.lineEdit().text() == ""

    def test_blank_string_also_blanks(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2024-06-01T12:30:00")
        edit.set_optional_value("")
        assert edit.optional_value() is None

    def test_blank_set_optional_value_none_emits_nothing(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        got: list[object] = []
        edit.edited.connect(got.append)
        edit.set_optional_value(None)
        assert edit.optional_value() is None
        assert got == []


class TestTyping:
    def test_typing_into_a_blank_editor_commits_and_emits_once(
        self, offscreen_qapp
    ) -> None:
        # Regression: from the blank
        # default state neither typing nor a calendar pick used to
        # set a value at all -- `dateTimeFromText` never runs on a
        # truly empty line edit's first keystroke (Qt's own per-
        # section key handling intercepts it first), so the fix lives
        # in `keyPressEvent` instead.
        edit = OptionalDateTimeEdit()
        assert edit.optional_value() is None
        edit.show()
        QTest.qWaitForWindowActive(edit)
        edit.setFocus()
        got: list[object] = []
        edit.edited.connect(got.append)
        QTest.keyClicks(edit, "20240102030405")
        QTest.keyClick(edit, Qt.Key.Key_Return)
        assert edit.optional_value() == "2024-01-02T03:04:05"
        assert got == ["2024-01-02T03:04:05"]
        edit.hide()

    def test_calendar_pick_from_blank_commits(self, offscreen_qapp) -> None:
        # `setDate` stands in for a calendar-popup pick (both change
        # only the date portion of the live `QDateTime` -- the popup
        # itself is not driveable headlessly).  The time-of-day comes
        # from `set_step_origin`, not a stale/"now" leftover.
        edit = OptionalDateTimeEdit()
        edit.set_step_origin("2000-06-15T08:30:00")
        assert edit.optional_value() is None
        got: list[object] = []
        edit.edited.connect(got.append)
        edit.setDate(QDate(2030, 3, 4))
        assert edit.optional_value() == "2030-03-04T08:30:00"
        assert got == ["2030-03-04T08:30:00"]

    def test_typing_replaces_existing_value_and_emits(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2000-01-01T00:00:00")
        edit.show()
        QTest.qWaitForWindowActive(edit)
        edit.setFocus()
        got: list[object] = []
        edit.edited.connect(got.append)
        QTest.keyClicks(edit, "20240102030405")
        QTest.keyClick(edit, Qt.Key.Key_Return)
        assert edit.optional_value() == "2024-01-02T03:04:05"
        assert got == ["2024-01-02T03:04:05"]
        edit.hide()

    def test_clearing_via_editing_finished_emits_none(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2024-01-01T00:00:00")
        got: list[object] = []
        edit.edited.connect(got.append)
        edit.lineEdit().clear()
        edit.editingFinished.emit()
        assert edit.optional_value() is None
        assert got == [None]


class TestDedupe:
    def test_quiet_set_optional_value_never_emits(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2020-05-05T05:05:05")
        got: list[object] = []
        edit.edited.connect(got.append)
        edit.set_optional_value("2020-05-05T05:05:05")
        assert got == []

    def test_repeated_identical_editing_finished_emits_once(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2020-05-05T05:05:05")
        got: list[object] = []
        edit.edited.connect(got.append)
        edit.editingFinished.emit()
        edit.editingFinished.emit()
        assert got == []  # unchanged value -- dedup gate suppresses both


class TestPlaceholderAndStepOrigin:
    def test_placeholder_shows_derived(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_placeholder("2000-01-01T00:00:00")
        assert edit.lineEdit().placeholderText() == "2000-01-01T00:00:00"

    def test_step_from_blank_seeds_from_step_origin(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_step_origin("2000-06-01T00:00:00")
        got: list[object] = []
        edit.edited.connect(got.append)
        edit.stepBy(1)
        assert edit.optional_value() == "2000-06-01T00:00:01"
        assert got == ["2000-06-01T00:00:01"]

    def test_step_from_blank_falls_back_to_minimum(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_bounds("2024-01-01T00:00:00", "2024-01-10T00:00:00")
        edit.stepBy(1)
        assert edit.optional_value() == "2024-01-01T00:00:01"

    def test_step_from_blank_falls_back_to_maximum_when_no_minimum(
        self, offscreen_qapp
    ) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_bounds(None, "2024-01-10T00:00:00")
        # Seeded exactly at the maximum -- stepping further "up" clamps
        # right back to it (Qt's own range clamp, correctly so).
        edit.stepBy(1)
        assert edit.optional_value() == "2024-01-10T00:00:00"

    def test_step_from_blank_falls_back_to_now_when_no_bounds(
        self, offscreen_qapp
    ) -> None:
        from datetime import UTC, datetime

        edit = OptionalDateTimeEdit()
        before = datetime.now(UTC).replace(tzinfo=None)
        edit.stepBy(1)
        value = edit.optional_value()
        assert value is not None
        # Within a generous window of "now" -- no flakiness on a slow CI box.
        assert abs((datetime.fromisoformat(value) - before).total_seconds()) < 60

    def test_clearing_bounds_removes_the_fallback(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_bounds("2024-01-01T00:00:00", None)
        edit.set_bounds(None, None)
        edit.stepBy(1)
        # No minimum/step_origin left -- falls through to "now", not
        # the previously-set (now cleared) 2024 minimum.
        assert not edit.optional_value().startswith("2024-01-01")


class TestSectionSurvivesRefresh:
    """A committed value is echoed back through ``set_optional_value``
    by the parameter editor's refresh; that echo must not move the
    caret off the section being edited (it used to park it on the
    seconds section, so repeated arrow keys stepped seconds)."""

    def test_set_optional_value_keeps_caret_position(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2024-06-01T12:30:00")
        edit.lineEdit().setCursorPosition(11)  # inside the HH section
        edit.set_optional_value("2024-06-01T13:30:00")
        assert edit.lineEdit().cursorPosition() == 11
        assert edit.currentSection() == QDateTimeEdit.Section.HourSection

    def test_set_optional_value_keeps_section_selection(self, offscreen_qapp) -> None:
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2024-06-01T12:30:00")
        edit.lineEdit().setSelection(11, 2)  # the HH section selected
        edit.set_optional_value("2024-06-01T13:30:00")
        assert edit.lineEdit().selectedText() == "13"

    def test_repeated_arrow_steps_stay_on_the_hour_section(self, offscreen_qapp) -> None:
        # Mimic the live editor: every `edited` is committed and echoed
        # back through `set_optional_value` (the editor's `update`).
        edit = OptionalDateTimeEdit()
        edit.set_optional_value("2024-06-01T12:30:00")
        edit.edited.connect(edit.set_optional_value)
        edit.show()
        edit.setFocus()
        QTest.qWaitForWindowActive(edit)
        edit.setSelectedSection(QDateTimeEdit.Section.HourSection)
        QTest.keyClick(edit, Qt.Key.Key_Up)
        QTest.keyClick(edit, Qt.Key.Key_Up)
        # Two hour steps -- not one hour step and one seconds step.
        assert edit.optional_value() == "2024-06-01T14:30:00"
