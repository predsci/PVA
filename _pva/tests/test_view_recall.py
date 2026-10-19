"""Tests for views/view_recall.py: the bare 1-9 saved-view recall filter."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeyEvent

from _pva.views import view_recall


def _key(etype, key, modifiers=Qt.KeyboardModifier.NoModifier, auto=False):
    return QKeyEvent(etype, key, modifiers, "", auto, 1)


class _Rig:
    def __init__(self) -> None:
        self.viewport = QObject()
        self.other = QObject()
        self.calls: list[tuple[int, int]] = []
        self.filter = view_recall.ViewRecallFilter(
            lambda obj: 4 if obj is self.viewport else None,
            lambda index, pid: self.calls.append((index, pid)) or True,
        )


class TestViewRecallFilter:
    def test_digit_press_in_a_viewport_is_consumed_and_recalls(self, offscreen_qapp):
        rig = _Rig()
        press = _key(QEvent.Type.KeyPress, Qt.Key.Key_3)
        assert rig.filter.eventFilter(rig.viewport, press) is True
        assert rig.calls == [(2, 4)]

    def test_other_widget_is_not_consumed(self, offscreen_qapp):
        rig = _Rig()
        press = _key(QEvent.Type.KeyPress, Qt.Key.Key_3)
        assert rig.filter.eventFilter(rig.other, press) is False
        assert rig.calls == []

    def test_ctrl_digit_is_not_consumed(self, offscreen_qapp):
        rig = _Rig()
        press = _key(
            QEvent.Type.KeyPress, Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier
        )
        assert rig.filter.eventFilter(rig.viewport, press) is False
        assert rig.calls == []

    def test_auto_repeat_is_consumed_without_a_call(self, offscreen_qapp):
        rig = _Rig()
        press = _key(QEvent.Type.KeyPress, Qt.Key.Key_1, auto=True)
        assert rig.filter.eventFilter(rig.viewport, press) is True
        assert rig.calls == []

    def test_shortcut_override_is_accepted(self, offscreen_qapp):
        rig = _Rig()
        event = _key(QEvent.Type.ShortcutOverride, Qt.Key.Key_2)
        event.ignore()
        assert rig.filter.eventFilter(rig.viewport, event) is True
        assert event.isAccepted()
        assert rig.calls == []

    def test_key_release_is_consumed(self, offscreen_qapp):
        rig = _Rig()
        release = _key(QEvent.Type.KeyRelease, Qt.Key.Key_2)
        assert rig.filter.eventFilter(rig.viewport, release) is True

    def test_non_digit_is_not_consumed(self, offscreen_qapp):
        rig = _Rig()
        for key in (Qt.Key.Key_A, Qt.Key.Key_0):
            press = _key(QEvent.Type.KeyPress, key)
            assert rig.filter.eventFilter(rig.viewport, press) is False
        assert rig.calls == []

    def test_non_key_event_is_not_consumed(self, offscreen_qapp):
        rig = _Rig()
        assert rig.filter.eventFilter(rig.viewport, QEvent(QEvent.Type.Show)) is False


class TestInstallViewRecall:
    def test_install_is_a_singleton(self, offscreen_qapp, monkeypatch):
        import types

        monkeypatch.setattr(view_recall, "_filter", None)
        window = types.SimpleNamespace(
            core=types.SimpleNamespace(
                viewport_ctrl=types.SimpleNamespace(plotter_for_widget=lambda o: 1)
            ),
            camera_tab=types.SimpleNamespace(recall_view=lambda i, p: True),
        )
        first = view_recall.install_view_recall(window)
        second = view_recall.install_view_recall(window)
        assert first is second
        offscreen_qapp.removeEventFilter(first)
