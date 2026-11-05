"""``views/feature_toggle.py``: the live sonification toggle, over a
bare widget with recording attributes standing in for the main window
(the full-window variant lives in ``test_app.py``)."""

from __future__ import annotations

import sys

import pytest
from PySide6.QtCore import QObject, Signal

from _pva.base.features import (
    SONIFICATION,
    SONIFICATION_ENV,
    SONIFICATION_FLAG,
    load_features,
    reset_feature_cache,
    save_feature,
    sonification_enabled,
)
from _pva.views import feature_toggle


class _CanvasTab(QObject):
    sonificationToggleRequested = Signal()

    def __init__(self, calls: list) -> None:
        super().__init__()
        from PySide6.QtWidgets import QToolButton

        self._calls = calls
        self.sonification_button = QToolButton()
        self.shown: bool | None = None

    def set_sonification_indicator(self, on: bool) -> None:
        self.shown = on
        self._calls.append(("indicator", on))


class _Recorder:
    def __init__(self, name: str, calls: list) -> None:
        self._name = name
        self._calls = calls

    def __getattr__(self, attr: str):
        def record(*args: object) -> None:
            self._calls.append((self._name, attr, *args))

        return record


@pytest.fixture
def window(offscreen_qapp):
    from PySide6.QtWidgets import QWidget

    class Window(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.lines: list[tuple[str, str]] = []
            self.calls: list[tuple] = []
            self.pane_docks = _Recorder("pane_docks", self.calls)
            self.pane_docks.canvas_tab = _CanvasTab(self.calls)
            self.view_menu = _Recorder("view_menu", self.calls)
            self.add_menu = object()
            self.quick_add = _Recorder("quick_add", self.calls)
            self.groups_menu = _Recorder("groups_menu", self.calls)
            self.session_files = _Recorder("session_files", self.calls)

        def _on_add_node(self, *args: object, **kwargs: object) -> None:
            pass

        def _log(self, source: str, message: str, ok: bool = True) -> None:
            self.lines.append((source, message))

    w = Window()
    yield w
    w.deleteLater()
    offscreen_qapp.processEvents()


@pytest.fixture
def refills(monkeypatch):
    seen: list[tuple] = []
    monkeypatch.setattr(
        feature_toggle,
        "refill_add_menu",
        lambda menu, registry, on_add: seen.append((menu, registry, on_add)),
    )
    return seen


@pytest.fixture
def answers(monkeypatch):
    """Records ``confirm_toggle``/``notify_forced`` and answers the
    confirmation from ``answers.confirm``."""

    class Answers:
        confirm = True
        asked: list[bool] = []
        notified: list[str] = []

    a = Answers()
    a.asked, a.notified = [], []
    monkeypatch.setattr(
        feature_toggle,
        "confirm_toggle",
        lambda _parent, turning_on: (a.asked.append(turning_on), a.confirm)[1],
    )
    monkeypatch.setattr(
        feature_toggle, "notify_forced", lambda _parent, reason: a.notified.append(reason)
    )
    return a


def test_chord_is_the_unlisted_ctrl_shift_f(window, answers):
    shortcut = feature_toggle.install_feature_toggle(window)
    assert shortcut.key().toString() == "Ctrl+Shift+F"
    assert window._feature_shortcut is shortcut


def test_declining_changes_nothing(window, answers, refills):
    answers.confirm = False
    feature_toggle.install_feature_toggle(window)
    window._feature_shortcut.activated.emit()
    assert answers.asked == [True]
    assert load_features() == {}
    assert sonification_enabled() is False
    assert window.calls == []
    assert refills == []
    assert window.lines == []


def test_confirming_applies_every_hook_once_in_order(window, answers, refills):
    feature_toggle.install_feature_toggle(window)
    window._feature_shortcut.activated.emit()
    assert answers.asked == [True]
    assert load_features() == {SONIFICATION: True}
    assert sonification_enabled() is True
    assert window.calls == [
        ("pane_docks", "set_pane_enabled", "audio", True),
        ("view_menu", "set_pane_action", "audio", True),
        ("quick_add", "refresh_node_entries"),
        ("groups_menu", "refresh_stock"),
        ("indicator", True),
        ("session_files", "update_title"),
    ]
    assert len(refills) == 1
    assert refills[0][0] is window.add_menu
    assert refills[0][2] == window._on_add_node
    source, message = window.lines[-1]
    assert source == "features"
    assert message.startswith("Sonification features on")


def test_turning_off_asks_with_off_and_reverses(window, answers, refills):
    save_feature(SONIFICATION, True)
    reset_feature_cache()
    feature_toggle.install_feature_toggle(window)
    window.calls.clear()
    window._feature_shortcut.activated.emit()
    assert answers.asked == [False]
    assert load_features() == {SONIFICATION: False}
    assert sonification_enabled() is False
    assert window.calls[0] == ("pane_docks", "set_pane_enabled", "audio", False)
    assert ("indicator", False) in window.calls
    assert window.lines[-1][1].startswith("Sonification features off")


@pytest.mark.parametrize(
    "setup, reason",
    [
        ("env_on", f"{SONIFICATION_ENV}=1"),
        ("env_off", f"{SONIFICATION_ENV}=0"),
        ("flag", SONIFICATION_FLAG),
    ],
)
def test_forced_switch_is_explained_not_flipped(
    window, answers, refills, monkeypatch, setup, reason
):
    if setup == "env_on":
        monkeypatch.setenv(SONIFICATION_ENV, "1")
    elif setup == "env_off":
        monkeypatch.setenv(SONIFICATION_ENV, "0")
    else:
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
    reset_feature_cache()
    before = sonification_enabled()
    feature_toggle.request_toggle(window)
    assert answers.notified == [reason]
    assert answers.asked == []
    assert load_features() == {}
    assert sonification_enabled() is before
    assert window.calls == []


def test_indicator_click_requests_the_toggle(window, answers, refills):
    feature_toggle.install_feature_toggle(window)
    window.pane_docks.canvas_tab.sonificationToggleRequested.emit()
    assert answers.asked == [True]
    assert load_features() == {SONIFICATION: True}


def test_enabled_feature_is_noted_and_indicated_at_install(window, answers, sonification):
    feature_toggle.install_feature_toggle(window)
    assert window.lines == [("features", "Sonification features enabled")]
    assert window.pane_docks.canvas_tab.shown is True


def test_disabled_feature_leaves_the_indicator_alone_at_install(window, answers):
    feature_toggle.install_feature_toggle(window)
    assert window.lines == []
    assert window.pane_docks.canvas_tab.shown is None
    from PySide6.QtGui import QKeySequence

    chord = QKeySequence("Ctrl+Shift+F").toString(QKeySequence.SequenceFormat.NativeText)
    tip = window.pane_docks.canvas_tab.sonification_button.toolTip()
    assert tip == f"Sonification features on ({chord})"
