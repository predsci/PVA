"""Tests for views/view_menu.py: the View menu, including the four
canvas actions."""

from __future__ import annotations

from _pva.views.keymap import COMMAND_LABELS, key_sequences
from _pva.views.pane_docks import PANE_KEYS, PANE_TITLES

_CANVAS_COMMANDS = (
    "view.zoom_in",
    "view.zoom_out",
    "view.fit_selection",
    "view.fit_all",
)
_CANVAS_LABELS = [COMMAND_LABELS[command][1] for command in _CANVAS_COMMANDS]


class _StubPaneDocks:
    """A recorder standing in for ``PaneDocks`` -- no Qt widgets, no
    real docks -- just captures which method was called with what."""

    def __init__(self) -> None:
        self.raised: list[str] = []
        self.reset_calls = 0

    def raise_pane(self, key: str) -> None:
        self.raised.append(key)

    def reset_layout(self) -> None:
        self.reset_calls += 1


class _StubCanvas:
    """A recorder standing in for ``GraphView`` -- just the four
    canvas methods the View menu's own actions now trigger."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def zoom_in(self) -> None:
        self.calls.append("zoom_in")

    def zoom_out(self) -> None:
        self.calls.append("zoom_out")

    def fit_selection(self) -> None:
        self.calls.append("fit_selection")

    def fit_all(self) -> None:
        self.calls.append("fit_all")


def _menu(offscreen_qapp):
    from _pva.views.view_menu import ViewMenu

    pane_stub = _StubPaneDocks()
    canvas_stub = _StubCanvas()
    menu = ViewMenu(pane_stub, canvas_stub)
    return menu, pane_stub, canvas_stub


class TestViewMenu:
    def test_title_is_view(self, offscreen_qapp) -> None:
        menu, _pane_stub, _canvas_stub = _menu(offscreen_qapp)
        assert menu.title() == "View"

    def test_action_texts(self, offscreen_qapp) -> None:
        menu, _pane_stub, _canvas_stub = _menu(offscreen_qapp)
        texts = [action.text() for action in menu.actions() if not action.isSeparator()]
        assert texts == (
            [PANE_TITLES[key] for key in PANE_KEYS]
            + ["Reset pane layout"]
            + _CANVAS_LABELS
        )

    def test_two_separators_around_reset_and_before_canvas_actions(
        self, offscreen_qapp
    ) -> None:
        menu, _pane_stub, _canvas_stub = _menu(offscreen_qapp)
        actions = menu.actions()
        separators = [i for i, a in enumerate(actions) if a.isSeparator()]
        assert len(separators) == 2
        first, second = separators
        assert actions[first + 1].text() == "Reset pane layout"
        assert actions[first - 1].text() == PANE_TITLES[PANE_KEYS[-1]]
        assert actions[second - 1].text() == "Reset pane layout"
        assert actions[second + 1].text() == _CANVAS_LABELS[0]

    def test_pane_action_raises_that_pane(self, offscreen_qapp) -> None:
        menu, pane_stub, _canvas_stub = _menu(offscreen_qapp)
        actions = {a.text(): a for a in menu.actions() if not a.isSeparator()}
        for key in PANE_KEYS:
            actions[PANE_TITLES[key]].trigger()
        assert pane_stub.raised == list(PANE_KEYS)

    def test_reset_action_resets_the_layout(self, offscreen_qapp) -> None:
        menu, pane_stub, _canvas_stub = _menu(offscreen_qapp)
        actions = {a.text(): a for a in menu.actions() if not a.isSeparator()}
        actions["Reset pane layout"].trigger()
        assert pane_stub.reset_calls == 1

    def test_no_shortcuts_on_pane_and_reset_actions(self, offscreen_qapp) -> None:
        menu, _pane_stub, _canvas_stub = _menu(offscreen_qapp)
        actions = {a.text(): a for a in menu.actions() if not a.isSeparator()}
        for key in PANE_KEYS:
            assert actions[PANE_TITLES[key]].shortcut().isEmpty()
        assert actions["Reset pane layout"].shortcut().isEmpty()

    def test_canvas_actions_carry_keymap_sequences_and_trigger_the_stub(
        self, offscreen_qapp
    ) -> None:
        menu, _pane_stub, canvas_stub = _menu(offscreen_qapp)
        actions = {a.text(): a for a in menu.actions() if not a.isSeparator()}
        for command, label, attr in zip(
            _CANVAS_COMMANDS,
            _CANVAS_LABELS,
            ("zoom_in", "zoom_out", "fit_selection", "fit_all"),
        ):
            action = actions[label]
            expected = [s.toString() for s in key_sequences(command)]
            assert [s.toString() for s in action.shortcuts()] == expected
            action.trigger()
            assert canvas_stub.calls[-1] == attr
