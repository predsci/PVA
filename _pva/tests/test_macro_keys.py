"""Tests for views/macro_keys.py (SCHEMA, "Macros"): sequence_text,
wheel_text, normalize_keys, reserved_macro_keys, macro_problem, and
MacroKeyFilter -- all against the ungated ``offscreen_qapp`` fixture
(a live QApplication is needed to construct ``QKeySequence``/events,
but no widget)."""

from __future__ import annotations

from _pva.base.macros import Macro
from _pva.views import macro_keys as mk


# ---------------------------------------------------------------------------
# sequence_text
# ---------------------------------------------------------------------------


class TestSequenceText:
    def test_shift_up(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert (
            mk.sequence_text(int(Qt.Key.Key_Up), Qt.KeyboardModifier.ShiftModifier)
            == "Shift+Up"
        )

    def test_plain_letter(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert (
            mk.sequence_text(int(Qt.Key.Key_J), Qt.KeyboardModifier.NoModifier) == "J"
        )

    def test_ctrl_k(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert (
            mk.sequence_text(int(Qt.Key.Key_K), Qt.KeyboardModifier.ControlModifier)
            == "Ctrl+K"
        )

    def test_modifier_only_is_none(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        for key in (
            Qt.Key.Key_Shift,
            Qt.Key.Key_Control,
            Qt.Key.Key_Meta,
            Qt.Key.Key_Alt,
        ):
            assert (
                mk.sequence_text(int(key), Qt.KeyboardModifier.NoModifier) is None
            )


# ---------------------------------------------------------------------------
# wheel_text
# ---------------------------------------------------------------------------


class TestWheelText:
    def test_positive_angle_delta_is_up(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert mk.wheel_text(Qt.KeyboardModifier.NoModifier, 120, 0) == "Wheel Up"

    def test_negative_angle_delta_is_down(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert mk.wheel_text(Qt.KeyboardModifier.NoModifier, -120, 0) == "Wheel Down"

    def test_zero_is_none(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert mk.wheel_text(Qt.KeyboardModifier.NoModifier, 0, 0) is None

    def test_pixel_delta_fallback_for_trackpads(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert mk.wheel_text(Qt.KeyboardModifier.NoModifier, 0, 5) == "Wheel Up"
        assert mk.wheel_text(Qt.KeyboardModifier.NoModifier, 0, -5) == "Wheel Down"

    def test_modifier_prefix(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        assert (
            mk.wheel_text(Qt.KeyboardModifier.ShiftModifier, -120, 0)
            == "Shift+Wheel Down"
        )


# ---------------------------------------------------------------------------
# normalize_keys
# ---------------------------------------------------------------------------


class TestNormalizeKeys:
    def test_ordinary_combo(self, offscreen_qapp):
        assert mk.normalize_keys("ctrl+s") == "Ctrl+S"

    def test_bare_wheel_token(self, offscreen_qapp):
        assert mk.normalize_keys("Wheel Up") == "Wheel Up"
        assert mk.normalize_keys("wheel down") == "Wheel Down"

    def test_modifier_prefixed_wheel_token(self, offscreen_qapp):
        assert mk.normalize_keys("shift+wheel up") == "Shift+Wheel Up"
        assert mk.normalize_keys("Ctrl+Alt+wheel down") == "Ctrl+Alt+Wheel Down"


# ---------------------------------------------------------------------------
# keycap_labels (SCHEMA, "Macros" -- Macro card keycaps)
# ---------------------------------------------------------------------------


class TestKeycapLabels:
    def test_shift_up_native(self, offscreen_qapp):
        assert mk.keycap_labels("Shift+Up", native=True) == ("⇧", "↑")

    def test_shift_up_non_native(self, offscreen_qapp):
        assert mk.keycap_labels("Shift+Up", native=False) == ("Shift", "Up")

    def test_ctrl_alt_k_native(self, offscreen_qapp):
        assert mk.keycap_labels("Ctrl+Alt+K", native=True) == ("⌘", "⌥", "K")

    def test_ctrl_alt_k_non_native(self, offscreen_qapp):
        assert mk.keycap_labels("Ctrl+Alt+K", native=False) == ("Ctrl", "Alt", "K")

    def test_plain_letter_j_is_the_same_either_way(self, offscreen_qapp):
        assert mk.keycap_labels("J", native=True) == ("J",)
        assert mk.keycap_labels("J", native=False) == ("J",)

    def test_shift_wheel_up_native(self, offscreen_qapp):
        assert mk.keycap_labels("Shift+Wheel Up", native=True) == ("⇧", "Wheel Up")

    def test_shift_wheel_up_non_native(self, offscreen_qapp):
        assert mk.keycap_labels("Shift+Wheel Up", native=False) == (
            "Shift",
            "Wheel Up",
        )

    def test_return_native(self, offscreen_qapp):
        assert mk.keycap_labels("Return", native=True) == ("↩",)

    def test_return_non_native(self, offscreen_qapp):
        assert mk.keycap_labels("Return", native=False) == ("Return",)

    def test_f5_is_verbatim_either_way(self, offscreen_qapp):
        assert mk.keycap_labels("F5", native=True) == ("F5",)
        assert mk.keycap_labels("F5", native=False) == ("F5",)

    def test_empty_string_is_empty_tuple(self, offscreen_qapp):
        assert mk.keycap_labels("", native=True) == ()
        assert mk.keycap_labels("", native=False) == ()

    def test_shift_plus_literal_plus_key_native(self, offscreen_qapp):
        """Regression: a naive ``"+".split()`` over-splits ``"Shift++"``
        (Shift held with the literal ``+`` key, a bindable combo) into
        three tokens with two empties -- only the known leading
        modifier token peels off, the ``"+"`` key itself stays whole."""
        assert mk.keycap_labels("Shift++", native=True) == ("⇧", "+")

    def test_shift_plus_literal_plus_key_non_native(self, offscreen_qapp):
        assert mk.keycap_labels("Shift++", native=False) == ("Shift", "+")

    def test_native_none_follows_sys_platform(self, offscreen_qapp, monkeypatch):
        monkeypatch.setattr(mk.sys, "platform", "darwin")
        assert mk.keycap_labels("Shift+Up") == ("⇧", "↑")
        monkeypatch.setattr(mk.sys, "platform", "linux")
        assert mk.keycap_labels("Shift+Up") == ("Shift", "Up")


# ---------------------------------------------------------------------------
# reserved_macro_keys
# ---------------------------------------------------------------------------


class TestReservedMacroKeys:
    def test_empty_is_refused(self, offscreen_qapp):
        assert mk.reserved_macro_keys("") is not None
        assert mk.reserved_macro_keys("   ") is not None

    def test_window_shortcut_is_refused(self, offscreen_qapp):
        message = mk.reserved_macro_keys("Ctrl+M")
        assert message is not None
        assert "Macro Mode" in message

    def test_standard_key_window_shortcut_is_refused(self, offscreen_qapp):
        # session.save binds via QKeySequence.StandardKey.Save, not a
        # literal string -- bound_command's live key_sequences scan
        # (under this fixture's live QGuiApplication) still catches it.
        message = mk.reserved_macro_keys("Ctrl+S")
        assert message is not None
        assert "Save Session" in message

    def test_ctrl_digit_is_refused(self, offscreen_qapp):
        message = mk.reserved_macro_keys("Ctrl+3")
        assert message is not None
        assert "chorded picking" in message

    def test_bare_digits_are_reserved_for_view_recall(self, offscreen_qapp):
        for digit in ("1", "9"):
            message = mk.reserved_macro_keys(digit)
            assert message is not None
            assert "camera view" in message

    def test_zero_and_modified_digits_are_free(self, offscreen_qapp):
        assert mk.reserved_macro_keys("0") is None
        assert mk.reserved_macro_keys("Shift+1") is None

    def test_plotter_binding_up_refused(self, offscreen_qapp):
        message = mk.reserved_macro_keys("Up")
        assert message is not None
        assert "built-in viewport binding" in message

    def test_plotter_binding_shift_c_refused(self, offscreen_qapp):
        message = mk.reserved_macro_keys("Shift+C")
        assert message is not None
        assert "built-in viewport binding" in message

    def test_bare_wheel_up_refused(self, offscreen_qapp):
        message = mk.reserved_macro_keys("Wheel Up")
        assert message is not None
        assert "built-in viewport binding" in message

    def test_former_onchar_letter_is_accepted(self, offscreen_qapp):
        # R/T/J used to be VTK OnChar bindings (reset camera / trackball
        # / joystick manipulation) and were reserved; QtPlot3d now
        # suppresses CharEvent outright, so PLOTTER_BINDINGS no longer
        # lists them and they are free for a macro.
        assert mk.reserved_macro_keys("R") is None
        assert mk.reserved_macro_keys("T") is None
        assert mk.reserved_macro_keys("J") is None

    def test_modifier_prefixed_wheel_is_accepted(self, offscreen_qapp):
        assert mk.reserved_macro_keys("Shift+Wheel Up") is None

    def test_unreserved_letter_is_accepted(self, offscreen_qapp):
        # K is free: not window-bound, not a chorded digit, and not in
        # PLOTTER_BINDINGS (QtPlot3d suppresses VTK's CharEvent
        # outright, so no OnChar letter is reserved any more --
        # test_former_onchar_letter_is_accepted covers those).
        assert mk.reserved_macro_keys("K") is None


# ---------------------------------------------------------------------------
# macro_problem
# ---------------------------------------------------------------------------


class TestMacroProblem:
    def test_reserved_macro_flagged(self, offscreen_qapp):
        macro = Macro(0, 1, "opacity", "increment", "Up", amount=0.1)
        assert mk.macro_problem(macro) is not None

    def test_bare_digit_macro_flagged(self, offscreen_qapp):
        macro = Macro(0, 1, "opacity", "increment", "3", amount=0.1)
        assert mk.macro_problem(macro) is not None

    def test_clean_macro_is_fine(self, offscreen_qapp):
        macro = Macro(0, 1, "opacity", "increment", "Shift+Up", amount=0.1)
        assert mk.macro_problem(macro) is None


# ---------------------------------------------------------------------------
# MacroKeyFilter
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.fired: list[tuple[str, bool]] = []

    def fire(self, keys: str, auto_repeat: bool) -> bool:
        self.fired.append((keys, auto_repeat))
        return True


def _make_filter(active=True, owns=True, macros=frozenset()):
    from PySide6.QtCore import QObject

    recorder = _Recorder()
    key_filter = mk.MacroKeyFilter(
        recorder.fire,
        lambda: active,
        lambda _obj: owns,
        lambda keys: keys in macros,
    )
    watched = QObject()
    return key_filter, recorder, watched


class TestMacroKeyFilter:
    def test_unrelated_events_skip_the_ownership_check(self, offscreen_qapp):
        """The ownership callback used to run for every event in the
        process (timers, paints, action changes); it now runs only
        for the four consumable types."""
        from PySide6.QtCore import QEvent

        calls: list[object] = []

        def owns(obj):
            calls.append(obj)
            return True

        recorder = _Recorder()
        key_filter = mk.MacroKeyFilter(
            recorder.fire, lambda: True, owns, lambda keys: True
        )
        from PySide6.QtCore import QObject

        watched = QObject()
        for etype in (QEvent.Type.Timer, QEvent.Type.Paint, QEvent.Type.ActionChanged):
            assert key_filter.eventFilter(watched, QEvent(etype)) is False
        assert calls == []
        assert recorder.fired == []

    def test_shortcut_override_consumed_and_accepted_when_bound(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(macros={"Shift+Up"})
        event = QKeyEvent(
            QEvent.Type.ShortcutOverride,
            Qt.Key.Key_Up,
            Qt.KeyboardModifier.ShiftModifier,
        )
        assert key_filter.eventFilter(watched, event) is True
        assert event.isAccepted()
        assert recorder.fired == []  # ShortcutOverride never fires

    def test_shortcut_override_passes_through_when_unbound(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(macros=set())
        event = QKeyEvent(
            QEvent.Type.ShortcutOverride,
            Qt.Key.Key_Up,
            Qt.KeyboardModifier.ShiftModifier,
        )
        assert key_filter.eventFilter(watched, event) is False

    def test_key_press_fires_and_forwards_auto_repeat(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(macros={"K"})
        event = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_K,
            Qt.KeyboardModifier.NoModifier,
            autorep=True,
        )
        assert key_filter.eventFilter(watched, event) is True
        assert recorder.fired == [("K", True)]

    def test_key_press_unbound_passes_through(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(macros=set())
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)
        assert key_filter.eventFilter(watched, event) is False
        assert recorder.fired == []

    def test_key_release_consumed_without_firing(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(macros={"K"})
        event = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)
        assert key_filter.eventFilter(watched, event) is True
        assert recorder.fired == []

    def test_inactive_never_consumes(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(active=False, macros={"K"})
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)
        assert key_filter.eventFilter(watched, event) is False
        assert recorder.fired == []

    def test_not_owned_widget_never_consumes(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        key_filter, recorder, watched = _make_filter(owns=False, macros={"K"})
        event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)
        assert key_filter.eventFilter(watched, event) is False
        assert recorder.fired == []

    def test_matching_wheel_event_fires_once(self, offscreen_qapp):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        key_filter, recorder, watched = _make_filter(macros={"Wheel Up"})
        event = QWheelEvent(
            QPointF(0, 0),
            QPointF(0, 0),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        assert key_filter.eventFilter(watched, event) is True
        assert recorder.fired == [("Wheel Up", False)]

    def test_non_matching_wheel_event_passes_through(self, offscreen_qapp):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        key_filter, recorder, watched = _make_filter(macros={"Wheel Down"})
        event = QWheelEvent(
            QPointF(0, 0),
            QPointF(0, 0),
            QPoint(0, 0),
            QPoint(0, 120),  # up, not bound
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        assert key_filter.eventFilter(watched, event) is False
        assert recorder.fired == []
