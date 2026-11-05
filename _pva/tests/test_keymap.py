"""Tests for _pva/views/keymap.py: the keyboard-shortcut binding table."""

from __future__ import annotations

import re

import pytest

from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base import ValidationError
from _pva.base import NODE_REGISTRY
from _pva.views import keymap
from _pva.views import menu_tree
from _pva.tests.helpers import all_actions


class TestKeymap:
    def test_add_commands_name_addable_types(self):
        # Every add: binding must name a type the Nodes menu actually
        # offers -- registered, and not a spawned result node.
        addable = set(all_actions(menu_tree(NODE_REGISTRY)))
        for command in keymap.KEYMAP:
            if not command.startswith(keymap.ADD_PREFIX):
                continue
            type_name = command[len(keymap.ADD_PREFIX) :]
            assert type_name in NODE_REGISTRY, command
            assert type_name in addable, command

    def test_feature_toggle_chord_is_not_bound(self):
        # The hidden sonification toggle is an unlisted QShortcut; no
        # command may claim its chord.
        from PySide6.QtGui import QKeySequence

        from _pva.views.feature_toggle import FEATURE_TOGGLE_KEYS

        chord = QKeySequence(FEATURE_TOGGLE_KEYS)
        for command in keymap.KEYMAP:
            assert chord not in keymap.key_sequences(command), command

    def test_group_commands_bound(self):
        assert keymap.key_sequences("graph.group")[0].toString() == "Ctrl+G"
        assert keymap.key_sequences("graph.ungroup")[0].toString() == "Ctrl+Shift+G"

    def test_nudge_commands_bound(self):
        commands = [
            f"graph.nudge_{d}{suffix}"
            for suffix in ("", "_far")
            for d in ("left", "right", "up", "down")
        ]
        assert len(commands) == 8
        assert keymap.key_sequences("graph.nudge_left")[0].toString() == "Ctrl+Left"
        assert (
            keymap.key_sequences("graph.nudge_left_far")[0].toString()
            == "Ctrl+Shift+Left"
        )
        labels = {label for category, label, _keys in keymap.shortcut_rows()
                  if category == "Graph"}
        for command in commands:
            assert keymap.key_sequences(command)
            category, label = keymap.COMMAND_LABELS[command]
            assert category == "Graph"
            assert label in labels

    def test_port_side_commands_bound(self):
        for name, arrow in (
            ("left", "Left"),
            ("right", "Right"),
            ("up", "Up"),
            ("down", "Down"),
        ):
            command = f"graph.port_{name}"
            assert keymap.key_sequences(command)[0].toString() == f"Alt+{arrow}"
            assert keymap.COMMAND_LABELS[command][0] == "Graph"

    def test_order_commands_bound(self):
        assert keymap.key_sequences("graph.send_backward")[0].toString() == "Ctrl+["
        assert keymap.key_sequences("graph.send_forward")[0].toString() == "Ctrl+]"
        assert (
            keymap.key_sequences("graph.send_to_back")[0].toString() == "Ctrl+Shift+["
        )
        assert (
            keymap.key_sequences("graph.send_to_front")[0].toString() == "Ctrl+Shift+]"
        )

    def test_capture_commands_bound(self):
        viewport = [s.toString() for s in keymap.key_sequences("capture.viewport")]
        viewport_as = [
            s.toString() for s in keymap.key_sequences("capture.viewport_as")
        ]
        animate = [s.toString() for s in keymap.key_sequences("capture.animate")]
        assert viewport == ["Ctrl+Shift+P"]
        assert viewport_as == ["Ctrl+Alt+Shift+P"]
        assert animate == ["Ctrl+Shift+A"]
        assert keymap.COMMAND_LABELS["capture.animate"] == ("Export", "Animate…")
        # Never a bare Ctrl/Cmd+digit app-wide shortcut.
        assert not any(seq[-1].isdigit() for seq in (*viewport, *viewport_as, *animate))

    def test_evaluate_command_bound(self):
        texts = [s.toString() for s in keymap.key_sequences("graph.evaluate")]
        assert texts == ["Ctrl+Return", "Ctrl+Enter"]

    def test_run_and_auto_execute_commands_bound(self):
        run_texts = [s.toString() for s in keymap.key_sequences("graph.run")]
        assert run_texts == ["Ctrl+Shift+Return", "Ctrl+Shift+Enter"]
        auto_texts = [s.toString() for s in keymap.key_sequences("graph.auto_execute")]
        assert auto_texts == ["Ctrl+E"]
        assert keymap.COMMAND_LABELS["graph.run"] == ("Graph", "Run Graph")
        assert keymap.COMMAND_LABELS["graph.auto_execute"] == (
            "Graph",
            "Toggle Auto Execution",
        )

    def test_new_file_menu_commands_bound(self):
        assert "session.new" in keymap.KEYMAP
        assert "session.save_as" in keymap.KEYMAP
        assert "settings.open" in keymap.KEYMAP

    def test_help_command_bound_and_labeled(self):
        assert "help.docs" in keymap.KEYMAP
        assert keymap.COMMAND_LABELS["help.docs"] == ("Help", "PyVisual Help")
        assert "Help" in keymap._CATEGORY_ORDER

    def test_undo_redo_commands_bound(self):
        # Undo/Redo is StandardKey-only, so unresolvable headless
        # (module docstring); just confirm the bindings exist and are
        # labeled under "Edit".
        assert "edit.undo" in keymap.KEYMAP
        assert "edit.redo" in keymap.KEYMAP
        assert keymap.COMMAND_LABELS["edit.undo"] == ("Edit", "Undo")
        assert keymap.COMMAND_LABELS["edit.redo"] == ("Edit", "Redo")
        assert keymap._CATEGORY_ORDER[0] == "Edit"

    def test_settings_open_ctrl_comma_resolves_headless(self):
        texts = [s.toString() for s in keymap.key_sequences("settings.open")]
        assert "Ctrl+," in texts

    def test_no_duplicate_sequences(self):
        # The whole point of the table: string bindings never collide.
        # (StandardKey expansion needs a live app to resolve; the dead
        # diagnostic ``conflicts()`` that used to check that half is
        # gone, so this reimplements it inline over the public
        # ``key_sequences`` API.)
        claims: dict[str, list[str]] = {}
        for command in keymap.KEYMAP:
            for sequence in keymap.key_sequences(command):
                claims.setdefault(sequence.toString(), []).append(command)
        conflicts = {text: owners for text, owners in claims.items() if len(owners) > 1}
        assert conflicts == {}

    def test_bind_rejects_a_bound_key(self):
        with pytest.raises(ValidationError):
            keymap.bind("test.duplicate", "Ctrl+T")
        assert "test.duplicate" not in keymap.KEYMAP

    def test_bind_rejects_unparseable_and_empty(self):
        with pytest.raises(ValidationError):
            keymap.bind("test.typo", "Crtl+Q")
        with pytest.raises(ValidationError):
            keymap.bind("test.nokeys")

    def test_bind_rejects_a_duplicate_command(self):
        with pytest.raises(ValueError):
            keymap.bind("session.save", "Ctrl+Alt+Shift+F9")

    def test_string_bindings_resolve_headless(self):
        sequences = keymap.key_sequences(keymap.add_command("Tracer"))
        assert [s.toString() for s in sequences] == ["Ctrl+T"]
        assert keymap.primary(keymap.add_command("Tracer")).toString() == ("Ctrl+T")
        assert keymap.shortcut_text(keymap.add_command("Tracer"))

    def test_unbound_command_is_not_an_error(self):
        # Most node types are deliberately unbound.
        command = keymap.add_command("Dot")
        assert command not in keymap.KEYMAP
        assert keymap.key_sequences(command) == []
        assert keymap.primary(command).isEmpty()
        assert keymap.shortcut_text(command) == ""

    def test_standard_keys_are_skipped_headless(self):
        # Resolving a StandardKey without a QGuiApplication segfaults,
        # so key_sequences must not attempt it; graph.delete keeps its
        # string half either way.
        from PySide6.QtGui import QGuiApplication

        texts = [s.toString() for s in keymap.key_sequences("graph.delete")]
        assert "Backspace" in texts
        if QGuiApplication.instance() is None:
            assert keymap.key_sequences("session.save") == []
            assert texts == ["Backspace"]

    def test_apply_shortcut_reports_whether_it_bound(self):
        # A recorder stands in for QAction: constructing a real one
        # segfaults headless, and apply_shortcut only ever calls
        # setShortcuts.
        class Recorder:
            def __init__(self):
                self.shortcuts = None

            def setShortcuts(self, sequences):
                self.shortcuts = sequences

        action = Recorder()
        assert keymap.apply_shortcut(action, keymap.add_command("Tracer"))
        assert [s.toString() for s in action.shortcuts] == ["Ctrl+T"]

        bare = Recorder()
        assert not keymap.apply_shortcut(bare, keymap.add_command("Dot"))
        assert bare.shortcuts is None


# -----------------------------------------------------------------------------
# New bindings (Settings window Style/Shortcuts, more shortcuts)
# -----------------------------------------------------------------------------


class TestNewBindings:
    _NEW_COMMAND_KEYS: dict[str, str] = {
        keymap.add_command("Trace Domain"): "Ctrl+F",
        keymap.add_command("Read"): "Ctrl+Shift+O",
        keymap.add_command("Custom 3D File"): "Ctrl+Shift+R",
        keymap.add_command("MAS File"): "Ctrl+R",
        "graph.save_group": "Ctrl+Alt+G",
        "session.save_template": "Ctrl+Alt+S",
        "session.reload": "Ctrl+Alt+R",
        "graph.copy": "Ctrl+D",
        "graph.deep_copy": "Ctrl+Shift+D",
        "graph.select_all": "Ctrl+A",
        "view.reset": "Ctrl+Shift+H",
        "macro.toggle": "Ctrl+M",
        "macro.edit": "Ctrl+Shift+M",
        # view.fit_all moved off Ctrl+Shift+F onto Ctrl+Shift+= to make
        # room for the new zoom_in/zoom_out/fit_selection commands (one
        # key string per physical chord -- module docstring), then
        # fit_all/fit_selection were swapped back.
        "view.zoom_in": "Ctrl+=",
        "view.zoom_out": "Ctrl+-",
        "view.fit_all": "Ctrl+Shift+-",
        "view.fit_selection": "Ctrl+Shift+=",
        "graph.optimize_layout": "Ctrl+Shift+L",
    }

    def test_every_new_command_is_bound_to_its_key(self):
        for command, key in self._NEW_COMMAND_KEYS.items():
            texts = [s.toString() for s in keymap.key_sequences(command)]
            assert texts == [key], command

    def test_no_bare_ctrl_digit_anywhere(self):
        # Never a bare Ctrl/Cmd+digit app-wide: checked across every
        # string binding in the table, not just the new ones.
        for command in keymap.KEYMAP:
            for sequence in keymap.key_sequences(command):
                text = sequence.toString()
                if re.fullmatch(r"F\d+", text.rsplit("+", 1)[-1]):
                    continue  # function keys (F1 Help) are not digit chords
                assert not text[-1].isdigit(), (command, text)

    def test_trace_direction_chords_are_unbound(self):
        # The per-direction trace chords were retired with the nodes.
        assert keymap.bound_command("Ctrl+B") is None
        assert keymap.bound_command("Ctrl+Shift+B") is None

    def test_old_fit_all_key_is_now_unbound(self):
        # view.fit_all moved off Ctrl+Shift+F -- confirms the old chord
        # was actually freed, not just re-bound alongside the new one.
        assert keymap.bound_command("Ctrl+Shift+F") is None


class TestBoundCommand:
    def test_positive_match(self):
        assert keymap.bound_command("Ctrl+M") == "macro.toggle"
        assert keymap.bound_command("ctrl+m") == "macro.toggle"  # normalizes first

    def test_negative_match(self):
        assert keymap.bound_command("K") is None
        # Ctrl+Shift+Z is edit.redo's own platform expansion on some
        # platforms -- Ctrl+Alt+Shift+Z stays a genuinely unbound
        # example instead.
        assert keymap.bound_command("Ctrl+Alt+Shift+Z") is None

    def test_standard_key_resolves_under_a_live_application(self, offscreen_qapp):
        # session.save binds via QKeySequence.StandardKey.Save, not a
        # literal string -- only resolvable via the live key_sequences
        # scan, not the plain _BOUND dict lookup.
        assert keymap.bound_command("Ctrl+S") == "session.save"

    def test_undo_redo_resolve_under_a_live_application(self, offscreen_qapp):
        # edit.undo/edit.redo bind via QKeySequence.StandardKey only --
        # same live-scan requirement.
        assert keymap.bound_command("Ctrl+Z") == "edit.undo"
        redo_texts = {s.toString() for s in keymap.key_sequences("edit.redo")}
        assert redo_texts  # at least one platform sequence resolved
        for text in redo_texts:
            assert keymap.bound_command(text) == "edit.redo"


class TestPlotterBindings:
    def test_wheel_rows_name_both_zoom_modes(self):
        rows = dict(keymap.PLOTTER_BINDINGS)
        tail = ": dolly, or view angle when the Camera tab's switch is on"
        assert rows["Wheel Up"] == "Zoom in (mouse wheel / trackpad)" + tail
        assert rows["Wheel Down"] == "Zoom out (mouse wheel / trackpad)" + tail

    def test_non_empty(self):
        assert len(keymap.PLOTTER_BINDINGS) > 0

    def test_no_digit_ending_rows_collide_with_keymap(self):
        bound_texts: set[str] = set()
        for command in keymap.KEYMAP:
            for sequence in keymap.key_sequences(command):
                bound_texts.add(sequence.toString())
        digit_rows = {keys for keys, _description in keymap.PLOTTER_BINDINGS if keys and keys[-1].isdigit()}
        assert not (digit_rows & bound_texts)

    def test_shortcut_rows_contains_3d_viewport_rows(self):
        rows = keymap.shortcut_rows()
        categories = {category for category, _label, _keys in rows}
        assert "3D viewport" in categories
        viewport_rows = {keys for category, _label, keys in rows if category == "3D viewport"}
        plotter_keys = {keys for keys, _description in keymap.PLOTTER_BINDINGS}
        assert plotter_keys <= viewport_rows
        assert "—" in viewport_rows  # the leading "built into the plotter" row

    def test_view_recall_row_is_listed(self):
        rows = dict(keymap.PLOTTER_BINDINGS)
        assert rows["1 … 9"] == "Recall saved camera view 1-9 (Camera tab)"

    def test_no_onchar_rows_remain(self):
        # QtPlot3d suppresses CharEvent outright, so no PLOTTER_BINDINGS
        # row is a VTK OnChar binding any more, and none of those keys
        # are listed.
        keys = {keys for keys, _description in keymap.PLOTTER_BINDINGS}
        descriptions = {description for _keys, description in keymap.PLOTTER_BINDINGS}
        assert not any("OnChar" in description for description in descriptions)
        assert "R" not in keys

    def test_ctrl_left_click_pick_row_and_ctrl_left_drag_annotation(self):
        # Cmd/Ctrl+left-click is an additional pick trigger --
        # right-click picking is unchanged, and the pre-existing
        # Ctrl+Left-drag spin row is annotated to say when it applies.
        rows = dict(keymap.PLOTTER_BINDINGS)
        assert rows["Ctrl+Left-click"] == "Pick (when a picker is armed)"
        assert "when no picker is armed" in rows["Ctrl+Left-drag"]
        assert rows["Right-click"] == "Pick (this app's own gesture, when armed)"


class TestCommandLabels:
    def test_every_non_add_command_has_a_label(self):
        for command in keymap.KEYMAP:
            if command.startswith(keymap.ADD_PREFIX):
                continue
            assert command in keymap.COMMAND_LABELS, command

    def test_new_commands_have_labels(self):
        for command in TestNewBindings._NEW_COMMAND_KEYS:
            if command.startswith(keymap.ADD_PREFIX):
                continue
            assert command in keymap.COMMAND_LABELS, command


class TestShortcutRows:
    def test_categories_in_fixed_order(self):
        rows = keymap.shortcut_rows()
        categories = [category for category, _label, _keys in rows]
        seen_order = list(dict.fromkeys(categories))
        assert seen_order == list(keymap._CATEGORY_ORDER)

    def test_contains_every_command_label(self):
        rows = keymap.shortcut_rows()
        labels = {label for _category, label, _keys in rows}
        for command in keymap.KEYMAP:
            if command.startswith(keymap.ADD_PREFIX):
                expected = f"Add {command[len(keymap.ADD_PREFIX):]}"
            else:
                _category, expected = keymap.COMMAND_LABELS[command]
            assert expected in labels, command

    def test_tolerates_blank_keys_for_standardkey_only_commands(self):
        # Headless: a StandardKey-only command (e.g. session.new) still
        # yields a row, with "" for its keys rather than raising.
        rows = keymap.shortcut_rows()
        by_label = {label: keys for _category, label, keys in rows}
        assert "New Session" in by_label  # never raised building this

    def test_gesture_rows_are_included(self):
        rows = keymap.shortcut_rows()
        row_set = set(rows)
        for category, keys, description in keymap.GESTURES:
            assert (category, description, keys) in row_set

    def test_connector_gesture_rows_are_listed(self):
        rows = keymap.shortcut_rows()
        mouse = {(keys, label) for cat, label, keys in rows if cat == "Mouse & trackpad"}
        assert ("⌥ + right-drag", "Cut every connector the line crosses") in mouse
        assert ("Drag a link segment", "Shift an angled connector") in mouse
        assert ("Double-click a link", "Add or remove a break point") in mouse
        assert ("Right-click a link", "Disconnect / Reset path") in mouse

    def test_favorite_gesture_row_listed_under_canvas(self):
        rows = [
            row
            for row in keymap.shortcut_rows()
            if row[0] == "Canvas" and "favorite" in row[1].lower()
        ]
        assert rows

    def test_multi_sequence_commands_show_every_sequence(self, offscreen_qapp):
        # graph.evaluate binds both Return and Enter; graph.delete binds
        # a StandardKey (Delete) plus an explicit Backspace -- both must
        # appear, joined with ", ", not just the primary sequence.
        from PySide6.QtGui import QKeySequence

        def native(text: str) -> str:
            return QKeySequence(text).toString(QKeySequence.SequenceFormat.NativeText)

        by_label = {label: keys for _category, label, keys in keymap.shortcut_rows()}
        evaluate_keys = by_label[keymap.COMMAND_LABELS["graph.evaluate"][1]]
        assert native("Ctrl+Return") in evaluate_keys
        assert native("Ctrl+Enter") in evaluate_keys
        assert ", " in evaluate_keys
        delete_keys = by_label[keymap.COMMAND_LABELS["graph.delete"][1]]
        assert native("Backspace") in delete_keys


class TestConnectMenuShortcut:
    """The Connect Menu keyboard shortcut (SCHEMA § "Canvas right-click
    menu"): Ctrl+Shift+K, unbound anywhere else."""

    def test_connect_menu_command_bound_to_ctrl_shift_k(self):
        sequences = [s.toString() for s in keymap.key_sequences("graph.connect_menu")]
        assert sequences == ["Ctrl+Shift+K"]
        assert keymap.bound_command("Ctrl+Shift+K") == "graph.connect_menu"

    def test_connect_menu_has_canvas_label(self):
        assert keymap.COMMAND_LABELS["graph.connect_menu"] == ("Canvas", "Connect Menu")

    def test_connect_menu_key_not_a_plotter_binding(self):
        from _pva.views.macro_keys import reserved_macro_keys

        assert not any(keys == "Ctrl+Shift+K" for keys, _ in keymap.PLOTTER_BINDINGS)
        message = reserved_macro_keys("Ctrl+Shift+K")
        assert message is not None
        assert "Connect Menu" in message


class TestFontSizeCommands:
    def test_font_size_commands_bound_without_digits(self):
        larger = [s.toString() for s in keymap.key_sequences("view.font_larger")]
        smaller = [s.toString() for s in keymap.key_sequences("view.font_smaller")]
        assert larger == ["Ctrl+Alt+="]
        assert smaller == ["Ctrl+Alt+-"]
        assert keymap.COMMAND_LABELS["view.font_larger"] == ("Canvas", "Larger UI Font")
        assert keymap.COMMAND_LABELS["view.font_smaller"] == (
            "Canvas",
            "Smaller UI Font",
        )
        assert not any(seq[-1].isdigit() for seq in (*larger, *smaller))
