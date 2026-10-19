"""Tests for _pva/views/shortcuts_page.py: the Settings window's
read-only Shortcuts reference page.
"""

from __future__ import annotations

from PySide6.QtWidgets import QFormLayout, QLabel

from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.views import keymap
from _pva.views.shortcuts_page import ShortcutsPage


def _rows(page: ShortcutsPage) -> dict[str, list[tuple[str, str]]]:
    """Every visible ``(label, keys)`` row, keyed by its tab title."""
    out: dict[str, list[tuple[str, str]]] = {}
    for i in range(page._tabs.count()):
        title = page._tabs.tabText(i)
        form: QFormLayout = page._tabs.widget(i).layout()
        rows = []
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget()
            value = form.itemAt(row, QFormLayout.ItemRole.FieldRole).widget()
            rows.append((label.text(), value.text()))
        out[title] = rows
    return out


class TestShortcutsPage:
    def test_one_tab_per_category(self, offscreen_qapp):
        page = ShortcutsPage()
        labels = [page._tabs.tabText(i) for i in range(page._tabs.count())]
        assert labels == [
            "Edit",
            "Session",
            "Graph",
            "Canvas",
            "Nodes",
            "Export",
            "Macros",
            "3D viewport",
            "Mouse & trackpad",
            "Help",
        ]

    def test_every_keymap_command_label_appears(self, offscreen_qapp):
        page = ShortcutsPage()
        rows = _rows(page)
        all_labels = {label for entries in rows.values() for label, _keys in entries}
        for command in keymap.KEYMAP:
            if command.startswith(keymap.ADD_PREFIX):
                label = f"Add {command[len(keymap.ADD_PREFIX):]}"
            else:
                _category, label = keymap.COMMAND_LABELS[command]
            assert label in all_labels, command

    def test_gesture_rows_appear(self, offscreen_qapp):
        page = ShortcutsPage()
        rows = _rows(page)
        for category, keys, description in keymap.GESTURES:
            assert (description, keys) in rows[category]

    def test_3d_viewport_tab_renders_plotter_bindings(self, offscreen_qapp):
        page = ShortcutsPage()
        rows = _rows(page)
        viewport_rows = rows["3D viewport"]
        for keys, description in keymap.PLOTTER_BINDINGS:
            assert (description, keys) in viewport_rows

    def test_value_labels_are_selectable(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        page = ShortcutsPage()
        form: QFormLayout = page._tabs.widget(0).layout()
        value: QLabel = form.itemAt(0, QFormLayout.ItemRole.FieldRole).widget()
        assert (
            value.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse
        )

    def test_connect_menu_row_on_canvas_tab(self, offscreen_qapp):
        page = ShortcutsPage()
        rows = _rows(page)
        labels = [label for label, _keys in rows["Canvas"]]
        assert "Connect Menu" in labels
