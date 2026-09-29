"""The Settings window's read-only Shortcuts page: a reference table
over :func:`~_pva.views.keymap.shortcut_rows` (SCHEMA § Global
settings, Shortcuts) -- no rebinding UI, just what is bound to what.
"""

from __future__ import annotations

from itertools import groupby

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QLabel, QTabWidget, QVBoxLayout, QWidget

from .keymap import shortcut_rows
from .style import apply_form_spacing, apply_pane_margins

__all__ = ["ShortcutsPage"]


class ShortcutsPage(QWidget):
    """One tab per :func:`~_pva.views.keymap.shortcut_rows` category, a
    ``QFormLayout`` of label -> key-sequence rows, selectable text.

    Rebuilt on every :meth:`showEvent` (cheap; a StandardKey-only
    command's native text only resolves with a live application, which
    is exactly when this widget is ever shown)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        self._tabs = QTabWidget(self)
        layout.addWidget(self._tabs)
        self._rebuild()

    def showEvent(self, event: object) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._rebuild()

    def _rebuild(self) -> None:
        # QTabWidget.clear() removes every tab but never deletes the
        # page widgets themselves -- they would otherwise leak on every
        # showEvent; remove each one explicitly and schedule its delete.
        while self._tabs.count():
            widget = self._tabs.widget(0)
            self._tabs.removeTab(0)
            if widget is not None:
                widget.deleteLater()
        for category, entries in groupby(shortcut_rows(), key=lambda row: row[0]):
            page = QWidget(self._tabs)
            form = QFormLayout(page)
            apply_pane_margins(form)
            apply_form_spacing(form)
            for _category, label, keys in entries:
                value = QLabel(keys, page)
                value.setProperty("role", "muted")
                value.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByMouse
                )
                form.addRow(QLabel(label, page), value)
            self._tabs.addTab(page, category)
