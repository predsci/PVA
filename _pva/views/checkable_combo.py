"""``CheckableComboBox``: a dropdown with a checkable, filterable popup
-- the Quantities picker's own combo
(``views/quantities_editor.py``), factored into its own module since
neither the checkable-list mechanics nor the popup shell are specific
to QUANTITIES.

Unlike a plain ``QComboBox`` (one selectable row, closed text = the
chosen item), this shows a multi-select popup (a filter
:class:`QLineEdit` over a checkable :class:`QListWidget`, `Qt.Popup`_
so it dismisses on Escape or an outside click, same idiom as
``views/palette.py``'s ``QuickAddPalette``) and reports its selection
via :attr:`CheckableComboBox.selectionChanged` -- the closed field
shows the checked names joined by ``", "``, or a placeholder when none
are checked.

.. _Qt.Popup: https://doc.qt.io/qt-6/qt.html#WindowType-enum
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .style import METRICS

__all__ = ["CheckableComboBox"]

#: The " (not found)" suffix a stale checked name (no longer among the
#: current ``names``) is listed with -- :meth:`CheckableComboBox.
#: set_items`'s own contract (never silently drop a
#: user's existing selection out from under them).
_NOT_FOUND_SUFFIX = " (not found)"


class _CheckablePopup(QFrame):
    """The dropdown's own popup shell: a filter line over a checkable
    list, dismissed like any ``Qt.Popup`` (Escape, an outside click, or
    an accepted row)."""

    selectionChanged = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "popup")

        self.filter_edit = QLineEdit(self)
        self.filter_edit.setPlaceholderText("Filter…")
        self.list_widget = QListWidget(self)
        self.list_widget.setMaximumHeight(int(METRICS["multichoice_max_h"]))

        layout = QVBoxLayout(self)
        margin = int(METRICS["chrome_padding_wide"])
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(int(METRICS["chrome_padding"]))
        layout.addWidget(self.filter_edit)
        layout.addWidget(self.list_widget)

        self.filter_edit.textChanged.connect(self._apply_filter)
        self.list_widget.itemChanged.connect(self._on_item_changed)

    def set_rows(
        self, names: Sequence[str], checked: set[str], *, not_found: set[str]
    ) -> None:
        """Show ``names`` with the given check states.  When the row
        labels are unchanged only the check states are rewritten in
        place -- a check commits through the parameter model and comes
        straight back here while the popup is open (and while Qt is
        still inside the click that toggled the item), so the list
        keeps its items, scroll position, and filter rather than being
        cleared under the pointer."""
        labels = [
            f"{name}{_NOT_FOUND_SUFFIX}" if name in not_found else name
            for name in names
        ]
        current = [self.list_widget.item(i).text() for i in range(self.list_widget.count())]
        self.list_widget.blockSignals(True)
        try:
            if current != labels:
                self.list_widget.clear()
                for name, label in zip(names, labels, strict=True):
                    item = QListWidgetItem(label, self.list_widget)
                    item.setData(Qt.ItemDataRole.UserRole, name)
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            for i in range(self.list_widget.count()):
                item = self.list_widget.item(i)
                name = item.data(Qt.ItemDataRole.UserRole)
                item.setCheckState(
                    Qt.CheckState.Checked if name in checked else Qt.CheckState.Unchecked
                )
        finally:
            self.list_widget.blockSignals(False)
        self._apply_filter(self.filter_edit.text())

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            item.setHidden(bool(needle) and needle not in item.text().lower())

    def _on_item_changed(self, _item: QListWidgetItem) -> None:
        checked = [
            self.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.list_widget.count())
            if self.list_widget.item(i).checkState() == Qt.CheckState.Checked
        ]
        self.selectionChanged.emit(checked)


class CheckableComboBox(QComboBox):
    """A ``QComboBox`` whose popup is a checkable, filterable list.

    Not editable -- the one dummy item's text is rewritten to the
    joined checked names (or the placeholder) on every change, so the
    closed field reads like an ordinary combo's current text without
    needing a line edit of its own.
    """

    #: Fires with the checked names, in :meth:`set_items`'s own order,
    #: on every popup check/uncheck.
    selectionChanged = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._names: list[str] = []
        self._checked: list[str] = []
        self._placeholder = ""
        self._popup = _CheckablePopup(self)
        self._popup.selectionChanged.connect(self._on_popup_changed)
        self.addItem("")

    def set_placeholder(self, text: str) -> None:
        """The closed field's text while nothing is checked."""
        self._placeholder = text
        self._refresh_text()

    def set_items(self, names: Sequence[str], checked: Sequence[str]) -> None:
        """Repopulate the popup rows from ``names``, keeping any
        ``checked`` entry not in ``names`` listed (suffixed ``" (not
        found)"``) and still checked -- a stale/typo'd name must never
        silently vanish from a user's own selection."""
        names = list(names)
        present = set(names)
        stale = [n for n in checked if n not in present]
        self._names = names + stale
        checked_set = set(checked)
        self._checked = [n for n in self._names if n in checked_set]
        self._popup.set_rows(self._names, checked_set, not_found=set(stale))
        self._refresh_text()

    @property
    def checked(self) -> tuple[str, ...]:
        """The currently checked names, in :meth:`set_items`'s order."""
        return tuple(self._checked)

    def showPopup(self) -> None:  # noqa: N802 (Qt API)
        pos = self.mapToGlobal(self.rect().bottomLeft())
        self._popup.setFixedWidth(max(self.width(), self._popup.sizeHint().width()))
        self._popup.move(pos)
        self._popup.filter_edit.clear()
        self._popup.show()
        self._popup.filter_edit.setFocus()

    def _on_popup_changed(self, checked: list[str]) -> None:
        checked_set = set(checked)
        self._checked = [n for n in self._names if n in checked_set]
        self._refresh_text()
        self.selectionChanged.emit(list(self._checked))

    def _refresh_text(self) -> None:
        text = ", ".join(self._checked) if self._checked else self._placeholder
        self.setItemText(0, text)
