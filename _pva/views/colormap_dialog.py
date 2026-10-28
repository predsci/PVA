"""``ColormapDialog``: edit, save and pick a custom colormap.

A top-level window over the colormap library
(:class:`~_pva.base.custom_colormaps.CustomColormaps`): the left list
shows every saved colormap (kept current by subscribing to the store),
the right side edits one -- name, interpolation, a base row that seeds
the stops from a stock colormap thinned to a chosen number of stops, a
flip button that mirrors the gradient left to right, the interactive
:class:`~.colormap_strip.ColormapStrip`, and a row for the selected
stop (position, color swatch, hex) -- and the bottom row's buttons save
it (Save asks for a name when the field is blank and for confirmation
before replacing an edited saved colormap; Save As... stores a copy
under a new name), delete it, or hand it back to the parameter (Use
saves first, then returns ``@<name>``).

:func:`open_colormap_editor` is the seam ``views/editors.py``'s COLORMAP
"Edit..." button calls -- a plain function so a test can monkeypatch it
instead of driving the dialog loop.  :meth:`ColormapDialog.choose_color`
is the matching seam for the color picker.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QInputDialog,
    QMessageBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..base.custom_colormaps import (
    CUSTOM_PREFIX,
    DEFAULT_BASE_STOPS,
    INTERPOLATIONS,
    MAX_STOPS,
    CustomColormap,
    CustomColormaps,
    custom_name,
    flip_stops,
    is_custom,
    resolve,
    stops_from_colormap,
)
from ..base.errors import ValidationError
from .colormap_strip import ColormapStrip
from .opacity_dialog import fill_library_list, library_list
from .style import METRICS, color_swatch_icon, qta_icon

__all__ = ["ColormapDialog", "open_colormap_editor"]

#: Decimal places of the stop-position field.
POSITION_DECIMALS = 3


class ColormapDialog(QDialog):
    """The custom-colormap editor window (see the module docstring).

    Parameters
    ----------
    store : CustomColormaps
        The library the list shows and Save / Delete change.  Save
        (and Use, which saves first) prompts for a name when the field
        is blank and asks before replacing a saved colormap whose
        content differs; the editor opens with a blank name unless
        ``current`` loads a saved colormap.
    current : str or None
        The parameter's present value; an ``@name`` that resolves is
        loaded into the editor.
    parent : QWidget, optional
        The owning widget.
    """

    def __init__(
        self,
        store: CustomColormaps,
        current: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        # Deferred: `.settings` and `.editors` import (directly or not)
        # `open_colormap_editor` from this module.
        from ..base.colormaps import colormap_names
        from .editors import fill_colormap_combo, new_colormap_combo
        from .settings import disable_auto_default

        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Colormap")
        self._store = store
        self._result: str | None = None

        outer = QHBoxLayout(self)
        self._list = library_list(self)
        outer.addWidget(self._list)

        right = QVBoxLayout()
        outer.addLayout(right, 1)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name", self))
        self._name = QLineEdit(self)
        name_row.addWidget(self._name, 1)
        self._interp = QComboBox(self)
        self._interp.addItems(list(INTERPOLATIONS))
        name_row.addWidget(self._interp)
        right.addLayout(name_row)

        base_row = QHBoxLayout()
        base_row.addWidget(QLabel("Based on", self))
        self._base = new_colormap_combo()
        self._base.setParent(self)
        fill_colormap_combo(self._base, colormap_names(), None)
        base_row.addWidget(self._base, 1)
        base_row.addWidget(QLabel("Stops", self))
        self._base_count = QSpinBox(self)
        self._base_count.setRange(2, MAX_STOPS)
        self._base_count.setValue(DEFAULT_BASE_STOPS)
        base_row.addWidget(self._base_count)
        icon_px = int(METRICS["icon_size"])
        self._flip_button = QToolButton(self)
        self._flip_button.setAutoRaise(True)
        self._flip_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._flip_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._flip_button.setIcon(qta_icon("mdi.flip-horizontal"))
        self._flip_button.setIconSize(QSize(icon_px, icon_px))
        self._flip_button.setToolTip("Flip (mirror left to right)")
        base_row.addWidget(self._flip_button)
        right.addLayout(base_row)

        self._strip = ColormapStrip(self)
        right.addWidget(self._strip, 1)

        stop_row = QHBoxLayout()
        stop_row.addWidget(QLabel("Stop", self))
        self._position = QDoubleSpinBox(self)
        self._position.setRange(0.0, 1.0)
        self._position.setDecimals(POSITION_DECIMALS)
        self._position.setSingleStep(0.01)
        stop_row.addWidget(self._position)
        size = int(METRICS["swatch_size"])
        self._swatch_size = size
        self._swatch = QToolButton(self)
        self._swatch.setProperty("role", "swatch")
        self._swatch.setFixedSize(size, size)
        self._swatch.setIconSize(QSize(size, size))
        stop_row.addWidget(self._swatch)
        self._hex = QLineEdit(self)
        self._hex.setPlaceholderText("#rrggbb")
        stop_row.addWidget(self._hex, 1)
        right.addLayout(stop_row)

        self._error = QLabel("", self)
        self._error.setProperty("role", "error")
        self._error.setWordWrap(True)
        self._error.setVisible(False)
        right.addWidget(self._error)

        buttons = QHBoxLayout()
        self._save_button = QPushButton("Save", self)
        self._save_as_button = QPushButton("Save As…", self)
        self._delete_button = QPushButton("Delete", self)
        self._use_button = QPushButton("Use", self)
        self._cancel_button = QPushButton("Cancel", self)
        for button in (
            self._save_button,
            self._save_as_button,
            self._delete_button,
        ):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self._use_button)
        buttons.addWidget(self._cancel_button)
        right.addLayout(buttons)

        self._list.currentTextChanged.connect(self._on_list_selected)
        self._interp.currentTextChanged.connect(self._strip.set_interp)
        self._base.currentIndexChanged.connect(self._on_base_changed)
        self._base_count.valueChanged.connect(self._on_base_count_changed)
        self._flip_button.clicked.connect(self.flip)
        self._strip.selectionChanged.connect(self._sync_stop_row)
        self._strip.changed.connect(self._sync_stop_row)
        self._strip.stopActivated.connect(self._on_stop_activated)
        self._position.valueChanged.connect(self._on_position_changed)
        self._swatch.clicked.connect(self._pick_color)
        self._hex.editingFinished.connect(self._on_hex_finished)
        self._save_button.clicked.connect(self.save)
        self._save_as_button.clicked.connect(self._prompt_save_as)
        self._delete_button.clicked.connect(self.delete)
        self._use_button.clicked.connect(self.use)
        self._cancel_button.clicked.connect(self.reject)
        disable_auto_default(self)

        self._store.subscribe(self._refresh_list)
        self.finished.connect(self._detach)
        self._refresh_list()
        self._load_initial(current)
        self._sync_stop_row()
        self.resize(640, 360)

    # -- state ---------------------------------------------------------------

    def result_value(self) -> str | None:
        """The ``@name`` chosen with Use, or None."""
        return self._result

    def name(self) -> str:
        """The name field's stripped text."""
        return self._name.text().strip()

    def strip(self) -> ColormapStrip:
        """The embedded gradient-stop editor."""
        return self._strip

    def current_colormap(self) -> CustomColormap:
        """The editor's state as a colormap called :meth:`name`."""
        return self._strip.colormap(self.name() or "_")

    def _load_initial(self, current: str | None) -> None:
        cmap = None
        if current is not None and is_custom(current):
            name = custom_name(current)
            cmap = self._store.get(name) or resolve(name)
        if cmap is not None:
            self._show_colormap(cmap)
            self._select_in_list(cmap.name)

    def _clear_base(self) -> None:
        self._base.blockSignals(True)
        self._base.setCurrentIndex(-1)
        self._base.lineEdit().clear()
        self._base.blockSignals(False)

    def _base_name(self) -> str | None:
        index = self._base.currentIndex()
        if index < 0:
            return None
        return self._base.itemData(index, Qt.ItemDataRole.UserRole)

    def flip(self) -> None:
        """Mirror the gradient left to right, keeping its interpolation,
        and clear the base combo so the Stops spin no longer re-applies
        the pre-flip map."""
        self._strip.set_stops(flip_stops(self._strip.stops(), self._strip.interp()))
        self._clear_base()

    def apply_base(self, name: str, count: int) -> None:
        """Seed the gradient with stock colormap ``name`` sampled at
        ``count`` stops, switching to linear interpolation."""
        stops = stops_from_colormap(name, count)
        self._interp.setCurrentText("linear")
        self._strip.set_interp("linear")
        self._strip.set_stops(stops)
        self._show_error("")

    def _on_base_changed(self, index: int) -> None:
        name = self._base_name()
        if name is not None:
            self.apply_base(name, self._base_count.value())

    def _on_base_count_changed(self, count: int) -> None:
        name = self._base_name()
        if name is not None:
            self.apply_base(name, count)

    def _show_colormap(self, cmap: CustomColormap) -> None:
        self._clear_base()
        self._name.setText(cmap.name)
        self._interp.blockSignals(True)
        self._interp.setCurrentText(cmap.interp)
        self._interp.blockSignals(False)
        self._strip.set_interp(cmap.interp)
        self._strip.set_stops(cmap.stops)
        self._show_error("")

    def _show_error(self, text: str) -> None:
        self._error.setText(text)
        self._error.setVisible(bool(text))

    # -- the selected stop ---------------------------------------------------

    def _sync_stop_row(self) -> None:
        index = self._strip.selected()
        stops = self._strip.stops()
        selected = index is not None and 0 <= index < len(stops)
        interior = selected and 0 < index < len(stops) - 1
        self._position.blockSignals(True)
        self._hex.blockSignals(True)
        if selected:
            x, color = stops[index]
            self._position.setValue(x)
            self._hex.setText(color)
            self._swatch.setIcon(color_swatch_icon(color, self._swatch_size))
        else:
            self._position.setValue(0.0)
            self._hex.clear()
            self._swatch.setIcon(color_swatch_icon(None, self._swatch_size))
        self._position.blockSignals(False)
        self._hex.blockSignals(False)
        self._position.setEnabled(interior)
        self._swatch.setEnabled(selected)
        self._hex.setEnabled(selected)

    def _on_position_changed(self, value: float) -> None:
        index = self._strip.selected()
        if index is not None:
            self._strip.move_stop(index, value)

    def _on_hex_finished(self) -> None:
        index = self._strip.selected()
        if index is None:
            return
        try:
            self._strip.set_color(index, self._hex.text())
        except ValidationError as exc:
            self._show_error(str(exc))
            return
        self._show_error("")
        self._sync_stop_row()

    def choose_color(self, initial: QColor) -> QColor | None:
        """Ask for a color starting at ``initial``; None when cancelled.
        The seam tests replace instead of driving a modal picker."""
        chosen = QColorDialog.getColor(initial, self, "Stop color")
        return chosen if chosen.isValid() else None

    def _pick_color(self, *_args: object) -> None:
        index = self._strip.selected()
        if index is None:
            return
        chosen = self.choose_color(QColor(self._strip.stops()[index][1]))
        if chosen is None:
            return
        try:
            self._strip.set_color(index, chosen.name())
        except ValidationError as exc:
            self._show_error(str(exc))
            return
        self._show_error("")
        self._sync_stop_row()

    def _on_stop_activated(self, index: int) -> None:
        self._strip.set_selected(index)
        self._pick_color()

    # -- the saved list ------------------------------------------------------

    def _refresh_list(self) -> None:
        keep = self._list.currentItem().text() if self._list.currentItem() else None
        self._list.blockSignals(True)
        fill_library_list(self._list, self._store.names())
        self._list.blockSignals(False)
        if keep is not None:
            self._select_in_list(keep, load=False)

    def _select_in_list(self, name: str, *, load: bool = True) -> None:
        for row in range(self._list.count()):
            if self._list.item(row).text() == name:
                self._list.blockSignals(not load)
                self._list.setCurrentRow(row)
                self._list.blockSignals(False)
                return

    def _on_list_selected(self, name: str) -> None:
        cmap = self._store.get(name)
        if cmap is not None:
            self._show_colormap(cmap)

    def _detach(self, *_args: object) -> None:
        self._store.unsubscribe(self._refresh_list)

    # -- actions -------------------------------------------------------------

    def ask_name(self) -> str | None:
        """Prompt for a name for an unnamed colormap; None when
        cancelled.  The seam tests replace instead of driving a modal
        prompt."""
        name, ok = QInputDialog.getText(
            self, "Name the Colormap", "Name", text=self._store.unique_name()
        )
        return name if ok else None

    def confirm_overwrite(self, name: str) -> bool:
        """Ask whether to replace the saved colormap ``name``: Replace /
        Cancel, Cancel the default.  The seam tests replace instead of
        driving a modal box."""
        box = QMessageBox(self)
        box.setWindowTitle("Replace Colormap?")
        box.setText(f"A colormap named \u201c{name}\u201d already exists.")
        box.setInformativeText("Replace it with the edited colormap?")
        box.setIcon(QMessageBox.Icon.Warning)
        replace_button = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_button)
        box.exec()
        return box.clickedButton() is replace_button

    def save(self) -> bool:
        """Save the editor's colormap under the name field; False (with
        the reason shown) on a blank or illegal name.

        A blank field prompts for a name (:meth:`ask_name`); cancelling
        the prompt leaves nothing saved.  A name already in the library
        is replaced only after :meth:`confirm_overwrite`, and only when
        the editor's content differs from the saved colormap; declining
        leaves the library untouched.
        """
        name = self.name()
        if not name:
            asked = self.ask_name()
            name = asked.strip() if asked is not None else ""
            if not name:
                self._show_error("Enter a name for the colormap.")
                return False
            self._name.setText(name)
        try:
            cmap = self._strip.colormap(name)
        except ValidationError as exc:
            self._show_error(str(exc))
            return False
        if name in self._store:
            if self._store.get(name) == cmap:
                self._show_error("")
                self._select_in_list(name, load=False)
                return True
            if not self.confirm_overwrite(name):
                self._show_error("")
                return False
            self._store.replace(cmap)
        else:
            self._store.add(cmap)
        self._show_error("")
        self._select_in_list(name, load=False)
        return True

    def save_as(self, name: str) -> bool:
        """Save the editor's colormap as a new colormap ``name``; False
        (with the reason shown) when ``name`` is blank or taken."""
        name = name.strip()
        if not name:
            self._show_error("Enter a name for the colormap.")
            return False
        if name in self._store:
            self._show_error(f"A colormap named {name!r} already exists.")
            return False
        self._name.setText(name)
        return self.save()

    def _prompt_save_as(self) -> None:
        name, ok = QInputDialog.getText(
            self, "Save As", "Name", text=self._store.unique_name()
        )
        if ok:
            self.save_as(name)

    def delete(self) -> bool:
        """Delete the colormap named in the name field from the
        library; False when it is not saved."""
        name = self.name()
        if not self._store.remove(name):
            self._show_error(f"{name!r} is not a saved colormap.")
            return False
        self._show_error("")
        return True

    def use(self) -> bool:
        """Save the colormap, then close returning ``@name``."""
        if not self.save():
            return False
        self._result = f"{CUSTOM_PREFIX}{self.name()}"
        self.accept()
        return True


def open_colormap_editor(
    parent: QWidget | None, current: str | None, store: CustomColormaps
) -> str | None:
    """Open :class:`ColormapDialog` over ``store``; returns the chosen
    ``@name`` on Use, or ``None`` on Cancel.

    The seam ``views/editors.py``'s colormap "Edit..." button calls -- a
    plain function so a test can monkeypatch it.
    """
    dialog = ColormapDialog(store, current, parent)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    value = dialog.result_value() if accepted else None
    # exec() returns with the dialog merely hidden; release it so each
    # "Edit..." click does not leave another child behind.
    dialog.deleteLater()
    return value
