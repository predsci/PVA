"""``OpacityFunctionDialog``: edit, save and pick a custom opacity function.

A top-level window over the opacity library
(:class:`~_pva.base.opacity_functions.OpacityFunctions`): the left list
shows every saved function (kept current by subscribing to the store),
the right side edits one -- name, interpolation, a base-shape row that
seeds the curve with an analytic shape thinned to a chosen number of
control points, two flip buttons that mirror the curve left to right or
invert its opacity, and the interactive :class:`~.opacity_curve.OpacityCurve`
-- and the bottom row's buttons save it (Save overwrites the named function, Save
As... stores a copy under a new name), delete it, or hand it back to the
Plot (Use saves first, then returns ``@<name>``).

:func:`open_opacity_editor` is the seam ``views/editors.py``'s opacity
"Edit..." button calls -- a plain function so a test can monkeypatch it
instead of driving the dialog loop.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..base.errors import ValidationError
from ..base.opacity_functions import (
    CUSTOM_PREFIX,
    INTERPOLATIONS,
    OpacityFunction,
    OpacityFunctions,
    custom_name,
    flip_horizontal,
    flip_vertical,
    is_custom,
    resolve,
)
from ..base.opacity_shapes import (
    DEFAULT_SHAPE_POINTS,
    SHAPE_SAMPLES,
    get_shape,
    shape_names,
    shape_points,
)
from .opacity_curve import OpacityCurve
from .style import METRICS, qta_icon

__all__ = [
    "OpacityFunctionDialog",
    "fill_library_list",
    "library_list",
    "open_opacity_editor",
]


def library_list(parent: QWidget) -> QListWidget:
    """The editors' saved-library list (chrome role ``library_list``):
    rows padded horizontally only, their height fixed per item by
    :func:`fill_library_list`, so the painted row box is exactly the
    row the view reserves and neighboring rows never overlap."""
    listw = QListWidget(parent)
    listw.setProperty("role", "library_list")
    listw.setMaximumWidth(180)
    return listw


def fill_library_list(listw: QListWidget, names: Iterable[str]) -> None:
    """Replace ``listw``'s rows with ``names``, one fixed-height
    (``METRICS["combo_row_h"]``) row each."""
    row_h = int(METRICS["combo_row_h"])
    listw.clear()
    for name in names:
        item = QListWidgetItem(name)
        item.setSizeHint(QSize(0, row_h))
        listw.addItem(item)


class OpacityFunctionDialog(QDialog):
    """The opacity-function editor window (see the module docstring).

    Parameters
    ----------
    store : OpacityFunctions
        The library the list shows and Save / Delete change.
    current : str or None
        The Plot's present ``opacity`` value; an ``@name`` that resolves
        is loaded into the editor.
    colors : numpy.ndarray or None
        An ``(n, 4)`` float RGBA lookup table for the colormap strip.
    clim : tuple of float or None
        The Plot's color limits, labeling the horizontal axis.
    parent : QWidget, optional
        The owning widget.
    """

    def __init__(
        self,
        store: OpacityFunctions,
        current: str | None = None,
        colors: np.ndarray | None = None,
        clim: tuple[float, float] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        # Deferred: `.settings` imports from `.editors`, which imports
        # `open_opacity_editor` from this module.
        from .settings import disable_auto_default

        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Opacity Function")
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

        shape_row = QHBoxLayout()
        shape_row.addWidget(QLabel("Shape", self))
        self._shape = QComboBox(self)
        self._shape.addItem("—")
        self._shape.addItems(list(shape_names()))
        shape_row.addWidget(self._shape, 1)
        shape_row.addWidget(QLabel("Points", self))
        self._shape_count = QSpinBox(self)
        self._shape_count.setRange(2, SHAPE_SAMPLES)
        self._shape_count.setValue(DEFAULT_SHAPE_POINTS)
        shape_row.addWidget(self._shape_count)
        icon_px = int(METRICS["icon_size"])
        self._flip_h_button = self._flip_button(
            "mdi.flip-horizontal", "Flip horizontally (mirror left to right)", icon_px
        )
        self._flip_v_button = self._flip_button(
            "mdi.flip-vertical", "Flip vertically (invert opacity)", icon_px
        )
        shape_row.addWidget(self._flip_h_button)
        shape_row.addWidget(self._flip_v_button)
        right.addLayout(shape_row)

        self._curve = OpacityCurve(self)
        self._curve.set_colormap(colors)
        self._curve.set_clim(clim)
        right.addWidget(self._curve, 1)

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
        self._interp.currentTextChanged.connect(self._curve.set_interp)
        self._shape.activated.connect(self._on_shape_activated)
        self._flip_h_button.clicked.connect(self.flip_horizontal)
        self._flip_v_button.clicked.connect(self.flip_vertical)
        self._shape_count.valueChanged.connect(self._on_shape_count_changed)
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
        self.resize(640, 400)

    # -- state ---------------------------------------------------------------

    def result_value(self) -> str | None:
        """The ``@name`` chosen with Use, or None."""
        return self._result

    def name(self) -> str:
        """The name field's stripped text."""
        return self._name.text().strip()

    def curve(self) -> OpacityCurve:
        """The embedded curve editor."""
        return self._curve

    def current_function(self) -> OpacityFunction:
        """The editor's state as a function called :meth:`name`."""
        return self._curve.function(self.name() or "_")

    def _load_initial(self, current: str | None) -> None:
        fn = None
        if current is not None and is_custom(current):
            name = custom_name(current)
            fn = self._store.get(name) or resolve(name)
        if fn is not None:
            self._show_function(fn)
            self._select_in_list(fn.name)
        else:
            self._name.setText(self._store.unique_name())

    def _flip_button(self, icon: str, tip: str, icon_px: int) -> QToolButton:
        button = QToolButton(self)
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setIcon(qta_icon(icon))
        button.setIconSize(QSize(icon_px, icon_px))
        button.setToolTip(tip)
        return button

    def flip_horizontal(self) -> None:
        """Mirror the current curve left to right, keeping its
        interpolation, and clear the shape combo so the Points spin no
        longer re-applies the pre-flip shape."""
        points = flip_horizontal(self._curve.points(), self._curve.interp())
        self._curve.set_points(points)
        self._shape.setCurrentIndex(0)

    def flip_vertical(self) -> None:
        """Invert the opacity of the current curve and clear the shape
        combo so the Points spin no longer re-applies the pre-flip
        shape."""
        self._curve.set_points(flip_vertical(self._curve.points()))
        self._shape.setCurrentIndex(0)

    def apply_shape(self, name: str, count: int) -> None:
        """Seed the curve with base shape ``name`` thinned to ``count``
        control points, adopting the shape's suggested interpolation."""
        interp = get_shape(name).interp
        self._interp.setCurrentText(interp)
        self._curve.set_interp(interp)
        self._curve.set_points(shape_points(name, count))
        self._show_error("")

    def _on_shape_activated(self, index: int) -> None:
        if index > 0:
            self.apply_shape(self._shape.itemText(index), self._shape_count.value())

    def _on_shape_count_changed(self, count: int) -> None:
        index = self._shape.currentIndex()
        if index > 0:
            self.apply_shape(self._shape.itemText(index), count)

    def _show_function(self, fn: OpacityFunction) -> None:
        self._shape.setCurrentIndex(0)
        self._name.setText(fn.name)
        self._interp.blockSignals(True)
        self._interp.setCurrentText(fn.interp)
        self._interp.blockSignals(False)
        self._curve.set_interp(fn.interp)
        self._curve.set_points(fn.points)
        self._show_error("")

    def _show_error(self, text: str) -> None:
        self._error.setText(text)
        self._error.setVisible(bool(text))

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
        fn = self._store.get(name)
        if fn is not None:
            self._show_function(fn)

    def _detach(self, *_args: object) -> None:
        self._store.unsubscribe(self._refresh_list)

    # -- actions -------------------------------------------------------------

    def save(self) -> bool:
        """Save the editor's function under the name field, overwriting
        a function of that name; False (with the reason shown) on a
        blank name."""
        name = self.name()
        if not name:
            self._show_error("Enter a name for the function.")
            return False
        try:
            fn = self._curve.function(name)
        except ValidationError as exc:
            self._show_error(str(exc))
            return False
        if name in self._store:
            self._store.replace(fn)
        else:
            self._store.add(fn)
        self._show_error("")
        self._select_in_list(name, load=False)
        return True

    def save_as(self, name: str) -> bool:
        """Save the editor's function as a new function ``name``; False
        (with the reason shown) when ``name`` is blank or taken."""
        name = name.strip()
        if not name:
            self._show_error("Enter a name for the function.")
            return False
        if name in self._store:
            self._show_error(f"A function named {name!r} already exists.")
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
        """Delete the function named in the name field from the library;
        False when it is not saved."""
        name = self.name()
        if not self._store.remove(name):
            self._show_error(f"{name!r} is not a saved function.")
            return False
        self._show_error("")
        return True

    def use(self) -> bool:
        """Save the function, then close returning ``@name``."""
        if not self.save():
            return False
        self._result = f"{CUSTOM_PREFIX}{self.name()}"
        self.accept()
        return True


def open_opacity_editor(
    parent: QWidget | None,
    current: str | None,
    store: OpacityFunctions,
    cmap: str | None,
    clim: tuple[float, float] | None,
) -> str | None:
    """Open :class:`OpacityFunctionDialog` over ``store``; returns the
    chosen ``@name`` on Use, or ``None`` on Cancel.

    ``cmap`` is a colormap name for the strip under the axis (None for
    no strip); ``clim`` labels the horizontal axis.  The seam
    ``views/editors.py``'s opacity "Edit..." button calls -- a plain
    function so a test can monkeypatch it.
    """
    dialog = OpacityFunctionDialog(store, current, _colormap_colors(cmap), clim, parent)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    value = dialog.result_value() if accepted else None
    # exec() returns with the dialog merely hidden; release it so each
    # "Edit..." click does not leave another child behind.
    dialog.deleteLater()
    return value


def _colormap_colors(cmap: str | None) -> np.ndarray | None:
    """A 256-entry RGBA table for the colormap name ``cmap`` (None when
    blank or unresolvable)."""
    if not cmap:
        return None
    # Deferred: `.editors` imports this module.
    from .editors import resolved_colormap

    try:
        return np.asarray(resolved_colormap(cmap).lut(256), dtype=float)
    except Exception:
        return None
