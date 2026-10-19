"""The Settings window: a non-modal, tabbed editor over every
:data:`~_pva.base.settings.SETTING_SPECS` key, plus a Groups tab for
renaming/deleting the user's own saved groups -- one of
:class:`SettingsDialog`'s four nav sections (**Defaults**, this
module's own; **Style**, :class:`~_pva.views.style_page.StylePage`;
**Plotter**, :class:`~_pva.views.plotter_page.PlotterPage`; and the
read-only **Shortcuts**).

Moved out of ``app.py`` and rewritten from the old
one-key-at-a-time non-modal popup that used to back the Settings menu:
one tab per :data:`~_pva.base.settings.NAMESPACE_LABELS` namespace,
each field a typed editor (:func:`make_setting_editor`, model-free --
it knows nothing about ``SettingsDialog`` beyond the ``on_commit``
callback it is handed; shared by the Style and Plotter pages too).
Every field **stages** its edit rather than
writing it immediately: ``on_commit`` runs
:meth:`SettingsDialog._stage`, which validates against the key's
:class:`~_pva.base.settings.SettingSpec` bounds/choices and, on
success, buffers the value in a pending map (or drops it back out when
it matches the live value); a rejected edit shows an inline red hint
(same protocol as ``panes.py``'s ``ParameterPane._show_error`` -- never
a dialog) and re-syncs the widget to the last-good (pending-or-live)
value.  The bottom row's **Save changes** / **Discard changes** pair
(enabled only while anything is pending) commits every staged key at
once (``Settings.set`` + one ``Settings.save``) or reverts every
editor; Restore Defaults stages the shipped defaults the same way
(nothing written until Save).  Closing the window, or quitting the app
with anything still pending, prompts Save / Discard / Cancel
(:func:`ask_settings_discard`); the only other control is Close.

:func:`settings_tabs` / :func:`restore_defaults` / :func:`field_label`
/ :func:`settings_default_diff` are the pure, headless-testable halves
(mirroring ``menus.py``'s ``menu_tree`` / ``action_enablement`` split);
:func:`apply_setting` (kept from the old module, immediate
validate-and-persist) and :func:`validate_setting` (validate-only, no
persistence -- what the buffered pending model actually calls) are the
plain, Qt-free steps tests can drive without a widget.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QSearchableComboBox

from ..base.colormaps import colormap_names
from ..base.errors import PvaError, SessionError, ValidationError
from ..base.favorites import Favorites, template_key
from ..base.settings import (
    NAMESPACE_LABELS,
    SETTING_SPECS,
    Settings,
    SettingKind,
    SettingSpec,
    get_settings,
)
from ..base.templates import (
    delete_template,
    load_template,
    rename_template,
    stock_groups,
    user_groups,
)
from ..utils.typing import PathLike
from .editors import (
    apply_spin_bounds,
    fill_colormap_combo,
    make_switch_editor,
    new_colormap_combo,
)
from .style import (
    APP,
    METRICS,
    apply_form_spacing,
    apply_pane_margins,
    color_swatch_icon,
    qta_icon,
)

__all__ = [
    "apply_setting",
    "validate_setting",
    "settings_tabs",
    "settings_pages",
    "restore_defaults",
    "settings_default_diff",
    "field_label",
    "make_setting_editor",
    "notify_restart",
    "ask_settings_discard",
    "SettingsDialog",
    "ConfirmButton",
    "disable_auto_default",
]


def apply_setting(settings: Settings, key: str, value: object) -> tuple[bool, str]:
    """Validate and persist one parsed setting value.

    Returns
    -------
    (bool, str)
        ``(True, "<key> = <value!r>")`` on success, or ``(False,
        "<key>: <error>")`` on a guarded failure -- either way, a
        ready-to-log terminal message.
    """
    try:
        settings.set(key, value)
        settings.save()
    except (PvaError, KeyError) as exc:
        return False, f"{key}: {exc}"
    return True, f"{key} = {value!r}"


def validate_setting(settings: Settings, key: str, value: object) -> tuple[bool, str]:
    """Check one parsed setting value without persisting it (:meth:`~
    _pva.base.settings.Settings.validate`) -- the Settings window's
    buffered pending model (:meth:`SettingsDialog._stage`) uses this to
    validate a staged edit before it is ever committed.

    Returns
    -------
    (bool, str)
        ``(True, "<key> = <value!r>")`` on success, or ``(False,
        "<key>: <error>")`` on a guarded failure -- either way, a
        ready-to-log terminal message (mirrors :func:`apply_setting`).
    """
    try:
        settings.validate(key, value)
    except (PvaError, KeyError) as exc:
        return False, f"{key}: {exc}"
    return True, f"{key} = {value!r}"


# ---------------------------------------------------------------------------
# Pure halves
# ---------------------------------------------------------------------------


def settings_tabs(
    specs: Mapping[str, SettingSpec],
) -> tuple[tuple[str, str, tuple[SettingSpec, ...]], ...]:
    """Group ``specs`` into per-namespace tabs, in
    :data:`~_pva.base.settings.NAMESPACE_LABELS`' tab order; each
    namespace's own specs keep ``specs``' insertion order.

    Returns
    -------
    tuple of (namespace, label, specs)
        One entry per :data:`NAMESPACE_LABELS` namespace.  The Groups
        tab is not a settings namespace -- :class:`SettingsDialog`
        appends it separately.
    """
    by_namespace: dict[str, list[SettingSpec]] = {ns: [] for ns in NAMESPACE_LABELS}
    for spec in specs.values():
        by_namespace[spec.namespace].append(spec)
    return tuple(
        (namespace, label, tuple(by_namespace[namespace]))
        for namespace, label in NAMESPACE_LABELS.items()
    )


def settings_pages() -> tuple[str, ...]:
    """The Settings window's left-hand nav row labels, in order --
    :class:`SettingsDialog`'s four sections: the existing per-namespace
    Defaults tabs, the Style page, the Plotter page, and the read-only
    Shortcuts reference."""
    return ("Defaults", "Style", "Plotter", "Shortcuts")


#: :func:`settings_pages` row indices, named -- ``SettingsDialog`` reads
#: these instead of raw ``1``/``2``/``3`` so a reordered
#: ``settings_pages()`` could never silently desync the nav-row
#: dispatch below.
_STYLE_ROW = settings_pages().index("Style")
_PLOTTER_ROW = settings_pages().index("Plotter")
_SHORTCUTS_ROW = settings_pages().index("Shortcuts")


def restore_defaults(settings: Settings) -> list[tuple[str, Any, Any]]:
    """Reset every key to its default and persist, reporting exactly
    what changed.

    Returns
    -------
    list of (key, old, new)
        One entry per key whose value actually changed (a key already
        at its default is not reported).
    """
    changed: list[tuple[str, Any, Any]] = []
    for key in settings:
        old = settings.get(key)
        default = Settings.DEFAULTS[key]
        if old != default:
            changed.append((key, old, default))
    settings.reset()
    settings.save()
    return changed


def settings_default_diff(settings: Settings) -> list[tuple[str, Any]]:
    """Every ``(key, default)`` whose live value in ``settings``
    differs from :attr:`~_pva.base.settings.Settings.DEFAULTS`, without
    writing -- the non-mutating, live-value-only half of
    :func:`restore_defaults` (the Settings window's own Defaults-page
    Restore Defaults diffs against the *effective*, pending-or-live
    value instead, so an already-staged edit is never missed -- see
    :meth:`SettingsDialog._on_restore_defaults`).

    Returns
    -------
    list of (key, default)
        One entry per key whose live value differs from its default --
        a key already at its default is not reported.
    """
    return [
        (key, Settings.DEFAULTS[key])
        for key in settings
        if settings.get(key) != Settings.DEFAULTS[key]
    ]


def field_label(spec: SettingSpec) -> str:
    """``spec``'s row label -- its label, with a parenthesized unit
    suffix when it carries one (e.g. ``"Launch radius (R_sun)"``)."""
    if spec.unit:
        return f"{spec.label} ({spec.unit})"
    return spec.label


# ---------------------------------------------------------------------------
# Editors (model-free: (spec, value, on_commit) -> (widget, setter))
# ---------------------------------------------------------------------------


def make_setting_editor(
    spec: SettingSpec, value: Any, on_commit: Callable[[Any], None]
) -> tuple[QWidget, Callable[[Any], None]]:
    """Build the editor widget for one setting key.

    Parameters
    ----------
    spec : SettingSpec
        The key's spec (kind, bounds/choices, unit, decimals).
    value : object
        The value to display initially.
    on_commit : callable
        ``on_commit(value)`` -- called on every user commit: a spin
        box's ``valueChanged`` (keyboard tracking off, so typed digits
        coalesce into one commit), a combo's ``currentIndexChanged``,
        or a line edit's ``editingFinished`` when the text actually
        changed.  The caller (:class:`SettingsDialog`) validates,
        persists, and on failure calls the returned setter to re-sync
        the widget to the last-good value.

    Returns
    -------
    (QWidget, callable)
        The widget, and ``setter(value)`` -- re-syncs the widget's
        displayed value without re-firing ``on_commit`` (used to
        restore the last-good value after a rejected edit, and by
        Restore Defaults).
    """
    if spec.kind is SettingKind.CHOICE:
        return _make_choice_setting_editor(spec, value, on_commit)
    if spec.kind is SettingKind.COLORMAP:
        return _make_colormap_setting_editor(value, on_commit)
    if spec.kind is SettingKind.COLOR:
        return _make_color_setting_editor(value, on_commit)
    if spec.kind is SettingKind.STR:
        return _make_str_setting_editor(spec, value, on_commit)
    if spec.kind is SettingKind.DIRECTORY:
        return _make_directory_setting_editor(spec, value, on_commit)
    if spec.kind is SettingKind.BOOL:
        return make_switch_editor(bool(value), on_commit)
    integer = spec.kind is SettingKind.INT
    return _make_spin_setting_editor(spec, value, integer=integer, on_commit=on_commit)


def _make_spin_setting_editor(
    spec: SettingSpec,
    value: Any,
    *,
    integer: bool,
    on_commit: Callable[[Any], None],
) -> tuple[QWidget, Callable[[Any], None]]:
    spin = QSpinBox() if integer else QDoubleSpinBox()
    spin.setKeyboardTracking(False)
    apply_spin_bounds(spin, spec, integer=integer)
    if not integer:
        spin.setDecimals(
            spec.decimals
            if spec.decimals is not None
            else int(METRICS["float_decimals"])
        )
    if spec.unit:
        spin.setSuffix(f" {spec.unit}")
    spin.setValue(int(value) if integer else float(value))
    spin.valueChanged.connect(lambda v: on_commit(int(v) if integer else float(v)))

    def setter(v: Any, w=spin) -> None:
        w.blockSignals(True)
        w.setValue(int(v) if integer else float(v))
        w.blockSignals(False)

    return spin, setter


def _make_choice_setting_editor(
    spec: SettingSpec, value: Any, on_commit: Callable[[Any], None]
) -> tuple[QWidget, Callable[[Any], None]]:
    """The flat CHOICE editor: a plain :class:`QComboBox`, or --
    ``APP["searchable_choice_min"]`` choices or more -- a
    :class:`~superqt.QSearchableComboBox` (mirrors ``views/editors.py``'s
    own CHOICE editor's searchable threshold)."""
    choices = list(spec.choices or ())
    searchable = len(choices) >= int(APP["searchable_choice_min"])
    combo: QComboBox = QSearchableComboBox() if searchable else QComboBox()

    def _select(w: QComboBox, v: Any) -> None:
        if v in choices:
            w.setCurrentIndex(choices.index(v))
        else:
            w.setCurrentIndex(-1)
            if searchable:
                w.lineEdit().clear()

    for choice in choices:
        combo.addItem(choice, choice)
    _select(combo, value)
    combo.currentIndexChanged.connect(
        lambda i, w=combo: on_commit(w.itemData(i)) if 0 <= i < w.count() else None
    )

    def setter(v: Any, w=combo) -> None:
        w.blockSignals(True)
        _select(w, v)
        w.blockSignals(False)

    return combo, setter


def _make_colormap_setting_editor(
    value: Any, on_commit: Callable[[Any], None]
) -> tuple[QWidget, Callable[[Any], None]]:
    """The COLORMAP editor for ``render.colormap`` (the default
    colormap seeded into new Plot nodes): a
    :class:`~superqt.cmap.QColormapComboBox` built via
    :func:`~_pva.views.editors.new_colormap_combo` (the same
    construction and :func:`~_pva.views.editors.fill_colormap_combo`
    helper as ``views/editors.py``'s own COLORMAP parameter editor, so
    the two can never drift)."""
    combo = new_colormap_combo()
    names = colormap_names()
    fill_colormap_combo(combo, names, value)
    combo.currentIndexChanged.connect(
        lambda i, w=combo: (
            on_commit(w.itemData(i, Qt.ItemDataRole.UserRole))
            if 0 <= i < w.count()
            and w.itemData(i, Qt.ItemDataRole.UserRole) is not None
            else None
        )
    )

    def setter(v: Any, w=combo) -> None:
        w.blockSignals(True)
        fill_colormap_combo(w, names, v)
        w.blockSignals(False)

    return combo, setter


def _make_color_setting_editor(
    value: Any, on_commit: Callable[[Any], Any]
) -> tuple[QWidget, Callable[[Any], None]]:
    """The COLOR editor: a swatch :class:`QToolButton` opening
    :class:`QColorDialog` -- lifted out of the Style page's former
    private ``StylePage._make_color_editor`` (identical behavior) so
    the Plotter page (``views/plotter_page.py``) shares it too.

    Stages first, repainting the swatch only once ``on_commit`` (the
    caller's pending-model ``_stage``) actually accepts the value --
    never on a rejected edit."""
    size = int(METRICS["swatch_size"])
    state = {"value": str(value)}
    swatch = QToolButton()
    swatch.setProperty("role", "swatch")
    swatch.setFixedSize(size, size)
    swatch.setIconSize(QSize(size, size))
    swatch.setIcon(color_swatch_icon(state["value"], size))

    def pick_color(*_args: object, w: QToolButton = swatch) -> None:
        current = QColor(state["value"])
        chosen = QColorDialog.getColor(current, w, "Choose color")
        if not chosen.isValid():
            return
        hex_name = chosen.name().lower()
        if not on_commit(hex_name):
            return
        setter(hex_name)

    swatch.clicked.connect(pick_color)

    def setter(v: Any, w: QToolButton = swatch) -> None:
        state["value"] = str(v)
        w.setIcon(color_swatch_icon(state["value"], size))

    return swatch, setter


def _make_str_setting_editor(
    spec: SettingSpec, value: Any, on_commit: Callable[[Any], None]
) -> tuple[QWidget, Callable[[Any], None]]:
    line = QLineEdit(str(value))
    last = {"text": str(value)}

    def commit(w=line) -> None:
        text = w.text()
        if text != last["text"]:
            last["text"] = text
            on_commit(text)

    line.editingFinished.connect(commit)

    def setter(v: Any, w=line) -> None:
        w.blockSignals(True)
        w.setText(str(v))
        w.blockSignals(False)
        last["text"] = str(v)

    return line, setter


def disable_auto_default(dialog: QWidget) -> None:
    """Strip Qt's auto-default from every push button under ``dialog``.

    A ``QPushButton`` inside a ``QDialog`` is *auto-default* by default,
    so pressing Enter in any editor "clicks" the dialog's default
    button -- with none set explicitly, the first auto-default button
    created.  In the Settings window that was Restore Defaults, so
    committing an edit with Enter immediately reverted the whole page.
    Enter must stay inside the editor and only commit
    it; buttons are for clicking.  Call once after a dialog's buttons
    are built (rows built later use :class:`ConfirmButton`, which opts
    out on its own)."""
    for button in dialog.findChildren(QPushButton):
        button.setAutoDefault(False)
        button.setDefault(False)


def _make_directory_setting_editor(
    spec: SettingSpec, value: Any, on_commit: Callable[[Any], None]
) -> tuple[QWidget, Callable[[Any], None]]:
    """The STR editor plus a Browse… button opening the system folder
    picker (``QFileDialog.getExistingDirectory``, the same native
    dialog the session/export menus use).  A pick sets the line edit
    and commits through the STR editor's own path, so a canceled
    dialog (empty result) commits nothing; typing still commits on
    ``editingFinished`` exactly as before.  The picker starts in the
    current value when one is set, else the user's home.  The
    returned setter is the STR editor's (re-syncs the line edit)."""
    line, setter = _make_str_setting_editor(spec, value, on_commit)
    assert isinstance(line, QLineEdit)
    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(int(METRICS["form_label_spacing"]))
    line.setParent(container)
    browse = QPushButton("Browse…", container)
    browse.setAutoDefault(False)  # Enter in the line edit must not re-open it
    box.addWidget(line, 1)
    box.addWidget(browse)

    def pick_directory(*_args: object, w: QLineEdit = line) -> None:
        start = w.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(container, spec.label, start)
        if chosen:
            w.setText(chosen)
            w.editingFinished.emit()  # the STR editor's commit-if-changed path

    browse.clicked.connect(pick_directory)
    return container, setter


# ---------------------------------------------------------------------------
# Two-step confirm button (the Groups tab's Delete)
# ---------------------------------------------------------------------------


class ConfirmButton(QPushButton):
    """A two-step destructive button (SCHEMA "GUI surfaces": no
    blocking confirm dialogs): the first press arms it ("Confirm
    delete…"); a second press while armed fires :attr:`confirmed`;
    losing focus while armed disarms it back to the plain label.

    Public (promoted from the former ``_ConfirmButton``) so other
    modules reuse it instead of duplicating (the Macro
    editor's two-step Remove, ``views/macro_ui.py``)."""

    confirmed = Signal()

    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.setAutoDefault(False)  # Enter in a sibling editor must not arm it
        self._label = label
        self._set_armed(False)
        self.clicked.connect(self._on_clicked)

    def _set_armed(self, armed: bool) -> None:
        """Set the ``armed`` dynamic property (the QSS
        ``ConfirmButton[armed="true"]`` selector) and re-polish so the
        style picks it up immediately, syncing the label to match."""
        self.setProperty("armed", armed)
        self.style().unpolish(self)
        self.style().polish(self)
        self.setText(f"Confirm {self._label.lower()}" if armed else self._label)

    def _on_clicked(self) -> None:
        if self.property("armed"):
            self._set_armed(False)
            self.confirmed.emit()
        else:
            self._set_armed(True)

    def focusOutEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        self._set_armed(False)
        super().focusOutEvent(event)



# ---------------------------------------------------------------------------
# Groups tab
# ---------------------------------------------------------------------------


class _GroupsTab(QWidget):
    """The Settings window's Groups tab: rename/delete saved groups
    inline; stock groups listed read-only (SCHEMA, "Groups").  Both
    lists are nested on disk (a subfolder is a Stock ▸ / Saved ▸
    submenu); the read-only stock list shows each entry's full
    :meth:`~_pva.base.templates.TemplateTree.flat` label (e.g.
    ``"Readers / MAS Reader"``), while an editable saved-group row
    shows the template's own inner name (rename affects only the
    filename, never the folder it sits in -- ``rename_template`` keeps
    a nested file in its subfolder) alongside its full path in the
    muted label.

    :meth:`refresh` rebuilds both groups from disk -- the dialog calls
    it on show, and a successful rename/delete calls it again
    immediately (the Groups menu's own Saved ▸ submenu already
    rebuilds on its own ``aboutToShow``, so no separate invalidation
    hook is needed there).

    With a favorites store, every saved and stock row carries a
    checkable star toggling that template's favorite; a rename carries
    the favorite to the new file, a delete drops it.

    Signals
    -------
    changed()
        A rename or delete succeeded.
    """

    changed = Signal()

    def __init__(
        self,
        groups_directory: PathLike | None = None,
        *,
        log: Callable[[str, bool], None] | None = None,
        favorites: Favorites | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._directory = groups_directory
        self._favorites = favorites
        self._log = log if log is not None else (lambda message, ok: None)
        self._error_labels: dict[Path, QLabel] = {}

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        self._user_box = QGroupBox("Saved groups", self)
        self._user_layout = QFormLayout(self._user_box)
        apply_form_spacing(self._user_layout)
        layout.addWidget(self._user_box)
        self._stock_box = QGroupBox("Stock groups", self)
        self._stock_layout = QVBoxLayout(self._stock_box)
        layout.addWidget(self._stock_box)
        layout.addStretch(1)

    def refresh(self) -> None:
        self._rebuild_user()
        self._rebuild_stock()

    def _clear_form(self, form: QFormLayout) -> None:
        while form.rowCount():
            form.removeRow(0)

    def _clear_layout(self, box: QVBoxLayout) -> None:
        while box.count():
            item = box.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _rebuild_user(self) -> None:
        self._clear_form(self._user_layout)
        self._error_labels = {}
        entries = user_groups(self._directory).flat()
        if not entries:
            self._user_layout.addRow(QLabel("No saved groups.", self._user_box))
            return
        for path in entries.values():
            # The row shows the template's own inner name, not the
            # folder-prefixed flat() label -- a nested template's name
            # is unaffected by where it happens to sit on disk.
            self._user_layout.addRow(
                self._build_user_row(load_template(path).name, path)
            )

    def _star_button(self, path: Path, parent: QWidget) -> QToolButton | None:
        """The checkable favorite star for the template at ``path``, or
        None without a favorites store or a favorite key for the
        path."""
        if self._favorites is None:
            return None
        key = template_key(path)
        if key is None:
            return None
        entry = ("group", key)
        button = QToolButton(parent)
        button.setAutoRaise(True)
        button.setCheckable(True)
        button.setToolTip("Favorite")
        button.setChecked(entry in self._favorites)

        def sync(checked: bool) -> None:
            button.setIcon(qta_icon("mdi.star" if checked else "mdi.star-outline"))

        sync(button.isChecked())
        button.toggled.connect(sync)
        button.clicked.connect(
            lambda _checked=False, e=entry: self._favorites.toggle(e)
        )
        return button

    def _build_user_row(self, name: str, path: Path) -> QWidget:
        row = QWidget(self._user_box)
        outer = QVBoxLayout(row)
        outer.setContentsMargins(0, 0, 0, 0)
        line = QHBoxLayout()
        star = self._star_button(path, row)
        if star is not None:
            line.addWidget(star)
        name_edit = QLineEdit(name, row)
        name_edit.editingFinished.connect(
            partial(self._on_rename, name_edit, path, name)
        )
        line.addWidget(name_edit, 1)
        path_label = QLabel(str(path), row)
        path_label.setProperty("role", "muted")
        line.addWidget(path_label, 2)
        delete_button = ConfirmButton("Delete", row)
        delete_button.confirmed.connect(partial(self._on_delete, path))
        line.addWidget(delete_button)
        outer.addLayout(line)

        error = QLabel("", row)
        error.setProperty("role", "error")
        error.setWordWrap(True)
        error.setVisible(False)
        outer.addWidget(error)
        self._error_labels[path] = error
        return row

    def _rebuild_stock(self) -> None:
        self._clear_layout(self._stock_layout)
        stock = stock_groups().flat()
        for label in sorted(stock):
            if self._favorites is None:
                self._stock_layout.addWidget(QLabel(label, self._stock_box))
                continue
            row = QWidget(self._stock_box)
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            star = self._star_button(stock[label], row)
            if star is not None:
                line.addWidget(star)
            line.addWidget(QLabel(label, row), 1)
            self._stock_layout.addWidget(row)

    def _on_rename(self, name_edit: QLineEdit, path: Path, current_name: str) -> None:
        new_name = name_edit.text()
        if new_name == current_name:
            return
        try:
            new_path = rename_template(path, new_name, self._directory)
        except (SessionError, ValidationError) as exc:
            name_edit.blockSignals(True)
            name_edit.setText(current_name)
            name_edit.blockSignals(False)
            error = self._error_labels.get(path)
            if error is not None:
                error.setText(str(exc))
                error.setVisible(True)
            self._log(str(exc), False)
            return
        if self._favorites is not None:
            old_key, new_key = template_key(path), template_key(new_path)
            if old_key is not None and new_key is not None:
                self._favorites.rename(("group", old_key), ("group", new_key))
        self._log(f"group renamed to {new_name!r}", True)
        self.changed.emit()
        self._refresh_soon()

    def _on_delete(self, path: Path) -> None:
        try:
            delete_template(path, self._directory)
        except (SessionError, ValidationError) as exc:
            error = self._error_labels.get(path)
            if error is not None:
                error.setText(str(exc))
                error.setVisible(True)
            self._log(str(exc), False)
            return
        if self._favorites is not None:
            key = template_key(path)
            if key is not None:
                self._favorites.remove(("group", key))
        self._log(f"group {path.name!r} deleted", True)
        self.changed.emit()
        self._refresh_soon()

    def _refresh_soon(self) -> None:
        """Queue :meth:`refresh` for the next event-loop turn.

        A success here fires from inside the very widget's own signal
        (the renamed row's ``editingFinished``, or the two-step delete
        button's ``confirmed``) that :meth:`refresh` is about to tear
        down and rebuild -- deleting a widget while it is still on the
        call stack processing its own signal is undefined behavior, so
        the rebuild is deferred one tick past that signal's return.
        """
        QTimer.singleShot(0, self.refresh)


# ---------------------------------------------------------------------------
# Module-level prompts (monkeypatchable -- the ``ask_discard`` pattern,
# ``views/session_ui.py``)
# ---------------------------------------------------------------------------


def notify_restart(parent: QWidget | None, labels: Sequence[str]) -> None:
    """Inform the user that some just-saved Style edits need a restart
    to take effect -- one of the app's three sanctioned modals (SCHEMA
    "GUI surfaces"), shown by :meth:`SettingsDialog.save_changes`.

    A module-level function (not a method) so tests monkeypatch
    ``settings.notify_restart`` and never block on a real
    ``QMessageBox.exec()``.
    """
    box = QMessageBox(parent)
    box.setWindowTitle("Restart Required")
    box.setIcon(QMessageBox.Icon.Information)
    bullets = "\n".join(f"• {label}" for label in labels)
    box.setText(f"These settings take effect after a restart:\n{bullets}")
    box.exec()


def ask_settings_discard(parent: QWidget | None) -> str:
    """Save / Discard / Cancel over pending Settings-window edits --
    another of the app's three sanctioned modals, shown before closing
    the Settings window or quitting the app would otherwise silently
    discard them.  Shaped exactly like ``views/session_ui.py``'s
    :func:`~_pva.views.session_ui.ask_discard`; a module-level function
    for the same reason (tests monkeypatch it).

    Returns
    -------
    str
        ``"save"``, ``"discard"``, or ``"cancel"``.
    """
    box = QMessageBox(parent)
    box.setWindowTitle("Unsaved Settings")
    box.setText("Settings have unsaved changes.")
    box.setIcon(QMessageBox.Icon.Warning)
    save_button = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
    discard_button = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
    box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(save_button)
    box.exec()
    clicked = box.clickedButton()
    if clicked is save_button:
        return "save"
    if clicked is discard_button:
        return "discard"
    return "cancel"


# ---------------------------------------------------------------------------
# The Settings dialog
# ---------------------------------------------------------------------------


class SettingsDialog(QDialog):
    """The non-modal Settings window (File > Settings…, Ctrl+,):
    :func:`settings_pages`' four left-hand nav sections -- **Defaults**
    (one tab per :data:`~_pva.base.settings.NAMESPACE_LABELS` namespace
    plus a Groups tab), **Style**
    (:class:`~_pva.views.style_page.StylePage`, a curated live-editable
    subset of the ``style.py`` tables), **Plotter**
    (:class:`~_pva.views.plotter_page.PlotterPage`, a curated
    live-editable subset of the pyvista theme pyvisual loads), and
    **Shortcuts** (read-only, :class:`~_pva.views.shortcuts_page.
    ShortcutsPage`).  Each page's content sits inside its own
    :meth:`_scrollable` :class:`QScrollArea` (the nav column stays a
    fixed width beside it), so the window opens at
    ``APP["settings_width"]`` / ``["settings_height"]`` but can shrink
    down to ``APP["settings_min_width"]`` / ``["settings_min_height"]``
    with the current page scrolling to reach whatever no longer fits.

    Every Defaults/Style/Plotter field **stages** its edit rather
    than writing it immediately: :meth:`_stage` / the Style and
    Plotter pages' own ``_stage`` validate and buffer the value,
    showing an inline error on rejection.  The bottom row's **Save
    changes** / **Discard changes** pair (enabled only while
    :meth:`has_pending` is true)
    commits or reverts everything at once -- :meth:`save_changes`
    pops :func:`notify_restart` when a saved Style key is
    ``restart=True``.  Restore Defaults acts on the *current* page
    (disabled on Shortcuts) but, like every other field, only stages
    the reset.  Closing the window (:meth:`closeEvent`) or quitting
    the app (``views/session_ui.py``'s ``SessionFiles.
    confirm_settings_close``, via :meth:`confirm_close`) with anything
    pending prompts Save / Discard / Cancel (:func:`ask_settings_discard`)
    -- a "Save" there still shows the restart notice (the app keeps
    running), except at app exit, where ``confirm_settings_close``
    passes ``notify=False``.

    Parameters
    ----------
    settings : Settings, optional
        Defaults to :func:`~_pva.base.settings.get_settings`.
    log : callable, optional
        ``log(message, ok)`` -- routed to the terminal by the caller
        (``views/session_ui.py``'s ``SessionFiles``); defaults to a
        no-op so the dialog is constructible standalone.
    groups_directory : path-like, optional
        Override :func:`~_pva.base.paths.groups_dir` for the Groups
        tab (tests).
    favorites : Favorites, optional
        The favorites store behind the Groups tab's stars; without one
        the tab shows no stars.
    on_style_applied : callable, optional
        Forwarded to :class:`~_pva.views.style_page.StylePage` -- called
        from :meth:`save_changes` after a live (non-``restart``)
        Style-page key applies, so the caller can push the edit into
        the built window (:func:`~_pva.views.style_refresh.refresh_style`).
    on_plotter_applied : callable, optional
        Forwarded to :class:`~_pva.views.plotter_page.PlotterPage` --
        called from :meth:`save_changes` after it applies, so the
        caller can push the edit into every live viewport and
        re-render every Plot (:func:`~_pva.views.style_refresh.
        refresh_plotter_theme`).
    parent : QWidget, optional

    Signals
    -------
    settingApplied(str, object)
        A Defaults-page field applied successfully (:meth:`save_changes`)
        -- ``(key, value)``.
    templatesChanged()
        A Groups-tab rename or delete succeeded (immediate filesystem
        semantics -- the Groups tab never counts as pending).

    ``Qt.WindowType.Window`` + ``WA_DeleteOnClose``, non-modal (SCHEMA
    "GUI surfaces": no blocking dialogs except the app's three
    sanctioned modals, one of which -- :func:`ask_settings_discard` --
    this window's own close can show) -- ``SessionFiles.
    open_settings`` keeps the single live instance and clears its
    reference on ``destroyed`` (fires regardless of how the window
    closed, unlike ``finished``).
    """

    settingApplied = Signal(str, object)
    templatesChanged = Signal()

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        log: Callable[[str, bool], None] | None = None,
        groups_directory: PathLike | None = None,
        favorites: Favorites | None = None,
        on_style_applied: Callable[[], None] | None = None,
        on_plotter_applied: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._favorites = favorites
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Settings")
        self.setModal(False)
        self.resize(int(APP["settings_width"]), int(APP["settings_height"]))
        self.setMinimumSize(
            int(APP["settings_min_width"]), int(APP["settings_min_height"])
        )
        self._settings = settings if settings is not None else get_settings()
        self._log_fn = log if log is not None else (lambda message, ok: None)
        self._editors: dict[str, tuple[QWidget, Callable[[Any], None]]] = {}
        self._error_labels: dict[str, QLabel] = {}
        self._pending: dict[str, Any] = {}

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)

        body = QHBoxLayout()
        self._nav = QListWidget(self)
        self._nav.setProperty("role", "settings_nav")
        self._nav.setFixedWidth(int(METRICS["settings_nav_width"]))
        row_h = int(METRICS["settings_nav_row_h"])
        for label in settings_pages():
            self._nav.addItem(label)
            # An explicit row height: QSS ::item padding paints a taller box
            # than the row the delegate reserves, so rows would overlap.
            self._nav.item(self._nav.count() - 1).setSizeHint(QSize(0, row_h))
        body.addWidget(self._nav)

        self._pages = QStackedWidget(self)
        body.addWidget(self._pages, 1)
        layout.addLayout(body, 1)

        self._pages.addWidget(
            self._scrollable(self._build_defaults_page(SETTING_SPECS, groups_directory))
        )

        # Local imports: style_page.py / plotter_page.py / shortcuts_page.py
        # import views/settings.py back (make_setting_editor) -- deferred
        # here so the module-level import graph stays acyclic.
        from .plotter_page import PlotterPage
        from .shortcuts_page import ShortcutsPage
        from .style_page import StylePage

        self._style_page = StylePage(
            on_style_applied=on_style_applied, log=self._log_fn, parent=self
        )
        self._pages.addWidget(self._scrollable(self._style_page))
        self._plotter_page = PlotterPage(
            on_theme_applied=on_plotter_applied, log=self._log_fn, parent=self
        )
        self._pages.addWidget(self._scrollable(self._plotter_page))
        self._shortcuts_page = ShortcutsPage(self)
        self._pages.addWidget(self._scrollable(self._shortcuts_page))

        self._nav.currentRowChanged.connect(self._on_nav_changed)
        self._style_page.pendingChanged.connect(lambda _pending: self._update_buttons())
        self._plotter_page.pendingChanged.connect(
            lambda _pending: self._update_buttons()
        )

        buttons = QHBoxLayout()
        self._restore_button = QPushButton("Restore Defaults", self)
        self._restore_button.clicked.connect(self._on_restore_defaults)
        buttons.addWidget(self._restore_button)
        buttons.addStretch(1)
        self._discard_button = QPushButton("Discard changes", self)
        self._discard_button.clicked.connect(self.discard_changes)
        buttons.addWidget(self._discard_button)
        self._save_button = QPushButton("Save changes", self)
        self._save_button.clicked.connect(self.save_changes)
        buttons.addWidget(self._save_button)
        close_button = QPushButton("Close", self)
        close_button.clicked.connect(self.close)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)
        disable_auto_default(self)

        self._nav.setCurrentRow(0)
        self._update_buttons()

    def _scrollable(self, widget: QWidget) -> QScrollArea:
        """Wrap ``widget`` in a frameless, vertically scrolling
        :class:`QScrollArea` (the same ``setWidgetResizable(True)``
        construction as ``views/panes.py``'s ``ParameterPane`` and
        ``views/canvas_tab.py``'s Canvas tab) so a page's content can
        run taller than the window without dictating the window's
        minimum size -- the dialog itself only needs to be as small as
        ``APP["settings_min_width"]`` / ``["settings_min_height"]``.
        A horizontal scrollbar appears only when a page's minimum
        width exceeds the viewport (a resizable widget is never made
        narrower than its own minimum)."""
        area = QScrollArea(self)
        area.setWidgetResizable(True)
        area.setWidget(widget)
        return area

    def _build_defaults_page(
        self,
        specs: Mapping[str, SettingSpec],
        groups_directory: PathLike | None,
    ) -> QWidget:
        page = QWidget(self)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        self._tabs = QTabWidget(page)
        page_layout.addWidget(self._tabs)

        for _namespace, label, namespace_specs in settings_tabs(specs):
            self._tabs.addTab(self._build_namespace_tab(namespace_specs), label)

        self._groups_tab = _GroupsTab(
            groups_directory,
            log=self._log_fn,
            favorites=self._favorites,
            parent=self,
        )
        self._groups_tab.changed.connect(self.templatesChanged.emit)
        self._tabs.addTab(self._groups_tab, "Groups")
        return page

    def _on_nav_changed(self, row: int) -> None:
        self._pages.setCurrentIndex(row)
        self._update_buttons()

    def showEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._groups_tab.refresh()

    def _build_namespace_tab(self, specs: tuple[SettingSpec, ...]) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        apply_pane_margins(form)
        apply_form_spacing(form)
        for spec in specs:
            form.addRow(field_label(spec), self._build_row(spec))
        return page

    def _build_row(self, spec: SettingSpec) -> QWidget:
        container = QWidget(self)
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        widget, setter = make_setting_editor(
            spec, self._settings.get(spec.key), partial(self._stage, spec.key)
        )
        self._editors[spec.key] = (widget, setter)
        box.addWidget(widget)

        error = QLabel("", container)
        error.setProperty("role", "error")
        error.setWordWrap(True)
        error.setVisible(False)
        self._error_labels[spec.key] = error
        box.addWidget(error)
        return container

    def _show_error(self, key: str, message: str | None) -> None:
        label = self._error_labels.get(key)
        if label is None:
            return
        label.setText(message or "")
        label.setVisible(message is not None)

    # -- Defaults-page pending model -----------------------------------------

    def _stage(self, key: str, value: Any) -> None:
        """Validate ``value`` for ``key`` (:func:`validate_setting`)
        and stage it (or show an inline error and re-sync the editor)
        -- never writes."""
        old = self._pending.get(key, self._settings.get(key))
        ok, message = validate_setting(self._settings, key, value)
        if not ok:
            self._editors[key][1](old)
            self._show_error(key, message)
            self._log_fn(message, False)
            return
        self._show_error(key, None)
        if value == self._settings.get(key):
            self._pending.pop(key, None)
        else:
            self._pending[key] = value
        self._update_buttons()

    def _apply_defaults_pending(self) -> None:
        """The Defaults half of :meth:`save_changes`: write every
        staged key, persist once, emit :attr:`settingApplied` per key,
        log, and clear pending."""
        if not self._pending:
            return
        for key, value in self._pending.items():
            self._settings.set(key, value)
            self.settingApplied.emit(key, value)
        self._settings.save()
        self._log_fn(f"settings saved: {len(self._pending)} change(s)", True)
        self._pending.clear()

    def _discard_defaults_pending(self) -> None:
        for key in list(self._pending):
            editor = self._editors.get(key)
            if editor is not None:
                editor[1](self._settings.get(key))
            self._show_error(key, None)
        self._pending.clear()

    # -- Save / Discard / Restore Defaults -----------------------------------

    def has_pending(self) -> bool:
        """Whether any page (Defaults, Style, or Plotter) has a
        staged, unsaved edit -- the Groups tab's own immediate
        filesystem edits never count."""
        return (
            bool(self._pending)
            or self._style_page.has_pending()
            or self._plotter_page.has_pending()
        )

    def save_changes(self, *, notify: bool = True) -> None:
        """Apply every pending edit, Defaults page then Style page
        then Plotter page.

        Parameters
        ----------
        notify : bool, optional
            Pop :func:`notify_restart` when the Style page reports any
            applied ``restart=True`` key (default) -- the app keeps
            running whether this came from the Save changes button or
            a close-with-pending-edits prompt, so the reminder is still
            useful.  ``False`` only from the app-exit path
            (``views/session_ui.py``'s ``SessionFiles.
            confirm_settings_close``, via :meth:`confirm_close`) --
            quitting is not the moment for a "needs a restart"
            reminder.
        """
        self._apply_defaults_pending()
        _applied, restart_specs = self._style_page.apply_pending()
        self._plotter_page.apply_pending()
        if notify and restart_specs:
            notify_restart(self, [spec.label for spec in restart_specs])
        self._update_buttons()

    def discard_changes(self) -> None:
        """Revert every pending edit on every page, re-syncing every
        editor; writes nothing."""
        self._discard_defaults_pending()
        self._style_page.discard_pending()
        self._plotter_page.discard_pending()
        self._update_buttons()

    def confirm_close(self, *, notify: bool = True) -> bool:
        """Whether it is safe to close this window (or quit the app)
        right now.

        ``True`` with nothing pending; otherwise prompts
        (:func:`ask_settings_discard`) and applies the choice --
        ``"cancel"`` returns ``False``; ``"discard"`` reverts;
        ``"save"`` applies (:meth:`save_changes` with this ``notify``)
        -- both return ``True``.  The single decision
        :meth:`closeEvent` and the app exit path (``views/session_ui.
        py``'s ``SessionFiles.confirm_settings_close``) share, so the
        two can never diverge in *how* pending edits are resolved.

        Parameters
        ----------
        notify : bool, optional
            Forwarded to :meth:`save_changes` on the "save" choice
            (default ``True``: the app keeps running, so the restart
            notice is still useful) -- ``SessionFiles.
            confirm_settings_close`` passes ``False`` at app exit,
            where a "needs a restart" reminder is pointless.
        """
        if not self.has_pending():
            return True
        choice = ask_settings_discard(self)
        if choice == "cancel":
            return False
        if choice == "discard":
            self.discard_changes()
        else:  # "save"
            self.save_changes(notify=notify)
        return True

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        """Pending-edits guard (:meth:`confirm_close`, default
        ``notify=True`` -- the window closing does not mean the app is
        quitting) before the window actually closes."""
        if not self.confirm_close():
            event.ignore()
            return
        super().closeEvent(event)

    def _update_buttons(self) -> None:
        pending = self.has_pending()
        self._save_button.setEnabled(pending)
        self._discard_button.setEnabled(pending)
        self._restore_button.setEnabled(self._nav.currentRow() != _SHORTCUTS_ROW)

    def _on_restore_defaults(self) -> None:
        """Restore Defaults acts on the *current* nav page -- Defaults
        stages every key back to its shipped default (below); Style
        delegates to :meth:`~_pva.views.style_page.StylePage.
        restore_defaults` and Plotter to :meth:`~_pva.views.
        plotter_page.PlotterPage.restore_defaults` (both themselves
        staging); Shortcuts has no button to press (disabled,
        :meth:`_update_buttons`) but a no-op here is harmless either
        way.  Nothing is written until Save.

        Diffs against the **effective** value (``_pending.get(key,
        settings.get(key))``), not the live value alone -- otherwise an
        already-staged non-default edit would survive Restore Defaults
        unnoticed (:func:`settings_default_diff` stays the live-only
        diff other callers use)."""
        row = self._nav.currentRow()
        if row == _STYLE_ROW:
            self._style_page.restore_defaults()
            return
        if row == _PLOTTER_ROW:
            self._plotter_page.restore_defaults()
            return
        if row == _SHORTCUTS_ROW:
            return
        for key, default in Settings.DEFAULTS.items():
            effective = self._pending.get(key, self._settings.get(key))
            if effective != default:
                editor = self._editors.get(key)
                if editor is not None:
                    editor[1](default)
                self._stage(key, default)
