"""Per-``ParamKind`` editor builders for :class:`~_pva.views.panes.
ParameterPane`, factored out of ``panes.py``'s 250-line
``_make_editor`` if-chain.

Each builder is a plain function ``(row, model, *, on_error,
on_action) -> (widget, updater)``: it constructs the kind-appropriate
editor widget, wires its edit signal to commit through ``model``
(surfacing a ``ValidationError`` via ``on_error`` -- SCHEMA, "a base
``ValidationError`` surfaces as an inline red hint, never a dialog"),
and returns an ``updater(row)`` callable the pane replays after any
successful edit or domain refresh.  ``on_action`` is BUTTON's only
concern (the Exporter's ``export`` trigger); every other kind accepts
and ignores it, keeping the dispatch call in ``panes.py`` uniform.

:data:`EDITOR_BUILDERS` is the ``ParamKind.name`` -> builder dispatch
table ``ParameterPane._add_row`` looks up instead of an if-chain; INT
and FLOAT both delegate to :func:`_make_spin_editor` (``integer=``),
RANGE and INTRANGE to :func:`_make_range_editor` (ditto) -- the two
pairs were near-identical code before this split.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from collections.abc import Callable, Mapping, Sequence
from functools import cache, partial
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from cmap import Colormap
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QColorDialog,
    QComboBox,
    QCompleter,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QSearchableComboBox, QSearchableListWidget, QToggleSwitch
from superqt.cmap import QColormapComboBox, QColormapLineEdit
from superqt.cmap._cmap_combo import CMAP_ROLE
from superqt.cmap._cmap_utils import pick_font_color

from ..base import custom_colormaps
from ..base.colormaps import colormap_names, compose_cmap
from ..base.errors import ValidationError
from ..base.opacity_functions import library
from ..base.frames import (
    FRAME_LABELS,
    FRAME_ORDER,
    effective_display_units,
    frame_component_labels,
    frame_unit_family,
    from_frame,
    to_frame,
)
from ..base.units import (
    from_display,
    from_display_seq,
    preferred_unit,
    to_display,
    to_display_seq,
)
from ..models.params import ParameterSetModel, ParamRow
from .colormap_dialog import open_colormap_editor
from .datetime_edit import OptionalDateTimeEdit
from .dial import DIAL_COMMIT_INTERVAL_MS, DialKnob, parse_dial_hint
from .opacity_dialog import open_opacity_editor
from .pattern_dialog import open_pattern_editor
from .quantities_editor import make_quantities_editor
from .spinboxes import OptionalDoubleSpinBox, OptionalSpinBox
from .style import (
    APP,
    CANVAS_COLORS,
    CHROME,
    METRICS,
    color_swatch_icon,
    compact_combo,
    icon_glyph,
    list_fit_height,
    list_min_height,
)

__all__ = [
    "EDITOR_BUILDERS",
    "make_editor",
    "format_number",
    "HasBounds",
    "apply_spin_bounds",
    "display_row",
    "frame_row",
    "fill_multichoice",
    "fill_colormap_combo",
    "new_colormap_combo",
    "ColormapField",
    "make_switch_editor",
    "make_spin_editor",
    "make_range_editor",
    "make_vector_editor",
    "make_datetime_editor",
]

#: The illustrative sequence number the PATTERN editor's "Edit…"
#: dialog previews against -- the pane has
#: no live "current sequence" to reach for, and the preview is
#: representative, not authoritative.
_PATTERN_PREVIEW_SEQ = 1

#: The RANGE/VECTOR editors' inline hint when some (not all)
#: components are blank and no derived default exists to fill the
#: rest -- cleared by the next successful commit (``_commit``'s
#: ``on_error(None)`` on success).
_INCOMPLETE_HINT = "Enter every field, or clear all for auto"

#: An editor's on-error hook: the inline red hint text, or ``None`` to
#: clear it (never a dialog -- SCHEMA, Parameter dictionaries).
OnError = Callable[[str | None], None]
#: A BUTTON row's press hook (the Exporter's ``export`` trigger); every
#: other kind ignores it.
OnAction = Callable[[], None]
EditorBuilder = Callable[..., tuple[QWidget, Callable[[ParamRow], None]]]

#: Numeric editor bound magnitudes (SCHEMA leaves these as plain editor
#: constants, not stylesheet table entries -- a blank ``minimum`` /
#: ``maximum`` still needs *some* finite spin-box range).
_INT_LIMIT = 2**31 - 1
_FLOAT_LIMIT = 1e12


def format_number(value: int | float) -> str:
    """A placeholder-friendly rendering of a derived numeric default:
    ``str(value)`` for an int, else a trimmed float using
    ``METRICS["float_decimals"]`` significant digits -- the optional
    spin boxes' gray placeholder text and the NUMCHOICE editor's
    initial text for a numeric value."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{float(value):.{int(METRICS['float_decimals'])}g}"


@runtime_checkable
class HasBounds(Protocol):
    """Anything carrying ``minimum``/``maximum``/``step`` attributes.

    :func:`apply_spin_bounds`'s parameter type: both
    :class:`~_pva.models.params.ParamRow` (this module's spin editors)
    and :class:`~_pva.base.settings.SettingSpec` (the Settings window's
    numeric editors, ``views/settings.py``'s ``make_setting_editor``)
    satisfy it structurally, with neither importing the other.
    """

    minimum: int | float | None
    maximum: int | float | None
    step: int | float | None


def apply_spin_bounds(spin: QAbstractSpinBox, row: HasBounds, *, integer: bool) -> None:
    """Re-apply ``row``'s minimum/maximum/step to ``spin`` -- shared by
    every spin editor's initial build and its later refresh (updater),
    so a domain refresh's new bounds always reach the widget."""
    if integer:
        spin.setRange(
            int(row.minimum) if row.minimum is not None else -_INT_LIMIT,
            int(row.maximum) if row.maximum is not None else _INT_LIMIT,
        )
        if row.step is not None:
            spin.setSingleStep(int(row.step))
    else:
        spin.setDecimals(int(METRICS["float_decimals"]))
        spin.setRange(
            float(row.minimum) if row.minimum is not None else -_FLOAT_LIMIT,
            float(row.maximum) if row.maximum is not None else _FLOAT_LIMIT,
        )
        if row.step is not None:
            spin.setSingleStep(float(row.step))


def fill_multichoice(
    listw: QListWidget, choices: Sequence[Any], picked: set[Any]
) -> None:
    """Populate ``listw`` with one checkable item per ``choices`` entry,
    checked per ``picked`` -- the initial build and the refresh
    (``update_multi``) duplicated this verbatim before B9."""
    listw.clear()
    for choice in choices:
        item = QListWidgetItem(str(choice), listw)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setData(Qt.ItemDataRole.UserRole, choice)
        item.setCheckState(
            Qt.CheckState.Checked if choice in picked else Qt.CheckState.Unchecked
        )


@contextlib.contextmanager
def _quiet_cmap_ambiguity_warnings():
    """Suppress ``cmap``'s own ``logging.getLogger("cmap")`` warnings
    about an alias name that resolves ambiguously across its catalogs
    (e.g. ``"copper"`` -> ``matlab:copper``, "but is also available as
    'cmasher:copper'") -- display-only ambiguity: the render path
    always forwards **our own** matplotlib name (``compose_cmap``),
    never cmap's resolved catalog entry, so which catalog wins inside
    cmap is irrelevant here."""
    cmap_logger = logging.getLogger("cmap")
    previous = cmap_logger.level
    cmap_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        cmap_logger.setLevel(previous)


@cache
def _resolved_colormap(name: str) -> Colormap:
    """One base colormap name's :class:`cmap.Colormap`, resolved and
    cached (``functools.cache``) -- the parameter pane rebuilds often,
    and this is the expensive half of :func:`fill_colormap_combo`'s
    per-name work, not the combo repopulation itself.

    ``cmap``'s own catalog resolves most matplotlib names directly
    (under a namespaced entry, e.g. ``"viridis"`` -> ``bids:viridis``);
    a name it does not carry (a SunPy instrument map, or a matplotlib
    colormap ``cmap`` simply lacks, e.g. ``"okabe_ito"``) falls back to
    a :class:`~cmap.Colormap` built from matplotlib's own registered
    map, sampled at 256 points and named ``name`` explicitly -- so its
    round-tripped display name always matches our base name even when
    the resolved catalog entry's own ``.name`` does not (see
    :func:`fill_colormap_combo`).
    """
    try:
        with _quiet_cmap_ambiguity_warnings():
            return Colormap(name)
    except ValueError:
        pass
    import matplotlib

    mpl_cmap = matplotlib.colormaps[name]
    samples = mpl_cmap(np.linspace(0.0, 1.0, 256))
    return Colormap(samples, name=name)


def resolved_colormap(name: str) -> Colormap:
    """The :class:`cmap.Colormap` for ``name``: a stock name through the
    cached :func:`_resolved_colormap`, a custom ``@name`` (or its
    ``@name_r`` twin) built fresh from the library or session overlay on
    every call so an edited map never shows a stale swatch.

    Raises
    ------
    KeyError
        If ``name`` is a custom name that resolves nowhere.
    """
    if not custom_colormaps.is_custom(name):
        return _resolved_colormap(name)
    base = custom_colormaps.custom_name(name)
    cmap = custom_colormaps.resolve(base)
    flip = False
    if cmap is None and base.endswith("_r"):
        cmap = custom_colormaps.resolve(base[:-2])
        flip = True
    if cmap is None:
        raise KeyError(name)
    samples = cmap.sample(custom_colormaps.SAMPLES)
    return Colormap(samples[::-1] if flip else samples, name=name)


def fill_colormap_combo(
    combo: QColormapComboBox, names: Sequence[str], current: str | None
) -> None:
    """Populate ``combo`` with one gradient-swatch entry per ``names``
    (:func:`~_pva.base.colormaps.colormap_names`'s flat, catalog-ordered
    list) -- the colormap picker's editor (Plot's ``cmap`` COLORMAP
    parameter, the Settings window's ``render.colormap`` key).

    Each entry's ``Qt.ItemDataRole.UserRole`` is set to its own base
    ``names`` entry explicitly, after :meth:`~superqt.cmap.
    QColormapComboBox.addColormap` adds it -- ``cmap``'s own resolved
    ``Colormap.name`` can be namespaced (``"bids:viridis"``), so a
    commit must read **our** base name back, never the combo's default
    ``Qt.UserRole`` item data (which ``addColormap`` never sets).  Sets
    the current index by that same base name; an unknown/``None``
    ``current`` maps to index ``-1``, clearing the line edit like a
    blank CHOICE.
    """
    combo.clear()
    for name in names:
        combo.addColormap(resolved_colormap(name))
        combo.setItemData(combo.count() - 1, name, Qt.ItemDataRole.UserRole)
    index = (
        combo.findData(current, Qt.ItemDataRole.UserRole) if current is not None else -1
    )
    combo.setCurrentIndex(index)
    if index < 0:
        combo.lineEdit().clear()


class ColormapField(QColormapLineEdit):
    """A full-width-swatch :class:`~superqt.cmap.QColormapLineEdit` that
    still shows the colormap's name.

    ``QColormapLineEdit.paintEvent`` calls the base ``QLineEdit`` text
    paint *first*, then draws the gradient swatch over it -- at
    ``fractionalColormapWidth() == 1.0`` (superqt 0.8.2, verified
    offscreen with and without our chrome) the swatch simply covers the
    whole field, so the name never actually shows. This subclass
    repaints the name on top of the swatch afterward, centered, in
    :func:`~superqt.cmap._cmap_utils.pick_font_color` (alpha 230 --
    the same helper and alpha ``QColormapItemDelegate`` uses for its
    own selected dropdown row's label), over ``_cmap_rect()`` -- the
    same (private, but stable) rect the base class's own swatch paints
    into, so the label lands exactly where the dropdown convention puts
    it.  When there is no current colormap, the base class's own
    missing-icon path already covers it -- nothing extra to draw.

    Built with ``allow_invalid=True``: superqt's ``allow_invalid=False``
    hooks ``editingFinished`` to a validator that treats an empty field
    as invalid and writes the completer's first entry (or the last valid
    map) into it, which Qt then matches to an item -- so a blank combo
    (index -1, the Based-on picker after a flip or at dialog open) would
    silently select a colormap the moment its popup took focus.  Blank
    is a legitimate state here, and every combo built on this field
    commits through ``currentIndexChanged``, never typed text.

    ``mouseReleaseEvent`` mirrors superqt's own private
    ``_PopupColormapLineEdit`` (``superqt.cmap._cmap_combo``):
    :meth:`~superqt.cmap.QColormapComboBox.setLineEdit`
    (:func:`new_colormap_combo`, below) swaps out that private instance
    wholesale, so its click-to-open-popup behavior must be replicated
    here or a combo built on this field would only open via its drop-
    down arrow.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, allow_invalid=True, fractional_colormap_width=1.0)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt API)
        super().paintEvent(event)
        cmap = self.colormap()
        if cmap is None:
            return
        painter = QPainter(self)
        try:
            painter.setFont(self.font())
            painter.setPen(pick_font_color(cmap, alpha=230))
            painter.drawText(self._cmap_rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        finally:
            painter.end()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt API)
        if not self.hasSelectedText():
            parent = self.parent()
            if parent is not None and hasattr(parent, "showPopup"):
                parent.showPopup()


def new_colormap_combo() -> QColormapComboBox:
    """Construct a :class:`~superqt.cmap.QColormapComboBox` in its one
    shared, compact, full-width-swatch form -- used by both the
    COLORMAP parameter editor (:func:`_make_colormap_editor`, below)
    and the Settings window's ``render.colormap`` editor
    (``views/settings.py``'s ``_make_colormap_setting_editor``), so the
    two can never drift:
    filterable (type-to-filter), :func:`compact_combo`'s minimum-width
    treatment, and the closed field's swatch stretched across the
    whole line edit -- via :class:`ColormapField`, whose
    ``fractionalColormapWidth()`` is already ``1.0`` at construction --
    instead of superqt's default ~35 %-wide swatch, so the closed field
    reads like one of the dropdown's own full-width gradient rows,
    label included.

    :meth:`~superqt.cmap.QColormapComboBox.setLineEdit` replaces
    superqt's own private popup-opening line edit wholesale, so
    :meth:`QColormapComboBox.setFilterable` is re-run against the
    replacement to re-attach its completer and read-only state (its own
    ``__init__`` only ever wired those onto the line edit instance it
    built itself). Superqt's private ``_on_editing_finished`` (typing a
    *new* colormap name in and pressing Enter/losing focus) is
    deliberately never reconnected to the replacement -- every editor
    built from this combo commits through ``currentIndexChanged`` /
    ``Qt.UserRole`` (:func:`fill_colormap_combo`), never through typed
    free text, so that path serves nothing here.
    """
    combo = QColormapComboBox(filterable=True)
    combo.setLineEdit(ColormapField(combo))
    combo.setFilterable(True)
    compact_combo(combo)
    return combo


def _commit(model: ParameterSetModel, on_error: OnError, name: str, value: Any) -> None:
    """Delegate an edit to its owning model; surface ``ValidationError``
    via ``on_error`` (no dialogs; base leaves the current value
    untouched)."""
    try:
        model.set_value(name, value)
    except ValidationError as exc:
        on_error(str(exc))
    else:
        on_error(None)


# ---------------------------------------------------------------------------
# Per-kind builders
# ---------------------------------------------------------------------------


def _placeholder_for(value: Any, derived: Any) -> str | None:
    """The gray placeholder text for one blank-with-derived scalar, or
    ``None`` when there is nothing to show (not blank, or no derived
    default)."""
    if value is None and derived is not None:
        return format_number(derived)
    return None


def _identity(value: Any) -> Any:
    """The no-op ``back`` a row with nothing to convert uses (INT/
    INTRANGE, and :func:`display_row`'s own untouched-row branch)."""
    return value


def display_row(row: ParamRow) -> tuple[ParamRow, Callable[[Any], Any]]:
    """A fixed-unit numeric row converted to the preferred display unit
    (SCHEMA § Global settings, ``units.angle``/``units.length``):
    ``value``/``derived``/``minimum``/``maximum``/``step`` (FLOAT/RANGE,
    a fixed ``unit`` with no ``unit_choices``) or the per-component
    ``value``/``derived`` (VECTOR, by ``component_units``) converted to
    display units, with ``unit``/``component_units`` rewritten to the
    preferred spellings -- plus a ``back(value)`` callable converting a
    committed value from display back to the stored unit.

    A row carrying its own ``unit_choices`` combo is returned
    unchanged (identity ``back``) -- the parameter's own current unit
    governs those, not this setting.  INT/INTRANGE and every other kind
    pass through unchanged too."""
    if (
        row.kind in ("FLOAT", "RANGE")
        and row.unit is not None
        and row.unit_choices is None
    ):
        stored = row.unit
        if row.kind == "FLOAT":
            new_row = dataclasses.replace(
                row,
                value=to_display(row.value, stored),
                derived=to_display(row.derived, stored),
                default=to_display(row.default, stored),
                minimum=to_display(row.minimum, stored),
                maximum=to_display(row.maximum, stored),
                step=to_display(row.step, stored),
                unit=preferred_unit(stored),
            )
            return new_row, lambda v: from_display(v, stored)
        new_row = dataclasses.replace(
            row,
            value=to_display_seq(row.value, (stored, stored)),
            derived=to_display_seq(row.derived, (stored, stored)),
            minimum=to_display(row.minimum, stored),
            maximum=to_display(row.maximum, stored),
            step=to_display(row.step, stored),
            unit=preferred_unit(stored),
        )
        return new_row, lambda v: from_display_seq(v, (stored, stored))
    if row.kind == "VECTOR" and row.component_units is not None:
        # minimum/maximum/step stay in stored units, unconverted: a
        # VECTOR's bound is one scalar shared by every component
        # (apply_spin_bounds), and components can carry mixed units
        # (e.g. R_sun, rad, rad) with no single preferred unit to
        # convert it into -- moot today since no VECTOR parameter in
        # the registry declares bounds.
        stored_units = row.component_units
        new_row = dataclasses.replace(
            row,
            value=to_display_seq(row.value, stored_units),
            derived=to_display_seq(row.derived, stored_units),
            component_units=tuple(preferred_unit(u) for u in stored_units),
        )
        return new_row, lambda v: from_display_seq(v, stored_units)
    return row, _identity


def frame_row(row: ParamRow) -> tuple[ParamRow, Callable[[Any], Any]]:
    """A row converted for display: a framed VECTOR's stored native
    ``(r, θ, φ)`` shown in its frame and per-component units
    (:mod:`~_pva.base.frames`) with the frame's component labels and
    units, plus ``back(value)`` converting a committed display triple
    to the stored point; every other row goes through
    :func:`display_row`.  Bounds are untouched (a VECTOR's bound is one
    scalar shared by mixed-unit components)."""
    if not row.framed:
        return display_row(row)
    frame, units = row.frame, effective_display_units(row.frame, row.display_units)
    new_row = dataclasses.replace(
        row,
        value=to_frame(row.value, frame, units),
        derived=to_frame(row.derived, frame, units),
        component_labels=frame_component_labels(frame),
        component_units=units,
    )
    return new_row, lambda v: from_frame(v, frame, units)


def make_spin_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    integer: bool,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The INT (``integer=True``) / FLOAT (``integer=False``) editor:
    an optional spin box (``spinboxes.py``) that shows empty for a
    blank value -- the derived default (if any) as gray placeholder
    text, never a misleading 0 -- and commits ``None`` back when
    cleared.  FLOAT additionally converts through :func:`display_row`
    at the preferred-unit boundary (SCHEMA § Global settings)."""
    name = row.name
    commit = partial(_commit, model, on_error)
    back: Callable[[Any], Any] = _identity
    if not integer:
        row, back = display_row(row)
    spin = OptionalSpinBox() if integer else OptionalDoubleSpinBox()
    apply_spin_bounds(spin, row, integer=integer)
    spin.set_optional_value(row.value)
    spin.set_step_origin(row.derived)
    spin.set_placeholder(_placeholder_for(row.value, row.derived))
    spin.edited.connect(
        lambda v: commit(name, int(v) if integer and v is not None else back(v))
    )

    def update(r: ParamRow, w=spin) -> None:
        if not integer:
            r = display_row(r)[0]
        w.blockSignals(True)
        apply_spin_bounds(w, r, integer=integer)
        w.set_optional_value(r.value)
        w.set_step_origin(r.derived)
        w.set_placeholder(_placeholder_for(r.value, r.derived))
        w.blockSignals(False)
        w.setEnabled(r.enabled)

    is_dial, log = parse_dial_hint(row.editor)
    if is_dial and row.minimum is not None and row.maximum is not None:
        return _wrap_with_dial(
            spin,
            update,
            row,
            integer=integer,
            log=log,
            commit=lambda v: commit(name, int(v) if integer and v is not None else back(v)),
        )
    return spin, update


def _sync_dial(dial: DialKnob, spin: Any, row: ParamRow) -> None:
    """Bring ``dial`` in line with ``spin`` and the (display-unit)
    ``row``: range, step, reset target (derived default, else the
    declared default), blank state, and value."""
    dial.blockSignals(True)
    dial.setRange(float(row.minimum), float(row.maximum))
    dial.setUnitStep(None if row.step is None else float(row.step))
    reset = row.derived if row.derived is not None else row.default
    dial.setDefault(None if reset is None else float(reset))
    value = spin.optional_value()
    if value is None:
        dial.setValue(float(row.derived) if row.derived is not None else dial.minimum())
        dial.setBlank(True)
    else:
        dial.setValue(float(value))
    dial.setEnabled(row.enabled)
    dial.blockSignals(False)


def _wrap_with_dial(
    spin: QWidget,
    spin_update: Callable[[ParamRow], None],
    row: ParamRow,
    *,
    integer: bool,
    log: bool,
    commit: Callable[[Any], None],
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The ``[DialKnob][spin]`` composite a bounded INT/FLOAT row with
    ``editor="dial"`` shows.  The spin box stays the value authority;
    the knob follows it, updates it live while dragging, and commits
    through the same ``commit`` -- throttled while dragging, finally
    when the gesture ends."""
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(int(METRICS["form_row_spacing"]))
    dial = DialKnob(integer=integer, log=log)
    layout.addWidget(dial)
    layout.addWidget(spin, 1)
    _sync_dial(dial, spin, row)

    # A drag commits live, at most once per interval; the release makes
    # the final commit.
    timer = QTimer(container)
    timer.setSingleShot(True)
    timer.setInterval(DIAL_COMMIT_INTERVAL_MS)

    def on_drag(v: float) -> None:
        spin.set_optional_value(int(round(v)) if integer else v)
        if not timer.isActive():
            timer.start()

    def on_finished() -> None:
        timer.stop()
        commit(spin.optional_value())

    def on_cleared() -> None:
        timer.stop()
        spin.set_optional_value(None)
        commit(None)

    def flush_pending_commit() -> None:
        if timer.isActive():
            timer.stop()
            commit(spin.optional_value())

    timer.timeout.connect(lambda: commit(spin.optional_value()))
    container.flush_pending_commit = flush_pending_commit  # type: ignore[attr-defined]

    def on_spin_edited(_v: Any) -> None:
        _sync_dial(dial, spin, shown_row[0])

    shown_row = [row]
    dial.valueChanged.connect(on_drag)
    dial.editingFinished.connect(on_finished)
    dial.cleared.connect(on_cleared)
    spin.edited.connect(on_spin_edited)

    def update(r: ParamRow) -> None:
        if dial.dragging:
            # The model echo of an earlier live commit must not fight the
            # gesture: refresh the knob's frame, leave its value and the
            # spin where the drag put them.
            shown = r if integer else display_row(r)[0]
            dial.setRange(float(shown.minimum), float(shown.maximum))
            dial.setUnitStep(None if shown.step is None else float(shown.step))
            container.setEnabled(r.enabled)
            return
        spin_update(r)
        shown_row[0] = r if integer else display_row(r)[0]
        _sync_dial(dial, spin, shown_row[0])
        container.setEnabled(r.enabled)

    return container, update


def make_range_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    integer: bool,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The RANGE (``integer=False``) / INTRANGE (``integer=True``)
    lo/hi editor plus its width-lock and symmetric-about-zero toggles
    (SCHEMA, width lock; symmetric ranges).

    Both endpoints blank commits ``None``.  Locked with ``lo`` set and
    ``hi`` blank commits ``(lo, lo)`` -- base's lock coercion restores
    the width from ``lo`` (mirroring the pre-optional-spin "stale hi"
    path); the symmetric toggle fills ``hi`` the same way (base's
    symmetric coercion then mirrors ``lo``).  Otherwise, exactly one
    endpoint blank fills it from the matching
    :attr:`~_pva.models.params.ParamRow.derived` endpoint when one
    exists; with none, nothing commits and :data:`_INCOMPLETE_HINT`
    shows instead (cleared by the next successful commit).
    """
    name = row.name
    commit = partial(_commit, model, on_error)
    back: Callable[[Any], Any] = _identity
    if not integer:
        row, back = display_row(row)
    spin_cls = OptionalSpinBox if integer else OptionalDoubleSpinBox

    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    lo = spin_cls(container)
    hi = spin_cls(container)
    apply_spin_bounds(lo, row, integer=integer)
    apply_spin_bounds(hi, row, integer=integer)
    box.addWidget(lo)
    box.addWidget(QLabel("–", container))
    box.addWidget(hi)

    lock_button = QToolButton(container)
    lock_button.setCheckable(True)
    lock_button.setChecked(row.lock)
    lock_button.setText(icon_glyph("lock"))
    lock_button.setProperty("role", "glyph")
    lock_button.setToolTip("Lock width (high follows low)")
    box.addWidget(lock_button)

    sym_button = QToolButton(container)
    sym_button.setCheckable(True)
    sym_button.setChecked(row.symmetric)
    sym_button.setText(icon_glyph("symmetric"))
    sym_button.setProperty("role", "glyph")
    sym_button.setToolTip("Symmetric about zero (high = |low|, low = −|low|)")
    sym_button.setVisible(not (row.minimum is not None and row.minimum >= 0))
    box.addWidget(sym_button)

    #: The latest row's ``derived`` pair, kept live across ``update``
    #: calls for :func:`commit_range`'s incomplete-pair fallback.
    state: dict[str, Any] = {"derived": row.derived}

    def _sync(r: ParamRow) -> None:
        lo_v, hi_v = r.value if r.value is not None else (None, None)
        derived = r.derived
        lo_d = derived[0] if derived is not None else None
        hi_d = derived[1] if derived is not None else None
        lo.set_optional_value(lo_v)
        hi.set_optional_value(hi_v)
        lo.set_step_origin(lo_d)
        hi.set_step_origin(hi_d)
        lo.set_placeholder(_placeholder_for(lo_v, lo_d))
        hi.set_placeholder(_placeholder_for(hi_v, hi_d))

    _sync(row)
    hi.setEnabled(row.enabled and not row.lock and not row.symmetric)

    def commit_range() -> None:
        lo_v, hi_v = lo.optional_value(), hi.optional_value()
        if lo_v is None and hi_v is None:
            commit(name, None)
            return
        if (
            lo_v is not None
            and hi_v is None
            and (lock_button.isChecked() or sym_button.isChecked())
        ):
            hi_v = lo_v
        if lo_v is None or hi_v is None:
            derived = state["derived"]
            if derived is None:
                on_error(_INCOMPLETE_HINT)
                return
            lo_v = derived[0] if lo_v is None else lo_v
            hi_v = derived[1] if hi_v is None else hi_v
        commit(name, (int(lo_v), int(hi_v)) if integer else back((lo_v, hi_v)))

    lo.edited.connect(lambda _v: commit_range())
    hi.edited.connect(lambda _v: commit_range())

    def commit_lock(checked: bool) -> None:
        try:
            model.set_lock(name, checked)
        except ValidationError as exc:
            on_error(str(exc))
        else:
            on_error(None)

    lock_button.toggled.connect(commit_lock)

    def commit_symmetric(checked: bool) -> None:
        try:
            model.set_symmetric(name, checked)
        except ValidationError as exc:
            on_error(str(exc))
        else:
            on_error(None)

    sym_button.toggled.connect(commit_symmetric)

    def update(
        r: ParamRow, wlo=lo, whi=hi, w=container, lockw=lock_button, symw=sym_button
    ) -> None:
        if not integer:
            r = display_row(r)[0]
        wlo.blockSignals(True)
        whi.blockSignals(True)
        for spin in (wlo, whi):
            apply_spin_bounds(spin, r, integer=integer)
        state["derived"] = r.derived
        _sync(r)
        wlo.blockSignals(False)
        whi.blockSignals(False)
        lockw.blockSignals(True)
        lockw.setChecked(r.lock)
        lockw.blockSignals(False)
        symw.blockSignals(True)
        symw.setChecked(r.symmetric)
        symw.blockSignals(False)
        symw.setVisible(not (r.minimum is not None and r.minimum >= 0))
        whi.setEnabled(r.enabled and not r.lock and not r.symmetric)
        w.setEnabled(r.enabled)

    return container, update


def make_vector_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    integer: bool = False,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The VECTOR (``integer=False``) / INTVECTOR (``integer=True``)
    editor: ``row.length`` optional double (integer: plain) spin boxes in
    a row, each preceded by its ``component_labels`` entry (when
    given) and followed by its ``component_units`` entry (when given).
    Every spin takes an equal share of the row's width (layout stretch
    1), so long values are never clipped.

    A non-framed row's unit is a muted :class:`QLabel` (not a spin-box
    suffix: Qt's own line-edit validator re-inserts a suffix on every
    edit, which would defeat the blank/placeholder state) and its
    labels are fixed at construction.  A *framed* position row
    (:attr:`~_pva.models.params.ParamRow.framed`) shows the stored
    point through :func:`frame_row` instead: each unit is a
    ``role="unit"`` :class:`QToolButton` whose menu offers the
    component's unit family (committing
    :meth:`~_pva.models.params.ParameterSetModel.set_display_units`),
    and a trailing frame combo switches the display frame
    (:meth:`~_pva.models.params.ParameterSetModel.set_frame`).  Framed
    rows re-read their labels and units on every update.

    A framed row is two lines (a vertical stack): the components on
    the first, the frame combo at the left of the second.  The
    container exposes that second line as ``trailing_line``, a
    :class:`QHBoxLayout` ending in a stretch, onto which
    :class:`~_pva.views.panes.ParameterPane` places the row's own
    trailing widgets (auto caption, reset, pick, port toggle); no other
    editor has the attribute.

    All components blank commits ``None``.  With some (not all) blank,
    each blank component fills from the matching
    :attr:`~_pva.models.params.ParamRow.derived` component when one
    exists; with none, nothing commits and :data:`_INCOMPLETE_HINT`
    shows instead.  Each component with a fixed, convertible
    ``component_units`` entry converts through :func:`frame_row` /
    :func:`display_row` at the display-unit boundary, like the
    FLOAT/RANGE editors.
    """
    name = row.name
    framed = row.framed
    commit = partial(_commit, model, on_error)
    state: dict[str, Any] = {
        "frame": row.frame,
        "display_units": row.display_units,
    }
    spin_cls = OptionalSpinBox if integer else OptionalDoubleSpinBox
    if integer:
        back: Callable[[Any], Any] = _identity
    else:
        row, back = frame_row(row)
    state["derived"] = row.derived
    state["back"] = back
    n = row.length or 0
    labels = row.component_labels or ()
    units = row.component_units or ()

    container = QWidget()
    if framed:
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        box = QHBoxLayout()
        box.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(box)
        trailing_line = QHBoxLayout()
        trailing_line.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(trailing_line)
        container.trailing_line = trailing_line  # type: ignore[attr-defined]
    else:
        box = QHBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
    spins: list[OptionalSpinBox | OptionalDoubleSpinBox] = []
    name_labels: list[QLabel] = []
    unit_buttons: list[QToolButton] = []
    for i in range(n):
        if i < len(labels):
            label = QLabel(labels[i], container)
            name_labels.append(label)
            box.addWidget(label)
        spin = spin_cls(container)
        apply_spin_bounds(spin, row, integer=integer)
        spins.append(spin)
        box.addWidget(spin, 1)
        if i < len(units) and units[i]:
            if framed:
                button = QToolButton(container)
                button.setProperty("role", "unit")
                button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                button.setToolTip("Display unit")
                button.setText(units[i])
                unit_buttons.append(button)
                box.addWidget(button)
            else:
                unit_label = QLabel(units[i], container)
                unit_label.setProperty("role", "muted")
                box.addWidget(unit_label)

    frame_combo: QComboBox | None = None
    if framed:
        frame_combo = QComboBox(container)
        frame_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        frame_combo.setToolTip("Display frame")
        for frame_name in FRAME_ORDER:
            frame_combo.addItem(FRAME_LABELS[frame_name], frame_name)
        trailing_line.addWidget(frame_combo)
        trailing_line.addStretch(1)

    _sync_vector_spins(spins, row.value, row.derived)

    def commit_vector(*_args: object) -> None:
        values: list[float | None] = [spin.optional_value() for spin in spins]
        if all(v is None for v in values):
            commit(name, None)
            return
        if any(v is None for v in values):
            derived = state["derived"]
            if derived is None:
                on_error(_INCOMPLETE_HINT)
                return
            values = [d if v is None else v for v, d in zip(values, derived)]
        if integer:
            commit(name, tuple(int(v) for v in values))
        else:
            commit(name, state["back"](tuple(values)))

    for spin in spins:
        spin.edited.connect(commit_vector)

    def commit_unit(index: int, unit: str) -> None:
        overrides = list(state["display_units"] or (None, None, None))
        overrides[index] = unit
        try:
            model.set_display_units(name, overrides)
        except ValidationError as exc:
            on_error(str(exc))
        else:
            on_error(None)

    def commit_frame(index: int) -> None:
        assert frame_combo is not None
        frame_name = frame_combo.itemData(index)
        if frame_name is None or frame_name == state["frame"]:
            return
        try:
            model.set_frame(name, frame_name)
        except ValidationError as exc:
            on_error(str(exc))
        else:
            on_error(None)

    def rebuild_unit_menu(index: int, frame_name: str, current: str) -> None:
        button = unit_buttons[index]
        old = button.menu()
        menu = QMenu(button)
        for unit in frame_unit_family(frame_name, index):
            action = menu.addAction(unit)
            action.setCheckable(True)
            action.setChecked(unit == current)
            action.triggered.connect(
                lambda _checked=False, i=index, unit=unit: commit_unit(i, unit)
            )
        button.setMenu(menu)
        button.setText(current)
        if old is not None:
            old.deleteLater()

    if framed:
        assert frame_combo is not None
        for i, button in enumerate(unit_buttons):
            rebuild_unit_menu(i, state["frame"], units[i])
        frame_combo.setCurrentIndex(frame_combo.findData(state["frame"]))
        frame_combo.currentIndexChanged.connect(commit_frame)

    def update(r: ParamRow, ws=spins, c=container) -> None:
        state["frame"] = r.frame
        state["display_units"] = r.display_units
        if not integer:
            r, state["back"] = frame_row(r)
        if framed:
            assert frame_combo is not None
            for label, text in zip(name_labels, r.component_labels or ()):
                label.setText(text)
            for i, button in enumerate(unit_buttons):
                rebuild_unit_menu(i, state["frame"], (r.component_units or ())[i])
            frame_combo.blockSignals(True)
            frame_combo.setCurrentIndex(frame_combo.findData(state["frame"]))
            frame_combo.blockSignals(False)
        for spin in ws:
            spin.blockSignals(True)
            apply_spin_bounds(spin, r, integer=integer)
        state["derived"] = r.derived
        _sync_vector_spins(ws, r.value, r.derived)
        for spin in ws:
            spin.blockSignals(False)
        c.setEnabled(r.enabled)

    return container, update


def _sync_vector_spins(
    spins: Sequence[OptionalSpinBox | OptionalDoubleSpinBox],
    value: Any,
    derived: Any,
) -> None:
    for i, spin in enumerate(spins):
        v = value[i] if value is not None else None
        d = derived[i] if derived is not None else None
        spin.set_optional_value(v)
        spin.set_step_origin(d)
        spin.set_placeholder(_placeholder_for(v, d))


def make_switch_editor(
    value: bool, commit: Callable[[bool], None]
) -> tuple[QToggleSwitch, Callable[[Any], None]]:
    """The shared BOOL editor: a :class:`~superqt.QToggleSwitch`.

    Used directly by the Settings window (``views/settings.py``'s
    ``_make_bool_setting_editor``) and the Style page (``views/
    style_page.py``'s ``_make_bool_editor``), and wrapped by this
    module's own :func:`_make_bool_editor` for the parameter pane's
    derived-default fallback -- the three near-identical ``QCheckBox``
    builders this replaced.  ``commit(value)`` fires on every user toggle; the returned
    ``setter(value)`` re-syncs the switch (``blockSignals`` around the
    set) without re-firing it -- the Settings/Style pages' staged-edit
    rollback and this module's own domain-refresh ``update`` both rely
    on that.
    """
    switch = QToggleSwitch()
    switch.setChecked(bool(value))
    switch.toggled.connect(lambda v: commit(bool(v)))

    def setter(v: Any, w: QToggleSwitch = switch) -> None:
        w.blockSignals(True)
        w.setChecked(bool(v))
        w.blockSignals(False)

    return switch, setter


def _make_bool_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    name = row.name
    commit = partial(_commit, model, on_error)
    initial = row.value if row.value is not None else row.derived
    switch, setter = make_switch_editor(bool(initial), lambda v: commit(name, v))

    def update(r: ParamRow, w=switch) -> None:
        setter(bool(r.value) if r.value is not None else bool(r.derived))
        w.setEnabled(r.enabled)

    return switch, update


def _make_colormap_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The COLORMAP editor: a :class:`~superqt.cmap.QColormapComboBox`
    (gradient swatches, type-to-filter) populated by
    :func:`fill_colormap_combo` over the stock catalog
    (:func:`~_pva.base.colormaps.colormap_names`) followed by the custom
    ``@name`` colormaps, beside an "Edit..." button that opens the
    custom-colormap editor.  Commits read the combo's stored name
    (``Qt.ItemDataRole.UserRole``), never the cmap-namespaced ``.name``
    on the resolved ``Colormap`` itself."""
    name = row.name
    commit = partial(_commit, model, on_error)

    def all_names() -> list[str]:
        return [*colormap_names(), *custom_colormaps.custom_colormap_names()]

    combo = new_colormap_combo()
    fill_colormap_combo(combo, all_names(), row.value)
    combo.currentIndexChanged.connect(
        lambda i, w=combo: (
            commit(name, w.itemData(i, Qt.ItemDataRole.UserRole))
            if 0 <= i < w.count()
            and w.itemData(i, Qt.ItemDataRole.UserRole) is not None
            else None
        )
    )

    def refill(value: object, w=combo) -> None:
        w.blockSignals(True)
        fill_colormap_combo(w, all_names(), value if isinstance(value, str) else None)
        # fill_colormap_combo's own setCurrentIndex fires while signals
        # are blocked, so QColormapComboBox's own currentIndexChanged
        # handler (which paints the line edit's swatch) never runs --
        # sync it by hand, or a SunPy name (cmap can't parse -- see
        # _resolved_colormap's matplotlib fallback) leaves the closed
        # field showing the *previous* row's swatch (or the "?" missing
        # icon) instead of the freshly selected one.
        w.lineEdit().setColormap(w.currentData(CMAP_ROLE))
        w.blockSignals(False)

    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    edit_button = QPushButton("Edit…", container)
    edit_button.setAutoDefault(False)
    box.addWidget(combo, 1)
    box.addWidget(edit_button)

    def open_editor(*_args: object) -> None:
        current = model.row(name).value
        chosen = open_colormap_editor(
            container,
            current if isinstance(current, str) else None,
            custom_colormaps.library(),
        )
        if chosen is not None:
            commit(name, chosen)
        # The editor may have added, renamed or deleted library
        # colormaps even on Cancel: rebuild the list from the live
        # names either way.
        value = model.row(name).value
        refill(value if isinstance(value, str) else None)

    edit_button.clicked.connect(open_editor)

    def update(r: ParamRow, c=container) -> None:
        refill(r.value)
        c.setEnabled(r.enabled)

    return container, update


def _make_choice_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The flat CHOICE editor: a plain :class:`QComboBox`, or --
    ``APP["searchable_choice_min"]`` choices or more -- a
    :class:`~superqt.QSearchableComboBox` (type-to-filter, via its own
    built-in completer); either way the same item-data commit protocol.
    """
    name = row.name
    commit = partial(_commit, model, on_error)
    choices = list(row.choices or ())
    searchable = len(choices) >= int(APP["searchable_choice_min"])
    combo: QComboBox = QSearchableComboBox() if searchable else QComboBox()
    compact_combo(combo)
    _fill_choice_combo(
        combo,
        choices,
        row.value,
        searchable=searchable,
        labels=dict(row.choice_labels or ()),
    )
    _apply_choice_placeholder(combo, row, searchable=searchable)
    # Reads the widget's *current* item data, not a captured choices
    # list -- after update_choice repopulates the combo (a
    # relevance-driven condition change, e.g.), an index no longer maps
    # to the value it did when this lambda closed over the original
    # list.
    combo.currentIndexChanged.connect(
        lambda i, w=combo: (
            commit(name, w.itemData(i))
            if 0 <= i < w.count() and w.itemData(i) is not None
            else None
        )
    )

    def update(r: ParamRow, w=combo) -> None:
        w.blockSignals(True)
        _fill_choice_combo(
            w,
            list(r.choices or ()),
            r.value,
            searchable=searchable,
            labels=dict(r.choice_labels or ()),
        )
        _apply_choice_placeholder(w, r, searchable=searchable)
        w.blockSignals(False)
        w.setEnabled(r.enabled)

    return combo, update


def _apply_choice_placeholder(
    combo: QComboBox, row: ParamRow, *, searchable: bool
) -> None:
    """Show the row's derived default as the combo's placeholder while
    its value is blank (the combo itself stays empty); clear it
    otherwise."""
    text = ""
    if row.value is None and row.derived is not None:
        labels = dict(row.choice_labels or ())
        text = labels.get(row.derived, str(row.derived))
    combo.setPlaceholderText(text)
    if searchable:
        combo.lineEdit().setPlaceholderText(text)
    mark = "true" if text else "false"
    if combo.property("derived") != mark:
        combo.setProperty("derived", mark)
        combo.style().unpolish(combo)
        combo.style().polish(combo)


def _fill_choice_combo(
    combo: QComboBox,
    choices: Sequence[Any],
    current: Any,
    *,
    searchable: bool,
    labels: Mapping[Any, str] | None = None,
) -> None:
    combo.clear()
    labels = labels or {}
    for choice in choices:
        combo.addItem(labels.get(choice, str(choice)), choice)
    if current is not None and current in choices:
        combo.setCurrentIndex(choices.index(current))
    else:
        combo.setCurrentIndex(-1)
        if searchable:
            combo.lineEdit().clear()


def _size_multichoice_list(list_widget: QListWidget) -> None:
    """Size the MULTICHOICE editor's inner list to its item count: at
    least ``card_list_min_rows`` rows, at most ``multichoice_max_rows``,
    so it shows every choice without scrolling up to that cap."""
    rows = min(
        max(list_widget.count(), int(METRICS["card_list_min_rows"])),
        int(METRICS["multichoice_max_rows"]),
    )
    h = list_fit_height(list_widget, rows)
    list_widget.setMinimumHeight(h)
    list_widget.setMaximumHeight(h)


def _make_multichoice_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    name = row.name
    commit = partial(_commit, model, on_error)
    listw = QSearchableListWidget()
    listw.filter_widget.setPlaceholderText("Filter…")
    # The size belongs on the inner list, not the wrapper (whose filter
    # row would otherwise share the same budget and leave the list
    # squeezed to ~1.5 rows) -- the wrapper's own Fusion margins are
    # zeroed so nothing pads on top of the list's own QSS inset.
    listw.layout().setContentsMargins(0, 0, 0, 0)
    listw.layout().setSpacing(int(METRICS["form_row_spacing"]))
    fill_multichoice(listw.list_widget, row.choices or (), set(row.value or ()))
    _size_multichoice_list(listw.list_widget)

    # Reads each item's own stored value, not a captured choices list --
    # same stale-closure hazard as CHOICE above: after update_multi
    # repopulates the list, a position no longer maps to the value it
    # did when this closed over the original list.
    def commit_multi(w=listw) -> None:
        picked = [
            w.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(w.list_widget.count())
            if w.list_widget.item(i).checkState() == Qt.CheckState.Checked
        ]
        commit(name, picked)

    listw.list_widget.itemChanged.connect(lambda _item: commit_multi())

    def update(r: ParamRow, w=listw) -> None:
        w.list_widget.blockSignals(True)
        fill_multichoice(w.list_widget, r.choices or (), set(r.value or ()))
        w.list_widget.blockSignals(False)
        _size_multichoice_list(w.list_widget)
        w.setEnabled(r.enabled)

    return listw, update


def _make_button_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    button = QPushButton(row.label)

    def _trigger(*_args: object) -> None:
        # clicked emits a checked bool; on_action takes none -- *_args
        # swallows it.
        if on_action is not None:
            on_action()

    button.clicked.connect(_trigger)

    def update(r: ParamRow, w=button) -> None:
        w.setEnabled(r.enabled)

    return button, update


def _make_path_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    name = row.name
    commit = partial(_commit, model, on_error)
    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    path_edit = QLineEdit(container)
    if row.value is not None:
        path_edit.setText(str(row.value))
    browse = QPushButton("Browse…", container)
    box.addWidget(path_edit, 1)
    box.addWidget(browse)
    path_edit.editingFinished.connect(lambda w=path_edit: commit(name, w.text()))

    # clicked emits a checked bool; *_args swallows it so it cannot
    # land in the defaulted w parameter.  container (not the pane) is
    # the dialog's parent -- it exists and outlives the call either way.
    def pick_file(*_args: object, w: QLineEdit = path_edit) -> None:
        start = str(Path(w.text()).parent) if w.text() else ""
        chosen, _filter = QFileDialog.getOpenFileName(container, "Select file", start)
        if chosen:
            w.setText(chosen)
            commit(name, chosen)

    browse.clicked.connect(pick_file)

    def update(r: ParamRow, w=path_edit, c=container) -> None:
        w.blockSignals(True)
        w.setText("" if r.value is None else str(r.value))
        w.blockSignals(False)
        c.setEnabled(r.enabled)

    return container, update


def _datetime_placeholder(value: Any, derived: Any) -> str | None:
    """The gray placeholder text for a blank-with-derived DATETIME
    row -- mirrors :func:`_placeholder_for`, but blank is ``""`` (or
    ``None``), never a numeric ``None`` alone."""
    if (not value) and derived:
        return str(derived)
    return None


def make_datetime_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The DATETIME editor: an :class:`~.datetime_edit.
    OptionalDateTimeEdit` -- blank shows the derived default (if any)
    as gray placeholder text, never a misleading "now"."""
    name = row.name
    commit = partial(_commit, model, on_error)
    edit = OptionalDateTimeEdit()
    edit.set_bounds(row.minimum, row.maximum)
    edit.set_optional_value(row.value or None)
    edit.set_step_origin(row.derived)
    edit.set_placeholder(_datetime_placeholder(row.value, row.derived))
    edit.edited.connect(lambda v: commit(name, v))

    def update(r: ParamRow, w=edit) -> None:
        w.blockSignals(True)
        w.set_bounds(r.minimum, r.maximum)
        w.set_optional_value(r.value or None)
        w.set_step_origin(r.derived)
        w.set_placeholder(_datetime_placeholder(r.value, r.derived))
        w.blockSignals(False)
        w.setEnabled(r.enabled)

    return edit, update


def _make_directory_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The DIRECTORY editor: a line edit plus a "Browse…" button
    (:func:`~PySide6.QtWidgets.QFileDialog.getExistingDirectory`) --
    the folder-picker twin of :func:`_make_path_editor`."""
    name = row.name
    commit = partial(_commit, model, on_error)
    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    path_edit = QLineEdit(container)
    if row.value:
        path_edit.setText(str(row.value))
    browse = QPushButton("Browse…", container)
    browse.setAutoDefault(False)
    box.addWidget(path_edit, 1)
    box.addWidget(browse)
    path_edit.editingFinished.connect(lambda w=path_edit: commit(name, w.text()))

    # clicked emits a checked bool; *_args swallows it so it cannot
    # land in the defaulted w parameter.
    def pick_directory(*_args: object, w: QLineEdit = path_edit) -> None:
        start = w.text() or ""
        chosen = QFileDialog.getExistingDirectory(container, "Select folder", start)
        if chosen:
            w.setText(chosen)
            commit(name, chosen)

    browse.clicked.connect(pick_directory)

    def update(r: ParamRow, w=path_edit, c=container) -> None:
        w.blockSignals(True)
        w.setText("" if not r.value else str(r.value))
        w.blockSignals(False)
        c.setEnabled(r.enabled)

    return container, update


def _make_pattern_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The PATTERN editor: a line edit (commits on ``editingFinished``,
    validated by base -- :func:`~_pva.base.patterns.validate_pattern`)
    plus an "Edit…" button opening the structured
    :class:`~.pattern_dialog.PatternEditorDialog`
    (:func:`~.pattern_dialog.open_pattern_editor`)."""
    name = row.name
    commit = partial(_commit, model, on_error)
    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    line_edit = QLineEdit(container)
    if row.value:
        line_edit.setText(str(row.value))
    edit_button = QPushButton("Edit…", container)
    edit_button.setAutoDefault(False)
    box.addWidget(line_edit, 1)
    box.addWidget(edit_button)
    line_edit.editingFinished.connect(lambda w=line_edit: commit(name, w.text()))

    def open_editor(*_args: object, w: QLineEdit = line_edit) -> None:
        chosen = open_pattern_editor(container, w.text(), _PATTERN_PREVIEW_SEQ)
        if chosen is not None:
            w.setText(chosen)
            commit(name, chosen)

    edit_button.clicked.connect(open_editor)

    def update(r: ParamRow, w=line_edit, c=container) -> None:
        w.blockSignals(True)
        w.setText("" if not r.value else str(r.value))
        w.blockSignals(False)
        c.setEnabled(r.enabled)

    return container, update


def _fill_strlist(listw: QListWidget, values: Sequence[Any], *, derived: bool) -> None:
    """Populate ``listw`` with one editable item per ``values`` entry
    -- the initial build and the refresh (updater) both funnel through
    this.  While ``derived`` (an auto row showing its derived default
    rather than an explicit value), every item's foreground is the
    derived text color (``CANVAS_COLORS["derived_text"]``, the same
    token ``QLabel[role="derived"]`` uses); otherwise each fresh item
    keeps its ordinary default foreground."""
    listw.clear()
    color = QColor(str(CANVAS_COLORS["derived_text"])) if derived else None
    for value in values:
        item = QListWidgetItem(str(value), listw)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        if color is not None:
            item.setForeground(color)


def _make_strlist_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The STRLIST editor: an editable :class:`~superqt.
    QSearchableListWidget` (its inner list capped at
    ``METRICS["multichoice_max_h"]``) plus a new-entry line edit and
    Add/Remove :class:`QToolButton`\\ s -- every add/remove/in-place
    edit commits the full ordered list.  While the row is auto (a
    blank value with a derived default), the list shows the derived
    entries instead, in the derived text color, and Add/Remove disable
    -- a one-for-one override cannot change the member count; editing
    an entry in place still commits the full visible list, which
    becomes the explicit override."""
    name = row.name
    commit = partial(_commit, model, on_error)
    state: dict[str, bool] = {"auto": row.is_auto}

    def source(r: ParamRow) -> Sequence[Any]:
        return r.derived if r.is_auto else (r.value or ())

    container = QWidget()
    outer = QVBoxLayout(container)
    outer.setContentsMargins(0, 0, 0, 0)

    listw = QSearchableListWidget(container)
    listw.filter_widget.setPlaceholderText("Filter…")
    # See _make_multichoice_editor: the cap belongs on the inner list,
    # not the wrapper, else the filter row eats into the same budget
    # and squeezes the list to ~1.5 rows.  The minimum keeps at least
    # card_list_min_rows visible even when empty; max() guards against
    # the two ever crossing (the minimum is not expected to exceed the
    # cap at their current token values, but neither should silently
    # win over the other if they do).
    min_h = list_min_height(listw.list_widget.fontMetrics())
    max_h = int(METRICS["multichoice_max_h"])
    listw.list_widget.setMinimumHeight(min_h)
    listw.list_widget.setMaximumHeight(max(min_h, max_h))
    listw.layout().setContentsMargins(0, 0, 0, 0)
    listw.layout().setSpacing(int(METRICS["form_row_spacing"]))
    _fill_strlist(listw.list_widget, source(row), derived=row.is_auto)
    outer.addWidget(listw)

    entry_row = QHBoxLayout()
    new_entry = QLineEdit(container)
    entry_row.addWidget(new_entry, 1)
    add_button = QToolButton(container)
    add_button.setText(icon_glyph("add"))
    add_button.setProperty("role", "glyph")
    add_button.setToolTip("Add")
    add_button.setEnabled(not row.is_auto)
    entry_row.addWidget(add_button)
    remove_button = QToolButton(container)
    remove_button.setText(icon_glyph("remove"))
    remove_button.setProperty("role", "glyph")
    remove_button.setToolTip("Remove selected")
    remove_button.setEnabled(not row.is_auto)
    entry_row.addWidget(remove_button)
    outer.addLayout(entry_row)

    def commit_list(w=listw) -> None:
        values = [w.list_widget.item(i).text().strip() for i in range(w.list_widget.count())]
        commit(name, [v for v in values if v])

    def add_entry(*_args: object, w=listw, e=new_entry) -> None:
        if state["auto"]:
            return
        text = e.text().strip()
        if not text:
            return
        item = QListWidgetItem(text, w.list_widget)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        e.clear()
        commit_list()

    def remove_selected(*_args: object, w=listw) -> None:
        for item in w.list_widget.selectedItems():
            w.list_widget.takeItem(w.list_widget.row(item))
        commit_list()

    add_button.clicked.connect(add_entry)
    remove_button.clicked.connect(remove_selected)
    new_entry.returnPressed.connect(add_entry)
    listw.list_widget.itemChanged.connect(lambda _item: commit_list())

    def update(r: ParamRow, w=listw, c=container, add=add_button, rem=remove_button) -> None:
        state["auto"] = r.is_auto
        w.list_widget.blockSignals(True)
        _fill_strlist(w.list_widget, source(r), derived=r.is_auto)
        w.list_widget.blockSignals(False)
        add.setEnabled(not r.is_auto)
        rem.setEnabled(not r.is_auto)
        c.setEnabled(r.enabled)

    return container, update


def _text_placeholder(value: Any, derived: Any) -> str:
    """The placeholder text for a text field: the derived default while
    the value is blank, else empty."""
    if value in (None, "") and derived is not None:
        return str(derived)
    return ""


def _make_str_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    name = row.name
    commit = partial(_commit, model, on_error)
    line_edit = QLineEdit()
    if row.value is not None:
        line_edit.setText(str(row.value))
    line_edit.setPlaceholderText(_text_placeholder(row.value, row.derived))
    line_edit.editingFinished.connect(lambda w=line_edit: commit(name, w.text()))

    def update(r: ParamRow, w=line_edit) -> None:
        w.blockSignals(True)
        w.setText("" if r.value is None else str(r.value))
        w.setPlaceholderText(_text_placeholder(r.value, r.derived))
        w.blockSignals(False)
        w.setEnabled(r.enabled)

    suffix = _editor_suffix(row.editor)
    if suffix is None:
        return line_edit, update

    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    suffix_label = QLabel(suffix, container)
    suffix_label.setProperty("role", "muted")
    box.addWidget(line_edit, 1)
    box.addWidget(suffix_label)

    def update_suffixed(r: ParamRow, c=container) -> None:
        update(r)
        c.setEnabled(r.enabled)

    return container, update_suffixed


def _editor_suffix(editor: str | None) -> str | None:
    """The fixed file suffix a ``"suffix:<text>"`` STR editor hint
    names (shown as a muted label after the text box), else ``None``."""
    if editor is None or not editor.startswith("suffix:"):
        return None
    return editor.partition(":")[2]


def _numchoice_text(value: Any) -> str:
    """The NUMCHOICE editor's text for one value: a choice name
    verbatim, :func:`format_number` for a float, ``""`` for blank."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return format_number(value)


def _make_numchoice_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The NUMCHOICE editor: a plain :class:`QLineEdit` with an
    autocomplete popup over ``row.choices`` (case-insensitive) --
    base does the actual parsing (a number within bounds, a known
    choice name, or blank), this editor only ever hands it text.
    """
    name = row.name
    commit = partial(_commit, model, on_error)
    line_edit = QLineEdit()
    choices_model = QStandardItemModel(line_edit)
    for choice in row.choices or ():
        choices_model.appendRow(QStandardItem(str(choice)))
    completer = QCompleter(choices_model, line_edit)
    completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
    completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
    line_edit.setCompleter(completer)

    #: The last text actually committed -- guards both an
    #: editingFinished with unchanged text and a completer
    #: ``activated`` signal for the same choice already committed.
    state = {"text": _numchoice_text(row.value)}
    line_edit.setText(state["text"])

    def do_commit(text: str | None = None) -> None:
        text = line_edit.text() if text is None else text
        if text == state["text"]:
            return
        state["text"] = text
        commit(name, text)

    line_edit.editingFinished.connect(do_commit)
    # A completer popup selection (mouse or Enter inside the popup) is
    # consumed by the popup and never reaches editingFinished.
    completer.activated[str].connect(do_commit)

    def update(r: ParamRow, w=line_edit, m=choices_model) -> None:
        w.blockSignals(True)
        text = _numchoice_text(r.value)
        w.setText(text)
        state["text"] = text
        w.blockSignals(False)
        m.clear()
        for choice in r.choices or ():
            m.appendRow(QStandardItem(str(choice)))
        w.setEnabled(r.enabled)

    if row.editor != "opacity_function":
        return line_edit, update

    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    edit_button = QPushButton("Edit…", container)
    edit_button.setAutoDefault(False)
    box.addWidget(line_edit, 1)
    box.addWidget(edit_button)

    def open_editor(*_args: object) -> None:
        cmap, clim = _opacity_context(model)
        chosen = open_opacity_editor(
            container, line_edit.text() or None, library(), cmap, clim
        )
        if chosen is not None:
            line_edit.setText(chosen)
            do_commit(chosen)

    edit_button.clicked.connect(open_editor)

    def update_wrapped(r: ParamRow, c=container) -> None:
        update(r)
        c.setEnabled(r.enabled)

    return container, update_wrapped


def _opacity_context(
    model: ParameterSetModel,
) -> tuple[str | None, tuple[float, float] | None]:
    """The Plot's composed colormap name and color limits, for the
    opacity editor's strip and axis labels (each None when the model has
    no such row or it is blank)."""

    def value(name: str) -> object:
        try:
            row = model.row(name)
        except KeyError:
            return None
        return row.value if row.value is not None else row.derived

    clim = value("clim")
    limits = (
        (float(clim[0]), float(clim[1]))
        if isinstance(clim, (tuple, list)) and len(clim) == 2
        else None
    )
    cmap = value("cmap")
    name = cmap if isinstance(cmap, str) else None
    return compose_cmap(name, bool(value("reverse"))), limits


def _make_color_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The COLOR editor: a swatch :class:`QToolButton` (``role=
    "swatch"``) plus a :class:`QLineEdit` -- base validates both a hex
    string and a matplotlib named color, so the line edit carries no
    regex validator of its own.  The swatch opens
    :class:`QColorDialog`; either path commits the normalized
    ``"#rrggbb"`` text base's own validation produces."""
    name = row.name
    commit = partial(_commit, model, on_error)
    size = int(METRICS["swatch_size"])

    container = QWidget()
    box = QHBoxLayout(container)
    box.setContentsMargins(0, 0, 0, 0)
    swatch = QToolButton(container)
    swatch.setProperty("role", "swatch")
    swatch.setFixedSize(size, size)
    swatch.setIconSize(QSize(size, size))
    swatch.setIcon(color_swatch_icon(row.value, size))
    line_edit = QLineEdit(container)
    line_edit.setPlaceholderText("#rrggbb")
    if row.value is not None:
        line_edit.setText(row.value)
    box.addWidget(swatch)
    box.addWidget(line_edit, 1)

    line_edit.editingFinished.connect(lambda w=line_edit: commit(name, w.text()))

    def pick_color(*_args: object, w=line_edit) -> None:
        current = QColor(w.text()) if w.text() else QColor(str(CHROME["surface"]))
        chosen = QColorDialog.getColor(current, container, row.label)
        if chosen.isValid():
            hex_name = chosen.name().lower()
            w.setText(hex_name)
            commit(name, hex_name)

    swatch.clicked.connect(pick_color)

    def update(r: ParamRow, w=line_edit, sw=swatch) -> None:
        w.blockSignals(True)
        w.setText("" if r.value is None else str(r.value))
        w.blockSignals(False)
        sw.setIcon(color_swatch_icon(r.value, size))
        w.setEnabled(r.enabled)
        sw.setEnabled(r.enabled)

    return container, update


#: ``ParamKind.name`` -> editor builder.  Every entry shares the
#: call signature ``(row, model, *, on_error, on_action)`` -- ``key``
#: (the inline-error-label / commit binding key) is already folded
#: into ``on_error`` by the caller, so builders never need it;
#: ``on_action`` is BUTTON's only concern, accepted and ignored
#: elsewhere so ``ParameterPane._add_row``'s dispatch stays uniform.
EDITOR_BUILDERS: dict[str, EditorBuilder] = {
    "INT": partial(make_spin_editor, integer=True),
    "FLOAT": partial(make_spin_editor, integer=False),
    "BOOL": _make_bool_editor,
    "CHOICE": _make_choice_editor,
    "COLORMAP": _make_colormap_editor,
    "MULTICHOICE": _make_multichoice_editor,
    "RANGE": partial(make_range_editor, integer=False),
    "INTRANGE": partial(make_range_editor, integer=True),
    "VECTOR": partial(make_vector_editor, integer=False),
    "INTVECTOR": partial(make_vector_editor, integer=True),
    "BUTTON": _make_button_editor,
    "PATH": _make_path_editor,
    "STR": _make_str_editor,
    "NUMCHOICE": _make_numchoice_editor,
    "COLOR": _make_color_editor,
    "DATETIME": make_datetime_editor,
    "DIRECTORY": _make_directory_editor,
    "PATTERN": _make_pattern_editor,
    "STRLIST": _make_strlist_editor,
    "QUANTITIES": make_quantities_editor,
}


def make_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """Dispatch to the :data:`EDITOR_BUILDERS` entry for ``row.kind``,
    falling back to the plain-text (STR) editor for an unknown kind --
    ``ParameterPane``'s single call site."""
    builder = EDITOR_BUILDERS.get(row.kind, _make_str_editor)
    return builder(row, model, on_error=on_error, on_action=on_action)
