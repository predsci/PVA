"""The Settings window's Style page: a curated, live-editable subset of
the ``style.py`` tables (SCHEMA § Global settings, Style).

:data:`STYLE_SPECS` is the curated (section, key) list, grouped into
:data:`STYLE_TABS`; each entry's :class:`StyleKind` mirrors its shipped
default's own type (validated at import time, mirroring
``base/settings.py``'s own registry-vs-``SETTING_SPECS`` discipline) so
a typo or a drifted default can never ship silently.

:class:`StylePage` builds one editor per spec -- INT/FLOAT/STR/CHOICE/
COLOR reuse ``views/settings.py``'s :func:`~_pva.views.settings.
make_setting_editor` through a throwaway :class:`~_pva.base.settings.
SettingSpec` (the two modules share the editor-kind vocabulary
structurally, never importing each other's dataclass) -- COLOR's own
swatch :class:`QToolButton` editor used to be a private copy here, now
lifted into ``views/settings.py`` (``_make_color_setting_editor``) so
the Plotter page shares it too; BOOL is still built locally, straight
from ``views/editors.py``'s shared :func:`~_pva.views.editors.
make_switch_editor` (a :class:`~superqt.QToggleSwitch`).

Every field commits into a **pending** buffer, not the live tables:
:meth:`StylePage._stage` validates through
:func:`~_pva.views.style.validate_style_value` and stages the value (or
shows an inline error and re-syncs the editor); nothing is written
until the caller (``views/settings.py``'s ``SettingsDialog``) calls
:meth:`StylePage.apply_pending` -- one :func:`~_pva.views.style.
set_style_value` per staged key, one :func:`~_pva.views.style.
save_stylesheet`, and, unless every applied key is ``restart=True``,
the injected ``on_style_applied`` hook so the caller can push the edit
into the live window (:func:`~_pva.views.style_refresh.refresh_style`)
right away.  A ``restart=True`` key still applies and persists on Save
like any other -- it only skips the live hook and is reported back to
the caller (as a :class:`StyleSpec`) so it can show the "requires a
restart" notice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..base.errors import ValidationError
from ..base.settings import SettingKind, SettingSpec
from .editors import make_switch_editor
from .settings import make_setting_editor
from .style import (
    FONT_SCALE_MAX,
    FONT_SCALE_MIN,
    FONT_SCALE_STEP,
    _SCALAR_SCHEMA,
    _SCHEMA,
    apply_form_spacing,
    apply_pane_margins,
    pack_row,
    save_stylesheet,
    set_style_value,
    style_default,
    style_value,
    validate_style_value,
)

__all__ = ["StyleKind", "StyleSpec", "STYLE_SPECS", "STYLE_TABS", "StylePage"]


class StyleKind(Enum):
    """One :data:`STYLE_SPECS` entry's editor kind -- a separate,
    slightly wider vocabulary than :class:`~_pva.base.settings.
    SettingKind` (adds BOOL/COLOR; :data:`_SETTING_KIND` maps the four
    kinds the two share)."""

    INT = auto()
    FLOAT = auto()
    STR = auto()
    CHOICE = auto()
    COLOR = auto()
    BOOL = auto()


@dataclass(frozen=True, slots=True)
class StyleSpec:
    """One curated, live-editable ``style.py`` key.

    Parameters
    ----------
    section : str
        A :data:`~_pva.views.style._SCHEMA` table name, or ``"colors"``
        for a ``[colors]`` scalar (:func:`~_pva.views.style.
        style_value`).
    key : str
        The key within ``section``.
    label : str
        The row's form label.
    kind : StyleKind
        The editor kind -- must match the key's shipped default type
        (validated at import time, below).
    tab : str
        A :data:`STYLE_TABS` entry.
    minimum, maximum, step : float, optional
        Numeric bounds (INT/FLOAT only).
    decimals : int, optional
        Spin-box decimal places (FLOAT only); ``None`` defers to the
        editor's own default.
    choices : tuple of str, optional
        The legal values (CHOICE only).
    restart : bool, optional
        Startup-only token (window/splitter sizes, scene extent,
        palette size, splash): the key still applies and persists on
        Save like any other pending key, but :meth:`StylePage.
        apply_pending` skips the live ``on_style_applied`` hook for it
        and returns it (as this :class:`StyleSpec`) in its
        ``restart_specs`` result, so the caller
        (``views/settings.py``'s ``SettingsDialog.save_changes``) can
        pop :func:`~_pva.views.settings.notify_restart`.
    """

    section: str
    key: str
    label: str
    kind: StyleKind
    tab: str
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int | None = None
    choices: tuple[str, ...] = field(default_factory=tuple)
    restart: bool = False


#: Fixed tab order for the Style page's inner ``QTabWidget``.
STYLE_TABS: tuple[str, ...] = ("Fonts", "Colors", "Canvas", "Layout", "Window")

#: The curated (section, key) set, in tab order.
STYLE_SPECS: tuple[StyleSpec, ...] = (
    # -- Fonts ----------------------------------------------------------
    StyleSpec(
        "fonts",
        "scale",
        "UI font scale (×; View ▸ Font Size)",
        StyleKind.FLOAT,
        "Fonts",
        minimum=FONT_SCALE_MIN,
        maximum=FONT_SCALE_MAX,
        step=FONT_SCALE_STEP,
        decimals=1,
    ),
    StyleSpec("fonts", "family", "Font family", StyleKind.STR, "Fonts"),
    StyleSpec(
        "fonts", "base_size", "Base size (0 = platform)", StyleKind.INT, "Fonts"
    ),
    StyleSpec("fonts", "header_size", "Pane header size", StyleKind.FLOAT, "Fonts"),
    StyleSpec(
        "fonts", "title_size", "Node title size (0 = platform)", StyleKind.INT, "Fonts"
    ),
    StyleSpec("fonts", "caption_size", "Caption size", StyleKind.FLOAT, "Fonts"),
    StyleSpec(
        "fonts", "param_label_size", "Parameter label size", StyleKind.FLOAT, "Fonts"
    ),
    StyleSpec(
        "fonts", "port_label_size", "Port label size", StyleKind.FLOAT, "Fonts"
    ),
    StyleSpec(
        "fonts", "terminal_family", "Terminal font family", StyleKind.STR, "Fonts"
    ),
    StyleSpec(
        "fonts",
        "terminal_size",
        "Terminal size (0 = platform)",
        StyleKind.INT,
        "Fonts",
    ),
    StyleSpec(
        "fonts", "sticky_body_size", "Sticky note body size", StyleKind.FLOAT, "Fonts"
    ),
    # -- Colors ----------------------------------------------------------
    StyleSpec("chrome", "window", "Window", StyleKind.COLOR, "Colors"),
    StyleSpec("chrome", "surface", "Surface", StyleKind.COLOR, "Colors"),
    StyleSpec(
        "chrome", "surface_raised", "Surface (raised)", StyleKind.COLOR, "Colors"
    ),
    StyleSpec(
        "chrome", "surface_hover", "Surface (hover)", StyleKind.COLOR, "Colors"
    ),
    StyleSpec("chrome", "text", "Text", StyleKind.COLOR, "Colors"),
    StyleSpec(
        "chrome", "text_secondary", "Text (secondary)", StyleKind.COLOR, "Colors"
    ),
    StyleSpec("chrome", "text_muted", "Text (muted)", StyleKind.COLOR, "Colors"),
    StyleSpec("chrome", "border", "Border", StyleKind.COLOR, "Colors"),
    StyleSpec("chrome", "highlight", "Highlight", StyleKind.COLOR, "Colors"),
    StyleSpec("chrome", "focus", "Focus ring", StyleKind.COLOR, "Colors"),
    StyleSpec("chrome", "switch_on", "Switch (on)", StyleKind.COLOR, "Colors"),
    StyleSpec("chrome", "link", "Link", StyleKind.COLOR, "Colors"),
    StyleSpec("colors", "selection", "Selection accent", StyleKind.COLOR, "Colors"),
    StyleSpec(
        "family_colors", "primitives", "Primitives", StyleKind.COLOR, "Colors"
    ),
    StyleSpec("family_colors", "datasets", "Datasets", StyleKind.COLOR, "Colors"),
    StyleSpec(
        "family_colors", "generators", "Generators", StyleKind.COLOR, "Colors"
    ),
    StyleSpec(
        "family_colors",
        "materializers",
        "Materializers",
        StyleKind.COLOR,
        "Colors",
    ),
    StyleSpec("family_colors", "functions", "Functions", StyleKind.COLOR, "Colors"),
    StyleSpec("family_colors", "leaves", "Leaves", StyleKind.COLOR, "Colors"),
    StyleSpec("family_colors", "plotter", "Plotter", StyleKind.COLOR, "Colors"),
    # -- Canvas -----------------------------------------------------------
    StyleSpec("canvas_colors", "background", "Background", StyleKind.COLOR, "Canvas"),
    StyleSpec("canvas_colors", "grid_dot", "Grid dot", StyleKind.COLOR, "Canvas"),
    StyleSpec("canvas_colors", "card_fill", "Card fill", StyleKind.COLOR, "Canvas"),
    StyleSpec("canvas_colors", "card_border", "Card border", StyleKind.COLOR, "Canvas"),
    StyleSpec("canvas_colors", "title_text", "Title text", StyleKind.COLOR, "Canvas"),
    StyleSpec("canvas_colors", "label_text", "Label text", StyleKind.COLOR, "Canvas"),
    StyleSpec("canvas_colors", "group_fill", "Group fill", StyleKind.COLOR, "Canvas"),
    StyleSpec(
        "canvas_colors", "group_border", "Group border", StyleKind.COLOR, "Canvas"
    ),
    StyleSpec(
        "canvas_colors", "sticky_fill", "Sticky note fill", StyleKind.COLOR, "Canvas"
    ),
    StyleSpec(
        "canvas_colors", "sticky_text", "Sticky note text", StyleKind.COLOR, "Canvas"
    ),
    StyleSpec("edges", "data_color", "Edge color", StyleKind.COLOR, "Canvas"),
    StyleSpec(
        "app",
        "edge_style",
        "Link style",
        StyleKind.CHOICE,
        "Canvas",
        choices=("curved", "angled", "straight"),
    ),
    StyleSpec("app", "scroll_pans", "Trackpad scroll pans", StyleKind.BOOL, "Canvas"),
    StyleSpec(
        "app",
        "zoom_step",
        "Zoom step",
        StyleKind.FLOAT,
        "Canvas",
        minimum=1.01,
        decimals=2,
    ),
    StyleSpec(
        "app", "viewport_letterbox", "Viewport letterbox", StyleKind.COLOR, "Canvas"
    ),
    # -- Layout -------------------------------------------------------------
    StyleSpec("metrics", "node_width", "Node width", StyleKind.FLOAT, "Layout"),
    StyleSpec("metrics", "title_h", "Title band height", StyleKind.FLOAT, "Layout"),
    StyleSpec("metrics", "pad", "Card padding", StyleKind.FLOAT, "Layout"),
    StyleSpec("metrics", "port_r", "Port radius", StyleKind.FLOAT, "Layout"),
    StyleSpec(
        "metrics", "card_radius", "Card corner radius", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec("metrics", "group_pad", "Group frame padding", StyleKind.FLOAT, "Layout"),
    StyleSpec(
        "metrics", "group_card_width", "Group card width", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec(
        "metrics",
        "group_fill_opacity",
        "Group fill opacity",
        StyleKind.FLOAT,
        "Layout",
        minimum=0.0,
        maximum=1.0,
        decimals=2,
    ),
    StyleSpec("metrics", "grid_spacing", "Grid spacing", StyleKind.FLOAT, "Layout"),
    StyleSpec("metrics", "sticky_width", "Sticky note width", StyleKind.FLOAT, "Layout"),
    StyleSpec("metrics", "chrome_padding", "Chrome padding", StyleKind.FLOAT, "Layout"),
    StyleSpec(
        "metrics", "chrome_radius", "Chrome corner radius", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec("metrics", "menu_radius", "Menu corner radius", StyleKind.FLOAT, "Layout"),
    StyleSpec("metrics", "field_min_h", "Field min height", StyleKind.FLOAT, "Layout"),
    StyleSpec(
        "metrics", "form_row_spacing", "Form row spacing", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec("metrics", "pane_margin", "Pane margin", StyleKind.FLOAT, "Layout"),
    StyleSpec(
        "metrics", "param_card_pad", "Parameter card padding", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec(
        "metrics", "param_card_gap", "Parameter card gap", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec("edges", "data_width", "Data edge width", StyleKind.FLOAT, "Layout"),
    StyleSpec(
        "edges", "component_width", "Component edge width", StyleKind.FLOAT, "Layout"
    ),
    StyleSpec("edges", "event_width", "Event edge width", StyleKind.FLOAT, "Layout"),
    # -- Window (all restart=True) -------------------------------------------
    StyleSpec(
        "app", "window_width", "Window width", StyleKind.INT, "Window", restart=True
    ),
    StyleSpec(
        "app", "window_height", "Window height", StyleKind.INT, "Window", restart=True
    ),
    StyleSpec(
        "app",
        "canvas_split",
        "Canvas split width",
        StyleKind.INT,
        "Window",
        restart=True,
    ),
    StyleSpec(
        "app",
        "viewport_split",
        "Viewport split width",
        StyleKind.INT,
        "Window",
        restart=True,
    ),
    StyleSpec(
        "app",
        "lower_split",
        "Bottom panes height",
        StyleKind.INT,
        "Window",
        restart=True,
    ),
    StyleSpec(
        "app",
        "palette_width",
        "Quick Add width",
        StyleKind.INT,
        "Window",
        restart=True,
    ),
    StyleSpec(
        "app",
        "palette_height",
        "Quick Add height",
        StyleKind.INT,
        "Window",
        restart=True,
    ),
    StyleSpec(
        "app", "scene_extent", "Scene extent", StyleKind.INT, "Window", restart=True
    ),
    StyleSpec(
        "app",
        "splash_hold_ms",
        "Splash hold (ms)",
        StyleKind.INT,
        "Window",
        restart=True,
    ),
    StyleSpec(
        "metrics", "splash_width", "Splash width", StyleKind.FLOAT, "Window", restart=True
    ),
    StyleSpec(
        "metrics",
        "splash_height",
        "Splash height",
        StyleKind.FLOAT,
        "Window",
        restart=True,
    ),
)

#: :class:`StyleKind` -> :class:`~_pva.base.settings.SettingKind`, for
#: the five kinds :func:`~_pva.views.settings.make_setting_editor`
#: already builds (INT/FLOAT/STR/CHOICE/COLOR) -- BOOL is built
#: locally instead (below).
_SETTING_KIND: dict[StyleKind, SettingKind] = {
    StyleKind.INT: SettingKind.INT,
    StyleKind.FLOAT: SettingKind.FLOAT,
    StyleKind.STR: SettingKind.STR,
    StyleKind.CHOICE: SettingKind.CHOICE,
    StyleKind.COLOR: SettingKind.COLOR,
}


def _kind_matches(spec: StyleSpec, default: object) -> bool:
    """Does ``spec.kind`` match ``default``'s actual type -- the
    per-kind rule the import-time assert below enforces on every
    :data:`STYLE_SPECS` entry."""
    if spec.kind is StyleKind.BOOL:
        return isinstance(default, bool)
    if spec.kind is StyleKind.COLOR:
        return isinstance(default, str) and QColor(default).isValid()
    if spec.kind is StyleKind.STR:
        return isinstance(default, str) and not QColor(default).isValid()
    if spec.kind is StyleKind.CHOICE:
        return isinstance(default, str) and (
            not spec.choices or default in spec.choices
        )
    if spec.kind is StyleKind.INT:
        return isinstance(default, int) and not isinstance(default, bool)
    if spec.kind is StyleKind.FLOAT:
        return isinstance(default, float)
    return False  # pragma: no cover -- exhaustive over StyleKind


for _spec in STYLE_SPECS:
    assert _spec.tab in STYLE_TABS, f"style_page: unknown tab {_spec.tab!r}"
    _default = style_default(_spec.section, _spec.key)
    assert _kind_matches(_spec, _default), (
        f"style_page: {_spec.section}.{_spec.key} kind {_spec.kind} does not "
        f"match its default {_default!r}"
    )
del _spec, _default


# ---------------------------------------------------------------------------
# The Style page
# ---------------------------------------------------------------------------


class StylePage(QWidget):
    """The Settings window's Style section: one tab per
    :data:`STYLE_TABS`, one row per :data:`STYLE_SPECS` entry, every
    field staging its edit (:meth:`_stage`) rather than writing it
    immediately -- :meth:`apply_pending` (Save) is what actually calls
    :func:`~_pva.views.style.set_style_value`.

    Parameters
    ----------
    on_style_applied : callable, optional
        ``on_style_applied()`` -- called once from :meth:`apply_pending`
        when at least one applied key is not ``restart=True``, so the
        caller can push the edit into the live window
        (:func:`~_pva.views.style_refresh.refresh_style`).
    log : callable, optional
        ``log(message, ok)`` -- routed to the terminal by the caller
        (``views/settings.py``'s ``SettingsDialog``, forwarding the
        same ``log`` it was given); defaults to a no-op so the page is
        constructible standalone.  Called with ``ok=False`` on a
        rejected staged edit, and once from :meth:`apply_pending`.
    parent : QWidget, optional

    Signals
    -------
    styleApplied(str, str)
        A field committed successfully (:meth:`apply_pending`) --
        ``(section, key)``.
    pendingChanged(bool)
        The pending map went empty <-> non-empty.
    """

    styleApplied = Signal(str, str)
    pendingChanged = Signal(bool)

    def __init__(
        self,
        on_style_applied: Callable[[], None] | None = None,
        *,
        log: Callable[[str, bool], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_style_applied = on_style_applied
        self._log = log if log is not None else (lambda message, ok: None)
        self._editors: dict[tuple[str, str], tuple[QWidget, Callable[[Any], None]]] = {}
        self._error_labels: dict[tuple[str, str], QLabel] = {}
        self._pending: dict[tuple[str, str], Any] = {}
        self._spec_by_key: dict[tuple[str, str], StyleSpec] = {
            (spec.section, spec.key): spec for spec in STYLE_SPECS
        }

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        self._tabs = QTabWidget(self)
        layout.addWidget(self._tabs)

        forms: dict[str, QFormLayout] = {}
        for tab_name in STYLE_TABS:
            page = QWidget(self._tabs)
            form = QFormLayout(page)
            apply_pane_margins(form)
            apply_form_spacing(form)
            self._tabs.addTab(page, tab_name)
            forms[tab_name] = form
        for spec in STYLE_SPECS:
            forms[spec.tab].addRow(spec.label, self._build_row(spec))

    # -- row / editor construction --------------------------------------------

    def _build_row(self, spec: StyleSpec) -> QWidget:
        key = (spec.section, spec.key)
        container = QWidget(self)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        widget, setter = self._make_editor(spec)
        self._editors[key] = (widget, setter)
        row.addWidget(widget)
        pack_row(row)
        outer.addLayout(row)

        error = QLabel("", container)
        error.setProperty("role", "error")
        error.setWordWrap(True)
        error.setVisible(False)
        self._error_labels[key] = error
        outer.addWidget(error)
        return container

    def _make_editor(self, spec: StyleSpec) -> tuple[QWidget, Callable[[Any], None]]:
        value = style_value(spec.section, spec.key)
        stage = partial(self._stage, (spec.section, spec.key))
        if spec.kind is StyleKind.BOOL:
            return make_switch_editor(bool(value), stage)
        setting_spec = SettingSpec(
            key=f"{spec.section}.{spec.key}",
            label=spec.label,
            doc="",
            kind=_SETTING_KIND[spec.kind],
            minimum=spec.minimum,
            maximum=spec.maximum,
            step=spec.step,
            choices=spec.choices or None,
            decimals=spec.decimals,
        )
        return make_setting_editor(setting_spec, value, stage)

    # -- pending model ------------------------------------------------------

    def _show_error(self, key: tuple[str, str], message: str | None) -> None:
        label = self._error_labels.get(key)
        if label is None:
            return
        label.setText(message or "")
        label.setVisible(message is not None)

    def has_pending(self) -> bool:
        """Whether any field on this page has a staged, unsaved edit."""
        return bool(self._pending)

    def _stage(self, key: tuple[str, str], value: Any) -> bool:
        """Validate ``value`` for ``(section, key)`` and stage it (or
        show an inline error and re-sync the editor) -- never writes.

        Returns
        -------
        bool
            ``True`` if the value validated (whether it ended up
            pending or matched the live value and was dropped);
            ``False`` on a rejected edit.
        """
        section, name = key
        try:
            validate_style_value(section, name, value)
        except ValidationError as exc:
            old = self._pending.get(key, style_value(section, name))
            editor = self._editors.get(key)
            if editor is not None:
                editor[1](old)
            self._show_error(key, str(exc))
            self._log(f"{section}.{name}: {exc}", False)
            return False
        self._show_error(key, None)
        had_pending = bool(self._pending)
        if value == style_value(section, name):
            self._pending.pop(key, None)
        else:
            self._pending[key] = value
        now_pending = bool(self._pending)
        if had_pending != now_pending:
            self.pendingChanged.emit(now_pending)
        return True

    def discard_pending(self) -> None:
        """Drop every staged edit, re-syncing each editor (swatch icon
        included) back to its live value; writes nothing."""
        for key in list(self._pending):
            section, name = key
            editor = self._editors.get(key)
            if editor is not None:
                editor[1](style_value(section, name))
            self._show_error(key, None)
        if self._pending:
            self._pending.clear()
            self.pendingChanged.emit(False)

    def apply_pending(self) -> tuple[bool, list[StyleSpec]]:
        """Write every staged edit, persist once, and report which of
        the applied keys need a restart.

        Returns
        -------
        (bool, list of StyleSpec)
            ``(True, restart_specs)`` when there was anything pending
            (``False, []`` otherwise) -- ``restart_specs`` are the
            applied, curated keys with ``restart=True``.  Calls the
            injected ``on_style_applied`` hook exactly once, only when
            at least one applied key is not ``restart=True``.
        """
        if not self._pending:
            return False, []
        restart_specs: list[StyleSpec] = []
        live_applied = False
        for key, value in self._pending.items():
            section, name = key
            set_style_value(section, name, value)
            self.styleApplied.emit(section, name)
            spec = self._spec_by_key.get(key)
            if spec is not None and spec.restart:
                restart_specs.append(spec)
            else:
                live_applied = True
        save_stylesheet()
        count = len(self._pending)
        self._pending.clear()
        self.pendingChanged.emit(False)
        self._log(f"style saved: {count} change(s)", True)
        if live_applied and self._on_style_applied is not None:
            self._on_style_applied()
        return True, restart_specs

    def restore_defaults(self) -> None:
        """Stage every ``style.py`` schema key back to its shipped
        default whenever the **effective** value (``_pending.get(key,
        style_value(*key))``) differs from it (curated editors
        re-synced immediately, non-curated keys staged too); nothing is
        written until :meth:`apply_pending` (Save).

        Diffs against the effective value, not the live value alone --
        otherwise an already-staged non-default edit would survive
        Restore Defaults unnoticed
        (:func:`~_pva.views.style.style_default_diff` stays the
        live-only diff other callers use)."""
        keys: list[tuple[str, str]] = [
            (section, key) for section, table in _SCHEMA.items() for key in table
        ]
        keys.extend(("colors", key) for key in _SCALAR_SCHEMA)
        for key in keys:
            section, name = key
            default = style_default(section, name)
            effective = self._pending.get(key, style_value(section, name))
            if effective != default:
                editor = self._editors.get(key)
                if editor is not None:
                    editor[1](default)
                self._stage(key, default)
