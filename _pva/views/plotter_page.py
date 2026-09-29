"""The Settings window's Plotter page: a curated, live-editable subset
of the pyvista theme pyvisual loads into ``pv.global_theme`` (SCHEMA §
Global settings, Plotter).

:class:`PlotterPage` is a near-clone of ``views/style_page.py``'s
:class:`~_pva.views.style_page.StylePage` over
:data:`~_pva.base.plotter_theme.PLOTTER_SPECS`: one :class:`QTabWidget`
tab per :data:`~_pva.base.plotter_theme.PLOTTER_TABS`, one
:class:`QFormLayout` row per spec.  Every curated field's
:class:`~_pva.base.settings.SettingKind` (INT, FLOAT, CHOICE, BOOL,
COLOR, COLORMAP) already has an editor in
:func:`~_pva.views.settings.make_setting_editor`, so -- unlike the
Style page's COLOR/BOOL specials -- no local per-kind branch is needed
here.

Every field commits into a **pending** buffer, not the live pyvista
theme: :meth:`PlotterPage._stage` validates through
:func:`~_pva.base.plotter_theme.validate_plotter_value` and stages the
value (or shows an inline error and re-syncs the editor); nothing is
written until the caller (``views/settings.py``'s ``SettingsDialog``)
calls :meth:`PlotterPage.apply_pending` -- one
:func:`~_pva.base.plotter_theme.set_plotter_value` per staged key, one
:func:`~_pva.base.plotter_theme.save_plotter_theme`, then the injected
``on_theme_applied`` hook, unconditionally (every curated field applies
live -- there is no restart-only field on this page, unlike the Style
page).

The page imports pyvista only through ``base/plotter_theme.py``'s own
calls, made at construction time (the Settings window opens long after
the splash, so there is no pre-splash cost to protect here)."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFormLayout, QLabel, QTabWidget, QVBoxLayout, QWidget

from ..base.errors import ValidationError
from ..base.plotter_theme import (
    PLOTTER_SPECS,
    PLOTTER_TAB_OF,
    PLOTTER_TABS,
    plotter_default,
    plotter_value,
    save_plotter_theme,
    set_plotter_value,
    validate_plotter_value,
)
from ..base.settings import SettingSpec
from .settings import make_setting_editor
from .style import apply_form_spacing, apply_pane_margins

__all__ = ["PlotterPage"]


class PlotterPage(QWidget):
    """The Settings window's Plotter section: one tab per
    :data:`~_pva.base.plotter_theme.PLOTTER_TABS`, one row per
    :data:`~_pva.base.plotter_theme.PLOTTER_SPECS` entry, every field
    staging its edit (:meth:`_stage`) rather than writing it
    immediately -- :meth:`apply_pending` (Save) is what actually calls
    :func:`~_pva.base.plotter_theme.set_plotter_value`.

    Parameters
    ----------
    on_theme_applied : callable, optional
        ``on_theme_applied()`` -- called once from :meth:`apply_pending`
        whenever anything was pending, so the caller can push the edit
        into every live viewport and re-render every Plot
        (:func:`~_pva.views.style_refresh.refresh_plotter_theme`).
    log : callable, optional
        ``log(message, ok)`` -- routed to the terminal by the caller
        (``views/settings.py``'s ``SettingsDialog``, forwarding the
        same ``log`` it was given); defaults to a no-op so the page is
        constructible standalone.  Called with ``ok=False`` on a
        rejected staged edit, and once from :meth:`apply_pending`.
    parent : QWidget, optional

    Signals
    -------
    pendingChanged(bool)
        The pending map went empty <-> non-empty.
    """

    pendingChanged = Signal(bool)

    def __init__(
        self,
        on_theme_applied: Callable[[], None] | None = None,
        *,
        log: Callable[[str, bool], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_theme_applied = on_theme_applied
        self._log = log if log is not None else (lambda message, ok: None)
        self._editors: dict[str, tuple[QWidget, Callable[[Any], None]]] = {}
        self._error_labels: dict[str, QLabel] = {}
        self._pending: dict[str, Any] = {}

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        self._tabs = QTabWidget(self)
        layout.addWidget(self._tabs)

        forms: dict[str, QFormLayout] = {}
        for tab_name in PLOTTER_TABS:
            page = QWidget(self._tabs)
            form = QFormLayout(page)
            apply_pane_margins(form)
            apply_form_spacing(form)
            self._tabs.addTab(page, tab_name)
            forms[tab_name] = form
        for spec in PLOTTER_SPECS:
            forms[PLOTTER_TAB_OF[spec.key]].addRow(spec.label, self._build_row(spec))

    # -- row / editor construction --------------------------------------------

    def _build_row(self, spec: SettingSpec) -> QWidget:
        key = spec.key
        container = QWidget(self)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)

        widget, setter = make_setting_editor(
            spec, plotter_value(key), partial(self._stage, key)
        )
        widget.setToolTip(spec.doc)
        self._editors[key] = (widget, setter)
        outer.addWidget(widget)

        error = QLabel("", container)
        error.setProperty("role", "error")
        error.setWordWrap(True)
        error.setVisible(False)
        self._error_labels[key] = error
        outer.addWidget(error)
        return container

    # -- pending model ------------------------------------------------------

    def _show_error(self, key: str, message: str | None) -> None:
        label = self._error_labels.get(key)
        if label is None:
            return
        label.setText(message or "")
        label.setVisible(message is not None)

    def has_pending(self) -> bool:
        """Whether any field on this page has a staged, unsaved edit."""
        return bool(self._pending)

    def _stage(self, key: str, value: Any) -> bool:
        """Validate ``value`` for ``key`` and stage it (or show an
        inline error and re-sync the editor) -- never writes.

        Returns
        -------
        bool
            ``True`` if the value validated (whether it ended up
            pending or matched the live value and was dropped);
            ``False`` on a rejected edit.
        """
        try:
            validate_plotter_value(key, value)
        except ValidationError as exc:
            old = self._pending.get(key, plotter_value(key))
            editor = self._editors.get(key)
            if editor is not None:
                editor[1](old)
            self._show_error(key, str(exc))
            self._log(f"{key}: {exc}", False)
            return False
        self._show_error(key, None)
        had_pending = bool(self._pending)
        if value == plotter_value(key):
            self._pending.pop(key, None)
        else:
            self._pending[key] = value
        now_pending = bool(self._pending)
        if had_pending != now_pending:
            self.pendingChanged.emit(now_pending)
        return True

    def discard_pending(self) -> None:
        """Drop every staged edit, re-syncing each editor back to its
        live value; writes nothing."""
        for key in list(self._pending):
            editor = self._editors.get(key)
            if editor is not None:
                editor[1](plotter_value(key))
            self._show_error(key, None)
        if self._pending:
            self._pending.clear()
            self.pendingChanged.emit(False)

    def apply_pending(self) -> bool:
        """Write every staged edit and persist once.

        Returns
        -------
        bool
            ``True`` when there was anything pending (``False``
            otherwise, calling nothing).  Calls the injected
            ``on_theme_applied`` hook exactly once, unconditionally --
            every curated field applies live, so there is no
            restart-only key to hold it back (unlike the Style page).
        """
        if not self._pending:
            return False
        for key, value in self._pending.items():
            set_plotter_value(key, value)
        save_plotter_theme()
        count = len(self._pending)
        self._pending.clear()
        self.pendingChanged.emit(False)
        self._log(f"plotter theme saved: {count} change(s)", True)
        if self._on_theme_applied is not None:
            self._on_theme_applied()
        return True

    def restore_defaults(self) -> None:
        """Stage every curated key back to its shipped pyvisual
        default whenever the **effective** value (``_pending.get(key,
        plotter_value(key))``) differs from it (editors re-synced
        immediately); nothing is written until :meth:`apply_pending`
        (Save).

        Diffs against the effective value, not the live value alone --
        otherwise an already-staged non-default edit would survive
        Restore Defaults unnoticed (mirrors ``views/style_page.py``'s
        ``StylePage.restore_defaults``)."""
        for spec in PLOTTER_SPECS:
            key = spec.key
            default = plotter_default(key)
            effective = self._pending.get(key, plotter_value(key))
            if effective != default:
                editor = self._editors.get(key)
                if editor is not None:
                    editor[1](default)
                self._stage(key, default)
