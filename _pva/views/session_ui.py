"""SessionFiles: the File menu's file-system half.

Split out of ``app.py`` alongside :class:`~_pva.views.menus.FileMenu`
and :class:`~_pva.views.settings.SettingsDialog` (app.py's line
budget): this module owns every *session* ``QFileDialog``
call (Open / Save / Save As -- :mod:`~_pva.views.capture_ui` owns its
own Screenshot As... dialog, SCHEMA "Capture"), the recents list
(:mod:`~_pva.base.recents`)
persistence, the main window's title (:func:`window_title`), one of the
app's three sanctioned modals (session discard, settings discard,
restart notice) -- the unsaved-*session*-changes Save/Discard/Cancel
prompt (:func:`ask_discard`) -- and the single live :class:`~_pva.views.
settings.SettingsDialog` instance (wired with ``on_style_applied``, so
a live-refreshable Style-page edit reaches the built window via
:func:`~_pva.views.style_refresh.refresh_style`).  Session
save/load/new-session orchestration itself stays in
:class:`~_pva.controllers.session.SessionController`;
:class:`SessionFiles` only decides *when* to call it and what to do
with the result -- :meth:`SessionFiles.save_project_template`
(File ▸ Save as Template…) prompts for a name
(:func:`~_pva.views.menus.ask_save_name`, which confirms before an
existing template file is replaced) then calls
:meth:`~_pva.controllers.session.SessionController.save` with
``as_copy=True``, leaving the live session's own path/title untouched.

:func:`ask_discard` is a **module attribute**, not a method, precisely
so tests can monkeypatch ``session_ui.ask_discard`` and stay headless
-- the real ``QMessageBox.exec()`` blocks on a live event loop.

:meth:`SessionFiles.new_from_template` (File ▸ New from
Template ▸) is New Session's sibling, not Open Session's: it prompts on
unsaved changes the same way, but loads the picked ``.pyv`` via
``SessionController.load(path, untitled=True)`` so the result behaves
like a brand-new, never-saved session (title stays "untitled", Open
Recent is left untouched) even though its content came from a file on
disk.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from ..base.features import sonification_enabled
from ..base.paths import ensure_dir, sessions_dir, templates_dir
from ..base.recents import (
    clear_recents as _clear_recents_file,
    load_recents,
    prune_missing,
    push_recent,
)
from ..base.session import EXTENSION
from ..base.settings import get_settings
from ..utils.typing import PathLike
from .about import AboutDialog
from .menus import FileMenu, ask_save_name
from .settings import SettingsDialog
from .style_refresh import refresh_plotter_theme, refresh_style

if TYPE_CHECKING:
    from ..controllers.session import SessionController

__all__ = ["window_title", "ask_discard", "SessionFiles"]


def window_title(path: PathLike | None, *, sonification: bool = False) -> str:
    """The main window's title: the session file's name, or
    ``"untitled"`` when no path is known (SCHEMA "GUI surfaces": the
    title shows the session file name or "untitled"), with a
    `` · Sonification`` suffix while the sonification feature is on."""
    name = Path(path).name if path is not None else "untitled"
    suffix = " · Sonification" if sonification else ""
    return f"PVA — {name}{suffix}"


def ask_discard(parent: QWidget | None) -> str:
    """One of the app's three sanctioned modals (SCHEMA "GUI surfaces":
    session discard, settings discard, restart notice): Save / Discard
    / Cancel over unsaved *session* changes, shown before New Session /
    Open Session / Open Recent would otherwise silently replace the
    graph.

    Returns
    -------
    str
        ``"save"``, ``"discard"``, or ``"cancel"``.
    """
    box = QMessageBox(parent)
    box.setWindowTitle("Unsaved Changes")
    box.setText("This session has unsaved changes.")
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


class SessionFiles(QObject):
    """Owns the File menu's file-system side: dialogs, recents, the
    window title, the unsaved-changes prompt, and the Settings and About
    windows (each a single live instance).

    Parameters
    ----------
    window : QWidget
        The main window -- ``setWindowTitle`` target and the parent for
        every dialog this class opens.
    session : SessionController
        The save/load/new-session/unsaved-tracking orchestrator.
    log : callable, optional
        ``log(source, message, ok)``, routed to the terminal by the
        caller (``app.py``'s ``PvaMainWindow._log``); defaults to a
        no-op.
    recents_path : path-like, optional
        Override :func:`~_pva.base.recents.recents_path` (tests).
    parent : QObject, optional

    Attributes
    ----------
    before_replace : callable, optional
        Called with no arguments immediately before New Session / New
        from Template / Open Session / Open Recent actually replaces
        the graph -- the assembly injects ``core.worker.supersede``
        (a pass already queued on the *old* graph must never race
        the swap).
    """

    def __init__(
        self,
        window: QWidget,
        session: SessionController,
        *,
        log: Callable[[str, str, bool], None] | None = None,
        recents_path: PathLike | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self.session = session
        self._log = log if log is not None else (lambda source, message, ok: None)
        self._recents_path = recents_path
        self.before_replace: Callable[[], None] | None = None
        self._settings_dialog: SettingsDialog | None = None
        self._about_dialog: AboutDialog | None = None
        #: Called with ``(key, value)`` for every setting the dialog
        #: applies (:meth:`open_settings` wires the dialog's own
        #: ``settingApplied``) -- the assembly injects ``self.
        #: pane_docks.on_setting_applied`` so a live ``units.angle``/
        #: ``units.length`` edit reaches the built window immediately.
        #: ``None`` (default) is a no-op.
        self.on_setting_applied: Callable[[str, object], None] | None = None
        #: Called with the session's current path (or ``None``) after
        #: every title refresh -- drives the Reload controls' enablement.
        self.on_path_changed: Callable[[Path | None], None] | None = None

    # -- wiring --------------------------------------------------------------

    def connect_menu(self, menu: FileMenu) -> None:
        """Wire ``menu``'s signals to this instance and its Open Recent
        submenu to :meth:`recents`."""
        menu.recents_provider = self.recents
        menu.newRequested.connect(self.new_session)
        menu.newFromTemplateRequested.connect(self.new_from_template)
        menu.openRequested.connect(self.open_session)
        menu.openRecentRequested.connect(self.open_recent)
        menu.reloadRequested.connect(self.reload_session)
        menu.saveRequested.connect(self.save_session)
        menu.saveAsRequested.connect(self.save_session_as)
        menu.saveTemplateRequested.connect(self.save_project_template)
        menu.clearRecentRequested.connect(self.clear_recents)
        menu.settingsRequested.connect(self.open_settings)
        menu.aboutRequested.connect(self.open_about)

    # -- recents ---------------------------------------------------------------

    def recents(self) -> list[str]:
        """The recents list, pruned of paths that no longer exist
        (:func:`~_pva.base.recents.prune_missing`) -- the File menu's
        Open Recent submenu calls this on every ``aboutToShow``."""
        return prune_missing(load_recents(self._recents_path))

    def clear_recents(self) -> None:
        """Clear Recent: empties the persisted list."""
        _clear_recents_file(self._recents_path)

    # -- unsaved-changes prompt ------------------------------------------------

    def _confirm_discard(self) -> bool:
        """True iff it is safe to replace the graph right now.

        Prompts (:func:`ask_discard`) only when
        :meth:`~_pva.controllers.session.SessionController.is_modified`
        is true -- one of the app's three sanctioned modals (session
        discard, settings discard, restart notice).  Save runs the
        save flow (falling through to Save As when no path is known
        yet) and proceeds only if it actually succeeded; Cancel aborts;
        Discard proceeds without saving.
        """
        if not self.session.is_modified():
            return True
        choice = ask_discard(self._window)
        if choice == "cancel":
            return False
        if choice == "discard":
            return True
        return self.save_session() is not None

    # -- session actions ---------------------------------------------------

    def new_session(self) -> None:
        """New Session: prompts on unsaved changes, then replaces the
        graph with a fresh, empty one."""
        if not self._confirm_discard():
            return
        if self.before_replace is not None:
            self.before_replace()
        self.session.new_session()
        self.update_title()

    def new_from_template(self, path: str) -> None:
        """File ▸ New from Template ▸ <entry>: prompts on unsaved
        changes, then loads ``path`` as a fresh, untitled session
        (:meth:`~_pva.controllers.session.SessionController.load` with
        ``untitled=True``) -- unlike Open Session/Open Recent, the
        loaded file never joins Open Recent (it is a template, not
        *this session's own file*); a failed load is reported by
        ``session.load`` itself (guarded, terminal-pane failure) and
        otherwise silent here."""
        if not self._confirm_discard():
            return
        if self.before_replace is not None:
            self.before_replace()
        self.session.load(path, untitled=True)
        self.update_title()

    def open_session(self) -> None:
        """Open Session…: prompts on unsaved changes, then a file
        dialog; a canceled dialog is a no-op."""
        if not self._confirm_discard():
            return
        start_dir = str(ensure_dir(sessions_dir()))
        path, _filter = QFileDialog.getOpenFileName(
            self._window, "Open Session", start_dir, "PVA sessions (*.pyv)"
        )
        if not path:
            return
        self._open(path)

    def open_recent(self, path: str) -> None:
        """Open Recent ▸ <entry>: prompts on unsaved changes, then
        loads ``path`` directly (no dialog)."""
        if not self._confirm_discard():
            return
        self._open(path)

    def reload_session(self) -> None:
        """Reload Session: re-read the current session file.

        A no-op (logged) without a file.  With ``editing.confirm_reload``
        on, unsaved changes get the Save / Discard / Cancel prompt first.
        """
        path = self.session.current_path
        if path is None:
            self._log("session", "no session file to reload", False)
            return
        if get_settings()["editing.confirm_reload"] and not self._confirm_discard():
            return
        self._open(path)

    def _open(self, path: PathLike) -> None:
        if self.before_replace is not None:
            self.before_replace()
        loaded = self.session.load(path)
        if loaded is not None:
            push_recent(str(path), self._recents_path)
        self.update_title()

    def save_session(self) -> Path | None:
        """Save Session: saves to
        :attr:`~_pva.controllers.session.SessionController.current_path`
        when known, else falls through to :meth:`save_session_as`."""
        if self.session.current_path is not None:
            return self._save_to(self.session.current_path)
        return self.save_session_as()

    def save_session_as(self) -> Path | None:
        """Save Session As…: always prompts for a path; a canceled
        dialog returns ``None``."""
        start_dir = str(ensure_dir(sessions_dir()))
        path, _filter = QFileDialog.getSaveFileName(
            self._window, "Save Session As", start_dir, "PVA sessions (*.pyv)"
        )
        if not path:
            return None
        return self._save_to(path)

    def _save_to(self, path: PathLike) -> Path | None:
        written = self.session.save(path)
        if written is not None:
            push_recent(str(written), self._recents_path)
            self.update_title()
        return written

    def save_project_template(self) -> Path | None:
        """File ▸ Save as Template…: prompt for a name, then write the
        live session, unchanged (:meth:`~_pva.controllers.session.
        SessionController.save` with ``as_copy=True``), to
        ``<templates_dir>/<name>.pyv`` -- picked up by File ▸ New from
        Template ▸ Saved on its next ``aboutToShow``.

        A blank/canceled name is a no-op; an existing file of the same
        name is replaced only after :func:`~_pva.views.menus.
        confirm_replace` (a declined replace re-prompts for the name).
        """
        name = ask_save_name(
            self._window, "Save as Template", self._project_template_path, "template"
        )
        if name is None:
            return None
        ensure_dir(templates_dir())
        return self.session.save(self._project_template_path(name), as_copy=True)

    @staticmethod
    def _project_template_path(name: str) -> Path:
        """``<templates_dir>/<name>.pyv`` -- the file "Save as
        Template…" writes for ``name``."""
        return templates_dir() / f"{name}{EXTENSION}"

    # -- title -----------------------------------------------------------------

    def update_title(self) -> None:
        """Re-render the main window's title from
        :attr:`~_pva.controllers.session.SessionController.current_path`,
        with the sonification suffix while that feature is on."""
        self._window.setWindowTitle(
            window_title(
                self.session.current_path, sonification=sonification_enabled()
            )
        )
        if self.on_path_changed is not None:
            self.on_path_changed(self.session.current_path)

    # -- settings --------------------------------------------------------------

    def open_settings(self) -> None:
        """Open the Settings window: a single live instance (raised, not
        duplicated, on a repeat request)."""
        if self._settings_dialog is not None:
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        dialog = SettingsDialog(
            log=lambda message, ok: self._log("settings", message, ok),
            on_style_applied=lambda: refresh_style(self._window),
            on_plotter_applied=lambda: refresh_plotter_theme(self._window),
            favorites=getattr(self._window, "favorites", None),
            parent=self._window,
        )
        dialog.settingApplied.connect(self._on_setting_applied)
        dialog.destroyed.connect(self._on_settings_dialog_destroyed)
        self._settings_dialog = dialog
        dialog.show()

    def _on_setting_applied(self, key: str, value: object) -> None:
        if self.on_setting_applied is not None:
            self.on_setting_applied(key, value)

    def _on_settings_dialog_destroyed(self, *_args: object) -> None:
        # WA_DeleteOnClose + single-instance: clear the reference on
        # `destroyed` (fires regardless of how the window closed),
        # never `finished` (not reliably emitted for every close path).
        self._settings_dialog = None

    def open_about(self) -> None:
        """Open the About window: a single live instance (raised, not
        duplicated, on a repeat request)."""
        if self._about_dialog is not None:
            self._about_dialog.raise_()
            self._about_dialog.activateWindow()
            return
        dialog = AboutDialog(parent=self._window)
        dialog.destroyed.connect(self._on_about_dialog_destroyed)
        self._about_dialog = dialog
        dialog.show()

    def _on_about_dialog_destroyed(self, *_args: object) -> None:
        self._about_dialog = None

    def confirm_settings_close(self) -> bool:
        """Whether it is safe to quit the app right now: ``True`` with
        no live dialog (nothing can be pending once the dialog is gone)
        or when the dialog itself reports nothing pending; otherwise
        defers to the dialog's own :meth:`~_pva.views.settings.
        SettingsDialog.confirm_close` with ``notify=False`` -- the same
        Save/Discard/Cancel decision the dialog's own ``closeEvent``
        uses (so the two can never diverge in *how* pending edits are
        resolved), but without the restart notice: the app is quitting,
        so a "needs a restart" reminder is pointless.

        A stale reference (the dialog already destroyed but this
        object's ``destroyed`` callback has not yet run) is treated as
        nothing pending.
        """
        dialog = self._settings_dialog
        if dialog is None:
            return True
        with contextlib.suppress(RuntimeError):
            return dialog.confirm_close(notify=False) if dialog.has_pending() else True
        return True

    # -- app shutdown --------------------------------------------------------

    def shutdown(
        self,
        core: Any,
        viewport: Any,
        *,
        on_quit: Callable[[], object] | None = None,
    ) -> bool:
        """The app's ``closeEvent`` body (moved out of ``app.py`` for
        its line budget): the pending-settings guard
        (:meth:`confirm_settings_close`) first, then ``on_quit`` (if
        given), then worker/plotter teardown.

        Parameters
        ----------
        core : PvaCore
            ``app.py``'s widget-free half -- :meth:`~_pva.app.PvaCore.
            shutdown` stops the worker and disposes every node.
        viewport : PlotViewport
            The main viewport -- its plotter is closed best-effort.
        on_quit : callable, optional
            Called with no arguments once the guard has passed, before
            ``core.shutdown()`` -- the assembly passes
            ``self.pane_docks.prepare_quit``, which saves the pane
            layout (it does not also arm a close guard --
            ``PaneDock``/``ViewportDock`` close events always accept and queue a
            return-to-tabs instead, so no arming step is needed for
            quitting to proceed cleanly). Any exception it raises is
            swallowed (best-effort, like the viewport teardown below) --
            a layout-save failure must never block quitting.

        Returns
        -------
        bool
            ``False`` when the guard refuses (the caller must
            ``event.ignore()`` and leave the window open); ``True``
            once teardown has run.
        """
        if not self.confirm_settings_close():
            return False
        if on_quit is not None:
            with contextlib.suppress(Exception):
                on_quit()
        core.shutdown()
        with contextlib.suppress(Exception):  # best-effort teardown
            viewport.plotter.close()
        return True
