"""ExportMenu: the File ▸ Export submenu's Qt half (SCHEMA, "Capture", "Animations").

Mirrors :class:`~_pva.views.session_ui.SessionFiles`' injection style
(the app wires callables in, this module never reaches into ``app.py``
or the controllers directly) and is itself the ``QMenu``, like
:class:`~_pva.views.menus.GroupsMenu` -- there is no separate "build
the menu" free function here.

Pyvista-free at import time: the injected ``viewport_for_plotter``/
``current_plotter_id``/``main_plotter_id`` callables are the only way
this module's screenshot actions ever touch a live viewport, so this
module never imports ``_pva.app`` or pyvista at module level.  The one
exception is :meth:`ExportMenu.open_animate_editor`, which imports
:class:`~_pva.views.animate_ui.AnimateEditor` (pulls in pyvista
transitively through ``controllers/animate.py`` -> ``base/plot3d.py``)
lazily, inside the method itself, so constructing a bare
:class:`ExportMenu` -- and every screenshot action -- stays exactly as
cheap and pyvista-free as before.  "Screenshot" saves immediately
to the resolved screenshots folder under a timestamped name; "Screenshot
As…" and "Save as HTML…" are the two dialogs this module owns
(:mod:`~_pva.views.session_ui` owns every *session* file dialog, not
these); the latter writes the resolved viewport's scene as a standalone
vtk.js page (:mod:`~_pva.base.html_export`). Every screenshot outcome -- success, a missing/dead
viewport, an uncreatable folder, or a raised screenshot error -- logs
one line to the Terminal pane; none of them ever raises or pops a
modal.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QFileDialog, QMenu, QWidget

from ..base.capture import (
    CAPTURE_STEM,
    capture_directory,
    capture_filename,
    screenshot_kwargs,
)
from ..base.paths import ensure_dir
from ..base.settings import Settings, get_settings
from .keymap import apply_shortcut

if TYPE_CHECKING:
    from ..app import PvaMainWindow
    from ..base.camera_views import CameraViews
    from ..controllers.animate import AnimateController
    from ..models.graph import GraphModel
    from .animate_ui import AnimateEditor

__all__ = ["ExportMenu"]


class _Screenshottable(Protocol):
    """The two methods this module needs from a live viewport --
    :meth:`~_pva.views.viewport.PlotViewport.screenshot`'s and
    :meth:`~_pva.views.viewport.PlotViewport.export_html`'s shapes,
    duck-typed so this module never imports the (pyvista-pulling)
    viewport module."""

    def screenshot(
        self,
        path: Path,
        *,
        scale: int | None = None,
        transparent_background: bool | None = None,
    ) -> Path: ...

    def export_html(self, path: Path, *, title: str | None = None) -> Path: ...


class ExportMenu(QMenu):
    """The Export submenu of File (SCHEMA, "Capture"): Screenshot /
    Screenshot As… / Save as HTML… / Animate… / Media Folder.

    Parameters
    ----------
    window : QWidget
        The main window -- only used as the dialog parent for Screenshot
        As… (not forwarded as this ``QMenu``'s own Qt parent,
        so a plain stand-in works for :meth:`for_window`'s own tests).
    current_plotter_id : callable
        ``() -> int | None`` -- the Camera tab's currently selected
        Plotter id, or ``None`` when nothing is selected there.
    viewport_for_plotter : callable
        ``(plotter_id) -> viewport | None`` -- the injected viewport
        resolver (``ViewportController.viewport_for_plotter``).
    main_plotter_id : callable
        ``() -> int | None`` -- the live graph's main Plotter id; a
        callable (not a captured value) since a session load replaces
        the whole ``GraphModel``.
    settings : Settings, optional
        Defaults to the process-wide :func:`~_pva.base.settings.
        get_settings` singleton.
    log : callable, optional
        ``log(source, message, ok)``, routed to the Terminal pane by
        the caller (``app.py``'s ``PvaMainWindow._log``); defaults to a
        no-op.
    camera_views : CameraViews, optional
        The saved-views store forwarded to the Animate editor's Camera
        selector.
    """

    def __init__(
        self,
        window: QWidget,
        *,
        current_plotter_id: Callable[[], int | None],
        viewport_for_plotter: Callable[[int], _Screenshottable | None],
        main_plotter_id: Callable[[], int | None],
        settings: Settings | None = None,
        log: Callable[[str, str, bool], None] | None = None,
        animate: AnimateController | None = None,
        graph_model: Callable[[], GraphModel] | None = None,
        camera_views: CameraViews | None = None,
    ) -> None:
        # Not forwarded as this QMenu's own Qt parent -- the File menu
        # adds this submenu via ``FileMenu(export_menu=)``, and
        # ``QMenu.addMenu`` does not reparent, so ``window.export_menu``
        # (``views/menubar.py``) is the reference that keeps it alive;
        # ``window`` is kept only as the
        # dialog parent for Screenshot As… and the Animate
        # editor's parent, so ``for_window`` stays testable against a
        # bare stand-in.
        super().__init__("Export")
        self._window = window
        self._current_plotter_id = current_plotter_id
        self._viewport_for_plotter = viewport_for_plotter
        self._main_plotter_id = main_plotter_id
        self._settings = settings if settings is not None else get_settings()
        self._log = log if log is not None else (lambda source, message, ok: None)
        self._animate = animate
        self._graph_model = graph_model
        self._camera_views = camera_views
        self._animate_editor: AnimateEditor | None = None

        capture_action = QAction("Screenshot", self)
        apply_shortcut(capture_action, "capture.viewport")
        capture_action.triggered.connect(lambda *_a: self.capture_viewport())
        self.addAction(capture_action)

        capture_as_action = QAction("Screenshot As…", self)
        apply_shortcut(capture_as_action, "capture.viewport_as")
        capture_as_action.triggered.connect(lambda *_a: self.capture_viewport_as())
        self.addAction(capture_as_action)

        html_as_action = QAction("Save as HTML…", self)
        html_as_action.triggered.connect(lambda *_a: self.save_html_as())
        self.addAction(html_as_action)

        animate_action = QAction("Animate…", self)
        apply_shortcut(animate_action, "capture.animate")
        animate_action.triggered.connect(lambda *_a: self.open_animate_editor())
        self.addAction(animate_action)

        self.addSeparator()

        open_folder_action = QAction("Media Folder", self)
        open_folder_action.triggered.connect(lambda *_a: self.open_screenshots_folder())
        self.addAction(open_folder_action)

    @classmethod
    def for_window(cls, window: PvaMainWindow) -> ExportMenu:
        """Build an :class:`ExportMenu` wired to a real
        :class:`~_pva.app.PvaMainWindow` -- the one production call
        site (``app.py``'s ``_build_menus``)."""
        return cls(
            window,
            current_plotter_id=window.camera_tab.plotter_combo.currentData,
            viewport_for_plotter=window.core.viewport_ctrl.viewport_for_plotter,
            main_plotter_id=lambda: window.core.graph_model.base.main_plotter_id,
            log=window._log,
            animate=window.core.animate,
            graph_model=lambda: window.core.graph_model,
            camera_views=getattr(window, "camera_views", None),
        )

    # -- viewport resolution -------------------------------------------------

    def resolve_viewport(self) -> tuple[int | None, _Screenshottable | None]:
        """The Plotter id / viewport an Export action should act on:
        the Camera tab combo's current selection, falling back to the
        main Plotter when nothing is selected there."""
        pid = self._current_plotter_id()
        if pid is None:
            pid = self._main_plotter_id()
        if pid is None:
            return None, None
        return pid, self._viewport_for_plotter(pid)

    # -- actions ---------------------------------------------------------

    def capture_viewport(self) -> Path | None:
        """Save immediately to the resolved screenshots folder under a
        timestamped name; logs the saved path, or why it could not be
        saved, to the Terminal pane."""
        pid, viewport = self.resolve_viewport()
        if pid is None:
            self._log("capture", "no Plotter to capture", False)
            return None
        if viewport is None:
            self._log("capture", f"Plotter {pid} has no live viewport", False)
            return None
        directory = capture_directory(self._settings)
        try:
            ensure_dir(directory)
        except OSError as exc:
            self._log("capture", f"cannot create {directory}: {exc}", False)
            return None
        path = capture_filename(directory, stem=CAPTURE_STEM)
        return self._capture_to(viewport, path)

    def capture_viewport_as(self) -> Path | None:
        """Prompt for a save path (starting in the resolved screenshots
        folder, defaulting to the same timestamped name
        :meth:`capture_viewport` would use); a canceled dialog is
        silent (no log line). Resolved first -- a missing viewport
        logs and never opens the dialog at all."""
        pid, viewport = self.resolve_viewport()
        if pid is None:
            self._log("capture", "no Plotter to capture", False)
            return None
        if viewport is None:
            self._log("capture", f"Plotter {pid} has no live viewport", False)
            return None
        directory = capture_directory(self._settings)
        default_name = capture_filename(directory, stem=CAPTURE_STEM).name
        path_str, _filter = QFileDialog.getSaveFileName(
            self._window,
            "Screenshot As",
            str(directory / default_name),
            "PNG images (*.png)",
        )
        if not path_str:
            return None
        return self._capture_to(viewport, Path(path_str))

    def save_html_as(self) -> Path | None:
        """Prompt for a save path (starting in the resolved screenshots
        folder, defaulting to the timestamped name
        :meth:`capture_viewport` would use with an ``.html`` suffix) and
        write the resolved viewport's scene as a standalone HTML page
        (:meth:`~_pva.views.viewport.PlotViewport.export_html`); the
        page's title is the Plotter node's title when a graph is wired
        in.  A canceled dialog is silent (no log line); a missing
        viewport logs and never opens the dialog at all -- the same
        shape as :meth:`capture_viewport_as`."""
        pid, viewport = self.resolve_viewport()
        if pid is None:
            self._log("capture", "no Plotter to export", False)
            return None
        if viewport is None:
            self._log("capture", f"Plotter {pid} has no live viewport", False)
            return None
        directory = capture_directory(self._settings)
        default_name = capture_filename(
            directory, stem=CAPTURE_STEM, suffix=".html"
        ).name
        path_str, _filter = QFileDialog.getSaveFileName(
            self._window,
            "Save as HTML",
            str(directory / default_name),
            "HTML pages (*.html)",
        )
        if not path_str:
            return None
        return self._export_html_to(
            viewport, Path(path_str), title=self._plotter_title(pid)
        )

    def _plotter_title(self, pid: int) -> str | None:
        """The Plotter node's title for the page's ``<title>``, or
        ``None`` without a wired graph (a bare screenshot-only
        construction) or for an id the graph no longer knows."""
        if self._graph_model is None:
            return None
        try:
            return str(self._graph_model().base.node(pid).title)
        except Exception:  # a stale id or a stand-in graph: untitled page
            return None

    def open_screenshots_folder(self) -> None:
        """Create (if needed) and open the resolved screenshots folder
        in the platform file browser."""
        directory = ensure_dir(capture_directory(self._settings))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    # -- Animate editor lifecycle (SCHEMA, "Animations") ---------------------

    def open_animate_editor(self) -> AnimateEditor | None:
        """Open the single live :class:`~_pva.views.animate_ui.
        AnimateEditor`, or raise it if already open.

        ``None`` (logged, no window opened) when this menu was built
        without an ``animate`` controller / ``graph_model`` (a bare
        screenshot-only construction, e.g. in a test)."""
        if self._animate_editor is not None:
            self._animate_editor.raise_()
            self._animate_editor.activateWindow()
            return self._animate_editor
        if self._animate is None or self._graph_model is None:
            self._log("capture", "no Animate controller wired", False)
            return None
        from .animate_ui import AnimateEditor  # lazy: pulls in pyvista transitively

        editor = AnimateEditor(
            self._graph_model(),
            self._animate,
            main_plotter_id=self._main_plotter_id,
            viewport_for_plotter=self._viewport_for_plotter,
            camera_views=self._camera_views,
            parent=self._window,
        )
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.destroyed.connect(self._on_animate_editor_destroyed)
        self._animate_editor = editor
        editor.show()
        editor.raise_()
        editor.activateWindow()
        return editor

    def _on_animate_editor_destroyed(self, *_args: object) -> None:
        # `destroyed` (fires regardless of how the window closed), not
        # `finished`/`rejected` -- a stray click on the taskbar/dock
        # closing it must clear the reference too.
        self._animate_editor = None

    def rebind(self, fresh: GraphModel) -> None:
        """Repoint the open Animate editor (if any) at a fresh
        :class:`~_pva.models.graph.GraphModel` (session load)."""
        if self._animate_editor is not None:
            self._animate_editor.rebind(fresh)

    # -- shared write path -------------------------------------------------

    def _capture_to(self, viewport: _Screenshottable, path: Path) -> Path | None:
        try:
            viewport.screenshot(path, **screenshot_kwargs(self._settings))
        except Exception as exc:  # any failure logs to the Terminal, never raises
            self._log("capture", f"screenshot failed: {exc}", False)
            return None
        self._log("capture", f"saved {path}", True)
        return path

    def _export_html_to(
        self, viewport: _Screenshottable, path: Path, *, title: str | None
    ) -> Path | None:
        try:
            out = viewport.export_html(path, title=title)
        except Exception as exc:  # any failure logs to the Terminal, never raises
            self._log("capture", f"HTML export failed: {exc}", False)
            return None
        self._log("capture", f"saved {out}", True)
        return out
