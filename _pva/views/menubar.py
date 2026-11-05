"""``build_menus``: the main window's menu bar (SCHEMA, "GUI surfaces").

Moved out of ``app.py`` (the app.py line-budget test,
``test_app_line_count_stays_under_budget`` -- adding the Macros menu
needed the room): the File / Edit / Nodes / Groups / Favorites / View /
Macros / Help menus (Export ▸ under File), their cross-menu wiring, and the window-wide
``QShortcut``s (graph delete/evaluate/run, Auto execution toggle) and
the quick-add palette's own shortcut.  The Edit menu is the one wired here rather than in
``app.py`` too, per the same line-budget discipline.  The View menu
is the one exception living in its own module (``views/view_menu.py``)
rather than ``menus.py``, to avoid a circular import (``pane_docks.py``
imports ``menus.action_enablement``).
``build_menus`` is a free function over ``window`` (a real
``PvaMainWindow``) rather than a method, so it stays a plain,
un-inherited assembly step -- exactly the shape ``_build_menus`` had
before the move, just relocated.

:func:`on_main_plotter_changed` is the same line-budget move applied
to ``GraphModel.mainPlotterChanged``'s
window-level handler -- a plain function over ``window`` rather than a
``PvaMainWindow`` method, wired here for the same reason the rest of
this module exists.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QApplication

from ..base.paths import pva_home
from ..base.registries import NODE_REGISTRY
from .branding import DOCS_URL, FEEDBACK_URL, TEMPLATES_URL
from .capture_ui import ExportMenu
from .datafiles_ui import DatafileDownloadUI
from .favorites_ui import FavoritesMenu, on_palette_accepted
from .feature_toggle import install_feature_toggle
from .keymap import key_sequences
from .macro_ui import MacrosMenu
from . import menus
from .menus import (
    EditMenu,
    FileMenu,
    GroupsMenu,
    HelpMenu,
    build_add_menu,
    groups_snapshot,
)
from .palette import QuickAddPalette
from .session_ui import SessionFiles
from .style_refresh import refresh_style
from .view_menu import ViewMenu
from .view_recall import install_view_recall

if TYPE_CHECKING:
    from ..app import PvaMainWindow

__all__ = ["build_menus", "on_main_plotter_changed"]


def _open_link(window: PvaMainWindow, url: str) -> None:
    """Open ``url`` in the system browser and log the outcome."""
    if menus.open_external_url(url):
        window._log("help", f"opened {url}")
    else:
        window._log("help", f"could not open {url}", ok=False)


def _open_pva_home(window: PvaMainWindow) -> None:
    """Open the PVA home folder (created if missing) in the system file
    browser and log the outcome."""
    home = pva_home()
    home.mkdir(parents=True, exist_ok=True)
    if menus.open_external_url(home.as_uri()):
        window._log("file", f"opened {home}")
    else:
        window._log("file", f"could not open {home}", ok=False)


def on_main_plotter_changed(window: PvaMainWindow, node_id: int) -> None:
    """``GraphModel.mainPlotterChanged``'s window-level handler:
    invalidate the promoted Plotter's settings-seen cache entry first
    (:meth:`~_pva.
    controllers.viewport.ViewportController.invalidate_settings` --
    otherwise a settings tuple unchanged since it was last applied to
    a *different* viewport instance would make the re-apply below a
    silent no-op, ``set_frame`` included), then reconcile the extra-
    Plotter docks (the old main gains one, the new main's own dock, if
    it had one, drops), re-apply the new main's settings to the fixed
    main viewport (``set_frame`` runs through the ordinary
    ``apply_plotter_settings`` path when the frames differ), and only
    *then* rebind the Camera tab.

    The tab's own ``mainPlotterChanged``
    self-subscription (``CameraTab.__init__``/``set_graph_model``)
    fires in Qt connection order -- registered in ``_build_pane_docks``,
    strictly *before* this function is even connected in
    ``_build_menus`` -- so relying on it alone rebound the tab before
    ``sync()``/``_apply_main_plotter_settings`` ran: a promoted RTP
    Plotter read back through a stale ``"cartesian"`` observer, and a
    demoted old main resolved to no dock at all (not created yet).
    This call, explicit and last, is now the one that matters; the
    self-subscription stays only for the combo's own "(main)"
    relabel/re-sort, and is idempotent to run twice (the identity guard
    and the ``frame != self._camera.frame`` branch both no-op the
    second time nothing has changed).  Never rely on connection order.
    """
    window.core.viewport_ctrl.invalidate_settings(node_id)
    window.viewport_manager.sync()
    window._apply_main_plotter_settings()
    window.pane_docks.camera_tab.refresh_binding()


def build_menus(window: PvaMainWindow) -> None:
    """Build and wire the main window's whole menu bar."""
    bar = window.menuBar()
    window.export_menu = ExportMenu.for_window(window)
    window.file_menu = FileMenu(window, export_menu=window.export_menu)
    bar.addMenu(window.file_menu)
    window.session_files = SessionFiles(window, window.core.session, log=window._log)
    window.session_files.before_replace = window.core.worker.supersede
    window.session_files.on_setting_applied = window.pane_docks.on_setting_applied
    window.session_files.connect_menu(window.file_menu)
    canvas_tab = window.pane_docks.canvas_tab
    canvas_tab.reloadRequested.connect(window.session_files.reload_session)
    canvas_tab.settingsRequested.connect(window.session_files.open_settings)

    def _on_path_changed(path) -> None:
        window.file_menu.reload_action.setEnabled(path is not None)
        canvas_tab.set_reload_enabled(path is not None)

    window.session_files.on_path_changed = _on_path_changed
    window.file_menu.browseTemplatesRequested.connect(
        partial(_open_link, window, TEMPLATES_URL)
    )
    window.file_menu.pvaHomeRequested.connect(partial(_open_pva_home, window))
    window.session_files.update_title()
    window.datafile_download = DatafileDownloadUI(
        window, window.file_menu, log=window._log
    )
    app = QApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(window.datafile_download.shutdown)

    window.edit_menu = EditMenu(window.core.history, window)
    bar.addMenu(window.edit_menu)
    window.parameter_pane.editEnded.connect(window.core.history.end_coalesce)

    window.add_menu = build_add_menu(NODE_REGISTRY, window._on_add_node, window)
    bar.addMenu(window.add_menu)
    window.groups_menu = GroupsMenu(window)
    window.groups_menu.groupRequested.connect(
        lambda: window._on_graph_action("group")
    )
    window.groups_menu.ungroupRequested.connect(
        lambda: window._on_graph_action("ungroup")
    )
    window.groups_menu.templateRequested.connect(window.core.editing.add_template)
    window.groups_menu.saveTemplateRequested.connect(
        window.core.editing.save_selection_as_template
    )
    window.groups_menu.on_error = window._template_error
    bar.addMenu(window.groups_menu)
    groups_provider = partial(groups_snapshot, window._template_error)
    window.favorites_menu = FavoritesMenu(
        window.favorites,
        NODE_REGISTRY,
        window._on_add_node,
        groups_provider=groups_provider,
        parent=window,
    )
    window.favorites_menu.templateRequested.connect(window.core.editing.add_template)
    window.favorites_menu.on_error = window._template_error
    bar.addMenu(window.favorites_menu)
    window.view_menu = ViewMenu(
        window.pane_docks,
        window.graph_view,
        on_font_scale_changed=lambda: refresh_style(window),
    )
    bar.addMenu(window.view_menu)
    window.macros_menu = MacrosMenu.for_window(window)
    bar.addMenu(window.macros_menu)
    window.help_menu = HelpMenu(window)
    window.help_menu.helpRequested.connect(partial(_open_link, window, DOCS_URL))
    window.help_menu.feedbackRequested.connect(partial(_open_link, window, FEEDBACK_URL))
    bar.addMenu(window.help_menu)
    # Installed after the macro key filter on purpose: the most recently
    # installed application filter runs first, so a bare-digit macro
    # never fires inside a viewport.
    install_view_recall(window)
    install_feature_toggle(window)
    for sequence in key_sequences("graph.delete"):
        shortcut = QShortcut(sequence, window.graph_view)
        shortcut.activated.connect(window._on_delete_selection)
    for sequence in key_sequences("graph.evaluate"):
        shortcut = QShortcut(sequence, window.graph_view)
        shortcut.activated.connect(lambda: window._on_graph_action("evaluate"))
    for sequence in key_sequences("graph.run"):
        shortcut = QShortcut(sequence, window.graph_view)
        shortcut.activated.connect(lambda: window._on_graph_action("run"))
    for sequence in key_sequences("graph.auto_execute"):
        shortcut = QShortcut(sequence, window.graph_view)
        shortcut.activated.connect(
            lambda: window.core.viewport_ctrl.set_auto_evaluate(
                not window.core.viewport_ctrl.auto_evaluate
            )
        )
    # The other half of the Nodes menu: everything the menu offers,
    # reachable by name (views/palette.py).
    window.quick_add = QuickAddPalette(
        NODE_REGISTRY,
        window,
        groups_provider=groups_provider,
        favorites=window.favorites,
    )
    window.quick_add.accepted.connect(partial(on_palette_accepted, window))
    window.pane_docks.canvas_tab.set_favorites(window.favorites)
    for sequence in key_sequences("palette.open"):
        shortcut = QShortcut(sequence, window)
        shortcut.activated.connect(window._open_palette)
    for sequence in key_sequences("graph.connect_menu"):
        shortcut = QShortcut(sequence, window)
        shortcut.activated.connect(window._open_connect_menu)
    window.core.graph_model.mainPlotterChanged.connect(
        partial(on_main_plotter_changed, window)
    )
