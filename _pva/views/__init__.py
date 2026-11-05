"""The views layer: widgets only (SCHEMA, "Project layout").

Views render models and emit signals; they never mutate base directly
(all edits go through models) and never import base validation logic
(validator callables are injected by the controllers).

Modules
-------
- ``style`` -- the view-layer protocol: currency/port colors, edge
  styles, badge palette, feedback constants, type icons, item metrics.
- ``canvas`` -- the graph canvas: scene/view, node/Plotter/group and
  edge items, the evaluation-feedback animation.
- ``panes`` -- the parameter / terminal / metrics panes.
- ``editors`` -- the parameter pane's per-``ParamKind`` editor builders
  (``EDITOR_BUILDERS``).
- ``viewport`` -- the QtInteractor-backed Plot3d viewport.
- ``menus`` -- the File menu (New/Open/Open Recent ▸/Save/Save As/
  Download All Assets…/Settings…/About), the Help menu (``HelpMenu``,
  ``open_external_url``), the Nodes menu, the Groups menu (Group/Ungroup, Stock ▸,
  Saved ▸, Save Group…) and the canvas right-click menu (the Nodes
  tree plus Stock ▸/Saved ▸).
- ``capture_ui`` -- ``ExportMenu``: the File ▸ Export submenu
  (Screenshot / Screenshot As… / Animate… / Media Folder).
- ``table_view`` -- ``DatasetTables`` / ``DatasetTableWindow``: the
  table icon's pop-out read-only dataset value table.
- ``keymap`` -- the single command id -> key sequence table every
  accelerator in the app is drawn from.
- ``palette`` -- the quick-add palette: fuzzy search over the node
  registry and the group templates, sectioned Favorites / Nodes /
  Groups -- the Nodes menu reached by name instead of by family.
- ``favorites_ui`` -- ``FavoritesMenu`` and the glue between the
  favorites store and the window (the context-menu entries, "Add to
  Favorites…" on a group, the palette's pick handler).
- ``docks`` -- the extra-Plotter viewport tab manager (``ViewportManager``,
  add/drop/raise/title-binding over ``viewport_host.ViewportHost``).
- ``viewport_host`` -- ``ViewportHost`` / ``ViewportDock``: the right-
  pane dock host that turns every extra Plotter into a tab alongside
  the main viewport.
- ``pane_docks`` -- ``PaneDocks``: the dockable bottom panes
  (Parameters / Terminal / tabbed Metrics / Canvas / Camera group).
- ``dock_polish`` -- the three tab-bar polish passes (expanding fill,
  tabbed/floating/standing-alone title-bar swap, pinned header height)
  and the post-drag relayout watch, shared between ``PaneDocks`` and
  ``ViewportHost``.
- ``canvas_tab`` -- the Canvas tab: the selected node's X/Y position
  and port-side combos, Reset view / zoom, and the Actions dropdown.
- ``camera`` -- ``CameraObserver``: a plain-Python get/set/follow/
  overlay/lock wrapper over pyvisual's ``ObserverMixin``.
- ``camera_tab`` -- the Camera tab: the Plotter combo + observer pose
  form driving a ``CameraObserver``.
- ``settings`` -- the non-modal Settings window (File > Settings…):
  Defaults | Style | Shortcuts.
- ``style_page`` -- the Style section: a curated, live-editable subset
  of the ``style.py`` tables.
- ``shortcuts_page`` -- the read-only Shortcuts reference section.
- ``style_refresh`` -- applies a Style-page edit to the built window
  without a restart.
- ``session_ui`` -- the File menu's file-system half: dialogs, recents,
  the window title, and the unsaved-changes prompt.
- ``datafiles_ui`` -- ``DatafileDownloadUI``: File ▸ Download All
  Assets… (confirm dialog, Terminal progress, cancel).
- ``branding`` -- app identity: name, version, logo, window/app icon,
  and the documentation URL constants.
- ``splash`` -- the startup splash screen (``PvaSplash``).
- ``about`` -- the About window (``AboutDialog``).
- ``menubar`` -- ``build_menus``: the main window's whole menu bar
  (File / Edit / Nodes / Groups / Favorites / View / Macros / Help), moved out
  of ``app.py`` for its line budget; ``on_main_plotter_changed`` -- the
  ``GraphModel.mainPlotterChanged`` window-level handler, same reason.
- ``view_menu`` -- ``ViewMenu``: one raise action per dockable bottom
  pane plus "Reset pane layout".
- ``macro_keys`` -- key/wheel gesture plumbing for session macros
  (``sequence_text`` / ``wheel_text`` / ``normalize_keys`` /
  ``reserved_macro_keys`` / ``macro_problem`` / ``MacroKeyFilter``).
- ``view_recall`` -- ``ViewRecallFilter`` / ``install_view_recall``: bare
  ``1``-``9`` in a 3D viewport recalls the saved camera views.
- ``macro_ui`` -- ``MacrosMenu`` (Macro Mode / Edit Macros…) and
  ``MacroEditor``, the non-modal macro list-plus-builder window.

Nothing is imported eagerly here: importing :mod:`_pva.views` must
stay cheap and side-effect free (the viewport module pulls in pyvista /
pyvistaqt, which submodule importers opt into explicitly).  Package-level
names resolve lazily via :func:`__getattr__` (PEP 562): the widget /
helper names below import their owning submodule on first access, and
``node_item`` / ``edge_item`` alias the canvas item modules.
"""

from __future__ import annotations

import importlib
from typing import Any

#: Lazily-resolved package attribute -> owning submodule.
_LAZY: dict[str, str] = {
    # panes helpers and widgets
    "format_metrics": ".panes",
    "format_record": ".panes",
    "format_record_html": ".panes",
    "human_bytes": ".panes",
    "group_summary_text": ".panes",
    "parameter_header_text": ".panes",
    "PaneHeader": ".panes",
    "ParameterPane": ".panes",
    "TerminalPane": ".panes",
    "MetricsPane": ".panes",
    # dockable bottom panes / Canvas / Camera tabs
    "PaneDocks": ".pane_docks",
    "PaneDock": ".pane_docks",
    "enablement_for": ".pane_docks",
    "ViewportHost": ".viewport_host",
    "ViewportDock": ".viewport_host",
    "CanvasTab": ".canvas_tab",
    "CameraTab": ".camera_tab",
    "CameraObserver": ".camera",
    "ObserverState": ".camera",
    # menus
    "addable_specs": ".menus",
    "menu_tree": ".menus",
    "build_add_menu": ".menus",
    "clear_menu_tree": ".menus",
    "refill_add_menu": ".menus",
    "build_acceptor_menu": ".menus",
    "recent_entries": ".menus",
    "FileMenu": ".menus",
    "ACTION_SPECS": ".menus",
    "action_enablement": ".menus",
    "ORDER_SPECS": ".menus",
    "ORDER_ACTIONS": ".menus",
    "SELECT_SPECS": ".menus",
    "SELECT_ACTIONS": ".menus",
    "build_actions_menu": ".menus",
    "build_holder_menu": ".menus",
    "groups_menu_spec": ".menus",
    "load_template_or_report": ".menus",
    "groups_snapshot": ".menus",
    "build_canvas_menu": ".menus",
    "build_note_menu": ".menus",
    "ask_name": ".menus",
    "ask_save_name": ".menus",
    "confirm_replace": ".menus",
    "ask_group_name": ".menus",
    "GroupsMenu": ".menus",
    "EditMenu": ".menus",
    "text_entry_focused": ".menus",
    # export submenu (SCHEMA, "Capture")
    "ExportMenu": ".capture_ui",
    # dataset value table (the table icon's pop-out)
    "DatasetTableWindow": ".table_view",
    "DatasetTables": ".table_view",
    # settings window
    "SettingsDialog": ".settings",
    "settings_tabs": ".settings",
    "settings_pages": ".settings",
    "restore_defaults": ".settings",
    "settings_default_diff": ".settings",
    "apply_setting": ".settings",
    "validate_setting": ".settings",
    "make_setting_editor": ".settings",
    "notify_restart": ".settings",
    "ask_settings_discard": ".settings",
    "ConfirmButton": ".settings",
    # style page (the Settings window's Style section)
    "StylePage": ".style_page",
    "StyleKind": ".style_page",
    "StyleSpec": ".style_page",
    "STYLE_SPECS": ".style_page",
    "STYLE_TABS": ".style_page",
    # shortcuts page (the Settings window's read-only Shortcuts section)
    "ShortcutsPage": ".shortcuts_page",
    # live style refresh
    "refresh_style": ".style_refresh",
    # session_ui (the File menu's file-system half)
    "SessionFiles": ".session_ui",
    "window_title": ".session_ui",
    # keymap (the rest of its API -- bind / primary -- has names too
    # generic to hoist to the package; use the module)
    "KEYMAP": ".keymap",
    "add_command": ".keymap",
    "apply_shortcut": ".keymap",
    "key_sequences": ".keymap",
    "shortcut_text": ".keymap",
    "shortcut_rows": ".keymap",
    "COMMAND_LABELS": ".keymap",
    "GESTURES": ".keymap",
    # palette
    "PaletteEntry": ".palette",
    "palette_entries": ".palette",
    "palette_group_entries": ".palette",
    "sectioned_results": ".palette",
    "fuzzy_score": ".palette",
    "rank_entries": ".palette",
    "QuickAddPalette": ".palette",
    # favorites
    "FavoritesMenu": ".favorites_ui",
    "favorite_rows": ".favorites_ui",
    "node_favorite_label": ".favorites_ui",
    # canvas item-module aliases
    "node_item": ".canvas.node_item",
    "edge_item": ".canvas.edge_item",
    # branding (app name / version / logo / icon)
    "APP_NAME": ".branding",
    "logo_path": ".branding",
    "logo_pixmap": ".branding",
    "app_icon": ".branding",
    "app_version": ".branding",
    # splash screen
    "PvaSplash": ".splash",
    "AboutDialog": ".about",
    # menu bar assembly (moved out of app.py, line budget)
    "build_menus": ".menubar",
    "on_main_plotter_changed": ".menubar",
    # macro key/wheel plumbing (the rest -- WHEEL_UP/WHEEL_DOWN -- has
    # names too generic to hoist to the package; use the module)
    "sequence_text": ".macro_keys",
    "wheel_text": ".macro_keys",
    "normalize_keys": ".macro_keys",
    "reserved_macro_keys": ".macro_keys",
    "macro_problem": ".macro_keys",
    "MacroKeyFilter": ".macro_keys",
    "ViewRecallFilter": ".view_recall",
    "install_view_recall": ".view_recall",
    # Macros menu + editor
    "MacrosMenu": ".macro_ui",
    "MacroEditor": ".macro_ui",
    "GestureCapture": ".macro_ui",
    "node_rows": ".macro_ui",
    "param_rows": ".macro_ui",
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(target, __name__)
    value = module if name in ("node_item", "edge_item") else getattr(module, name)
    globals()[name] = value  # cache: __getattr__ runs once per name
    return value


def __dir__() -> list[Any]:
    return sorted(set(globals()) | set(_LAZY))
