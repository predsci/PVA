"""Menu-bar surfaces: the File menu, the Nodes menu, the Groups menu,
and the shared node-actions menu.

The Nodes menu is a QMenu tree derived from ``NodeSpec.menu_path``
(SCHEMA, "GUI surfaces": organized by the node family tree).  Menu
actions never carry an icon -- a QMenu reserves an icon column for
every row once any action has one, indenting the whole menu -- so
every entry is left-justified under the same item padding (the type
icon lives on the node card and the Quick Add palette instead).  Types
registered with an empty ``menu_path``
are excluded -- the Snapshot node holds a captured payload and is
created only by Deep Copy, never added from the menu.  A pick's
``on_add`` (:func:`build_add_menu`) is called with ``cascade`` set by
an internal :class:`_MenuClickTracker`: Qt hides a
menu *before* dispatching its picked action's ``triggered``, so
``QApplication.activePopupWidget()`` cannot tell a menu click from a
keyboard shortcut by the time the handler runs -- the tracker instead
watches every menu/submenu's ``aboutToHide`` (SCHEMA, keyboard-add
cursor placement).

The File menu (:class:`FileMenu`; its Export ▸ submenu is built by
:class:`~_pva.views.capture_ui.ExportMenu`, SCHEMA "Capture")
is New Session / **New from Template ▸** / Browse Templates… / Open
Session… / Open Recent ▸ / Save Session / Save Session As… / **Save as Template…**
(writes the live session as a new project template) / Export ▸ /
**Download All Assets…** (the confirm dialog and Terminal progress live
in ``views/datafiles_ui.py``) / PVA Home / Settings… / About PyVisual Application, every entry a signal only -- file dialogs, recents
persistence, the unsaved-changes prompt, and the Settings and About windows'
lifecycles all belong to ``views/session_ui.py``'s ``SessionFiles``.
Open Recent rebuilds
itself from :attr:`FileMenu.recents_provider` on every ``aboutToShow``
(:func:`recent_entries` is the pure, headless-testable half), showing a
disabled placeholder/Clear Recent pair when the list is empty.
Settings… carries ``QAction.MenuRole.PreferencesRole`` and About
PyVisual Application ``QAction.MenuRole.AboutRole``, so macOS moves both
into the application menu.

**New from Template ▸** (project templates -- distinct from
the Groups menu's ``.pyvt`` groups above) offers Stock ▸ / Saved ▸
submenus of shipped/user ``.pyv`` sessions
(:mod:`~_pva.base.project_templates`), rebuilt from disk on every
``aboutToShow`` the same way the Groups menu's Saved ▸ is -- picking an
entry emits :attr:`FileMenu.newFromTemplateRequested` with the file's
str path; ``views/session_ui.py``'s ``SessionFiles.new_from_template``
loads it as the live session via ``SessionController.load(path,
untitled=True)`` (the same unsaved-changes prompt as New Session first,
title stays "untitled" after).

The Help menu (:class:`HelpMenu`) offers PyVisual Help, a signal only; :func:`open_external_url` is the
browser-opening seam ``views/menubar.py`` calls.

The tree computation (:func:`menu_tree`) is a plain function over the
registry so it tests headless; :func:`build_add_menu` is the thin Qt
walk over its result.  All widgets here only emit signals / call the
injected callbacks -- graph mutation and settings editing belong to
the controllers.

The Groups menu (:class:`GroupsMenu`, SCHEMA "Groups") replaces the
old Quick Add recipe menu: Group / Ungroup, a Stock ▸ submenu (the
groups shipped under ``_pva/base/stock_groups/``, built once), a
Saved ▸ submenu (the user's own saved groups under
``PVA_HOME/groups``, rebuilt on every ``aboutToShow`` so a save made
mid-session shows up), and "Save Group…".  "Templates" and "groups"
are the same thing to the user -- the UI says "group" throughout;
code names and the ``.pyvt`` file format are unchanged.  Both the
Stock and Saved submenus are **nested**: a
:class:`~_pva.base.templates.TemplateTree` folder becomes a submenu
(title = folder name verbatim), rendered by the same recursive walk
(:func:`_fill_template_menu`) the Nodes menu's own :func:`_fill_menu`
uses over its plain ``{"submenus": ..., "actions": ...}`` tree -- a
folder is just a submenu here too, dropping a ``.pyvt`` file into one
is enough to create it, no manifest to maintain.  Picking a Stock or
Saved entry loads the file
(:func:`~_pva.base.templates.load_template`) and emits
``templateRequested`` with the parsed
:class:`~_pva.base.templates.Template`; a load failure calls the
menu's ``on_error`` callable instead of raising.  :func:`groups_menu_spec`
and :func:`ask_group_name` are the pure (or plain-dialog)
headless-testable halves (mirroring :func:`menu_tree` /
:func:`action_enablement`).

Accelerators come from :mod:`~_pva.views.keymap`, never from
literals here: each action asks the keymap for its command id
(``'add:<TypeName>'``, ``'session.save'``, ...) and is left bare when
that command is unbound.  ``graph.group`` / ``graph.ungroup`` are bound
**only** on :class:`GroupsMenu`'s own actions -- the context-menu and
parameter-pane-dropdown copies of the same ``group`` / ``ungroup``
keys (:data:`ACTION_SPECS`) carry no shortcut, so a press never fires
twice.  Stock/Saved entries have no keymap entries -- mouse-only.

The node-actions menu (:data:`ACTION_SPECS` / :func:`action_enablement`
/ :func:`build_actions_menu`) is the one vocabulary shared by the
parameter pane's Actions dropdown and the canvas node context menu
(SCHEMA, "Copying" + "Groups" + "GUI surfaces"): :func:`action_enablement`
is a pure function (headless-testable, following the :func:`menu_tree`
split) computing which of Evaluate / Run Graph / Copy / Deep Copy /
Delete / Group / Ungroup / Save Group… apply to a selection (Run Graph
ignores it -- an explicit trigger over every stale node, SCHEMA "Auto
execution"); :func:`build_actions_menu` is the thin Qt walk over it.

Notes (SCHEMA, "Notes"): "Add Note"/"Delete Note" (whichever applies,
per ``note_present``) is appended to :func:`build_actions_menu` (a
node's or group's own context menu only -- the parameter pane's
Actions dropdown omits ``on_note``) and "Add Note" to
:func:`build_canvas_menu` (an empty-canvas right-click, free note
only), which also grows a Favorites ▸ submenu after Stock ▸ / Saved ▸
when the scene has a favorites store (:func:`build_actions_menu` grows
a trailing favorites entry the same way, a node type's toggle or a
group's "Add to Favorites…"); a note's own right-click menu is
:func:`build_note_menu`, a single "Delete Note" (detach is gone -- a
hosted note's only action, besides expand/collapse, is deletion).  The canvas scene
(:mod:`~_pva.views.canvas.scene`) supplies every callback and emits the
eventual graph edit.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from ..base.acceptors import FLAT_CAP, split_for_menu
from ..base.errors import SessionError
from ..base.features import feature_enabled
from ..base.paths import groups_dir
from ..base.project_templates import stock_project_templates, user_project_templates
from ..base.registries import NodeSpec
from ..base.templates import (
    Template,
    TemplateTree,
    load_template,
    stock_groups,
    template_path,
    user_groups,
)
from ..utils.registry import Registry
from .branding import APP_NAME
from .keymap import add_command, apply_shortcut

if TYPE_CHECKING:
    from ..controllers.history import HistoryController

__all__ = [
    "addable_specs",
    "menu_tree",
    "build_add_menu",
    "clear_menu_tree",
    "refill_add_menu",
    "build_acceptor_menu",
    "recent_entries",
    "FileMenu",
    "HelpMenu",
    "open_external_url",
    "ACTION_SPECS",
    "action_enablement",
    "ORDER_SPECS",
    "ORDER_ACTIONS",
    "SELECT_SPECS",
    "SELECT_ACTIONS",
    "build_actions_menu",
    "build_holder_menu",
    "groups_menu_spec",
    "load_template_or_report",
    "groups_snapshot",
    "build_canvas_menu",
    "build_note_menu",
    "ask_name",
    "ask_group_name",
    "GroupsMenu",
    "EditMenu",
    "text_entry_focused",
]


# ---------------------------------------------------------------------------
# Nodes menu
# ---------------------------------------------------------------------------


def addable_specs(
    registry: Registry[str, NodeSpec],
) -> list[tuple[str, NodeSpec]]:
    """The registered types a user may *add*, in registry order.

    One definition of addable, shared by the Nodes menu and the quick-add
    palette: a type with a non-empty ``menu_path`` (the Snapshot node
    registers with an empty path -- it is created by Deep Copy, never
    added) and whose feature switch, if any, is on.
    """
    return [
        (type_name, spec)
        for type_name, spec in registry.items()
        if spec.menu_path and feature_enabled(spec.feature)
    ]


def _tree_from_specs(specs: list[tuple[str, NodeSpec]]) -> dict[str, Any]:
    """Compute a Nodes-menu-shaped tree from an explicit ``(type_name,
    spec)`` list, in the given order.

    Returns a nested plain structure -- ``{"submenus": {name: subtree},
    "actions": [type_name, ...]}`` -- that :func:`build_add_menu` (the
    full registry) and :func:`build_acceptor_menu` (an arbitrary
    filtered subset, its "More" submenu) both render via
    :func:`_fill_menu`.  Types sharing one ``menu_path`` become sibling
    actions inside a submenu at that path; a path with exactly one type
    flattens to a single action under its parent (no one-entry
    submenus).
    """
    by_path: dict[tuple[str, ...], list[str]] = {}
    for type_name, spec in specs:
        by_path.setdefault(tuple(spec.menu_path), []).append(type_name)

    root: dict[str, Any] = {"submenus": {}, "actions": []}
    for path, names in by_path.items():
        menu_path = path[:-1] if len(names) == 1 else path
        node = root
        for segment in menu_path:
            node = node["submenus"].setdefault(segment, {"submenus": {}, "actions": []})
        node["actions"].extend(names)
    return root


def menu_tree(registry: Registry[str, NodeSpec]) -> dict[str, Any]:
    """Compute the Nodes-menu tree from the node registry (every
    addable type, registry order -- :func:`_tree_from_specs`). Types
    without a menu path are skipped (:func:`addable_specs`)."""
    return _tree_from_specs(addable_specs(registry))


#: :meth:`_MenuClickTracker.recently_hid`'s window, in seconds -- a
#: menu that hid itself more than this long ago is treated as "not a
#: click just now" (a keyboard shortcut, e.g., fires with no menu
#: involved at all, so its tracker always reads False regardless).
_MENU_CLICK_WINDOW_S: float = 0.3


class _MenuClickTracker:
    """Detects "a Nodes-menu entry was just clicked" for
    :func:`build_add_menu`.

    ``QApplication.activePopupWidget()`` cannot do this: Qt hides a
    menu **before** ``QAction.triggered`` fires, so it already reads
    ``None`` by the time an action's handler runs, indistinguishable
    from a keyboard shortcut with no menu involved at all.  Qt does
    emit ``aboutToHide`` on the menu (and every submenu) right before
    dispatching the picked action's ``triggered``, though -- connecting
    :meth:`mark` to it and checking :meth:`recently_hid` from the
    action handler (a same-tick-or-two window,
    :data:`_MENU_CLICK_WINDOW_S`) reconstructs the same fact.
    """

    def __init__(self) -> None:
        self._hidden_at: float | None = None

    def mark(self) -> None:
        self._hidden_at = time.monotonic()

    def recently_hid(self) -> bool:
        return (
            self._hidden_at is not None
            and time.monotonic() - self._hidden_at < _MENU_CLICK_WINDOW_S
        )


def _fill_menu(
    menu: QMenu,
    tree: dict[str, Any],
    on_add: Callable[..., None],
    tracker: _MenuClickTracker | None = None,
) -> None:
    for name, subtree in tree["submenus"].items():
        submenu = menu.addMenu(name)
        if tracker is not None:
            submenu.aboutToHide.connect(tracker.mark)
        _fill_menu(submenu, subtree, on_add, tracker)
    for type_name in tree["actions"]:
        action = QAction(type_name, menu)
        apply_shortcut(action, add_command(type_name))
        action.triggered.connect(partial(_trigger_add, on_add, type_name, tracker))
        menu.addAction(action)


def _trigger_add(
    on_add: Callable[..., None],
    type_name: str,
    tracker: _MenuClickTracker | None,
    *_args: object,
) -> None:
    if tracker is not None:
        on_add(type_name, None, cascade=tracker.recently_hid())
    else:
        on_add(type_name)


def build_add_menu(
    registry: Registry[str, NodeSpec],
    on_add: Callable[..., None],
    parent: QWidget | None = None,
) -> QMenu:
    """Build the Nodes menu.

    Parameters
    ----------
    registry : Registry
        The node registry (``NODE_REGISTRY``).
    on_add : callable
        ``on_add(type_name, position, *, cascade)`` -- the app's
        ``_on_add_node`` (``position`` is always ``None`` from here;
        ``cascade`` comes from the internal :class:`_MenuClickTracker`,
        True whenever the pick followed a menu/submenu hiding just
        now -- a plain keyboard shortcut never hides a menu, so its own
        call bypasses this entirely).
    parent : QWidget, optional
        The menu's Qt parent.

    Notes
    -----
    The returned menu carries its :class:`_MenuClickTracker` as
    ``menu.click_tracker``, kept for :func:`refill_add_menu` (which hands
    it to the rebuilt entries) and for tests.
    """
    menu = QMenu("Nodes", parent)
    tracker = _MenuClickTracker()
    menu.aboutToHide.connect(tracker.mark)
    _fill_menu(menu, menu_tree(registry), on_add, tracker)
    menu.click_tracker = tracker
    return menu


def clear_menu_tree(menu: QMenu) -> None:
    """Empty ``menu`` and schedule its submenus for deletion.

    ``QMenu.clear`` removes the actions, including the submenu entries,
    but leaves the submenu widgets alive as children of ``menu``; those
    are queued for deletion here so refilling does not accumulate them.
    """
    submenus = [child for child in menu.children() if isinstance(child, QMenu)]
    menu.clear()
    for child in submenus:
        child.deleteLater()


def refill_add_menu(
    menu: QMenu,
    registry: Registry[str, NodeSpec],
    on_add: Callable[..., None],
) -> None:
    """Rebuild a menu made by :func:`build_add_menu` from the registry's
    current gated state, keeping its click tracker (so a feature switch
    flipped at runtime shows or hides the gated entries)."""
    clear_menu_tree(menu)
    _fill_menu(menu, menu_tree(registry), on_add, menu.click_tracker)


# ---------------------------------------------------------------------------
# Acceptor menu (right-click / shortcut on an output or component dot)
# ---------------------------------------------------------------------------


def _trigger_pick(
    on_pick: Callable[[str, str], None], type_name: str, port_name: str, *_args: object
) -> None:
    on_pick(type_name, port_name)


def build_acceptor_menu(
    matches: list[tuple[str, str]],
    registry: Registry[str, NodeSpec],
    on_pick: Callable[[str, str], None],
    parent: QWidget | None = None,
    *,
    cap: int = FLAT_CAP,
) -> QMenu:
    """Build the acceptor menu for one output/component dot's matches
    (SCHEMA, "Canvas right-click menu"): a flat section of at most
    ``cap`` entries in :data:`~_pva.base.acceptors.PRIORITY` order (then
    registry order), a separator, and a "More" submenu holding every
    remaining match grouped by family/menu path exactly like the Nodes
    menu.

    Parameters
    ----------
    matches : list of (type_name, port_name)
        :func:`~_pva.base.acceptors.acceptors_for`'s result.
    registry : Registry
        The node registry (``NODE_REGISTRY``) -- resolves each "More"
        entry's :class:`NodeSpec` for :func:`_tree_from_specs`.
    on_pick : callable
        ``on_pick(type_name, port_name)`` -- called with the picked
        type and the port it would wire onto.
    parent : QWidget, optional
        The menu's Qt parent -- parentless by default, like the edge
        Disconnect menu (``scene.py`` keeps a local reference alive
        while ``exec()`` blocks).
    cap : int, optional
        The flat section's entry cap (default :data:`~_pva.base.
        acceptors.FLAT_CAP`).
    """
    menu = QMenu(parent)
    if not matches:
        action = QAction("No compatible node types", menu)
        action.setEnabled(False)
        menu.addAction(action)
        return menu
    flat, rest = split_for_menu(matches, cap)
    for type_name, port_name in flat:
        action = QAction(type_name, menu)
        action.triggered.connect(partial(_trigger_pick, on_pick, type_name, port_name))
        menu.addAction(action)
    if rest:
        menu.addSeparator()
        more = menu.addMenu("More")
        ports = dict(rest)
        rest_specs = [(type_name, registry.get(type_name)) for type_name, _ in rest]
        _fill_menu(more, _tree_from_specs(rest_specs), lambda t: on_pick(t, ports[t]))
    return menu


# ---------------------------------------------------------------------------
# File menu
# ---------------------------------------------------------------------------


def recent_entries(entries: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """The Open Recent submenu's ``(label, path)`` rows, in the given
    order (newest first -- the caller's job; see
    :mod:`~_pva.base.recents`).  The label is the file's own name
    (``Path(path).name``) -- short and unambiguous enough for a
    ten-entry list."""
    return tuple((Path(entry).name, entry) for entry in entries)


class FileMenu(QMenu):
    """The File menu (SCHEMA "GUI surfaces": menubar File | Nodes |
    Groups | Favorites | View | Macros | Help): New Session / New from
    Template ▸ / Browse Templates… / Open Session… / Open Recent ▸ /
    Save Session / Save Session As… / Save as Template… / Export ▸ / Download All Assets… / PVA Home /
    Settings… / About PyVisual Application, in separator-delimited blocks.  Export ▸ is the
    optional ``export_menu`` keyword (built by :class:`~_pva.views.
    capture_ui.ExportMenu`); without one a disabled "Export"
    placeholder takes its place.  Every entry is a signal only --
    ``views/session_ui.py``'s ``SessionFiles`` owns the file dialogs,
    recents persistence, the unsaved-changes prompt, and the Settings and
    About windows' lifecycles.

    New from Template ▸ is a Stock ▸ / Saved ▸ pair of
    ``.pyv`` project templates (:mod:`~_pva.base.project_templates`),
    rebuilt from disk on every ``aboutToShow`` the same way Open
    Recent is -- picking an entry emits :attr:`newFromTemplateRequested`
    with the file's str path; unlike a Groups-menu ``.pyvt`` pick, no
    file is opened to build the menu (a project template's label is
    just its filename stem), so there is no load-failure path here --
    ``SessionFiles.new_from_template`` reports a bad file the same way
    ``session.load`` reports any other failed load.

    Signals
    -------
    newRequested()
    newFromTemplateRequested(str)
        A Stock or Saved project-template entry was picked -- its
        absolute path string.
    openRequested()
    openRecentRequested(str)
        One Open Recent entry was picked -- its absolute path string.
    saveRequested()
    saveAsRequested()
    saveTemplateRequested()
        "Save as Template…" was picked -- writes the live session,
        unchanged, as a new project template (``SessionFiles.
        save_project_template``).
    browseTemplatesRequested()
        "Browse Templates…" was picked (the documentation site's
        template library).
    downloadAssetsRequested()
        "Download All Assets…" was picked (also while a download runs,
        when the entry reads "Cancel Asset Download").
    pvaHomeRequested()
        "PVA Home" was picked (opens the PVA home folder in the system
        file browser).
    settingsRequested()
    aboutRequested()
        "About PyVisual Application" was picked.  On macOS Qt moves
        both Settings… and About into the application menu by role.
    clearRecentRequested()

    Attributes
    ----------
    recents_provider : callable, optional
        ``() -> Sequence[str]`` -- called on every Open Recent
        ``aboutToShow`` to rebuild the submenu (``SessionFiles.
        connect_menu`` wires it); without one the submenu shows the
        empty placeholder.
    """

    _DOWNLOAD_TEXT = "Download All Assets…"
    _CANCEL_DOWNLOAD_TEXT = "Cancel Asset Download"

    newRequested = Signal()
    newFromTemplateRequested = Signal(str)
    openRequested = Signal()
    openRecentRequested = Signal(str)
    reloadRequested = Signal()
    saveRequested = Signal()
    saveAsRequested = Signal()
    saveTemplateRequested = Signal()
    browseTemplatesRequested = Signal()
    downloadAssetsRequested = Signal()
    pvaHomeRequested = Signal()
    settingsRequested = Signal()
    aboutRequested = Signal()
    clearRecentRequested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        export_menu: QMenu | None = None,
    ) -> None:
        super().__init__("File", parent)
        self.recents_provider: Callable[[], Sequence[str]] | None = None

        new_action = QAction("New Session", self)
        apply_shortcut(new_action, "session.new")
        new_action.triggered.connect(lambda *_a: self.newRequested.emit())
        self.addAction(new_action)

        self._template_menu = QMenu("New from Template", self)
        self._template_menu.aboutToShow.connect(self._rebuild_template_menu)
        self._fill_template_menus(TemplateTree(), TemplateTree())
        self.addMenu(self._template_menu)

        browse_action = QAction("Browse Templates…", self)
        browse_action.triggered.connect(
            lambda *_a: self.browseTemplatesRequested.emit()
        )
        self.addAction(browse_action)

        open_action = QAction("Open Session…", self)
        apply_shortcut(open_action, "session.load")
        open_action.triggered.connect(lambda *_a: self.openRequested.emit())
        self.addAction(open_action)

        self._recent_menu = QMenu("Open Recent", self)
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        self._fill_recent_menu(())
        self.addMenu(self._recent_menu)

        #: Re-reads the current session file; disabled while the
        #: session has no file.
        self.reload_action = QAction("Reload Session", self)
        apply_shortcut(self.reload_action, "session.reload")
        self.reload_action.triggered.connect(lambda *_a: self.reloadRequested.emit())
        self.reload_action.setEnabled(False)
        self.addAction(self.reload_action)

        self.addSeparator()

        save_action = QAction("Save Session", self)
        apply_shortcut(save_action, "session.save")
        save_action.triggered.connect(lambda *_a: self.saveRequested.emit())
        self.addAction(save_action)

        save_as_action = QAction("Save Session As…", self)
        apply_shortcut(save_as_action, "session.save_as")
        save_as_action.triggered.connect(lambda *_a: self.saveAsRequested.emit())
        self.addAction(save_as_action)

        save_template_action = QAction("Save as Template…", self)
        apply_shortcut(save_template_action, "session.save_template")
        save_template_action.triggered.connect(
            lambda *_a: self.saveTemplateRequested.emit()
        )
        self.addAction(save_template_action)

        self.addSeparator()

        if export_menu is None:
            export_menu = QMenu("Export", self)
            export_menu.setEnabled(False)
        self.addMenu(export_menu)

        self.addSeparator()

        self._download_action = QAction(self._DOWNLOAD_TEXT, self)
        self._download_action.triggered.connect(
            lambda *_a: self.downloadAssetsRequested.emit()
        )
        self.addAction(self._download_action)

        pva_home_action = QAction("PVA Home", self)
        pva_home_action.triggered.connect(lambda *_a: self.pvaHomeRequested.emit())
        self.addAction(pva_home_action)

        self.addSeparator()

        settings_action = QAction("Settings…", self)
        settings_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        apply_shortcut(settings_action, "settings.open")
        settings_action.triggered.connect(lambda *_a: self.settingsRequested.emit())
        self.addAction(settings_action)

        about_action = QAction(f"About {APP_NAME}", self)
        about_action.setMenuRole(QAction.MenuRole.AboutRole)
        about_action.triggered.connect(lambda *_a: self.aboutRequested.emit())
        self.addAction(about_action)

    def set_download_running(self, running: bool) -> None:
        """Flip the download entry between "Download All Assets…" and
        "Cancel Asset Download"."""
        self._download_action.setText(
            self._CANCEL_DOWNLOAD_TEXT if running else self._DOWNLOAD_TEXT
        )

    def set_recents(self, entries: Sequence[tuple[str, str]]) -> None:
        """Rebuild the Open Recent submenu from ``entries`` -- a
        :func:`recent_entries` result.  The live menu instead rebuilds
        itself from :attr:`recents_provider` on every ``aboutToShow``
        (:meth:`_rebuild_recent_menu`); this is the direct entry point
        tests use."""
        self._fill_recent_menu(tuple(entries))

    def _rebuild_recent_menu(self) -> None:
        raw = self.recents_provider() if self.recents_provider is not None else ()
        self._fill_recent_menu(recent_entries(tuple(raw)))

    def _fill_recent_menu(self, entries: tuple[tuple[str, str], ...]) -> None:
        self._recent_menu.clear()
        if not entries:
            placeholder = QAction("(none)", self._recent_menu)
            placeholder.setEnabled(False)
            self._recent_menu.addAction(placeholder)
        else:
            for label, path in entries:
                action = QAction(label, self._recent_menu)
                action.triggered.connect(partial(self._on_recent_picked, path))
                self._recent_menu.addAction(action)
        self._recent_menu.addSeparator()
        clear_action = QAction("Clear Recent", self._recent_menu)
        clear_action.setEnabled(bool(entries))
        clear_action.triggered.connect(lambda *_a: self.clearRecentRequested.emit())
        self._recent_menu.addAction(clear_action)

    def _on_recent_picked(self, path: str, *_args: object) -> None:
        self.openRecentRequested.emit(path)

    def set_project_templates(self, stock: TemplateTree, user: TemplateTree) -> None:
        """Rebuild the New from Template ▸ submenu from ``(stock,
        user)`` directly -- the test entry point mirroring
        :meth:`set_recents`; the live menu instead rebuilds itself from
        disk on every ``aboutToShow`` (:meth:`_rebuild_template_menu`)."""
        self._fill_template_menus(stock, user)

    def _rebuild_template_menu(self) -> None:
        self._fill_template_menus(stock_project_templates(), user_project_templates())

    def _fill_template_menus(self, stock: TemplateTree, user: TemplateTree) -> None:
        self._template_menu.clear()
        stock_menu = self._template_menu.addMenu("Stock")
        _fill_template_menu(stock_menu, stock, self._on_template_picked)
        saved_menu = self._template_menu.addMenu("Saved")
        _fill_template_menu(saved_menu, user, self._on_template_picked)

    def _on_template_picked(self, path: Path) -> None:
        self.newFromTemplateRequested.emit(str(path))


# ---------------------------------------------------------------------------
# Node actions (pane dropdown + node context menu)
# ---------------------------------------------------------------------------

#: Ordered ``(action key, label)`` pairs -- the one vocabulary shared by
#: the parameter pane's Actions dropdown and the node context menu.
#: ``group`` / ``ungroup`` mirror :class:`GroupsMenu`'s own actions
#: (SCHEMA, "Groups") but carry no keyboard shortcut here -- Ctrl+G /
#: Ctrl+Shift+G are bound only on the menubar copies, so a press never
#: fires both.
ACTION_SPECS: tuple[tuple[str, str], ...] = (
    ("evaluate", "Evaluate"),
    ("run", "Run Graph"),
    ("copy", "Copy"),
    ("deep_copy", "Deep Copy"),
    ("delete", "Delete"),
    ("group", "Group"),
    ("ungroup", "Ungroup"),
    ("save_group", "Save Group…"),
    ("set_main_plotter", "Set as Main Plotter"),
    ("optimize_layout", "Optimize Layout"),
)

#: Tooltips for the entries that carry one (SCHEMA, "Copying" / "Groups");
#: Evaluate needs none.
_ACTION_TOOLTIPS: dict[str, str] = {
    "run": "Run Graph: evaluate everything stale now, regardless of Auto execution",
    "copy": (
        "Shallow copy: a new node with the same parameters, wired to the same sources"
    ),
    "deep_copy": (
        "Deep copy: capture the computed payload into a disconnected Snapshot node"
    ),
    "delete": "Delete: removes the selected node(s) only -- it never cascades",
    "group": "Group the selected nodes (whole groups nest as children)",
    "ungroup": "Ungroup every group touched by the selection",
    "save_group": ("Save the selected nodes as a reusable group (Groups ▸ Saved)"),
    "set_main_plotter": (
        "Make this Plotter the main one, fixed in the upper splitter "
        "(the old main becomes an ordinary dockable Plotter)"
    ),
    "optimize_layout": (
        "Arrange the canvas, the current group, or the selection into "
        "a tidy layered layout"
    ),
}

#: Ordered ``(action key, label)`` pairs for the stacking-order block
#: (SCHEMA, "Groups" -- Stacking order): Send to Back / Backward /
#: Forward / Send to Front, appended to the shared node-actions menu
#: after :data:`ACTION_SPECS`.  View-only -- reordering never touches a
#: session or template.
ORDER_SPECS: tuple[tuple[str, str], ...] = (
    ("send_to_back", "Send to Back"),
    ("send_backward", "Backward"),
    ("send_forward", "Forward"),
    ("send_to_front", "Send to Front"),
)

#: :data:`ORDER_SPECS`'s keys, for the caller's action-key dispatch
#: (``app.py``'s ``_on_graph_action``).
ORDER_ACTIONS: frozenset[str] = frozenset(key for key, _ in ORDER_SPECS)

#: Tooltip shared by every :data:`ORDER_SPECS` entry -- stacking is
#: view-only, never saved.
_ORDER_TOOLTIP = "Canvas stacking order only -- not saved in the session"

#: Ordered ``(action key, label)`` pairs for the select-by-state block,
#: appended after the stacking-order block.  Each replaces the current
#: selection with every node in the named state and needs no selection
#: of its own.
SELECT_SPECS: tuple[tuple[str, str], ...] = (
    ("select_stale", "Select Stale"),
    ("select_cached", "Select Cached"),
    ("select_evaluating", "Select Evaluating"),
    ("select_errors", "Select Errors"),
)

#: :data:`SELECT_SPECS`'s keys, for the caller's action-key dispatch.
SELECT_ACTIONS: frozenset[str] = frozenset(key for key, _ in SELECT_SPECS)

_SELECT_TOOLTIP = "Select every node in this state (replaces the current selection)"


def action_enablement(
    n_selected: int,
    any_deep_copyable: bool,
    any_grouped: bool = False,
    *,
    main_plotter_candidate: bool = False,
) -> dict[str, bool]:
    """Which :data:`ACTION_SPECS` **and** :data:`ORDER_SPECS` entries
    apply to a selection.

    Everything is disabled at ``n_selected == 0``; otherwise every
    action is enabled except ``deep_copy``, which additionally requires
    ``any_deep_copyable`` (SCHEMA, "Copying": a mixed selection skips
    the statically ineligible members rather than disabling the whole
    action).  ``group`` and ``save_group`` are enabled whenever at
    least one node is selected -- nesting means an already-grouped
    selection may still legally group further (the controller refuses
    only a selection that straddles a group's boundary, SCHEMA
    "Groups"); ``ungroup`` requires at least one selected node already
    grouped.  The four stacking-order keys (SCHEMA, "Groups" -- Stacking
    order) are enabled whenever anything is selected -- there is always
    some container to reorder within.  ``set_main_plotter`` is the odd
    one out: it needs a *specific*
    single-node fact the other keys never require, so the caller
    (:func:`~_pva.views.pane_docks.enablement_for`, from
    :class:`~_pva.controllers.editing.SelectionDisplay.
    main_plotter_candidate`) passes it in directly rather than deriving
    it from ``n_selected``/``any_deep_copyable``/``any_grouped`` --
    true only for a selection of exactly one Plotter that is not
    already the main one.  ``optimize_layout`` and ``run`` are the
    other two odd ones out: both apply to the whole
    canvas just as well as to a selection (``run`` ignores the
    selection entirely -- it evaluates every stale node, an explicit
    trigger never gated by Auto execution), so they alone stay
    enabled at ``n_selected == 0`` -- every other key is disabled
    there.  The four :data:`SELECT_SPECS` keys need no selection and are
    always enabled.
    """
    if n_selected == 0:
        return {
            key: False
            for key, _ in (*ACTION_SPECS, *ORDER_SPECS)
            if key not in ("optimize_layout", "run")
        } | {"optimize_layout": True, "run": True} | dict.fromkeys(SELECT_ACTIONS, True)
    return {
        "evaluate": True,
        "run": True,
        "copy": True,
        "deep_copy": bool(any_deep_copyable),
        "delete": True,
        "group": True,
        "ungroup": bool(any_grouped),
        "save_group": True,
        "set_main_plotter": bool(main_plotter_candidate),
        "optimize_layout": True,
        **dict.fromkeys(ORDER_ACTIONS, True),
        **dict.fromkeys(SELECT_ACTIONS, True),
    }


def _add_spec_actions(
    menu: QMenu,
    specs: Sequence[tuple[str, str]],
    enablement: Mapping[str, bool],
    on_action: Callable[[str], None],
    tooltips: Mapping[str, str] = {},
) -> None:
    """Append one :class:`QAction` per ``(key, label)`` in ``specs`` to
    ``menu``, enabled per ``enablement`` and firing ``on_action(key)``
    -- the shared body of the :data:`ACTION_SPECS` and :data:`ORDER_SPECS`
    blocks in :func:`build_actions_menu`."""
    for key, label in specs:
        action = QAction(label, menu)
        action.setEnabled(bool(enablement.get(key, False)))
        tooltip = tooltips.get(key)
        if tooltip is not None:
            action.setToolTip(tooltip)
        action.triggered.connect(partial(_trigger_action, on_action, key))
        menu.addAction(action)


def _add_holder_actions(
    menu: QMenu, holder_types: Sequence[str], on_holder: Callable[[str], None] | None
) -> None:
    """Append one "Add <type name>" :class:`QAction` per ``holder_types``
    entry to ``menu`` -- the shared body of :func:`build_actions_menu`'s
    holder block and :func:`build_holder_menu`."""
    for type_name in holder_types:
        action = QAction(f"Add {type_name}", menu)
        action.triggered.connect(partial(_trigger_holder, on_holder, type_name))
        menu.addAction(action)


def build_holder_menu(
    holder_types: Sequence[str],
    on_holder: Callable[[str], None],
    parent: QWidget | None = None,
) -> QMenu:
    """Build a standalone holder menu -- one "Add <type name>" entry per
    ``holder_types`` (e.g. :data:`~_pva.base.nodes.holders.
    HOLDER_TYPES`), in order.

    The Plotter context-menu path builds this inline as the lead block
    of :func:`build_actions_menu`; the Connect Menu keyboard shortcut
    (SCHEMA, "Canvas right-click menu") uses this standalone form
    instead, since a Plotter's own selection offers nothing else there.
    """
    menu = QMenu(parent)
    _add_holder_actions(menu, holder_types, on_holder)
    return menu


def build_actions_menu(
    enablement: Mapping[str, bool],
    on_action: Callable[[str], None],
    parent: QWidget | None = None,
    *,
    holder_types: Sequence[str] = (),
    on_holder: Callable[[str], None] | None = None,
    on_note: Callable[[], None] | None = None,
    note_present: bool = False,
    on_favorite: Callable[[], None] | None = None,
    favorite_label: str = "Add to Favorites",
) -> QMenu:
    """Build the shared node-actions menu.

    Parameters
    ----------
    enablement : Mapping
        An :func:`action_enablement` result (or any ``{key: bool}``
        mapping over :data:`ACTION_SPECS`'s and :data:`ORDER_SPECS`'s
        keys).
    on_action : callable
        ``on_action(key)`` -- called with the pressed action's key.
    parent : QWidget, optional
        The menu's Qt parent.
    holder_types : sequence of str, optional
        When non-empty (a Plotter's own context menu), one
        "Add <type name>" action per entry is prepended, then a
        separator, ahead of the
        ordinary :data:`ACTION_SPECS` entries -- e.g.
        :data:`~_pva.base.nodes.holders.HOLDER_TYPES`.
    on_holder : callable, optional
        ``on_holder(type_name)`` -- called with the picked holder type
        name; required when ``holder_types`` is non-empty.
    on_note : callable, optional
        ``on_note()`` -- when given (a node's or group's own context
        menu, SCHEMA "Notes"), a separator and one entry -- "Delete
        Note" if ``note_present``, else "Add Note" -- are appended
        after the stacking-order block; omitted entirely (the
        parameter pane's Actions dropdown) without one.
    note_present : bool, optional
        Whether the target already hosts a note (at most one per
        host); only meaningful alongside ``on_note``.
    on_favorite : callable, optional
        ``on_favorite()`` -- when given, a separator and one entry
        labeled ``favorite_label`` are appended last (the favorites
        toggle for a node type, or "Add to Favorites…" for a group).
    favorite_label : str, optional
        The favorites entry's text.

    Notes
    -----
    The :data:`ORDER_SPECS` actions built here never carry a live
    keyboard shortcut -- :func:`~.scene.install_view_shortcuts`'s
    ``QShortcut``\\ s on :class:`~.scene.GraphView` are the only live
    bindings for ``graph.send_*`` (a duplicate ``QAction`` shortcut
    would make Qt's ambiguous-shortcut handling fire neither).
    """
    menu = QMenu("Actions", parent)
    if holder_types:
        _add_holder_actions(menu, holder_types, on_holder)
        menu.addSeparator()
    _add_spec_actions(menu, ACTION_SPECS, enablement, on_action, _ACTION_TOOLTIPS)
    menu.addSeparator()
    _add_spec_actions(
        menu,
        ORDER_SPECS,
        enablement,
        on_action,
        dict.fromkeys((key for key, _ in ORDER_SPECS), _ORDER_TOOLTIP),
    )
    menu.addSeparator()
    _add_spec_actions(
        menu,
        SELECT_SPECS,
        enablement,
        on_action,
        dict.fromkeys(SELECT_ACTIONS, _SELECT_TOOLTIP),
    )
    if on_note is not None:
        menu.addSeparator()
        note_action = QAction("Delete Note" if note_present else "Add Note", menu)
        note_action.triggered.connect(partial(_trigger_callback, on_note))
        menu.addAction(note_action)
    if on_favorite is not None:
        menu.addSeparator()
        favorite_action = QAction(favorite_label, menu)
        favorite_action.triggered.connect(partial(_trigger_callback, on_favorite))
        menu.addAction(favorite_action)
    return menu


def _trigger_action(on_action: Callable[[str], None], key: str, *_args: object) -> None:
    on_action(key)


def _trigger_holder(
    on_holder: Callable[[str], None] | None, type_name: str, *_args: object
) -> None:
    if on_holder is not None:
        on_holder(type_name)


def _trigger_callback(callback: Callable[[], None], *_args: object) -> None:
    callback()


# ---------------------------------------------------------------------------
# Groups menu (replaces Quick Add)
# ---------------------------------------------------------------------------


def groups_menu_spec(n_selected: int, any_grouped: bool) -> dict[str, bool]:
    """Which of :class:`GroupsMenu`'s Group / Ungroup actions apply.

    Mirrors :func:`action_enablement`'s ``group`` / ``ungroup`` rule
    (SCHEMA, "Groups"): ``group`` iff ``n_selected >= 1`` (the
    controller refuses a selection straddling a group's boundary, not
    this); ``ungroup`` iff any selected node is grouped.
    """
    return {
        "group": n_selected >= 1,
        "ungroup": bool(any_grouped),
    }


def load_template_or_report(
    path: Path, on_error: Callable[[str], None] | None
) -> Template | None:
    """Load one ``.pyvt`` file, reporting a failure via ``on_error``
    instead of raising.

    Shared by :class:`GroupsMenu` and the canvas background menu's
    (:func:`build_canvas_menu`) pick handler -- both need "load this
    template, or tell the terminal pane why not" and nothing else.
    """
    try:
        return load_template(path)
    except SessionError as exc:
        if on_error is not None:
            on_error(str(exc))
        return None


def groups_snapshot(
    on_error: Callable[[str], None] | None,
) -> tuple[TemplateTree, TemplateTree]:
    """``(stock, user)`` group trees right now.

    Built fresh on every canvas right-click (:func:`build_canvas_menu`
    reads it through the scene's injected ``templates_provider`` --
    unlike :class:`GroupsMenu`'s Stock submenu, built once at
    construction, and its Saved submenu, rebuilt only on its own
    ``aboutToShow``).  A ``user_groups()`` failure (a malformed
    saved ``.pyvt``) reports via ``on_error`` and yields an empty
    :class:`~_pva.base.templates.TemplateTree` for both sides instead
    of raising.
    """
    try:
        return stock_groups(), user_groups()
    except SessionError as exc:
        if on_error is not None:
            on_error(str(exc))
        return TemplateTree(), TemplateTree()


def _fill_template_menu(
    menu: QMenu, tree: TemplateTree, on_pick: Callable[[Path], None]
) -> None:
    """Fill ``menu`` with ``tree``'s nested folders/entries -- mirrors
    :func:`_fill_menu`'s recursion over the Nodes-menu's plain
    ``{"submenus": ..., "actions": ...}`` tree, one submenu per
    non-empty folder then one action per entry.  Shared by
    :class:`GroupsMenu`'s Stock/Saved submenus and
    :func:`build_canvas_menu`'s.  An entirely empty ``tree`` renders
    the disabled "(none)" placeholder instead -- only reachable at the
    top level a caller passes in directly; an empty folder discovered
    while recursing is skipped rather than rendered as an empty
    submenu."""
    menu.clear()
    if tree.is_empty:
        placeholder = QAction("(none)", menu)
        placeholder.setEnabled(False)
        menu.addAction(placeholder)
        return
    for name, subtree in tree.folders:
        if subtree.is_empty:
            continue
        submenu = menu.addMenu(name)
        _fill_template_menu(submenu, subtree, on_pick)
    for name, path in tree.entries:
        action = QAction(name, menu)
        action.triggered.connect(partial(_trigger_template_pick, on_pick, path))
        menu.addAction(action)


def _trigger_template_pick(
    on_pick: Callable[[Path], None], path: Path, *_args: object
) -> None:
    on_pick(path)


def _fill_favorites_menu(
    menu: QMenu,
    nodes: Sequence[str],
    groups: Sequence[tuple[str, Path]],
    on_node: Callable[[str], None],
    on_group: Callable[[Path], None],
) -> None:
    """Fill ``menu`` with one action per favorite node type, a
    separator, then one per favorite group ``(label, path)`` -- or the
    disabled "(none)" placeholder when there are neither.  Shared by the
    Favorites menu and the canvas menu's Favorites submenu."""
    menu.clear()
    if not nodes and not groups:
        placeholder = QAction("(none)", menu)
        placeholder.setEnabled(False)
        menu.addAction(placeholder)
        return
    for type_name in nodes:
        action = QAction(type_name, menu)
        action.triggered.connect(partial(_trigger_node_pick, on_node, type_name))
        menu.addAction(action)
    if nodes and groups:
        menu.addSeparator()
    for label, path in groups:
        action = QAction(label, menu)
        action.triggered.connect(partial(_trigger_template_pick, on_group, path))
        menu.addAction(action)


def _trigger_node_pick(
    on_node: Callable[[str], None], type_name: str, *_args: object
) -> None:
    on_node(type_name)


def build_canvas_menu(
    registry: Registry[str, NodeSpec],
    on_add: Callable[[str], None],
    on_template: Callable[[Path], None],
    stock: TemplateTree,
    user: TemplateTree,
    parent: QWidget | None = None,
    *,
    on_note: Callable[[], None] | None = None,
    on_layout: Callable[[], None] | None = None,
    favorite_nodes: Sequence[str] = (),
    favorite_groups: Sequence[tuple[str, Path]] = (),
    favorites_shown: bool = False,
) -> QMenu:
    """The canvas background right-click menu (SCHEMA, "GUI surfaces"):
    the full Nodes tree, a separator, then Stock ▸ / Saved ▸ -- built
    fresh at each right-click from a :func:`groups_snapshot` pair
    (the scene's own ``contextMenuEvent`` supplies ``stock``/``user``
    and re-anchors the pick at the click position).

    Parameters
    ----------
    registry : Registry
        The node registry (``NODE_REGISTRY``).
    on_add : callable
        ``on_add(type_name)`` -- a Nodes-tree entry was picked.
    on_template : callable
        ``on_template(path)`` -- a Stock or Saved entry was picked.
    stock, user : TemplateTree
        A :func:`groups_snapshot` result.
    parent : QWidget, optional
        The menu's Qt parent (``None``: a scene is not a QWidget, and
        ``exec()`` blocks while the caller's local reference keeps the
        menu alive, matching the edge Disconnect menu).
    on_note : callable, optional
        ``on_note()`` -- when given, a separator and an "Add Note"
        entry are appended after Stock ▸ / Saved ▸ (SCHEMA, "Notes").
    on_layout : callable, optional
        ``on_layout()`` -- when given, an "Optimize Layout" entry is
        appended last ("Optimize Layout" over the whole canvas --
        ``action_enablement``'s ``optimize_layout`` key
        is always enabled, so this entry carries no enablement check).
    favorite_nodes : sequence of str, optional
        The favorite node type names, listed first in the Favorites ▸
        submenu (picks call ``on_add``).
    favorite_groups : sequence of (str, Path), optional
        The favorite group ``(label, path)`` pairs, listed after the
        nodes (picks call ``on_template``).
    favorites_shown : bool, optional
        Add the Favorites ▸ submenu after Stock ▸ / Saved ▸ (a disabled
        "(none)" when it has nothing to list).
    """
    menu = QMenu(parent)
    _fill_menu(menu, menu_tree(registry), on_add)
    menu.addSeparator()
    stock_menu = menu.addMenu("Stock")
    _fill_template_menu(stock_menu, stock, on_template)
    saved_menu = menu.addMenu("Saved")
    _fill_template_menu(saved_menu, user, on_template)
    if favorites_shown:
        favorites_menu = menu.addMenu("Favorites")
        _fill_favorites_menu(
            favorites_menu, favorite_nodes, favorite_groups, on_add, on_template
        )
    if on_note is not None:
        menu.addSeparator()
        note_action = QAction("Add Note", menu)
        note_action.triggered.connect(partial(_trigger_callback, on_note))
        menu.addAction(note_action)
    if on_layout is not None:
        menu.addSeparator()
        layout_action = QAction("Optimize Layout", menu)
        layout_action.triggered.connect(partial(_trigger_layout, on_layout))
        menu.addAction(layout_action)
    return menu


def _trigger_layout(on_layout: Callable[[], None], *_args: object) -> None:
    on_layout()


def build_note_menu(
    on_delete: Callable[[], None],
    parent: QWidget | None = None,
) -> QMenu:
    """A note's own right-click menu (SCHEMA, "Notes"): a single
    "Delete Note" (detach is gone).

    Parameters
    ----------
    on_delete : callable
        ``on_delete()`` -- "Delete Note" was picked.
    parent : QWidget, optional
        The menu's Qt parent (``None``: a scene is not a QWidget, see
        :func:`build_canvas_menu`).
    """
    menu = QMenu(parent)
    delete_action = QAction("Delete Note", menu)
    delete_action.triggered.connect(partial(_trigger_callback, on_delete))
    menu.addAction(delete_action)
    return menu


def ask_name(
    parent: QWidget | None, title: str, label: str = "Name:", text: str = ""
) -> str | None:
    """Prompt for a name: a plain :class:`~PySide6.QtWidgets.
    QInputDialog` text prompt, ``title`` as the window title and
    ``text`` prefilled in the entry.

    Returns
    -------
    str or None
        The stripped, non-blank name, or ``None`` on Cancel or a
        blank/whitespace-only entry.
    """
    name, ok = QInputDialog.getText(parent, title, label, text=text)
    if ok and name.strip():
        return name.strip()
    return None


def confirm_replace(parent: QWidget | None, path: Path, what: str) -> bool:
    """Ask whether to overwrite the existing ``what`` (``"group"`` /
    ``"template"``) at ``path``: Replace / Cancel, Cancel the default.

    A **module attribute** (like ``session_ui.ask_discard``) so tests
    monkeypatch ``menus.confirm_replace`` and stay headless -- the real
    ``QMessageBox.exec()`` blocks on a live event loop.
    """
    box = QMessageBox(parent)
    box.setWindowTitle(f"Replace {what.capitalize()}?")
    box.setText(f"A {what} named \u201c{path.stem}\u201d already exists.")
    box.setInformativeText(f"{path}\n\nReplace it?")
    box.setIcon(QMessageBox.Icon.Warning)
    replace_button = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
    cancel_button = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel_button)
    box.exec()
    return box.clickedButton() is replace_button


def ask_save_name(
    parent: QWidget | None,
    title: str,
    target: Callable[[str], Path],
    what: str,
) -> str | None:
    """:func:`ask_name`, then an overwrite check: ``target(name)`` is
    the file the name would be saved to (names normalize, so distinct
    spellings can land on one file); when it already exists the user is
    asked via :func:`confirm_replace`, and a declined replace re-opens
    the name prompt with the previous entry prefilled.

    Returns
    -------
    str or None
        The confirmed name, or ``None`` once the name prompt is
        cancelled.
    """
    text = ""
    while True:
        name = ask_name(parent, title, text=text)
        if name is None:
            return None
        path = target(name)
        if not path.exists() or confirm_replace(parent, path, what):
            return name
        text = name


def ask_group_name(parent: QWidget | None) -> str | None:
    """Prompt for a group name ("Save Group…"): :func:`ask_save_name`
    over ``PVA_HOME/groups``, confirming before an existing ``.pyvt``
    of the same slug is replaced."""
    return ask_save_name(
        parent, "Save Group", lambda name: template_path(groups_dir(), name), "group"
    )


class GroupsMenu(QMenu):
    """The Groups menu (replaces Quick Add): Group / Ungroup / Stock ▸ /
    Saved ▸ / Save Group… (SCHEMA, "Groups"; "Templates" and "groups"
    are the same thing to the user, so the UI says "group" throughout
    -- code names, the ``.pyvt`` format, and the signal names below are
    unchanged).

    Signals
    -------
    groupRequested()
        Group pressed.
    ungroupRequested()
        Ungroup pressed.
    templateRequested(object)
        A Stock or Saved entry was picked -- the loaded
        :class:`~_pva.base.templates.Template`.
    saveTemplateRequested(str)
        "Save Group…" was confirmed with a non-blank name.

    Attributes
    ----------
    on_error : callable, optional
        ``on_error(message)`` -- called instead of raising when a
        picked template file fails to load (malformed or missing).
    """

    groupRequested = Signal()
    ungroupRequested = Signal()
    templateRequested = Signal(object)
    saveTemplateRequested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Groups", parent)
        self.on_error: Callable[[str], None] | None = None

        self._group_action = QAction("Group", self)
        apply_shortcut(self._group_action, "graph.group")
        self._group_action.triggered.connect(lambda *_a: self.groupRequested.emit())
        self._ungroup_action = QAction("Ungroup", self)
        apply_shortcut(self._ungroup_action, "graph.ungroup")
        self._ungroup_action.triggered.connect(lambda *_a: self.ungroupRequested.emit())
        self.addAction(self._group_action)
        self.addAction(self._ungroup_action)
        self.addSeparator()

        self._stock_menu = QMenu("Stock", self)
        _fill_template_menu(
            self._stock_menu, stock_groups(), self._on_template_picked
        )
        self.addMenu(self._stock_menu)

        self._templates_menu = QMenu("Saved", self)
        self._templates_menu.aboutToShow.connect(self._rebuild_templates_menu)
        self.addMenu(self._templates_menu)

        self.addSeparator()
        save_action = QAction("Save Group…", self)
        apply_shortcut(save_action, "graph.save_group")
        save_action.triggered.connect(lambda *_a: self._on_save_template())
        self.addAction(save_action)

    def refresh_stock(self) -> None:
        """Rebuild the Stock submenu from the stock groups now offered
        (a feature switch flipped at runtime shows or hides entries)."""
        clear_menu_tree(self._stock_menu)
        _fill_template_menu(
            self._stock_menu, stock_groups(), self._on_template_picked
        )

    def set_selection_state(self, n_selected: int, any_grouped: bool) -> None:
        """Enable/disable Group / Ungroup per :func:`groups_menu_spec`."""
        spec = groups_menu_spec(n_selected, any_grouped)
        self._group_action.setEnabled(spec["group"])
        self._ungroup_action.setEnabled(spec["ungroup"])

    def _rebuild_templates_menu(self) -> None:
        try:
            user = user_groups()
        except SessionError as exc:
            if self.on_error is not None:
                self.on_error(str(exc))
            user = TemplateTree()
        _fill_template_menu(self._templates_menu, user, self._on_template_picked)

    def _on_template_picked(self, path: Path) -> None:
        tmpl = load_template_or_report(path, self.on_error)
        if tmpl is not None:
            self.templateRequested.emit(tmpl)

    def _on_save_template(self) -> None:
        name = ask_group_name(self)
        if name is not None:
            self.saveTemplateRequested.emit(name)


# ---------------------------------------------------------------------------
# Edit menu
# ---------------------------------------------------------------------------


def text_entry_focused() -> bool:
    """True while the application's focus widget is a plain text-entry
    editor (:class:`QLineEdit` / :class:`QTextEdit` /
    :class:`QPlainTextEdit`) -- a spin box's own internal line edit is
    exactly such a :class:`QLineEdit`, so it is covered without special
    casing.  :class:`EditMenu`'s guard: while true, Qt's own
    widget-level Ctrl+Z/Ctrl+Shift+Z should run instead of the
    application's Undo/Redo."""
    widget = QApplication.focusWidget()
    return isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit))


class EditMenu(QMenu):
    """The Edit menu (SCHEMA "GUI surfaces"):
    Undo / Redo over one injected :class:`~_pva.controllers.history.
    HistoryController`, between File and Nodes in the menu bar
    (``views/menubar.py``'s ``build_menus``).

    Both actions' enabled state and label (carrying the pending
    action's own label, e.g. "Undo Connect") are re-derived from
    ``history``'s ``historyChanged`` signal alone -- this menu holds no
    state of its own.  A press while a text-entry widget has focus
    (:func:`text_entry_focused`) is a no-op here, letting Qt's own
    widget-level undo/redo run instead (module docstring).
    """

    def __init__(
        self, history: HistoryController, parent: QWidget | None = None
    ) -> None:
        super().__init__("Edit", parent)
        self._history = history
        self.undo_action = QAction("Undo", self)
        apply_shortcut(self.undo_action, "edit.undo")
        self.undo_action.triggered.connect(lambda *_a: self._trigger(history.undo))
        self.redo_action = QAction("Redo", self)
        apply_shortcut(self.redo_action, "edit.redo")
        self.redo_action.triggered.connect(lambda *_a: self._trigger(history.redo))
        self.addAction(self.undo_action)
        self.addAction(self.redo_action)
        history.historyChanged.connect(self.refresh)
        self.refresh()

    def _trigger(self, action: Callable[[], None]) -> None:
        if text_entry_focused():
            return
        action()

    def refresh(self) -> None:
        """Re-derive both actions' enabled state and label from the
        live history stacks -- the sole ``historyChanged`` handler."""
        can_undo = self._history.can_undo
        self.undo_action.setEnabled(can_undo)
        self.undo_action.setText(
            f"Undo {self._history.undo_label}" if can_undo else "Undo"
        )
        can_redo = self._history.can_redo
        self.redo_action.setEnabled(can_redo)
        self.redo_action.setText(
            f"Redo {self._history.redo_label}" if can_redo else "Redo"
        )


def open_external_url(url: str) -> bool:
    """Open ``url`` in the system browser; ``False`` when the desktop
    could not.  The module-level seam tests monkeypatch."""
    return bool(QDesktopServices.openUrl(QUrl(url)))


class HelpMenu(QMenu):
    """The Help menu: PyVisual Help, a separator, Report an Issue….

    The entries only emit signals; ``views/menubar.py`` opens the
    documentation and tracker URLs (:mod:`~_pva.views.branding`).

    Signals
    -------
    helpRequested()
        "PyVisual Help" was picked (or its shortcut pressed).
    feedbackRequested()
        "Report an Issue…" was picked.
    """

    helpRequested = Signal()
    feedbackRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Help", parent)
        help_action = QAction("PyVisual Help", self)
        apply_shortcut(help_action, "help.docs")
        help_action.triggered.connect(lambda *_a: self.helpRequested.emit())
        self.addAction(help_action)
        self.addSeparator()
        feedback_action = QAction("Report an Issue…", self)
        feedback_action.triggered.connect(lambda *_a: self.feedbackRequested.emit())
        self.addAction(feedback_action)
