"""Favorites surfaces: the Favorites menu and the glue that connects the
favorites store (:mod:`~_pva.base.favorites`) to the window.

The top-level **Favorites** menu lists the favorited node types (a pick
adds the node, cascading like the Nodes menu) and favorited group
templates (a pick drops the template like a Groups ▸ Stock entry).  It
rebuilds on every ``aboutToShow`` from the store, dropping entries whose
node type or template file no longer exists.  The module also holds the
small pure helpers the canvas context menus use (:func:`node_favorite_
option`, :func:`favorite_rows`) and the two window-level handlers that
do real work: :func:`save_selection_as_favorite` (a canvas group's
"Add to Favorites…" saves the selection as a group template and
favorites it in one step, since a canvas group does not record which
template it came from) and :func:`on_palette_accepted`.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QWidget

from ..base.favorites import (
    Favorites,
    prune_missing,
    resolve_groups,
    template_key,
    template_path,
)
from ..base.registries import NodeSpec
from ..base.templates import Template, TemplateTree
from ..utils.registry import Registry
from .menus import (
    _fill_favorites_menu,
    _MenuClickTracker,
    _trigger_add,
    addable_specs,
    ask_group_name,
    load_template_or_report,
)

__all__ = [
    "GROUP_FAVORITE_LABEL",
    "CLEAR_FAVORITES_LABEL",
    "node_favorite_label",
    "node_favorite_option",
    "favorite_rows",
    "FavoritesMenu",
    "save_selection_as_favorite",
    "on_palette_accepted",
]

#: The group context-menu entry's text.
GROUP_FAVORITE_LABEL = "Add to Favorites…"

#: The Favorites menu's clear-all entry.
CLEAR_FAVORITES_LABEL = "Clear Favorites"


def node_favorite_label(favorites: Favorites, type_name: str) -> str:
    """The node context-menu entry's text for ``type_name``: "Remove
    from Favorites" while it is a favorite, else "Add to Favorites"."""
    if ("node", type_name) in favorites:
        return "Remove from Favorites"
    return "Add to Favorites"


def node_favorite_option(
    favorites: Favorites, type_name: str
) -> tuple[str, Callable[[], None]]:
    """``(label, callback)`` for a node type's favorites toggle."""
    return (
        node_favorite_label(favorites, type_name),
        partial(favorites.toggle, ("node", type_name)),
    )


def favorite_rows(
    favorites: Favorites,
    registry: Registry[str, NodeSpec],
    stock: TemplateTree,
    user: TemplateTree,
) -> tuple[list[str], list[tuple[str, str, Path]]]:
    """The favorites that still exist, split by kind: the node type
    names and the group ``(key, label, path)`` rows, each in store
    order."""
    names = {type_name for type_name, _spec in addable_specs(registry)}
    kept = prune_missing(favorites.entries, names)
    nodes = [key for kind, key in kept if kind == "node"]
    groups = resolve_groups(
        [key for kind, key in kept if kind == "group"], stock, user
    )
    return nodes, groups


class FavoritesMenu(QMenu):
    """The top-level Favorites menu.

    Parameters
    ----------
    favorites : Favorites
        The store behind the menu.
    registry : Registry
        The node registry (``NODE_REGISTRY``).
    on_add : callable
        ``on_add(type_name, position, *, cascade)`` -- the app's
        ``_on_add_node``.
    groups_provider : callable, optional
        ``groups_provider() -> (stock, user)``; without one the menu
        lists no groups.
    parent : QWidget, optional
        The menu's Qt parent.

    Signals
    -------
    templateRequested(object)
        A group entry was picked -- the loaded
        :class:`~_pva.base.templates.Template`.

    Attributes
    ----------
    on_error : callable, optional
        ``on_error(message)`` -- called instead of raising when a picked
        template file fails to load.
    """

    templateRequested = Signal(object)

    def __init__(
        self,
        favorites: Favorites,
        registry: Registry[str, NodeSpec],
        on_add: Callable[..., None],
        groups_provider: Callable[[], tuple[TemplateTree, TemplateTree]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Favorites", parent)
        self._favorites = favorites
        self._registry = registry
        self._on_add = on_add
        self._groups_provider = groups_provider
        self.on_error: Callable[[str], None] | None = None
        self._tracker = _MenuClickTracker()
        self.aboutToHide.connect(self._tracker.mark)
        self.aboutToShow.connect(self.rebuild)
        self.rebuild()

    def rebuild(self) -> None:
        """Re-derive the rows from the store and the current group
        trees."""
        stock, user = (
            self._groups_provider()
            if self._groups_provider is not None
            else (TemplateTree(), TemplateTree())
        )
        nodes, groups = favorite_rows(self._favorites, self._registry, stock, user)
        self.set_rows(nodes, groups)

    def set_rows(
        self, nodes: list[str], groups: list[tuple[str, str, Path]]
    ) -> None:
        """Show exactly these rows -- node type names, then group
        ``(key, label, path)`` entries (the test entry point under
        :meth:`rebuild`) -- then, after a separator, "Clear Favorites"
        (File ▸ Open Recent's "Clear Recent" counterpart: empties the
        store in one step, enabled while the store holds any entry,
        stale ones included)."""
        _fill_favorites_menu(
            self,
            nodes,
            [(label, path) for _key, label, path in groups],
            self._pick_node,
            self._pick_group,
        )
        self.addSeparator()
        clear_action = QAction(CLEAR_FAVORITES_LABEL, self)
        clear_action.setEnabled(len(self._favorites) > 0)
        clear_action.triggered.connect(lambda *_a: self._favorites.clear())
        self.addAction(clear_action)

    def _pick_node(self, type_name: str) -> None:
        _trigger_add(self._on_add, type_name, self._tracker)

    def _pick_group(self, path: Path) -> None:
        tmpl: Template | None = load_template_or_report(path, self.on_error)
        if tmpl is not None:
            self.templateRequested.emit(tmpl)


def save_selection_as_favorite(window: Any) -> None:
    """Save the selected nodes as a group template (a name prompt) and
    favorite it; a cancelled prompt or failed save does nothing."""
    name = ask_group_name(window)
    if name is None:
        return
    path = window.core.editing.save_selection_as_template(name)
    if path is None:
        return
    key = template_key(path)
    if key is not None:
        window.favorites.add(("group", key))


def on_palette_accepted(window: Any, kind: str, key: str) -> None:
    """Place the palette's pick: a node type at the palette's position,
    or a group template anchored there."""
    if kind == "node":
        window._on_add_node(key, window._palette_pos)
        return
    path = template_path(key)
    if path is None or not path.exists():
        window._template_error(f"favorite group not found: {key}")
        return
    tmpl = load_template_or_report(path, window._template_error)
    if tmpl is not None:
        window.core.editing.add_template(tmpl, anchor=window._palette_pos)
