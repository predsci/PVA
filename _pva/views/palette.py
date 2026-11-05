"""The quick-add palette: fuzzy search over node types and group templates.

The Nodes menu is organized by family, which is the right shape for
browsing and the wrong one for a type you already know the name of --
five hops down a tree for a Slice.  This is the other half: one
keystroke (``palette.open``), type a few letters, Return.  Every
addable type is reachable here, which is why the keymap binds only the
handful of high-traffic ones.

The list is sectioned -- **Favorites** (the user's starred node types and
group templates, uncapped), **Nodes** and **Groups** (stock and saved
group templates), each capped separately -- and a favorited row also
appears in its home section marked with a star.  Right-clicking a row
adds or removes it from the favorites; ``Ctrl+D`` toggles the
highlighted row.  The chord is handled inside the palette itself rather
than registered as a keymap command: ``Ctrl+D`` is the app-wide copy
shortcut, and the palette is a popup, so main-window shortcuts never
fire while it is open.

The matching is a plain subsequence search with the usual palette
scoring -- prefix, word-boundary, and adjacency bonuses -- so ``'gv'``
finds GridVector and ``'conditional'`` surfaces the whole Conditionals
family through its menu path.  All of it (:func:`palette_entries`,
:func:`palette_group_entries`, :func:`fuzzy_score`, :func:`rank_entries`,
:func:`sectioned_results`) is pure and tests headless;
:class:`QuickAddPalette` is the thin Qt shell over the ranking, and it
only emits :attr:`~QuickAddPalette.accepted` -- placing the node or group
is the window's business.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication
from PySide6.QtWidgets import (
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QVBoxLayout,
    QWidget,
)

from ..base.favorites import FavoriteKey, Favorites, template_key
from ..base.registries import NodeSpec
from ..base.templates import TemplateTree
from ..utils.registry import Registry
from .menus import addable_specs
from .style import APP, CHROME, METRICS, qta_icon, type_icon

__all__ = [
    "PaletteEntry",
    "SECTIONS",
    "palette_entries",
    "palette_group_entries",
    "fuzzy_score",
    "rank_entries",
    "sectioned_results",
    "QuickAddPalette",
]

#: Score components (see :func:`fuzzy_score`; unmatched characters
#: cost one each, which is what keeps a long name from out-scoring a
#: tight match on a short one).
HIT = 10  # every matched character
CONSECUTIVE = 15  # matched right after the previous match
BOUNDARY = 20  # at a word start or a camel hump
START = 25  # the match begins at character 0
PATH_PENALTY = 60  # matched only in the menu path, not the type name

#: Separator between a row's type name and its menu path.
SEPARATOR = "   ·   "


#: The palette's sections, in display order.
SECTIONS: tuple[str, str, str] = ("Favorites", "Nodes", "Groups")

#: Item-data role carrying a row's section title.
_SECTION_ROLE = Qt.ItemDataRole.UserRole + 1


@dataclass(frozen=True, slots=True)
class PaletteEntry:
    """One addable thing: a node type or a group template.

    Parameters
    ----------
    kind : str
        ``"node"`` or ``"group"``.
    key : str
        The node type name, or the group's template key
        (:func:`~_pva.base.favorites.template_key`).
    name : str
        The display / search name (the type name, or the template's own
        name).
    menu_path : tuple of str
        Where the Nodes menu (or the Stock / Saved tree) keeps it.
    """

    kind: str
    key: str
    name: str
    menu_path: tuple[str, ...]

    @property
    def favorite_key(self) -> FavoriteKey:
        """The ``(kind, key)`` the favorites store records."""
        return (self.kind, self.key)

    @property
    def context(self) -> str:
        """The menu path as display / search text."""
        return " / ".join(self.menu_path)

    @property
    def label(self) -> str:
        """The palette row's text."""
        return f"{self.name}{SEPARATOR}{self.context}"


def palette_entries(registry: Registry[str, NodeSpec]) -> list[PaletteEntry]:
    """Every addable type as a :class:`PaletteEntry`, in registry order.

    Same rule as the Nodes menu (:func:`~_pva.views.menus.addable_specs`)
    -- Snapshot (empty ``menu_path``: created by Deep Copy, never added)
    is not offered.
    """
    return [
        PaletteEntry("node", type_name, type_name, tuple(spec.menu_path))
        for type_name, spec in addable_specs(registry)
    ]


def _walk_templates(
    tree: TemplateTree, prefix: tuple[str, ...]
) -> list[PaletteEntry]:
    entries: list[PaletteEntry] = []
    for folder, subtree in tree.folders:
        entries.extend(_walk_templates(subtree, (*prefix, folder)))
    for name, path in tree.entries:
        key = template_key(path)
        if key is not None:
            entries.append(PaletteEntry("group", key, name, prefix))
    return entries


def palette_group_entries(stock: TemplateTree, user: TemplateTree) -> list[PaletteEntry]:
    """One :class:`PaletteEntry` per group template: the stock tree under
    ``("Stock", <folder>...)`` and the saved tree under ``("Saved",
    <folder>...)``, each named by the template's own name.  A template
    outside both groups directories (no favorite key) is skipped."""
    return [
        *_walk_templates(stock, ("Stock",)),
        *_walk_templates(user, ("Saved",)),
    ]


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def _is_boundary(text: str, index: int) -> bool:
    """Is ``text[index]`` a word start -- first character, after a
    non-alphanumeric, or a camel hump (``GridVector``'s ``V``)?"""
    if index == 0:
        return True
    previous = text[index - 1]
    if not previous.isalnum():
        return True
    return previous.islower() and text[index].isupper()


def fuzzy_score(query: str, text: str) -> int | None:
    """Score ``query`` as a subsequence of ``text``; None if it is not.

    Higher is better.  Matching is case-insensitive and greedy from the
    left (leftmost matching decides *existence* exactly, so nothing
    matchable is missed); the score then rewards matches that start at
    the beginning, land on word boundaries, and run consecutively, and
    charges a character for every part of the name the query did *not*
    cover -- without which the boundary bonuses in a long name outrank
    a tight match in a short one (``'sli'`` would rank a hypothetical
    StackLineIndex over Slice).  An empty query scores 0 -- everything
    matches equally, which leaves the caller's order intact.
    """
    if not query:
        return 0
    folded = text.casefold()
    score = 0
    index = 0
    previous = -2
    first = -1
    for char in query.casefold():
        index = folded.find(char, index)
        if index < 0:
            return None
        if first < 0:
            first = index
        score += HIT
        if index == previous + 1:
            score += CONSECUTIVE
        if _is_boundary(text, index):
            score += BOUNDARY
        previous = index
        index += 1
    if first == 0:
        score += START
    return score - first - (len(text) - len(query))


def rank_entries(
    query: str,
    entries: list[PaletteEntry],
    limit: int | None = None,
) -> list[PaletteEntry]:
    """The entries matching ``query``, best first.

    An entry matches on its name or -- ranked below every name
    match, via :data:`PATH_PENALTY` -- on its menu path, so
    ``'conditional'`` brings up the Conditionals family.  Ties keep
    registry order.  An empty
    query returns everything unranked.

    Parameters
    ----------
    query : str
        The user's text; surrounding whitespace is ignored.
    entries : list of PaletteEntry
        The searchable set (:func:`palette_entries`).
    limit : int, optional
        Keep at most this many rows.
    """
    query = query.strip()
    if not query:
        ranked = list(entries)
    else:
        scored: list[tuple[int, int, PaletteEntry]] = []
        for order, entry in enumerate(entries):
            score = fuzzy_score(query, entry.name)
            in_path = fuzzy_score(query, entry.context)
            if in_path is not None:
                in_path -= PATH_PENALTY
                score = in_path if score is None else max(score, in_path)
            if score is None:
                continue
            scored.append((-score, order, entry))
        scored.sort(key=lambda row: row[:2])
        ranked = [entry for _score, _order, entry in scored]
    return ranked if limit is None else ranked[:limit]


def sectioned_results(
    query: str,
    entries: list[PaletteEntry],
    favorites: Iterable[FavoriteKey],
    limit: int | None = None,
) -> list[tuple[str, list[PaletteEntry]]]:
    """The palette's rows grouped into :data:`SECTIONS`, empty sections
    omitted.

    The Favorites section holds the matching favorited entries --
    store order on an empty query, ranked otherwise -- and is never
    capped.  Nodes and Groups hold every matching entry of that kind
    (:func:`rank_entries`), each capped at ``limit``; a favorited entry
    appears in its home section too.

    Parameters
    ----------
    query : str
        The user's text.
    entries : list of PaletteEntry
        Node entries and group entries together.
    favorites : iterable of (kind, key)
        The favorites in store order.
    limit : int, optional
        Per-section cap for Nodes and Groups.
    """
    by_key = {entry.favorite_key: entry for entry in entries}
    starred = [by_key[key] for key in favorites if key in by_key]
    sections = [
        (SECTIONS[0], rank_entries(query, starred)),
        (
            SECTIONS[1],
            rank_entries(query, [e for e in entries if e.kind == "node"], limit),
        ),
        (
            SECTIONS[2],
            rank_entries(query, [e for e in entries if e.kind == "group"], limit),
        ),
    ]
    return [(title, rows) for title, rows in sections if rows]


# ---------------------------------------------------------------------------
# The widget
# ---------------------------------------------------------------------------


class QuickAddPalette(QWidget):
    """A popup filter line over the sectioned, ranked list.

    Emits :attr:`accepted` with the chosen row's ``(kind, key)``; the
    window adds the node or group (and decides where it lands).  Being a
    ``Qt.Popup`` it takes the keyboard while open and dismisses itself
    on Escape or on a click outside.

    Parameters
    ----------
    registry : Registry
        The node registry (``NODE_REGISTRY``); searched at construction
        and again by :meth:`refresh_node_entries`.
    parent : QWidget, optional
        The owning window.
    groups_provider : callable, optional
        ``groups_provider() -> (stock, user)`` -- the group-template
        trees, re-read on every :meth:`popup_at` so a group saved
        mid-session is searchable.  Without one, no Groups section.
    favorites : Favorites, optional
        The favorites store behind the Favorites section, the star
        marks, and the toggle gestures.  Without one, no favorites.
    """

    accepted = Signal(str, str)

    def __init__(
        self,
        registry: Registry[str, NodeSpec],
        parent: QWidget | None = None,
        *,
        groups_provider: Callable[[], tuple[TemplateTree, TemplateTree]] | None = None,
        favorites: Favorites | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._registry = registry
        self._node_entries = palette_entries(registry)
        self._group_entries: list[PaletteEntry] = []
        self._groups_provider = groups_provider
        self._favorites = favorites

        self.filter = QLineEdit(self)
        self.filter.setPlaceholderText("Add node…")
        self.filter.setClearButtonEnabled(True)
        self.list = QListWidget(self)
        self.list.setUniformItemSizes(True)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        layout = QVBoxLayout(self)
        margin = int(METRICS["chrome_padding_wide"])
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(int(METRICS["chrome_padding"]))
        layout.addWidget(self.filter)
        layout.addWidget(self.list)
        width, height = int(APP["palette_width"]), int(APP["palette_height"])
        self.setFixedWidth(width)
        self.resize(width, height)

        self.filter.textChanged.connect(self._refill)
        self.filter.returnPressed.connect(self._accept_current)
        self.list.itemClicked.connect(self._accept_item)
        self.list.itemActivated.connect(self._accept_item)
        self.list.customContextMenuRequested.connect(self._on_context_menu)
        self.filter.installEventFilter(self)

        self.refresh_entries()
        self._refill("")

    @property
    def _entries(self) -> list[PaletteEntry]:
        return [*self._node_entries, *self._group_entries]

    def refresh_node_entries(self) -> None:
        """Rebuild the node entries from the registry's current gated
        state (a feature switch flipped at runtime)."""
        self._node_entries = palette_entries(self._registry)

    def refresh_entries(self) -> None:
        """Rebuild the group entries from the groups provider (a failing
        provider leaves the previous group entries in place)."""
        if self._groups_provider is None:
            return
        try:
            stock, user = self._groups_provider()
        except Exception:  # noqa: BLE001 -- keep the previous groups
            return
        self._group_entries = palette_group_entries(stock, user)

    # -- opening / closing ---------------------------------------------------

    def popup_at(self, global_pos: QPoint) -> None:
        """Show the palette at ``global_pos``, cleared and focused.

        The position is clamped to the screen: unlike a QMenu, a plain
        popup opened near an edge would simply hang off it.
        """
        self.refresh_entries()
        self.filter.clear()  # also refills, unless it was already empty
        self._refill("")
        self.move(self._on_screen(global_pos))
        self.show()
        self.filter.setFocus(Qt.FocusReason.PopupFocusReason)

    def _on_screen(self, global_pos: QPoint) -> QPoint:
        """``global_pos`` pulled back far enough for the popup to fit."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return global_pos
        area = screen.availableGeometry()
        x = min(global_pos.x(), area.right() - self.width())
        y = min(global_pos.y(), area.bottom() - self.height())
        return QPoint(max(x, area.left()), max(y, area.top()))

    def eventFilter(self, obj: Any, event: Any) -> bool:  # noqa: N802
        """Route list navigation from the filter line to the list, and
        ``Ctrl+D`` to the favorite toggle."""
        if obj is self.filter and event.type() == QEvent.Type.KeyPress:
            if event.key() in (
                Qt.Key.Key_Up,
                Qt.Key.Key_Down,
                Qt.Key.Key_PageUp,
                Qt.Key.Key_PageDown,
            ):
                self.list.keyPressEvent(event)
                return True
            if (
                event.key() == Qt.Key.Key_D
                and event.modifiers() == Qt.KeyboardModifier.ControlModifier
            ):
                self._toggle_current()
                return True
        return super().eventFilter(obj, event)

    # -- contents ------------------------------------------------------------

    def _refill(self, text: str) -> None:
        """Rebuild the section headers and rows for the current filter
        text; the first real row is selected."""
        self.list.clear()
        limit = int(APP["palette_max_rows"])
        favorites = self._favorites if self._favorites is not None else ()
        muted = QColor(CHROME["text_muted"])
        for title, rows in sectioned_results(text, self._entries, favorites, limit):
            header = QListWidgetItem(title, self.list)
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            header.setForeground(muted)
            header.setData(Qt.ItemDataRole.UserRole, None)
            for entry in rows:
                starred = (
                    self._favorites is not None
                    and entry.favorite_key in self._favorites
                )
                icon = (
                    type_icon(entry.name)
                    if entry.kind == "node"
                    else qta_icon("mdi.group")
                )
                item = QListWidgetItem(
                    icon, ("★ " if starred else "") + entry.label, self.list
                )
                item.setData(Qt.ItemDataRole.UserRole, entry.favorite_key)
                item.setData(_SECTION_ROLE, title)
        self._select_first_row()

    def _select_first_row(self) -> None:
        for row in range(self.list.count()):
            if self.list.item(row).data(Qt.ItemDataRole.UserRole) is not None:
                self.list.setCurrentRow(row)
                return

    def _accept_item(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if data is None:  # a section header
            return
        self.close()
        kind, key = data
        self.accepted.emit(str(kind), str(key))

    def _accept_current(self) -> None:
        """Return in the filter line takes the highlighted row (the top
        match unless the user arrowed down); no match is a no-op."""
        item = self.list.currentItem()
        if item is not None:
            self._accept_item(item)

    # -- favorites -----------------------------------------------------------

    def _row_menu(self, item: QListWidgetItem) -> QMenu | None:
        """The row's right-click menu -- one Add to / Remove from
        Favorites action -- or None for a header or without a store."""
        data = item.data(Qt.ItemDataRole.UserRole)
        if data is None or self._favorites is None:
            return None
        menu = QMenu(self)
        label = (
            "Remove from Favorites" if tuple(data) in self._favorites else "Add to Favorites"
        )
        action = QAction(label, menu)
        action.triggered.connect(lambda *_a, d=tuple(data): self._toggle(d))
        menu.addAction(action)
        return menu

    def _on_context_menu(self, pos: QPoint) -> None:
        item = self.list.itemAt(pos)
        if item is None:
            return
        menu = self._row_menu(item)
        if menu is not None:
            menu.exec(self.list.viewport().mapToGlobal(pos))

    def _toggle_current(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if data is not None:
            self._toggle(tuple(data), section=item.data(_SECTION_ROLE))

    def _toggle(self, entry: FavoriteKey, section: str | None = None) -> None:
        """Flip ``entry`` in the store and refill, keeping the filter
        text and re-selecting the same row (in its section when it is
        still there)."""
        if self._favorites is None:
            return
        row = self.list.currentRow()
        self._favorites.toggle(entry)
        self._refill(self.filter.text())
        match = None
        for index in range(self.list.count()):
            item = self.list.item(index)
            data = item.data(Qt.ItemDataRole.UserRole)
            if data is None or tuple(data) != entry:
                continue
            if section is None or item.data(_SECTION_ROLE) == section:
                match = index
                break
            if match is None:
                match = index
        if match is not None:
            self.list.setCurrentRow(match)
        elif self.list.count():
            row = max(0, min(row, self.list.count() - 1))
            if self.list.item(row).data(Qt.ItemDataRole.UserRole) is None:
                self._select_first_row()
            else:
                self.list.setCurrentRow(row)
