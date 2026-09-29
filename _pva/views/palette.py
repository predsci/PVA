"""The quick-add palette: fuzzy type search over the node registry.

The Nodes menu is organized by family, which is the right shape for
browsing and the wrong one for a type you already know the name of --
five hops down a tree for a Slice.  This is the other half: one
keystroke (``palette.open``), type a few letters, Return.  Every
addable type is reachable here, which is why the keymap binds only the
handful of high-traffic ones.

The matching is a plain subsequence search with the usual palette
scoring -- prefix, word-boundary, and adjacency bonuses -- so ``'gv'``
finds GridVector and ``'conditional'`` surfaces the whole Conditionals
family through its menu path.  All of it (:func:`palette_entries`,
:func:`fuzzy_score`, :func:`rank_entries`) is pure and tests headless;
:class:`QuickAddPalette` is the thin Qt shell over the ranking, and it
only emits :attr:`~QuickAddPalette.accepted` -- placing the node is the
window's business.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..base.registries import NodeSpec
from ..utils.registry import Registry
from .menus import addable_specs
from .style import APP, METRICS, type_icon

__all__ = [
    "PaletteEntry",
    "palette_entries",
    "fuzzy_score",
    "rank_entries",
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


@dataclass(frozen=True, slots=True)
class PaletteEntry:
    """One addable type: its name and where the Nodes menu keeps it."""

    type_name: str
    menu_path: tuple[str, ...]

    @property
    def context(self) -> str:
        """The menu path as display / search text."""
        return " / ".join(self.menu_path)

    @property
    def label(self) -> str:
        """The palette row's text."""
        return f"{self.type_name}{SEPARATOR}{self.context}"


def palette_entries(registry: Registry[str, NodeSpec]) -> list[PaletteEntry]:
    """Every addable type as a :class:`PaletteEntry`, in registry order.

    Same rule as the Nodes menu (:func:`~_pva.views.menus.addable_specs`)
    -- Snapshot (empty ``menu_path``: created by Deep Copy, never added)
    is not offered.
    """
    return [
        PaletteEntry(type_name, tuple(spec.menu_path))
        for type_name, spec in addable_specs(registry)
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

    An entry matches on its type name or -- ranked below every name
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
            score = fuzzy_score(query, entry.type_name)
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


# ---------------------------------------------------------------------------
# The widget
# ---------------------------------------------------------------------------


class QuickAddPalette(QWidget):
    """A popup filter line over the ranked type list.

    Emits :attr:`accepted` with the chosen type name; the window adds
    the node (and decides where it lands).  Being a ``Qt.Popup`` it
    takes the keyboard while open and dismisses itself on Escape or on
    a click outside.

    Parameters
    ----------
    registry : Registry
        The node registry (``NODE_REGISTRY``); searched once at
        construction.
    parent : QWidget, optional
        The owning window.
    """

    accepted = Signal(str)

    def __init__(
        self,
        registry: Registry[str, NodeSpec],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._entries = palette_entries(registry)

        self.filter = QLineEdit(self)
        self.filter.setPlaceholderText("Add node…")
        self.filter.setClearButtonEnabled(True)
        self.list = QListWidget(self)
        self.list.setUniformItemSizes(True)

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
        self.filter.installEventFilter(self)

        self._refill("")

    # -- opening / closing ---------------------------------------------------

    def popup_at(self, global_pos: QPoint) -> None:
        """Show the palette at ``global_pos``, cleared and focused.

        The position is clamped to the screen: unlike a QMenu, a plain
        popup opened near an edge would simply hang off it.
        """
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
        """Route list navigation from the filter line to the list."""
        if (
            obj is self.filter
            and event.type() == QEvent.Type.KeyPress
            and event.key()
            in (
                Qt.Key.Key_Up,
                Qt.Key.Key_Down,
                Qt.Key.Key_PageUp,
                Qt.Key.Key_PageDown,
            )
        ):
            self.list.keyPressEvent(event)
            return True
        return super().eventFilter(obj, event)

    # -- contents ------------------------------------------------------------

    def _refill(self, text: str) -> None:
        """Rebuild the rows for the current filter text."""
        self.list.clear()
        limit = int(APP["palette_max_rows"])
        for entry in rank_entries(text, self._entries, limit=limit):
            item = QListWidgetItem(type_icon(entry.type_name), entry.label, self.list)
            item.setData(Qt.ItemDataRole.UserRole, entry.type_name)
        if self.list.count():
            self.list.setCurrentRow(0)

    def _accept_item(self, item: QListWidgetItem) -> None:
        self.close()
        self.accepted.emit(str(item.data(Qt.ItemDataRole.UserRole)))

    def _accept_current(self) -> None:
        """Return in the filter line takes the highlighted row (the top
        match unless the user arrowed down); no match is a no-op."""
        item = self.list.currentItem()
        if item is not None:
            self._accept_item(item)
