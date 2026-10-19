"""Favorites: the Favorites menu's and the palette's backing store.

``<PVA_HOME>/user-settings/favorites.yaml`` holds an ordered list of
``{kind, key}`` mappings.  ``kind`` is ``"node"`` (``key`` is a node
type name) or ``"group"`` (``key`` is a group-template key, see
:func:`template_key`).  Pure and Qt-free, like
:mod:`~_pva.base.recents`: the Favorites menu and the quick-add palette
rebuild their rows from whatever the :class:`Favorites` store reports,
after :func:`prune_missing` drops entries whose node type or template
no longer exists -- display-time only, the file is never rewritten for
a stale entry.

A group favorite is keyed by *template*, not by canvas group: a stock
template is ``"stock:<relative path>"`` and a saved one
``"user:<relative path>"``, the path being relative to the stock /
saved groups directory with the ``.pyvt`` suffix removed and ``/``
separators.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator
from pathlib import Path

import yaml

from ..utils.typing import PathLike
from .paths import config_dir, groups_dir
from .templates import TEMPLATE_EXTENSION, TemplateTree, stock_groups_dir

__all__ = [
    "FAVORITES_FILENAME",
    "FavoriteKey",
    "Favorites",
    "favorites_path",
    "template_key",
    "template_path",
    "load_favorites",
    "save_favorites",
    "prune_missing",
    "resolve_groups",
]

#: The favorites filename, under the PVA home.
FAVORITES_FILENAME = "favorites.yaml"

#: ``(kind, key)`` -- kind ``"node"`` (type name) or ``"group"``
#: (template key).
FavoriteKey = tuple[str, str]

_KINDS = ("node", "group")
_ORIGINS = {"stock": stock_groups_dir, "user": groups_dir}


def favorites_path() -> Path:
    """Where the favorites list lives -- ``<PVA_HOME>/user-settings/favorites.yaml``,
    resolved fresh on every call so a test's ``PVA_HOME`` override
    always takes effect."""
    return config_dir() / FAVORITES_FILENAME


def template_key(path: PathLike) -> str | None:
    """The favorite key of a group-template file: ``"stock:<rel>"`` or
    ``"user:<rel>"``, or None when ``path`` lies under neither groups
    directory."""
    resolved = Path(path).expanduser().resolve()
    for origin, root_fn in _ORIGINS.items():
        try:
            rel = resolved.relative_to(root_fn().resolve())
        except ValueError:
            continue
        return f"{origin}:{rel.with_suffix('').as_posix()}"
    return None


def template_path(key: str) -> Path | None:
    """The template file a :func:`template_key` names (the inverse), or
    None for a malformed key or one escaping its directory.  Existence
    is not checked."""
    origin, sep, rel = key.partition(":")
    if not sep or origin not in _ORIGINS or not rel:
        return None
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    root = _ORIGINS[origin]()
    return root.joinpath(*parts).with_name(parts[-1] + TEMPLATE_EXTENSION)


def _normalize(items: Iterable[object]) -> list[FavoriteKey]:
    """Well-formed ``(kind, key)`` pairs only, deduplicated in order."""
    out: list[FavoriteKey] = []
    for item in items:
        if isinstance(item, dict):
            kind, key = item.get("kind"), item.get("key")
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            kind, key = item
        else:
            continue
        if kind not in _KINDS or not isinstance(key, str) or not key:
            continue
        if (kind, key) not in out:
            out.append((kind, key))
    return out


def load_favorites(path: PathLike | None = None) -> list[FavoriteKey]:
    """The favorites list in saved order.

    Tolerant: a missing file, invalid YAML, or a non-list top level
    returns ``[]``; items that are not mappings with a known ``kind``
    and a string ``key`` are dropped, duplicates collapsed.

    Parameters
    ----------
    path : path-like, optional
        Override :func:`favorites_path` (used by tests).
    """
    target = Path(path).expanduser() if path is not None else favorites_path()
    if not target.exists():
        return []
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return _normalize(item for item in data if isinstance(item, dict))


def save_favorites(
    entries: Iterable[FavoriteKey], path: PathLike | None = None
) -> Path:
    """Write ``entries`` as ``[{kind, key}, ...]``, creating parent
    directories.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else favorites_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = [{"kind": kind, "key": key} for kind, key in entries]
    target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return target


def prune_missing(
    entries: Iterable[FavoriteKey], type_names: Collection[str]
) -> list[FavoriteKey]:
    """``entries`` without node types not in ``type_names`` and group
    templates whose file is gone.  Pure -- applied at display time, so a
    stale entry is never rewritten to disk just to hide it."""
    out: list[FavoriteKey] = []
    for kind, key in entries:
        if kind == "node":
            if key in type_names:
                out.append((kind, key))
        else:
            path = template_path(key)
            if path is not None and path.exists():
                out.append((kind, key))
    return out


def resolve_groups(
    keys: Iterable[str], stock: TemplateTree, user: TemplateTree
) -> list[tuple[str, str, Path]]:
    """``(key, label, path)`` for each group key, in key order, with the
    label the template tree reports (``"Readers / MAS Reader"``); a key
    whose template is in neither tree is skipped."""
    labels: dict[Path, str] = {}
    for tree in (stock, user):
        for label, path in tree.iter_paths():
            labels[path.resolve()] = label
    out: list[tuple[str, str, Path]] = []
    for key in keys:
        path = template_path(key)
        if path is None:
            continue
        label = labels.get(path.resolve())
        if label is not None:
            out.append((key, label, path))
    return out


class Favorites:
    """An ordered, deduplicated favorites store.

    Every change notifies the subscribers once and, with ``autosave``,
    rewrites the file; a no-op change does neither.

    Parameters
    ----------
    entries : iterable of (kind, key), optional
        The initial contents.
    path : path-like, optional
        Override :func:`favorites_path`.
    autosave : bool
        Write the file after every change (default True).
    """

    def __init__(
        self,
        entries: Iterable[FavoriteKey] = (),
        path: PathLike | None = None,
        *,
        autosave: bool = True,
    ) -> None:
        self._entries: list[FavoriteKey] = _normalize(entries)
        self._path = path
        self._autosave = autosave
        self._subscribers: list[Callable[[], None]] = []

    @classmethod
    def load(cls, path: PathLike | None = None, *, autosave: bool = True) -> Favorites:
        """A store holding what :func:`load_favorites` reads."""
        return cls(load_favorites(path), path, autosave=autosave)

    # -- reading -------------------------------------------------------------

    @property
    def entries(self) -> list[FavoriteKey]:
        """Every favorite, in order (a copy)."""
        return list(self._entries)

    @property
    def nodes(self) -> list[str]:
        """The favorited node type names, in order."""
        return [key for kind, key in self._entries if kind == "node"]

    @property
    def groups(self) -> list[str]:
        """The favorited group-template keys, in order."""
        return [key for kind, key in self._entries if kind == "group"]

    def __contains__(self, entry: object) -> bool:
        return entry in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[FavoriteKey]:
        return iter(list(self._entries))

    # -- changing ------------------------------------------------------------

    def add(self, entry: FavoriteKey) -> bool:
        """Append ``entry``; False when already present."""
        if entry in self._entries or not _normalize([entry]):
            return False
        self._entries.append(entry)
        self._changed()
        return True

    def remove(self, entry: FavoriteKey) -> bool:
        """Drop ``entry``; False when absent."""
        if entry not in self._entries:
            return False
        self._entries.remove(entry)
        self._changed()
        return True

    def toggle(self, entry: FavoriteKey) -> bool:
        """Add ``entry`` when absent, else remove it; True when it is a
        favorite afterward."""
        if entry in self._entries:
            self.remove(entry)
            return False
        return self.add(entry)

    def clear(self) -> bool:
        """Drop every entry (the Favorites menu's "Clear Favorites");
        False when already empty."""
        if not self._entries:
            return False
        self._entries.clear()
        self._changed()
        return True

    def rename(self, old: FavoriteKey, new: FavoriteKey) -> bool:
        """Replace ``old`` with ``new`` in place; False when ``old`` is
        absent or ``new`` is already a different entry."""
        if old not in self._entries or old == new:
            return False
        if new in self._entries or not _normalize([new]):
            return False
        self._entries[self._entries.index(old)] = new
        self._changed()
        return True

    def subscribe(self, callback: Callable[[], None]) -> None:
        """Call ``callback()`` after every change."""
        self._subscribers.append(callback)

    def _changed(self) -> None:
        if self._autosave:
            save_favorites(self._entries, self._path)
        for callback in list(self._subscribers):
            callback()
