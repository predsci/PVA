"""Recent sessions: the File > Open Recent ▸ submenu's backing store.

``<PVA_HOME>/user-settings/recent.yaml`` holds up to :data:`MAX_RECENTS` absolute
session-file path strings, newest first, deduplicated by absolute path.
Pure and Qt-free, like ``base/templates.py``'s discovery functions: the
Open Recent submenu (``views/menus.py``'s ``FileMenu``) rebuilds itself
on every ``aboutToShow`` from whatever ``SessionFiles.recents()``
reports, after running :func:`prune_missing` over the loaded list -- a
path deleted since the last save silently drops off the menu instead of
erroring.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ..utils.typing import PathLike
from .paths import config_dir

__all__ = [
    "RECENTS_FILENAME",
    "MAX_RECENTS",
    "recents_path",
    "normalize_entry",
    "load_recents",
    "save_recents",
    "push_recent",
    "clear_recents",
    "prune_missing",
]

#: The recents-list filename, under the PVA home (beside
#: ``settings.yaml`` / ``style.toml``).
RECENTS_FILENAME = "recent.yaml"

#: The maximum number of entries the list retains.
MAX_RECENTS = 10


def recents_path() -> Path:
    """Where the recents list lives -- ``<PVA_HOME>/user-settings/recent.yaml``,
    resolved fresh on every call (like every other PVA-home path, so a
    test's ``PVA_HOME`` override always takes effect)."""
    return config_dir() / RECENTS_FILENAME


def normalize_entry(entry: PathLike) -> str:
    """One recents entry, normalized to an absolute path string.

    Absolutized (against the current working directory, when relative)
    but never symlink-resolved -- a recent session keeps the path the
    user actually saved/opened, even when it is reached through a
    symlink.
    """
    return str(Path(entry).expanduser().absolute())


def load_recents(path: PathLike | None = None) -> list[str]:
    """The recents list, newest first.

    Tolerant: a missing file, a file that is not valid YAML, or a
    document whose top level is not a list all return ``[]`` rather
    than raising; a non-string item in an otherwise valid list is
    silently dropped.

    Parameters
    ----------
    path : path-like, optional
        Override :func:`recents_path` (used by tests).
    """
    target = Path(path).expanduser() if path is not None else recents_path()
    if not target.exists():
        return []
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [entry for entry in data if isinstance(entry, str)]


def save_recents(entries: list[str], path: PathLike | None = None) -> Path:
    """Write ``entries`` verbatim (the caller's job to cap/dedup/order --
    see :func:`push_recent`).

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else recents_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(list(entries), sort_keys=False), encoding="utf-8")
    return target


def push_recent(entry: PathLike, path: PathLike | None = None) -> list[str]:
    """Record ``entry`` as the most recent: normalized
    (:func:`normalize_entry`), deduplicated against the existing list,
    moved to the front, capped at :data:`MAX_RECENTS`, persisted, and
    returned.
    """
    normalized = normalize_entry(entry)
    entries = [e for e in load_recents(path) if e != normalized]
    entries.insert(0, normalized)
    del entries[MAX_RECENTS:]
    save_recents(entries, path)
    return entries


def clear_recents(path: PathLike | None = None) -> Path:
    """Empty the recents list.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    return save_recents([], path)


def prune_missing(entries: list[str]) -> list[str]:
    """``entries`` with any path that no longer exists on disk dropped.

    Pure -- applied by the caller when building the Open Recent submenu,
    so a stale entry is never itself rewritten to disk just for
    display.
    """
    return [entry for entry in entries if Path(entry).exists()]
