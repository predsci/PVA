"""The PVA home folder: one platform-appropriate directory holding
every user artifact -- per-user configuration (under ``user-settings/``),
groups, project templates, sessions, and caches (SCHEMA, "Global
settings" / "User data folder").

Resolution order, checked **on every call** (never cached at import,
so a test's ``monkeypatch``/``PVA_HOME`` override always takes effect):

1. ``$PVA_HOME``, if set.
2. Otherwise the platform default:

   - macOS -- ``~/Library/Application Support/pva``
   - Linux -- ``$XDG_DATA_HOME/pva`` or ``~/.local/share/pva``
   - Windows -- ``%APPDATA%/pva``

Nothing here creates a directory -- :func:`ensure_dir` is the one
mkdir-on-demand seam, called by whichever module is about to write into
a subfolder (session save, template save, the fetch cache, ...).
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

__all__ = [
    "USER_SETTINGS_DIRNAME",
    "pva_home",
    "config_dir",
    "groups_dir",
    "templates_dir",
    "sessions_dir",
    "cache_dir",
    "screenshots_dir",
    "exports_dir",
    "ensure_dir",
    "canonical_path",
    "atomic_target",
]

#: Subfolder of the PVA home holding every per-user configuration
#: file (see :func:`config_dir`).
USER_SETTINGS_DIRNAME = "user-settings"


def pva_home() -> Path:
    """The PVA home directory: ``$PVA_HOME`` if set, else the
    platform default (macOS ``~/Library/Application Support/pva``,
    Linux ``$XDG_DATA_HOME/pva`` or ``~/.local/share/pva``, Windows
    ``%APPDATA%/pva``).  Resolved fresh on every call -- never cached
    at import time."""
    override = os.environ.get("PVA_HOME")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path("~/Library/Application Support/pva").expanduser()
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "pva"
        return Path("~/AppData/Roaming/pva").expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "pva"
    return Path("~/.local/share/pva").expanduser()


def config_dir() -> Path:
    """Where the per-user configuration files live --
    ``settings.yaml``, ``style.toml``, ``plotter.toml``,
    ``recent.yaml``, ``favorites.yaml`` and ``layout.yaml`` -- the
    ``user-settings`` subfolder of :func:`pva_home`."""
    return pva_home() / USER_SETTINGS_DIRNAME


def groups_dir() -> Path:
    """Where user-saved groups (``*.pyvt``) live."""
    return pva_home() / "groups"


def templates_dir() -> Path:
    """Where user-saved project templates (``*.pyv``) live."""
    return pva_home() / "templates"


def sessions_dir() -> Path:
    """Where session files (``*.pyv``) default to."""
    return pva_home() / "sessions"


def cache_dir() -> Path:
    """Where materialization caches (e.g. the spacecraft fetch cache)
    live."""
    return pva_home() / "cache"


def screenshots_dir() -> Path:
    """Where Screenshot saves viewport screenshots by default (SCHEMA,
    "Capture")."""
    return pva_home() / "screenshots"


def exports_dir() -> Path:
    """Where an Exporter's cache destination writes files by default."""
    return cache_dir() / "exports"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and its parents) if missing; return it
    unchanged.  The one mkdir-on-demand seam -- resolving a path above
    never touches the filesystem."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def canonical_path(path: str | os.PathLike[str]) -> str:
    """``path`` with ``~`` expanded and symlinks resolved -- the one
    normalization both sides of a file comparison use (macOS ``/tmp``
    versus ``/private/tmp``, symlinked home folders)."""
    return os.path.realpath(os.path.expanduser(os.fspath(path)))


@contextmanager
def atomic_target(path: Path) -> Iterator[Path]:
    """Yield a hidden sibling temp file for ``path`` and swap it in on
    success.

    The target is never truncated in place: a reader still holding the
    previous file open keeps its inode, and a failed write leaves the
    previous file intact (the temp file is removed).  The parent
    directory must already exist.

    Parameters
    ----------
    path : Path
        The final destination.
    """
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
