"""Pane-dock layout persistence: the dockable bottom panes' sidecar.

``<PVA_HOME>/user-settings/layout.yaml`` holds the main window's Qt-serialized
geometry and dock state (``QMainWindow.saveGeometry`` /
``saveState``), base64-encoded -- mirrors ``base/recents.py``'s shape
(pure, Qt-free, tolerant loader) so :mod:`~_pva.views.pane_docks` can
round-trip the arrangement (tab/split/float, sizes) and the window's
own geometry across launches without either module importing Qt here.

``LAYOUT_VERSION`` is both the sidecar file's own ``version:`` field
and the version passed to ``QMainWindow.saveState``/``restoreState``
(Qt's own versioning for the dock-state blob) -- bumping one bumps the
other, so a stale blob from an old Qt-state layout is refused by
``restoreState`` itself, not just by this loader.  Pre-release: no
migration -- a version mismatch, or any other malformed sidecar, is
tolerated (``None``) rather than raising, and the caller falls back to
the default arrangement.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..utils.typing import PathLike
from .paths import config_dir

__all__ = [
    "LAYOUT_FILENAME",
    "LAYOUT_VERSION",
    "LayoutState",
    "layout_path",
    "load_layout",
    "save_layout",
]

#: The pane-layout sidecar filename, under the PVA home (beside
#: ``settings.yaml`` / ``style.toml`` / ``recent.yaml``).
LAYOUT_FILENAME = "layout.yaml"

#: The sidecar's schema version, and the version passed to
#: ``QMainWindow.saveState``/``restoreState``.
LAYOUT_VERSION = 1


@dataclass(frozen=True)
class LayoutState:
    """The two Qt-serialized blobs a main window's arrangement needs to
    round-trip: ``QMainWindow.saveGeometry()`` / ``saveState()``, as
    raw bytes (base64-encoded only in the on-disk YAML form)."""

    geometry: bytes
    state: bytes


def layout_path() -> Path:
    """Where the layout sidecar lives -- ``<PVA_HOME>/user-settings/layout.yaml``,
    resolved fresh on every call (like every other PVA-home path, so a
    test's ``PVA_HOME`` override always takes effect)."""
    return config_dir() / LAYOUT_FILENAME


def load_layout(path: PathLike | None = None) -> LayoutState | None:
    """The persisted layout, or ``None`` when there is nothing usable
    to restore.

    Tolerant, like :func:`~_pva.base.recents.load_recents`: a missing
    file, invalid YAML, an OS/decode error, a non-mapping document, a
    ``version`` other than :data:`LAYOUT_VERSION`, a missing/non-string
    ``geometry``/``state`` field, or a field that is not valid base64
    all return ``None`` rather than raising -- the caller keeps the
    default arrangement.

    Parameters
    ----------
    path : path-like, optional
        Override :func:`layout_path` (used by tests).
    """
    target = Path(path).expanduser() if path is not None else layout_path()
    if not target.exists():
        return None
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("version") != LAYOUT_VERSION:
        return None
    geometry_b64 = data.get("geometry")
    state_b64 = data.get("state")
    if not isinstance(geometry_b64, str) or not isinstance(state_b64, str):
        return None
    try:
        geometry = base64.b64decode(geometry_b64, validate=True)
        state = base64.b64decode(state_b64, validate=True)
    except ValueError:  # incl. binascii.Error, a ValueError subclass
        return None
    return LayoutState(geometry=geometry, state=state)


def save_layout(state: LayoutState, path: PathLike | None = None) -> Path:
    """Write ``state`` to the sidecar (base64-encoded), creating the
    PVA home directory on first use.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else layout_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": LAYOUT_VERSION,
        "geometry": base64.b64encode(state.geometry).decode("ascii"),
        "state": base64.b64encode(state.state).decode("ascii"),
    }
    target.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return target
