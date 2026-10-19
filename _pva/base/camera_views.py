"""Saved camera views: the Camera tab's Views card backing store.

``<PVA_HOME>/user-settings/camera-views.yaml`` holds an ordered list of
named views, each the full viewport camera state -- the raw pose plus
the View mode, Solar north and letterbox aspect -- in the shape the
session's per-viewport entry uses, minus the Plotter it belongs to.
Pure and Qt-free, like :mod:`~_pva.base.favorites`: the Camera tab, the
Animate editor and the headless runner all read whatever the
:class:`CameraViews` store (or :func:`load_camera_views`) reports.

Loading is tolerant: a missing file, invalid YAML or a non-list top
level yields no views, malformed entries are dropped and a later
duplicate name loses to the first.  The store never raises.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..utils.typing import PathLike
from .animation import checked_pose_entry
from .errors import SessionError
from .observer import FOCUS_MODES
from .paths import config_dir

__all__ = [
    "CAMERA_VIEWS_FILENAME",
    "CameraView",
    "CameraViews",
    "camera_views_path",
    "view_to_entry",
    "view_from_entry",
    "load_camera_views",
    "save_camera_views",
]

#: The saved-views filename, under the PVA home's ``user-settings``.
CAMERA_VIEWS_FILENAME = "camera-views.yaml"

_ENTRY_KEYS = {"name", "camera", "view", "solar_north", "letterbox"}


@dataclass(frozen=True)
class CameraView:
    """One saved camera view.

    Attributes
    ----------
    name : str
        The unique display name.
    pose : dict
        The raw camera pose entry (``position``, ``focal``, ``up``,
        ``view_angle``, ``parallel``), as ``pose_to_entry`` writes it.
    view : str
        The View mode, one of ``FOCUS_MODES``.
    solar_north : bool
        The Solar north switch.
    letterbox : float or None
        The letterbox aspect, None for the full viewport.
    """

    name: str
    pose: dict
    view: str
    solar_north: bool
    letterbox: float | None


def camera_views_path() -> Path:
    """Where the saved views live -- ``<PVA_HOME>/user-settings/camera-views.yaml``,
    resolved fresh on every call so a test's ``PVA_HOME`` override
    always takes effect."""
    return config_dir() / CAMERA_VIEWS_FILENAME


def view_to_entry(view: CameraView) -> dict[str, Any]:
    """``view`` as a plain YAML-safe mapping (the inverse of
    :func:`view_from_entry`)."""
    return {
        "name": view.name,
        "camera": dict(view.pose),
        "view": view.view,
        "solar_north": view.solar_north,
        "letterbox": view.letterbox,
    }


def view_from_entry(entry: Any) -> CameraView | None:
    """The :class:`CameraView` an entry describes, or None when it is
    malformed (wrong keys, blank name, bad pose, unknown View mode, a
    non-bool Solar north, a letterbox that is not None or a positive
    finite number)."""
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        return None
    name = entry["name"]
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        pose = checked_pose_entry(entry["camera"], "camera view")
    except SessionError:
        return None
    view = entry["view"]
    if view not in FOCUS_MODES:
        return None
    solar = entry["solar_north"]
    if not isinstance(solar, bool):
        return None
    letterbox = entry["letterbox"]
    if letterbox is not None:
        if (
            isinstance(letterbox, bool)
            or not isinstance(letterbox, (int, float))
            or not math.isfinite(letterbox)
            or letterbox <= 0
        ):
            return None
        letterbox = float(letterbox)
    return CameraView(name.strip(), dict(pose), view, solar, letterbox)


def load_camera_views(path: PathLike | None = None) -> list[CameraView]:
    """The saved views in file order.

    Tolerant: a missing file, invalid YAML or a non-list top level
    returns ``[]``; malformed entries are dropped and a later duplicate
    name is dropped in favor of the first.

    Parameters
    ----------
    path : path-like, optional
        Override :func:`camera_views_path` (used by tests).
    """
    target = Path(path).expanduser() if path is not None else camera_views_path()
    if not target.exists():
        return []
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return _normalize(view_from_entry(item) for item in data)


def save_camera_views(
    views: Iterable[CameraView], path: PathLike | None = None
) -> Path:
    """Write ``views`` as a YAML list, creating parent directories.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else camera_views_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = [view_to_entry(view) for view in views]
    target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return target


def _normalize(items: Iterable[CameraView | None]) -> list[CameraView]:
    """Drop None entries and later duplicate names, keeping order."""
    out: list[CameraView] = []
    seen: set[str] = set()
    for item in items:
        if item is None or item.name in seen:
            continue
        seen.add(item.name)
        out.append(item)
    return out


class CameraViews:
    """An ordered store of uniquely named :class:`CameraView` objects.

    Every real change notifies the subscribers once and, with
    ``autosave``, rewrites the file; a refused or no-op change does
    neither.  No method raises.

    Parameters
    ----------
    views : iterable of CameraView, optional
        The initial contents.
    path : path-like, optional
        Override :func:`camera_views_path`.
    autosave : bool
        Write the file after every change (default True).
    """

    def __init__(
        self,
        views: Iterable[CameraView] = (),
        path: PathLike | None = None,
        *,
        autosave: bool = True,
    ) -> None:
        self._views: list[CameraView] = _normalize(views)
        self._path = path
        self._autosave = autosave
        self._subscribers: list[Callable[[], None]] = []

    @classmethod
    def load(cls, path: PathLike | None = None, *, autosave: bool = True) -> CameraViews:
        """A store holding what :func:`load_camera_views` reads."""
        return cls(load_camera_views(path), path, autosave=autosave)

    # -- reading -------------------------------------------------------------

    def views(self) -> tuple[CameraView, ...]:
        """Every view, in order."""
        return tuple(self._views)

    def names(self) -> list[str]:
        """Every view name, in order."""
        return [view.name for view in self._views]

    def get(self, name: str) -> CameraView | None:
        """The view called ``name``, or None."""
        for view in self._views:
            if view.name == name:
                return view
        return None

    def __contains__(self, name: object) -> bool:
        return any(view.name == name for view in self._views)

    def __len__(self) -> int:
        return len(self._views)

    def __iter__(self) -> Iterator[CameraView]:
        return iter(list(self._views))

    def unique_name(self, base: str = "View") -> str:
        """The first free ``"<base> N"``, counting from 1."""
        taken = set(self.names())
        n = 1
        while f"{base} {n}" in taken:
            n += 1
        return f"{base} {n}"

    # -- changing ------------------------------------------------------------

    def add(self, view: CameraView) -> bool:
        """Append ``view``; False when its name is blank or taken."""
        if not view.name.strip() or view.name in self:
            return False
        self._views.append(view)
        self._changed()
        return True

    def remove(self, name: str) -> bool:
        """Drop the view called ``name``; False when absent."""
        view = self.get(name)
        if view is None:
            return False
        self._views.remove(view)
        self._changed()
        return True

    def rename(self, old: str, new: str) -> bool:
        """Rename ``old`` to ``new`` (stripped) in place; False when
        ``old`` is absent, ``new`` is blank or taken, or nothing
        changes."""
        new = new.strip()
        view = self.get(old)
        if view is None or not new or new == old or new in self:
            return False
        index = self._views.index(view)
        self._views[index] = CameraView(
            new, view.pose, view.view, view.solar_north, view.letterbox
        )
        self._changed()
        return True

    def subscribe(self, callback: Callable[[], None]) -> None:
        """Call ``callback()`` after every change."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        """Stop calling ``callback``; a callback never subscribed is
        ignored."""
        try:
            self._subscribers.remove(callback)
        except ValueError:
            pass

    def _changed(self) -> None:
        if self._autosave:
            try:
                save_camera_views(self._views, self._path)
            except OSError:
                pass
        for callback in list(self._subscribers):
            callback()
