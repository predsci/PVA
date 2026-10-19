"""Pure, Qt-free helpers behind the File ▸ Export submenu (SCHEMA, "Capture").

Kept separate from :mod:`~_pva.views.capture_ui` (which owns the Qt
menu/dialogs) so the filename/settings-resolution logic is headless-
testable, mirroring the ``views/canvas/grouping.py`` /
``views/canvas/stacking.py`` pure-module split elsewhere.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .paths import screenshots_dir
from .settings import Settings

__all__ = [
    "CAPTURE_STEM",
    "capture_filename",
    "capture_directory",
    "screenshot_kwargs",
]

#: The default screenshot filename stem: ``capture-YYYYMMDD-HHMMSS.png``.
CAPTURE_STEM = "capture"


def capture_filename(
    directory: Path,
    now: datetime | None = None,
    *,
    stem: str,
    suffix: str = ".png",
) -> Path:
    """The next free screenshot path under ``directory``: ``<stem>-
    <timestamp><suffix>``, or ``<stem>-<timestamp>-N<suffix>`` (``N`` =
    1, 2, ... ) the first time that path already exists.

    Never creates ``directory`` or the file itself -- purely a name
    computation; the caller (:mod:`~_pva.views.capture_ui`) creates the
    directory (:func:`~_pva.base.paths.ensure_dir`) and writes the file
    separately.
    """
    when = now if now is not None else datetime.now()
    base = f"{stem}-{when:%Y%m%d-%H%M%S}"
    candidate = directory / f"{base}{suffix}"
    n = 1
    while candidate.exists():
        candidate = directory / f"{base}-{n}{suffix}"
        n += 1
    return candidate


def capture_directory(settings: Settings) -> Path:
    """The screenshots directory ``settings`` currently names:
    ``capture.directory`` expanded (``~`` included), or
    :func:`~_pva.base.paths.screenshots_dir` when it is blank.

    Resolved fresh from ``settings`` rather than a stored literal --
    a literal path would freeze :func:`~_pva.base.paths.pva_home` at
    import time, defeating its own "resolved fresh on every call"
    contract.
    """
    raw = str(settings.get("capture.directory")).strip()
    if not raw:
        return screenshots_dir()
    return Path(raw).expanduser()


def screenshot_kwargs(settings: Settings) -> dict[str, int | bool]:
    """The keyword arguments :meth:`~_pva.views.viewport.PlotViewport.
    screenshot` should be called with for the current ``settings``:
    ``scale`` (int) and ``transparent_background`` (bool, from the
    ``capture.transparent`` yes/no choice -- no BOOL settings kind
    exists)."""
    return {
        "scale": int(settings.get("capture.scale")),
        "transparent_background": settings.get("capture.transparent") == "yes",
    }
