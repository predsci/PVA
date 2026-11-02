"""App identity: name, version, logo, and window/app icon.

Pyvista-free (imports only :mod:`importlib.resources`, ``PySide6.QtGui``,
and :mod:`.style`) -- used by :mod:`.splash` and :mod:`_pva.run` before
the heavy ``_pva.app`` import chain runs, so it must stay as cheap as
the rest of this package's startup path.
"""

from __future__ import annotations

import importlib.resources
import logging
from importlib.resources.abc import Traversable

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap

import _pva

__all__ = ["APP_NAME", "DOCS_URL", "TEMPLATES_URL", "FEEDBACK_URL", "logo_path", "logo_pixmap", "app_icon", "app_version", "app_copyright", "COPYRIGHT_LINE"]

_log = logging.getLogger(__name__)

#: The application's display name (splash screen, window title,
#: ``QApplication.setApplicationName``).
APP_NAME = "PyVisual Application"

#: The documentation site (Help menu) and its template viewer (File ▸
#: Browse Templates…).  Both
#: are placeholders until the site is published.
DOCS_URL = "https://www.predsci.com/doc/PVA/"
TEMPLATES_URL = DOCS_URL + "templates/"

#: The issue and feature-request tracker (Help ▸ Report an Issue…).
FEEDBACK_URL = "https://predsci.com/feature-requests/PyVisualApps"

#: The copyright and license line shown in the About window and on the
#: splash screen.
COPYRIGHT_LINE = f"{_pva.__copyright__} · Apache 2.0 license"

#: The logo asset's filename, under this package.
_LOGO_NAME = "logo.png"


class _LogoState:
    """Mutable holder for whether a missing/unloadable logo asset has
    already been warned about -- logged once per process (mirrors
    :mod:`.style`'s ``_QtaState``), not silently swallowed on every
    call."""

    warned: bool = False


_logo_state = _LogoState()


def logo_path() -> Traversable:
    """The shipped logo PNG's resource path (512x512, RGBA,
    circle-masked)."""
    return importlib.resources.files("_pva.views") / _LOGO_NAME


def logo_pixmap(size: int) -> QPixmap:
    """The logo, scaled to ``size`` x ``size`` (smooth, aspect kept).

    Returns a null :class:`QPixmap` if the asset is missing or fails to
    load -- warned once per process, never raised (a missing logo must
    not take the splash screen, or startup, down).
    """
    try:
        data = logo_path().read_bytes()
    except OSError as exc:
        if not _logo_state.warned:
            _logo_state.warned = True
            _log.warning("logo asset unreadable (%s)", exc)
        return QPixmap()
    pixmap = QPixmap()
    if not pixmap.loadFromData(data) or pixmap.isNull():
        if not _logo_state.warned:
            _logo_state.warned = True
            _log.warning("logo asset failed to load as an image")
        return QPixmap()
    return pixmap.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def app_icon() -> QIcon:
    """The application/window icon -- null-safe (a missing logo asset
    degrades to a null :class:`QIcon`, never a raise)."""
    return QIcon(logo_pixmap(256))


def app_version() -> str:
    """The running app's version (``_pva.__version__``)."""
    return _pva.__version__


def app_copyright() -> str:
    """The running app's copyright notice (``_pva.__copyright__``)."""
    return _pva.__copyright__
