"""Translucent menu popups, so ``chrome.qss``'s rounded ``QMenu`` corners
render as rounded.

A ``QMenu`` popup is its own top-level window.  A stylesheet
``border-radius`` only clips the menu's painted background; the window
behind it stays a filled rectangle, so the corners outside the curve
show as window-colored squares.  :class:`MenuCorners` is the
application-level event filter that sets ``WA_TranslucentBackground``
on every menu the moment it is polished -- ``QMenu::popup`` polishes
before it shows, so the attribute is in place before the popup window
exists.  The window system then draws the popup's shadow from the
painted shape.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QMenu

#: The attribute that keeps a popup window clear outside the painted
#: rounded rectangle.
TRANSLUCENT = Qt.WidgetAttribute.WA_TranslucentBackground


class MenuCorners(QObject):
    """The application-wide filter (see the module docstring).  Install
    once via :meth:`install`; the instance is parented to the
    application so it lives as long as the application does."""

    @classmethod
    def install(cls, app: QApplication | None = None) -> MenuCorners | None:
        """Install one filter on ``app`` (default: the running
        application) and return it; idempotent.  ``None`` when no
        application exists (headless)."""
        app = app or QApplication.instance()
        if app is None:
            return None
        existing = app.findChild(
            cls, "menu_corners", Qt.FindChildOption.FindDirectChildrenOnly
        )
        if existing is not None:
            return existing
        corners = cls(app)
        corners.setObjectName("menu_corners")
        app.installEventFilter(corners)
        return corners

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Polish and isinstance(watched, QMenu):
            if not watched.testAttribute(TRANSLUCENT):
                watched.setAttribute(TRANSLUCENT, True)
        return False
