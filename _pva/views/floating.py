"""Independent top-level windows for floating docks.

``QDockWidget`` gives a floating dock ``Qt::Tool``, which keeps the
window above its parent (the main window) on macOS, so a popped-out
pane or Plotter can never be sent behind the main window.
:func:`make_independent` swaps those flags for an ordinary top-level
window's, leaving the dock floatable, movable and re-dockable exactly
as before; the dock polish pass (``views/dock_polish.py``) applies it
to every floating dock, since Qt re-creates the Tool flags on each
float, layout restore and drag re-layout.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

__all__ = ["INDEPENDENT_FLAGS", "is_tool_window", "make_independent"]

#: Flags of an ordinary decorated top-level window.
INDEPENDENT_FLAGS = (
    Qt.WindowType.Window
    | Qt.WindowType.CustomizeWindowHint
    | Qt.WindowType.WindowTitleHint
    | Qt.WindowType.WindowSystemMenuHint
    | Qt.WindowType.WindowCloseButtonHint
    | Qt.WindowType.WindowMinMaxButtonsHint
)


def is_tool_window(widget: QWidget) -> bool:
    """Whether ``widget``'s window type is ``Qt::Tool``."""
    kind = widget.windowFlags() & Qt.WindowType.WindowType_Mask
    return kind == Qt.WindowType.Tool


def make_independent(
    widget: QWidget,
    *,
    before: Callable[[], object] | None = None,
    after: Callable[[], object] | None = None,
) -> bool:
    """Turn a ``Qt::Tool`` top-level ``widget`` into an ordinary
    top-level window; returns whether it changed anything.

    A no-op for a widget that is not a window or is not a Tool window
    (so repeated calls cost nothing).  Changing the flags destroys and
    re-creates the native window and hides a visible widget, so a
    visible one is shown again at its previous geometry.  ``before`` /
    ``after`` bracket the change for content that must not live inside
    the native window while it is re-created (a VTK render surface)."""
    if not widget.isWindow() or not is_tool_window(widget):
        return False
    was_visible = widget.isVisible()
    geometry = widget.geometry()
    if before is not None:
        before()
    widget.setWindowFlags(INDEPENDENT_FLAGS)
    if after is not None:
        after()
    if was_visible:
        widget.setGeometry(geometry)
        widget.show()
    return True
