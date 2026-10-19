"""Shared dock tab-bar polish: the three passes ``views/pane_docks.py``'s
``PaneDocks`` runs -- expanding-fill tab bars, blank/native
title-bar swapping, and pinned header heights -- extracted to module-
level functions over *any* ``QMainWindow`` plus a mapping of its own
docks, so ``views/viewport_host.py``'s ``ViewportHost`` (its own nested
``QMainWindow``, SCHEMA § Plotter) can reuse them verbatim on its own
window without importing ``PaneDocks``.  ``PaneDocks`` itself now
delegates its three same-named methods here (unchanged behavior, same
tests).

Each function takes ``window`` (the ``QMainWindow`` whose dock area is
being polished) and ``docks`` (any mapping whose values are dock
widgets exposing ``header``/``blank_title``, mirroring ``PaneDock``/
``ViewportDock``) -- the *keys* are never read, only ``.values()``, so
a caller may key by pane name, Plotter node id, or anything else.
Filtering every ``QTabBar`` by ``bar.parent() is window`` is what keeps
a top-level window's ``PaneDocks`` sweep and a nested ``ViewportHost``
sweep from ever touching each other's tab bars, even though both may
exist in the same process (the host's tab bars are parented to the
host, not the top-level window, and vice versa).

Dragging a tab *out* of a dock-area tab bar (``GroupedDragging``) has
one more consequence the polish passes alone cannot repair: once the
dragged dock is dropped outside the window and left floating, the
window's dock layout stops laying out at all -- Qt keeps the
drag's saved layout state armed, and ``QMainWindowLayout::setGeometry``
returns early while that state exists, so the docks left behind keep
whatever geometry they had mid-drag (squashed to a title strip, or
laid out for a much larger area), a window resize no longer reaches
them, and the floating dock re-docks at its floating size later.
Dragging by a dock's own title bar and floating programmatically are
unaffected.  :class:`TabDragWatch` (installed on the same tab bars by
:func:`polish_tab_bars`) turns a left-button release on a tab bar that
changed which docks are floating -- a plain click or a tab reorder
does not -- into a deferred :func:`relayout_after_drag`, which re-applies the
window's own dock state (``restoreState(saveState())`` -- the one
public call that discards the stale saved state; Qt-version gated,
see ``_QT_ARMS_DRAG_STATE``) and lays the docks out once more whenever
a dock is left floating, once no dropped dock is still animating into
place."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import shiboken6
from PySide6.QtCore import (
    QEvent,
    QLibraryInfo,
    QObject,
    QPropertyAnimation,
    Qt,
    QTimer,
    QVersionNumber,
)
from PySide6.QtWidgets import QMainWindow, QTabBar, QWidget

from .floating import is_tool_window, make_independent
from .style import canvas_font

__all__ = [
    "polish_tab_bars",
    "sync_title_bars",
    "sync_header_heights",
    "TabDragWatch",
    "watch_tab_bars",
    "relayout_after_drag",
    "drag_animation_running",
    "free_floating_docks",
]

#: Dynamic property stamped on a tab bar once a :class:`TabDragWatch`
#: is installed on it, so repeated polish passes never double-install.
_WATCHED_PROPERTY = "pva_tab_drag_watched"

#: Whether this Qt leaves the tab drag's saved layout state armed after a
#: drag-out, so only the ``restoreState(saveState())`` reset un-sticks the
#: window. Qt 6.11 does; Qt 6.9 lays out normally after the same drag, and
#: calling the reset there crashes. 6.10 is the boundary between the two
#: Qt lines that ship.
_QT_ARMS_DRAG_STATE: bool = QLibraryInfo.version() >= QVersionNumber(6, 10)

#: Retry period while a dropped dock is still animating into its slot.
_ANIMATION_RETRY_MS = 50


def polish_tab_bars(
    window: QMainWindow,
    docks: Mapping[Any, Any],
    watch: TabDragWatch | None = None,
) -> None:
    """Widen every one of ``window``'s own dock-area tab bars to fill
    the available width and apply the shared header font, then run
    :func:`sync_title_bars` and :func:`sync_header_heights`.  With
    ``watch`` given, also install it on any tab bar that does not
    carry it yet (:func:`watch_tab_bars`) -- Qt creates a tab bar only
    once a tab group forms, so every polish pass rechecks."""
    for bar in window.findChildren(QTabBar):
        if bar.parent() is window:
            bar.setExpanding(True)
            bar.setFont(canvas_font("header"))
    if watch is not None:
        watch_tab_bars(window, watch)
    sync_title_bars(window, docks)
    sync_header_heights(window, docks)
    free_floating_docks(docks)


def free_floating_docks(docks: Mapping[Any, Any]) -> None:
    """Make every floating dock an ordinary top-level window
    (``views/floating.py``) so it can go behind the main window.  Qt
    re-creates ``Qt::Tool`` on each float, layout restore and drag
    re-layout, so every polish pass re-applies this; a dock exposing
    ``detach_widget`` / ``reattach_widget`` (a viewport dock) has its
    content parked outside the window while the flags change, since the
    change destroys the dock's native window and a render surface must
    not be inside it.  Docks sharing a Tool group window have the group
    window freed instead."""
    groups: dict[QWidget, list[Any]] = {}
    for dock in docks.values():
        parent = dock.parentWidget()
        if (
            parent is not None
            and parent.isWindow()
            and not isinstance(parent, QMainWindow)
            and is_tool_window(parent)
        ):
            # Two floating docks dropped onto each other share a private
            # group window that keeps the Tool flag for the pair.
            groups.setdefault(parent, []).append(dock)
        elif dock.isFloating():
            make_independent(
                dock,
                before=getattr(dock, "detach_widget", None),
                after=getattr(dock, "reattach_widget", None),
            )
    for group, members in groups.items():
        make_independent(
            group,
            before=lambda ms=members: _call_each(ms, "detach_widget"),
            after=lambda ms=members: _call_each(ms, "reattach_widget"),
        )


def _call_each(docks: list[Any], name: str) -> None:
    """Call ``name()`` on every dock that defines it."""
    for dock in docks:
        method = getattr(dock, name, None)
        if method is not None:
            method()


def sync_title_bars(window: QMainWindow, docks: Mapping[Any, Any]) -> None:
    """Pick each dock's title-bar widget from its three possible
    states -- tabbed (``blank_title``, the dock area's own tab strip
    already names it), floating (``None``, Qt's native window
    decorations), or docked standing alone (``header``, its only title
    bar) -- moved verbatim from ``PaneDocks._sync_title_bars`` (see its
    docstring for the full history/rationale)."""
    for dock in docks.values():
        if dock.isFloating():
            target = None
        elif window.tabifiedDockWidgets(dock):
            target = dock.blank_title
        else:
            target = dock.header
        if dock.titleBarWidget() is not target:
            dock.setTitleBarWidget(target)


def sync_header_heights(window: QMainWindow, docks: Mapping[Any, Any]) -> None:
    """Pin every dock's title bar to ``window``'s own tab bar height,
    so every header lines up -- the first *populated* tab bar's
    ``sizeHint`` when one exists, else the tallest header's own
    ``sizeHint`` -- moved verbatim from ``PaneDocks.sync_header_heights``."""
    bars = [
        bar
        for bar in window.findChildren(QTabBar)
        if bar.parent() is window and bar.count()
    ]
    if bars:
        height = bars[0].sizeHint().height()
    else:
        height = max(dock.header.sizeHint().height() for dock in docks.values())
    for dock in docks.values():
        dock.header.set_bar_height(height)


class TabDragWatch(QObject):
    """Event filter for a window's dock-area tab bars: a left-button
    press there snapshots which docks are floating, and the matching
    release queues :func:`relayout_after_drag` for the next event-loop
    turn -- after Qt's own drag end has run -- only when that set has
    changed in between, which is what a tab dragged out (or a floating
    dock dropped back in) does and a plain click or a tab reorder never
    does; the settle retries while a dropped dock is still animating
    into place (:func:`drag_animation_running`) and does nothing once
    the window is gone.

    Parameters
    ----------
    window : QMainWindow
        The window whose dock state is re-applied.
    docks : callable
        Returns the window's current dock mapping (values are the dock
        widgets); read fresh on every press and release, since extra
        docks come and go.
    """

    def __init__(
        self, window: QMainWindow, docks: Callable[[], Mapping[Any, Any]]
    ) -> None:
        super().__init__(window)
        self._window = window
        self._docks = docks
        self._floating_at_press: frozenset[int] = frozenset()

    def _floating(self) -> frozenset[int]:
        return frozenset(
            id(dock) for dock in self._docks().values() if dock.isFloating()
        )

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                self._floating_at_press = self._floating()
        elif (
            event.type() == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
            and self._floating() != self._floating_at_press
        ):
            QTimer.singleShot(0, self.settle)
        return False

    def settle(self) -> None:
        """Re-apply the dock state once nothing is animating (deferred
        again otherwise); a no-op when no dock is left floating or the
        window has already been destroyed."""
        if not shiboken6.isValid(self._window):
            return
        docks = self._docks()
        if drag_animation_running(docks):
            QTimer.singleShot(_ANIMATION_RETRY_MS, self.settle)
            return
        relayout_after_drag(self._window, docks)


def watch_tab_bars(window: QMainWindow, watch: TabDragWatch) -> None:
    """Install ``watch`` on each of ``window``'s own dock-area tab
    bars that does not have it yet."""
    for bar in window.findChildren(QTabBar):
        if bar.parent() is window and not bar.property(_WATCHED_PROPERTY):
            bar.installEventFilter(watch)
            bar.setProperty(_WATCHED_PROPERTY, True)


def drag_animation_running(docks: Mapping[Any, Any]) -> bool:
    """Whether a dropped dock is still being animated into a dock slot.
    Qt parents a dock's geometry animation to the dock itself and
    keeps a dropped dock floating until that animation lands, so a
    running one on a *floating* dock means a drop is mid-flight; the
    docked docks animate on every ordinary relayout and are ignored.
    Only an animation whose target is the dock itself counts: animations
    inside the dock's widgets (a toggle switch's handle, for one) are
    unrelated to the drop and must not hold the relayout."""
    for dock in docks.values():
        if not dock.isFloating():
            continue
        for anim in dock.findChildren(QPropertyAnimation):
            if anim.state() == QPropertyAnimation.State.Running and (
                anim.targetObject() is dock
            ):
                return True
    return False


def relayout_after_drag(window: QMainWindow, docks: Mapping[Any, Any]) -> bool:
    """Re-apply ``window``'s dock state after a tab drag left a dock
    floating (module docstring); returns whether it did.  The
    ``restoreState(saveState())`` reset runs only where the Qt in use
    arms the stale drag state (``_QT_ARMS_DRAG_STATE``); the nudge below
    runs on every version.  A release
    that left nothing floating (a click, a reorder, a drop back into a
    dock area) needs nothing and changes nothing.

    The re-applied state still carries the mid-drag item sizes (a dock
    left alone in its group can be down to a title strip), and a
    layout pass over an unchanged rect keeps them, so one pass runs
    through a one-pixel-taller rect and straight back to the real one
    -- two synchronous passes, no window resize -- to make the layout
    redistribute the space before anything is painted."""
    if not any(dock.isFloating() for dock in docks.values()):
        return False
    if _QT_ARMS_DRAG_STATE:
        window.restoreState(window.saveState())
    layout = window.layout()
    rect = layout.geometry()
    layout.setGeometry(rect.adjusted(0, 0, 0, 1))
    layout.setGeometry(rect)
    free_floating_docks(docks)
    return True
