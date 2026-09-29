"""``ViewportHost``: the right-pane dock host that turns every extra
Plotter into a tab alongside the main viewport.

Before this the main Plotter's :class:`~_pva.views.viewport.
PlotViewport` sat fixed as the right widget of ``app.py``'s
``upper_splitter``, and every extra Plotter node got a bare
``QDockWidget`` tabified into the *top-level* window's right dock area
(``views/docks.py``) -- full window height beside the bottom panes, any
dock area allowed, no title-bar polish, not closable.  The user wanted
extra viewports to behave like the bottom pane group instead (tabs; pop
out to float; close returns to the tab group), confined to the
viewport pane itself rather than spilling the full window height.

:class:`ViewportHost` is a nested ``QMainWindow`` (``Qt.WindowType.
Widget`` -- a plain child widget, never a real top-level window) that
takes over the spot ``window.viewport`` used to occupy in
``upper_splitter``; it is its own dock manager, so a viewport can never
dock beside or under the bottom panes, and a floated viewport re-docks
only back into this host.  :class:`ViewportDock` mirrors ``views/
pane_docks.py``'s ``PaneDock`` -- ``PaneHeader`` title bar, the same
tabbed/floating/standing-alone title-bar dance -- and the host reuses
``views/dock_polish.py``'s three module-level polish passes on its own
window (its tab bars are parented to the host, so the top-level
``PaneDocks`` sweep never touches them and vice versa) -- including
``dock_polish.py``'s tab-drag watch, so a Plotter tab dragged out of
the group leaves the remaining docks laid out normally and re-docks at
its slot's size, not its floating size.

The main dock (:attr:`ViewportHost.main_dock`) starts docked in the
host's right area with every extra dock tabified onto it by default,
but floats and re-docks exactly like an extra -- dragging it out (or
double-clicking its header) gives it Qt's native window decorations,
and closing the floating window re-docks it.  When every dock (main
and extra alike) is floating, :meth:`ViewportHost._update_collapse`
hides the host itself so ``app.py``'s ``upper_splitter`` gives the
graph canvas the full top-strip width; docking any one of them (or
adding a new extra Plotter) brings it back.  ``views/docks.py``'s
``ViewportManager`` still owns the extra-Plotter lifecycle (add/drop on
graph edits, raise on selection); it now calls into this host instead
of driving ``QMainWindow`` dock-area methods on the top-level window
directly.  No arrangement is persisted (node-driven recreation, as
before, and the floating/collapsed state never survives a relaunch
either) -- decisions confirmed with the user."""

from __future__ import annotations

from typing import Any

import shiboken6
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QDockWidget, QMainWindow, QTabWidget, QWidget

from .dock_polish import TabDragWatch, polish_tab_bars
from .panes import PaneHeader

__all__ = ["ViewportDock", "ViewportHost"]

#: Every dock area of the host -- ``setTabPosition`` is applied to all
#: four so a viewport dragged to any edge still tabs the same way.
_ALL_AREAS = (
    Qt.DockWidgetArea.LeftDockWidgetArea,
    Qt.DockWidgetArea.RightDockWidgetArea,
    Qt.DockWidgetArea.TopDockWidgetArea,
    Qt.DockWidgetArea.BottomDockWidgetArea,
)


class ViewportDock(QDockWidget):
    """One Plotter's dock widget inside a :class:`ViewportHost` --
    mirrors ``views/pane_docks.py``'s ``PaneDock``.

    Every dock, main included, is ``Floatable | Movable | Closable``
    (the ``main`` flag only names/binds the object name and title, and
    picks out :attr:`ViewportHost.main_dock` as the one every extra
    tabifies onto); closing one never actually closes it (module
    docstring) -- ``closeEvent`` **accepts** the
    event (so a real application quit, which closes every floating
    dock window before the main window, is never vetoed) and queues
    ``host.return_to_tabs(self)`` for the
    next event-loop turn (``QTimer.singleShot(0, ...)``), guarded by
    ``shiboken6.isValid`` since the host or this dock may by then have
    been torn down (window close, node deletion).

    An accepted close on a floating dock makes Qt ``destroy()`` the
    dock's top-level ``QWindow``, and that destroys every native child
    window under it -- including the viewport's VTK render surface,
    which pyvista keeps rendering into from queued ``render`` calls
    (a segfault on macOS).  Dragging a floating dock back never
    destroys anything (Qt re-parents native children onto the host's
    window instead), so ``closeEvent`` does the same by hand: while
    the dock is still floating it moves the viewport widget out to the
    host (:meth:`detach_widget`) *before* returning, leaving the dock's
    window to be destroyed empty, and ``return_to_tabs`` puts the
    widget back (:meth:`reattach_widget`) before re-docking.  The
    viewport's native window -- and VTK's handle on it -- is the same
    one throughout, exactly as after a drag."""

    def __init__(
        self,
        key: str,
        title: str,
        host: ViewportHost,
        parent: QMainWindow,
        *,
        main: bool = False,
    ) -> None:
        super().__init__(title, parent)
        self.setObjectName(key)
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self._host = host
        self.header = PaneHeader(title, self, dock=self)
        #: A zero-height stand-in title bar, swapped in while this
        #: dock is tabified (``dock_polish.sync_title_bars``) -- cached
        #: once here rather than built fresh on every polish pass.
        self.blank_title = QWidget(self)
        self.setTitleBarWidget(self.header)
        #: The ``NodeModel`` this dock's window title is currently bound
        #: to (``views/docks.py``'s ``ViewportManager._bind_title``) --
        #: ``None`` until the first bind.
        self._title_source: Any = None
        #: The viewport widget parked on the host between a floating
        #: close and the queued return to the tab group (class
        #: docstring), or ``None`` while the dock holds its widget.
        self._detached: QWidget | None = None

    def detach_widget(self) -> QWidget | None:
        """Move this dock's content widget out onto the host (hidden)
        and remember it, so the dock's own window can be destroyed
        without taking the widget's native window with it.  Returns
        the widget, or ``None`` when the dock holds none."""
        widget = self.widget()
        if widget is None:
            return None
        self.setWidget(None)
        widget.setParent(self._host)
        self._detached = widget
        return widget

    def reattach_widget(self) -> None:
        """Adopt the widget parked by :meth:`detach_widget` back as this
        dock's content (a no-op when nothing is parked)."""
        widget = self._detached
        self._detached = None
        if widget is not None and shiboken6.isValid(widget):
            self.setWidget(widget)

    def content_widget(self) -> QWidget | None:
        """This dock's viewport widget, wherever it currently lives --
        held by the dock, or parked on the host mid-close."""
        return self._detached if self._detached is not None else self.widget()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        event.accept()
        if self.isFloating():
            self.detach_widget()
        host = self._host

        def _return() -> None:
            if shiboken6.isValid(host) and shiboken6.isValid(self) and host.owns(self):
                host.return_to_tabs(self)

        QTimer.singleShot(0, _return)


class ViewportHost(QMainWindow):
    """The right-pane dock host: one main dock plus a tab
    group of extra-Plotter docks, all confined to this nested
    ``QMainWindow`` (module docstring).

    Parameters
    ----------
    main_viewport : QWidget
        The fixed main :class:`~_pva.views.viewport.PlotViewport` --
        installed as :attr:`main_dock`'s widget.
    parent : QWidget
        The owning main window; this host is placed as a plain child
        widget (``Qt.WindowType.Widget``) where ``window.viewport``
        used to sit in ``upper_splitter``.
    """

    def __init__(self, main_viewport: QWidget, parent: QWidget | None) -> None:
        super().__init__(parent)
        # QMainWindow forces the Qt.Window flag on unconditionally at
        # construction regardless of a flags argument (probed offscreen,
        # PySide6 6.11.1: passing Qt.WindowType.Widget to the constructor
        # is silently ignored) -- only a *post*-construction
        # setWindowFlags clears it, so this host is embeddable as a
        # plain child widget rather than a second top-level window.
        self.setWindowFlags(Qt.WindowType.Widget)
        self._docks: dict[int, ViewportDock] = {}

        self.setDockOptions(
            QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AnimatedDocks
            | QMainWindow.DockOption.GroupedDragging
        )
        # setDockNestingEnabled toggles the AllowNestedDocks dockOptions
        # flag in place -- must run *after* setDockOptions above, or that
        # call's own flag set silently clears it again.
        self.setDockNestingEnabled(True)
        for area in _ALL_AREAS:
            self.setTabPosition(area, QTabWidget.TabPosition.North)
        self.setDocumentMode(True)

        self.main_dock = ViewportDock("plotter_main", "Plotter", self, self, main=True)
        self.main_dock.setWidget(main_viewport)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.main_dock)
        self.main_dock.dockLocationChanged.connect(self._schedule_polish)
        self.main_dock.topLevelChanged.connect(self._schedule_polish)
        self.main_dock.topLevelChanged.connect(self._update_collapse)

        self.installEventFilter(self)
        self._drag_watch = TabDragWatch(self, self._all_docks)
        self._polish_tab_bars()

    # -- extra-dock lifecycle (views/docks.py's ViewportManager) -------------

    @property
    def docks(self) -> dict[int, ViewportDock]:
        """The live extra docks, keyed by Plotter node id."""
        return dict(self._docks)

    def add_extra(self, plotter_id: int, widget: QWidget, title: str) -> ViewportDock:
        """Build a new extra dock for ``widget``, tabified onto
        :attr:`main_dock` and raised -- lands docked, so this also
        reveals the host if every dock was floating."""
        dock = ViewportDock(f"plotter_{plotter_id}", title, self, self)
        dock.setWidget(widget)
        self.tabifyDockWidget(self.main_dock, dock)
        dock.dockLocationChanged.connect(self._schedule_polish)
        dock.topLevelChanged.connect(self._schedule_polish)
        dock.topLevelChanged.connect(self._update_collapse)
        self._docks[plotter_id] = dock
        dock.show()
        dock.raise_()
        self._schedule_polish()
        self._update_collapse()
        return dock

    def remove(self, plotter_id: int) -> None:
        """Drop the extra dock for ``plotter_id``, if any -- may
        collapse the host (the removed dock no longer counts toward
        "every dock is floating")."""
        dock = self._docks.pop(plotter_id, None)
        if dock is None:
            return
        widget = dock.content_widget()
        self.removeDockWidget(dock)
        # A widget parked on the host mid-close is not the dock's
        # child, so it must be deleted explicitly with the dock.
        if widget is not None and widget.parent() is not dock:
            widget.deleteLater()
        dock.deleteLater()
        self._schedule_polish()
        self._update_collapse()

    def owns(self, dock: ViewportDock) -> bool:
        """Whether ``dock`` is still one of this host's live docks
        (:attr:`main_dock` or an extra not yet removed) --
        a queued return-to-tabs for a dock removed in the meantime
        must not re-add it."""
        return dock is self.main_dock or any(d is dock for d in self._docks.values())

    def raise_plotter(self, plotter_id: int | None) -> None:
        """Raise the tab for ``plotter_id``, or :attr:`main_dock` when
        ``None``."""
        dock = self.main_dock if plotter_id is None else self._docks.get(plotter_id)
        if dock is not None:
            dock.show()
            dock.raise_()

    def return_to_tabs(self, dock: ViewportDock) -> None:
        """Close ``dock`` back into the tab group instead of hiding it
        (``ViewportDock.closeEvent``): un-float first (``tabifyDockWidget``
        is a no-op on a floating dock), hand the dock its parked
        viewport widget back, then tabify an extra onto
        :attr:`main_dock` and raise it."""
        if dock.isFloating():
            dock.setFloating(False)
        dock.reattach_widget()
        # Un-floating already puts the main dock back in its own slot,
        # tab group included; tabifying it onto itself would drop it
        # out of the dock-area layout instead.
        if dock is not self.main_dock:
            self.tabifyDockWidget(self.main_dock, dock)
        dock.show()
        dock.raise_()
        self._schedule_polish()

    def set_main_title(self, title: str) -> None:
        """Re-title :attr:`main_dock` -- ``views/docks.py``'s
        ``ViewportManager`` binds this to the main Plotter's own node
        title."""
        self.main_dock.setWindowTitle(title)

    # -- automatic collapse (floating plotters) --------------------------------

    def _update_collapse(self, *_args: object) -> None:
        """Hide this host once every dock (main and extra alike) is
        floating, so ``app.py``'s ``upper_splitter`` gives the graph
        canvas the full top-strip width; reappear as soon as any dock
        re-docks or a new extra dock is added.  Wired to every dock's
        ``topLevelChanged`` (fired *after* ``isFloating()`` has already
        flipped, so reading it here is safe) plus :meth:`add_extra` /
        :meth:`remove`.

        Hiding this nested ``QMainWindow`` does not hide its own
        floating docks (probed offscreen, PySide6 6.11.1) -- each is a
        real top-level window of its own, so pyvista keeps rendering
        into it normally; only this host's spot in the splitter
        collapses, and ``show()`` restores the splitter's previous
        sizes automatically."""
        all_floating = all(dock.isFloating() for dock in self._all_docks().values())
        self.setVisible(not all_floating)

    # -- style refresh (views/style_refresh.py) -------------------------------

    def refresh_style(self) -> None:
        """Re-run the tab-bar polish pass and every dock header's own
        refresh after a live Style-page edit (mirrors ``views/
        pane_docks.py``'s ``PaneDocks.refresh_style``)."""
        self._polish_tab_bars()
        for dock in self._all_docks().values():
            dock.header.refresh_style()

    # -- tab-bar polish (views/dock_polish.py) ---------------------------------

    def _all_docks(self) -> dict[Any, ViewportDock]:
        docks: dict[Any, ViewportDock] = {"main": self.main_dock}
        docks.update(self._docks)
        return docks

    def _schedule_polish(self, *_args: object) -> None:
        QTimer.singleShot(0, self._polish_tab_bars)

    def _polish_tab_bars(self) -> None:
        # Queued from _schedule_polish: the host may be gone by the
        # time the timer fires (window teardown right after a float).
        if not shiboken6.isValid(self):
            return
        polish_tab_bars(self, self._all_docks(), self._drag_watch)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        if obj is self and event.type() == QEvent.Type.Show:
            self._schedule_polish()
        return super().eventFilter(obj, event)
