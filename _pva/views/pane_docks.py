"""``PaneDocks``: the dockable bottom panes.

Replaces ``views/lower_strip.py``'s fixed three-way ``QSplitter``
(Parameters | Terminal | a tabbed Metrics/Canvas/Camera ``QTabWidget``)
with real ``QDockWidget``s (five, or six with the sonification feature
on) in the main window's bottom dock area: every pane -- Parameters included -- can be tabbed with any other,
split side by side, or floated free, and closing one never hides it
(:meth:`PaneDocks.return_to_tabs`) -- it re-docks (if floating) and
rejoins the tab group instead.  The window is already a ``QMainWindow``
(pyvistaqt), so the machinery already exists; ``views/viewport_host.py``'s
``ViewportHost`` (the right pane's own nested dock manager) is this
module's analog, one level down -- neither hosts the other's docks.

- :data:`PANE_KEYS` / :data:`PANE_TITLES` -- the six panes, in their
  default left-to-right order, and their static titles (the View menu
  uses the static titles; a tabified Parameters tab reads its own
  live title instead).  :data:`OPTIONAL_PANES` names the panes that
  exist only while their feature switch is on; :func:`active_pane_keys`
  is the live subset.
- :func:`enablement_for` -- moved verbatim from ``lower_strip.py``: the
  Canvas tab's Actions-dropdown enablement for a ``GraphEditingController.
  describe_selection`` result.
- :class:`PaneDock` -- one pane's ``QDockWidget``: floatable, movable,
  closable, bottom-area only, with a :class:`~_pva.views.panes.
  PaneHeader` as its title bar while standing alone docked, a blank
  placeholder while tabified, and Qt's own native window decorations
  while floating (:meth:`PaneDocks._sync_title_bars`). Its
  ``closeEvent`` never actually closes the pane -- it **accepts** the
  event (so an application quit, which closes every floating pane
  window before the main window, is never vetoed -- an earlier
  ``quitting``-flag veto was tried and rejected,
  mirroring ``views/viewport_host.py``'s ``ViewportDock``) and queues
  :meth:`PaneDocks.return_to_tabs` for the next event-loop turn; the
  native decorations' own system close button routes through this same
  ``closeEvent``.
- :class:`PaneDocks` -- owns the active docks (:func:`active_pane_keys`): builds them (and the panes
  inside), configures the window's dock behavior, applies the default
  arrangement, and exposes the entry points the app/View-menu/quit path
  call instead of touching a dock directly -- :meth:`render_selection`
  / :meth:`rebind` (moved verbatim from ``LowerStrip``), :meth:`raise_pane`,
  :meth:`reset_layout`, :meth:`save_layout` / :meth:`restore_layout`
  (``base/layout.py``'s sidecar), :meth:`prepare_quit` (now solely the
  layout-save step of the app's quit sequence -- its former close-guard
  arming role is gone with the veto), and :meth:`refresh_style`.

Tab-bar polish (:meth:`PaneDocks._polish_tab_bars`): Qt (re)creates a
main window's dock-area tab bars during the layout pass that follows a
``dockLocationChanged``/``topLevelChanged`` signal, so every widening
of the tab-group's own tab bar -- expanding fill, the shared header
font, and the pane title bars' pinned height -- is scheduled one event
loop turn later (``QTimer.singleShot(0, ...)``) rather than applied
inline; the same polish also runs once after the window's first
``Show`` (:meth:`eventFilter`), since the very first layout pass has
not happened yet when :meth:`_apply_default_layout` runs in the
window's own ``__init__``.  The pass also keeps ``dock_polish.py``'s
tab-drag watch installed on every tab bar, which re-applies the dock
state after a tab is dragged out to float (Qt otherwise leaves the
window's dock layout frozen until then).

The same polish pass also swaps a
tabified dock's title-bar widget down to a blank placeholder (:meth:`
PaneDocks._sync_title_bars`) -- Qt's dock-area tab strip already names
it, so its own :class:`~_pva.views.panes.PaneHeader` would otherwise
show the pane's title a second time right below the tab. Merely hiding
the header does not reclaim its space --
``QDockWidgetLayout`` sizes the title-bar reservation off the installed
widget's ``sizeHint()`` regardless of visibility -- so the swap targets
the widget itself. A dock standing alone docked keeps its header
installed (its only title bar); dragging a tab out to float it, or
returning a dock to a tab group, swaps the title-bar widget on the next
polish pass.

The same swap also drops the title-bar widget to ``None`` once a dock
floats, so Qt draws its native window decorations instead of
:attr:`~PaneDock.header` (``QDockWidgetLayout::nativeWindowDeco`` is
only true when no custom title-bar widget is installed) -- the
``PaneHeader``'s float/close glyph buttons are gone, so a floating
pane's only affordances are the drag/double-click that got it there and
the native system close button (``PaneDock.closeEvent``, unchanged).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import shiboken6
from PySide6.QtCore import QByteArray, QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QMainWindow,
    QTabWidget,
    QWidget,
)

from ..base.camera_views import CameraViews
from ..base.features import feature_enabled
from ..base.layout import LAYOUT_VERSION, LayoutState
from ..base.layout import load_layout as _load_layout_file
from ..base.layout import save_layout as _save_layout_file
from ..models.graph import GraphModel
from ..models.metrics import MetricsModel
from ..models.params import ParameterSetModel
from ..models.terminal import TerminalModel
from ..utils.typing import PathLike
from .audio_pane import AudioPane
from .camera_tab import CameraTab
from .canvas.scene import GraphView
from .canvas_tab import CanvasTab
from .dock_polish import (
    TabDragWatch,
    free_floating_docks,
    polish_tab_bars,
    sync_header_heights,
    sync_title_bars,
)
from .menus import action_enablement
from .panes import MetricsPane, PaneHeader, ParameterPane, TerminalPane
from .style import APP

if TYPE_CHECKING:
    from pathlib import Path

    from ..controllers.editing import GraphEditingController, SelectionDisplay

__all__ = [
    "PANE_KEYS",
    "PANE_TITLES",
    "OPTIONAL_PANES",
    "active_pane_keys",
    "badge_title",
    "enablement_for",
    "PaneDock",
    "PaneDocks",
]

#: The six dockable bottom panes, in their default left-to-right order.
PANE_KEYS: tuple[str, ...] = (
    "parameters",
    "terminal",
    "metrics",
    "canvas",
    "camera",
    "audio",
)

#: Each pane's static title (the View menu's raise actions; a tabified
#: Parameters tab reads its own live ``windowTitle`` instead).
PANE_TITLES: dict[str, str] = {
    "parameters": "Parameters",
    "terminal": "Terminal",
    "metrics": "Metrics",
    "canvas": "Canvas",
    "camera": "Camera",
    "audio": "Audio",
}

#: Pane key -> the feature switch it needs; a pane listed here is built
#: only while that feature is enabled.
OPTIONAL_PANES: dict[str, str] = {"audio": "sonification"}


def active_pane_keys() -> tuple[str, ...]:
    """:data:`PANE_KEYS` without the panes whose feature switch is off."""
    return tuple(
        key
        for key in PANE_KEYS
        if key not in OPTIONAL_PANES or feature_enabled(OPTIONAL_PANES[key])
    )


#: The glyph that prefixes each severity's count in a badged title.
_BADGE_GLYPHS: dict[str, str] = {"error": "✗", "warning": "⚠", "info": "•"}


def badge_title(base: str, counts: Mapping[str, int]) -> str:
    """``base`` followed by the nonzero per-severity unread counts,
    e.g. ``"Terminal ✗2 ⚠1 •3"`` (error, warning, info order; zero
    counts omitted; ``base`` alone when every count is zero)."""
    parts = [
        f"{glyph}{int(counts.get(severity, 0))}"
        for severity, glyph in _BADGE_GLYPHS.items()
        if int(counts.get(severity, 0)) > 0
    ]
    return " ".join([base, *parts])


def enablement_for(display: SelectionDisplay) -> dict[str, bool]:
    """The Canvas tab's Actions-dropdown enablement for a
    ``GraphEditingController.describe_selection`` result -- moved
    verbatim from ``views/lower_strip.py``."""
    if display.kind == "empty":
        return action_enablement(0, False)
    if display.kind == "group":
        return action_enablement(
            display.count,
            display.any_deep,
            any_grouped=True,
            main_plotter_candidate=display.main_plotter_candidate,
        )
    if display.kind == "multi":
        return action_enablement(display.count, display.any_deep, display.any_grouped)
    return action_enablement(
        1,
        display.deep_copy_enabled,
        display.any_grouped,
        main_plotter_candidate=display.main_plotter_candidate,
    )


class PaneDock(QDockWidget):
    """One pane's dock widget: floatable, movable, closable, bottom-
    area only, with a :class:`~_pva.views.panes.PaneHeader` as its
    title bar.

    Closing a pane never hides it (module docstring): ``closeEvent``
    **accepts** the event -- so Qt's own close-all-windows-on-quit path
    is never vetoed by a floating pane (an earlier ``quitting``-flag
    veto was tried and rejected) -- and
    queues ``manager.return_to_tabs(self)`` for the next event-loop
    turn (``QTimer.singleShot(0, ...)``), guarded by ``shiboken6.
    isValid`` since ``manager`` or this dock may by then have been torn
    down (window close).

    While the dock is tabified
    with another, :meth:`PaneDocks._sync_title_bars` swaps its title
    bar widget from :attr:`header` to :attr:`blank_title` -- a plain,
    zero-height ``QWidget`` -- and swaps it back once the dock stands
    alone docked.  Merely hiding ``header`` was tried first and
    rejected: ``QDockWidgetLayout`` sizes the title-bar reservation off
    the widget's ``sizeHint()`` regardless of its visibility, so a
    hidden (but still installed) header left the same blank strip
    behind -- swapping the widget itself is the only way to actually
    reclaim the space.

    The same method swaps the title-bar widget to ``None`` once the
    dock floats, so Qt draws its native window decorations instead of
    :attr:`header`.

    ``mirror_title=False`` keeps the header's label fixed at the
    construction title while the dock's own window title (the Qt tab
    text and the floating window's title) changes independently -- the
    Terminal dock carries its unread counts there.
    """

    def __init__(
        self,
        key: str,
        title: str,
        manager: PaneDocks,
        parent: QMainWindow,
        *,
        mirror_title: bool = True,
    ) -> None:
        super().__init__(title, parent)
        self.setObjectName(key)
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self._manager = manager
        self.header = PaneHeader(title, self, dock=self if mirror_title else None)
        #: A zero-height stand-in title bar, swapped in by
        #: :meth:`PaneDocks._sync_title_bars` while this dock is
        #: tabified -- cached once here rather than built fresh on
        #: every polish pass (which runs on every layout change and
        #: would otherwise accumulate throwaway widgets).
        self.blank_title = QWidget(self)
        self.setTitleBarWidget(self.header)

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        event.accept()
        manager = self._manager

        def _return() -> None:
            if shiboken6.isValid(manager) and shiboken6.isValid(self):
                manager.return_to_tabs(self)

        QTimer.singleShot(0, _return)


class PaneDocks(QObject):
    """Owns the active dockable bottom panes (:func:`active_pane_keys`: five,
    or six with the sonification feature on).

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter the Canvas and Camera tabs read.
    graph_view : GraphView
        The canvas view the Canvas tab's zoom controls drive.
    resolve_viewport : callable
        ``resolve_viewport(plotter_node_id) -> object | None`` -- the
        Camera tab's viewport resolver.
    terminal_model : TerminalModel
        The Terminal pane's log model.
    metrics_model : MetricsModel
        The Metrics pane's model.
    window : QMainWindow
        The owning main window -- every dock is parented to it.
    editing : GraphEditingController, optional
        The controller the Canvas tab's group mode routes edits
        through; without one, a whole-group selection falls back to
        ordinary node-selection behavior.
    arm_pick : callable, optional
        ``arm_pick(plotter_node_id, callback) -> bool`` -- forwarded to
        :class:`~_pva.views.camera_tab.CameraTab` for its Position/
        Focus ⌖ buttons (the app passes ``UInputController.
        arm_plotter_pick``); ``None`` (default) disables them.
    camera_views : CameraViews, optional
        The saved-views store forwarded to the Camera tab's Views card;
        ``None`` (default) leaves the tab with a private store.
    make_camera_node : callable, optional
        ``make_camera_node(plotter_node_id) -> int | None`` -- the Views
        card's → Node action (the app passes ``GraphEditingController.
        add_camera_node``); ``None`` (default) disables the button.
    evaluate_now, log : callable, optional
        The Audio pane's hooks (``PassDispatch.evaluate_now`` and the
        terminal log sink, which routes info or warning lines); each
        defaults to a no-op.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        graph_view: GraphView,
        resolve_viewport: Callable[[int], Any | None],
        terminal_model: TerminalModel,
        metrics_model: MetricsModel,
        window: QMainWindow,
        *,
        editing: GraphEditingController | None = None,
        arm_pick: Callable[[int, Callable[[tuple[float, float, float]], None]], bool]
        | None = None,
        camera_views: CameraViews | None = None,
        make_camera_node: Callable[[int], int | None] | None = None,
        evaluate_now: Callable[[int], None] | None = None,
        log: Callable[[str, str, bool], None] | None = None,
    ) -> None:
        super().__init__(window)
        self.window = window
        self._graph_model = graph_model
        self._evaluate_now = evaluate_now or (lambda _node_id: None)
        self._log = log or (lambda _source, _message, _ok: None)

        self.docks: dict[str, PaneDock] = {
            key: PaneDock(
                key, PANE_TITLES[key], self, window, mirror_title=key != "terminal"
            )
            for key in active_pane_keys()
        }

        self.parameter_pane = ParameterPane(self.docks["parameters"])
        self.terminal_pane = TerminalPane(self.docks["terminal"])
        self.terminal_pane.set_model(terminal_model)
        self.terminal_pane.unreadChanged.connect(self._on_terminal_unread)
        self.terminal_pane.set_focus_probe(self._terminal_has_focus)
        self.metrics_pane = MetricsPane(self.docks["metrics"])
        self.metrics_pane.set_model(metrics_model)
        self.canvas_tab = CanvasTab(
            graph_model, graph_view, self.docks["canvas"], editing=editing
        )
        self.camera_tab = CameraTab(
            graph_model,
            resolve_viewport,
            self.docks["camera"],
            arm_pick=arm_pick,
            camera_views=camera_views,
            make_camera_node=make_camera_node,
        )

        self.audio_pane: AudioPane | None = None
        if "audio" in self.docks:
            self.audio_pane = self._build_audio_pane(self.docks["audio"])

        self.docks["parameters"].setWidget(self.parameter_pane)
        self.docks["terminal"].setWidget(self.terminal_pane)
        self.docks["metrics"].setWidget(self.metrics_pane)
        self.docks["canvas"].setWidget(self.canvas_tab)
        self.docks["camera"].setWidget(self.camera_tab)
        if self.audio_pane is not None:
            self.docks["audio"].setWidget(self.audio_pane)

        self.parameter_pane.titleChanged.connect(self.docks["parameters"].setWindowTitle)
        self.docks["parameters"].setWindowTitle(self.parameter_pane.title())

        self._configure_window()
        self._drag_watch = TabDragWatch(window, lambda: self.docks)
        self._apply_default_layout()

        for dock in self.docks.values():
            self._connect_polish(dock)
        window.installEventFilter(self)

        window.tabifiedDockWidgetActivated.connect(self._on_dock_activated)
        app = QApplication.instance()
        if app is not None:
            app.focusChanged.connect(self._on_focus_changed)

    def _build_audio_pane(self, dock: PaneDock) -> AudioPane:
        return AudioPane(
            self._graph_model,
            evaluate_now=self._evaluate_now,
            log=self._log,
            parent=dock,
        )

    def _connect_polish(self, dock: PaneDock) -> None:
        dock.dockLocationChanged.connect(self._schedule_polish)
        dock.topLevelChanged.connect(self._schedule_polish)

    # -- terminal unread badges --------------------------------------------

    def _on_terminal_unread(self, counts: Mapping[str, int]) -> None:
        """Mirror the Terminal pane's unread counts onto its header
        pills and its dock's window title (the tab text)."""
        dock = self.docks["terminal"]
        dock.header.set_badges(counts)
        dock.setWindowTitle(badge_title(PANE_TITLES["terminal"], counts))

    def _terminal_has_focus(self) -> bool:
        """Whether keyboard focus is inside the Terminal dock, so a
        record arriving now is already read."""
        dock = self.docks["terminal"]
        if not shiboken6.isValid(dock):
            return False
        focus = QApplication.focusWidget()
        return focus is not None and (focus is dock or dock.isAncestorOf(focus))

    def _on_focus_changed(self, _old: object, new: object) -> None:
        """Keyboard focus landing inside the Terminal dock marks it read
        (and records arriving while it stays there are never counted:
        :meth:`_terminal_has_focus`)."""
        dock = self.docks["terminal"]
        if not shiboken6.isValid(dock) or new is None:
            return
        if new is dock or dock.isAncestorOf(new):
            self.terminal_pane.mark_read()

    def _on_dock_activated(self, dock: QDockWidget) -> None:
        """Activating the Terminal's tab marks it read."""
        if dock is self.docks["terminal"]:
            self.terminal_pane.mark_read()

    # -- construction ----------------------------------------------------

    def _configure_window(self) -> None:
        window = self.window
        # GroupedDragging is what lets a tab be dragged *out*
        # of a dock tab bar to float its pane -- without it Qt only
        # reorders tabs, and a tabified pane has no title bar of its own
        # to drag.  Its other effect, dragging a title bar moves
        # the whole tab group, is moot for the same reason.
        window.setDockOptions(
            QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AnimatedDocks
            | QMainWindow.DockOption.GroupedDragging
        )
        window.setCorner(
            Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea
        )
        window.setTabPosition(
            Qt.DockWidgetArea.BottomDockWidgetArea, QTabWidget.TabPosition.North
        )
        window.setDocumentMode(True)

    def _apply_default_layout(self) -> None:
        """Parameters | Terminal | one tab group [Metrics, Canvas,
        Camera, and Audio when enabled] (Metrics current) -- the verified Qt
        sequence."""
        window = self.window
        p = self.docks["parameters"]
        t = self.docks["terminal"]
        m = self.docks["metrics"]
        c = self.docks["canvas"]
        k = self.docks["camera"]
        a = self.docks.get("audio")
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, p)
        window.splitDockWidget(p, t, Qt.Orientation.Horizontal)
        window.splitDockWidget(t, m, Qt.Orientation.Horizontal)
        window.tabifyDockWidget(m, c)
        window.tabifyDockWidget(m, k)
        if a is not None:
            window.tabifyDockWidget(m, a)
        m.raise_()
        window.resizeDocks(
            [p, t, m],
            [
                int(APP["parameter_split"]),
                int(APP["terminal_split"]),
                int(APP["metrics_split"]),
            ],
            Qt.Orientation.Horizontal,
        )
        window.resizeDocks([p], [int(APP["lower_split"])], Qt.Orientation.Vertical)
        self._polish_tab_bars()

    # -- pane lifecycle ----------------------------------------------------

    def return_to_tabs(self, dock: PaneDock) -> None:
        """Close ``dock`` back into the tab group instead of hiding it:
        floating first un-floats it (``tabifyDockWidget`` is a
        no-op on a floating dock), then it joins the bottom area's
        largest existing tab group -- or, with none left (every other
        pane already floating), simply re-docks alone."""
        window = self.window
        candidates = [
            d
            for d in self.docks.values()
            if d is not dock
            and not d.isFloating()
            and window.dockWidgetArea(d) == Qt.DockWidgetArea.BottomDockWidgetArea
        ]
        target = None
        if candidates:
            target = max(
                candidates, key=lambda d: (len(window.tabifiedDockWidgets(d)), d.x())
            )
        if dock.isFloating():
            dock.setFloating(False)
        if target is not None:
            window.tabifyDockWidget(target, dock)
        else:
            window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        dock.show()
        dock.raise_()
        self._schedule_polish()

    def set_pane_enabled(self, key: str, on: bool) -> None:
        """Add or remove an optional pane (:data:`OPTIONAL_PANES`) while
        the window is running, following its feature switch.

        Adding builds the dock, places it where a saved layout had it
        (or, failing that, in the bottom area's largest tab group) and
        keeps :attr:`docks` in :data:`PANE_KEYS` order.  Removing stops
        the pane's playback and deletes the dock.  A request that
        matches the current state does nothing.

        Raises
        ------
        KeyError
            If ``key`` is not an optional pane.
        """
        if key not in OPTIONAL_PANES:
            raise KeyError(key)
        if on == (key in self.docks):
            return
        window = self.window
        if on:
            dock = PaneDock(key, PANE_TITLES[key], self, window)
            self.audio_pane = self._build_audio_pane(dock)
            dock.setWidget(self.audio_pane)
            self.docks = {
                k: dock if k == key else self.docks[k]
                for k in PANE_KEYS
                if k == key or k in self.docks
            }
            self._connect_polish(dock)
            # A dock the window has no saved slot for is refused
            # (restoreDockWidget must come before any addDockWidget,
            # which would claim the slot and report success).
            if not window.restoreDockWidget(dock):
                window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
                self.return_to_tabs(dock)
            dock.show()
            self._schedule_polish()
            return
        dock = self.docks.pop(key)
        if self.audio_pane is not None:
            self.audio_pane.detach_model()
        for signal in (dock.dockLocationChanged, dock.topLevelChanged):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(self._schedule_polish)
        window.removeDockWidget(dock)
        dock.deleteLater()
        self.audio_pane = None
        self._schedule_polish()

    def audio_pass_completed(self, result: Any, roots: tuple[int, ...]) -> None:
        """Forward a finished pass to the Audio pane when it exists --
        chained once at startup, so a pane added or removed later is
        followed without rewiring."""
        if self.audio_pane is not None:
            self.audio_pane.pass_completed(result, roots)

    def raise_pane(self, key: str) -> None:
        """Bring pane ``key`` to the front -- the View menu's per-pane
        raise action."""
        dock = self.docks[key]
        dock.show()
        dock.raise_()
        if dock.isFloating():
            dock.activateWindow()
        if key == "terminal":
            self.terminal_pane.mark_read()

    def reset_layout(self) -> None:
        """Discard the current arrangement and rebuild the default one
        -- the View menu's "Reset pane layout" (deterministic: no saved
        snapshot, always the same result).

        Un-floats every dock, then simply re-runs
        :meth:`_apply_default_layout`'s ``addDockWidget``/
        ``splitDockWidget``/``tabifyDockWidget``/``resizeDocks``
        sequence -- the same calls a fresh construction uses, and just
        as able to coerce an already-placed dock into position.
        Deliberately does **not** call ``window.removeDockWidget``
        first (a plan-specified alternative): probed offscreen
        (PySide6 6.11.1), removing every dock before re-adding it
        reliably prevented the following ``tabifyDockWidget`` calls
        from re-grouping them (``tabifiedDockWidgets`` came back empty
        every time, with or without extra ``processEvents`` spins) --
        every allowed state a pane dock can be in (bottom-docked, part
        of a tab group, or floating -- ``setAllowedAreas`` forbids any
        other area) is one ``addDockWidget``/``splitDockWidget``/
        ``tabifyDockWidget`` already knows how to coerce without first
        detaching it."""
        for dock in self.docks.values():
            dock.setFloating(False)
        self._apply_default_layout()

    # -- persistence (base/layout.py) --------------------------------------

    def save_layout(self, path: PathLike | None = None) -> Path:
        """Persist the window's geometry and dock state to the layout
        sidecar (``base/layout.py``)."""
        window = self.window
        state = LayoutState(
            geometry=bytes(window.saveGeometry().data()),
            state=bytes(window.saveState(LAYOUT_VERSION).data()),
        )
        return _save_layout_file(state, path)

    def restore_layout(self, path: PathLike | None = None) -> bool:
        """Restore a previously saved arrangement (``base/layout.py``);
        ``False`` (default arrangement kept) when nothing usable was
        saved.

        The window-level caller must apply this after the window's first
        polish pass (see ``PvaMainWindow._apply_initial_geometry``),
        never inline in a constructor on a native-backed hidden window.
        """
        state = _load_layout_file(path)
        if state is None:
            return False
        window = self.window
        window.restoreGeometry(QByteArray(state.geometry))
        ok = window.restoreState(QByteArray(state.state), LAYOUT_VERSION)
        if ok:
            free_floating_docks(self.docks)
            self._schedule_polish()
        return bool(ok)

    def prepare_quit(self) -> None:
        """Save the layout ahead of quitting (``closeEvent`` always
        accepts, module docstring) and detach the application-wide
        focus hook that clears the Terminal's unread counts.  Called via
        ``SessionFiles.shutdown``'s ``on_quit`` hook, which already
        swallows any exception this raises; kept under its original
        name since that hook wiring (``app.py``'s ``closeEvent``) still
        reads correctly unchanged."""
        app = QApplication.instance()
        if app is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                app.focusChanged.disconnect(self._on_focus_changed)
        self.save_layout()

    # -- tab-bar polish ------------------------------------------------------

    def _schedule_polish(self, *_args: object) -> None:
        QTimer.singleShot(0, self._polish_tab_bars)

    def _polish_tab_bars(self) -> None:
        """Thin wrapper over ``dock_polish.polish_tab_bars`` (the three
        polish passes are module-level functions shared with
        ``views/viewport_host.py``'s ``ViewportHost``); the same pass
        installs this window's tab-drag watch on any new tab bar, so a
        pane tab dragged out of its group leaves the window laying out
        normally."""
        # Queued from _schedule_polish: the window may be gone by the
        # time the timer fires (teardown right after a float).
        if not shiboken6.isValid(self) or not shiboken6.isValid(self.window):
            return
        polish_tab_bars(self.window, self.docks, self._drag_watch)

    def _sync_title_bars(self) -> None:
        """Thin wrapper over ``dock_polish.sync_title_bars`` -- see its
        docstring for the full rationale."""
        sync_title_bars(self.window, self.docks)

    def sync_header_heights(self) -> None:
        """Thin wrapper over ``dock_polish.sync_header_heights``
        -- see its docstring."""
        sync_header_heights(self.window, self.docks)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        if obj is self.window and event.type() == QEvent.Type.Show:
            self._schedule_polish()
        return super().eventFilter(obj, event)

    # -- selection render (app.py's _on_current_params) -----------------------

    def render_selection(
        self, display: SelectionDisplay, model: ParameterSetModel | None
    ) -> None:
        """Render one selection-driven update: the Parameters pane's
        form/title, the Canvas tab's group-mode display (whole-group
        selection), then its Actions-dropdown enablement -- moved
        verbatim from ``LowerStrip.render_selection``."""
        self.parameter_pane.render(display, model)
        self.canvas_tab.set_selection_display(display)
        self.canvas_tab.set_actions_enablement(enablement_for(display))

    # -- session load (app.py's _on_graph_replaced) ----------------------------

    def rebind(self, graph_model: GraphModel, metrics_model: MetricsModel) -> None:
        """Follow a session-load graph replacement: rebind the Metrics
        pane's model and the Canvas/Camera tabs' graph model, then
        clear the Parameters pane (no selection survives a load) --
        moved verbatim from ``LowerStrip.rebind``."""
        self._graph_model = graph_model
        self.metrics_pane.set_model(metrics_model)
        self.canvas_tab.set_graph_model(graph_model)
        self.camera_tab.set_graph_model(graph_model)
        if self.audio_pane is not None:
            self.audio_pane.set_graph_model(graph_model)
        self.parameter_pane.clear()

    # -- live style refresh (the Settings window's Style page) --------------

    def refresh_style(self) -> None:
        """Re-apply the tab bars' header font/pinned heights and each
        pane's own refresh after a live Style-page edit
        (``views/style_refresh.py``)."""
        self._polish_tab_bars()
        self.parameter_pane.refresh_style()
        self.canvas_tab.refresh_style()
        self.terminal_pane.refresh_style()
        for dock in self.docks.values():
            dock.header.refresh_style()

    # -- live units refresh (the Settings window's Defaults page) -----------

    def on_setting_applied(self, key: str, value: object) -> None:
        """React to a live Settings-dialog apply (``SessionFiles.
        on_setting_applied``): ``units.angle``/``units.length`` rebuild
        the open parameter form (:meth:`~_pva.views.panes.
        ParameterPane.refresh_style`, the pane's own existing rebuild-
        from-``_show_args`` path) and refresh the Camera tab's spins
        (:meth:`~_pva.views.camera_tab.CameraTab.refresh_units`) so
        either shows the new preferred unit immediately; any other key
        is ignored."""
        if key in ("units.angle", "units.length"):
            self.parameter_pane.refresh_style()
            self.camera_tab.refresh_units()
