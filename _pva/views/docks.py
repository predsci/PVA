"""ViewportManager: the extra-Plotter viewport tabs (SCHEMA § Plotter).

Moved out of ``app.py``: owns every **extra**
(non-main) Plotter's dock lifecycle.  The main Plotter's
:class:`~_pva.views.viewport.PlotViewport` stays fixed as ``views/
viewport_host.py``'s ``ViewportHost.main_dock``'s permanent widget;
each other Plotter node in the graph gets its own :class:`~_pva.views.
viewport.PlotViewport` inside a :class:`~_pva.views.viewport_host.
ViewportDock`, tabified onto the main dock by the host -- deleting the
Plotter node is the only way to close one (SCHEMA: the main Plotter
itself can never be deleted, ``GraphEditingController.confirm_delete``);
a user can also close a floated extra's window, which the dock's own
``closeEvent`` turns into "return to the tab group" rather than an
actual close.

``ViewportManager`` does not drive ``QMainWindow`` dock-area methods
on the top-level window directly -- every dock placement, tabify,
raise, and removal goes through the ``ViewportHost`` it is constructed
with instead (:meth:`ViewportManager._add` / :meth:`_drop` /
:meth:`raise_for_selection`).  It also binds each dock's title to its
Plotter node's own ``NodeModel.titleChanged`` (:meth:`_bind_title`)
-- the main dock's binding follows the current main Plotter and is
rebuilt on every
``mainPlotterChanged`` and session-load graph replacement
(:meth:`set_graph_model`, called from ``app.py``'s
``_wire_viewport_manager``).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

from ..base.nodes.plotter import PlotterNode
from .viewport import PlotViewport

if TYPE_CHECKING:
    from ..app import PvaMainWindow
    from ..controllers.viewport import ViewportController
    from ..models.graph import GraphModel
    from ..models.node import NodeModel
    from .viewport_host import ViewportDock, ViewportHost

__all__ = ["ViewportManager"]


class ViewportManager:
    """Owns every **extra** (non-main) Plotter's dock, and the main
    dock's title binding.

    :meth:`sync` is the single entry point for add/remove: called after
    any node add/remove and after a session-load graph replacement, it
    reconciles the live dock set against the current graph's Plotter
    nodes (added, removed, or entirely rebuilt).  :meth:`set_graph_model`
    is the entry point for everything else that must follow a fresh
    ``GraphModel`` -- sync wiring, selection raise, and the main dock's
    title rebind.

    Parameters
    ----------
    window : PvaMainWindow
        The owning main window -- supplies the parent for each new
        extra ``PlotViewport`` (reparented onto its dock immediately).
    viewport_ctrl : ViewportController
        The single source for both the current graph
        (``viewport_ctrl.graph_model``) and the live commit-target dict
        (``viewport_ctrl.viewports``) -- the *same* object across a
        session load (``PvaCore._on_graph_replaced`` rebinds it in
        place), so holding this reference once at construction stays
        valid for the window's whole lifetime.
    host : ViewportHost
        The nested dock host every viewport dock actually lives in.
    """

    def __init__(
        self,
        window: PvaMainWindow,
        viewport_ctrl: ViewportController,
        host: ViewportHost,
    ) -> None:
        self._window = window
        self._viewport_ctrl = viewport_ctrl
        self._host = host

    @property
    def docks(self) -> dict[int, ViewportDock]:
        """The live extra docks, keyed by Plotter node id."""
        return self._host.docks

    # -- wiring (app.py's _wire_viewport_manager) -----------------------------

    def set_graph_model(self, model: GraphModel) -> None:
        """Wire dock sync (node add/remove), selection raise, and the
        main dock's title binding to ``model`` -- called once at
        construction and again after every session-load graph
        replacement (``app._on_graph_replaced`` via ``app.
        _wire_viewport_manager``)."""
        model.nodeAdded.connect(lambda _nid: self.sync())
        model.nodeRemoved.connect(lambda _nid: self.sync())
        model.selectionChanged.connect(self.raise_for_selection)
        model.mainPlotterChanged.connect(lambda _nid: self._rebind_main_title(model))
        self._rebind_main_title(model)

    def _rebind_main_title(self, model: GraphModel) -> None:
        main_id = model.base.main_plotter_id
        if main_id is None or main_id not in model.base:
            return
        self._bind_title(self._host.main_dock, model.node_model(main_id))

    # -- dock lifecycle ---------------------------------------------------------

    def sync(self) -> None:
        """Reconcile docks against the current graph's Plotter nodes."""
        graph = self._viewport_ctrl.graph_model.base
        main_id = graph.main_plotter_id
        wanted = {
            node.id
            for node in graph.nodes()
            if isinstance(node, PlotterNode) and node.id != main_id
        }
        for plotter_id in list(self._host.docks):
            if plotter_id not in wanted:
                self._drop(plotter_id)
        for plotter_id in wanted:
            if plotter_id not in self._host.docks:
                self._add(plotter_id)

    def raise_for_selection(self, ids: tuple[int, ...]) -> None:
        """Raise the tab of a singly-selected Plotter, main included."""
        if len(ids) != 1:
            return
        plotter_id = ids[0]
        graph = self._viewport_ctrl.graph_model.base
        if plotter_id == graph.main_plotter_id:
            self._host.raise_plotter(None)
        elif plotter_id in self._host.docks:
            self._host.raise_plotter(plotter_id)

    def _add(self, plotter_id: int) -> None:
        vc = self._viewport_ctrl
        node = vc.graph_model.base.node(plotter_id)
        viewport = PlotViewport(self._window, frame=node.frame)
        vc.viewports[plotter_id] = viewport
        try:
            node_model = vc.graph_model.node_model(plotter_id)
            title = node_model.title
        except KeyError:
            node_model = None
            title = "Plotter"
        dock = self._host.add_extra(plotter_id, viewport, title)
        if node_model is not None:
            self._bind_title(dock, node_model)
        # A brand-new PlotViewport never had anything applied to it --
        # but ``_settings_seen`` is keyed by Plotter id alone: the id
        # that used to be the fixed main viewport's own target can
        # land here right after a "Set as Main Plotter" swap, with a
        # settings-seen entry the idempotence check would otherwise
        # wrongly treat as "already applied", silently skipping
        # chords/camera-events/background/axes/sun on this
        # actually-untouched dock).
        vc.invalidate_settings(plotter_id)
        vc.apply_plotter_settings(node, viewport)

    def _drop(self, plotter_id: int) -> None:
        self._host.remove(plotter_id)
        self._viewport_ctrl.viewports.pop(plotter_id, None)

    # -- title binding (extra docks: once; main dock: rebound on every --------
    # -- mainPlotterChanged/graph replacement) ---------------------------------

    def _bind_title(self, dock: ViewportDock, node_model: NodeModel) -> None:
        """Bind ``dock``'s window title to ``node_model.titleChanged``,
        disconnecting whatever model it was previously bound to (the
        main dock is rebound repeatedly; an extra dock is bound once,
        at creation)."""
        prev = getattr(dock, "_title_source", None)
        if prev is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                prev.titleChanged.disconnect(dock.setWindowTitle)
        dock.setWindowTitle(node_model.title)
        node_model.titleChanged.connect(dock.setWindowTitle)
        dock._title_source = node_model
