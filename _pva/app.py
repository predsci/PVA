"""Assembly: the main window and its full wiring (headless-testable via
:func:`build_core`, the widget-free half; ``PvaMainWindow`` is the
pyvistaqt ``MainWindow``, SCHEMA "GUI surfaces").  ``PvaCore`` is a
thin assembly object -- the real logic lives in the controller modules
it wires together (:mod:`~_pva.controllers.dispatch`,
:mod:`~_pva.controllers.worker`, :mod:`~_pva.controllers.viewport`,
:mod:`~_pva.controllers.editing`); read those modules' docstrings for
the design, this one documents only what stays local to the assembly."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from functools import partial
from typing import Any

import shiboken6
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QSplitter, QWidget
from pyvistaqt import MainWindow

from .base import custom_colormaps
from .base.camera_views import CameraViews
from .base.favorites import Favorites
from .base.graph import Graph
from .base.opacity_functions import OpacityFunctions, set_library
from .base.plotter_theme import load_plotter_theme
from .base.settings import load_user_settings
from .controllers import (
    AnimateController,
    EvaluationScheduler,
    EvaluationWorker,
    FeedbackRelay,
    GraphEditingController,
    HistoryController,
    MacroController,
    PassDispatch,
    SessionController,
    UInputController,
    ViewportController,
    chain_callbacks,
)
from .controllers.metrics_wiring import bind_metrics
from .controllers.uinput import PickAdapter
from .models import (
    GraphModel,
    LogRecord,
    MetricsModel,
    ParameterSetModel,
    TerminalModel,
)
from .models.payload import payload_summary
from .views.canvas.feedback import EvaluationFeedback
from .views.canvas.scene import GraphScene, GraphView
from .views.docks import ViewportManager
from .views.favorites_ui import save_selection_as_favorite
from .views.graph_actions import optimize_layout as _optimize_layout_action
from .views.graph_actions import select_by_state, wire_edge_routes
from .views.menubar import build_menus, on_main_plotter_changed
from .views.menus import ORDER_ACTIONS, SELECT_ACTIONS, ask_group_name, groups_snapshot
from .views.pane_docks import PaneDocks
from .views.style import (
    APP,
    METRICS,
    apply_chrome,
    load_stylesheet,
    write_default_stylesheet,
)
from .views.table_view import install_dataset_tables
from .views.viewport import PlotViewport
from .views.viewport_cameras import collect_viewport_cameras, restore_viewport_cameras
from .views.viewport_host import ViewportHost
from .views.wheel_guard import WheelGuard

__all__ = ["PvaCore", "build_core", "PvaMainWindow", "build_app"]

#: How long ``shutdown`` waits for the worker thread to finish its
#: current node before giving up (a window close
#: must never hang indefinitely on a long-running trace).
_SHUTDOWN_WAIT_MS = 3000


# ---------------------------------------------------------------------------
# The widget-free core
# ---------------------------------------------------------------------------


class PvaCore:
    """The assembled models + controllers (no widgets); built by
    :func:`build_core`.  A thin holder for the references it wired
    together plus the two things spanning them -- session-load
    rewiring and shutdown; ``on_graph_replaced(GraphModel)``, when set,
    fires after a load so the window can rebuild its scene/feedback and
    rebind the metrics pane."""

    def __init__(
        self,
        graph_model: GraphModel,
        terminal_model: TerminalModel,
        metrics_model: MetricsModel,
        scheduler: EvaluationScheduler,
        worker: EvaluationWorker,
        dispatch: PassDispatch,
        editing: GraphEditingController,
        uinput: UInputController,
        session: SessionController,
        viewport_ctrl: ViewportController,
        macros: MacroController,
        history: HistoryController,
    ) -> None:
        self.graph_model = graph_model
        self.terminal_model = terminal_model
        self.metrics_model = metrics_model
        self.scheduler = scheduler
        self.worker = worker
        self.dispatch = dispatch
        self.editing = editing
        self.uinput = uinput
        self.session = session
        self.viewport_ctrl = viewport_ctrl
        self.macros = macros
        self.history = history
        self.on_graph_replaced: Callable[[GraphModel], None] | None = None

    # -- session-load graph replacement --------------------------------------

    def _on_graph_replaced(self, fresh: GraphModel) -> None:
        """Follow a session load: adopt the fresh GraphModel, clear the
        old scene's viewport actors, build a fresh MetricsModel
        (MetricsModel has no rebind), repoint every holder, then hand
        off to the window hook."""
        self.graph_model = fresh
        fresh.nodeDirtied.connect(self.viewport_ctrl.on_node_dirtied)
        fresh.nodeRemoved.connect(self.viewport_ctrl.on_node_removed)
        fresh.edgeAdded.connect(self.viewport_ctrl.on_edge_added)
        fresh.edgeRemoved.connect(self.viewport_ctrl.on_edge_removed)
        self.viewport_ctrl.clear_all_scenes()
        self.viewport_ctrl.rebind_graph(fresh)
        self.macros.rebind_graph(fresh)
        old_metrics = self.metrics_model
        fresh_metrics = MetricsModel(fresh.base)
        fresh_metrics.subscribe()
        bind_metrics(fresh_metrics, fresh, self.viewport_ctrl)
        self.metrics_model = fresh_metrics
        self.dispatch.metrics_model = fresh_metrics
        self.editing.metrics_model = fresh_metrics
        if old_metrics is not None:
            old_metrics.teardown()
        if self.on_graph_replaced is not None:
            self.on_graph_replaced(fresh)

    # -- lifecycle -----------------------------------------------------------

    def shutdown(self) -> None:
        """Stop the worker thread; dispose every node (Rule 6).  Forces
        every built, interrupt-declaring engine to interrupt first
        (a window close is not an edit and must never hang on a long
        node, unlike a plain ``supersede``), then bounds the thread
        wait."""
        self.worker.supersede()
        self.scheduler.force_interrupt_all()
        self.worker.stop(timeout_ms=_SHUTDOWN_WAIT_MS)
        for node in self.graph_model.base.nodes():
            with contextlib.suppress(Exception):  # best-effort teardown
                node.dispose()


def build_core(camera_views: CameraViews | None = None) -> PvaCore:
    """Assemble the widget-free half: models + scheduler/worker/
    dispatch + controllers, fully wired (dirty events, commits,
    pending sync, session graph replacement, the load-time pass
    trigger).

    Loads the user's persisted settings and plotter-theme overrides
    first, before anything else -- a bad ``settings.yaml`` resets to
    defaults, a bad ``plotter.toml`` key is skipped, each reported to
    the terminal once it exists, rather than taking the app down.

    ``camera_views`` is the saved-views store the Animate controller
    resolves an animation's named camera view through."""
    _settings, settings_problem = load_user_settings()
    plotter_problem = load_plotter_theme()
    graph = Graph()
    graph_model = GraphModel(graph)
    graph_model.subscribe()
    terminal_model = TerminalModel()
    for title, problem in (("settings", settings_problem), ("plotter", plotter_problem)):
        if problem is not None:
            terminal_model.append(LogRecord("error", None, title, problem))
    metrics_model = MetricsModel(graph)
    metrics_model.subscribe()

    scheduler = EvaluationScheduler(graph)
    worker = EvaluationWorker(scheduler)
    dispatch = PassDispatch(
        worker,
        graph_model=graph_model,
        terminal_model=terminal_model,
        metrics_model=metrics_model,
    )
    editing = GraphEditingController(
        graph_model,
        terminal_model,
        metrics_model,
        cascade_step=float(APP["cascade_step"]),
        cascade_wrap=int(APP["cascade_wrap"]),
        is_busy=lambda: scheduler.running,
        run_export=dispatch.run_export,
        holder_offset=float(METRICS["plotter_diameter"]) + float(APP["cascade_step"]),
        connected_offset=float(METRICS["node_width"]) + float(METRICS["layout_col_gap"]),
        new_node_input_side=str(APP["new_node_input_side"]),
        new_node_output_side=str(APP["new_node_output_side"]),
        layout_col_gap=float(METRICS["layout_col_gap"]),
        layout_row_gap=float(METRICS["layout_row_gap"]),
    )
    editing.attach()
    dispatch.on_pass_completed = editing.on_pass_completed  # SCHEMA: param ports
    uinput = UInputController(graph_model, terminal_model)
    session = SessionController(
        graph_model, terminal_model, scheduler=scheduler, dependents=(editing, uinput)
    )
    viewport_ctrl = ViewportController(
        graph_model,
        terminal_model,
        request_pass=dispatch.request_pass,
        evaluate_now=dispatch.evaluate_now,
        evaluate_many=dispatch.evaluate_many,
    )
    bind_metrics(metrics_model, graph_model, viewport_ctrl)
    session.pass_trigger = viewport_ctrl.request_auto_pass
    session.rebind_trigger = dispatch.rebind
    macros = MacroController(
        graph_model,
        request_action=editing.request_action,
        terminal_model=terminal_model,
    )
    animate = AnimateController(
        graph_model,
        dispatch=dispatch,
        viewport_for_plotter=viewport_ctrl.viewport_for_plotter,
        terminal_model=terminal_model,
        camera_views=camera_views,
    )
    history = HistoryController(graph_model, session, terminal_model)
    editing.history = history
    macros.history = history
    animate.history = history
    uinput.history = history
    session.history = history
    session.dependents = (*session.dependents, history, animate)
    core = PvaCore(
        graph_model,
        terminal_model,
        metrics_model,
        scheduler,
        worker,
        dispatch,
        editing,
        uinput,
        session,
        viewport_ctrl,
        macros,
        history,
    )
    core.animate = animate
    dispatch.on_commit = viewport_ctrl.on_commit
    dispatch.on_node_state = viewport_ctrl.on_node_state
    graph_model.nodeDirtied.connect(viewport_ctrl.on_node_dirtied)
    graph_model.nodeRemoved.connect(viewport_ctrl.on_node_removed)
    graph_model.edgeAdded.connect(viewport_ctrl.on_edge_added)
    graph_model.edgeRemoved.connect(viewport_ctrl.on_edge_removed)
    session.on_graph_replaced = core._on_graph_replaced
    session.ensure_main_plotter()  # a new session always has a main Plotter
    session.mark_saved()  # the fresh launch state is the "clean" baseline
    return core


# ---------------------------------------------------------------------------
# The main window
# ---------------------------------------------------------------------------


class PvaMainWindow(MainWindow):
    """The PVA main window (SCHEMA "GUI surfaces"): graph canvas | 3-D
    viewport central widget, above five dockable bottom panes
    (Parameters / Terminal / tabbed Metrics/Canvas/Camera group);
    File / Edit / Nodes / Groups / Favorites / View / Macros / Help menus. The
    worker thread starts on first show and stops on close."""

    # stage_hook: called after each major construction stage below
    # (the splash screen's PvaSplash.tick, so its dots keep animating
    # while the window is assembled off the splash's own timer).
    def __init__(
        self,
        parent: QWidget | None = None,
        show: bool = True,
        stage_hook: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("PVA")
        # The user stylesheet colors every card painted from here on;
        # first run seeds <PVA home>/style.toml with the defaults.
        write_default_stylesheet()
        load_stylesheet()
        app = QApplication.instance()
        if app is not None:
            apply_chrome(app)
            WheelGuard.install(app)
        notify = stage_hook or (lambda: None)
        self.camera_views = CameraViews.load()
        set_library(OpacityFunctions.load())
        custom_colormaps.set_library(custom_colormaps.CustomColormaps.load())
        self.core = build_core(camera_views=self.camera_views)
        notify()
        self.core.viewport_ctrl.auto_evaluate = True
        self._worker_started = False
        self.on_first_shown: list[Callable[[], None]] = []
        self._palette_pos: tuple[float, float] | None = None
        self.favorites = Favorites.load()
        self._build_canvas_and_viewport()
        notify()
        self._build_layout()
        notify()
        self._build_pane_docks()
        notify()
        self._build_menus()
        notify()
        self._wire_core()
        notify()
        self.viewport_manager = ViewportManager(self, self.core.viewport_ctrl, self.viewport_host)
        self._wire_viewport_manager(self.core.graph_model)
        self.viewport_manager.sync()  # extra Plotters from a fresh load
        notify()
        QTimer.singleShot(0, self._apply_initial_geometry)
        if show:
            self.show()

    # -- construction --------------------------------------------------------

    def _build_canvas_and_viewport(self) -> None:
        self.viewport = PlotViewport(self)
        self.viewport_host = ViewportHost(self.viewport, self)
        self.core.viewport_ctrl.viewport = self.viewport
        self.core.worker.viewport = self.viewport
        self.core.uinput.viewport = PickAdapter(self.viewport)
        self.core.uinput.resolve_viewport = self.core.viewport_ctrl.viewport_for_plotter
        self._apply_main_plotter_settings()
        self.scene = self._make_scene(self.core.graph_model)
        self.graph_view = GraphView(self.scene)
        self.feedback = EvaluationFeedback(self.scene, parent=self)
        self.feedback_relay = FeedbackRelay(self.scene, self.feedback)

    def _make_scene(self, graph_model: GraphModel) -> GraphScene:
        """One canvas scene over ``graph_model``, validator/topology
        injected, interaction signals wired."""
        scene = GraphScene(
            graph_model,
            validator=self.core.editing.validate_connect,
            can_deep_copy=self.core.editing.can_deep_copy,
            templates_provider=partial(groups_snapshot, self._template_error),
            favorites=self.favorites,
        )
        scene.on_error = self._template_error
        scene.connectRequested.connect(self._on_connect_requested)
        scene.disconnectRequested.connect(self._on_disconnect_requested)
        scene.groupCollapseToggled.connect(self.core.editing.set_group_collapsed)
        scene.cacheToggleRequested.connect(self.core.editing.set_force_cache)
        scene.graphActionRequested.connect(self._on_graph_action)
        scene.nudgeRequested.connect(self.core.editing.move_selection)
        scene.portSideRequested.connect(self.core.editing.place_port)
        scene.addRequested.connect(
            lambda type_name, x, y: self._on_add_node(type_name, (x, y))
        )
        scene.templateRequested.connect(
            lambda tmpl, x, y: self.core.editing.add_template(tmpl, anchor=(x, y))
        )
        scene.holderRequested.connect(self.core.editing.add_event_holder)
        scene.acceptorRequested.connect(self._on_acceptor_requested)
        scene.noteAddRequested.connect(self.core.editing.add_note)
        scene.noteDeleteRequested.connect(self.core.editing.delete_notes)
        scene.dragStarted.connect(self.core.editing.begin_drag)
        scene.dragMoved.connect(self.core.editing.record_drag_move)
        scene.dragEnded.connect(self.core.editing.end_drag)
        wire_edge_routes(scene, self.core.editing)
        return scene

    def _template_error(self, message: str) -> None:
        """Shared "a Stock/Saved group failed to load" reporter, used
        by both the Groups menu and the canvas background menu."""
        self._log("group", message, ok=False)

    def _apply_main_plotter_settings(self) -> None:
        """Apply the main Plotter's params to the fixed viewport
        (construction and every graph replacement)."""
        core = self.core
        graph = core.graph_model.base
        main_id = graph.main_plotter_id
        if main_id is not None and main_id in graph:
            core.viewport_ctrl.apply_plotter_settings(
                graph.node(main_id), self.viewport
            )

    def _build_layout(self) -> None:
        self.upper_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.upper_splitter.addWidget(self.graph_view)
        self.upper_splitter.addWidget(self.viewport_host)
        self.upper_splitter.setStretchFactor(0, 1)
        self.upper_splitter.setStretchFactor(1, 1)
        self.upper_splitter.setSizes(
            [int(APP["canvas_split"]), int(APP["viewport_split"])]
        )
        self.setCentralWidget(self.upper_splitter)

    def _build_pane_docks(self) -> None:
        self.pane_docks = PaneDocks(
            self.core.graph_model,
            self.graph_view,
            self.core.viewport_ctrl.viewport_for_plotter,
            self.core.terminal_model,
            self.core.metrics_model,
            self,
            editing=self.core.editing,
            arm_pick=self.core.uinput.arm_plotter_pick,
            camera_views=self.camera_views,
            make_camera_node=self.core.editing.add_camera_node,
            evaluate_now=self.core.dispatch.evaluate_now,
            log=lambda source, message, ok: self.core.editing.log(
                "info" if ok else "warning", message, title=source
            ),
        )
        self.parameter_pane = self.pane_docks.parameter_pane
        self.terminal_pane = self.pane_docks.terminal_pane
        self.metrics_pane = self.pane_docks.metrics_pane
        self.canvas_tab = self.pane_docks.canvas_tab
        self.camera_tab = self.pane_docks.camera_tab
        self.core.editing.camera_seed = self.camera_tab.node_seed
        self.core.session.collect_viewports = partial(
            collect_viewport_cameras, self.core.viewport_ctrl, self.camera_tab
        )
        self.core.session.restore_viewports = partial(
            restore_viewport_cameras,
            self.core.viewport_ctrl,
            self.camera_tab,
            log=self.core.session.log,
        )
        self.canvas_tab.graphActionRequested.connect(self._on_graph_action)
        self.canvas_tab.set_auto_execute(self.core.viewport_ctrl.auto_evaluate)
        self.canvas_tab.autoExecuteToggled.connect(
            self.core.viewport_ctrl.set_auto_evaluate
        )
        self.core.viewport_ctrl.on_auto_evaluate_changed = self._on_auto_execute_changed
        self.parameter_pane.actionRequested.connect(self._on_action_requested)
        self.parameter_pane.pickRequested.connect(self._on_pick_requested)
        self.parameter_pane.groupRenameRequested.connect(self.core.editing.rename_group)
        self.parameter_pane.portToggleRequested.connect(self.core.editing.toggle_port_exposed)

    def _build_menus(self) -> None:
        """File / Edit / Nodes / Groups / Favorites / View / Macros / Help and
        cross-menu wiring -- moved to ``views/menubar.py`` (app.py line
        budget; the Macros menu needed the room)."""
        build_menus(self)

    def _wire_core(self) -> None:
        core = self.core
        core.editing.on_current_params = self._on_current_params
        core.on_graph_replaced = self._on_graph_replaced
        core.dispatch.on_node_state = chain_callbacks(
            core.dispatch.on_node_state, self.feedback_relay.node_state
        )
        core.dispatch.on_pass_completed = chain_callbacks(
            core.dispatch.on_pass_completed, self.feedback_relay.pass_completed
        )
        core.graph_model.nodeDirtied.connect(self.feedback_relay.node_dirtied)
        self.dataset_tables = install_dataset_tables(self)
        core.dispatch.on_pass_completed = chain_callbacks(
            core.dispatch.on_pass_completed, self.pane_docks.audio_pass_completed
        )
        signal_close = getattr(self, "signal_close", None)
        if signal_close is not None:
            signal_close.connect(self.viewport.plotter.close)

    def _wire_viewport_manager(self, graph_model: GraphModel) -> None:
        """Wire dock sync/raise/title-binding to ``graph_model`` --
        moved into ``ViewportManager.set_graph_model`` (SCHEMA § Plotter)."""
        self.viewport_manager.set_graph_model(graph_model)

    # -- graph edits ---------------------------------------------------------

    def _on_add_node(
        self, type_name: str, position: tuple[float, float] | None = None, *, cascade: bool = False
    ) -> None:
        """Add a type at ``position``, or under the cursor when it is
        over the canvas and ``cascade`` is False; otherwise cascades."""
        if position is None and not cascade:
            position = self.graph_view.scene_pos_under_cursor()
        self.core.editing.add_node(type_name, position)

    # -- quick-add palette ---------------------------------------------------

    def _open_palette(self) -> None:
        """Open the palette at the cursor when it is over the canvas,
        otherwise centered on it -- either way that is where the
        chosen node lands."""
        viewport = self.graph_view.viewport()
        pos = self.graph_view.scene_pos_under_cursor()
        local = viewport.mapFromGlobal(QCursor.pos()) if pos is not None else viewport.rect().center()
        self._palette_pos = pos if pos is not None else tuple(self.graph_view.mapToScene(local).toTuple())
        self.quick_add.popup_at(viewport.mapToGlobal(local))

    def _on_connect_requested(
        self, src: int, dst: int, port: str, component: object, src_port: object = None
    ) -> None:
        comp = component if isinstance(component, str) else None
        sport = src_port if isinstance(src_port, str) else None
        self.core.editing.connect_with_component(
            int(src), int(dst), str(port), comp, sport
        )

    def _on_disconnect_requested(
        self, src: int, dst: int, port: str, component: object
    ) -> None:
        comp = component if isinstance(component, str) else None
        self.core.editing.request_disconnect(int(dst), str(port), comp, src=int(src))

    def _on_acceptor_requested(
        self, src: int, type_name: str, port: str, component: object
    ) -> None:
        comp = component if isinstance(component, str) else None
        self.core.editing.add_connected(int(src), str(type_name), str(port), comp)

    def _open_connect_menu(self) -> None:
        """The Connect Menu keyboard shortcut (SCHEMA § "Canvas
        right-click menu"): reads ``self.scene`` at fire time so it
        survives a session load's scene swap (mirrors
        :meth:`_open_palette`'s own precedent)."""
        self.scene.open_acceptor_menu_for_selection(self.graph_view)

    def _on_delete_selection(self) -> None:
        """Rule 6 deletion over the whole selection (confirm-free:
        removing a node never cascades to other nodes), plus every
        selected note (SCHEMA, "Notes": Qt-selectable, but not part of
        ``GraphModel.selection``)."""
        self.core.editing.delete_notes(self.scene.selected_note_ids())
        self.core.editing.delete_selection()

    # -- selection / parameter pane ------------------------------------------

    def _on_current_params(self, model: ParameterSetModel | None) -> None:
        """Render the selection's parameter model per the editing
        controller's rendering decision (``describe_selection``)."""
        selection = self.core.graph_model.selection
        display = self.core.editing.describe_selection(selection)
        self.groups_menu.set_selection_state(len(selection), display.any_grouped)
        self.pane_docks.render_selection(display, model)

    def _on_graph_action(self, action: str) -> None:
        """The shared Actions menu (pane dropdown + node context menu):
        evaluate / run / copy / deep copy / delete / group / ungroup /
        save group / favorite group / set as main plotter / optimize layout / stacking
        order (view-only) over the current selection.  ``run`` is
        explicit -- it evaluates everything currently stale regardless
        of the Auto execution switch."""
        editing = self.core.editing
        if action == "evaluate":
            self.core.dispatch.evaluate_many(self.core.graph_model.selection)
        elif action == "run":
            self.core.dispatch.request_pass()
        elif action == "copy":
            editing.duplicate_shallow_selection()
        elif action == "deep_copy":
            for nid, summary in editing.duplicate_deep_selection_payloads():
                self.scene.set_node_payload(nid, summary)
        elif action == "delete":
            editing.delete_selection()
        elif action == "group":
            editing.group_selection()
        elif action == "ungroup":
            editing.ungroup_selection()
        elif action == "save_group":
            name = ask_group_name(self)
            if name is not None:
                editing.save_selection_as_template(name)
        elif action == "favorite_group":
            save_selection_as_favorite(self)
        elif action == "set_main_plotter":
            selection = self.core.graph_model.selection
            if selection:
                editing.set_main_plotter(selection[0])
        elif action == "optimize_layout":
            _optimize_layout_action(self)
        elif action in ORDER_ACTIONS:
            self.scene.restack(action)
        elif action in SELECT_ACTIONS:
            select_by_state(self, action)

    def _on_action_requested(self, node_id: int, name: str) -> None:
        self.core.editing.request_action(node_id, name)

    def _on_pick_requested(self, node_id: int, name: str) -> None:
        """A pickable row's ⌖ press: arm the viewport pick."""
        self.core.uinput.arm(int(node_id), str(name))

    # -- session -------------------------------------------------------------

    def _on_graph_replaced(self, fresh: GraphModel) -> None:
        """Session load replaced the graph: rebuild the scene + feedback
        (repointed into ``feedback_relay``), rebind the metrics pane,
        and feed every already-cached node's payload description right
        away (a load never runs a pass, so nothing else would)."""
        old_scene = self.scene
        old_feedback = self.feedback
        self.scene = self._make_scene(fresh)
        self.graph_view.setScene(self.scene)
        self.feedback = EvaluationFeedback(self.scene, parent=self)
        self.feedback_relay.scene = self.scene
        self.feedback_relay.feedback = self.feedback
        fresh.nodeDirtied.connect(self.feedback_relay.node_dirtied)
        fresh.mainPlotterChanged.connect(partial(on_main_plotter_changed, self))
        self._wire_viewport_manager(fresh)
        self.viewport_manager.sync()  # drop stale docks, add the loaded ones
        self._apply_main_plotter_settings()
        self.pane_docks.rebind(fresh, self.core.metrics_model)
        self.groups_menu.set_selection_state(0, False)
        self.macros_menu.rebind(fresh)
        self.export_menu.rebind(fresh)
        self.dataset_tables.rebind(fresh)
        for node in fresh.base.nodes():
            if node.has_cache:
                self.scene.set_node_payload(
                    node.id, payload_summary(node.cached_payload)
                )
        old_feedback.deleteLater()  # no per-load accumulation
        old_scene.deleteLater()

    # -- Auto execution --------------------------------------------------------

    def _on_auto_execute_changed(self, flag: bool) -> None:
        """``ViewportController.on_auto_evaluate_changed`` hook: back-
        sync the Canvas tab's switch (a keyboard toggle or a fresh
        catch-up-on pass both bypass the tab's own widget) and log one
        terminal line, same wording as the Macros menu's Macro Mode
        toggle."""
        self.canvas_tab.set_auto_execute(flag)
        self._log("graph", f"Auto execution {'on' if flag else 'off'}")

    # -- logging ---------------------------------------------------------------

    def _log(self, source: str, message: str, ok: bool = True) -> None:
        """Append one record to the terminal model -- the one sink every
        non-dialog surface (Settings, template errors, ...) routes
        through."""
        self.core.terminal_model.append(
            LogRecord("info" if ok else "error", None, source, message)
        )

    # -- lifecycle -----------------------------------------------------------

    def _apply_initial_geometry(self) -> None:
        """Size the window from the style defaults and restore the saved
        pane layout (``PaneDocks.restore_layout``) -- deferred one
        event-loop turn after construction rather than done inline in
        ``__init__``.

        On macOS a hidden top-level whose child already created a native
        window (the VTK viewport's ``winId()``) loses any resize or
        ``restoreGeometry`` applied before its first polish pass and
        snaps back to Qt's default 640 x 480; the window would then open
        at that size on every launch and save it back on quit.  Applied
        after that pass, while still hidden, the geometry sticks and a
        maximized or fullscreen state round-trips, including un-zooming
        afterwards.
        """
        if not shiboken6.isValid(self):
            return
        self.resize(int(APP["window_width"]), int(APP["window_height"]))
        self.pane_docks.restore_layout()

    def showEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        """Start the evaluation worker thread on first show — from here
        on every trigger signal is queued to the worker and the GUI
        thread never evaluates — then run the ``on_first_shown``
        callbacks (after the worker starts, so their passes queue)."""
        super().showEvent(event)
        if not self._worker_started:
            self._worker_started = True
            self.core.worker.start()
            for callback in self.on_first_shown:
                callback()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        """Pending-settings guard, pane-layout save, then worker/plotter
        teardown (views/session_ui.py)."""
        if not self.session_files.shutdown(
            self.core, self.viewport, on_quit=self.pane_docks.prepare_quit
        ):
            event.ignore()
            return
        super().closeEvent(event)


def build_app(
    show: bool = True, stage_hook: Callable[[], None] | None = None
) -> tuple[PvaMainWindow, PvaCore]:
    """Construct the full application (requires a ``QApplication``);
    returns ``(window, window.core)`` for tests and scripting."""
    window = PvaMainWindow(show=show, stage_hook=stage_hook)
    return window, window.core
