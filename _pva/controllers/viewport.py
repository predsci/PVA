"""ViewportController: app-level Plotter/viewport routing (SCHEMA § Plotter).

Moved out of ``app.py``'s ``PvaCore``: every
cross-cutting concern that routes a graph event to a live
:class:`~_pva.views.viewport.PlotViewport` duck -- Plotter
settings application, per-Plotter commit dispatch (a Plot or Camera
fans out to every Plotter it is wired into via ``scene``), pending-state
mirroring, node/edge removal cleanup, and interaction-event emission.

``ViewportLike`` documents the duck contract this
controller calls -- the exact methods
:meth:`~_pva.app.PvaCore.apply_plotter_settings` used to probe with
``getattr``/``callable`` before calling.  A headless test fake must now
implement the full surface (``isinstance(fake, ViewportLike)`` with
``@runtime_checkable`` is how the required test verifies it);
``PlotViewport`` itself satisfies it structurally, without inheriting
from it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple, Protocol, runtime_checkable

from PySide6.QtCore import QObject

from ..base.arming import (
    ChordArming,
    event_targets,
    holder_plotters,
    plotter_camera,
    plotter_chords,
    plotter_holders,
    refresh_pick_targets,
)
from ..base.geometry import stack_from_rtp, stack_from_xyz
from ..base.graph import Graph
from ..base.gridlines import GridLinesSpec
from ..base.nodes.holders import EventHolderNode, PickPointHolder
from ..base.nodes.leaves import CameraSpec, PlotNode, RenderSpec
from ..base.nodes.plotter import PlotterNode
from ..base.picking import MeshPick, PickHits, hits_to_stack
from ..base.plot3d import apply_plotter_params
from ..models.graph import GraphModel
from ..models.metrics import SceneEntry
from ..models.terminal import LogRecord, TerminalModel

__all__ = [
    "ViewportController",
    "ViewportLike",
    "PickChord",
    "format_pick_position",
    "scene_plotters",
]

#: One chord's live-arming quadruple, handed to ``ViewportLike.
#: set_pick_chords``: the pick mode, the fire-time
#: callback (receives one ``PickHits`` per point firing, one
#: ``MeshPick`` per mesh firing), the winning
#: holder's pyvista pick kwargs, and its parsed
#: ``target`` mesh (the Plot node id a pick must land on, or ``None``
#: for "any", never filtered).
PickChord = tuple[
    str,
    Callable[[PickHits], None] | Callable[[MeshPick], None],
    Mapping[str, object],
    int | None,
]

#: A :class:`~_pva.base.arming.ChordArming`'s ``mode`` -> the Plotter
#: event name it fires.
_EVENT_BY_MODE: dict[str, str] = {"point": "pick_point", "mesh": "pick_mesh"}


@runtime_checkable
class ViewportLike(Protocol):
    """The commit-target duck :class:`ViewportController` calls.

    Every method a live (or test-double) viewport must implement --
    replaces the five ``getattr`` + ``callable`` probes
    :meth:`ViewportController.apply_plotter_settings` used to run.
    """

    def execute_spec(self, spec: RenderSpec) -> object: ...

    def apply_camera(self, spec: CameraSpec) -> None: ...

    def remove_actor(self, node_id: int) -> None: ...

    def set_pending(self, node_id: int, pending: bool) -> None: ...

    def drop_node(self, node_id: int) -> None: ...

    def clear_scene(self) -> None: ...

    def set_pick_chords(self, chords: Mapping[str, PickChord]) -> None: ...

    def enable_camera_events(self, callback: Callable[[Any], None]) -> None: ...

    def disable_camera_events(self) -> None: ...

    def set_background(self, color: str | None) -> None: ...

    def set_show_axes(self, show: bool) -> None: ...

    def set_show_sun(self, show: bool) -> None: ...

    def set_grid_lines(self, spec: GridLinesSpec | None) -> None: ...

    def set_depth_peeling(
        self, enabled: bool, peels: int, occlusion_ratio: float
    ) -> None: ...

    def set_mode_hint(self, text: str | None) -> None: ...

    def set_letterbox(self, aspect: float | None) -> None: ...

    def actor_for(self, node_id: int) -> Any: ...

    def actor_ids(self) -> tuple[int, ...]: ...

    def apply_theme(self) -> None: ...

    @property
    def frame(self) -> str: ...

    def set_frame(self, frame: str) -> None: ...


class _PlotterSettings(NamedTuple):
    """One Plotter's applied-settings idempotence key: the
    render-only viewport-appearance params plus the
    derived arming state -- ``chords`` is a chord-sorted
    ``(chord, ChordArming)`` tuple, so a chord's own options are part
    of the comparison (an option edit on an active holder still breaks
    the cache, exactly like an ``active``/``chord`` flip)."""

    camera: bool
    background: object
    show_axes: bool
    show_sun: bool
    chords: tuple[tuple[str, ChordArming], ...]
    #: This Plotter's coordinate frame (``node.frame``) --
    #: part of the idempotence key so a main-plotter node swap (a
    #: different Plotter type taking over ``main_plotter_id``) always
    #: breaks the cache and re-applies, including the
    #: :meth:`ViewportController.apply_plotter_settings` frame switch.
    frame: str
    #: ``(depth_peeling, peels, occlusion_ratio)`` --
    #: shared by both Plotter leaves (``PlotterNode._common_params``).
    depth_peeling: tuple[bool, int, float]
    #: The grid-lines setting (``PlotterNode.grid_lines_spec``) --
    #: ``None`` while off or on an RTP Plotter; hashable, so an edit to
    #: any grid row breaks the cache.
    grid: GridLinesSpec | None


def format_pick_position(stack: Any, xyz: Any = None) -> str:
    """The terminal line for one picked point: ``(r, theta, phi)`` in
    R_sun and degrees (the app's angle default) for the **nearest**
    hit, plus the raw Cartesian ``(x, y, z)`` when the pick came from
    an XYZ Plotter, plus -- with pick-through on and more than one hit
    along the ray -- a trailing hit count.

    Parameters
    ----------
    stack : StackDataset
        A ``dataset(stack)`` event payload (R_sun / rad); only its
        nearest (index-0) row is reported.
    xyz : array-like, optional
        The Cartesian triple the nearest hit arrived as; omitted for
        an RTP Plotter.
    """
    r = float(stack.r.to_value("R_sun").reshape(-1)[0])
    t = float(stack.t.to_value("deg").reshape(-1)[0])
    p = float(stack.p.to_value("deg").reshape(-1)[0])
    text = f"picked point: r = {r:.4f} R_sun, theta = {t:.3f} deg, phi = {p:.3f} deg"
    if xyz is not None:
        x, y, z = (float(v) for v in tuple(xyz)[:3])
        text += f" (x, y, z = {x:.4f}, {y:.4f}, {z:.4f} R_sun)"
    if stack.r.size > 1:
        text += f" (+{stack.r.size - 1} more hits along the ray)"
    return text


def scene_plotters(graph: Graph, node_id: int) -> tuple[int, ...]:
    """Every Plotter id ``node_id`` (a Plot/Camera) renders into via
    its ``scene`` wiring, ascending by id -- a fan-out Plot commits the
    same actor to every one of them.  The forward counterpart of
    :func:`~_pva.base.arming.refresh_pick_targets`'s reverse walk from a
    Plotter to its feeding Plots.  An event edge (``src_port`` set) is
    never a ``scene`` edge and is skipped."""
    plotters: list[int] = []
    for edge in graph.consumers(node_id):
        if edge.port != "scene" or edge.src_port is not None:
            continue
        if edge.dst in graph and isinstance(graph.node(edge.dst), PlotterNode):
            plotters.append(edge.dst)
    return tuple(sorted(plotters))


class ViewportController:
    """Routes graph/interaction events to their live viewports.

    Parameters
    ----------
    graph_model : GraphModel
        The current observable graph adapter.
    terminal_model : TerminalModel, optional
        Commit-time viewport faults are logged here.
    request_pass : callable, optional
        ``request_pass()`` -- the dispatch trigger for a fresh pass
        (:meth:`request_auto_pass` calls it when :attr:`auto_evaluate`
        is on -- every implicit trigger routes through that one gate;
        see the Auto execution switch note below).
    evaluate_now : callable, optional
        ``evaluate_now(node_id)`` -- one-shot demand root for a single
        node (a render-only PlotNode edit, :meth:`on_node_dirtied`).
    evaluate_many : callable, optional
        ``evaluate_many(ids)`` -- one-shot demand roots for several
        nodes in a single pass (:meth:`rerender_all`, the Settings >
        Plotter Save hook).

    Attributes
    ----------
    viewport : ViewportLike or None
        The **main** Plotter's commit target (tests inject a recorder).
    viewports : dict of int to ViewportLike
        Extra Plotters' commit targets, keyed by Plotter node id (the
        window's :class:`~_pva.views.docks.ViewportManager`
        populates one per dock); empty in every headless
        single-viewport test.  A commit or node-removal for a
        Plot/Camera wired into a Plotter not in this dict (and not the
        main one) commits nothing visual -- ``set_pick_chords`` / dock
        construction always keeps this dict and the live docks in
        lockstep.
    auto_evaluate : bool
        The Auto execution switch (Canvas tab's "Auto" toggle).  While
        True, every implicit trigger -- a dirtying edit, a wire, a
        pick, a macro fire, a session load, an undo/redo restore, a
        Settings > Plotter save, a render-only Plot edit -- requests a
        (superseding) pass through :meth:`request_auto_pass`.  While
        False, every one of
        those triggers is held instead: a dirtied node's badge still
        turns ``!``, a render-only Plot edit marks the Plot itself
        dirty rather than re-deriving its spec, and a dirty Plot's live
        actors are marked pending (optionally dimmed, ``render.
        dim_stale``) rather than removed -- the eventual explicit pass
        clears all of it through the normal commit/pending path.
        Explicit commands are never gated by this switch: ``Evaluate
        Selection`` (``dispatch.evaluate_many`` over the selection),
        ``Run`` (``dispatch.request_pass`` via ``app.py``'s
        ``_on_graph_action``), Export, Animate preview, and the
        Dataset-table evaluate action all call their dispatch method
        directly, bypassing :attr:`auto_evaluate` entirely.  A plain
        attribute assignment (``vc.auto_evaluate = True``) still works
        -- the property setter forwards to :meth:`set_auto_evaluate`.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        terminal_model: TerminalModel | None = None,
        request_pass: Callable[[], None] | None = None,
        evaluate_now: Callable[[int], None] | None = None,
        evaluate_many: Callable[[Iterable[int]], None] | None = None,
    ) -> None:
        self.graph_model = graph_model
        self.terminal_model = terminal_model
        self.request_pass = request_pass
        self.evaluate_now = evaluate_now
        self.evaluate_many = evaluate_many
        self.viewport: ViewportLike | None = None
        self.viewports: dict[int, ViewportLike] = {}
        self._auto_evaluate = False
        #: Fires ``(flag)`` whenever :meth:`set_auto_evaluate` actually
        #: changes the switch (Macro Mode's ``on_active_changed``
        #: pattern) -- ``app.py`` back-syncs the Canvas tab's switch
        #: through this hook. ``None`` (default) is a no-op.
        self.on_auto_evaluate_changed: Callable[[bool], None] | None = None
        #: The last settings tuple actually applied per Plotter id --
        #: a dirty walk that merely *reaches* a
        #: wired Plotter through its ``scene`` edge (an upstream data
        #: edit, not a Plotter parameter edit) must not re-arm picking
        #: or reset the camera-events/background/axes state every time.
        self._settings_seen: dict[int, _PlotterSettings] = {}
        #: The current Macro Mode corner hint (SCHEMA, "Macros"), or
        #: ``None`` while off -- remembered so a viewport registered
        #: later (an extra Plotter's dock) picks it up too, applied via
        #: :meth:`apply_plotter_settings`.
        self._mode_hint: str | None = None
        #: Plotter ids that have already gotten the "LOS/FOV focus mode
        #: and p-angle are ignored on an RTP Plotter" Terminal notice
        #: (:meth:`_notify_ignored_camera_focus`) --
        #: a camera drag re-committing the same ignored spec every
        #: frame must not spam the terminal; discarded once a later
        #: commit for that Plotter returns to a plain explicit,
        #: zero-p_angle pose, so a later reoccurrence notices again.
        self._frame_ignore_notified: set[int] = set()
        #: Fires after every routed commit (``controllers/metrics_wiring.py``'s
        #: ``bind_metrics`` binds the Metrics model's ``refresh`` here);
        #: ``None`` is a no-op.
        self.on_committed: Callable[[], None] | None = None

    # -- Auto execution switch -----------------------------------------------

    @property
    def auto_evaluate(self) -> bool:
        """The Auto execution switch (see the class docstring)."""
        return self._auto_evaluate

    @auto_evaluate.setter
    def auto_evaluate(self, flag: bool) -> None:
        self.set_auto_evaluate(flag)

    def set_auto_evaluate(self, flag: bool) -> None:
        """Set the Auto execution switch; a no-op when ``flag`` matches
        the current value.  Fires :attr:`on_auto_evaluate_changed` on
        an actual change, then -- turning **on** only -- requests one
        catch-up pass (:attr:`request_pass`, if injected) so whatever
        piled up dirty while it was off runs immediately."""
        flag = bool(flag)
        if flag == self._auto_evaluate:
            return
        self._auto_evaluate = flag
        if self.on_auto_evaluate_changed is not None:
            self.on_auto_evaluate_changed(flag)
        if flag and self.request_pass is not None:
            self.request_pass()

    def request_auto_pass(self) -> None:
        """The one gate every implicit trigger gates a pass request
        through: request a pass iff :attr:`auto_evaluate` is on and
        :attr:`request_pass` is injected.  A no-op while the switch is
        off -- the caller is responsible for leaving the graph in a
        visibly-dirty state instead (badge, pending actor)."""
        if self._auto_evaluate and self.request_pass is not None:
            self.request_pass()

    def _refresh_node_badge(self, node_id: int) -> None:
        """Refresh ``node_id``'s :class:`~_pva.models.node.NodeModel`
        badge outside a dirty walk -- a direct ``mark_dirty`` call on
        the base node (the Auto execution switch's held paths, which
        mutate a node's dirty flag by hand rather than going through
        :class:`~_pva.base.graph.Graph`'s own dirty walk) fires no
        ``on_dirtied`` hook on its own, so the model would otherwise
        never learn its badge changed."""
        try:
            model = self.graph_model.node_model(node_id)
        except KeyError:
            return
        model.refresh_state()

    def _mark_plot_pending(self, node_id: int) -> None:
        """Mark every live viewport's actor for Plot ``node_id``
        pending (Auto execution off: stale visuals stay on screen,
        optionally dimmed via ``render.dim_stale``, until the next
        pass clears the mark through :meth:`on_node_state`)."""
        for _plotter_id, viewport in self.viewports_for_root(node_id):
            viewport.set_pending(node_id, True)

    def rebind_graph(self, graph_model: GraphModel) -> None:
        """Point this controller at a replacement :class:`GraphModel`
        (session load) -- clears the settings-seen cache too: a fresh
        graph's node ids are unrelated to the old one's, so a stale
        entry could wrongly suppress the first real apply."""
        self.graph_model = graph_model
        self._settings_seen.clear()
        self._frame_ignore_notified.clear()

    def invalidate_settings(self, plotter_id: int) -> None:
        """Forget ``plotter_id``'s last-applied settings tuple, if any.

        ``_settings_seen`` is keyed by Plotter id alone, not by
        ``(id, viewport)`` -- a Plotter promoted to (or demoted from)
        main keeps its own ``frame`` untouched, but the *viewport
        instance* its settings apply to changes (the fixed main
        viewport vs. its own dock), so a settings tuple that happens to
        match what was last applied to the *other* viewport would
        otherwise make :meth:`apply_plotter_settings` wrongly skip
        (the idempotence check compares only the tuple, never the
        target). A no-op for an id that was never cached."""
        self._settings_seen.pop(plotter_id, None)

    def _settings_tuple(self, node: PlotterNode) -> _PlotterSettings:
        """The settings actually applied to a Plotter's viewport -- the
        per-chord pick arming table derived from its wired holders
        (:func:`~_pva.base.arming.plotter_chords`, which replaces
        the retired chordless ``plotter_arming``/``plotter_pick_
        options`` pair) plus the camera-tracking state
        (:func:`~_pva.base.arming.plotter_camera`) and the remaining
        viewport-appearance params.  A chord's options are part of its
        own entry, so an option edit (e.g. ``tolerance``) on an active
        holder still breaks the idempotence cache exactly like an
        ``active``/``chord`` flip."""
        graph = self.graph_model.base
        chords = tuple(sorted(plotter_chords(graph, node.id).items()))
        p = node.params
        return _PlotterSettings(
            camera=plotter_camera(graph, node.id),
            background=p["background"].value,
            show_axes=bool(p["show_axes"].value),
            show_sun=bool(p["show_sun"].value) if "show_sun" in p else False,
            chords=chords,
            frame=node.frame,
            depth_peeling=(
                bool(p["depth_peeling"].value),
                int(p["peels"].value or 0),
                float(p["occlusion_ratio"].value or 0.0),
            ),
            grid=node.grid_lines_spec(),
        )

    # -- Plotter settings (render-only edits, SCHEMA § Plotter) -------------

    def apply_plotter_settings(self, node: PlotterNode, viewport: ViewportLike) -> None:
        """Apply a Plotter's viewport-setting params to its live
        viewport (render-only edits, SCHEMA § Plotter) -- a no-op when
        the settings tuple already matches the last one applied to this
        Plotter id: a dirty walk that reaches a wired
        Plotter through an upstream edit must not re-apply.

        ``set_pick_chords`` hands back the viewport's own raw
        :class:`~_pva.base.picking.PickHits` (Cartesian plotter-space
        points, same as the one-shot pickable-parameter ⌖, or -- on an
        :class:`~_pva.base.nodes.plotter.RTPPlotterNode`'s viewport,
        ``node.frame == "spherical"`` -- the untransformed ``(r, t,
        p)`` triples, "no transform anywhere"); ``enable_camera_events``
        hands back a plain position/focal/up triple. The per-chord
        callbacks (:meth:`_pick_callback`) convert a point pick's
        ``PickHits`` to the declared ``dataset(stack)`` event payload
        accordingly (always carrying a ``hit`` value array), fire a
        mesh pick's :class:`~_pva.base.picking.MeshPick` dataset as is,
        and target only that chord's holders (plus any non-holder consumer wired straight to
        the event) before emitting.

        A frame mismatch between ``node.frame`` and the live
        ``viewport.frame`` (a different Plotter type now owns this
        commit target -- a main-plotter swap, SCHEMA § Plotter) is
        corrected here, before anything else: :meth:`ViewportLike.
        set_frame` clears the viewport's actors, so it must run before
        the pick/camera arming below re-derives callbacks bound to the
        new frame.
        """
        settings = self._settings_tuple(node)
        if self._settings_seen.get(node.id) == settings:
            return
        self._settings_seen[node.id] = settings
        if viewport.frame != settings.frame:
            viewport.set_frame(settings.frame)
        # Not gated on the idempotence check above -- a fresh viewport
        # (a just-added dock) always reaches here the first time, which
        # is exactly when it needs the currently-remembered hint.
        viewport.set_mode_hint(self._mode_hint)

        table: dict[str, PickChord] = {}
        for chord, arming in settings.chords:
            event_name = _EVENT_BY_MODE[arming.mode]
            table[chord] = (
                arming.mode,
                self._pick_callback(
                    node.id, event_name, arming.holders, settings.frame
                ),
                dict(arming.options),
                arming.target,
            )
        viewport.set_pick_chords(table)

        def _on_camera(
            payload: Any, _pid: int = node.id, _frame: str = settings.frame
        ) -> None:
            position = payload[0] if isinstance(payload, (tuple, list)) else payload
            stack = (
                stack_from_rtp([position])
                if _frame == "spherical"
                else stack_from_xyz([position])
            )
            self.emit_plotter_event(_pid, "camera", stack)

        if settings.camera:
            viewport.enable_camera_events(_on_camera)
        else:
            viewport.disable_camera_events()

        apply_plotter_params(viewport, node)

    def _pick_callback(
        self, plotter_id: int, name: str, holders: tuple[int, ...], frame: str
    ) -> Callable[[Any], None]:
        """One chord's fire-time callback.  A ``pick_point`` payload --
        a :class:`~_pva.base.picking.PickHits` (a bare triple/array
        still coerces to a single hit, index 0,
        :meth:`~_pva.base.picking.PickHits.coerce`) -- converts to the
        declared ``dataset(stack)`` event payload, which always carries
        a ``hit`` value array (dimensionless int, 0 = nearest,
        :func:`~_pva.base.picking.hits_to_stack`).  A ``pick_mesh``
        payload must be a :class:`~_pva.base.picking.MeshPick`, whose
        ``data`` (the picked Plot's source dataset) is emitted
        verbatim; anything else is ignored with a terminal warning.
        Either way this firing's targets are computed **at fire time**
        (:func:`~_pva.base.arming.event_targets` -- ``holders`` is this
        chord's own arming, fixed when the chord was armed, but the
        non-holder consumer set can only be read live)."""

        def _on_pick(payload: Any) -> None:
            if name == "pick_mesh":
                if not isinstance(payload, MeshPick):
                    if self.terminal_model is not None:
                        self.terminal_model.append(
                            LogRecord(
                                "warning",
                                plotter_id,
                                self.graph_model.base.node(plotter_id).title,
                                "ignored a mesh pick payload of type "
                                f"{type(payload).__name__} (expected MeshPick)",
                            )
                        )
                    return
                targets = event_targets(
                    self.graph_model.base, plotter_id, name, holders
                )
                self.emit_plotter_event(
                    plotter_id, name, payload.data, targets=targets
                )
                return
            hits = PickHits.coerce(payload)
            stack = hits_to_stack(hits, frame=frame)
            targets = event_targets(self.graph_model.base, plotter_id, name, holders)
            self.emit_plotter_event(plotter_id, name, stack, targets=targets)
            if name == "pick_point":
                self._log_pick(
                    holders, stack, None if frame == "spherical" else hits.points[0]
                )

        return _on_pick

    def _log_pick(self, holders: tuple[int, ...], stack: Any, xyz: Any) -> None:
        """Write one ``pick_point`` firing's position to the terminal
        pane, once per Pick Point holder on the fired chord whose
        ``log`` param is on (a plain info record titled with the
        holder; ``log`` is a presentation option, never a pyvista pick
        kwarg -- ``PickPointHolder.pick_options`` skips it).

        Parameters
        ----------
        holders : tuple of int
            The fired chord's holder ids (this chord's arming).
        stack : StackDataset
            The emitted event payload (R_sun / rad); only the nearest
            hit (index 0) is reported, plus a trailing count of any
            further hits along the ray (pick-through).
        xyz : array-like or None
            The raw Cartesian nearest hit (an XYZ Plotter), or
            ``None`` for an RTP Plotter, whose picks arrive already
            spherical.
        """
        if self.terminal_model is None:
            return
        graph = self.graph_model.base
        message: str | None = None
        for holder_id in holders:
            if holder_id not in graph:
                continue
            holder = graph.node(holder_id)
            if not isinstance(holder, PickPointHolder) or "log" not in holder.params:
                continue
            if not holder.params["log"].value:
                continue
            if message is None:
                message = format_pick_position(stack, xyz)
            self.terminal_model.append(
                LogRecord("info", holder_id, holder.title, message)
            )

    # -- viewport resolution (per-Plotter routing, SCHEMA § Plotter) --------

    def viewport_for_plotter(self, plotter_id: int) -> ViewportLike | None:
        """The commit target for Plotter ``plotter_id`` -- the main
        viewport for the main Plotter, else its dock's viewport
        (``self.viewports``, populated by the window's
        ``ViewportManager``; empty in every headless single-viewport
        test, so an extra Plotter with no live dock commits nothing)."""
        if plotter_id == self.graph_model.base.main_plotter_id:
            return self.viewport
        return self.viewports.get(plotter_id)

    def _owning_viewport(self, obj: QObject) -> tuple[bool, int | None]:
        """``(owned, plotter_id)`` for ``obj``: whether it is, or is a
        descendant of, the main viewport or a docked one, and which
        Plotter that viewport shows (the main Plotter's id for the main
        viewport, the dock's key otherwise)."""
        owned: list[tuple[Any, int | None]] = []
        if self.viewport is not None:
            owned.append((self.viewport, self.graph_model.base.main_plotter_id))
        owned.extend(
            (viewport, plotter_id)
            for plotter_id, viewport in self.viewports.items()
            if viewport is not None
        )
        if not owned:
            return False, None
        # Walk the QObject parent chain rather than calling
        # ``QWidget.isAncestorOf``: an application-level event filter
        # hands this every QObject in the process (QActions, QWindows,
        # timers), and ``isAncestorOf`` raises TypeError for a
        # non-QWidget argument.
        node: Any = obj
        while node is not None:
            for viewport, plotter_id in owned:
                if node is viewport:
                    return True, plotter_id
            parent = getattr(node, "parent", None)
            node = parent() if callable(parent) else None
        return False, None

    def owns_widget(self, obj: QObject) -> bool:
        """True when ``obj`` is, or is a descendant of, the main
        viewport or any docked one (SCHEMA, "Macros": keys live in 3D
        viewports only -- the scope gate ``MacroKeyFilter`` applies
        before ever calling ``MacroController.fire``)."""
        return self._owning_viewport(obj)[0]

    def plotter_for_widget(self, obj: QObject) -> int | None:
        """The id of the Plotter whose viewport contains ``obj`` (the
        main Plotter for the main viewport, the dock's key for a docked
        one), or None when ``obj`` lies in no viewport."""
        return self._owning_viewport(obj)[1]

    def set_mode_hint(self, text: str | None) -> None:
        """Show (or, ``None``, clear) the Macro Mode corner hint on
        every live viewport (main + docked); remembers ``text`` so a
        viewport registered later picks it up too (via
        :meth:`apply_plotter_settings`, the natural per-viewport
        "just registered" hook -- see :attr:`_mode_hint`)."""
        self._mode_hint = text
        for viewport in (self.viewport, *self.viewports.values()):
            if viewport is not None:
                viewport.set_mode_hint(text)

    def viewports_for_root(self, node_id: int) -> list[tuple[int, ViewportLike]]:
        """Every live ``(plotter_id, viewport)`` pair ``node_id`` (a
        Plot/Camera) renders into via its ``scene`` wiring, ascending by
        Plotter id (:func:`scene_plotters`) -- a Plotter in that list
        with no live viewport (:meth:`viewport_for_plotter` returns
        ``None``) is skipped, so a fan-out root with no live dock at all
        yields an empty list."""
        graph = self.graph_model.base
        pairs: list[tuple[int, ViewportLike]] = []
        for plotter_id in scene_plotters(graph, node_id):
            viewport = self.viewport_for_plotter(plotter_id)
            if viewport is not None:
                pairs.append((plotter_id, viewport))
        return pairs

    # -- arming (SCHEMA § Plotter: holders drive it) -------------------------

    def rearm_plotter(self, plotter_id: int) -> None:
        """Re-derive and re-apply one Plotter's settings (its arming
        table may have just changed -- a holder's ``active`` flip, an
        event edge added/removed, or a holder removed).  A no-op for an
        unknown id or a non-Plotter id; :meth:`apply_plotter_settings`
        itself no-ops when the derived settings did not actually change,
        and is skipped outright for a Plotter with no live
        viewport.

        Also refreshes every wired holder's ``target`` choices
        (:func:`~_pva.base.arming.refresh_pick_targets`) -- pure
        graph bookkeeping, unconditional on a live viewport existing.
        """
        graph = self.graph_model.base
        if plotter_id not in graph:
            return
        node = graph.node(plotter_id)
        if not isinstance(node, PlotterNode):
            return
        self._refresh_plotter_pick_targets(plotter_id)
        viewport = self.viewport_for_plotter(plotter_id)
        if viewport is not None:
            self.apply_plotter_settings(node, viewport)

    def _refresh_plotter_pick_targets(self, plotter_id: int) -> None:
        """Quietly refresh every holder wired to Plotter ``plotter_id``'s
        ``target`` choices -- called unconditionally (no live
        viewport needed) from :meth:`rearm_plotter` and the ``scene``-
        edge branches of :meth:`on_edge_added`/:meth:`on_edge_removed`."""
        graph = self.graph_model.base
        for holder_id in plotter_holders(graph, plotter_id):
            refresh_pick_targets(graph, holder_id)

    def rearm_all(self) -> None:
        """Re-derive and re-apply every Plotter's settings (a holder
        node removed -- no ``edgeRemoved`` fires for a removed node's
        own edges, so every Plotter must be swept)."""
        for node in self.graph_model.base.nodes():
            if isinstance(node, PlotterNode):
                self.rearm_plotter(node.id)

    # -- dirtying events (GraphModel.nodeDirtied) ----------------------------

    def on_node_dirtied(self, node_id: int) -> None:
        """Route one dirtied (or render-only edited) node.

        A PlotNode reported here while its own dirty flag is clear is a
        render-only edit (base ``dirties_on_edit = False``).  While
        :attr:`auto_evaluate` is on this drops its cached spec and
        re-derives it from live params through a one-shot pass with the
        Plot as root; while it is off, the edit is held instead -- the node
        is marked dirty by hand (:meth:`~_pva.base.nodes.abc.Node.
        mark_dirty`, which drops its own cache too), its NodeModel badge
        is refreshed outside the dirty walk that would normally do it
        (:meth:`_refresh_node_badge`), and its live actors are marked
        pending (:meth:`_mark_plot_pending`) rather than re-rendered --
        the eventual explicit pass clears all of it.  A PlotterNode
        reported here routes to :meth:`apply_plotter_settings` (itself a
        no-op when the settings did not actually change) regardless of
        the switch -- a Plotter's own render-only params are never held.
        An EventHolderNode reported here always re-arms the Plotter(s)
        it is wired from -- **not** gated on the holder's own dirty flag
        (unlike the PlotNode branch above): a holder with nothing
        downstream is never a demand root, so after its first firing it
        stays dirty forever with no pass ever clearing it, and gating on
        ``not node.dirty`` would then swallow every later ``active``
        edit (unchecking Active on a picked-but-unwired holder would
        never disarm the viewport).  Re-arming is cheap and idempotent
        (:meth:`apply_plotter_settings` no-ops on an unchanged settings
        tuple), so re-arming unconditionally costs nothing.  A dirty
        holder (a real firing, not an arming edit) additionally falls
        through to the generic branch below, exactly as before.  Every
        other real dirty event requests a pass through
        :meth:`request_auto_pass` (a no-op while the switch is off); a
        dirty Plot reached this way also gets its actors marked pending
        while the switch is off, on top of the badge the dirty walk
        already refreshed on its own (``GraphModel._on_dirtied``).
        """
        graph = self.graph_model.base
        if node_id not in graph:
            return
        node = graph.node(node_id)
        if isinstance(node, PlotNode) and not node.dirty:
            self._rerender_clean_plot(node)
            return
        if isinstance(node, PlotterNode):
            viewport = self.viewport_for_plotter(node_id)
            if viewport is not None:
                self.apply_plotter_settings(node, viewport)
            return
        if isinstance(node, EventHolderNode):
            for plotter_id in holder_plotters(graph, node_id):
                self.rearm_plotter(plotter_id)
            if not node.dirty:
                return
        self.request_auto_pass()
        if not self._auto_evaluate and isinstance(node, PlotNode) and node.dirty:
            self._mark_plot_pending(node_id)

    def _rerender_clean_plot(self, node: PlotNode) -> None:
        """Re-derive a clean Plot's spec: drop its cache and evaluate it
        now while Auto execution is on, else hold the edit (dirty badge,
        pending actors)."""
        if self._auto_evaluate:
            node.clear_cache()
            if self.evaluate_now is not None:
                self.evaluate_now(node.id)
        else:
            node.mark_dirty()
            self._refresh_node_badge(node.id)
            self._mark_plot_pending(node.id)

    def _on_scene_wired(self, src: int) -> None:
        """A Plot was just wired into a Plotter's ``scene`` port.  The
        connect dirties only the Plotter, which routes to no pass, so the
        Plot must be driven here: a dirty Plot requests a pass (held
        pending while Auto is off); a clean cached Plot is re-derived so
        the new Plotter receives its commit."""
        graph = self.graph_model.base
        if src not in graph:
            return
        node = graph.node(src)
        if not isinstance(node, PlotNode):
            return
        if node.dirty:
            self.request_auto_pass()
            if not self._auto_evaluate:
                self._mark_plot_pending(src)
        else:
            self._rerender_clean_plot(node)

    def rerender_all(self) -> None:
        """Clear every Plot's cached spec and re-derive them all in one
        pass -- the Settings > Plotter page's Save hook (``views/
        style_refresh.py``'s ``refresh_plotter_theme``), so a mesh-level
        theme edit (solid color, colormap, ...) shows immediately even
        on an already-evaluated Plot.  No-op with no Plot nodes.

        While :attr:`auto_evaluate` is off, the edit is held instead --
        every Plot is marked dirty by hand, its badge refreshed, and its
        actors marked pending, with no injected :attr:`evaluate_many`
        needed at all; while it is on, behavior is unchanged (a no-op
        with no injected :attr:`evaluate_many`)."""
        plots = [n for n in self.graph_model.base.nodes() if isinstance(n, PlotNode)]
        if not plots:
            return
        if not self._auto_evaluate:
            for node in plots:
                node.mark_dirty()
                self._refresh_node_badge(node.id)
                self._mark_plot_pending(node.id)
            return
        if self.evaluate_many is None:
            return
        ids: list[int] = []
        for node in plots:
            node.clear_cache()
            ids.append(node.id)
        self.evaluate_many(ids)

    # -- node removal (SCHEMA Rule 6: delete drops the viewport actor) ------

    def on_node_removed(self, node_id: int) -> None:
        """A node left the graph: drop its viewport bookkeeping.

        No PlotNode type check is needed -- the node is already gone
        from the graph by the time ``nodeRemoved`` fires, so its
        ``scene`` wiring can no longer be resolved; ``drop_node`` is
        dispatched to every live viewport (main + docked) since it is a
        no-op for an id that never had an actor there.  A removed
        holder's arming contribution vanishes with it, and no
        ``edgeRemoved`` fires for its own edges -- :meth:`rearm_all`
        sweeps every Plotter to pick that up."""
        for viewport in (self.viewport, *self.viewports.values()):
            if viewport is not None:
                viewport.drop_node(node_id)
        self.rearm_all()

    # -- event/scene-edge changes (SCHEMA § Plotter) -------------------------

    def on_edge_added(self, edge: object) -> None:
        """An event edge was connected (a holder wired from a
        Plotter's "+" port): re-arm the source Plotter -- its arming
        table may have just gained a contributor.

        A ``scene`` edge (a Plot wired into a Plotter) instead
        refreshes every wired holder's ``target`` choices --
        it just changed the domain, but never a Plotter's own arming.
        A no-op for any other ordinary data/component edge."""
        src_port = getattr(edge, "src_port", None)
        if src_port is not None:
            src = getattr(edge, "src", None)
            if src is not None:
                self.rearm_plotter(src)
            return
        if getattr(edge, "port", None) == "scene":
            dst = getattr(edge, "dst", None)
            if dst is not None:
                self._refresh_plotter_pick_targets(dst)
            src = getattr(edge, "src", None)
            if src is not None:
                self._on_scene_wired(src)

    def on_edge_removed(self, edge: object) -> None:
        """A ``scene`` edge dropped: remove the producer's actor from
        the Plotter it was wired into (the edge's own ``dst`` -- looked
        up before the edge vanished, unlike :meth:`viewports_for_root`,
        which reads the *current*, now-edgeless wiring), then refresh
        every wired holder's ``target`` choices -- the
        removed Plot may have been one of them.  An **event** edge
        dropped (a holder disconnected from a Plotter) instead re-arms
        the source Plotter -- its arming table may have just lost a
        contributor."""
        src_port = getattr(edge, "src_port", None)
        if src_port is not None:
            src = getattr(edge, "src", None)
            if src is not None:
                self.rearm_plotter(src)
            return
        port = getattr(edge, "port", None)
        if port != "scene":
            return
        dst = getattr(edge, "dst", None)
        src = getattr(edge, "src", None)
        if dst is None or src is None:
            return
        viewport = self.viewport_for_plotter(dst)
        if viewport is not None:
            viewport.drop_node(src)
        self._refresh_plotter_pick_targets(dst)

    # -- per-root commits -----------------------------------------------------

    def on_commit(self, root_id: int, payload: object) -> None:
        """Route one committed demand-root payload to every Plotter it
        is wired into via ``scene`` (:meth:`viewports_for_root`) --
        one actor per Plotter the root is wired into.

        RenderSpecs execute (``.visible`` honored by ``execute_spec`` —
        an invisible spec removes the actor), CameraSpecs apply (and,
        on a ``"spherical"`` viewport, may trigger one dedup'd Terminal
        notice -- :meth:`_notify_ignored_camera_focus`), a ``None``
        payload removes the root's actor; any other payload
        (an evaluate-now or export root) commits nothing visual and
        returns before touching any viewport.  Each viewport commits
        inside its own try/except, so a fault on one still lets the
        others commit; viewport faults are logged, never raised into
        the event loop.  A root deleted while its pass was in flight
        commits nothing — without this guard the stale commit would
        resurrect an actor ``drop_node`` already removed, with nothing
        left to remove it.
        """
        if root_id not in self.graph_model.base:
            return
        if not isinstance(payload, (RenderSpec, CameraSpec)) and payload is not None:
            return
        for plotter_id, viewport in self.viewports_for_root(root_id):
            try:
                if isinstance(payload, RenderSpec):
                    viewport.execute_spec(payload)
                elif isinstance(payload, CameraSpec):
                    viewport.apply_camera(payload)
                    self._notify_ignored_camera_focus(
                        root_id, plotter_id, viewport, payload
                    )
                else:
                    viewport.remove_actor(root_id)
                plotter = getattr(viewport, "plotter", None)
                if plotter is not None:
                    plotter.render()
            except Exception as exc:  # noqa: BLE001 — plotter faults must not crash
                if self.terminal_model is not None:
                    self.terminal_model.append(
                        LogRecord("error", root_id, "viewport", f"commit failed: {exc}")
                    )
        if self.on_committed is not None:
            self.on_committed()

    # -- scene measurement (Metrics pane) --------------------------------------

    @staticmethod
    def _actor_dataset(viewport: object, node_id: int) -> Any:
        """The dataset behind ``node_id``'s actor in ``viewport``, or
        ``None`` when the viewport has no such actor or it exposes no
        mapper dataset."""
        lookup = getattr(viewport, "actor_for", None)
        if lookup is None:
            return None
        actor = lookup(node_id)
        mapper = getattr(actor, "mapper", None)
        return getattr(mapper, "dataset", None)

    @staticmethod
    def _dataset_bytes(dataset: Any) -> int:
        kib = getattr(dataset, "actual_memory_size", None)
        return int(kib) * 1024 if isinstance(kib, (int, float)) else 0

    def scene_entries(self, node_id: int) -> tuple[SceneEntry, ...]:
        """One :class:`~_pva.models.metrics.SceneEntry` per Plotter
        ``node_id`` (a Plot) renders into, describing the dataset its
        actor holds there."""
        entries: list[SceneEntry] = []
        for plotter_id, viewport in self.viewports_for_root(node_id):
            dataset = self._actor_dataset(viewport, node_id)
            if dataset is None:
                continue
            entries.append(
                SceneEntry(
                    plotter_id,
                    int(getattr(dataset, "n_points", 0)),
                    int(getattr(dataset, "n_cells", 0)),
                    tuple(getattr(dataset, "array_names", ())),
                    self._dataset_bytes(dataset),
                )
            )
        return tuple(entries)

    def scene_total_bytes(self) -> int:
        """Bytes held by every actor's dataset across every live
        viewport (a dataset shared between actors counts once)."""
        seen: set[int] = set()
        total = 0
        for viewport in (self.viewport, *self.viewports.values()):
            ids = getattr(viewport, "actor_ids", None)
            if ids is None:
                continue
            for node_id in ids():
                dataset = self._actor_dataset(viewport, node_id)
                if dataset is None or id(dataset) in seen:
                    continue
                seen.add(id(dataset))
                total += self._dataset_bytes(dataset)
        return total

    def _notify_ignored_camera_focus(
        self, root_id: int, plotter_id: int, viewport: ViewportLike, spec: CameraSpec
    ) -> None:
        """One dedup'd Terminal notice when ``spec``'s ``focus_mode``/
        ``p_angle`` are meaningless on a ``"spherical"`` viewport.

        ``_PickArming.apply_camera``'s raw branch silently ignores
        LOS/FOV focus modes and any p-angle on an RTP Plotter -- real
        solar-frame Cartesian geometry it does not have -- which left
        that no-op entirely invisible from the UI (an ungated
        Camera-node ``focus_mode`` CHOICE). Logged once per Plotter id (not
        once per commit -- a camera drag re-commits the same ignored
        spec every frame) and reset once a later commit for that
        Plotter returns to a plain explicit, zero-p_angle pose, so a
        later reoccurrence notices again.
        """
        ignored = (
            spec.active
            and getattr(viewport, "frame", "cartesian") == "spherical"
            and (spec.focus_mode != "explicit" or bool(spec.p_angle))
        )
        if not ignored:
            self._frame_ignore_notified.discard(plotter_id)
            return
        if plotter_id in self._frame_ignore_notified or self.terminal_model is None:
            return
        self._frame_ignore_notified.add(plotter_id)
        graph = self.graph_model.base
        name = graph.node(plotter_id).title if plotter_id in graph else "Plotter"
        self.terminal_model.append(
            LogRecord(
                "info",
                root_id,
                "viewport",
                f"{name!r}: LOS/FOV focus mode and p-angle are ignored on an "
                "RTP Plotter (no transform anywhere)",
            )
        )

    # -- pending sync (Execution model, pending states) ---------------------

    def on_node_state(self, node_id: int, action: str) -> None:
        """Mirror a Plot node's ``'pending'`` runtime mark onto its
        actor (kept visible, not removed -- optionally dimmed, opt-in
        via the ``render.dim_stale`` setting, off by default), in every
        Plotter it is wired into (:meth:`viewports_for_root`).

        Reads ``action`` -- the exact state the pass-application layer
        just applied -- directly: no re-read of the node's
        runtime state, which could already have moved on by the time
        this queued notification is processed.
        """
        graph = self.graph_model.base
        if node_id not in graph:
            return
        if not isinstance(graph.node(node_id), PlotNode):
            return
        for _plotter_id, viewport in self.viewports_for_root(node_id):
            viewport.set_pending(node_id, action == "pending")

    # -- interaction events (SCHEMA § Plotter) -------------------------------

    def emit_plotter_event(
        self,
        plotter_id: int,
        name: str,
        payload: object,
        *,
        targets: frozenset[int] | None = None,
    ) -> None:
        """Route one viewport interaction (a pick, a camera gesture) to
        its Plotter's event port, then request a pass.

        ``payload`` is already in the coordinate convention (rtp) --
        the viewport's pick adapter converts from Cartesian at the
        boundary.  A stale or non-Plotter id is silently ignored (the
        dock may have outlived its node by a queued signal or two).

        Parameters
        ----------
        targets : frozenset of int, optional
            Forwarded to :meth:`~_pva.base.nodes.abc.Node.emit_event`
            -- the fired chord's holders plus any non-holder
            consumer wired straight to the event; ``None`` (a camera
            event, which has no chord) delivers to every consumer.
        """
        graph = self.graph_model.base
        if plotter_id not in graph:
            return
        node = graph.node(plotter_id)
        if not isinstance(node, PlotterNode):
            return
        node.emit_event(name, payload, targets=targets)
        self.request_auto_pass()

    # -- session-load cleanup -------------------------------------------------

    def clear_all_scenes(self) -> None:
        """Drop every live viewport's actors (a loaded graph starts a
        fresh scene)."""
        for viewport in (self.viewport, *self.viewports.values()):
            if viewport is not None:
                viewport.clear_scene()
