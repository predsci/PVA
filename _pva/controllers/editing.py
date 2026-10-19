"""GraphEditingController: GUI-side graph edits and their validation.

All GUI graph edits flow through the :class:`~_pva.models.graph.
GraphModel` (base first, signal after); this controller is where those
edits are *requested*, validated with terminal-pane rejection reasons
(SCHEMA, "GUI surfaces": an invalid drop is rejected with the reason
shown in the terminal pane), routed for identity-defining generator
edits, and gated by the Rule 6 cascade confirmation.

``validate_connect`` (the GhostEdge live tint) wraps base's pure
:meth:`~_pva.base.graph.Graph.check_connect`: the
Rule 1-3 checks and their reason strings live in exactly one place
(base), never duplicated here.

Identity-defining edits (SCHEMA, "Invalidation and evaluation"): a
connect or disconnect on a generator's engine-construction port — any
input port of a :class:`GeneratorNode` accepting the ``generator``
currency (e.g. the Tracer's ``br``/``bt``/``bp`` reader ports) —
additionally calls base ``Graph.identity_dirty``: the engine is
disposed and rebuilt at its
next evaluation and the downstream materializers rerun against it.
Param-level identity edits on generators route through the node's own
change hook (generators mark themselves identity-dirty), or through
:meth:`identity_edit` for controller-driven edits.

Copying (SCHEMA, "Copying"): :meth:`duplicate_shallow` clones one node
— same class, same parameter values, same incoming edges, fresh id;
:meth:`duplicate_deep` captures the node's computed payload into a
disconnected :class:`~_pva.base.nodes.snapshot.SnapshotNode`.  A
clean-uncached node's payload is normally re-pulled through the normal
pass machinery -- but only when the injected :attr:`is_busy` reports
the scheduler idle: the GUI thread must never
race the worker's single-flight ``Graph.evaluate``, so a clean-uncached
deep copy attempted while a pass is running is refused with a terminal
note instead.  :meth:`duplicate_shallow_selection` extends shallow copy
to a group: a subgraph clone whose internal edges remap to the copies
and whose external inputs re-wire to the same upstream sources.
:meth:`duplicate_deep_selection` extends deep copy to a group,
skipping each statically ineligible node (:meth:`can_deep_copy`) with
a terminal note instead of failing the whole selection.

Batch add (:meth:`_add_batch`, used by :meth:`add_template`): adds a small group of nodes and wires them
together in one shot, mirroring :meth:`duplicate_shallow_selection`'s
add-all-then-wire-under-one-guard structure.  :meth:`add_template`
additionally rebuilds the template's recorded group tree (SCHEMA,
"Groups") over the batch, deepest-first with ``children=`` -- the
Groups menu's / canvas menu's Stock ▸ / Saved ▸ entries
(:mod:`~_pva.views.menus`) route here after instantiating a
:class:`~_pva.base.templates.Template`.

Relevance (C3, SCHEMA § Plot relevance): ``_on_edge_added`` /
``_on_edge_removed`` / ``_on_node_removed`` refresh the current
parameter pane -- domains re-derived if stale, then
``ParameterSetModel.refresh_structure()`` -- whenever the topology
change touches the *currently selected* node; a Plot's
``visible_params`` reads the input-kind cache the Graph's
``on_input_kinds`` hook already updated by the time these fire.

Cascade geometry: this module never imports
``views.style`` -- the caller (``app.build_core``) injects the raw
``cascade_step`` / ``cascade_wrap`` numbers (the window reads them off
the live stylesheet); defaults matching the shipped stylesheet's own
numbers cover every headless/test construction that omits them.  The
GUI add-node default port sides (``new_node_input_side`` /
``new_node_output_side``) follow the same injection pattern.

Component/action routing (moved from ``PvaCore``):
:meth:`connect_with_component` closes the component-drag coupling after
a connect; :meth:`request_action` runs a node's generic BUTTON action
(the Exporter's worker-bound ``export`` is still routed by ``PvaCore``,
which alone holds the dispatch reference the worker call needs).

Notes (SCHEMA, "Notes"): :meth:`add_note` / :meth:`delete_notes` are
the canvas menus' and Delete key's entry points (detach is gone --
Delete Note is the only action on a hosted note); :meth:`_clone_notes`
is the shared clone-onto-mapping helper :meth:`duplicate_shallow` /
:meth:`duplicate_shallow_selection` / :meth:`duplicate_deep` call so a
copied node's (or, for a group copy, a recreated group's) hosted note
comes along (a node's own removal cascade already drops its note in
base, so :meth:`delete_selection` needs no note-specific code).
:meth:`add_template` rebuilds each of the dropped template's recorded
notes onto its node's/group's fresh id, after the batch add and the
group tree it builds.

Layout (SCHEMA, "GUI surfaces" -- Canvas tab "Optimize Layout"):
:meth:`optimize_layout` arranges a whole canvas
(``ids=None``, every top-level node/group), one group's own direct
members (``ids`` exactly a group's transitive member set,
:meth:`_matching_group`), or an arbitrary selection (nodes, plus any
fully-covered subgroup collapsed to one unit -- :meth:`whole_groups`)
via :func:`~_pva.views.canvas.layout.layered_layout`.  That module
(like :mod:`~_pva.views.canvas.stacking`, whose ``Entry`` tagging keeps
a group id from colliding with a same-numbered node id) is genuinely
Qt-free, unlike ``views.style`` above -- importing it here adds no Qt
dependency, so ``sizes``/``group_sizes``/``origin_provider`` are the
only things the window injects (the live geometry a Qt item/scene
alone knows), keeping this method itself Qt-free.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from ..base.arming import conflicting_holders, refresh_pick_targets, resolve_event_edge
from ..base.errors import PvaError, ValidationError
from ..base.graph import DataEdge, Graph, PassResult
from ..base.groups import Group
from ..base.groups import whole_groups as base_whole_groups
from ..base.nodes.abc import GeneratorNode, Node
from ..base.nodes.holders import EventHolderNode
from ..base.nodes.leaves import CameraNode, ExporterNode
from ..base.nodes.plotter import PlotterNode
from ..base.nodes.snapshot import SnapshotNode
from ..base.notes import NoteHost
from ..base.params import ParamKind
from ..base.paths import ensure_dir, groups_dir
from ..base.registries import NODE_REGISTRY
from ..base.templates import (
    Template,
    instantiate_template,
    save_template,
    template_from_graph,
)
from ..base.units import seed_units
from ..models.graph import GraphModel
from ..models.metrics import MetricsModel
from ..models.params import ParameterSetModel
from ..models.payload import PayloadSummary, payload_summary
from ..models.terminal import TerminalModel
from ..views.canvas.layout import layered_layout
from ..views.canvas.stacking import Entry, group_entry, node_entry
from .abc import Controller

if TYPE_CHECKING:
    from .history import HistoryController

__all__ = ["GraphEditingController", "SelectionDisplay"]

_T = TypeVar("_T")


@dataclass(frozen=True)
class SelectionDisplay:
    """The parameter pane's rendering decision for a selection
    (:meth:`GraphEditingController.describe_selection`) -- plain data,
    so the window's handler is a thin dispatch over it (app.py's
    ``PvaMainWindow._on_current_params``).

    ``kind`` is ``'empty'`` (clear the pane), ``'group'`` (the
    selection exactly matches a group's member set, collapsed or
    ``len > 1`` -- ``group_id``/``group_collapsed`` describe it),
    ``'multi'`` (show the ``count``/``any_deep``/``any_grouped``
    summary), or ``'single'`` (the remaining fields describe the one
    selected node's form; ``any_grouped`` is set when that node belongs
    to a group -- a 1-member *expanded* group still shows the node's
    form rather than ``'group'``)."""

    kind: str
    count: int = 0
    any_deep: bool = False
    node_id: int | None = None
    title: str | None = None
    note: str | None = None
    deep_copy_enabled: bool = False
    group_id: int | None = None
    group_collapsed: bool = False
    any_grouped: bool = False
    #: True iff exactly one node is selected, it is a ``PlotterNode``,
    #: and it is not the current main -- carries ``action_enablement``'s
    #: ``set_main_plotter`` bit through to the Canvas-tab Actions
    #: dropdown.  Always ``False`` for ``'multi'`` (more than one node
    #: is selected by definition).
    main_plotter_candidate: bool = False


#: Cascade geometry matching the shipped stylesheet's own defaults
#: (``views/style.py``'s ``APP["cascade_step"]`` / ``["cascade_wrap"]``)
#: -- used only when the caller (``app.build_core``, or a headless test
#: construction) does not inject its own numbers.
_DEFAULT_CASCADE_STEP = 32.0
_DEFAULT_CASCADE_WRAP = 12
#: The default event-holder landing offset, matching the shipped
#: stylesheet's ``plotter_diameter + cascade_step`` -- used only
#: when the caller does not inject its own number.
_DEFAULT_HOLDER_OFFSET = 128.0
#: The default acceptor-pick landing offset (:meth:`add_connected`),
#: matching the shipped stylesheet's own ``node_width +
#: layout_col_gap`` sum -- used only when the caller does not inject
#: its own number.
_DEFAULT_CONNECTED_OFFSET = 240.0
#: The GUI add-node default port sides, matching ``Node``'s own
#: constructor defaults -- used only when the caller does not inject
#: ``views.style``'s ``APP["new_node_input_side"]`` / ``["new_node_
#: output_side"]``.
_DEFAULT_NEW_NODE_INPUT_SIDE = "left"
_DEFAULT_NEW_NODE_OUTPUT_SIDE = "right"
#: :meth:`GraphEditingController.optimize_layout`'s column/row gaps,
#: matching the shipped stylesheet's own ``METRICS["layout_col_gap"]``
#: / ``["layout_row_gap"]`` -- used only when the caller does not
#: inject its own numbers (same ``views.style``-avoidance precedent as
#: ``cascade_step``/``cascade_wrap`` above; unlike those, the layout
#: *algorithm* itself -- :mod:`~_pva.views.canvas.layout` -- is a
#: genuinely Qt-free module and is imported directly, module docstring).
_DEFAULT_LAYOUT_COL_GAP = 60.0
_DEFAULT_LAYOUT_ROW_GAP = 32.0


class GraphEditingController(Controller):
    """Graph-edit requests: add, connect, disconnect, delete, select.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter every edit goes through.
    terminal_model : TerminalModel, optional
        Rejection reasons and edit failures land here.
    metrics_model : MetricsModel, optional
        Fed the selection (``set_selection``) on selection changes.
    cascade_step, cascade_wrap : float, int, optional
        The add/copy cascade's step size and wrap count --
        default landing spots advance ``cascade_step`` scene
        units per add, wrapping every ``cascade_wrap`` adds.  Defaults
        match the shipped stylesheet's own numbers.
    is_busy : callable, optional
        ``is_busy() -> bool``: True while an evaluation pass is running --
        :meth:`duplicate_deep` refuses a
        clean-uncached node while this reports True.  Defaults to
        "never busy" (headless/no-scheduler construction).
    run_export : callable, optional
        ``run_export(node_id)`` -- the worker-bound export pull
        (``PassDispatch.run_export``).  :meth:`request_action` routes
        an Exporter's ``export`` press here instead of the generic
        ``Node.handle_action`` path, since only this hook reaches the
        worker thread the pull needs.
    holder_offset : float, optional
        The horizontal offset (in scene units) :meth:`add_event_holder`
        lands a fresh event holder at, right of the Plotter's own
        position (SCHEMA § Plotter) -- default matches the shipped
        stylesheet's own ``plotter_diameter + cascade_step`` sum
        (``app.build_core`` injects the live numbers).
    connected_offset : float, optional
        The horizontal offset (in scene units) :meth:`add_connected`
        lands a fresh acceptor-picked node at, right of its source
        (SCHEMA § "Canvas right-click menu") -- default matches the
        shipped stylesheet's own ``node_width + layout_col_gap`` sum
        (``app.build_core`` injects the live numbers).
    new_node_input_side, new_node_output_side : str, optional
        The port sides a freshly added node (:meth:`add_node`, the
        Add-menu/palette path only -- template drops and session loads
        never apply this) starts with; default matches ``Node``'s own
        constructor defaults (``"left"``/``"right"``).  An invalid pair
        (a corrupted stylesheet override) falls back to those defaults
        with a ``warnings.warn`` instead of failing the add.
    layout_col_gap, layout_row_gap : float, optional
        :meth:`optimize_layout`'s column/row gaps, in scene units --
        default matches the shipped stylesheet's own
        ``METRICS["layout_col_gap"]`` / ``["layout_row_gap"]``
        (``app.build_core`` injects the live numbers).

    Attributes
    ----------
    current_params : ParameterSetModel or None
        The parameter pane's backing model for the selected node
        (rebuilt on every selection change; ``None`` when nothing is
        selected).
    on_current_params : callable or None
        Plain hook ``(ParameterSetModel | None)`` the parameter pane
        binds to.
    camera_seed : callable or None
        ``camera_seed() -> Mapping[str, object]`` -- the Camera pane's
        ``CameraTab.node_seed``, injected by ``app.py``.  A freshly
        added Camera node (:meth:`add_node`'s menu/palette/canvas path
        only -- never a template drop, session load, duplicate, or
        group copy) has each returned key set onto its params right
        after construction.  ``None`` (the default) skips seeding
        entirely -- the node keeps its class defaults, as in headless
        construction.
    history : HistoryController or None
        Optional hook: when set, every public
        mutating method below records a pre-mutation snapshot
        (:meth:`_record`) and discards it again on a guarded failure
        (:meth:`_mutate`); ``None`` (the default) makes every recording
        call a no-op, unchanged from before this feature.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        terminal_model: TerminalModel | None = None,
        metrics_model: MetricsModel | None = None,
        *,
        cascade_step: float = _DEFAULT_CASCADE_STEP,
        cascade_wrap: int = _DEFAULT_CASCADE_WRAP,
        is_busy: Callable[[], bool] | None = None,
        run_export: Callable[[int], None] | None = None,
        holder_offset: float = _DEFAULT_HOLDER_OFFSET,
        connected_offset: float = _DEFAULT_CONNECTED_OFFSET,
        new_node_input_side: str = _DEFAULT_NEW_NODE_INPUT_SIDE,
        new_node_output_side: str = _DEFAULT_NEW_NODE_OUTPUT_SIDE,
        layout_col_gap: float = _DEFAULT_LAYOUT_COL_GAP,
        layout_row_gap: float = _DEFAULT_LAYOUT_ROW_GAP,
    ) -> None:
        super().__init__(graph_model, terminal_model, metrics_model)
        self._add_count = 0
        self._cascade_step = float(cascade_step)
        self._cascade_wrap = max(1, int(cascade_wrap))
        self._is_busy = is_busy if is_busy is not None else (lambda: False)
        self._run_export = run_export
        self._holder_offset = float(holder_offset)
        self._connected_offset = float(connected_offset)
        self._new_node_input_side = new_node_input_side
        self._new_node_output_side = new_node_output_side
        self._layout_col_gap = float(layout_col_gap)
        self._layout_row_gap = float(layout_row_gap)
        self.current_params: ParameterSetModel | None = None
        self.on_current_params: Callable[[ParameterSetModel | None], None] | None = None
        #: The note text last rendered for the single selected node (or
        #: ``None`` while nothing is selected or none applies) --
        #: :meth:`on_pass_completed` / :meth:`_refresh_relevance_if_
        #: selected` compare against this before re-rendering, so a
        #: pass or a topology change that leaves the note unchanged
        #: never rebuilds the form (scroll position, focus, an
        #: in-progress drag on a spin box or slider all survive).
        self._last_note: str | None = None
        self.camera_seed: Callable[[], Mapping[str, object]] | None = None
        self.history: HistoryController | None = None
        #: The coalescing key of an in-progress interactive canvas drag
        #: (:meth:`begin_drag`); ``None`` outside one.
        self._drag_key: Any = None
        #: Whether :meth:`record_drag_move` has fired since the current
        #: drag began -- :meth:`end_drag` discards a drag's snapshot
        #: when this stays False (a press that never became a drag).
        self._drag_moved = False
        #: The coalescing key of an in-progress connector route drag
        #: (:meth:`begin_route_drag`) and whether it changed anything.
        self._route_key: Any = None
        self._route_moved = False
        self._route_start: Any = None
        #: The coalescing key of an in-progress selection-level batch
        #: (:meth:`_begin_batch`) -- when set, every :meth:`_record` /
        #: :meth:`_mutate` call (including one made by a per-item method
        #: a batch method calls, e.g. ``confirm_delete``) joins this key
        #: instead of its own, so the whole selection undoes/redoes as
        #: one entry; ``None`` outside a batch.
        self._batch_key: Any = None

    # -- history recording ---------------------------------------------------

    def _record(self, label: str, *, key: Any = None) -> None:
        """Push a pre-mutation snapshot, when :attr:`history` is
        attached; a no-op otherwise (headless/history-less
        construction).  While a selection-level batch is open
        (:attr:`_batch_key`), it wins over ``key`` -- see
        :meth:`_begin_batch`."""
        if self.history is not None:
            effective_key = self._batch_key if self._batch_key is not None else key
            self.history.record(label, key=effective_key)

    def _mutate(
        self,
        label: str,
        func: Callable[[], _T],
        *,
        key: Any = None,
        node_id: int | None = None,
        context: str = "",
    ) -> tuple[bool, _T | None]:
        """:meth:`~_pva.controllers.abc.Controller.guard` wrapped with a
        pre-mutation :meth:`_record` call, discarded again
        (:meth:`~_pva.controllers.history.HistoryController.
        discard_last`) when the guard reports a failure -- so a
        rejected edit (an unknown id, a validation error) never leaves
        a spurious "Undo <label>" entry that would restore an
        unchanged graph.  While a selection-level batch is open, a
        per-item failure is *not* discarded here -- one failing item
        must not erase the batch's shared entry covering every other
        item that already succeeded; the batch method itself decides
        whether the whole entry was a no-op (:meth:`_end_batch`'s
        caller)."""
        self._record(label, key=key)
        ok, result = self.guard(func, node_id=node_id, context=context)
        if not ok and self.history is not None and self._batch_key is None:
            self.history.discard_last()
        return ok, result

    def _begin_batch(self, key: Any) -> None:
        """Open a selection-level recording batch: every :meth:`_record`
        / :meth:`_mutate` call made until :meth:`_end_batch` -- whether
        made directly or by a per-item method the batch method calls
        (``confirm_delete``, ``duplicate_deep``) -- joins ``key``, so
        the whole selection undoes/redoes as one entry."""
        self._batch_key = key

    def _end_batch(self) -> None:
        """Close the open batch (a no-op if none is)."""
        if self.history is not None:
            self.history.end_coalesce()
        self._batch_key = None

    def begin_drag(self, ids: Iterable[int]) -> None:
        """Arm move-coalescing for an interactive canvas drag (a
        ``NodeItem`` / ``NoteItem`` / ``GroupBoxItem`` band /
        ``GroupCardItem`` ``mousePressEvent``, relayed by the scene's
        ``dragStarted``) -- a no-op without :attr:`history`.

        Captures the pre-drag snapshot **immediately**, before any
        position write (the press fires strictly before the first
        ``mouseMoveEvent``): the drag's own eventual "first move"
        (:meth:`record_drag_move`) only flags that something actually
        moved, so :meth:`end_drag` can discard a snapshot a plain click
        (no drag) left behind.
        """
        if self.history is None:
            return
        self._drag_key = ("move", frozenset(ids))
        self._drag_moved = False
        self.history.record("Move", key=self._drag_key)

    def record_drag_move(self) -> None:
        """The drag's first reported move (the scene's ``dragMoved``):
        just marks that this press turned into a real drag -- the
        snapshot was already captured in :meth:`begin_drag`."""
        if self._drag_key is not None:
            self._drag_moved = True

    def end_drag(self) -> None:
        """The drag's release (the scene's ``dragEnded``): discard
        :meth:`begin_drag`'s snapshot if the press never moved
        anything, then close the coalesce."""
        if self.history is not None and self._drag_key is not None:
            if not self._drag_moved:
                self.history.discard_last()
            self.history.end_coalesce()
        self._drag_key = None
        self._drag_moved = False

    # -- lifecycle ---------------------------------------------------------

    def _attach(self) -> None:
        self.graph_model.selectionChanged.connect(self._on_selection)
        self.graph_model.nodeDirtied.connect(self._on_node_dirtied)
        self.graph_model.edgeAdded.connect(self._on_edge_added)
        self.graph_model.edgeRemoved.connect(self._on_edge_removed)
        self.graph_model.nodeRemoved.connect(self._on_node_removed)

    def _teardown(self) -> None:
        self.graph_model.selectionChanged.disconnect(self._on_selection)
        self.graph_model.nodeDirtied.disconnect(self._on_node_dirtied)
        self.graph_model.edgeAdded.disconnect(self._on_edge_added)
        self.graph_model.edgeRemoved.disconnect(self._on_edge_removed)
        self.graph_model.nodeRemoved.disconnect(self._on_node_removed)
        self._set_current_params(None)

    def _on_node_dirtied(self, node_id: int) -> None:
        """Pick-holder exclusivity (SCHEMA § Plotter): a holder newly
        armed (``active`` flipped True) deactivates every other-kind
        active pick holder sharing one of its Plotters **and chord**
        (``conflicting_holders`` is chord-aware -- holders on
        different chords never conflict).  Runs on **every** report for
        a holder, whether an arming edit (``active`` *or* ``chord``,
        both family-wide ``dirties_on_edit = False``) or a real firing
        -- not gated on the holder's own dirty flag: a holder with
        nothing downstream is never a demand root, so once it fires it
        stays dirty forever, and gating on ``not node.dirty`` would
        then silently stop enforcing exclusivity on every later edit of
        that holder.  A ``chord`` edit of an already-active holder is a
        report too, so moving it onto an occupied chord re-checks and
        deactivates the other kind there immediately.  Re-checking on a
        firing is a harmless no-op in the ordinary case (the fired
        holder's own ``active``/``chord`` did not just change).  A
        no-op for a non-holder, Track Camera (never exclusive, no
        chord), or an ``active`` edit that turned a holder *off*."""
        graph = self.graph_model.base
        if node_id not in graph:
            return
        node = graph.node(node_id)
        if not isinstance(node, EventHolderNode):
            return
        if node.pick_kind is None or not bool(node.params["active"].value):
            return
        for other_id in conflicting_holders(graph, node_id):
            self.guard(
                lambda oid=other_id: graph.node(oid).params.set("active", False),
                node_id=other_id,
                context="pick exclusivity",
            )

    def _on_edge_added(self, edge: DataEdge) -> None:
        """SCHEMA § Plot relevance: a fresh edge into the selected
        node's port may change which declared rows apply (``Node.
        on_input_kinds`` already ran, inside ``Graph.connect`` --
        this refreshes the pane); a wire into a hidden quiet port also
        makes its dot appear."""
        self._refresh_ports(edge.dst)
        self._refresh_relevance_if_selected(edge.dst)

    def _on_edge_removed(self, edge: DataEdge) -> None:
        """The disconnect counterpart of :meth:`_on_edge_added`."""
        self._refresh_ports(edge.dst)
        self._refresh_relevance_if_selected(edge.dst)

    def _refresh_ports(self, node_id: int) -> None:
        """Re-derive ``node_id``'s drawn input ports (a quiet port
        shows while wired); a no-op for a node no longer modeled."""
        try:
            model = self.graph_model.node_model(node_id)
        except KeyError:
            return
        model.refresh_ports()

    def _on_node_removed(self, node_id: int) -> None:
        """A removed node may have been a producer into the selected
        node's port (``Node.on_input_kinds`` already ran per former
        consumer edge, inside ``Graph.remove_node``) -- refresh
        whichever node is currently (singly) selected, if any."""
        selection = self.graph_model.selection
        if len(selection) == 1:
            self._refresh_relevance_if_selected(selection[0])

    def on_pass_completed(self, result: PassResult, roots: tuple[int, ...]) -> None:
        """Prune stale component edges, then refresh the selected
        node's parameter pane, after a completed evaluation pass
        (SCHEMA § parameter ports, § "Node representation").

        Pruning (:meth:`_prune_stale_component_edges`) runs first: a
        node's fresh ``PassResult.summaries`` entry is the only place
        the components it currently offers are known, and this is the
        moment the card's dots are refreshed to match -- an edge left
        addressed to a component that just disappeared (an unchecked
        directory quantity, a reader switched off ``directory``, an
        upstream rename) would otherwise
        sit on the canvas until its consumer fails at evaluate.

        The pane refresh that follows is unchanged: ``Parameter.
        set_wired`` never fires the change hook (it runs on the worker
        thread) -- this is the deliberate, separate GUI-thread step
        that shows a freshly wired row's value (or a conversion
        failure's error state) once the pass lands.  A no-op unless
        exactly one node is selected and it was actually touched this
        pass (evaluated or failed) -- an unrelated pass over other
        nodes leaves the pane alone.  A pass this frequent (one per
        edit, SCHEMA "Invalidation and evaluation") must not rebuild
        the whole form just because the selected node or one of its
        producers ran: the selection display is only recomputed and
        re-rendered (the same ``on_current_params`` path a fresh
        selection takes, over the unchanged model) when its note text
        actually changed, e.g. a "ranges still narrowing" note clearing
        the moment its domains stop being stale -- an already-evaluated
        node with no note re-evaluating on every keystroke never
        rebuilds, so scroll position, focus, and an in-progress drag on
        a spin box or slider all survive.  Wired to ``PassDispatch.
        on_pass_completed`` at ``build_core`` (app.py).
        """
        self._prune_stale_component_edges(result)
        if self.current_params is None:
            return
        selection = self.graph_model.selection
        if len(selection) != 1:
            return
        node_id = selection[0]
        if node_id in result.evaluated or node_id in result.failed:
            self.current_params.refresh_wired()
        graph: Graph = self.graph_model.base
        producer_evaluated = any(
            edge.src in result.evaluated for edge in graph.producers(node_id)
        )
        if node_id in result.evaluated or producer_evaluated:
            self._rerender_if_note_changed(node_id)

    def _prune_stale_component_edges(self, result: PassResult) -> list[DataEdge]:
        """Disconnect every component edge whose source no longer
        offers that component, per the pass's fresh summaries.

        A node's ``PassResult.summaries`` entry gives its just-
        evaluated offered set: ``None`` (a single-file reader after a
        source switch, a render leaf) means no components at all; a
        :class:`~_pva.base.summary.PayloadSummary` means exactly its
        named components; anything else (a stand-in annotation with no
        component information) leaves the node's wiring untouched.
        Losing a component drops every edge addressed to it -- the
        card's dot for that component is gone, so the edge that
        targeted it can no longer be anchored to anything but the node
        body.  The disconnect is not recorded in history: whatever
        edit made the component disappear was already snapshotted
        before it ran, so undoing that edit restores the value and the
        edges together, with nothing extra to unwind here.  Event
        edges and edges with no component are never touched, and a
        failed or skipped node is simply absent from ``summaries``, so
        a failure never strips wiring.
        """
        graph: Graph = self.graph_model.base
        removed: list[DataEdge] = []
        for nid, summary in result.summaries.items():
            if nid not in graph:
                continue
            if summary is None:
                offered: set[str] = set()
            elif isinstance(summary, PayloadSummary):
                offered = {component.name for component in summary.components}
            else:
                continue
            for edge in list(graph.consumers(nid)):
                if edge.src_port is not None or edge.component is None:
                    continue
                if edge.component in offered:
                    continue
                if edge.dst not in graph:
                    continue
                dst_title = graph.node(edge.dst).title
                ok, _ = self.guard(
                    lambda edge=edge: self.graph_model.disconnect(
                        edge.dst, edge.port, edge.component, src=edge.src
                    ),
                    node_id=edge.dst,
                    context="stale component",
                )
                if not ok:
                    continue
                self._route_identity(edge.dst, edge.port)
                removed.append(edge)
                self.log(
                    "info",
                    f"component {edge.component!r} no longer offered; "
                    f"disconnected from {dst_title} ({edge.port})",
                    node_id=nid,
                )
        return removed

    def _refresh_relevance_if_selected(self, node_id: int) -> None:
        """Re-derive domains (if stale) and recompute the current
        parameter pane's visible-row set for ``node_id``, but only
        while it is the sole selected node.

        A successful domain refresh re-renders the whole selection
        display only when its note text actually changed (see
        :meth:`on_pass_completed`), clearing a "ranges still narrowing"
        note the moment it no longer applies without rebuilding the
        form for a refresh that left the note as it was.
        """
        selection = self.graph_model.selection
        if len(selection) != 1 or selection[0] != node_id:
            return
        graph: Graph = self.graph_model.base
        if node_id not in graph:
            return
        refreshed = False
        if graph.domains_stale(node_id):
            refreshed = graph.try_refresh_domains(node_id)
        if self.current_params is not None:
            self.current_params.refresh_structure()
            if refreshed:
                self._rerender_if_note_changed(node_id)

    def _rerender_if_note_changed(self, node_id: int) -> None:
        """Re-render the single-node selection display for ``node_id``
        (the ``on_current_params`` path, over the unchanged model) only
        when its note text differs from :attr:`_last_note` -- the
        no-op common case (an already-evaluated node with no note)
        never touches the pane."""
        note = self.describe_selection((node_id,)).note
        if note == self._last_note:
            return
        self._last_note = note
        if self.on_current_params is not None:
            self.on_current_params(self.current_params)

    # -- adding nodes ------------------------------------------------------

    def _resolve_type(self, type_name: str) -> type[Node]:
        """Look up ``type_name`` in ``NODE_REGISTRY``, refusing an
        unknown type or the Snapshot type (created only via Deep Copy).

        Raises
        ------
        ValidationError
            Unknown type name, or the Snapshot type.
        """
        if type_name not in NODE_REGISTRY:
            raise ValidationError(f"unknown node type {type_name!r}")
        cls = NODE_REGISTRY.get(type_name).cls
        if issubclass(cls, SnapshotNode):
            raise ValidationError(
                f"{type_name!r} holds a captured payload: snapshots are "
                "created by Deep Copy, never added directly"
            )
        return cls

    def _cascade_origin(self) -> tuple[float, float]:
        """The next add's default landing spot: one cascade step per
        call, wrapping per the injected geometry.

        A ``cascade_wrap`` of 0 (a degenerate stylesheet override)
        cannot ``ZeroDivisionError`` here -- the constructor clamps it
        to at least 1.
        """
        k = self._add_count % self._cascade_wrap
        self._add_count += 1
        offset = self._cascade_step * k
        return offset, offset

    def _new_node(self, cls: type[Node]) -> Node:
        """Construct one fresh, unpositioned node of ``cls`` -- the
        shared body of :meth:`add_node` and :meth:`add_connected`.

        ``cls()``, unit-seeds its params (:func:`seed_units`), seeds a
        freshly constructed `CameraNode` from :attr:`camera_seed` (when
        injected -- a seed failure, `PvaError` or `ValueError`, warns
        and leaves the node at its class defaults rather than raising),
        and applies the injected ``new_node_input_side``/
        ``new_node_output_side`` (falling back to the node's own
        constructor defaults, with a warning, if that pair is
        invalid).
        """
        node = cls()
        seed_units(node.params)
        if isinstance(node, CameraNode) and self.camera_seed is not None:
            try:
                seed = self.camera_seed()
                for name, value in seed.items():
                    node.params.set(name, value)
            except (PvaError, ValueError) as exc:
                warnings.warn(
                    f"camera_seed failed ({exc}); using node defaults",
                    stacklevel=2,
                )
        try:
            node.set_port_sides(self._new_node_input_side, self._new_node_output_side)
        except ValueError:
            warnings.warn(
                "invalid new_node_input_side/new_node_output_side "
                f"({self._new_node_input_side!r}/"
                f"{self._new_node_output_side!r}); using node defaults",
                stacklevel=2,
            )
        return node

    def add_node(
        self,
        type_name: str,
        position: tuple[float, float] | None = None,
    ) -> int | None:
        """Add a registered node type (the Nodes-menu press).

        The node is constructed via :meth:`_new_node` and added through
        the GraphModel; without an explicit ``position`` it lands on an
        offset cascade (each add one step down-right, wrapping).  The
        fresh node is selected, so its parameters appear in the pane
        immediately.  The Snapshot type is refused — snapshots hold a
        captured payload and come into existence only through Deep
        Copy.

        Returns
        -------
        int or None
            The new node's id, or ``None`` on a guarded failure
            (unknown type, Snapshot type).
        """

        def _add() -> int:
            cls = self._resolve_type(type_name)
            node = self._new_node(cls)
            node.position = (
                (float(position[0]), float(position[1]))
                if position is not None
                else self._cascade_origin()
            )
            node_id = self.graph_model.add_node(node)
            self.graph_model.select(node_id)
            return node_id

        ok, node_id = self._mutate("Add Node", _add, context="add node")
        return node_id if ok else None

    def add_connected(
        self,
        src: int,
        type_name: str,
        port: str,
        component: str | None = None,
    ) -> int | None:
        """Add-and-wire one node from an acceptor pick (the output/
        component dot's right-click menu, or the Connect Menu keyboard
        shortcut -- SCHEMA § "Canvas right-click menu"): construct
        ``type_name`` (:meth:`_new_node`), position it beside ``src``,
        wire ``src``'s output into its ``port``, apply ``component``
        exactly like a drag would (:meth:`_apply_component_selection`),
        route generator identity (:meth:`_route_identity`), and select
        it -- one undo entry, all-or-nothing.

        Refuses an unknown/Snapshot type (:meth:`_resolve_type`) and
        any :class:`~_pva.base.nodes.holders.EventHolderNode` subclass
        (added only through the Plotter's own holder menu, never an
        acceptor pick). A kind-mismatch/occupancy refusal at connect
        time (:meth:`~_pva.base.graph.Graph.check_connect`) rolls the
        just-added node back before re-raising, so :meth:`_mutate`'s
        guard sees a clean failure -- the graph and undo stack are left
        exactly as they were, not a dangling unwired node.

        The new node lands at ``(src's x + connected_offset, src's y +
        k * cascade_step)``, where ``k`` is ``src``'s current consumer
        count -- repeated picks off the same source fan out instead of
        overlapping (mirrors :meth:`add_event_holder`'s own cascade).

        Returns
        -------
        int or None
            The new node's id, or ``None`` on a guarded failure.
        """

        def _add() -> int:
            graph: Graph = self.graph_model.base
            if src not in graph:
                raise ValidationError(f"no node with id {src} in the graph")
            cls = self._resolve_type(type_name)
            if issubclass(cls, EventHolderNode):
                raise ValidationError(
                    f"{type_name!r} is a Plotter event holder; add it from "
                    "the Plotter's own holder menu"
                )
            sx, sy = graph.node(src).position
            k = len(graph.consumers(src))
            node = self._new_node(cls)
            node.position = (sx + self._connected_offset, sy + k * self._cascade_step)
            new_id = self.graph_model.add_node(node)
            try:
                graph.check_connect(src, new_id, port, component)
            except PvaError:
                self.graph_model.remove_node(new_id)
                raise
            self.graph_model.connect(src, new_id, port, component)
            if component is not None:
                self._apply_component_selection(new_id, port, component)
            self._route_identity(new_id, port)
            self.graph_model.select(new_id)
            return new_id

        ok, new_id = self._mutate(
            "Add Connected Node", _add, node_id=src, context="add connected node"
        )
        return new_id if ok else None

    def add_event_holder(self, plotter_id: int, type_name: str) -> int | None:
        """The Plotter right-click menu's "Add Pick Point/Pick Mesh/
        Track Camera" pick: add and auto-wire one event
        holder (SCHEMA § Plotter).

        Lands one ``holder_offset`` to the right of the Plotter's own
        position, stacked one ``cascade_step`` down per existing event
        edge out of the Plotter (so repeated picks fan out instead of
        overlapping); connects the Plotter's matching event
        (``cls.event_name``) to the new holder's ``event`` port,
        activates it immediately (SCHEMA: "pick holders set Active
        immediately"), and selects it.  All-or-nothing under one guard.

        Returns
        -------
        int or None
            The new holder's id, or ``None`` on a guarded failure
            (unknown ``plotter_id``, non-Plotter node, or an unknown/
            non-holder ``type_name``).
        """

        def _add() -> int:
            graph: Graph = self.graph_model.base
            if plotter_id not in graph:
                raise ValidationError(f"no node with id {plotter_id} in the graph")
            plotter = graph.node(plotter_id)
            if not isinstance(plotter, PlotterNode):
                raise ValidationError(
                    f"node {plotter_id} is a {type(plotter).__name__}, not a Plotter"
                )
            if type_name not in NODE_REGISTRY:
                raise ValidationError(f"unknown node type {type_name!r}")
            cls = NODE_REGISTRY.get(type_name).cls
            if not issubclass(cls, EventHolderNode):
                raise ValidationError(f"{type_name!r} is not a Plotter event holder")
            px, py = plotter.position
            k = sum(
                1 for edge in graph.consumers(plotter_id) if edge.src_port is not None
            )
            node = cls()
            node.position = (px + self._holder_offset, py + k * self._cascade_step)
            node_id = self.graph_model.add_node(node)
            self.graph_model.connect(
                plotter_id, node_id, "event", src_port=cls.event_name
            )
            node.params.set("active", True)
            self.graph_model.select(node_id)
            return node_id

        ok, node_id = self._mutate("Add Event Holder", _add, context="add event holder")
        return node_id if ok else None

    def add_camera_node(self, plotter_id: int) -> int | None:
        """The Camera tab's "-> Node" pick: add a Camera node seeded
        from the live camera (:meth:`_new_node`), wire it into
        ``plotter_id``'s ``scene`` port, make it the active view, and
        select it (SCHEMA § Camera tab, "Saved views").

        The node lands one ``holder_offset`` to the *left* of the
        Plotter (it is a producer into ``scene``, so its edge runs left
        to right like every other edge), stacked one ``cascade_step``
        down per Camera node already feeding that Plotter.  Every other
        active Camera node feeding the same Plotter is switched off, so
        the new one is the sole active view.  All-or-nothing under one
        undo entry.

        Returns
        -------
        int or None
            The new node's id, or ``None`` on a guarded failure
            (unknown id or a non-Plotter node).
        """

        def _add() -> int:
            graph: Graph = self.graph_model.base
            if plotter_id not in graph:
                raise ValidationError(f"no node with id {plotter_id} in the graph")
            plotter = graph.node(plotter_id)
            if not isinstance(plotter, PlotterNode):
                raise ValidationError(
                    f"node {plotter_id} is a {type(plotter).__name__}, not a Plotter"
                )
            existing = [
                graph.node(edge.src)
                for edge in graph.producers(plotter_id)
                if edge.port == "scene" and isinstance(graph.node(edge.src), CameraNode)
            ]
            px, py = plotter.position
            node = self._new_node(CameraNode)
            node.position = (
                px - self._holder_offset,
                py + len(existing) * self._cascade_step,
            )
            node_id = self.graph_model.add_node(node)
            try:
                graph.check_connect(node_id, plotter_id, "scene")
            except PvaError:
                self.graph_model.remove_node(node_id)
                raise
            self.graph_model.connect(node_id, plotter_id, "scene")
            for other in existing:
                if other.params["active"].value:
                    other.params.set("active", False)
            node.params.set("active", True)
            self.graph_model.select(node_id)
            return node_id

        ok, node_id = self._mutate("Add Camera Node", _add, context="add camera node")
        return node_id if ok else None

    def _add_batch(
        self,
        nodes: Sequence[Node],
        edges: Sequence[
            tuple[int, int, str] | tuple[int, int, str, str | None, str | None]
        ],
        anchor: tuple[float, float] | None,
        *,
        context: str,
    ) -> list[int]:
        """Add ``nodes`` (each already positioned relative to the
        batch's own origin) and wire ``edges`` (used by
        :meth:`add_template`).

        Parameters
        ----------
        nodes : sequence of Node
            Freshly constructed, unadded nodes; each ``node.position``
            is a relative offset from the batch anchor -- shifted to an
            absolute position here.
        edges : sequence of tuple
            3-tuples ``(src_index, dst_index, port)`` (an ordinary data
            edge, ``_route_identity`` applied) or 5-tuples
            ``(src_index, dst_index, port, component, src_port)`` (a
            component and/or event edge -- ``_route_identity`` is
            skipped for an event edge, matching :meth:`request_connect`
            for a manual drag-connect); indices are into ``nodes``.
        anchor : (float, float) or None
            The batch's absolute landing spot; without one, the usual
            add cascade supplies it (one step for the whole batch, not
            one per node).
        context : str
            The guard-log context for a mid-wiring base failure.

        Returns
        -------
        list of int
            The new ids, in ``nodes`` order.
        """
        base_x, base_y = anchor if anchor is not None else self._cascade_origin()
        ids: list[int] = []
        for node in nodes:
            dx, dy = node.position
            node.position = (base_x + dx, base_y + dy)
            ids.append(self.graph_model.add_node(node))

        for edge in edges:
            if len(edge) == 3:
                src_idx, dst_idx, port = edge
                component: str | None = None
                src_port: str | None = None
            else:
                src_idx, dst_idx, port, component, src_port = edge
            dst_id = ids[dst_idx]
            self.graph_model.connect(
                ids[src_idx], dst_id, port, component, src_port=src_port
            )
            if component is not None:
                self._apply_component_selection(dst_id, port, component)
            if src_port is None:
                self._route_identity(dst_id, port)
        return ids

    def add_template(
        self, tmpl: Template, anchor: tuple[float, float] | None = None
    ) -> int | None:
        """Drop a template (a Groups-menu Stock or user-template entry):
        instantiate it, add + wire the batch, rebuild its recorded
        group tree (``tmpl.groups``) over the new ids, and select
        every new node.

        The recorded groups are rebuilt deepest-first with
        ``children=``, exactly like the copy path
        (:meth:`duplicate_shallow_selection`).  If exactly one
        top-level recorded group's transitive members cover every
        template node, it becomes the drop's root -- renamed to the
        template's own name and forced expanded; otherwise a fresh root
        named after the template wraps the free node indices (those not
        covered by any recorded group) and every top-level recorded
        group as its children.  A template with no recorded groups
        (``tmpl.groups == ()``) reduces to the old single-group
        behavior: one expanded group named after the template, over
        every new node.

        Returns
        -------
        int or None
            The new root group's id, or ``None`` on a guarded failure
            (unknown member type; a mid-wiring base failure).
        """

        def _add() -> int:
            nodes, edges, groups = instantiate_template(tmpl)
            ids = self._add_batch(nodes, edges, anchor, context="template")
            n = len(groups)

            def children_of(gi: int) -> list[int]:
                return [ci for ci in range(n) if groups[ci].parent == gi]

            def depth_of(gi: int) -> int:
                depth = 0
                parent = groups[gi].parent
                while parent is not None:
                    depth += 1
                    parent = groups[parent].parent
                return depth

            def transitive_members(gi: int) -> set[int]:
                members = set(groups[gi].members)
                for ci in children_of(gi):
                    members |= transitive_members(ci)
                return members

            new: dict[int, int] = {}
            for gi in sorted(range(n), key=lambda i: -depth_of(i)):
                group = groups[gi]
                new[gi] = self.graph_model.add_group(
                    group.name,
                    [ids[m] for m in group.members],
                    collapsed=group.collapsed,
                    children=[new[c] for c in children_of(gi)],
                    input_side=group.input_side,
                    output_side=group.output_side,
                )

            for tn in tmpl.notes:
                kind, hi = tn.host
                host = ("node", ids[hi]) if kind == "node" else ("group", new[hi])
                self.graph_model.add_note(
                    tn.title, tn.body, host=host, collapsed=tn.collapsed
                )

            tops = [gi for gi in range(n) if groups[gi].parent is None]
            all_indices = set(range(len(tmpl.nodes)))
            if len(tops) == 1 and transitive_members(tops[0]) == all_indices:
                root = new[tops[0]]
                self.graph_model.group_model(root).name = tmpl.name
                self.graph_model.group_model(root).collapsed = False
            else:
                covered = {m for group in groups for m in group.members}
                free = sorted(all_indices - covered)
                root = self.graph_model.add_group(
                    tmpl.name,
                    [ids[i] for i in free],
                    collapsed=False,
                    children=[new[gi] for gi in tops],
                )
            self.graph_model.select_many(ids)
            return root

        ok, root = self._mutate(f"Add {tmpl.name}", _add, context="template")
        return root if ok else None

    def save_selection_as_template(self, name: str) -> Path | None:
        """Save the current selection as a reusable group under
        ``PVA_HOME/groups`` (the Groups menu's / canvas context
        menu's "Save Group…"; code names and the ``.pyvt`` format are
        unchanged from the former "template" wording).

        Refuses an empty (whitespace-only) ``name`` or an empty
        selection; logs the saved path on success.

        Returns
        -------
        pathlib.Path or None
            The file written, or ``None`` on a guarded failure.
        """

        def _save() -> Path:
            stripped = name.strip()
            if not stripped:
                raise ValidationError("a group needs a name")
            selection = self.graph_model.selection
            if not selection:
                raise ValidationError("select at least one node to save as a group")
            tmpl = template_from_graph(self.graph_model.base, selection, stripped)
            return save_template(tmpl, ensure_dir(groups_dir()))

        ok, path = self.guard(_save, context="save group")
        if ok and path is not None:
            self.log("info", f"group saved to {path}")
        return path if ok else None

    # -- connecting --------------------------------------------------------

    def validate_connect(
        self,
        src: int,
        dst: int,
        port: str,
        component: str | None = None,
        src_port: str | None = None,
    ) -> tuple[bool, str]:
        """Read-only Rule 1-3 verdict for the GhostEdge live tint.

        ``src_port`` is positional-or-keyword (not keyword-only): the
        scene's injected validator callback (:data:`~_pva.views.
        canvas.scene.Validator`) calls it positionally.

        Wraps base ``Graph.check_connect`` -- a pure
        validator that raises exactly when ``connect`` would and never
        mutates; the reason strings are therefore always identical to
        base's own ``TopologyError`` messages, by construction.

        Returns
        -------
        (bool, str)
            ``(True, "")`` for a legal drop, else ``(False, reason)``.
        """
        graph: Graph = self.graph_model.base
        try:
            resolved_src_port = resolve_event_edge(graph, src, dst, port, src_port)
            graph.check_connect(src, dst, port, component, src_port=resolved_src_port)
        except PvaError as exc:
            return False, str(exc)
        return True, ""

    def request_connect(
        self,
        src: int,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src_port: str | None = None,
    ) -> DataEdge | None:
        """The connectRequested (drop) handler: connect via the model.

        Base re-validates (Rules 1-3); a rejection lands in the terminal
        with its reason and returns ``None``.  ``src_port`` is first
        resolved (:func:`~_pva.base.arming.resolve_event_edge`): an
        explicit value (templates/sessions/``_add_batch``) passes
        through unchanged; a drag from a Plotter-like ``src``'s plain
        ``events`` dot (``src_port`` unset) resolves against the target
        holder's own event name, or is refused for anything else.  A
        successful connect on a generator's identity port additionally
        routes ``Graph.identity_dirty`` (engine rebuild + downstream
        materializer rerun); an event edge (resolved ``src_port`` set)
        never is one (SCHEMA, Plotter: events are sources, not
        identity-defining inputs) -- instead, a successful event-edge
        connect into an :class:`~_pva.base.nodes.holders.
        EventHolderNode` activates it immediately (SCHEMA: pick holders
        arm on connect, matching the retired "+" flow).
        """

        def _connect() -> DataEdge:
            graph: Graph = self.graph_model.base
            resolved_src_port = resolve_event_edge(graph, src, dst, port, src_port)
            edge = self.graph_model.connect(
                src, dst, port, component, src_port=resolved_src_port
            )
            if resolved_src_port is None:
                self._route_identity(dst, port)
            elif dst in graph and isinstance(graph.node(dst), EventHolderNode):
                graph.node(dst).params.set("active", True)
            return edge

        ok, edge = self._mutate("Connect", _connect, node_id=dst, context="connect")
        return edge if ok else None

    def request_disconnect(
        self,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src: int | None = None,
    ) -> DataEdge | None:
        """Disconnect via the model, with the same identity routing.

        ``src`` disambiguates which edge to drop when a ``multi`` port
        (the Plotter's ``scene``) holds more than one connection into
        the same ``(port, component)``.
        """

        def _disconnect() -> DataEdge:
            edge = self.graph_model.disconnect(dst, port, component, src=src)
            if edge.src_port is None:
                self._route_identity(dst, port)
            return edge

        ok, edge = self._mutate(
            "Disconnect", _disconnect, node_id=dst, context="disconnect"
        )
        return edge if ok else None

    # -- connector routes and cuts -------------------------------------------

    def set_edge_route(
        self, edge: DataEdge, points: Iterable[tuple[float, float]] | None
    ) -> bool:
        """Set (``None`` or no points clears) the angled route of
        ``edge`` as one "Reroute" entry, coalesced per edge."""
        ok, _ = self._mutate(
            "Reroute",
            lambda: self.graph_model.set_edge_route(edge, points),
            key=("route", edge),
            context="reroute",
        )
        return ok

    def reset_edge_route(self, edge: DataEdge) -> bool:
        """Drop ``edge``'s route, returning it to the automatic path."""
        return self.set_edge_route(edge, None)

    def begin_route_drag(self, edge: DataEdge) -> None:
        """Arm coalescing for an interactive segment drag (the scene's
        ``routeDragStarted``): the pre-drag snapshot is captured now,
        before the first live route write."""
        if self.history is None:
            return
        self._route_key = ("route", edge)
        self._route_moved = False
        self._route_start = (edge, self.graph_model.edge_route(edge))
        self.history.record("Reroute", key=self._route_key)

    def record_route_drag_move(self) -> None:
        """The drag's first reported move: marks that it changed
        something, so :meth:`end_route_drag` keeps the snapshot."""
        if self._route_key is not None:
            self._route_moved = True

    def end_route_drag(self) -> None:
        """The drag's release: discard the snapshot when nothing moved
        (or the route ended where it began), then close the coalesce."""
        if self.history is not None and self._route_key is not None:
            edge, start = self._route_start
            unchanged = not self._route_moved or (
                edge in self.graph_model.base.data_edges()
                and self.graph_model.edge_route(edge) == start
            )
            if unchanged:
                self.history.discard_last()
            self.history.end_coalesce()
        self._route_key = None
        self._route_moved = False
        self._route_start = None

    def cut_edges(self, keys: Iterable[tuple[Any, ...]]) -> int:
        """Disconnect every edge named by ``keys`` (``(src, dst, port,
        component, src_port)`` tuples) as one "Cut Connections" entry.

        Returns
        -------
        int
            How many edges were actually disconnected.
        """
        wanted = frozenset(tuple(key) for key in keys)
        if not wanted:
            return 0
        graph: Graph = self.graph_model.base
        edges = [
            edge
            for edge in graph.data_edges()
            if (edge.src, edge.dst, edge.port, edge.component, edge.src_port)
            in wanted
        ]
        if not edges:
            return 0
        key = ("cut", wanted)
        self._record("Cut Connections", key=key)
        self._begin_batch(key)
        try:
            cut = 0
            for edge in edges:
                if (
                    self.request_disconnect(
                        edge.dst, edge.port, edge.component, src=edge.src
                    )
                    is not None
                ):
                    cut += 1
            if not cut and self.history is not None:
                self.history.discard_last()
            return cut
        finally:
            self._end_batch()

    # -- catalog ports (SCHEMA § parameter ports) ----------------------------

    def set_port_exposed(self, node_id: int, port: str, exposed: bool) -> bool:
        """Add or remove catalog port ``port`` on ``node_id`` (the
        pane's ⊕/⊖ button).

        Adding is one plain mutation ("Add Port <port>"; "Show Port
        <port>" / "Hide Port <port>" for a quiet port). Removing
        disconnects every producer edge into ``port`` first
        (:meth:`request_disconnect`), batched under the *same* undo
        key as the removal itself (:meth:`_begin_batch`) -- exactly one
        Undo restores both the port and its edge.  Either path
        refreshes the currently selected node's parameter pane
        afterward (a group card may need to show/hide its rows, or
        flip its own ⊕/⊖).

        Returns
        -------
        bool
            True iff exposure actually changed; False on a guarded
            failure (unknown node/port) or a no-op (already in the
            requested state).
        """
        graph_base: Graph = self.graph_model.base
        quiet = node_id in graph_base and port in graph_base.node(node_id).quiet_ports()
        add_verb, remove_verb = ("Show", "Hide") if quiet else ("Add", "Remove")
        if exposed:

            def _expose() -> None:
                if not self.graph_model.set_port_exposed(node_id, port, True):
                    raise ValidationError(
                        f"port {port!r} is already exposed on node {node_id}"
                    )

            ok, _ = self._mutate(
                f"{add_verb} Port {port}", _expose, node_id=node_id, context="expose port"
            )
            self._refresh_relevance_if_selected(node_id)
            return ok

        graph: Graph = self.graph_model.base
        key = ("port", node_id, port)
        self._record(f"{remove_verb} Port {port}", key=key)
        self._begin_batch(key)
        try:
            disconnected = False
            if node_id in graph:
                for edge in list(graph.producers(node_id)):
                    if edge.port != port:
                        continue
                    if (
                        self.request_disconnect(
                            node_id, port, edge.component, src=edge.src
                        )
                        is not None
                    ):
                        disconnected = True

            def _unexpose() -> bool:
                return self.graph_model.set_port_exposed(node_id, port, False)

            ok, changed = self._mutate(
                f"{remove_verb} Port {port}", _unexpose, node_id=node_id, context="remove port"
            )
            if not (disconnected or (ok and changed)):
                if self.history is not None:
                    self.history.discard_last()
                ok = False
        finally:
            self._end_batch()
        self._refresh_relevance_if_selected(node_id)
        return ok

    def toggle_port_exposed(self, node_id: int, port: str) -> bool:
        """Flip catalog port ``port``'s exposure on ``node_id`` -- the
        parameter pane's ⊕/⊖ button target
        (``ParameterPane.portToggleRequested``).

        Returns
        -------
        bool
            True iff exposure actually changed; False on a guarded
            failure (unknown node/port).
        """
        graph: Graph = self.graph_model.base
        if node_id not in graph:
            return False
        node = graph.node(node_id)
        return self.set_port_exposed(node_id, port, not node.is_exposed(port))

    def identity_edit(self, generator_id: int) -> bool:
        """Route an identity-defining edit on a generator.

        Called for param-level engine-construction edits (and internally
        for identity-port rewires): calls base ``Graph.identity_dirty``
        directly — the GraphModel exposes no wrapper; its ``on_dirtied``
        relay still reports every walked node.

        Returns
        -------
        bool
            True on success, False on a guarded failure (not a
            generator, unknown id).
        """

        def _route() -> None:
            self.graph_model.base.identity_dirty(generator_id)

        ok, _ = self._mutate(
            "Identity Edit", _route, node_id=generator_id, context="identity edit"
        )
        return ok

    # -- deletion (Rule 6) -------------------------------------------------

    def delete_selection(self) -> list[int] | None:
        """Delete every selected node through the GraphModel (Rule 6:
        edges drop, former descendants dirty, ``dispose()`` runs per
        node).  Removal never cascades between selected nodes (each
        base ``remove_node`` call reports only its own node), so order
        is irrelevant.

        The whole selection is one history entry: :meth:`confirm_delete`'s own per-node record
        joins a shared batch key instead of recording separately, so
        one Undo restores every deleted node together.

        Returns
        -------
        list of int or None
            Every removed id (across the whole selection), or ``None``
            when nothing is selected.
        """
        selection = self.graph_model.selection
        if not selection:
            return None
        n = len(selection)
        key = ("delete", frozenset(selection))
        self._record(f"Delete {n} Node{'s' if n != 1 else ''}", key=key)
        self._begin_batch(key)
        try:
            removed: list[int] = []
            for node_id in selection:
                result = self.confirm_delete(node_id)
                if result is not None:
                    removed.extend(result)
            if not removed and self.history is not None:
                self.history.discard_last()
            return removed
        finally:
            self._end_batch()

    def confirm_delete(self, node_id: int) -> list[int] | None:
        """Remove ``node_id`` through the GraphModel.

        The main Plotter (SCHEMA, Plotter: the one fixed in the app's
        upper splitter) is refused with a terminal note -- every other
        Plotter, and every other node, deletes normally.
        """
        graph = self.graph_model.base
        if node_id in graph and node_id == graph.main_plotter_id:
            self.log(
                "error",
                "the main Plotter cannot be deleted",
                node_id=node_id,
                title=graph.node(node_id).title,
            )
            return None
        ok, removed = self._mutate(
            "Delete",
            lambda: self.graph_model.remove_node(node_id),
            node_id=node_id,
            context="delete",
        )
        return removed if ok else None

    def set_main_plotter(self, node_id: int) -> bool:
        """Make ``node_id`` the main Plotter -- the Actions-menu route
        to the frame-switch machinery, ``PlotViewport.set_frame``,
        otherwise reachable only by hand-editing a session's
        ``plotter:`` key or letting
        :meth:`~_pva.controllers.session.SessionController.
        ensure_main_plotter` create a fresh XYZ one.

        Guarded into the terminal log rather than raising: an unknown
        ``node_id``, a non-``PlotterNode``, or the id already being the
        current main are all refused (:meth:`confirm_delete`'s own
        main-Plotter check reads ``graph.main_plotter_id`` fresh on
        every call, so once this succeeds the *old* main is
        automatically deletable again -- no separate bookkeeping
        needed there).  Exactly one undo entry ("Set Main Plotter") via
        :meth:`_mutate`; the actual mutation --
        :meth:`~_pva.models.graph.GraphModel.set_main_plotter_id` --
        emits ``mainPlotterChanged``, which the window handles (dock
        sync, a frame-aware settings re-apply, the Camera tab rebind).

        Returns
        -------
        bool
            True on success, False on a guarded rejection.
        """
        graph = self.graph_model.base

        def _set() -> None:
            if node_id not in graph:
                raise ValidationError(f"no node with id {node_id} in the graph")
            node = graph.node(node_id)
            if not isinstance(node, PlotterNode):
                raise ValidationError(
                    f"node {node_id} is a {type(node).__name__}, not a Plotter"
                )
            if node_id == graph.main_plotter_id:
                raise ValidationError(f"node {node_id} is already the main Plotter")
            self.graph_model.set_main_plotter_id(node_id)

        ok, _ = self._mutate(
            "Set Main Plotter", _set, node_id=node_id, context="set main plotter"
        )
        return ok

    # -- notes (SCHEMA, "Notes") ---------------------------------------------

    def add_note(self, host: NoteHost | None, x: float, y: float) -> int | None:
        """Add a note -- free (``host`` is ``None``, ``(x, y)``
        absolute) or hosted on a node/group (``host`` given; ``(x,
        y)`` ignored -- a hosted note's placement is entirely derived
        from its host) -- the node/group context menus' and the icon's
        own "Add Note" entries.

        Positional order matches the scene's ``noteAddRequested``
        signal.

        Returns
        -------
        int or None
            The new note's id, or ``None`` on a guarded failure (an
            unknown host, or a host that already carries a note).
        """

        def _add() -> int:
            if host is None:
                return self.graph_model.add_note("Note", "", (float(x), float(y)))
            return self.graph_model.add_note("Note", "", host=host)

        ok, note_id = self._mutate("Add Note", _add, context="add note")
        return note_id if ok else None

    def delete_notes(self, note_ids: Iterable[int]) -> list[int]:
        """Delete every id in ``note_ids`` still present.

        An id already gone (e.g. cascaded away with its node in the
        same batch delete) is skipped without logging -- the canvas's
        Delete-key handler always calls this ahead of
        :meth:`delete_selection`, so a note hosted on a
        simultaneously-selected node is routinely stale here.
        """
        graph: Graph = self.graph_model.base
        present = [note_id for note_id in note_ids if graph.has_note(note_id)]
        if not present:
            return []
        self._record("Delete Note")
        removed: list[int] = []
        for note_id in present:
            self.graph_model.remove_note(note_id)
            removed.append(note_id)
        return removed

    def _clone_notes(
        self, node_map: dict[int, int], group_map: Mapping[int, int] = {}
    ) -> None:
        """Clone the note (if any) hosted on each old id in
        ``node_map`` (nodes) / ``group_map`` (groups) onto its new id,
        same title/body/collapsed (SCHEMA, "Notes": lifecycle -- copy /
        Group Copy / Snapshot clone a hosted note; free notes are never
        copied by a node action)."""
        graph: Graph = self.graph_model.base
        for kind, mapping in (("node", node_map), ("group", group_map)):
            for old_id, new_id in mapping.items():
                note = graph.note_of((kind, old_id))
                if note is not None:
                    self.graph_model.add_note(
                        note.title,
                        note.body,
                        host=(kind, new_id),
                        collapsed=note.collapsed,
                    )

    # -- copying (SCHEMA, "Copying") ---------------------------------------

    def _clone_shallow_node(self, node_id: int) -> Node:
        """Construct (but don't add) the shallow-copy clone for
        ``node_id``: same class, same parameter values, offset
        position, same exposed catalog ports (SCHEMA § parameter
        ports -- required before :meth:`_wire_clone_inputs`,
        which would otherwise fail connecting into a port the clone
        never exposed); a Snapshot clones by sharing its payload."""
        graph: Graph = self.graph_model.base
        node = graph.node(node_id)
        if isinstance(node, SnapshotNode):
            clone: Node = SnapshotNode(node.payload, title=f"{node.title} copy")
        else:
            clone = type(node)()
            clone.title = f"{node.title} copy"
            clone.params.copy_values_from(node.params)
            clone.cache_policy = node.cache_policy
        for port in node.exposed_ports:
            clone.expose_port(port)
        step = self._cascade_step
        clone.position = (node.position[0] + step, node.position[1] + step)
        return clone

    def duplicate_shallow(self, node_id: int) -> int | None:
        """Shallow copy: a fresh node of the same class, same parameter
        values, wired to the same upstream sources — a new id on the
        same part of the pipeline.

        Downstream consumers are **not** copied (the copy fans out
        fresh); a Snapshot shallow-copies by sharing its payload.

        Returns
        -------
        int or None
            The copy's id, or ``None`` on a guarded failure.
        """

        def _dup() -> int:
            clone = self._clone_shallow_node(node_id)
            new_id = self.graph_model.add_node(clone)
            self._wire_clone_inputs(node_id, new_id, {})
            self._clone_notes({node_id: new_id})
            return new_id

        ok, new_id = self._mutate(
            "Copy", _dup, node_id=node_id, context="shallow copy"
        )
        return new_id if ok else None

    def _wire_clone_inputs(
        self, node_id: int, new_id: int, mapping: dict[int, int]
    ) -> None:
        """Re-create ``node_id``'s incoming edges onto its clone
        ``new_id``, remapping any source that was itself cloned
        (``mapping``; empty for a lone copy), carrying each edge's own
        ``src_port`` (an event edge's source is an event holder's
        Plotter, never itself cloned into ``mapping`` -- carrying
        ``src_port`` keeps the clone reading the same event instead of
        failing against a plain data source), and routing identity per
        ordinary (non-event) edge."""
        graph: Graph = self.graph_model.base
        for edge in graph.producers(node_id):
            src = mapping.get(edge.src, edge.src)
            self.graph_model.connect(
                src, new_id, edge.port, edge.component, src_port=edge.src_port
            )
            if edge.component is not None:
                self._apply_component_selection(new_id, edge.port, edge.component)
            if edge.src_port is None:
                self._route_identity(new_id, edge.port)

    def duplicate_shallow_selection(self) -> list[int] | None:
        """Group Copy: a subgraph clone of the current selection.

        Every selected node gets a shallow copy (per-node semantics as
        :meth:`duplicate_shallow`); internal edges -- where *both*
        endpoints are selected -- remap to the copies, so the clone
        comes out interconnected exactly like the original subgraph.
        External inputs (producers outside the selection) re-wire to
        the same upstream sources.  A single-node selection reduces to
        :meth:`duplicate_shallow`'s behavior exactly.  Every *whole*
        group in the selection (:meth:`whole_groups`, any depth) is
        recreated over the clones, deepest first so each level's own
        already-recreated children nest correctly (``children=``),
        named ``"<name> copy"`` with the collapsed state preserved.
        The whole clone runs under one guard, matching
        :meth:`duplicate_shallow`'s own boundary (a mid-way failure
        stops the clone and logs once).

        Returns
        -------
        list of int or None
            The new ids, in selection order, or ``None`` when nothing
            is selected (or the clone failed and was logged).
        """
        selection = self.graph_model.selection
        if not selection:
            return None

        def _dup_all() -> list[int]:
            graph: Graph = self.graph_model.base
            mapping: dict[int, int] = {}
            for node_id in selection:
                clone = self._clone_shallow_node(node_id)
                mapping[node_id] = self.graph_model.add_node(clone)
            for node_id, new_id in mapping.items():
                self._wire_clone_inputs(node_id, new_id, mapping)
            group_copy: dict[int, int] = {}
            whole = self.whole_groups(selection)
            for group_id in sorted(whole, key=lambda gid: -graph.depth_of_group(gid)):
                group = graph.group(group_id)
                new_members = [mapping[m] for m in sorted(group.members)]
                new_children = [group_copy[c] for c in graph.children_of(group_id)]
                group_copy[group_id] = self.graph_model.add_group(
                    f"{group.name} copy",
                    new_members,
                    collapsed=group.collapsed,
                    children=new_children,
                    input_side=group.input_side,
                    output_side=group.output_side,
                )
            self._clone_notes(mapping, group_copy)
            return list(mapping.values())

        ok, ids = self._mutate("Group Copy", _dup_all, context="group shallow copy")
        return ids if ok else None

    def can_deep_copy(self, node_id: int) -> bool:
        """Static deep-copy eligibility (SCHEMA, "Copying").

        True iff ``node_id`` is a Snapshot, or its :meth:`output_kind`
        is a kind :class:`~_pva.base.nodes.snapshot.SnapshotNode`
        can hold -- ``primitive`` or ``dataset`` currency, matching
        ``_SNAPSHOT_TYPES``.  Engine handles (``generator`` currency)
        and output-less leaves (Plot/Camera/Exporter) are statically
        ineligible.

        Dirtiness is **not** part of this predicate -- a dirty eligible
        node still reports True here; :meth:`duplicate_deep` refuses it
        at run time with its own message.
        """
        graph: Graph = self.graph_model.base
        if node_id not in graph:
            return False
        node = graph.node(node_id)
        if isinstance(node, SnapshotNode):
            return True
        kind = node.output_kind()
        if kind is None:
            return False
        return kind.currency in ("primitive", "dataset")

    def duplicate_deep(self, node_id: int) -> int | None:
        """Deep copy: capture the node's computed payload into a new,
        disconnected Snapshot node — its own dataset from here on.

        The payload must exist: a clean cached node snapshots directly;
        a clean uncached node is re-pulled through the normal pass
        machinery **only while the scheduler is idle** -- the GUI
        thread must never race the worker's
        single-flight ``Graph.evaluate``, so this is refused with a
        terminal note while a pass is running (retry once it settles);
        a dirty node is refused with a pointer at **Evaluate** — deep
        copying never silently runs stale or expensive work.

        Returns
        -------
        int or None
            The Snapshot's id, or ``None`` on a guarded failure (dirty
            node, evaluation in progress, or a payload kind that is not
            data — e.g. a generator's engine handle).
        """

        def _dup() -> int:
            graph: Graph = self.graph_model.base
            node = graph.node(node_id)
            if isinstance(node, SnapshotNode):
                payload: object = node.payload
            elif node.dirty:
                raise ValidationError(
                    "deep copy needs a computed payload — evaluate the "
                    "node first (press Evaluate), then copy"
                )
            elif node.has_cache:
                payload = node.cached_payload
            else:
                if self._is_busy():
                    raise ValidationError("evaluation in progress — retry")
                result = graph.evaluate([node_id])
                if node_id not in result.root_payloads:
                    message = result.failed.get(
                        node_id, "the node did not produce a payload"
                    )
                    raise ValidationError(f"deep copy failed: {message}")
                payload = result.root_payloads[node_id]
            clone = SnapshotNode(payload, title=f"{node.title} snapshot")
            step = self._cascade_step
            clone.position = (
                node.position[0] + step,
                node.position[1] + 2.0 * step,
            )
            new_id = self.graph_model.add_node(clone)
            self._clone_notes({node_id: new_id})
            return new_id

        ok, snap_id = self._mutate(
            "Deep Copy", _dup, node_id=node_id, context="deep copy"
        )
        return snap_id if ok else None

    def duplicate_deep_selection(self) -> list[int] | None:
        """Group Deep Copy: snapshot every statically eligible selected
        node (:meth:`can_deep_copy`).

        A statically ineligible node is skipped with a terminal info
        note instead of failing the whole selection; a dirty (or
        currently-unpullable) eligible node is refused individually
        through :meth:`duplicate_deep`'s own guard (its message
        unchanged) without aborting the rest — one guard per node, so
        one failure never cancels the others.  Every *whole* group in
        the selection (:meth:`whole_groups`, any depth) is recreated,
        expanded, over its snapshots, deepest first
        (``children=``) -- named ``"<name> snapshot"`` -- but only for
        a level whose own direct members were *all* actually
        snapshotted **and** whose own child groups (if any) were all
        themselves recreated; a partial group (some content skipped or
        refused, anywhere in its subtree) gets no group, and neither
        does any of its ancestors.

        The whole selection is one history entry: :meth:`duplicate_deep`'s own per-node record
        joins a shared batch key instead of recording separately, so
        one Undo restores every snapshotted node (and any recreated
        group) together.

        Returns
        -------
        list of int or None
            The new Snapshot ids, in selection order (a skipped or
            refused node contributes nothing), or ``None`` when nothing
            is selected.
        """
        selection = self.graph_model.selection
        if not selection:
            return None
        graph: Graph = self.graph_model.base
        n = len(selection)
        key = ("deep_copy_selection", frozenset(selection))
        self._record(f"Deep Copy {n} Node{'s' if n != 1 else ''}", key=key)
        self._begin_batch(key)
        try:
            new_ids: list[int] = []
            mapping: dict[int, int] = {}
            for node_id in selection:
                if node_id not in graph:
                    continue
                if not self.can_deep_copy(node_id):
                    title = graph.node(node_id).title
                    self.log(
                        "info",
                        f"{title}: not snapshotable (payload is not data); skipped",
                        node_id=node_id,
                    )
                    continue
                snap_id = self.duplicate_deep(node_id)
                if snap_id is not None:
                    new_ids.append(snap_id)
                    mapping[node_id] = snap_id
            group_copy: dict[int, int] = {}
            whole = self.whole_groups(selection)
            for group_id in sorted(whole, key=lambda gid: -graph.depth_of_group(gid)):
                group = graph.group(group_id)
                children = graph.children_of(group_id)
                if not group.members <= mapping.keys():
                    continue
                if not all(child in group_copy for child in children):
                    continue
                new_members = [mapping[m] for m in sorted(group.members)]
                new_children = [group_copy[c] for c in children]
                group_copy[group_id] = self.graph_model.add_group(
                    f"{group.name} snapshot",
                    new_members,
                    collapsed=False,
                    children=new_children,
                )
            if not new_ids and self.history is not None:
                self.history.discard_last()
            return new_ids
        finally:
            self._end_batch()

    def duplicate_deep_selection_payloads(self) -> list[tuple[int, Any]]:
        """:meth:`duplicate_deep_selection`, paired with each new
        Snapshot's payload summary -- a fresh Snapshot is clean and
        cached (its payload IS the node), so the Actions menu can feed
        its nested payload box immediately instead of waiting for the
        next pass to touch it.  Only ids with a cached payload (every
        successful snapshot) are included."""
        graph = self.graph_model.base
        pairs: list[tuple[int, Any]] = []
        for node_id in self.duplicate_deep_selection() or []:
            if node_id in graph and graph.node(node_id).has_cache:
                pairs.append(
                    (node_id, payload_summary(graph.node(node_id).cached_payload))
                )
        return pairs

    # -- groups (SCHEMA, "Groups") -------------------------------------------

    def groups_touched(self, ids: Iterable[int]) -> set[int]:
        """The distinct group ids any of ``ids`` belongs to."""
        graph: Graph = self.graph_model.base
        touched: set[int] = set()
        for node_id in ids:
            if node_id in graph:
                group = graph.group_of(node_id)
                if group is not None:
                    touched.add(group.id)
        return touched

    def whole_groups(self, ids: Sequence[int]) -> set[int]:
        """Every group (at any depth) whose *transitive* member set
        (``Graph.all_members``) is entirely contained in ``ids``.

        Walks each selected node's own group and every ancestor of it
        (SCHEMA, "Groups": nesting) -- a selection spanning a whole
        nested subtree reports every level of it, not just the
        outermost, so a caller (copy, :meth:`_group_candidates`) can
        act on the whole tree rather than just its top.  Delegates to
        base :func:`~_pva.base.groups.whole_groups`.
        """
        return base_whole_groups(self.graph_model.base, ids)

    def _group_candidates(
        self, selection: Sequence[int]
    ) -> tuple[list[int], list[int], int | None]:
        """Sort ``selection`` into direct members and whole-group
        children for a prospective new group over it (SCHEMA, "Groups":
        the tree rule), and the one parent they all agree on.

        Per node: an *outermost whole* group in its ancestor chain
        (:meth:`whole_groups`) becomes a **child** (its own transitive
        members are excluded from the rest of this walk -- they are
        already accounted for inside it); an ungrouped node becomes a
        **member** voting for the top level (``None``); a grouped node
        with no whole group in its chain becomes a **member** voting
        for its own direct owner.

        Returns
        -------
        (members, children, parent)
            ``members``/``children`` in selection order (first
            occurrence); ``parent`` is the one value every vote agreed
            on (``None`` at the top level).

        Raises
        ------
        ValidationError
            The votes disagree -- the selection straddles more than
            one group's boundary ("partial group in selection --
            ungroup first").
        """
        graph: Graph = self.graph_model.base
        whole = self.whole_groups(selection)
        members: list[int] = []
        children: list[int] = []
        seen_children: set[int] = set()
        covered: set[int] = set()
        votes: set[int | None] = set()
        for node_id in selection:
            if node_id in covered:
                continue
            group = graph.group_of(node_id)
            if group is None:
                members.append(node_id)
                votes.add(None)
                continue
            chain = (group.id, *graph.ancestors_of_group(group.id))
            whole_in_chain = [gid for gid in chain if gid in whole]
            if whole_in_chain:
                outer = whole_in_chain[-1]  # outermost wins
                covered.update(graph.all_members(outer))
                if outer not in seen_children:
                    seen_children.add(outer)
                    children.append(outer)
                    votes.add(graph.parent_of(outer))
                continue
            members.append(node_id)
            votes.add(group.id)
        if len(votes) > 1:
            raise ValidationError("partial group in selection — ungroup first")
        parent = next(iter(votes)) if votes else None
        return members, children, parent

    def group_selection(self, name: str | None = None) -> int | None:
        """Group the current selection (Ctrl+G / the Groups menu).

        A selection may contain whole groups (they become children of
        the new one) or lie entirely inside one existing group (a
        child is created there); refused (terminal error) when nothing
        is selected or the selection straddles more than one group's
        boundary (:meth:`_group_candidates`).

        Returns
        -------
        int or None
            The new group's id, or ``None`` on a guarded failure.
        """

        def _group() -> int:
            selection = self.graph_model.selection
            if not selection:
                raise ValidationError("select at least one node to group")
            members, children, _parent = self._group_candidates(selection)
            group_id = self.graph_model.add_group(
                name or "Group", members, children=children
            )
            self.graph_model.select_many(selection)
            return group_id

        ok, group_id = self._mutate("Group", _group, context="group")
        return group_id if ok else None

    def ungroup_selection(self) -> list[int] | None:
        """Ungroup exactly one level (Ctrl+Shift+G / the Groups menu):
        each selected node's *direct* owner is touched
        (:meth:`groups_touched`), and only the **outermost** touched
        groups -- those with no touched ancestor -- are dissolved
        (SCHEMA, "Groups": Ungroup is one level, never a whole
        subtree). A touched group nested inside another touched one is
        left alone; its own dissolution (if wanted) is a separate
        Ungroup, and :meth:`~_pva.base.graph.Graph.remove_group`
        re-parents its children per the usual rule regardless.  E.g.
        selecting every node transitively inside a collapsed P (which
        contains child group C) touches both P and C, but only P
        dissolves -- C survives, now top-level; selecting one node
        directly inside C touches only C, which dissolves, its members
        moving up into P.  Members stay ordinary nodes, their full
        transitive member sets selected afterward.

        Returns
        -------
        list of int or None
            The dissolved (outermost touched) group ids, sorted, or
            ``None`` on a guarded failure (nothing selected is
            grouped).
        """

        def _ungroup() -> list[int]:
            graph: Graph = self.graph_model.base
            touched = self.groups_touched(self.graph_model.selection)
            if not touched:
                raise ValidationError("select a grouped node to ungroup")
            outermost = {
                gid
                for gid in touched
                if not any(
                    ancestor in touched for ancestor in graph.ancestors_of_group(gid)
                )
            }
            members: set[int] = set()
            for group_id in outermost:
                members.update(graph.all_members(group_id))
                self.graph_model.remove_group(group_id)
            self.graph_model.select_many(sorted(members))
            return sorted(outermost)

        ok, group_ids = self._mutate("Ungroup", _ungroup, context="ungroup")
        return group_ids if ok else None

    def set_group_collapsed(self, group_id: int, collapsed: bool) -> None:
        """Collapse/expand toggle — display-only (never dirties)."""
        self._record("Toggle Group Collapsed")
        self.graph_model.group_model(group_id).collapsed = bool(collapsed)

    def move_group(self, group_id: int, dx: float, dy: float) -> bool:
        """Shift every transitive member of ``group_id`` by ``(dx,
        dy)`` — display-only, never dirties (the Canvas tab's
        whole-group X/Y in group mode, ``CanvasTab._on_x_changed`` /
        ``_on_y_changed``).

        A zero delta is a silent no-op (``group_id`` is still
        validated).  Members are shifted in sorted-id order via each
        member's own ``NodeModel.set_position`` — a nested child
        group's members move right along with the outer group's own
        direct members (``Graph.all_members`` is transitive).

        Returns
        -------
        bool
            True on success, False on a guarded rejection (logged).

        Raises via :meth:`~_pva.controllers.abc.Controller.guard`
        --------------------------------------------------------------
        ValidationError
            Unknown ``group_id``.
        """

        def _move() -> None:
            graph: Graph = self.graph_model.base
            members = sorted(graph.all_members(group_id))
            if dx == 0.0 and dy == 0.0:
                return
            for member_id in members:
                model = self.graph_model.node_model(member_id)
                x, y = model.position
                model.set_position(x + dx, y + dy)

        ok, _ = self._mutate(
            "Move", _move, key=("move", group_id), context="move group"
        )
        return ok

    def move_selection(self, dx: float, dy: float) -> bool:
        """Shift every node in the current selection by ``(dx, dy)`` --
        display-only, never dirties (the canvas's Cmd+arrow nudge).  An
        empty selection or a zero delta is a silent no-op that records
        nothing.  Consecutive calls over the same selection coalesce
        into one "Move" entry (key ``("nudge", selection)``).

        A selected group is every transitive member selected, so a
        group, a nested group, and a collapsed card all follow without a
        group-specific branch.  Ids no longer in the graph are skipped.

        Returns
        -------
        bool
            True on success (including the no-op cases), False on a
            guarded rejection (logged).
        """
        selection = tuple(self.graph_model.selection)
        if not selection or (dx == 0.0 and dy == 0.0):
            return True

        def _move() -> None:
            graph: Graph = self.graph_model.base
            for node_id in selection:
                if node_id not in graph:
                    continue
                model = self.graph_model.node_model(node_id)
                x, y = model.position
                model.set_position(x + dx, y + dy)

        ok, _ = self._mutate(
            "Move", _move, key=("nudge", selection), context="move selection"
        )
        return ok

    def set_group_port_sides(
        self, group_id: int, input_side: str, output_side: str
    ) -> bool:
        """Set ``group_id``'s own boundary-port sides — display-only,
        never dirties (the Canvas tab's Inputs/Outputs combos in group
        mode).

        Returns
        -------
        bool
            True on success, False on a guarded rejection (logged).

        Raises via :meth:`~_pva.controllers.abc.Controller.guard`
        --------------------------------------------------------------
        ValidationError
            Unknown ``group_id``, or an illegal ``input_side`` /
            ``output_side`` (:func:`~_pva.base.groups.
            check_group_port_sides`).
        """

        def _set() -> None:
            self.graph_model.base.group(group_id)  # existence check
            try:
                self.graph_model.group_model(group_id).set_port_sides(
                    input_side, output_side
                )
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc

        ok, _ = self._mutate("Group Port Sides", _set, context="group port sides")
        return ok

    def set_node_port_sides(
        self,
        node_ids: Sequence[int],
        input_side: str | None,
        output_side: str | None,
        *,
        keep_overrides: bool = False,
    ) -> bool:
        """Set the role-default port sides of every node in
        ``node_ids`` (the Canvas tab's Ports combos) as one undo step;
        any per-port override is cleared unless ``keep_overrides``
        (the Port card moving the output).  A side of ``None`` keeps
        each node's current one.  Display-only, never dirties.

        Returns
        -------
        bool
            True on success, False on a guarded rejection (logged).

        Raises via :meth:`~_pva.controllers.abc.Controller.guard`
        --------------------------------------------------------------
        ValidationError
            An unknown node id, or an illegal side.
        """
        ids = tuple(node_ids)

        def _set() -> None:
            for node_id in ids:
                model = self.graph_model.node_model(node_id)
                overrides = model.port_sides if keep_overrides else {}
                try:
                    model.set_port_sides(
                        model.input_side if input_side is None else input_side,
                        model.output_side if output_side is None else output_side,
                    )
                    for name, side in overrides.items():
                        model.set_port_side(name, side)
                except ValueError as exc:
                    raise ValidationError(str(exc)) from exc

        ok, _ = self._mutate(
            "Port Sides", _set, key=("port_sides", ids), context="node port sides"
        )
        return ok

    def set_port_side(self, node_id: int, name: str, side: str) -> bool:
        """Place input ``name`` of ``node_id`` on ``side`` (the Canvas
        tab's Port card).  Display-only, never dirties.

        Returns
        -------
        bool
            True on success, False on a guarded rejection (logged).

        Raises via :meth:`~_pva.controllers.abc.Controller.guard`
        --------------------------------------------------------------
        ValidationError
            An unknown node id or port name, or an illegal side.
        """

        def _set() -> None:
            model = self.graph_model.node_model(node_id)
            try:
                model.set_port_side(name, side)
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc

        ok, _ = self._mutate(
            "Port Side",
            _set,
            key=("port_side", node_id, name),
            node_id=node_id,
            context="port side",
        )
        return ok

    def place_port(self, node_id: int, role: str, name: str, side: str) -> bool:
        """Place the selected port on ``side``: an input moves alone, an
        output moves the node's output side with its per-port overrides
        kept (the Port card and the port-side chords).  Display-only,
        never dirties.

        Returns
        -------
        bool
            True on success, False on a guarded rejection (logged).

        Raises via :meth:`~_pva.controllers.abc.Controller.guard`
        --------------------------------------------------------------
        ValidationError
            An unknown role, node id or port name, or an illegal side.
        """
        if role == "input":
            return self.set_port_side(node_id, name, side)
        if role == "output":
            return self.set_node_port_sides(
                [node_id], None, side, keep_overrides=True
            )

        def _reject() -> None:
            raise ValidationError(f"unknown port role {role!r}")

        ok, _ = self.guard(_reject, node_id=node_id, context="port side")
        return ok

    # -- layout (SCHEMA, "GUI surfaces" -- Canvas tab "Optimize Layout") -----

    def optimize_layout(
        self,
        ids: Sequence[int] | None,
        *,
        sizes: Callable[[int], tuple[float, float]],
        group_sizes: Callable[[int], tuple[float, float]],
        origin_provider: Callable[[int], tuple[float, float] | None],
    ) -> bool:
        """Rearrange a whole canvas, one group's own members, or a
        selection into a tidy layered layout — display-only, one undo
        entry ("Optimize Layout"; the Canvas tab Actions dropdown / the
        canvas menus / ``Ctrl+Shift+L``).

        Three modes, chosen from ``ids`` alone:

        - ``ids is None``: the whole canvas -- every top-level entity
          (an ungrouped node, or a top-level group as one unit) is
          arranged, and the whole layout's origin is the current
          min corner over all of them (module docstring, "Layout").
        - ``ids`` exactly matches one group's transitive member set
          (:meth:`_matching_group`, the same test
          :meth:`describe_selection` uses for its ``'group'`` display):
          that group's own **direct** members are arranged instead --
          child groups as units -- anchored at the current min corner
          over *those members'* own positions (the same rule the
          whole-canvas mode uses, not the group's own current frame
          corner: the frame is itself derived from its members and
          refits outward as they move, so anchoring on it would drift
          a little further from a fixed point on every consecutive
          run rather than settling).
        - Otherwise: ``ids`` are arranged as given, except that any
          subgroup **entirely** covered by ``ids`` (:meth:`whole_groups`,
          the outermost such subgroup per node) collapses to one rigid
          unit -- a partial group selection leaves its ungathered nodes
          as plain, individual units.

        A group unit is moved by shifting every one of its transitive
        members by the same delta (mirrors :meth:`move_group`); a node
        unit is moved directly (``NodeModel.set_position``).  Two or
        fewer units is a no-op (nothing to arrange) that records no
        history entry at all.

        Parameters
        ----------
        ids : sequence of int, optional
            ``None`` for the whole canvas, else the ids to arrange
            (``GraphModel.selection``, typically).
        sizes : callable
            ``sizes(node_id) -> (width, height)`` -- a node unit's
            current on-screen box size (the window: ``NodeItem.
            boundingRect()``, halo removed).
        group_sizes : callable
            ``group_sizes(group_id) -> (width, height)`` -- a group
            unit's current box size, collapsed card or expanded frame
            alike (the window: ``GroupCardItem``/``GroupBoxItem.
            boundingRect()``, halo removed).
        origin_provider : callable
            ``origin_provider(group_id) -> (x, y) | None`` -- a
            group's current visible-frame corner (the window:
            ``GraphScene.group_frame_origin``), or ``None`` while it
            draws no item (hidden inside a collapsed ancestor -- that
            unit is then left untouched, its delta unknowable).

        Returns
        -------
        bool
            True on success (including the two-or-fewer-units no-op),
            False on a guarded rejection (logged).
        """
        graph: Graph = self.graph_model.base
        anchor_group: Group | None = None
        if ids is None:
            units = self._layout_top_level_units(graph)
        else:
            anchor_group = self._matching_group(tuple(ids))
            units = (
                self._layout_group_units(graph, anchor_group.id)
                if anchor_group is not None
                else self._layout_selection_units(graph, ids)
            )
        if len(units) < 2:
            return True

        def _layout() -> None:
            for edge in graph.data_edges():
                if graph.edge_route(edge) is not None:
                    self.graph_model.set_edge_route(edge, None)
            owner = self._layout_owner_map(graph, units)
            edges = self._layout_unit_edges(graph, owner)

            def size_fn(entry: Entry) -> tuple[float, float]:
                kind, uid = entry
                return sizes(uid) if kind == "node" else group_sizes(uid)

            starts: dict[Entry, tuple[float, float]] = {}
            for unit in units:
                pos = self._layout_unit_position(unit, origin_provider)
                if pos is not None:
                    starts[unit] = pos

            if starts:
                origin = (
                    min(p[0] for p in starts.values()),
                    min(p[1] for p in starts.values()),
                )
            else:
                origin = (0.0, 0.0)

            positions = layered_layout(
                units,
                edges,
                size_fn,
                origin=origin,
                col_gap=self._layout_col_gap,
                row_gap=self._layout_row_gap,
            )
            for unit in units:
                kind, uid = unit
                target = positions.get(unit)
                if target is None:
                    continue
                if kind == "node":
                    self.graph_model.node_model(uid).set_position(*target)
                    continue
                start = starts.get(unit)
                if start is None:
                    continue
                dx, dy = target[0] - start[0], target[1] - start[1]
                if dx == 0.0 and dy == 0.0:
                    continue
                for member_id in sorted(graph.all_members(uid)):
                    model = self.graph_model.node_model(member_id)
                    mx, my = model.position
                    model.set_position(mx + dx, my + dy)

        ok, _ = self._mutate("Optimize Layout", _layout, context="optimize layout")
        return ok

    def _layout_top_level_units(self, graph: Graph) -> list[Entry]:
        """Every ungrouped node and every top-level group (``parent``
        is ``None``), as :data:`~_pva.views.canvas.stacking.Entry`
        units -- the whole-canvas mode of :meth:`optimize_layout`."""
        units = [
            group_entry(group.id) for group in graph.groups() if group.parent is None
        ]
        units += [
            node_entry(node.id) for node in graph.nodes() if graph.group_of(node.id) is None
        ]
        return sorted(units)

    def _layout_group_units(self, graph: Graph, group_id: int) -> list[Entry]:
        """``group_id``'s own **direct** members -- its own node
        members plus every direct child group as one unit each
        (:meth:`optimize_layout`'s group mode)."""
        group = graph.group(group_id)
        units = [node_entry(nid) for nid in group.members]
        units += [group_entry(cid) for cid in graph.children_of(group_id)]
        return sorted(units)

    def _layout_selection_units(
        self, graph: Graph, selection: Sequence[int]
    ) -> list[Entry]:
        """``selection``'s own units: every subgroup **entirely**
        covered by ``selection`` collapses to one rigid unit (the
        outermost such subgroup per node, mirroring
        :meth:`ungroup_selection`'s own ``outermost`` computation over
        :meth:`whole_groups`); every other selected node is its own
        unit (:meth:`optimize_layout`'s selection mode -- a partial
        group selection)."""
        sel = frozenset(nid for nid in selection if nid in graph)
        whole = self.whole_groups(sel)
        outermost = {
            gid
            for gid in whole
            if not any(ancestor in whole for ancestor in graph.ancestors_of_group(gid))
        }
        covered: set[int] = set()
        units: list[Entry] = [group_entry(gid) for gid in outermost]
        for gid in outermost:
            covered |= graph.all_members(gid)
        for node_id in sel:
            if node_id not in covered:
                units.append(node_entry(node_id))
        return sorted(set(units))

    def _layout_owner_map(
        self, graph: Graph, units: Sequence[Entry]
    ) -> dict[int, Entry]:
        """Node id -> the :data:`Entry` unit that stands in for it
        among ``units`` -- a group unit claims every one of its
        transitive members."""
        owner: dict[int, Entry] = {}
        for kind, uid in units:
            if kind == "node":
                owner[uid] = node_entry(uid)
            else:
                for member_id in graph.all_members(uid):
                    owner[member_id] = group_entry(uid)
        return owner

    def _layout_unit_edges(
        self, graph: Graph, owner: Mapping[int, Entry]
    ) -> list[tuple[Entry, Entry]]:
        """Every data edge (``src_port is None`` -- an event edge
        carries no acyclicity constraint and is excluded, module
        docstring) remapped onto ``owner``'s units, deduplicated, self-
        loops (both ends the same unit -- wholly inside one collapsed
        group) dropped."""
        edges: list[tuple[Entry, Entry]] = []
        seen: set[tuple[Entry, Entry]] = set()
        for edge in graph.data_edges():
            if edge.src_port is not None:
                continue
            src_unit = owner.get(edge.src)
            dst_unit = owner.get(edge.dst)
            if src_unit is None or dst_unit is None or src_unit == dst_unit:
                continue
            pair = (src_unit, dst_unit)
            if pair not in seen:
                seen.add(pair)
                edges.append(pair)
        return edges

    def _layout_unit_position(
        self,
        unit: Entry,
        origin_provider: Callable[[int], tuple[float, float] | None],
    ) -> tuple[float, float] | None:
        """``unit``'s current position: a node's own ``NodeModel.
        position``, or a group's current visible-frame corner
        (``origin_provider``, ``None`` while hidden)."""
        kind, uid = unit
        if kind == "node":
            return self.graph_model.node_model(uid).position
        return origin_provider(uid)

    def set_force_cache(self, node_id: int, on: bool) -> bool:
        """The card's cache-override radio — display/retention-only,
        never dirties (SCHEMA, "Caching policy").

        A node whose class pins its cache policy (Snapshot, Accumulator,
        event holders) rejects the edit into the terminal log via
        :meth:`guard` instead of raising.  Turning the override *off*
        additionally re-checks the ``auto`` triggers immediately, but
        only while no pass is running (:attr:`_is_busy`, the
        ``duplicate_deep`` precedent): a pass in flight skips the eager
        drop, so a clean cached node keeps its payload until it is next
        dirtied (a known, documented edge, SCHEMA "Caching policy").

        Returns
        -------
        bool
            True on success, False on a guarded rejection.
        """
        model = self.graph_model.node_model(node_id)
        ok, _ = self._mutate(
            "Cache Policy",
            lambda: setattr(model, "force_cache", bool(on)),
            node_id=node_id,
            context="cache policy",
        )
        if ok and not on and not self._is_busy():
            self.graph_model.base.recheck_cache(node_id)
            model.refresh_state()
        return ok

    def rename_group(self, group_id: int, name: str) -> None:
        """Rename a group (the parameter pane's group-summary editor)."""
        self._record("Rename Group")
        self.graph_model.group_model(group_id).name = name

    # -- component-drag coupling (moved from PvaCore) -----------------------

    def connect_with_component(
        self,
        src: int,
        dst: int,
        port: str,
        component: str | None = None,
        src_port: str | None = None,
    ) -> DataEdge | None:
        """The scene's ``connectRequested`` handler: connect, then close
        the component-drag coupling.

        Per SCHEMA "Node representation": a component drag landing on a
        downstream port *sets that port's component option* (Binary
        Functions — ``Port.component``; Extract-style nodes — their
        ``component`` CHOICE) or *adds to the MULTICHOICE target* (Unary
        Functions).  ``src_port`` names an event port (SCHEMA, Plotter)
        for a drag from an event dot; it never carries a component (an
        event edge addresses the whole payload).
        """
        edge = self.request_connect(src, dst, port, component, src_port=src_port)
        if edge is not None and component is not None:
            self._apply_component_selection(dst, port, component)
        return edge

    def _apply_component_selection(self, dst: int, port: str, component: str) -> None:
        graph = self.graph_model.base
        if dst not in graph:
            return
        node = graph.node(dst)
        params = node.params
        if "target" in params and params["target"].kind is ParamKind.MULTICHOICE:
            param = params["target"]
            self._widen_choices(param, component)
            current = set(param.value or ())
            if component not in current:
                self.guard(
                    lambda: params.set("target", current | {component}),
                    node_id=dst,
                    context="component target",
                )
            return
        if "component" in params and params["component"].kind is ParamKind.CHOICE:
            param = params["component"]
            self._widen_choices(param, component)
            self.guard(
                lambda: params.set("component", component),
                node_id=dst,
                context="component selection",
            )
            return
        port_obj = node.inputs.get(port)
        if port_obj is not None and port_obj.multi:
            # A multi port's per-edge selection lives on the edge
            # itself (DataEdge.component, synced onto
            # Port.components by the Graph) -- there is no single
            # Port.component to set here (the Plotter's ``scene``).
            return
        if port_obj is not None and hasattr(port_obj, "component"):
            port_obj.component = component

    @staticmethod
    def _widen_choices(param: Any, value: str) -> None:
        """Admit a payload-specific value (a stack value-array name) the
        static vocabulary does not list, quietly (routine bookkeeping,
        not a user edit) via base's ``narrow_choices`` -- the next
        interface refresh re-derives the domain from the actual
        payload."""
        choices = list(param.choices or ())
        if value not in choices:
            param.narrow_choices([*choices, value])

    # -- BUTTON routing (moved from PvaCore) --------------------------------

    def request_action(self, node_id: int, name: str) -> bool:
        """Run one node's BUTTON action.

        The Exporter's ``export`` routes to the injected
        :attr:`run_export` hook (the worker-bound pull); every other
        action dirties the node (and its descendants) through base
        directly, exactly like a parameter edit would (the GraphModel
        exposes no wrapper for this; its ``on_dirtied`` relay still
        reports every walked node, so the usual downstream pass-request
        path fires unchanged).

        Returns
        -------
        bool
            True on success, False on a guarded failure (unknown id,
            unknown action) or an unknown ``node_id``.
        """
        graph = self.graph_model.base
        if node_id not in graph:
            return False
        node = graph.node(node_id)
        if isinstance(node, ExporterNode) and name == "export":
            if self._run_export is not None:
                self._run_export(node_id)
            return True

        def _act() -> None:
            node.handle_action(name)
            graph.mark_dirty(node_id)

        ok, _ = self._mutate(
            f"Action: {name}", _act, node_id=node_id, context="action"
        )
        return ok

    # -- selection routing -------------------------------------------------

    def describe_selection(self, selection: tuple[int, ...]) -> SelectionDisplay:
        """The parameter pane's rendering decision for ``selection``
        (moved out of ``PvaMainWindow._on_current_params`` for the
        line budget -- pure data, no widget touched here).

        Mirrors the pane's own branching: a selection exactly matching a
        group's member set (collapsed, or more than one node) shows the
        group summary; more than one node otherwise shows the selection
        summary; zero (or a stale id) clears; exactly one describes
        that node's form -- including a 1-member *expanded* group,
        which is not distinct from an ordinary single selection here --
        with a Snapshot's captured-payload note, or (derived domains
        awaiting a first upstream evaluation) a note that ranges and
        choices are still narrowing.  The form itself always renders
        alongside whichever note applies, editors and all.
        """
        graph: Graph = self.graph_model.base
        if len(selection) > 1:
            group = self._matching_group(selection)
            any_deep = any(self.can_deep_copy(nid) for nid in selection)
            if group is not None:
                return SelectionDisplay(
                    "group",
                    count=len(selection),
                    title=group.name,
                    any_deep=any_deep,
                    group_id=group.id,
                    group_collapsed=group.collapsed,
                    any_grouped=True,
                )
            any_grouped = bool(self.groups_touched(selection))
            return SelectionDisplay(
                "multi",
                count=len(selection),
                any_deep=any_deep,
                any_grouped=any_grouped,
            )
        if not selection or selection[0] not in graph:
            return SelectionDisplay("empty")
        node_id = selection[0]
        # Exactly one node selected here by construction -- true iff
        # it is a PlotterNode that is not already the main one.
        main_plotter_candidate = (
            isinstance(graph.node(node_id), PlotterNode)
            and node_id != graph.main_plotter_id
        )
        group = self._matching_group(selection)
        if group is not None and group.collapsed:
            return SelectionDisplay(
                "group",
                count=1,
                title=group.name,
                any_deep=self.can_deep_copy(node_id),
                group_id=group.id,
                group_collapsed=True,
                any_grouped=True,
                main_plotter_candidate=main_plotter_candidate,
            )
        node = graph.node(node_id)
        note = None
        if isinstance(node, SnapshotNode):
            note = (
                "Snapshot — a captured payload "
                f"({type(node.payload).__name__}); disconnected and "
                "self-contained."
            )
        pending = (
            graph.domains_stale(node_id)
            and graph.last_timing(node_id) is None
            and bool(graph.producers(node_id))
        )
        if pending and note is None:
            note = "Ranges and choices narrow after upstream evaluates."
        return SelectionDisplay(
            "single",
            node_id=node_id,
            title=node.title,
            note=note,
            deep_copy_enabled=self.can_deep_copy(node_id),
            any_grouped=graph.group_of(node_id) is not None,
            main_plotter_candidate=main_plotter_candidate,
        )

    def _matching_group(self, selection: tuple[int, ...]) -> Group | None:
        """The **outermost** group whose transitive member set
        (``Graph.all_members``) exactly equals ``selection``, or None
        (an unknown or empty ``selection``, a partial-group selection,
        or no group at all).

        Walks ``selection[0]``'s own group and every ancestor of it,
        outward -- an exact match at a deeper level also matches every
        further-out ancestor whose own subtree is exactly that one
        group (SCHEMA, "Groups": a lone nested chain), so the last (and
        thus outermost) match found wins.
        """
        graph: Graph = self.graph_model.base
        if not selection or selection[0] not in graph:
            return None
        group = graph.group_of(selection[0])
        if group is None:
            return None
        target = frozenset(selection)
        chain = (group.id, *graph.ancestors_of_group(group.id))  # innermost first
        match: Group | None = None
        for gid in chain:
            if graph.all_members(gid) == target:
                match = graph.group(gid)
        return match

    def _on_selection(self, ids: tuple[int, ...]) -> None:
        """``GraphModel.selectionChanged`` handler: metrics + the
        parameter pane's current ParameterSetModel.

        The ParameterSetModel is built only for an exactly-one-node
        selection; zero or many clear it (the pane shows a selection
        summary with no form instead)."""
        if self.metrics_model is not None:
            self.metrics_model.set_selection(ids[0] if len(ids) == 1 else None)
        if len(ids) != 1 or ids[0] not in self.graph_model.base:
            self._last_note = None
            self._set_current_params(None)
            return
        graph: Graph = self.graph_model.base
        if graph.domains_stale(ids[0]):
            graph.try_refresh_domains(ids[0])
        node = graph.node(ids[0])
        if isinstance(node, EventHolderNode):
            # The pane is about to show this holder's own
            # ``target`` CHOICE -- make sure its domain reflects the
            # current ``scene`` wiring even if nothing routed through
            # ``ViewportController`` since the last topology change.
            refresh_pick_targets(graph, ids[0])
        model = ParameterSetModel(
            node.params,
            node.visible_params,
            node.port_groups,
            quiet_port_groups=node.quiet_port_groups,
        )
        if self.history is not None:
            history = self.history
            node_id = ids[0]
            model.on_before_edit = lambda name, nid=node_id: history.record(
                f"Set {name}", key=("param", nid, name)
            )
            model.on_edit_failed = history.discard_last
        model.subscribe()
        self._last_note = self.describe_selection((ids[0],)).note
        self._set_current_params(model)

    def _set_current_params(self, model: ParameterSetModel | None) -> None:
        if self.current_params is not None:
            self.current_params.teardown()
        self.current_params = model
        if self.on_current_params is not None:
            self.on_current_params(model)

    # -- internals ---------------------------------------------------------

    def _route_identity(self, dst: int, port: str) -> None:
        """Call ``identity_dirty`` when (dst, port) is an identity port."""
        graph: Graph = self.graph_model.base
        if dst not in graph:
            return
        node = graph.node(dst)
        if not isinstance(node, GeneratorNode):
            return
        port_obj = node.inputs.get(port)
        if port_obj is None:
            return
        if any(kind.currency == "generator" for kind in port_obj.accepted):
            graph.identity_dirty(dst)
