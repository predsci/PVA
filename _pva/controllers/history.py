"""HistoryController: app-wide Undo/Redo.

Snapshot before, cheapest restore after
----------------------------------------
No mutation of the graph goes undone by replaying an inverse edit;
instead, :meth:`HistoryController.record` captures a whole-graph
snapshot *before* the caller's mutation runs (a pure, plain-data
``session_document`` -- ``base/session.py`` -- plus each stateful
node's ``persistent_state()``, held by reference), and :meth:`undo` /
:meth:`redo` restore a popped snapshot by the cheapest means that
reproduces it exactly: :func:`diff_kind` classifies the edit between
the current document and the target one as ``"inplace"`` (only
cosmetic node/group/note fields, per-node parameter values, and/or a
node's own ``_state`` -- restored via :meth:`~_pva.base.nodes.abc.
Node.restore_state` for any node type that overrides it -- differ --
restored by writing straight through the existing model objects, so
the live :class:`~_pva.models.graph.GraphModel` and its scene never
change identity) or ``"structural"`` (an id, an edge, a group's tree, a
note's host, or a macro differs, or a ``_state`` diff lands on a node
type that does *not* override ``restore_state`` -- the whole graph is
rebuilt from the target document and swapped in exactly like a session
load, via :meth:`~_pva.controllers.session.SessionController.
replace_graph_for_history`).

Coalescing
----------
A drag, a spin-field editing session, or an auto-repeating macro/pick
would otherwise push one snapshot per intermediate value.
:meth:`begin_coalesce` / :meth:`end_coalesce` bracket such a run under
one ``key`` (``("move", frozenset(ids))`` for a canvas drag,
``("param", node_id, name)`` for a parameter edit): while a coalesce
key is open, the *first* :meth:`record` call captures the pre-run
snapshot and every further call under the *same* key is a no-op.
:meth:`record` also accepts ``key`` directly (the common case for
parameter edits and macros/picks, which have no separate "gesture
started" event to hang :meth:`begin_coalesce` on) -- calling it with a
key that differs from whatever is currently open first ends the open
coalesce, then opens and captures for the new one, so an edit to a
different parameter (or a different node) always starts its own entry
even if the previous coalesce was never explicitly closed.

Recording sites are one line each, threaded through as an optional
``history: HistoryController | None`` attribute (mirroring this
codebase's other optional-hook convention -- ``camera_seed``,
``run_export``, ...): :class:`~_pva.controllers.editing.
GraphEditingController`, :class:`~_pva.controllers.macros.
MacroController`, :class:`~_pva.controllers.uinput.UInputController`,
and :class:`~_pva.models.params.ParameterSetModel` (via its
``on_before_edit`` hook, injected by the editing controller per
selection).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

from PySide6.QtCore import QObject, Signal

from ..base.errors import PvaError
from ..base.nodes.abc import Node
from ..base.session import graph_from_document, restore_params, session_document
from ..base.settings import get_settings
from ..models.graph import GraphModel
from ..models.terminal import TerminalModel
from .abc import Controller
from .session import SessionController

__all__ = ["HistoryController", "Snapshot", "diff_kind"]


def _live_undo_depth() -> int:
    """The current ``editing.undo_depth`` Settings value -- read live,
    never cached: a Settings-window change trims the stack on the
    very next :meth:`HistoryController.record`."""
    return int(get_settings().get("editing.undo_depth"))

DiffKind = Literal["inplace", "structural"]


class Snapshot(NamedTuple):
    """One recorded undo/redo point.

    Attributes
    ----------
    doc : dict
        The plain-data session document (``base.session.
        session_document``'s shape), each stateful node's entry
        additionally carrying its ``persistent_state()`` under an
        in-memory ``"_state"`` key (``states=``).
    states : dict of int to object
        ``{node.id: node.persistent_state()}`` for every node whose
        state is non-``None`` -- the very same objects ``doc``'s
        ``"_state"`` entries hold (Snapshot payloads, Accumulator
        entries, holder last-payloads survive an undo/redo by
        reference, never copied).
    selection : tuple of int
        ``GraphModel.selection`` at capture time, re-applied on
        restore.
    label : str
        The action's display label ("Add Node", "Connect", ...) --
        shown on the Undo/Redo menu entries.
    """

    doc: dict[str, Any]
    states: dict[int, Any]
    selection: tuple[int, ...]
    label: str


#: Node entry keys a structural diff never compares: allowed to differ
#: freely without forcing a structural restore.  ``position`` / ``title``
#: / ``ports`` are restored in place verbatim; ``params`` is restored in
#: place per changed name (:func:`restore_params`); ``frames`` /
#: ``display_units`` are re-applied to every framed parameter; ``_state`` holds a
#: live object (a Snapshot payload, an Accumulator's entries, a
#: holder's last-fired payload, ...) restored in place too, via
#: :meth:`Node.restore_state` -- see :func:`_restore_inplace`'s second
#: pass -- for any node type that actually overrides it; a node type
#: that does not (``SnapshotNode`` has no in-place restore path, its
#: payload being fixed at construction) forces a structural restore
#: instead (:class:`_NeedsStructuralRestore`), exactly like a
#: passthrough parameter that would need blanking.
#:
#: ``exposed`` (SCHEMA § parameter ports) is deliberately
#: **not** listed here: adding or removing a catalog port reshapes
#: ``Node.inputs`` (and, on removal, disconnects an edge) exactly like
#: any other topology change, so a difference there must always force
#: a structural restore -- :func:`diff_kind`'s ``key in
#: _NODE_INPLACE_FIELDS`` check falls through to the "differs ->
#: structural" branch for any key not named here.
_NODE_INPLACE_FIELDS: frozenset[str] = frozenset(
    {
        "position",
        "title",
        "ports",
        "port_sides",
        "params",
        "frames",
        "display_units",
        "_state",
    }
)


def _note_host(entry: dict[str, Any]) -> tuple[str, int | None]:
    """``("node", id)`` / ``("group", id)`` / ``("position", None)`` --
    a free note's own position is an allowed in-place field (unlike its
    host), so only the *shape* is compared, never the coordinates."""
    for shape in ("node", "group"):
        if shape in entry:
            return shape, entry[shape]
    return "position", None


def _edge_identities(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """The document's edge entries with the cosmetic ``route`` key
    stripped, so a route-only difference is not a topology change."""
    return [
        {key: value for key, value in entry.items() if key != "route"}
        for entry in doc["edges"]
    ]


def diff_kind(old_doc: dict[str, Any], new_doc: dict[str, Any]) -> DiffKind:
    """Classify the edit between two session documents.

    ``"inplace"``: the node/group/note id sets and the edge list are
    identical, every group's members/parent are unchanged, every
    note's host is unchanged, every macro is unchanged, and the active
    Camera / main Plotter are unchanged -- the only differences (if
    any) are a node's position/title/ports/parameter values, a group's
    name/collapsed/port sides, or a note's title/body/position/
    collapsed.  ``"structural"`` otherwise (an id or edge added or
    removed, a group's or note's tree/host reshaped, or a macro
    added/removed/changed).
    """
    old_nodes = {entry["id"]: entry for entry in old_doc["nodes"]}
    new_nodes = {entry["id"]: entry for entry in new_doc["nodes"]}
    if old_nodes.keys() != new_nodes.keys():
        return "structural"
    if _edge_identities(old_doc) != _edge_identities(new_doc):
        return "structural"

    old_groups = {entry["id"]: entry for entry in old_doc["groups"]}
    new_groups = {entry["id"]: entry for entry in new_doc["groups"]}
    if old_groups.keys() != new_groups.keys():
        return "structural"
    for group_id, old_group in old_groups.items():
        new_group = new_groups[group_id]
        if (
            old_group["members"] != new_group["members"]
            or old_group["parent"] != new_group["parent"]
        ):
            return "structural"

    old_notes = {entry["id"]: entry for entry in old_doc["notes"]}
    new_notes = {entry["id"]: entry for entry in new_doc["notes"]}
    if old_notes.keys() != new_notes.keys():
        return "structural"
    for note_id, old_note in old_notes.items():
        if _note_host(old_note) != _note_host(new_notes[note_id]):
            return "structural"

    if old_doc["macros"] != new_doc["macros"]:
        return "structural"
    if old_doc.get("plotter") != new_doc.get("plotter"):
        return "structural"
    if old_doc.get("camera") != new_doc.get("camera"):
        return "structural"

    for node_id, old_node in old_nodes.items():
        new_node = new_nodes[node_id]
        for key in {*old_node, *new_node}:
            if key in _NODE_INPLACE_FIELDS:
                continue
            if old_node.get(key) != new_node.get(key):
                return "structural"
    return "inplace"


def _can_restore_state(node: Node) -> bool:
    """True iff ``node``'s type actually overrides
    :meth:`~_pva.base.nodes.abc.Node.restore_state` -- the Accumulator
    and every event holder do (their ``_state`` *is* their identity,
    mutable in place); ``SnapshotNode`` does not (its payload is fixed
    at construction, with no bare-``cls()`` + ``restore_state`` path --
    see its own ``from_state`` override), so a live change to its
    ``persistent_state()`` (never reachable in practice: the payload
    cannot change without the node itself being replaced, already a
    structural id change) must fall back to a structural restore
    instead of silently no-op'ing through the inherited default."""
    return type(node).restore_state is not Node.restore_state


class _NeedsStructuralRestore(Exception):
    """Internal signal: an in-place restore turned out to need a
    *passthrough* parameter blanked to match the target -- setting one
    to ``None`` would mark it user-changed (``ParameterSet``'s own
    contract, ``Parameter._notify``), which a mere restore must never
    do.  Raised only from :func:`_restore_inplace`'s dry-run pass
    (before anything is mutated), caught by
    :meth:`HistoryController._restore`, which falls back to a
    structural (whole-graph) restore instead."""


def _restore_inplace(graph_model: GraphModel, target: Snapshot) -> None:
    """Write ``target``'s cosmetic fields, changed parameter values, and
    changed node state straight through the model layer (no graph/scene
    replacement).

    Raises
    ------
    _NeedsStructuralRestore
        A passthrough parameter would need blanking to match
        ``target``, or a node whose ``_state`` differs has no in-place
        restore path (see :func:`_can_restore_state`) -- both raised
        from a dry-run pass that touches nothing, so the caller can
        safely fall back to a structural restore.
    """
    graph = graph_model.base

    # Dry run first (no mutation): compute every node's changed-params
    # dict and any changed ``_state``, and bail out before touching
    # anything if any of them would need a structural fallback instead
    # (a passthrough entry needing blanking, or a state change on a
    # node type with no in-place restore path).
    node_changes: dict[int, dict[str, Any]] = {}
    state_changes: dict[int, Any] = {}
    for entry in target.doc["nodes"]:
        node_id = entry["id"]
        if node_id not in graph:
            continue
        node = graph.node(node_id)
        saved_params = entry.get("params") or {}
        current = node.params.freeze()
        changed: dict[str, Any] = {
            name: value
            for name, value in saved_params.items()
            if current.get(name) != value
        }
        if current.keys() - saved_params.keys():
            declared_names = {p.name for p in node.params.declared}
            passthrough_names = {p.name for p in node.params.passthrough}
            for name in current.keys() - saved_params.keys():
                if name in declared_names:
                    # Blank in the target (omitted -- freeze() drops a
                    # declared param at its blank constructor default)
                    # but non-blank live: revert to blank.
                    changed[name] = None
                elif name in passthrough_names:
                    raise _NeedsStructuralRestore
        node_changes[node_id] = changed

        target_state = target.states.get(node_id)
        if target_state != node.persistent_state():
            if not _can_restore_state(node):
                raise _NeedsStructuralRestore
            state_changes[node_id] = target_state

    for entry in target.doc["nodes"]:
        node_id = entry["id"]
        if node_id not in graph:
            continue
        node = graph.node(node_id)
        model = graph_model.node_model(node_id)
        x, y = entry["position"]
        model.set_position(float(x), float(y))
        model.title = str(entry["title"])
        ports = entry.get("ports")
        if ports is not None and node.supports_port_sides:
            with contextlib.suppress(ValueError):
                model.set_port_sides(ports["inputs"], ports["outputs"])
            for name, side in (entry.get("port_sides") or {}).items():
                with contextlib.suppress(ValueError):
                    model.set_port_side(name, side)
        changed = node_changes.get(node_id)
        if changed:
            restore_params(node, changed, node_id)
        saved_frames = entry.get("frames") or {}
        saved_display_units = entry.get("display_units") or {}
        for param in node.params:
            if param.framed:
                # Display state: not part of the value diff, so every
                # framed row is re-applied from the entry.
                param.set_frame(saved_frames.get(param.name, "rtp"))
                param.set_display_units(saved_display_units.get(param.name))
        if node_id in state_changes:
            # No change-hook fires for a state mutation (unlike
            # `Parameter.set`'s `on_changed` -> `Graph._node_changed`),
            # so the downstream dirty walk needs an explicit trigger
            # here -- otherwise a Push/Pop/Clear undo would restore the
            # entries but leave every stale downstream result cached.
            # Dirty *first*: `Graph.mark_dirty` drops this node's own cache
            # too (`Node.mark_dirty`), and for the Snapshot/holder
            # pattern the cache slot *is* the state (`cached_payload`)
            # -- restoring after would be wiped out immediately if this
            # ran the other way around. `restore_state` itself leaves
            # the node CLEAN again when it stores a fresh cache
            # (holders) or DIRTY when it doesn't (Accumulator, correct
            # either way -- the next demand recomputes from `_entries`).
            graph.mark_dirty(node_id)
            node.restore_state(state_changes[node_id])

    for entry in target.doc["groups"]:
        group_id = entry["id"]
        if group_id not in graph:
            continue
        model = graph_model.group_model(group_id)
        model.name = entry["name"]
        model.collapsed = bool(entry["collapsed"])
        ports = entry.get("ports")
        if ports is not None:
            with contextlib.suppress(ValueError):
                model.set_port_sides(ports["inputs"], ports["outputs"])

    for entry in target.doc["notes"]:
        note_id = entry["id"]
        if not graph.has_note(note_id):
            continue
        model = graph_model.note_model(note_id)
        model.title = entry["title"]
        model.body = entry["body"]
        model.collapsed = bool(entry["collapsed"])
        if "position" in entry:
            x, y = entry["position"]
            model.set_position(float(x), float(y))

    _restore_routes(graph_model, target.doc)
    graph_model.select_many(target.selection)


def _restore_routes(graph_model: GraphModel, doc: dict[str, Any]) -> None:
    """Re-apply each edge's saved route by edge identity, clearing any
    route the target document does not carry."""
    graph = graph_model.base
    saved: dict[tuple[Any, ...], Any] = {}
    for entry in doc["edges"]:
        key = (
            entry["src"],
            entry["dst"],
            entry["port"],
            entry.get("component"),
            entry.get("src_port"),
        )
        saved[key] = entry.get("route")
    for edge in graph.data_edges():
        route = saved.get(
            (edge.src, edge.dst, edge.port, edge.component, edge.src_port)
        )
        wanted = (
            tuple((float(x), float(y)) for x, y in route) if route else None
        )
        if graph.edge_route(edge) != wanted:
            graph_model.set_edge_route(edge, wanted)


class _HistorySignals(QObject):
    """The one Qt signal :class:`HistoryController` exposes -- kept on
    a small internal ``QObject`` rather than making the (otherwise
    plain, Qt-free) controller itself one."""

    historyChanged = Signal()


class HistoryController(Controller):
    """App-wide Undo/Redo: two snapshot stacks over the live graph.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter :meth:`record` snapshots from;
        repointed by :meth:`~_pva.controllers.abc.Controller.
        rebind_graph` on every session load / structural restore (add
        this controller to :attr:`~_pva.controllers.session.
        SessionController.dependents`).
    session : SessionController
        The save/load orchestrator :meth:`undo` / :meth:`redo` call
        into for a structural restore
        (:meth:`~_pva.controllers.session.SessionController.
        replace_graph_for_history`).
    terminal_model : TerminalModel, optional
        Unused today (no undo/redo path raises a guarded
        :class:`~_pva.base.errors.PvaError`) but accepted for the usual
        :class:`~_pva.controllers.abc.Controller` construction shape.
    depth : callable, optional
        ``() -> int``, the live maximum entries kept per stack -- read
        again on every :meth:`record` (not a one-time constructor
        value, so a Settings-window change to ``editing.undo_depth``
        trims the stack on the very next record); default reads
        ``get_settings().get("editing.undo_depth")`` live.  The oldest
        entry drops once exceeded.

    Attributes
    ----------
    historyChanged : Signal
        Emitted after every stack change (record, discard, undo, redo,
        clear) -- the Edit menu's enablement/label hook.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        session: SessionController,
        terminal_model: TerminalModel | None = None,
        *,
        depth: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(graph_model, terminal_model)
        self._session = session
        self._depth = depth if depth is not None else _live_undo_depth
        self._undo: list[Snapshot] = []
        self._redo: list[Snapshot] = []
        self._coalesce_key: Any = None
        self._coalesce_recorded = False
        self._signals = _HistorySignals()

    @property
    def historyChanged(self) -> Signal:  # noqa: N802 -- Signal-name convention
        return self._signals.historyChanged

    # -- read-only state -----------------------------------------------------

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str | None:
        """The label of the action a call to :meth:`undo` would revert,
        or ``None`` when :attr:`can_undo` is False."""
        return self._undo[-1].label if self._undo else None

    @property
    def redo_label(self) -> str | None:
        """The label of the action a call to :meth:`redo` would
        reapply, or ``None`` when :attr:`can_redo` is False."""
        return self._redo[-1].label if self._redo else None

    # -- recording -------------------------------------------------------

    def begin_coalesce(self, key: Any) -> None:
        """Open a coalescing scope under ``key``.

        A no-op when ``key`` is already the open one; otherwise ends
        whatever coalesce is currently open (:meth:`end_coalesce`)
        first.  Captures nothing by itself -- the next :meth:`record`
        call does that, so a press with no following edit (a plain
        click that never becomes a drag) produces no entry.
        """
        if self._coalesce_key == key:
            return
        if self._coalesce_key is not None:
            self.end_coalesce()
        self._coalesce_key = key
        self._coalesce_recorded = False

    def end_coalesce(self) -> None:
        """Close whatever coalescing scope is open (a no-op if none
        is)."""
        self._coalesce_key = None
        self._coalesce_recorded = False

    def record(self, label: str, *, key: Any = None) -> None:
        """Push a pre-mutation snapshot -- call **before** the
        mutation runs.

        Without ``key``: an ordinary, one-shot entry (any coalesce
        left open by an unrelated gesture is closed first, so this
        never gets swallowed into it).  With ``key``: coalesced --
        equal to the currently open key, this call is a no-op (already
        captured for this run); different, it first ends the open
        coalesce (if any) and opens this one, capturing immediately.
        """
        if key is not None:
            self.begin_coalesce(key)
        elif self._coalesce_key is not None:
            self.end_coalesce()
        if self._coalesce_key is not None:
            if self._coalesce_recorded:
                return
            self._coalesce_recorded = True
        snapshot = self._try_capture(label)
        if snapshot is not None:
            self._push(snapshot)

    def discard_last(self) -> None:
        """Drop the most recently pushed entry.

        Used when the mutation a :meth:`record` call preceded turned
        out to fail (a guarded controller call returned ``ok=False``)
        or was a no-op -- keeps a failed edit from leaving a spurious
        "Undo <label>" entry that would restore an unchanged graph.
        Leaves any open coalesce's *key* untouched, but clears its
        "already captured" flag (without this, a
        rejected edit under a still-open coalesce -- e.g. a pane
        CHOICE/unit combo, which carries no ``editEnded`` to close it
        -- left the key open with nothing on the stack to show for it,
        so the next, *successful* edit under the same key was silently
        swallowed as "already recorded").  The redo stack is untouched.
        """
        if self._undo:
            self._undo.pop()
            self._coalesce_recorded = False
            self._notify()

    def clear(self) -> None:
        """Empty both stacks and close any open coalesce -- a session
        load, new session, or template-new: the fresh graph has no
        history of its own."""
        self._undo.clear()
        self._redo.clear()
        self.end_coalesce()
        self._notify()

    # -- undo / redo -----------------------------------------------------

    def undo(self) -> None:
        """Revert the most recent entry, pushing the pre-undo state
        onto the redo stack.  A no-op when :attr:`can_undo` is False,
        or when the current graph cannot be captured (logged; the
        target entry stays on the undo stack, untouched)."""
        if not self._undo:
            return
        self.end_coalesce()
        target = self._undo[-1]
        current = self._try_capture(target.label)
        if current is None:
            return
        self._undo.pop()
        self._redo.append(current)
        self._restore(current.doc, target)
        self._notify()

    def redo(self) -> None:
        """Reapply the most recently undone entry, pushing the
        pre-redo state back onto the undo stack.  A no-op when
        :attr:`can_redo` is False, or when the current graph cannot be
        captured (logged; the target entry stays on the redo stack)."""
        if not self._redo:
            return
        self.end_coalesce()
        target = self._redo[-1]
        current = self._try_capture(target.label)
        if current is None:
            return
        self._redo.pop()
        self._undo.append(current)
        self._restore(current.doc, target)
        self._notify()

    # -- internals ---------------------------------------------------------

    def _capture(self, label: str) -> Snapshot:
        graph = self.graph_model.base
        states: dict[int, Any] = {}
        for node in graph.nodes():
            state = node.persistent_state()
            if state is not None:
                states[node.id] = state
        doc = session_document(graph, None, states=states)
        return Snapshot(doc, states, self.graph_model.selection, label)

    def _try_capture(self, label: str) -> Snapshot | None:
        """:meth:`_capture`, guarded: a node type unregistered in
        ``NODE_REGISTRY`` (``session_document`` -- Rule 7
        reloadability -- headless test doubles added straight through
        ``GraphModel.add_node``, never through the app's own
        registry-backed ``add_node``) raises rather than corrupting a
        snapshot; logged here and treated as "nothing to record" so
        the edit that triggered it still goes through -- undo/redo is
        simply unavailable for it."""
        try:
            return self._capture(label)
        except PvaError as exc:
            self.log("error", f"history: could not record {label!r} ({exc})")
            return None

    def _push(self, snapshot: Snapshot) -> None:
        self._undo.append(snapshot)
        limit = max(1, int(self._depth()))
        while len(self._undo) > limit:
            del self._undo[0]
        self._redo.clear()
        self._notify()

    def _restore(self, current_doc: dict[str, Any], target: Snapshot) -> None:
        if diff_kind(current_doc, target.doc) == "inplace":
            try:
                _restore_inplace(self.graph_model, target)
                return
            except _NeedsStructuralRestore:
                pass  # a passthrough entry needs blanking: fall through
        graph = graph_from_document(target.doc, source="<undo>")
        self._session.replace_graph_for_history(graph, target.selection)

    def _notify(self) -> None:
        self._signals.historyChanged.emit()
