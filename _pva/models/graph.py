"""GraphModel: the observable adapter over the base Graph.

Once the GUI exists, **all graph edits go through this model** — the
mutating pass-throughs below (``add_node`` / ``remove_node`` /
``connect`` / ``disconnect``) call base first and emit the past-tense
signal only after the base mutation succeeded, so every listener
observes a graph that already holds the reported fact.  Calling the
base Graph directly from GUI code would mutate silently (no signal, no
NodeModel registry upkeep) and is therefore reserved for the
evaluation worker, which drives ``Graph.evaluate`` on base directly and
reports through NodeModel runtime states and the metrics/terminal
models.

The model holds **no graph logic**: every validation (Rules 1-3) and
every walk lives in base — a base failure propagates unchanged and
nothing is emitted.

``nodeDirtied`` is relayed from the base ``Graph.on_dirtied`` hook
(chained; any pre-existing subscriber keeps firing).  Base fires that
hook for every node a dirty walk marks **and** for parameter edits on
``dirties_on_edit=False`` nodes (Plot) without marking them dirty — so
``nodeDirtied`` doubles as the **render-refresh channel**: a Plot
parameter edit surfaces here for the viewport to redraw, with the node's
badge unchanged.  Note the base walk runs *inside* ``connect`` /
``disconnect`` / ``remove_node``, so ``nodeDirtied`` emissions precede
the corresponding ``edgeAdded`` / ``edgeRemoved`` / ``nodeRemoved``.

Selection lives here (``selection`` / ``select`` / ``select_many`` /
``deselect``) because it is GUI state with no base counterpart:
``selection`` is a ``tuple[int, ...]`` (insertion order preserved,
deduped; an empty tuple is "nothing selected"), and
``selectionChanged`` carries that tuple verbatim.  Selection is never a
demand (SCHEMA): selecting triggers no computation.

Threading: a GUI-thread, single-writer object (see ``models/abc.py``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from ..base.graph import DataEdge, Graph
from ..base.nodes.abc import Node
from .abc import BaseModel
from .group import GroupModel
from .node import NodeModel
from .note import NoteModel

if TYPE_CHECKING:
    from ..base.animation import Driver
    from ..base.macros import MacroAction
    from ..base.notes import NoteHost

__all__ = ["GraphModel"]


class GraphModel(BaseModel):
    """Thin observable adapter over one base :class:`Graph`.

    Parameters
    ----------
    graph : Graph
        The wrapped base graph.  Nodes already present (a loaded
        session) get NodeModels immediately.
    parent : QObject, optional
        The usual Qt ownership parent.
    """

    nodeAdded = Signal(int)
    nodeRemoved = Signal(int)
    edgeAdded = Signal(object)  # DataEdge
    edgeRemoved = Signal(object)  # DataEdge
    #: An edge's canvas route changed (set, edited or cleared).
    edgeRouteChanged = Signal(object)  # DataEdge
    #: Relay of Graph.on_dirtied; also the render-refresh channel.
    nodeDirtied = Signal(int)
    #: The selected node ids, in order; an empty tuple is no selection.
    selectionChanged = Signal(object)  # tuple[int, ...]
    groupAdded = Signal(int)
    groupRemoved = Signal(int)
    noteAdded = Signal(int)
    noteRemoved = Signal(int)
    macroAdded = Signal(int)
    macroRemoved = Signal(int)
    macroChanged = Signal(int)
    animationAdded = Signal(int)
    animationRemoved = Signal(int)
    animationChanged = Signal(int)
    #: The main Plotter id changed -- carries the *new* main Plotter's
    #: node id.
    mainPlotterChanged = Signal(int)

    def __init__(self, graph: Graph, parent: QObject | None = None) -> None:
        super().__init__(graph, parent)
        self.selection: tuple[int, ...] = ()
        self._node_models: dict[int, NodeModel] = {
            node.id: NodeModel(node, parent=self, graph=graph) for node in graph.nodes()
        }
        self._group_models: dict[int, GroupModel] = {
            group.id: GroupModel(group, parent=self) for group in graph.groups()
        }
        self._note_models: dict[int, NoteModel] = {
            note.id: NoteModel(note, parent=self) for note in graph.notes()
        }

    # -- node-model registry -------------------------------------------------

    def node_model(self, node_id: int) -> NodeModel:
        """The :class:`NodeModel` for ``node_id``.

        Raises
        ------
        KeyError
            If no such node is registered.
        """
        try:
            return self._node_models[node_id]
        except KeyError:
            raise KeyError(f"no node model for id {node_id}") from None

    def node_models(self) -> tuple[NodeModel, ...]:
        """A snapshot view of all node models, in insertion order."""
        return tuple(self._node_models.values())

    # -- group-model registry -------------------------------------------------

    def group_model(self, group_id: int) -> GroupModel:
        """The :class:`GroupModel` for ``group_id``.

        Raises
        ------
        KeyError
            If no such group is registered.
        """
        try:
            return self._group_models[group_id]
        except KeyError:
            raise KeyError(f"no group model for id {group_id}") from None

    def group_models(self) -> tuple[GroupModel, ...]:
        """A snapshot view of all group models, in insertion order."""
        return tuple(self._group_models.values())

    def add_group(
        self,
        name: str,
        members: Iterable[int],
        collapsed: bool = False,
        *,
        group_id: int | None = None,
        parent: int | None = None,
        children: Iterable[int] = (),
        input_side: str = "left",
        output_side: str = "right",
    ) -> int:
        """Add a group via base (SCHEMA, "Groups": nesting), register
        its GroupModel, emit ``groupAdded``, then notify the effective
        parent (if any) -- its ``members`` shrank by the ones that just
        moved down into the new group.  Base validation errors
        propagate; nothing is emitted on failure."""
        group = self.base.add_group(
            name,
            members,
            collapsed,
            group_id=group_id,
            parent=parent,
            children=children,
            input_side=input_side,
            output_side=output_side,
        )
        self._group_models[group.id] = GroupModel(group, parent=self)
        self._emit("groupAdded", group.id)
        if group.parent is not None:
            parent_model = self._group_models.get(group.parent)
            if parent_model is not None:
                parent_model.notify_members()
        return group.id

    def remove_group(self, group_id: int) -> None:
        """Remove a group via base (dissolving one level, SCHEMA,
        "Groups": Ungroup), drop its GroupModel, emit ``groupRemoved``,
        then notify its former parent (if any) -- its ``members`` grew
        by the dissolved group's own direct members.  Members stay
        ordinary nodes.

        The group's own hosted note (if any, SCHEMA "Notes") is
        captured before the base removal and its ``noteRemoved`` fires
        before ``groupRemoved`` -- member notes are untouched."""
        note = self.base.note_of(("group", group_id))
        group = self.base.remove_group(group_id)
        if note is not None:
            note_model = self._note_models.pop(note.id, None)
            if note_model is not None:
                note_model.teardown()
            self._emit("noteRemoved", note.id)
        model = self._group_models.pop(group_id, None)
        if model is not None:
            model.teardown()
        self._emit("groupRemoved", group_id)
        if group.parent is not None:
            parent_model = self._group_models.get(group.parent)
            if parent_model is not None:
                parent_model.notify_members()

    # -- note-model registry ---------------------------------------------------

    def note_model(self, note_id: int) -> NoteModel:
        """The :class:`NoteModel` for ``note_id``.

        Raises
        ------
        KeyError
            If no such note is registered.
        """
        try:
            return self._note_models[note_id]
        except KeyError:
            raise KeyError(f"no note model for id {note_id}") from None

    def note_models(self) -> tuple[NoteModel, ...]:
        """A snapshot view of all note models, in insertion order."""
        return tuple(self._note_models.values())

    def add_note(
        self,
        title: str,
        body: str = "",
        position: tuple[float, float] = (0.0, 0.0),
        *,
        host: NoteHost | None = None,
        collapsed: bool = False,
        note_id: int | None = None,
    ) -> int:
        """Add a note via base (SCHEMA, "Notes"), register its
        NoteModel, emit ``noteAdded``.  Base validation errors
        propagate; nothing is emitted on failure."""
        note = self.base.add_note(
            title,
            body,
            position,
            host=host,
            collapsed=collapsed,
            note_id=note_id,
        )
        self._note_models[note.id] = NoteModel(note, parent=self)
        self._emit("noteAdded", note.id)
        return note.id

    def remove_note(self, note_id: int) -> None:
        """Remove a note via base, drop its NoteModel, emit
        ``noteRemoved``."""
        self.base.remove_note(note_id)
        model = self._note_models.pop(note_id, None)
        if model is not None:
            model.teardown()
        self._emit("noteRemoved", note_id)

    # -- macros (SCHEMA, "Macros") ---------------------------------------------

    def add_macro(
        self,
        node_id: int,
        param: str,
        action: MacroAction,
        keys: str,
        *,
        amount: float | None = None,
        component: int | None = None,
        macro_id: int | None = None,
    ) -> int:
        """Add a macro via base (SCHEMA, "Macros"), emit ``macroAdded``.

        No per-macro model object -- macros are plain records; a
        listener re-reads ``self.base.macro(macro_id)`` when it needs
        the current fields.  Base validation errors propagate; nothing
        is emitted on failure."""
        macro = self.base.add_macro(
            node_id,
            param,
            action,
            keys,
            amount=amount,
            component=component,
            macro_id=macro_id,
        )
        self._emit("macroAdded", macro.id)
        return macro.id

    def update_macro(self, macro_id: int, **fields: object) -> int:
        """Update macro ``macro_id``'s fields via base, emit
        ``macroChanged``."""
        macro = self.base.update_macro(macro_id, **fields)
        self._emit("macroChanged", macro.id)
        return macro.id

    def remove_macro(self, macro_id: int) -> None:
        """Remove a macro via base, emit ``macroRemoved``."""
        self.base.remove_macro(macro_id)
        self._emit("macroRemoved", macro_id)

    # -- animations (SCHEMA, "Animations") --------------------------------------

    def add_animation(
        self,
        name: str,
        plotter_id: int | None,
        drivers: Iterable[Driver],
        **fields: object,
    ) -> int:
        """Add an animation via base (SCHEMA, "Animations"), emit
        ``animationAdded``.

        No per-animation model object -- animations are plain records;
        a listener re-reads ``self.base.animation(animation_id)`` when
        it needs the current fields. Base validation errors propagate;
        nothing is emitted on failure."""
        anim = self.base.add_animation(name, plotter_id, drivers, **fields)
        self._emit("animationAdded", anim.id)
        return anim.id

    def update_animation(self, animation_id: int, **fields: object) -> int:
        """Update animation ``animation_id``'s fields via base, emit
        ``animationChanged``."""
        anim = self.base.update_animation(animation_id, **fields)
        self._emit("animationChanged", anim.id)
        return anim.id

    def remove_animation(self, animation_id: int) -> None:
        """Remove an animation via base, emit ``animationRemoved``."""
        self.base.remove_animation(animation_id)
        self._emit("animationRemoved", animation_id)

    # -- mutating pass-throughs (base first, then emit) -----------------------

    def add_node(self, node: Node) -> int:
        """Add ``node`` via base, register its NodeModel, emit
        ``nodeAdded``.  Base validation errors propagate; nothing is
        emitted on failure."""
        node_id = self.base.add_node(node)
        self._node_models[node_id] = NodeModel(node, parent=self, graph=self.base)
        self._emit("nodeAdded", node_id)
        return node_id

    def remove_node(self, node_id: int) -> list[int]:
        """Remove via base (Rule 6: ``node_id`` only, no descendant-node
        cascade), drop its NodeModel, emit ``nodeRemoved``.  Pruned
        from the selection first (one ``selectionChanged`` emission,
        only if it actually changed).

        The node's direct group's full ancestor chain (if any) is
        captured before the base removal, since a now-empty, childless
        group cascades away one level at a time (SCHEMA, "Groups"):
        ``groupRemoved`` fires for every cascaded level, innermost
        first, then ``membersChanged`` on the first surviving ancestor
        (or nothing, if the whole chain was removed) -- all before
        ``nodeRemoved``.

        The removed node's producers each lose a consumer, so base may
        have cleared one of their caches via ``Graph.recheck_cache``
        (SCHEMA, "Caching policy" fan-out trigger) -- every surviving
        producer's NodeModel is refreshed after the base removal.

        The node's own hosted note, and each cascaded group's own
        hosted note (if any, SCHEMA "Notes"), are captured before the
        base removal; ``noteRemoved`` fires for each that base actually
        dropped, before ``groupRemoved`` / ``nodeRemoved``.

        Every macro targeting the removed node cascades away with it
        (SCHEMA, "Macros"): the live macro id set is snapshotted before
        the base removal, and ``macroRemoved`` fires for each id that
        vanished.

        Any driver targeting the removed node is dropped from every
        animation that references it (SCHEMA, "Animations") -- the
        animation itself is not removed, so this fires
        ``animationChanged`` (never ``animationRemoved``) for each
        animation whose drivers actually changed.
        """
        direct_group = self.base.group_of(node_id)
        chain = (
            (direct_group.id, *self.base.ancestors_of_group(direct_group.id))
            if direct_group is not None
            else ()
        )
        candidate_notes = [self.base.note_of(("node", node_id))]
        candidate_notes.extend(self.base.note_of(("group", gid)) for gid in chain)
        srcs = [edge.src for edge in self.base.producers(node_id)]
        macro_ids_before = {macro.id for macro in self.base.macros()}
        animation_drivers_before = {
            anim.id: anim.drivers for anim in self.base.animations()
        }
        self.base.remove_node(node_id)
        macro_ids_gone = macro_ids_before - {macro.id for macro in self.base.macros()}
        for mid in sorted(macro_ids_gone):
            self._emit("macroRemoved", mid)
        for aid, drivers_before in sorted(animation_drivers_before.items()):
            if self.base.animation(aid).drivers != drivers_before:
                self._emit("animationChanged", aid)
        for sid in srcs:
            src_model = self._node_models.get(sid)
            if src_model is not None:
                src_model.refresh_state()
        removed = [node_id]
        removed_set = set(removed)
        remaining = tuple(nid for nid in self.selection if nid not in removed_set)
        if remaining != self.selection:
            self.selection = remaining
            self._emit("selectionChanged", remaining)
        for rid in removed:
            model = self._node_models.pop(rid, None)
            if model is not None:
                model.teardown()
        for note in candidate_notes:
            if note is not None and not self.base.has_note(note.id):
                note_model = self._note_models.pop(note.id, None)
                if note_model is not None:
                    note_model.teardown()
                self._emit("noteRemoved", note.id)
        survivor: int | None = None
        for gid in chain:  # innermost first
            if self.base.has_group(gid):
                survivor = gid
                break
            gmodel = self._group_models.pop(gid, None)
            if gmodel is not None:
                gmodel.teardown()
            self._emit("groupRemoved", gid)
        if survivor is not None:
            gmodel = self._group_models.get(survivor)
            if gmodel is not None:
                gmodel.notify_members()
        for rid in removed:
            self._emit("nodeRemoved", rid)
        return removed

    def connect(
        self,
        src: int,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src_port: str | None = None,
    ) -> DataEdge:
        """Connect via base (Rules 1-3), then emit ``edgeAdded``.

        ``src_port`` names an event port for an event edge (SCHEMA,
        Plotter) instead of the ordinary main output.
        """
        edge = self.base.connect(src, dst, port, component, src_port=src_port)
        self._emit("edgeAdded", edge)
        return edge

    def disconnect(
        self,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src: int | None = None,
    ) -> DataEdge:
        """Disconnect via base, then emit ``edgeRemoved``.

        ``src`` disambiguates which edge to drop on a ``multi`` port
        holding more than one connection into the same ``(port,
        component)``.  Base may have cleared the source's cache via
        ``Graph.recheck_cache`` (its fan-out just dropped) -- its
        NodeModel is refreshed first, so ``cacheChanged`` precedes
        ``edgeRemoved``.
        """
        edge = self.base.disconnect(dst, port, component, src=src)
        src_model = self._node_models.get(edge.src)
        if src_model is not None:
            src_model.refresh_state()
        self._emit("edgeRemoved", edge)
        return edge

    def edge_route(self, edge: DataEdge) -> tuple[tuple[float, float], ...] | None:
        """The waypoints routing ``edge`` (``None`` = automatic route)."""
        return self.base.edge_route(edge)

    def set_edge_route(
        self, edge: DataEdge, points: Iterable[tuple[float, float]] | None
    ) -> None:
        """Set or clear ``edge``'s route via base, then emit
        ``edgeRouteChanged``."""
        self.base.set_edge_route(edge, points)
        self._emit("edgeRouteChanged", edge)

    def set_port_exposed(self, node_id: int, port: str, exposed: bool) -> bool:
        """Add (``exposed=True``) or remove catalog port ``port`` on
        ``node_id`` via base (SCHEMA § parameter ports --
        ``GraphEditingController.set_port_exposed`` is the caller),
        then notifies its ``NodeModel`` (``portsChanged``) when
        anything actually changed.

        Returns
        -------
        bool
            True iff exposure actually changed; False on an idempotent
            no-op (already in the requested state).

        Raises
        ------
        ValidationError
            If ``node_id`` is unknown, or ``port`` is not a member of
            the node's catalog (from base).
        TopologyError
            Un-exposing while an edge still targets ``port`` (from
            base -- the caller disconnects first).
        """
        changed = (
            self.base.expose_port(node_id, port)
            if exposed
            else self.base.unexpose_port(node_id, port)
        )
        if changed:
            model = self._node_models.get(node_id)
            if model is not None:
                model.notify_ports_changed()
        return changed

    def set_main_plotter_id(self, node_id: int) -> None:
        """Make ``node_id`` the main Plotter: sets the graph-level
        fact directly (there is no per-node validation to run -- the
        caller, ``GraphEditingController.
        set_main_plotter``, already checked ``node_id`` is a
        non-current-main ``PlotterNode``) and emits
        ``mainPlotterChanged`` unconditionally so the window's handler
        (``viewport_manager.sync()`` + a frame-aware settings re-apply
        + the Camera tab rebind) always runs, even for a structural
        undo/redo that restores the same id it started from."""
        self.base.main_plotter_id = node_id
        self._emit("mainPlotterChanged", node_id)

    # -- selection (GUI state, no base counterpart) ---------------------------

    def select(self, node_id: int) -> None:
        """Select exactly ``node_id``, replacing the current selection
        with a single-element tuple; emits ``selectionChanged`` if it
        changed.

        Selection is never a demand — no computation is triggered.

        Raises
        ------
        ValidationError
            If ``node_id`` is not in the graph (via base lookup).
        """
        self.select_many((node_id,))

    def select_many(self, ids: Iterable[int]) -> None:
        """Select ``ids`` (Cmd-click / rubber-band); emits
        ``selectionChanged(tuple)`` if the resulting tuple differs from
        the current selection.

        Order is preserved and duplicates dropped (first occurrence
        kept).  Every id is validated via base ``node()`` lookup before
        anything changes -- one bad id leaves the selection untouched.
        Selection is never a demand -- no computation is triggered.

        Raises
        ------
        ValidationError
            If any id is not in the graph (via base lookup).
        """
        seen: set[int] = set()
        deduped: list[int] = []
        for node_id in ids:
            if node_id in seen:
                continue
            self.base.node(node_id)  # existence check, raises in base
            seen.add(node_id)
            deduped.append(node_id)
        new_selection = tuple(deduped)
        if new_selection == self.selection:
            return
        self.selection = new_selection
        self._emit("selectionChanged", new_selection)

    def deselect(self) -> None:
        """Clear the selection; emits ``selectionChanged(())`` if one
        was set."""
        if not self.selection:
            return
        self.selection = ()
        self._emit("selectionChanged", ())

    # -- base hook attachment --------------------------------------------------

    def _attach(self) -> None:
        """Chain onto ``Graph.on_dirtied`` (single-slot, preserved)."""
        self._chain_attr(self.base, "on_dirtied", self._on_dirtied)

    def _on_dirtied(self, node_id: int) -> None:
        """Relay one dirtied (or render-only edited) node.

        Refreshes the NodeModel's badge first (the dirty walk mutated
        base flags silently), then emits ``nodeDirtied``.
        """
        model = self._node_models.get(node_id)
        if model is not None:
            model.refresh_state()
            model.refresh_ports()
        self._emit("nodeDirtied", node_id)
