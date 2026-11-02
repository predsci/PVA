"""Graph topology, invalidation, and the evaluation pass.

The :class:`Graph` owns node bookkeeping, data edges with the
Rule 1-3 validations, the synchronous dirty walk (SCHEMA,
"Invalidation and evaluation": flags only, drops caches, invalidates
derived parameter domains), Rule 6 deletion, and the demand-driven,
per-pass memoized evaluation pass with failure skip-descendants semantics, timing
capture, and per-node cache retention (``base/cache.py``).

Everything here is thread-agnostic, synchronous, Qt-free, and silent:
the caller reads the returned :class:`PassResult`; nothing is logged.
Coalescing of rapid edits into one pass is a controller concern (Stage
5) -- the Graph only accumulates flags and runs a pass when asked.
"""

from __future__ import annotations

import itertools
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from .adapters import adapt_inputs, component_array
from .cache import should_cache
from .cancel import evaluation_scope
from .dataset import GridDataset, StackDataset
from .errors import EvaluationCancelled, EvaluationError, TopologyError, ValidationError
from .mesh import MeshDataset
from .nodes.abc import GeneratorNode, Kind, MaterializerNode, Node
from .nodes.plotter import PlotterNode
from .params import Parameter
from .paths import canonical_path
from .settings import get_settings

if TYPE_CHECKING:
    from .animation import Animation
    from .groups import Group
    from .macros import Macro, MacroAction
    from .notes import Note, NoteHost

__all__ = ["DataEdge", "PassResult", "Graph"]


# ---------------------------------------------------------------------------
# Edge value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DataEdge:
    """A data, component, or event edge: source node -> destination port.

    Despite the name, this is also the storage record for an **event**
    edge (``src_port`` set) -- the two share every other field.

    Parameters
    ----------
    src : int
        The source node's id (its single output, or the event source
        when ``src_port`` is set).
    dst : int
        The destination node's id.
    port : str
        The destination input-port name.
    component : str or None, optional
        The component key for a component edge (SCHEMA, Node
        representation): component edges are keyed ``(port, component)``
        but are topologically still node -> node.  ``None`` for a
        whole-payload edge.
    src_port : str or None, optional
        The source's event port name for an **event edge** (SCHEMA,
        Plotter): ``None`` (the default) means the ordinary main
        output.  Event edges are sources, not computations (Rule 3):
        they carry no acyclicity constraint and are excluded from the
        dirty walk / topology reachability (``descendants`` /
        ``ancestors``), which stay data-edge-only.
    """

    src: int
    dst: int
    port: str
    component: str | None = None
    src_port: str | None = None


# ---------------------------------------------------------------------------
# Pass result
# ---------------------------------------------------------------------------


@dataclass
class PassResult:
    """The outcome of one evaluation pass (the caller's log source).

    Attributes
    ----------
    evaluated : list of int
        Ids whose ``evaluate()`` actually ran this pass, in call order
        (cache hits are not listed).
    failed : dict of int to str
        Ids whose evaluation raised, with the error message.
    skipped : list of int
        Demanded descendants of a failure, skipped this pass.
    awaiting : list of int
        Demanded nodes blocked by an event input that has not fired yet
        ("awaiting event", SCHEMA "Invalidation and evaluation") --
        distinct from :attr:`skipped`: no failure is involved and no
        error badge applies.
    timings : dict of int to float
        Per-node evaluation durations (seconds) for this pass.
    root_payloads : dict of int to object
        Each demand root's resolved payload (absent for roots that
        failed, were skipped, or were cut off by cancellation).
    canceled : bool
        True when the pass stopped early because the cancellation check
        fired between nodes.
    summaries : dict of int to object
        Caller-filled, per-evaluated-node annotations riding this
        signal -- the base pass never populates it (the field is
        transport, not base semantics; the worker scheduler is the one
        writer, via ``on_payload``).
    files : dict of int to object
        Caller-filled, per-evaluated-node files in use (a tuple of
        ``(label, absolute path)`` pairs) -- transport like
        :attr:`summaries`, written by the worker scheduler via
        ``on_payload``.
    """

    evaluated: list[int] = field(default_factory=list)
    failed: dict[int, str] = field(default_factory=dict)
    skipped: list[int] = field(default_factory=list)
    awaiting: list[int] = field(default_factory=list)
    timings: dict[int, float] = field(default_factory=dict)
    root_payloads: dict[int, object] = field(default_factory=dict)
    canceled: bool = False
    summaries: dict[int, object] = field(default_factory=dict)
    files: dict[int, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class Graph:
    """Nodes by id, data edges, invalidation, and evaluation.

    Attributes
    ----------
    on_dirtied : callable or None
        Observable hook slot: called as ``on_dirtied(node_id)`` for every
        node the dirty walk marks (models subscribe later).  Exceptions
        from the hook propagate -- keep it cheap and safe.
    main_plotter_id : int or None
        Which Plotter node (if any) is the *main* one -- fixed in the
        app's upper splitter, versus a dockable extra (SCHEMA, Plotter).
        A graph-level fact, not a node parameter: plain storage here,
        set by the app layer (auto-created on a fresh graph) and
        round-tripped through the session's top-level ``plotter`` key
        (``base/session.py``).  Never validated or acted on by base
        itself -- an id that is stale or not a Plotter is the setter's
        problem.
    active_camera_id : int or None
        Which Camera node (if any) is the *active* one (SCHEMA: at most
        one is active; enforcement is the toggle's, persistence is
        this).  A graph-level fact beside :attr:`main_plotter_id`, set
        by the app layer and round-tripped through the session's
        top-level ``camera`` key.  Never validated or acted on by base
        itself.
    """

    __slots__ = (
        "_nodes",
        "_data_edges",
        "_edge_routes",
        "_out",
        "_in",
        "_event_deliveries",
        "_timings",
        "_stale_domains",
        "_groups",
        "_group_ids",
        "_last_group_id",
        "_notes",
        "_note_ids",
        "_last_note_id",
        "_macros",
        "_macro_ids",
        "_last_macro_id",
        "_animations",
        "_animation_ids",
        "_last_animation_id",
        "on_dirtied",
        "main_plotter_id",
        "active_camera_id",
    )

    def __init__(self) -> None:
        self._nodes: dict[int, Node] = {}
        self._data_edges: list[DataEdge] = []
        #: Optional canvas route per edge (absolute scene waypoints for
        #: the angled link style): pure view geometry, never part of
        #: dirtiness or evaluation.  Dropped with its edge.
        self._edge_routes: dict[DataEdge, tuple[tuple[float, float], ...]] = {}
        #: Adjacency index: outgoing / incoming data edges per node id,
        #: maintained by connect/disconnect/remove_node so the dirty
        #: walk, `consumers`/`producers`, and the pass no longer scan
        #: every edge per node.
        self._out: dict[int, list[DataEdge]] = {}
        self._in: dict[int, list[DataEdge]] = {}
        #: Per-edge last-delivered event payload (chorded pickers): a
        #: targeted firing may skip some consumer edges of
        #: the same event name, so each edge must keep its own
        #: last-delivered value rather than reading the producer's
        #: single latest-per-name payload (``Node._event_payloads`` /
        #: ``event_payload()`` stay the informational latest-per-name
        #: value, unaffected).
        self._event_deliveries: dict[DataEdge, Any] = {}
        self._timings: dict[int, float] = {}
        self._stale_domains: set[int] = set()
        #: Groups by id -- a separate id space from node ids, per-Graph
        #: (not process-global like Node's ids).
        self._groups: dict[int, Group] = {}
        self._group_ids: Iterator[int] = itertools.count()
        self._last_group_id: int = -1
        #: Notes by id -- a separate id space from node and group ids,
        #: per-Graph (SCHEMA, "Notes").
        self._notes: dict[int, Note] = {}
        self._note_ids: Iterator[int] = itertools.count()
        self._last_note_id: int = -1
        #: Macros by id -- a separate id space from node/group/note
        #: ids, per-Graph (SCHEMA, "Macros").
        self._macros: dict[int, Macro] = {}
        self._macro_ids: Iterator[int] = itertools.count()
        self._last_macro_id: int = -1
        #: Animations by id -- a separate id space from node/group/
        #: note/macro ids, per-Graph (SCHEMA, "Animations").
        self._animations: dict[int, Animation] = {}
        self._animation_ids: Iterator[int] = itertools.count()
        self._last_animation_id: int = -1
        self.on_dirtied: Callable[[int], None] | None = None
        self.main_plotter_id: int | None = None
        self.active_camera_id: int | None = None

    # -- node bookkeeping --------------------------------------------------

    def add_node(self, node: Node) -> int:
        """Add ``node`` to the graph and subscribe to its change hook.

        Any successful parameter edit on the node thereafter marks it
        dirty and walks downstream (edit-time dirtying, Rule 5).

        Parameters
        ----------
        node : Node
            The node to add; its id must be unused in this graph.

        Returns
        -------
        int
            The node's id.

        Raises
        ------
        ValidationError
            If a node with the same id is already present.
        """
        if node.id in self._nodes:
            raise ValidationError(f"node id {node.id} is already in the graph")
        self._nodes[node.id] = node
        node.on_changed = self._node_changed
        node.on_event = self._node_event
        return node.id

    def node(self, node_id: int) -> Node:
        """Return the node with id ``node_id``.

        Raises
        ------
        ValidationError
            If no such node is in the graph.
        """
        return self._require(node_id)

    def nodes(self) -> tuple[Node, ...]:
        """A snapshot view of all nodes, in insertion order."""
        return tuple(self._nodes.values())

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    # -- removal (Rule 6) --------------------------------------------------

    def remove_node(self, node_id: int) -> None:
        """Remove a node per Rule 6.

        Drops the node's data edges (both directions), notifies
        ``on_input_kinds`` on every former consumer's port (SCHEMA §
        Plot relevance) and releases its port shadowing (the params a
        now-empty ``shadows`` port disabled re-enable, exactly as on
        :meth:`disconnect`), marks all former descendants dirty
        (transitively), re-checks the auto-cache fan-out trigger for
        every node that lost a consumer this way, and calls
        ``dispose()``.

        Parameters
        ----------
        node_id : int
            The node to remove.

        Raises
        ------
        ValidationError
            If ``node_id`` is not in the graph.
        """
        self._require(node_id)

        # Former descendants (transitive, data edges), before edges drop.
        former = self.descendants(node_id)
        former.discard(node_id)

        # Producers lose a consumer (fan-out may drop below the caching
        # trigger); consumers simply lose an edge -- both directions
        # drop before the node is detached.
        affected_srcs = {edge.src for edge in self.producers(node_id)}
        for edge in list(self.producers(node_id)):
            self._remove_edge(edge)
        former_consumer_edges = list(self.consumers(node_id))
        for edge in former_consumer_edges:
            self._remove_edge(edge)

        gone = self._nodes.pop(node_id)
        gone.on_changed = None
        gone.on_event = None
        self._stale_domains.discard(node_id)
        self._timings.pop(node_id, None)
        gone.dispose()

        # Each former consumer's port lost a producer (SCHEMA § Plot
        # relevance) -- notify once per (dst, port) even when the
        # removed node fed more than one edge into the very same port
        # (e.g. two component edges).
        notified: set[tuple[int, str]] = set()
        for edge in former_consumer_edges:
            key = (edge.dst, edge.port)
            if key not in notified:
                notified.add(key)
                self._notify_input_kinds(edge.dst, edge.port)
                self._release_shadows(edge.dst, edge.port)

        # Mark all former descendants dirty (one walk covers the whole
        # former subtree).
        for fid in former:
            if fid in self._nodes:
                self.mark_dirty(fid)
        for sid in affected_srcs:
            self.recheck_cache(sid)

        # Groups: drop the removed node's membership, then cascade
        # upward through any ancestor left with neither members nor
        # children (a group must keep at least one of the two).
        group = self.group_of(node_id)
        if group is not None:
            group.members = group.members - {node_id}
            gid: int | None = group.id
            while gid is not None:
                g = self._groups.get(gid)
                if g is None or g.members or self.children_of(gid):
                    break
                parent_id = g.parent
                self._drop_host_note(("group", gid))
                del self._groups[gid]
                gid = parent_id

        # A note hosted on the removed node cascades away with it
        # (SCHEMA, "Notes": lifecycle) -- a free note is untouched.
        self._drop_host_note(("node", node_id))

        # Every macro targeting the removed node cascades away with it
        # (SCHEMA, "Macros": lifecycle).
        for macro_id in [m.id for m in self._macros.values() if m.node_id == node_id]:
            del self._macros[macro_id]

        # A driver targeting the removed node is dropped from every
        # animation that references it (SCHEMA, "Animations") -- unlike
        # a macro, the animation itself stays, possibly with zero
        # drivers left.
        for anim in self._animations.values():
            kept = tuple(d for d in anim.drivers if d.node_id != node_id)
            if len(kept) != len(anim.drivers):
                anim.drivers = kept

    # -- groups --------------------------------------------------------------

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
    ) -> Group:
        """Create a group over ``members`` and/or ``children`` (SCHEMA,
        "Groups": the tree rule).

        A selection may pull in whole existing groups (they become
        this new group's children) alongside plain nodes (its direct
        members); the effective parent is inferred from what is
        already there: a member currently owned by some group X, or a
        child group already parented under X, both vote for X; an
        unowned member (or a top-level child, ``parent is None``)
        votes for the top level.  Every vote must agree -- a selection
        straddling more than one group (some of it inside X, some not)
        is refused.

        Parameters
        ----------
        name : str
            The group's display name.
        members : iterable of int
            The direct member node ids; every id must exist in this
            graph.  May be empty iff ``children`` is not.
        collapsed : bool, optional
            The group's initial collapsed/expanded state.
        group_id : int, optional
            Restore a specific id (session loading only); the id must
            be unused, and the internal id counter is advanced past it
            so newly created groups never collide.
        parent : int, optional
            The enclosing group's id.  Must already exist and agree
            with the inferred parent (see above) -- the session
            loader's shallowest-first restore relies on this (a
            group's own subtree is temporarily over-included in its
            not-yet-carved-out ancestor, so every member's *current*
            owner already agrees by the time the nested entry is
            restored).
        children : iterable of int, optional
            Existing group ids to nest as direct children of the new
            group; each is re-parented to it (see Effect below).
        input_side, output_side : str, optional
            The collapsed card's own boundary-port placement sides
            (default ``"left"``/``"right"``; :func:`~.groups.
            check_group_port_sides`).

        Returns
        -------
        Group
            The stored group.

        Effect
        ------
        Members move down from their current parent (if any):
        ``parent.members -= members``.  Every id in ``children`` is
        re-parented to the new group.

        Raises
        ------
        TopologyError
            Both ``members`` and ``children`` empty, an unknown member
            or child id, a straddling selection ("partial overlap;
            ungroup first"), an explicit ``parent`` that does not
            exist or disagrees with the inferred one, or a
            ``group_id`` already in use.
        ValidationError
            An illegal ``input_side``/``output_side``.
        """
        from .groups import Group  # local: avoids a graph<->groups import cycle
        from .groups import check_group_port_sides

        try:
            check_group_port_sides(input_side, output_side)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

        member_set = frozenset(members)
        children_ids = tuple(children)
        if not member_set and not children_ids:
            raise TopologyError("a group needs at least one member or child")
        unknown_members = sorted(mid for mid in member_set if mid not in self._nodes)
        if unknown_members:
            raise TopologyError(f"unknown member id(s) {unknown_members}")
        unknown_children = sorted(
            cid for cid in children_ids if cid not in self._groups
        )
        if unknown_children:
            raise TopologyError(f"unknown child group id(s) {unknown_children}")
        votes: set[int | None] = set()
        for mid in member_set:
            owner = self.group_of(mid)
            votes.add(owner.id if owner is not None else None)
        for cid in children_ids:
            votes.add(self._groups[cid].parent)
        if len(votes) > 1:
            raise TopologyError(
                "selection straddles more than one group; ungroup first, "
                "then group again"
            )
        # `votes` is never empty here: the precondition above already
        # guarantees at least one of `member_set`/`children_ids` is
        # non-empty, and each contributes at least one vote.
        implied = next(iter(votes))
        if parent is not None:
            if parent not in self._groups:
                raise TopologyError(f"unknown parent group {parent}")
            if implied != parent:
                raise TopologyError(
                    "selection straddles more than one group; ungroup "
                    "first, then group again"
                )
            effective_parent = parent
        else:
            effective_parent = implied
        if group_id is None:
            gid = next(self._group_ids)
            self._last_group_id = max(self._last_group_id, gid)
        else:
            if group_id in self._groups:
                raise TopologyError(f"group id {group_id} is already in use")
            gid = group_id
            self._advance_group_ids(gid)
        group = Group(
            id=gid,
            name=name,
            members=member_set,
            collapsed=collapsed,
            parent=effective_parent,
            input_side=input_side,
            output_side=output_side,
        )
        self._groups[gid] = group
        if effective_parent is not None:
            parent_group = self._groups[effective_parent]
            parent_group.members = parent_group.members - member_set
        for cid in children_ids:
            self._groups[cid].parent = gid
        return group

    def _advance_group_ids(self, past: int) -> None:
        """Advance the group-id counter past ``past`` (session loading:
        mirrors ``Node.advance_ids``)."""
        if past > self._last_group_id:
            self._group_ids = itertools.count(past + 1)
            self._last_group_id = past

    def remove_group(self, group_id: int) -> Group:
        """Remove and return the group with id ``group_id``, dissolving
        exactly one level (SCHEMA, "Groups": Ungroup).

        Its direct members return to its parent's ``members`` (or
        become top-level if it had none); its children re-parent to
        its own parent -- the level above and below both close over
        the gap left behind.  Members stay ordinary nodes in the graph
        -- only the overlay entry is dropped.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        group = self._groups.get(group_id)
        if group is None:
            raise ValidationError(f"no group with id {group_id} in the graph")
        del self._groups[group_id]
        self._drop_host_note(("group", group_id))
        parent_id = group.parent
        if parent_id is not None:
            parent_group = self._groups[parent_id]
            parent_group.members = parent_group.members | group.members
        for child in self._groups.values():
            if child.parent == group_id:
                child.parent = parent_id
        return group

    def group(self, group_id: int) -> Group:
        """Return the group with id ``group_id``.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        group = self._groups.get(group_id)
        if group is None:
            raise ValidationError(f"no group with id {group_id} in the graph")
        return group

    def groups(self) -> tuple[Group, ...]:
        """A snapshot view of all groups, in insertion order."""
        return tuple(self._groups.values())

    def group_of(self, node_id: int) -> Group | None:
        """The group ``node_id`` directly belongs to, or None
        (unaffected by nesting -- a node's *direct* owner, never an
        ancestor)."""
        for group in self._groups.values():
            if node_id in group.members:
                return group
        return None

    def has_group(self, group_id: int) -> bool:
        """True if a group with id ``group_id`` exists."""
        return group_id in self._groups

    # -- group tree readers --------------------------------------------------

    def parent_of(self, group_id: int) -> int | None:
        """``group_id``'s enclosing group id, or None at the top level.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        return self.group(group_id).parent

    def children_of(self, group_id: int) -> tuple[int, ...]:
        """The ids of every group whose parent is ``group_id``, in id
        order.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        self.group(group_id)  # existence check
        return tuple(
            sorted(gid for gid, g in self._groups.items() if g.parent == group_id)
        )

    def ancestors_of_group(self, group_id: int) -> tuple[int, ...]:
        """``group_id``'s ancestor chain, innermost (its own parent)
        first, outermost last.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        chain: list[int] = []
        gid = self.group(group_id).parent
        while gid is not None:
            chain.append(gid)
            gid = self._groups[gid].parent
        return tuple(chain)

    def depth_of_group(self, group_id: int) -> int:
        """0 for a top-level group, else one more than its parent's
        depth.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        return len(self.ancestors_of_group(group_id))

    def all_members(self, group_id: int) -> frozenset[int]:
        """``group_id``'s transitive member set: its own direct
        members plus every descendant group's, however deep.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        group = self.group(group_id)
        members = set(group.members)
        for child_id in self.children_of(group_id):
            members |= self.all_members(child_id)
        return frozenset(members)

    def descendants_of(self, group_id: int) -> tuple[int, ...]:
        """``group_id``'s descendant group ids, pre-order (each child
        immediately followed by its own descendants, in id order among
        siblings) -- ``group_id`` itself is not included.

        Raises
        ------
        ValidationError
            If no such group exists.
        """
        result: list[int] = []
        for child_id in self.children_of(group_id):
            result.append(child_id)
            result.extend(self.descendants_of(child_id))
        return tuple(result)

    def top_group_of(self, node_id: int) -> int | None:
        """The outermost group ancestor of ``node_id``'s direct group,
        or None if ``node_id`` belongs to no group."""
        group = self.group_of(node_id)
        if group is None:
            return None
        ancestors = self.ancestors_of_group(group.id)
        return ancestors[-1] if ancestors else group.id

    def visible_owner(self, node_id: int) -> int | None:
        """The **outermost collapsed** group in ``node_id``'s ancestor
        chain, or None if it belongs to no group or none of its
        ancestors (including its direct group) is collapsed.

        This is what the canvas actually draws in place of the node: a
        collapsed group's card stands in for everything nested inside
        it, however deep -- so when more than one ancestor is
        collapsed, the outermost one wins (SCHEMA, "Groups")."""
        group = self.group_of(node_id)
        if group is None:
            return None
        chain = (group.id, *self.ancestors_of_group(group.id))  # innermost first
        for gid in reversed(chain):  # outermost first
            if self._groups[gid].collapsed:
                return gid
        return None

    # -- notes (SCHEMA, "Notes") ----------------------------------------------

    def add_note(
        self,
        title: str,
        body: str = "",
        position: tuple[float, float] = (0.0, 0.0),
        *,
        host: NoteHost | None = None,
        collapsed: bool = False,
        note_id: int | None = None,
    ) -> Note:
        """Create a note, free or hosted on a node/group.

        Parameters
        ----------
        title : str
            The note's display title.
        body : str, optional
            The note's plain-text body.
        position : (float, float), optional
            Absolute scene position when free; meaningless (and
            normally left at the default) when ``host`` is given.
        host : NoteHost, optional
            ``("node", id)`` or ``("group", id)``; the named node/group
            must already exist, and must not already host a note (at
            most one note per host).
        collapsed : bool, optional
            The note's initial collapsed/expanded state.
        note_id : int, optional
            Restore a specific id (session/template loading only); the
            id must be unused, and the internal id counter is advanced
            past it so newly created notes never collide.

        Returns
        -------
        Note
            The stored note.

        Raises
        ------
        ValidationError
            If ``host`` names an unknown kind, an unknown node/group
            id, a node/group that already hosts a note, or ``note_id``
            is already in use.
        """
        from .notes import Note  # local: avoids a graph<->notes import cycle

        if host is not None:
            kind, hid = host
            if kind == "node":
                exists = hid in self._nodes
            elif kind == "group":
                exists = hid in self._groups
            else:
                raise ValidationError(f"unknown note host kind {kind!r}")
            if not exists:
                raise ValidationError(f"unknown {kind} id {hid}")
            if self.note_of(host) is not None:
                raise ValidationError(f"{kind} {hid} already has a note")
        if note_id is None:
            nid = next(self._note_ids)
            self._last_note_id = max(self._last_note_id, nid)
        else:
            if note_id in self._notes:
                raise ValidationError(f"note id {note_id} is already in use")
            nid = note_id
            self._advance_note_ids(nid)
        note = Note(
            id=nid,
            title=title,
            body=body,
            position=position,
            host=host,
            collapsed=collapsed,
        )
        self._notes[nid] = note
        return note

    def _advance_note_ids(self, past: int) -> None:
        """Advance the note-id counter past ``past`` (session/template
        loading: mirrors :meth:`_advance_group_ids`)."""
        if past > self._last_note_id:
            self._note_ids = itertools.count(past + 1)
            self._last_note_id = past

    def remove_note(self, note_id: int) -> Note:
        """Remove and return the note with id ``note_id``.

        Raises
        ------
        ValidationError
            If no such note exists.
        """
        note = self._notes.get(note_id)
        if note is None:
            raise ValidationError(f"no note with id {note_id} in the graph")
        del self._notes[note_id]
        return note

    def note(self, note_id: int) -> Note:
        """Return the note with id ``note_id``.

        Raises
        ------
        ValidationError
            If no such note exists.
        """
        note = self._notes.get(note_id)
        if note is None:
            raise ValidationError(f"no note with id {note_id} in the graph")
        return note

    def notes(self) -> tuple[Note, ...]:
        """A snapshot view of all notes, in insertion order."""
        return tuple(self._notes.values())

    def has_note(self, note_id: int) -> bool:
        """True if a note with id ``note_id`` exists."""
        return note_id in self._notes

    def note_of(self, host: NoteHost) -> Note | None:
        """The note hosted on ``host``, or ``None`` (at most one note
        per host, SCHEMA "Notes")."""
        for note in self._notes.values():
            if note.host == host:
                return note
        return None

    def _drop_host_note(self, host: NoteHost) -> None:
        """Remove ``host``'s note, if it has one (a no-op otherwise) --
        the cascade helper shared by :meth:`remove_node` (its own node,
        and each empty group it cascades away) and
        :meth:`remove_group`."""
        note = self.note_of(host)
        if note is not None:
            del self._notes[note.id]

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
    ) -> Macro:
        """Create a macro binding ``keys`` to ``action`` on
        ``node_id``'s ``param``.

        Parameters
        ----------
        node_id : int
            The target node's id; must already exist.
        param : str
            The target parameter's name (a declared parameter).
        action : MacroAction
            The action to perform (:func:`~.macros.actions_for_kind`).
        keys : str
            The bound gesture -- a non-empty string, unique across
            every macro in this graph; treated as opaque here (see the
            :mod:`~.macros` module docstring).
        amount : float, optional
            Required iff :func:`~.macros.needs_amount` (``action``).
        component : int, optional
            Required iff :func:`~.macros.needs_component` (the target
            parameter's kind) -- VECTOR only.
        macro_id : int, optional
            Restore a specific id (session loading only); the id must
            be unused, and the internal id counter is advanced past it
            so newly created macros never collide.

        Returns
        -------
        Macro
            The stored macro.

        Raises
        ------
        ValidationError
            ``node_id`` is unknown, the target/action/amount/component
            combination fails :func:`~.macros.validate_macro`,
            ``keys`` is empty or already bound to another macro, or
            ``macro_id`` is already in use.
        """
        from .macros import Macro, validate_macro  # local: avoids an import cycle

        node = self._require(node_id)
        validate_macro(
            node, param=param, action=action, amount=amount, component=component
        )
        if not keys:
            raise ValidationError("macro: keys must be a non-empty string")
        owner = self.macro_for_keys(keys)
        if owner is not None:
            raise ValidationError(
                f"macro: keys {keys!r} already bound to macro {owner.id}"
            )
        if macro_id is None:
            mid = next(self._macro_ids)
            self._last_macro_id = max(self._last_macro_id, mid)
        else:
            if macro_id in self._macros:
                raise ValidationError(f"macro id {macro_id} is already in use")
            mid = macro_id
            self._advance_macro_ids(mid)
        macro = Macro(
            id=mid,
            node_id=node_id,
            param=param,
            action=action,
            keys=keys,
            amount=amount,
            component=component,
        )
        self._macros[mid] = macro
        return macro

    def _advance_macro_ids(self, past: int) -> None:
        """Advance the macro-id counter past ``past`` (session
        loading: mirrors :meth:`_advance_note_ids`)."""
        if past > self._last_macro_id:
            self._macro_ids = itertools.count(past + 1)
            self._last_macro_id = past

    def update_macro(self, macro_id: int, **fields: Any) -> Macro:
        """Replace macro ``macro_id``'s given fields (``param`` /
        ``action`` / ``keys`` / ``amount`` / ``component``), validated
        as a whole record (the ``keys`` uniqueness check excludes the
        macro's own current binding).

        Raises
        ------
        ValidationError
            No such macro, or the merged record fails the same checks
            :meth:`add_macro` applies.
        """
        from .macros import validate_macro  # local: avoids an import cycle

        current = self.macro(macro_id)
        node_id = fields.get("node_id", current.node_id)
        param = fields.get("param", current.param)
        action = fields.get("action", current.action)
        keys = fields.get("keys", current.keys)
        amount = fields.get("amount", current.amount)
        component = fields.get("component", current.component)
        node = self._require(node_id)
        validate_macro(
            node, param=param, action=action, amount=amount, component=component
        )
        if not keys:
            raise ValidationError("macro: keys must be a non-empty string")
        owner = self.macro_for_keys(keys)
        if owner is not None and owner.id != macro_id:
            raise ValidationError(
                f"macro: keys {keys!r} already bound to macro {owner.id}"
            )
        updated = replace(
            current,
            node_id=node_id,
            param=param,
            action=action,
            keys=keys,
            amount=amount,
            component=component,
        )
        self._macros[macro_id] = updated
        return updated

    def remove_macro(self, macro_id: int) -> Macro:
        """Remove and return the macro with id ``macro_id``.

        Raises
        ------
        ValidationError
            If no such macro exists.
        """
        macro = self._macros.pop(macro_id, None)
        if macro is None:
            raise ValidationError(f"no macro with id {macro_id} in the graph")
        return macro

    def macro(self, macro_id: int) -> Macro:
        """Return the macro with id ``macro_id``.

        Raises
        ------
        ValidationError
            If no such macro exists.
        """
        macro = self._macros.get(macro_id)
        if macro is None:
            raise ValidationError(f"no macro with id {macro_id} in the graph")
        return macro

    def macros(self) -> tuple[Macro, ...]:
        """A snapshot view of all macros, in insertion order."""
        return tuple(self._macros.values())

    def macros_for_node(self, node_id: int) -> tuple[Macro, ...]:
        """Every macro targeting ``node_id``, in insertion order."""
        return tuple(m for m in self._macros.values() if m.node_id == node_id)

    def macro_for_keys(self, keys: str) -> Macro | None:
        """The macro bound to ``keys``, or ``None`` (at most one macro
        per key combo, base A -- several macros may share a target
        parameter, just never a key combo)."""
        for macro in self._macros.values():
            if macro.keys == keys:
                return macro
        return None

    # -- animations (SCHEMA, "Animations") ----------------------------------

    def add_animation(
        self,
        name: str,
        plotter_id: int | None,
        drivers: Iterable[Any],
        *,
        combine: str = "nested",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        codec: str = "libopenh264",
        crf: int = 18,
        bitrate: float = 8.0,
        pix_fmt: str = "yuv420p",
        extra_args: str = "",
        output: str = "",
        keep_frames: bool = False,
        encode: bool = True,
        camera: dict[str, Any] | None = None,
        camera_view: str | None = None,
        animation_id: int | None = None,
    ) -> Animation:
        """Create an animation (SCHEMA, "Animations"), validated as a
        whole record.

        Parameters
        ----------
        name : str
            Display name; unique within this graph.
        plotter_id : int, optional
            The target Plotter node's id, or ``None`` for the graph's
            main Plotter.
        drivers : iterable of Driver
            Zero or more; a render or preview needs at least one.
        animation_id : int, optional
            Restore a specific id (session loading only); the id must
            be unused, and the internal id counter is advanced past it
            so newly created animations never collide.

        Returns
        -------
        Animation
            The stored animation.

        Raises
        ------
        ValidationError
            The record fails :func:`~.animation.validate_animation`, or
            ``animation_id`` is already in use.
        """
        from .animation import Animation, validate_animation  # local: avoids a cycle

        if animation_id is not None and animation_id in self._animations:
            raise ValidationError(f"animation id {animation_id} is already in use")
        anim = Animation(
            id=animation_id if animation_id is not None else -1,
            name=name,
            plotter_id=plotter_id,
            drivers=tuple(drivers),
            combine=combine,
            width=width,
            height=height,
            fps=fps,
            codec=codec,
            crf=crf,
            bitrate=bitrate,
            pix_fmt=pix_fmt,
            extra_args=extra_args,
            output=output,
            keep_frames=keep_frames,
            encode=encode,
            camera=camera,
            camera_view=camera_view,
        )
        validate_animation(self, anim)
        if animation_id is None:
            aid = next(self._animation_ids)
            self._last_animation_id = max(self._last_animation_id, aid)
        else:
            aid = animation_id
            self._advance_animation_ids(aid)
        anim.id = aid
        self._animations[aid] = anim
        return anim

    def _advance_animation_ids(self, past: int) -> None:
        """Advance the animation-id counter past ``past`` (session
        loading: mirrors :meth:`_advance_macro_ids`)."""
        if past > self._last_animation_id:
            self._animation_ids = itertools.count(past + 1)
            self._last_animation_id = past

    def update_animation(self, animation_id: int, **fields: Any) -> Animation:
        """Replace animation ``animation_id``'s given fields, validated
        as a whole record (the name-uniqueness check excludes the
        animation's own current record).

        Raises
        ------
        ValidationError
            No such animation, or the merged record fails
            :func:`~.animation.validate_animation`.
        """
        from .animation import validate_animation  # local: avoids a cycle

        current = self.animation(animation_id)
        fields = dict(fields)
        fields.pop("id", None)
        if "drivers" in fields:
            fields["drivers"] = tuple(fields["drivers"])
        updated = replace(current, **fields)
        validate_animation(self, updated)
        self._animations[animation_id] = updated
        return updated

    def remove_animation(self, animation_id: int) -> Animation:
        """Remove and return the animation with id ``animation_id``.

        Raises
        ------
        ValidationError
            If no such animation exists.
        """
        anim = self._animations.pop(animation_id, None)
        if anim is None:
            raise ValidationError(f"no animation with id {animation_id} in the graph")
        return anim

    def animation(self, animation_id: int) -> Animation:
        """Return the animation with id ``animation_id``.

        Raises
        ------
        ValidationError
            If no such animation exists.
        """
        anim = self._animations.get(animation_id)
        if anim is None:
            raise ValidationError(f"no animation with id {animation_id} in the graph")
        return anim

    def animations(self) -> tuple[Animation, ...]:
        """A snapshot view of all animations, in insertion order."""
        return tuple(self._animations.values())

    def animation_named(self, name: str) -> Animation | None:
        """The animation named ``name``, or ``None`` (names are unique
        within a graph, :func:`~.animation.validate_animation`)."""
        for anim in self._animations.values():
            if anim.name == name:
                return anim
        return None

    # -- data edges (Rules 1-3) --------------------------------------------

    def check_connect(
        self,
        src: int,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src_port: str | None = None,
    ) -> None:
        """Validate a prospective ``src -> dst`` edge (Rules 1-3),
        mutating nothing.

        A pure validator: raises exactly when :meth:`connect` would.
        The single home for Rules 1-3 -- a controller
        wanting a live-tint validity check (the GhostEdge while
        dragging a wire) calls this instead of re-implementing it.

        Parameters, raises: identical to :meth:`connect`.
        """
        src_node = self._require(src)
        dst_node = self._require(dst)
        port_obj = dst_node.inputs.get(port)
        if port_obj is None:
            if port in dst_node.port_catalog():
                raise TopologyError(
                    f"port {port!r} is not added on node {dst} "
                    f"({type(dst_node).__name__}) -- press ⊕ next to "
                    "its parameter in the parameter pane to add it"
                )
            raise TopologyError(
                f"node {dst} ({type(dst_node).__name__}) has no port {port!r}"
            )
        if src_port is not None:
            event = src_node.events.get(src_port)
            if event is None:
                raise TopologyError(
                    f"node {src} ({type(src_node).__name__}) has no event {src_port!r}"
                )
            out_kind = event.kind
            candidates: tuple[Kind, ...] = event.candidates()
        else:
            out_kind = src_node.output_kind()
            if out_kind is None:
                raise TopologyError(
                    f"node {src} ({type(src_node).__name__}) has no output"
                )
            # Polymorphic output: accept when *any* candidate kind
            # matches (output_kind() stays the broadest, used below for
            # the Rule 2 currency checks and for port coloring).
            candidates = src_node.output_kinds()
            if (
                component is not None
                and out_kind.currency == "dataset"
                and not port_obj.multi
                and not port_obj.resolves_component
            ):
                # The component arrives already extracted, as an array.
                candidates = (Kind("primitive", "array"),)
        # Rule 1: kind matching, permissive by adaptation
        # (:func:`~_pva.base.adapters.admits`).
        if not any(port_obj.admits(kind) for kind in candidates):
            accepted = ", ".join(str(k) for k in port_obj.accepted)
            offered = ", ".join(str(k) for k in candidates)
            raise TopologyError(
                f"kind mismatch: {offered} not accepted by port "
                f"{port!r} (accepts {accepted}, or anything adaptable to it)"
            )
        # Rule 2: currency restrictions.
        if out_kind.currency == "generator" and not isinstance(
            dst_node, (GeneratorNode, MaterializerNode)
        ):
            raise TopologyError(
                "a generator is consumable only by an engine-composing "
                f"Generator or a Materializer; node {dst} is a "
                f"{type(dst_node).__name__}"
            )
        if out_kind.currency == "render" and not isinstance(dst_node, PlotterNode):
            raise TopologyError(
                "a render payload is consumable only by a Plotter; "
                f"node {dst} is a {type(dst_node).__name__}"
            )
        # Rule 3: at most one connection per port -- unless the port
        # declares unlimited fan-in (multi).  A port that resolves the
        # component selection itself (``resolves_component``) keeps one
        # connection per (port, component); every other port is occupied
        # by any edge, since a component edge there is extracted and
        # replaces the whole payload.  Exception: a
        # non-multi port whose accepted kinds are *all* generator
        # currency takes one handle regardless of quantity -- occupancy
        # ignores component there (a fileset's per-quantity dots are a
        # component-selection convenience, SCHEMA § "directory sets":
        # Rule 3's occupancy exception, not a second slot the way a
        # dataset's component dots are).
        if not port_obj.multi:
            generator_only = all(k.currency == "generator" for k in port_obj.accepted)
            for edge in self.producers(dst):
                if edge.port != port:
                    continue
                if generator_only:
                    raise TopologyError(
                        f"port {port!r} of node {dst} takes one handle "
                        "regardless of quantity; disconnect first"
                    )
                if not port_obj.resolves_component:
                    raise TopologyError(
                        f"port {port!r} of node {dst} is occupied; "
                        "disconnect first"
                    )
                if edge.component == component:
                    raise TopologyError(
                        f"port {port!r} (component {component!r}) of "
                        f"node {dst} is occupied; disconnect first"
                    )
        # Rule 3: acyclicity -- data edges only; an event edge is a
        # source and carries no cycle constraint.
        if src_port is None and (src == dst or src in self.descendants(dst)):
            raise TopologyError(f"edge {src} -> {dst} would close a cycle")

    def connect(
        self,
        src: int,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src_port: str | None = None,
    ) -> DataEdge:
        """Connect ``src``'s output to ``dst``'s ``port`` (Rules 1-3).

        On success the edge is stored, ``dst.on_input_kinds(port, ...)``
        fires with ``port``'s updated kind union (SCHEMA § Plot
        relevance), and ``dst`` is marked dirty (with the downstream
        walk) -- except an **event edge** (``src_port`` given), which
        never dirties anything at connect time (only a later firing
        does, via :meth:`Node.emit_event`); the ``on_input_kinds``
        notification fires either way.  Component edges are keyed
        ``(port, component)``; topologically the edge is node -> node.

        Parameters
        ----------
        src, dst : int
            Source and destination node ids.
        port : str
            The destination input-port name.
        component : str or None, optional
            The component key for a component edge.
        src_port : str or None, optional
            The source's event port name (SCHEMA, Plotter): the edge's
            kind comes from that event port instead of ``src``'s
            ``output_kind()``, and Rule 3's acyclicity check is skipped
            entirely -- an event edge is a source, not a computation,
            and may legally close a visual loop back into the pipeline.

        Returns
        -------
        DataEdge
            The stored edge.

        Raises
        ------
        TopologyError
            Rule 1 (kind mismatch, or an unknown ``src_port``), Rule 2
            (currency restriction: ``generator`` only into a Generator
            or Materializer; ``render`` only into a Plotter), or Rule 3
            (a data-edge cycle, or the ``(port, component)`` slot
            already occupied on a non-``multi`` port -- the caller
            disconnects first).
        ValidationError
            If either node id is unknown.
        """
        self.check_connect(src, dst, port, component, src_port=src_port)
        dst_node = self._nodes[dst]
        port_obj = dst_node.inputs[port]
        new_edge = DataEdge(src, dst, port, component, src_port)
        self._data_edges.append(new_edge)
        self._out.setdefault(src, []).append(new_edge)
        self._in.setdefault(dst, []).append(new_edge)
        # Port shadowing (params.disable) where the port declares it.
        if port_obj.shadows:
            dst_node.params.disable(port_obj.shadows)
        self._notify_input_kinds(dst, port)
        if src_port is None:
            self.mark_dirty(dst)
        return new_edge

    def disconnect(
        self,
        dst: int,
        port: str,
        component: str | None = None,
        *,
        src: int | None = None,
    ) -> DataEdge:
        """Remove the edge into ``(dst, port, component)``.

        Marks ``dst`` dirty (with the downstream walk) unless the
        removed edge was an event edge; shadowed parameters are
        re-enabled once the port has no remaining connections;
        ``dst.on_input_kinds(port, ...)`` fires with the port's updated
        kind union (SCHEMA § Plot relevance, ``None`` when no producer
        remains); the source's auto-cache fan-out trigger is re-checked
        -- a clean cached node whose second consumer just
        disconnected must not keep serving a stale payload from a
        caching decision that no longer applies.

        Parameters
        ----------
        dst, port, component : see :meth:`connect`.
        src : int, optional
            Disambiguates which edge to remove when a ``multi`` port
            holds more than one connection into the same ``(port,
            component)``; without it the first match is removed
            (unambiguous on an ordinary, single-connection port).

        Returns
        -------
        DataEdge
            The removed edge.

        Raises
        ------
        TopologyError
            If no such edge exists.
        ValidationError
            If ``dst`` is unknown.
        """
        self._require(dst)
        target: DataEdge | None = None
        for edge in self.producers(dst):
            if (
                edge.port == port
                and edge.component == component
                and (src is None or edge.src == src)
            ):
                target = edge
                break
        if target is None:
            raise TopologyError(
                f"no edge into port {port!r} (component {component!r}) of node {dst}"
            )
        self._remove_edge(target)
        self._notify_input_kinds(dst, port)
        self._release_shadows(dst, port)
        if target.src_port is None:
            self.mark_dirty(dst)
            self.recheck_cache(target.src)
        return target

    def edge_route(self, edge: DataEdge) -> tuple[tuple[float, float], ...] | None:
        """The waypoints routing ``edge`` on the canvas, or ``None`` for
        the automatic route."""
        return self._edge_routes.get(edge)

    def set_edge_route(
        self, edge: DataEdge, points: Iterable[tuple[float, float]] | None
    ) -> None:
        """Set (or, with ``None`` / no points, clear) ``edge``'s route.

        Raises
        ------
        ValidationError
            If ``edge`` is not in the graph or a point is not a finite
            ``(x, y)`` pair.
        """
        if edge not in self._data_edges:
            raise ValidationError(f"cannot route unknown edge {edge!r}")
        if points is None:
            self._edge_routes.pop(edge, None)
            return
        checked: list[tuple[float, float]] = []
        for point in points:
            try:
                x, y = point
            except (TypeError, ValueError):
                raise ValidationError(
                    f"route point must be an (x, y) pair; got {point!r}"
                ) from None
            if (
                isinstance(x, bool)
                or isinstance(y, bool)
                or not isinstance(x, (int, float))
                or not isinstance(y, (int, float))
                or not math.isfinite(x)
                or not math.isfinite(y)
            ):
                raise ValidationError(
                    f"route point must be a finite (x, y) pair; got {point!r}"
                )
            checked.append((float(x), float(y)))
        if checked:
            self._edge_routes[edge] = tuple(checked)
        else:
            self._edge_routes.pop(edge, None)

    def _remove_edge(self, edge: DataEdge) -> None:
        """Drop ``edge`` from storage and both adjacency indexes."""
        self._event_deliveries.pop(edge, None)
        self._edge_routes.pop(edge, None)
        self._data_edges.remove(edge)
        out_list = self._out.get(edge.src)
        if out_list is not None:
            out_list.remove(edge)
            if not out_list:
                del self._out[edge.src]
        in_list = self._in.get(edge.dst)
        if in_list is not None:
            in_list.remove(edge)
            if not in_list:
                del self._in[edge.dst]

    def expose_port(self, node_id: int, port: str) -> bool:
        """Add catalog port ``port`` to ``node_id``'s ``inputs`` (the ⊕
        affordance; SCHEMA § parameter ports).

        A thin wrapper over :meth:`~_pva.base.nodes.abc.Node.expose_port`
        -- exposing carries no topology change of its own (no edge,
        nothing to dirty).

        Returns
        -------
        bool
            True iff this call actually added the port; False when it
            was already exposed.

        Raises
        ------
        ValidationError
            If ``node_id`` is unknown, or ``port`` is not a member of
            the node's catalog.
        """
        node = self._require(node_id)
        return node.expose_port(port)

    def unexpose_port(self, node_id: int, port: str) -> bool:
        """Remove catalog port ``port`` from ``node_id``'s ``inputs``
        (the ⊖ affordance).

        The caller (``GraphEditingController.set_port_exposed``)
        disconnects every producer edge into ``port`` first, as part of
        the same undo batch as the removal -- this is the topology
        guard that makes the ordering a hard requirement rather than a
        convention.

        Raises
        ------
        TopologyError
            If any producer edge still targets ``port``.
        ValidationError
            If ``node_id`` is unknown, or ``port`` is not a member of
            the node's catalog.
        """
        node = self._require(node_id)
        if any(edge.port == port for edge in self.producers(node_id)):
            raise TopologyError(
                f"port {port!r} of node {node_id} ({type(node).__name__}) "
                "is still connected; disconnect it first"
            )
        return node.unexpose_port(port)

    def recheck_cache(self, node_id: int) -> None:
        """Re-run the auto-cache triggers for ``node_id`` after an edge
        sourced from it was dropped, or its policy reverted to
        ``auto``: both triggers are meant to be "re-checked
        as the graph changes", not only at the next evaluation."""
        node = self._nodes.get(node_id)
        if node is None or not node.has_cache:
            return
        threshold = float(get_settings().get("cache.threshold"))
        if not should_cache(
            node, self.fan_out(node_id), self._timings.get(node_id), threshold
        ):
            node.clear_cache()

    # -- invalidation (the dirty walk) -------------------------------------

    def mark_dirty(self, node_id: int) -> None:
        """The synchronous dirty walk: flags only, never evaluates.

        Marks ``node_id`` and every transitive descendant across data
        edges dirty (``Node.mark_dirty`` drops the cache and clears the
        error), records each walked id as domains-stale (interface
        refresh -- re-derived lazily), and fires :attr:`on_dirtied` for
        each.  Component edges never narrow the walk (dirtiness is
        node-level); **event edges are never walked** (Rule 3: they are
        sources, not computations) -- an event's own dirty walk starts
        one hop downstream, at its consumers (:meth:`_node_event`).

        Raises
        ------
        ValidationError
            If ``node_id`` is unknown.
        """
        self._require(node_id)
        seen: set[int] = set()
        stack = [node_id]
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            seen.add(nid)
            self._nodes[nid].mark_dirty()
            self._stale_domains.add(nid)
            if self.on_dirtied is not None:
                self.on_dirtied(nid)
            for edge in self._out.get(nid, ()):
                if edge.src_port is None and edge.dst not in seen:
                    stack.append(edge.dst)

    def identity_dirty(self, generator_id: int) -> None:
        """An identity-defining edit on a generator (SCHEMA, Rule 5).

        Schedules the generator's engine dispose-and-rebuild
        (``mark_identity_dirty``) and runs the ordinary dirty walk from
        it -- the downstream materializers rerun against the rebuilt
        engine on the next pull.

        Raises
        ------
        ValidationError
            If ``generator_id`` is unknown or not a GeneratorNode.
        """
        node = self._require(generator_id)
        if not isinstance(node, GeneratorNode):
            raise ValidationError(
                f"node {generator_id} ({type(node).__name__}) is not a Generator"
            )
        node.mark_identity_dirty()
        self.mark_dirty(generator_id)

    @staticmethod
    def _used_paths(node: Node) -> list[str]:
        """Canonical paths ``node`` reports reading (``[]`` when it has
        no ``used_files`` or the call raises)."""
        used = getattr(node, "used_files", None)
        if not callable(used):
            return []
        try:
            return [canonical_path(path) for _label, path in used()]
        except Exception:  # noqa: BLE001 -- the walk must be total
            return []

    @staticmethod
    def _watches_any(node: Node, wanted: set[str]) -> bool:
        """True when ``node`` reports a watched folder
        (``watched_directory()``) containing any canonical path in
        ``wanted`` (False when it has none or the call raises)."""
        watched = getattr(node, "watched_directory", None)
        if not callable(watched):
            return False
        try:
            folder = watched()
        except Exception:  # noqa: BLE001 -- the walk must be total
            return False
        if not folder:
            return False
        prefix = folder.rstrip(os.sep) + os.sep
        return any(path.startswith(prefix) for path in wanted)

    def files_read_upstream(self, node_id: int) -> dict[str, str]:
        """Canonical path -> node title for every file read by a node
        upstream of ``node_id`` (the node itself excluded) -- an
        exporter's self-overwrite guard.  When several nodes report the
        same file, a generator (the node whose engine holds the file) is
        named ahead of the materializers reading through it.

        Raises
        ------
        ValidationError
            If ``node_id`` is unknown.
        """
        self._require(node_id)
        mapping: dict[str, str] = {}
        upstream = [self._nodes[nid] for nid in sorted(self.ancestors(node_id))]
        upstream.sort(key=lambda node: not isinstance(node, GeneratorNode))
        for node in upstream:
            for path in self._used_paths(node):
                mapping.setdefault(path, node.title)
        return mapping

    def files_changed(self, paths: Iterable[str | os.PathLike[str]]) -> tuple[int, ...]:
        """Invalidate the nodes reading any of ``paths``; return their
        ids in graph order.

        For files on disk replaced after an export: generators rebuild
        their engine at the next access (closing the handle to the old
        inode) and descendants follow by the ordinary dirty walk; other
        readers are marked dirty.  A directory or cache reader that
        has read nothing yet is hit too when it watches a folder
        containing one of ``paths``.  Fires :attr:`on_dirtied`, so in the
        app it runs on the GUI thread.
        """
        wanted = {canonical_path(p) for p in paths}
        hits = [
            node
            for node in self.nodes()
            if wanted.intersection(self._used_paths(node))
            or self._watches_any(node, wanted)
        ]
        for node in hits:
            if isinstance(node, GeneratorNode):
                self.identity_dirty(node.id)
            else:
                self.mark_dirty(node.id)
        return tuple(node.id for node in hits)

    def try_refresh_domains(self, node_id: int) -> bool:
        """Best-effort, Qt-free domain refresh outside an evaluation
        pass (selection-time interface refresh, SCHEMA "Invalidation
        and evaluation").

        For each connected input, offers the producer's
        ``cached_payload`` when it has one, or -- when the producer is
        a :class:`~.nodes.abc.GeneratorNode` -- its live engine handle,
        peeked (never built: "selection is never a demand") --
        available only when the engine is already built and not
        pending an identity-dirty rebuild.  A ``multi`` port's inputs
        collect into a list, in edge order, exactly like the evaluation
        pass (:meth:`_gather_inputs`).  ``node_id``'s
        ``refresh_domains`` runs, and the domains-stale flag clears,
        only when *every* connected input resolved this way; otherwise
        the flag stays set so the pane's narrowing note keeps applying.

        This is typically called from a Qt selection slot
        (``GraphEditingController._on_selection``), so it must never
        raise: a node's own ``refresh_domains`` is arbitrary node code
        -- its failure is swallowed, the domains stay stale, and the
        pane's narrowing note keeps applying.

        Returns
        -------
        bool
            True when the domains were refreshed.

        Raises
        ------
        ValidationError
            If ``node_id`` is unknown.
        """
        node = self._require(node_id)

        def _peek(src_id: int) -> tuple[bool, Any]:
            producer = self._nodes[src_id]
            if producer.has_cache:
                return True, producer.cached_payload
            if isinstance(producer, GeneratorNode):
                engine = producer._engine  # peek: never builds
                if producer.identity_dirty or engine is None or not engine.built:
                    return False, None
                return True, engine
            return False, None

        try:
            inputs, blocked = self._gather_inputs(node_id, _peek)
            if blocked:
                return False
            inputs = node.coerce_inputs(inputs)
            inputs = adapt_inputs(node, inputs)
            inputs = node.apply_param_ports(inputs)
            node.refresh_domains(inputs)
        except Exception:  # noqa: BLE001 -- best-effort, stays stale
            return False
        self._stale_domains.discard(node_id)
        return True

    def domains_stale(self, node_id: int) -> bool:
        """True while the node's derived parameter domains are stale."""
        return node_id in self._stale_domains

    # -- input-kind notification (SCHEMA § Plot relevance) ------------------

    def _port_kinds(self, dst: int, port: str) -> tuple[Kind, ...] | None:
        """The order-preserving union of every current producer's
        kind(s) into ``(dst, port)`` -- an event edge contributes its
        event's candidate kinds, a data edge its source's ``output_kinds()``;
        ``None`` when ``port`` has no producer at all.  Component is
        ignored: every producer into ``port``, of any component, counts
        (a ``multi`` port's union keeps every remaining kind as edges
        connect/disconnect)."""
        seen: list[Kind] = []
        seen_set: set[Kind] = set()
        found = False
        for edge in self.producers(dst):
            if edge.port != port:
                continue
            found = True
            src_node = self._nodes.get(edge.src)
            if src_node is None:
                continue
            if edge.src_port is not None:
                event = src_node.events.get(edge.src_port)
                candidates: tuple[Kind, ...] = (
                    event.candidates() if event is not None else ()
                )
            else:
                candidates = src_node.output_kinds()
            for kind in candidates:
                if kind not in seen_set:
                    seen_set.add(kind)
                    seen.append(kind)
        if not found:
            return None
        return tuple(seen)

    def _release_shadows(self, dst: int, port: str) -> None:
        """Re-enable the params ``port`` shadows once it has no producer
        left -- the disconnect / remove_node counterpart of the
        ``params.disable`` in :meth:`connect` (SCHEMA, Parameter
        shadowing).  A port still fed by another edge (a ``multi``
        port) keeps its shadowing.

        A drive port (``port_obj.drives`` set) additionally clears its
        parameter's wired value (SCHEMA § parameter ports) -- covers
        both disconnect and :meth:`remove_node` (the producer's removal
        walks every former consumer edge through here)."""
        node = self._nodes.get(dst)
        if node is None:
            return
        port_obj = node.inputs.get(port)
        if port_obj is None:
            return
        still_fed = any(edge.port == port for edge in self.producers(dst))
        if still_fed:
            return
        if port_obj.shadows:
            node.params.enable(port_obj.shadows)
        if port_obj.drives is not None:
            node.params[port_obj.drives].clear_wired()

    def _notify_input_kinds(self, dst: int, port: str) -> None:
        """Call ``dst.on_input_kinds(port, ...)`` with the current
        :meth:`_port_kinds` union -- the connect/disconnect/remove_node
        notification point (SCHEMA § Plot relevance).

        Also syncs a ``multi`` port's :attr:`~.nodes.abc.Port.components`
        (the Plotter's ``scene``) to the current producer edges' own
        ``component`` values, in the same order
        :meth:`_gather_inputs` hands the node its payload list -- kept
        current on every call here, regardless of whether
        ``on_input_kinds`` itself does anything with it.
        """
        node = self._nodes.get(dst)
        if node is None:
            return
        port_obj = node.inputs.get(port)
        if port_obj is not None and port_obj.multi:
            port_obj.components = tuple(
                edge.component for edge in self.producers(dst) if edge.port == port
            )
        node.on_input_kinds(port, self._port_kinds(dst, port))

    # -- topology helpers --------------------------------------------------

    def consumers(self, node_id: int) -> list[DataEdge]:
        """The data edges out of ``node_id`` (event edges included).

        Two component edges into the same consumer count as two
        entries here; :meth:`fan_out` is the de-duplicated, event-
        excluded count the caching trigger actually wants.
        """
        return list(self._out.get(node_id, ()))

    def producers(self, node_id: int) -> list[DataEdge]:
        """The data edges into ``node_id``."""
        return list(self._in.get(node_id, ()))

    def visible_inputs(self, node_id: int) -> tuple[str, ...]:
        """The input port names ``node_id`` shows (card, group boundary,
        pane), in ``inputs`` order: every non-quiet input, plus each
        quiet port that is pinned, has a producer edge, or is named by
        :meth:`~_pva.base.nodes.abc.Node.visible_ports`.  Presentation
        only -- a hidden quiet port is still in ``node.inputs`` and
        remains connectable."""
        node = self._require(node_id)
        relevant = node.visible_ports() or ()
        fed = {edge.port for edge in self._in.get(node_id, ())}
        return tuple(
            name
            for name, port in node.inputs.items()
            if not port.quiet
            or node.is_exposed(name)
            or name in fed
            or name in relevant
        )

    def fan_out(self, node_id: int) -> int:
        """The node's downstream **consumer** count (SCHEMA, "Caching
        policy" trigger 1: "more than one downstream consumer").

        Distinct destination nodes over data edges only -- an event
        edge carries no caching weight (Rule 3: it is a source, not a
        computation) and two component edges into the same consumer
        count once, unlike :meth:`consumers`.
        """
        return len(
            {edge.dst for edge in self._out.get(node_id, ()) if edge.src_port is None}
        )

    def descendants(self, node_id: int, *, through_events: bool = False) -> set[int]:
        """All transitive downstream ids (exclusive).

        Data edges only by default (Rule 3's acyclicity reachability,
        the removal cascade); ``through_events=True`` additionally
        follows event edges, so a loop's members (a Plotter and its
        event-fed pipeline) are reachable from one another too.
        """
        return self._reach(node_id, downstream=True, through_events=through_events)

    def ancestors(self, node_id: int) -> set[int]:
        """All transitive upstream ids over data edges (exclusive)."""
        return self._reach(node_id, downstream=False)

    def data_edges(self) -> tuple[DataEdge, ...]:
        """A snapshot view of all data edges."""
        return tuple(self._data_edges)

    def last_timing(self, node_id: int) -> float | None:
        """The node's last evaluation duration (seconds), or None."""
        return self._timings.get(node_id)

    # -- evaluation (the demand-driven pull pass) --------------------------

    def evaluate(
        self,
        roots: Iterable[int],
        *,
        cancel: Callable[[], bool] | None = None,
        on_payload: Callable[[int, object], None] | None = None,
        on_node_start: Callable[[int], None] | None = None,
    ) -> PassResult:
        """Run one demand-driven evaluation pass from ``roots``.

        Depth-first upstream resolution from each demand root, per
        SCHEMA "Invalidation and evaluation": within the pass every node
        evaluates at most once (per-pass memoization); a dirty node
        recomputes from its inputs and is marked clean; a clean cached
        node returns its stored payload; a clean uncached node
        recomputes.  The ``inputs`` dict maps port name -> whole
        upstream payload, except that a component edge into a port that
        does not resolve the selection itself delivers just that
        component (:meth:`_gather_inputs`); unconnected optional ports are
        simply absent.  A generator's payload is its engine handle --
        that is what its consumers (materializers, engine-composing
        generators) receive.

        After each computation the payload is stored or dropped per
        :func:`should_cache` (fan-out, this timing, the live
        ``cache.threshold``), and the timing is recorded
        (:meth:`last_timing`).  A node whose domains are stale gets
        ``refresh_domains(inputs)`` before evaluating, then the flag is
        cleared.

        Failure: any exception from ``node.evaluate`` marks the node's
        error (error implies dirty -- ``Node.mark_error``), is recorded
        in ``failed``, and every demanded dependent is skipped this
        pass (``skipped``); independent branches continue.  Nothing is
        logged -- the caller reads the :class:`PassResult`.

        Cancellation: ``cancel()`` is checked between nodes (before
        each evaluate call); when it returns True the pass stops
        starting new nodes and returns with ``canceled=True`` --
        completed nodes keep their cleared flags and payloads
        (supersede semantics).

        Parameters
        ----------
        roots : iterable of int
            The demand-root node ids (a visible Plot, an evaluate-now
            press, ...).  A clean cached root simply reports its payload
            in ``root_payloads``.
        cancel : callable, optional
            Zero-argument cancellation check, polled between nodes.
        on_payload : callable, optional
            Pure observation hook ``on_payload(node_id, payload)``,
            invoked once per node whose ``evaluate()`` actually ran this
            pass -- after the node is marked clean and recorded in
            ``evaluated``, before the cache decision, so it fires
            whether or not the payload ends up cached.  Not invoked for
            cache hits, per-pass memo hits, failures, or cancellation
            returns.  Base stays payload-agnostic: it never inspects or
            summarizes the payload, only forwards it.  The callback
            must not raise -- this is a documented contract, not
            enforced here (the caller's closure must be total).
        on_node_start : callable, optional
            Observation hook ``on_node_start(node_id)``, invoked on the
            evaluating thread right after the cancellation checkpoint
            and immediately before a node's computation begins, so only a
            node that is actually about to compute reports (never a
            cache hit, memo hit, or a skipped, blocked, or awaiting
            node).  It must be cheap; an exception it raises propagates
            out of :meth:`evaluate` like ``on_payload``'s.

        Returns
        -------
        PassResult
            The pass outcome.

        Raises
        ------
        ValidationError
            If a root id is unknown.
        """
        result = PassResult()
        memo: dict[int, Any] = {}
        unavailable: set[int] = set()  # failed or skipped this pass
        in_progress: set[int] = set()  # defensive: a data-edge cycle guard
        threshold = float(get_settings().get("cache.threshold"))

        def resolve(nid: int) -> tuple[bool, Any]:
            """Resolve one node; returns (available, payload)."""
            if result.canceled:
                return False, None
            if nid in memo:
                return True, memo[nid]
            if nid in unavailable:
                return False, None
            if nid in in_progress:
                raise TopologyError(
                    f"cycle detected while resolving node {nid} -- "
                    "this should never happen (Rule 3 forbids data-edge "
                    "cycles at connect time)"
                )
            in_progress.add(nid)
            try:
                node = self._nodes[nid]
                # A clean cached node returns its payload *before* any
                # upstream pull -- the walk stops at the nearest cached
                # ancestor (SCHEMA, "Caching policy"), so nothing above
                # it is touched, recomputed, or glows.
                if not node.dirty and node.has_cache:
                    payload = node.cached_payload
                    memo[nid] = payload
                    return True, payload
                # Depth-first upstream resolution, shared with
                # try_refresh_domains: an event-edge input
                # reads the source's last-fired event payload instead of
                # resolving it (event edges are sources, never
                # recursed); an unfired event blocks with no error
                # ("awaiting event") -- distinct from a data
                # producer that is unavailable because it (or an
                # ancestor) failed or was skipped.  A multi port's
                # payloads collect into a list, in edge order.
                try:
                    inputs, blocked = self._gather_inputs(nid, resolve)
                except EvaluationError as exc:
                    # A component edge whose extraction fails fails
                    # this node, never the pass.
                    node.mark_error(str(exc))
                    result.failed[nid] = str(exc)
                    unavailable.add(nid)
                    return False, None
                if result.canceled:
                    return False, None
                if blocked == "awaiting":
                    unavailable.add(nid)
                    result.awaiting.append(nid)
                    return False, None
                if blocked == "skipped":
                    unavailable.add(nid)
                    result.skipped.append(nid)
                    return False, None
                # Cancellation checkpoint between nodes.
                if cancel is not None and cancel():
                    result.canceled = True
                    return False, None
                if on_node_start is not None:
                    on_node_start(nid)
                start = time.perf_counter()
                try:
                    # Implicit mesh-demotion seam (SCHEMA §
                    # dataset(mesh)): a mesh-native node overrides
                    # coerce_inputs to identity; every other node sees
                    # mesh inputs already demoted to their array form,
                    # for both the interface refresh below and
                    # evaluate() itself.  The adapter step follows
                    # (:func:`~_pva.base.adapters.adapt_inputs`): a
                    # payload the port does not accept as-is becomes
                    # the array/number it can take, or fails the node
                    # naming the port.
                    inputs = node.coerce_inputs(inputs)
                    inputs = adapt_inputs(node, inputs)
                    # Drive-port conversion (SCHEMA § parameter ports)
                    # runs inside this same try: a bad payload fails the
                    # node exactly like any other evaluate-time error.
                    inputs = node.apply_param_ports(inputs)
                    # Interface refresh before evaluating.
                    if nid in self._stale_domains:
                        node.refresh_domains(inputs)
                        self._stale_domains.discard(nid)
                    with evaluation_scope(cancel):
                        payload = node.evaluate(inputs)
                except EvaluationCancelled:
                    # Superseded mid-node: the node stays dirty and is
                    # neither an error nor an evaluated node.
                    result.canceled = True
                    return False, None
                except Exception as exc:  # noqa: BLE001 -- failure semantics
                    node.mark_error(str(exc))
                    result.failed[nid] = str(exc)
                    unavailable.add(nid)
                    return False, None
                elapsed = time.perf_counter() - start
                node.mark_clean()
                self._timings[nid] = elapsed
                result.timings[nid] = elapsed
                result.evaluated.append(nid)
                memo[nid] = payload
                if on_payload is not None:
                    on_payload(nid, payload)
                if should_cache(node, self.fan_out(nid), elapsed, threshold):
                    node.store_cache(payload)
                else:
                    node.clear_cache()
                return True, payload
            finally:
                in_progress.discard(nid)

        for root in roots:
            self._require(root)
            if result.canceled:
                break
            ok, payload = resolve(root)
            if ok:
                result.root_payloads[root] = payload
        return result

    # -- internals ---------------------------------------------------------

    def _require(self, node_id: int) -> Node:
        node = self._nodes.get(node_id)
        if node is None:
            raise ValidationError(f"no node with id {node_id} in the graph")
        return node

    def _gather_inputs(
        self,
        node_id: int,
        resolve_fn: Callable[[int], tuple[bool, Any]],
    ) -> tuple[dict[str, Any], str | None]:
        """Collect one node's ``evaluate`` / ``refresh_domains`` inputs
        (shared by :meth:`evaluate`'s pass and
        :meth:`try_refresh_domains`).

        An event-edge producer is always read via this edge's own
        last-delivered payload (``self._event_deliveries``) -- never
        through ``resolve_fn``; event edges are sources, not
        computations); a data-edge producer is resolved through
        ``resolve_fn``.  A ``multi`` port's payloads
        always collect into a **list**, in edge order, on both callers
        -- the two previously delivered different shapes for the same
        port.

        Parameters
        ----------
        node_id : int
            The node whose inputs to gather.
        resolve_fn : callable
            ``resolve_fn(src_id) -> (available, payload)`` for a data
            producer.

        A component edge into a non-``multi`` port that does not resolve
        the selection itself (``Port.resolves_component``) delivers just
        that component, extracted as an `Array`
        (:func:`~_pva.base.adapters.component_array`); every other edge
        delivers the whole payload.

        Returns
        -------
        (inputs, blocked) : (dict, str or None)
            ``inputs`` maps port name to payload (or, on a ``multi``
            port, the list of payloads collected so far); ``blocked``
            is ``None`` when every connected input resolved, else
            ``"awaiting"`` (an event input has not fired yet) or
            ``"skipped"`` (``resolve_fn`` reported a data producer
            unavailable) -- ``inputs`` is incomplete and must be
            discarded in either case.

        Raises
        ------
        EvaluationError
            When a component edge's extraction fails (a stale component
            name, a mesh that cannot demote).
        """
        node = self._nodes[node_id]
        inputs: dict[str, Any] = {}
        for edge in self.producers(node_id):
            if edge.src_port is not None:
                if edge not in self._event_deliveries:
                    return inputs, "awaiting"
                payload = self._event_deliveries[edge]
            else:
                ok, payload = resolve_fn(edge.src)
                if not ok:
                    return inputs, "skipped"
            port_obj = node.inputs.get(edge.port)
            if port_obj is not None and port_obj.multi:
                inputs.setdefault(edge.port, []).append(payload)
                continue
            if (
                edge.component is not None
                and edge.src_port is None
                and port_obj is not None
                and not port_obj.resolves_component
                and isinstance(payload, (GridDataset, StackDataset, MeshDataset))
            ):
                payload = component_array(payload, edge.component)
            inputs[edge.port] = payload
        return inputs, None

    def _node_changed(self, node: Node, param: Parameter) -> None:
        """The subscribed ``Node.on_changed`` hook: edit-time dirtying.

        A class with ``dirties_on_edit = False`` (render-only edits,
        SCHEMA "Non-events") skips the dirty walk entirely; the
        :attr:`on_dirtied` observation hook still fires for the edited
        node so observers can redraw.
        """
        if node.id not in self._nodes:
            return
        if not type(node).dirties_on_edit:
            if self.on_dirtied is not None:
                self.on_dirtied(node.id)
            return
        self.mark_dirty(node.id)

    def _node_event(
        self,
        node: Node,
        name: str,
        payload: Any,
        targets: frozenset[int] | None = None,
    ) -> None:
        """The subscribed ``Node.on_event`` hook: an event firing
        records a **per-edge** delivery (chorded pickers) and dirties
        only its own consumers (not the firing node itself,
        which never dirties -- a Plotter's ``mark_dirty`` is a no-op
        state-wise, and a firing is not "this node's payload changed").
        Each walk then proceeds transitively over data edges, exactly
        like any other dirty walk.

        ``targets`` (``None`` delivers to every consumer, exactly as
        before chords existed) narrows delivery to a specific set of
        consumer node ids -- a chord-1 holder's edge is left untouched
        (and not re-dirtied) by a chord-2 firing, so it never later
        passes through a stale, never-delivered-this-firing payload."""
        if node.id not in self._nodes:
            return
        for edge in self._out.get(node.id, ()):
            if edge.src_port == name and (targets is None or edge.dst in targets):
                self._event_deliveries[edge] = payload
                self.mark_dirty(edge.dst)

    def _reach(
        self, node_id: int, *, downstream: bool, through_events: bool = False
    ) -> set[int]:
        self._require(node_id)
        seen: set[int] = set()
        stack = [node_id]
        index = self._out if downstream else self._in
        while stack:
            nid = stack.pop()
            for edge in index.get(nid, ()):
                if not through_events and edge.src_port is not None:
                    continue
                nxt = edge.dst if downstream else edge.src
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        seen.discard(node_id)
        return seen
