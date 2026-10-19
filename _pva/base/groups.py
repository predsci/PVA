"""Groups: named, possibly-collapsed member sets over the flat graph,
nestable into a tree via :attr:`Group.parent` (SCHEMA, "Groups").

A :class:`Group` is a plain overlay -- membership only, no topology of
its own.  Members stay ordinary nodes in :class:`~.graph.Graph`; the
engine, dirtiness, demand roots, and Rule 2 currency checks are all
untouched.  Nesting is a tree over the group id space: a group's
:attr:`~Group.members` are its *direct* node members, and its children
are the other groups whose :attr:`~Group.parent` names this group's id
(``Graph.children_of``) -- every group keeps at least one of
``members`` / children non-empty (a group with neither is deleted, see
``Graph.remove_group`` / ``Graph.remove_node``'s cascade).  What a
*collapsed* group's card exposes as boundary ports is derived, never
stored: :func:`boundary_ports` walks the group's **transitive** member
set (``Graph.all_members``) against the live graph on demand -- a
collapsed card hides everything nested inside it, however deep.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .graph import Graph
from .nodes.abc import INPUT_SIDES, OUTPUT_SIDES

__all__ = [
    "Group",
    "BoundaryPorts",
    "boundary_ports",
    "check_group_port_sides",
    "port_label",
    "whole_groups",
]


def check_group_port_sides(input_side: str, output_side: str) -> None:
    """Validate a group's boundary-port sides (mirrors ``Node.
    set_port_sides``'s own check).

    Raises
    ------
    ValueError
        If either side is not one of :data:`~_pva.base.nodes.abc.
        INPUT_SIDES` / :data:`~_pva.base.nodes.abc.OUTPUT_SIDES`.
    """
    if input_side not in INPUT_SIDES:
        raise ValueError(f"input_side must be one of {INPUT_SIDES}; got {input_side!r}")
    if output_side not in OUTPUT_SIDES:
        raise ValueError(
            f"output_side must be one of {OUTPUT_SIDES}; got {output_side!r}"
        )


@dataclass(slots=True)
class Group:
    """One named, possibly-collapsed member set, nestable via
    :attr:`parent`.

    Parameters
    ----------
    id : int
        The group's id, unique within its owning :class:`~.graph.Graph`
        (a separate id space from node ids).
    name : str
        The editable display name.
    members : frozenset of int
        The *direct* member node ids -- a node nested inside a child
        group is not repeated here.  Disjoint from every other group's
        direct members in the same graph.
    collapsed : bool, optional
        Whether the group renders as a collapsed card (default) or an
        expanded box.
    parent : int or None, optional
        The enclosing group's id, or ``None`` at the top level
        (SCHEMA, "Groups": the tree rule).  Read-write here (the
        ``Graph`` mutates it directly on nest/ungroup/remove); the
        model layer (``models/group.py``) exposes it read-only.
    input_side, output_side : str, optional
        The collapsed card's own boundary-port placement sides
        (default ``"left"``/``"right"``, like a node's own port
        sides) -- validated on construction by
        :func:`check_group_port_sides`.
    """

    id: int
    name: str
    members: frozenset[int]
    collapsed: bool = False
    parent: int | None = None
    input_side: str = "left"
    output_side: str = "right"

    def __post_init__(self) -> None:
        check_group_port_sides(self.input_side, self.output_side)


@dataclass(frozen=True, slots=True)
class BoundaryPorts:
    """A collapsed group card's boundary ports, derived from the live
    graph (never stored).

    Attributes
    ----------
    inputs : tuple of (int, str)
        ``(member_id, port_name)`` pairs: every member input port that
        is unconnected or fed from outside the group -- a port fed
        only by producers inside the group is fully wired internally
        and stays hidden.
    outputs : tuple of (int, None or str)
        ``(member_id, None)`` for a member's main output (present
        when the member has an output kind and either has no consumer
        inside the group or has any consumer outside it -- a leaf with
        no consumers at all counts as "no consumer inside"), or
        ``(member_id, event_name)`` for one of the member's event
        ports (present only when that event has a consumer outside the
        group).
    """

    inputs: tuple[tuple[int, str], ...]
    outputs: tuple[tuple[int, str | None], ...]


def boundary_ports(graph: Graph, group: Group) -> BoundaryPorts:
    """The collapsed-card boundary ports for ``group``, derived from
    ``graph`` (pure -- mutates nothing).

    Walks ``group``'s **transitive** member set (``Graph.all_members``)
    -- a collapsed card stands in for everything nested inside it,
    however deep, so its boundary spans the whole subtree, not just
    its direct members.  See :class:`BoundaryPorts` for the exact
    inclusion rule.  Members are walked in sorted-id order, and within
    a member, inputs in declaration order and events in declaration
    order, so the result (and therefore the card's port layout) is
    deterministic.
    """
    members = graph.all_members(group.id)
    inputs: list[tuple[int, str]] = []
    outputs: list[tuple[int, str | None]] = []
    for member_id in sorted(members):
        node = graph.node(member_id)
        for port_name in graph.visible_inputs(member_id):
            producers = [
                edge for edge in graph.producers(member_id) if edge.port == port_name
            ]
            if not producers:
                # An unconnected, unexposed catalog port never appears
                # here at all: it is simply absent from ``node.inputs``
                # until the user presses ⊕, and a quiet port stays out
                # of ``visible_inputs`` until it is relevant or pinned.
                # An *exposed* port with no producer is included like
                # any other unconnected fixed port -- the user
                # deliberately added it and may want to wire it from
                # outside the group.
                inputs.append((member_id, port_name))
            elif any(edge.src not in members for edge in producers):
                inputs.append((member_id, port_name))
        if node.output_kind() is not None:
            consumers = [
                edge for edge in graph.consumers(member_id) if edge.src_port is None
            ]
            inside = any(edge.dst in members for edge in consumers)
            outside = any(edge.dst not in members for edge in consumers)
            if not inside or outside:
                outputs.append((member_id, None))
        for event_name in node.events:
            event_consumers = [
                edge
                for edge in graph.consumers(member_id)
                if edge.src_port == event_name
            ]
            if any(edge.dst not in members for edge in event_consumers):
                outputs.append((member_id, event_name))
    return BoundaryPorts(inputs=tuple(inputs), outputs=tuple(outputs))


def port_label(title: str, port: str) -> str:
    """The boundary-port label shown on a collapsed group's card:
    ``"<member title> · <port>"``."""
    return f"{title} · {port}"


def whole_groups(graph: Graph, ids: Iterable[int]) -> set[int]:
    """Every group (at any depth) whose *transitive* member set
    (``Graph.all_members``) is entirely contained in ``ids``.

    Walks each of ``ids``' own group and every ancestor of it (SCHEMA,
    "Groups": nesting) -- a selection spanning a whole nested subtree
    reports every level of it, not just the outermost, so a caller
    (template saving, copy) can act on the whole tree rather than just
    its top.  Shared by :func:`~_pva.base.templates.template_from_graph`
    and :meth:`~_pva.controllers.editing.GraphEditingController.
    whole_groups` (the controller delegates here).
    """
    id_set = set(ids)
    candidates: set[int] = set()
    for node_id in id_set:
        if node_id not in graph:
            continue
        group = graph.group_of(node_id)
        if group is None:
            continue
        candidates.add(group.id)
        candidates.update(graph.ancestors_of_group(group.id))
    return {gid for gid in candidates if graph.all_members(gid) <= id_set}
