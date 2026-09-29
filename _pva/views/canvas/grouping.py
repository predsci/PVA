"""Pure, Qt-free geometry and ownership helpers for the canvas group
items (SCHEMA, "Groups").

Kept separate from :mod:`.group_item` (which does the Qt painting/
interaction) so the ownership bookkeeping and layout math the scene and
:class:`~.group_item.GroupCardItem` / :class:`~.group_item.
GroupBoxItem` need are headless-testable, mirroring the ``menu_tree`` /
``action_enablement`` pure-function split elsewhere in the views layer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ...base.groups import BoundaryPorts, Group, check_group_port_sides

__all__ = [
    "collapsed_owner_map",
    "hidden_group_ids",
    "edge_hidden",
    "card_origin",
    "group_frame",
    "expand_selection",
    "card_selected",
    "context_selection",
    "CardLayout",
    "card_layout",
    "unique_output_count",
]


def _ancestor_chain(group_id: int, by_id: Mapping[int, Group]) -> list[int]:
    """``group_id``'s ancestor chain, innermost (itself) first, stopping
    at the first parent id not present in ``by_id`` (defensive: the
    caller always passes a self-consistent group snapshot)."""
    chain = [group_id]
    parent = by_id[group_id].parent
    while parent is not None and parent in by_id:
        chain.append(parent)
        parent = by_id[parent].parent
    return chain


def collapsed_owner_map(groups: Iterable[Group]) -> dict[int, int]:
    """``{direct member id: outermost collapsed ancestor group id}``.

    A node whose own group chain (its direct group, then every
    ancestor) includes at least one collapsed group is owned by the
    **outermost** one (SCHEMA, "Groups": a collapsed card stands in for
    everything nested inside it, however deep, and when more than one
    ancestor is collapsed the outermost wins -- mirrors ``Graph.
    visible_owner``, computed here from a plain ``Group`` snapshot
    instead of a live graph).  A node whose chain has no collapsed
    group at all is absent (it draws as an ordinary, visible item).
    """
    by_id = {g.id: g for g in groups}
    owner: dict[int, int] = {}
    for group in by_id.values():
        chain = _ancestor_chain(group.id, by_id)  # innermost first
        outer_collapsed: int | None = None
        for gid in reversed(chain):  # outermost first
            if by_id[gid].collapsed:
                outer_collapsed = gid
                break
        if outer_collapsed is None:
            continue
        for member in group.members:
            owner[member] = outer_collapsed
    return owner


def hidden_group_ids(groups: Iterable[Group]) -> set[int]:
    """Group ids with a collapsed **proper** ancestor -- no card or box
    is drawn for them at all (SCHEMA, "Groups": everything nested
    inside a collapsed group is absorbed into its card, group items
    included).  A collapsed group itself still draws its own card --
    only its descendants are hidden."""
    by_id = {g.id: g for g in groups}
    hidden: set[int] = set()
    for group in by_id.values():
        for ancestor_id in _ancestor_chain(group.id, by_id)[1:]:  # proper only
            if by_id[ancestor_id].collapsed:
                hidden.add(group.id)
                break
    return hidden


def edge_hidden(src: int, dst: int, owner: Mapping[int, int]) -> bool:
    """True when ``src`` and ``dst`` are both hidden inside the *same*
    collapsed group -- a fully internal edge, drawn nowhere (its
    endpoints are absorbed into the card)."""
    src_owner = owner.get(src)
    dst_owner = owner.get(dst)
    return src_owner is not None and src_owner == dst_owner


def card_origin(
    positions: Iterable[tuple[float, float]],
) -> tuple[float, float]:
    """A collapsed card's derived position: ``(min x, min y)`` of its
    members' positions (SCHEMA, "Groups": never stored, always
    derived).  ``(0.0, 0.0)`` for an empty iterable (never occurs for a
    real group -- size >= 1 -- but keeps this total)."""
    xs: list[float] = []
    ys: list[float] = []
    for x, y in positions:
        xs.append(x)
        ys.append(y)
    if not xs:
        return (0.0, 0.0)
    return (min(xs), min(ys))


def group_frame(
    rects: Iterable[tuple[float, float, float, float]],
    pad: float,
    title_h: float,
) -> tuple[float, float, float, float]:
    """An expanded group box's frame: the union of ``rects`` (each a
    member's ``(x, y, w, h)`` scene bounding rect), padded by ``pad``
    on every side, with ``title_h`` added above for the title band.

    Returns
    -------
    (x, y, w, h)
        ``(0.0, 0.0, 0.0, 0.0)`` for an empty ``rects`` (never occurs
        for a real group).
    """
    rects = list(rects)
    if not rects:
        return (0.0, 0.0, 0.0, 0.0)
    min_x = min(r[0] for r in rects)
    min_y = min(r[1] for r in rects)
    max_x = max(r[0] + r[2] for r in rects)
    max_y = max(r[1] + r[3] for r in rects)
    x = min_x - pad
    y = min_y - pad - title_h
    width = (max_x - min_x) + 2 * pad
    height = (max_y - min_y) + 2 * pad + title_h
    return (x, y, width, height)


def expand_selection(
    ids: Iterable[int], card_groups: Mapping[int, frozenset[int]]
) -> set[int]:
    """Expand a raw Qt-selection id set through collapsed-card
    membership: an id naming a collapsed group's card
    (``card_groups``, ``{group id: members}``) expands to its full
    member set; an ordinary node id passes through unchanged.

    Used for the Qt -> model selection direction: selecting a card
    (whose item reports its owning group's id) selects every member
    (SCHEMA, "Groups").
    """
    expanded: set[int] = set()
    for node_id in ids:
        members = card_groups.get(node_id)
        if members is not None:
            expanded |= set(members)
        else:
            expanded.add(node_id)
    return expanded


def card_selected(members: Iterable[int], selection: Iterable[int]) -> bool:
    """True iff any of ``members`` is in ``selection`` -- the model ->
    Qt selection direction: a card selects when any of its (hidden)
    members is selected in the model."""
    selection_set = set(selection)
    return any(member in selection_set for member in members)


@dataclass(frozen=True, slots=True)
class CardLayout:
    """A collapsed card's derived geometry (SCHEMA, "Groups"): overall
    size and each boundary port dot's card-local ``(x, y)`` position
    (title band at the top-left origin) -- the card's own boundary
    ports may sit on any of the four sides, per its ``input_side`` /
    ``output_side`` (mirrors a node card's own per-side ports,
    :func:`~.card_layout.port_positions`)."""

    width: float
    height: float
    input_pos: tuple[tuple[float, float], ...]
    output_pos: tuple[tuple[float, float], ...]


def unique_output_count(outputs: Iterable[tuple[int, str | None]]) -> int:
    """The number of **rendered** output rows for ``boundary.outputs``:
    a member's main output (``port is None``) is always its
    own row, but every one of a member's *event* boundary outputs
    (``port`` an event name) shares one row -- the card draws a single
    ``events`` dot per Plotter member, not one per consumed-outside
    event name (:meth:`~.group_item.GroupCardItem._build_ports`)."""
    seen_event_members: set[int] = set()
    count = 0
    for member_id, port in outputs:
        if port is None:
            count += 1
        elif member_id not in seen_event_members:
            seen_event_members.add(member_id)
            count += 1
    return count


def card_layout(
    boundary: BoundaryPorts,
    metrics: Mapping[str, float],
    *,
    input_side: str = "left",
    output_side: str = "right",
) -> CardLayout:
    """The collapsed card's geometry for ``boundary``'s port counts,
    placed on the card's own ``input_side`` / ``output_side`` (a
    group's boundary ports sit on the card's own sides, independent of
    any member's own port sides), reading sizes live from ``metrics``
    (``METRICS``, call time -- a stylesheet override changes card
    spacing along with everything else).  ``n_out`` counts *rendered*
    rows (:func:`unique_output_count`) -- a member's several
    event boundary outputs collapse to the one ``events`` dot the card
    actually draws.

    Mirrors :func:`~.card_layout.port_positions`'s per-side placement
    for a node card's own ports, generalized to more than one output
    dot:

    - **left/right**: dots spread vertically over the port body, at
      ``x = 0`` (left) or ``x = width`` (right); a side with ``<= 1``
      dot centers it (``title_h + body_h / 2``), else
      ``title_h + port_slot / 2 + k * port_slot`` for the ``k``-th dot
      on that side.
    - **top/bottom**: dots spread horizontally, centerc on
      ``width / 2``, at ``y = 0`` (top) or ``y = height`` (bottom),
      with spacing ``min(port_slot, (width - 2 * pad) / n)`` (``n`` =
      the side's own dot count) so a busy side still fits the card's
      width.
    - When inputs and outputs share a side, the inputs come first (in
      their declared order), the outputs last.
    - The card's body height counts only the left/right rows (a
      top/bottom side never grows the card taller -- its dots simply
      spread across the fixed top/bottom edge).

    Raises
    ------
    ValueError
        If ``input_side`` or ``output_side`` is not a legal side
        (:func:`~_pva.base.groups.check_group_port_sides`).
    """
    check_group_port_sides(input_side, output_side)
    n_in = len(boundary.inputs)
    n_out = unique_output_count(boundary.outputs)
    slot = float(metrics["port_slot"])
    title_h = float(metrics["title_h"])
    body_min_h = float(metrics["body_min_h"])
    pad = float(metrics["pad"])
    width = float(metrics["group_card_width"])

    sides: dict[str, list[tuple[bool, int]]] = {
        "left": [],
        "top": [],
        "right": [],
        "bottom": [],
    }
    for i in range(n_in):
        sides[input_side].append((False, i))
    for i in range(n_out):
        sides[output_side].append((True, i))

    rows = max(len(sides["left"]), len(sides["right"]), 1)
    body_h = max(body_min_h, rows * slot)
    height = title_h + body_h

    input_pos: list[tuple[float, float] | None] = [None] * n_in
    output_pos: list[tuple[float, float] | None] = [None] * n_out

    for side, entries in sides.items():
        n = len(entries)
        if n == 0:
            continue
        if side in ("left", "right"):
            x = 0.0 if side == "left" else width
            for k, (is_output, i) in enumerate(entries):
                y = title_h + body_h / 2 if n <= 1 else title_h + slot / 2 + k * slot
                (output_pos if is_output else input_pos)[i] = (x, y)
        else:  # top or bottom
            y = 0.0 if side == "top" else height
            spacing = min(slot, (width - 2 * pad) / n)
            for k, (is_output, i) in enumerate(entries):
                x = width / 2 + (k - (n - 1) / 2) * spacing
                (output_pos if is_output else input_pos)[i] = (x, y)

    return CardLayout(
        width=width,
        height=height,
        input_pos=tuple(input_pos),  # type: ignore[arg-type]
        output_pos=tuple(output_pos),  # type: ignore[arg-type]
    )


def context_selection(
    hit_ids: Iterable[int], selection: Iterable[int]
) -> tuple[int, ...] | None:
    """What a right-click on ``hit_ids`` (one node's id, or a group
    card/box's members) should make the selection: ``None`` when the
    hit is already part of the current selection (a right-click on
    one node of a multi-selection keeps the whole selection, so the
    Actions menu -- Group included -- applies to all of it), else the
    hit ids themselves (the usual replace-on-click)."""
    hit = tuple(hit_ids)
    if not hit or set(hit) <= set(selection):
        return None
    return hit
