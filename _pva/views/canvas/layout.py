"""Pure, Qt-free layered-graph layout (SCHEMA, "GUI surfaces" -- Canvas
tab "Optimize Layout").

:func:`layered_layout` is a small Sugiyama-style layered-DAG layout: it
places each id in ``ids`` into a column by longest-path rank from its
sources, orders each column by one down- then one up-sweep of
producer/consumer barycenters (crossing reduction), then packs columns
left to right (column width = its widest member's width, plus
``col_gap``) and stacks each column's members top to bottom (plus
``row_gap``), finally centering every column vertically against the
tallest one.

Kept separate from :mod:`.scene` (which owns the live Qt state) so the
layout math is headless-testable, mirroring :mod:`.stacking`'s own
pure/Qt-free split -- :class:`~_pva.controllers.editing.
GraphEditingController.optimize_layout` calls this directly (both
modules are genuinely Qt-free, so importing either from ``controllers``
introduces no Qt dependency, unlike :mod:`~_pva.views.style`).

Generic over any hashable id type rather than a plain ``int``: a
caller mixing node ids and group ids in one call (a top-level or
group-direct-members layout, SCHEMA "Groups") must tag them first
(:mod:`.stacking`'s :data:`~.stacking.Entry`, ``("node", id)`` /
``("group", id)``) -- the two are separate id spaces and can otherwise
collide.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

__all__ = ["layered_layout"]


def layered_layout[Id: Hashable](
    ids: Sequence[Id],
    edges: Sequence[tuple[Id, Id]],
    sizes: Callable[[Id], tuple[float, float]],
    *,
    origin: tuple[float, float] = (0.0, 0.0),
    col_gap: float = 60.0,
    row_gap: float = 32.0,
) -> dict[Id, tuple[float, float]]:
    """Lay ``ids`` out left to right by longest-path rank, ordered
    within each column by barycenter, no overlaps.

    Parameters
    ----------
    ids : sequence
        The units to place -- duplicates are ignored (first occurrence
        wins the id's membership; the returned mapping has one entry
        per distinct id).
    edges : sequence of (id, id)
        Producer -> consumer pairs; an edge with either endpoint not in
        ``ids`` is ignored, as is a self-loop (both endpoints equal --
        an edge collapsed onto one unit, e.g. wholly inside a
        collapsed group).  Event edges are the caller's concern to
        exclude before calling this (data edges only).
    sizes : callable
        ``sizes(id) -> (width, height)``, the unit's box size.
    origin : (float, float), optional
        The top-left corner the whole layout is placed at (default the
        scene origin).
    col_gap, row_gap : float, optional
        Horizontal gap between columns / vertical gap between stacked
        units in the same column.

    Returns
    -------
    dict
        ``id -> (x, y)``, one entry per distinct id in ``ids``; empty
        for an empty ``ids``.
    """
    id_set: set[Id] = set(ids)
    if not id_set:
        return {}

    producers: dict[Id, list[Id]] = {i: [] for i in id_set}
    consumers: dict[Id, list[Id]] = {i: [] for i in id_set}
    for src, dst in edges:
        if src not in id_set or dst not in id_set or src == dst:
            continue
        if dst not in consumers[src]:
            consumers[src].append(dst)
        if src not in producers[dst]:
            producers[dst].append(src)

    rank = _longest_path_ranks(id_set, producers, consumers)
    layers: dict[int, list[Id]] = {}
    for unit_id in id_set:
        layers.setdefault(rank[unit_id], []).append(unit_id)
    for r in layers:
        layers[r] = _deterministic_order(layers[r])

    max_rank = max(layers)
    for r in range(1, max_rank + 1):
        prev_index = {u: i for i, u in enumerate(layers[r - 1])}
        layers[r] = _barycenter_order(layers[r], producers, prev_index)
    for r in range(max_rank - 1, -1, -1):
        next_index = {u: i for i, u in enumerate(layers[r + 1])}
        layers[r] = _barycenter_order(layers[r], consumers, next_index)

    col_width = {r: max((sizes(u)[0] for u in layers[r]), default=0.0) for r in layers}
    col_x: dict[int, float] = {}
    running_x = 0.0
    for r in sorted(layers):
        col_x[r] = running_x
        running_x += col_width[r] + col_gap

    local: dict[Id, tuple[float, float]] = {}
    col_height: dict[int, float] = {}
    for r, units in layers.items():
        y = 0.0
        for unit_id in units:
            _w, h = sizes(unit_id)
            local[unit_id] = (col_x[r], y)
            y += h + row_gap
        col_height[r] = max(0.0, y - row_gap)

    max_height = max(col_height.values(), default=0.0)
    ox, oy = origin
    result: dict[Id, tuple[float, float]] = {}
    for r, units in layers.items():
        offset_y = (max_height - col_height[r]) / 2.0
        for unit_id in units:
            x, y = local[unit_id]
            result[unit_id] = (ox + x, oy + y + offset_y)
    return result


def _longest_path_ranks[Id: Hashable](
    id_set: set[Id],
    producers: dict[Id, list[Id]],
    consumers: dict[Id, list[Id]],
) -> dict[Id, int]:
    """Rank 0 for a source (no producers within ``id_set``), else one
    more than the highest-ranked producer -- computed over a
    deterministic (sorted) Kahn topological order.  Restricting a DAG
    to an induced subset keeps it acyclic, but a defensive leftover
    (any id a cycle kept out of the topological walk) still gets a
    rank via the ``id_set`` fallback below."""
    remaining = {i: len(producers[i]) for i in id_set}
    ready = _deterministic_order([i for i in id_set if remaining[i] == 0])
    topo: list[Id] = []
    while ready:
        node = ready.pop(0)
        topo.append(node)
        newly_ready = []
        for nxt in consumers[node]:
            remaining[nxt] -= 1
            if remaining[nxt] == 0:
                newly_ready.append(nxt)
        if newly_ready:
            ready = _deterministic_order([*ready, *newly_ready])

    rank: dict[Id, int] = {}
    for node in topo:
        prods = [p for p in producers[node] if p in rank]
        rank[node] = 0 if not prods else 1 + max(rank[p] for p in prods)
    for node in id_set:
        rank.setdefault(node, 0)
    return rank


def _deterministic_order[Id: Hashable](items: Sequence[Id]) -> list[Id]:
    """Sort by the item itself when every item is comparable to every
    other (plain ints, or uniformly-shaped tuples like :data:`~.
    stacking.Entry`); falls back to insertion order otherwise (mixed,
    mutually-incomparable id types -- still deterministic, just keyed
    on call order rather than value)."""
    try:
        return sorted(items)
    except TypeError:
        return list(items)


def _barycenter_order[Id: Hashable](
    layer: list[Id],
    neighbors: dict[Id, list[Id]],
    adjacent_index: dict[Id, int],
) -> list[Id]:
    """One barycenter sweep: reorder ``layer`` by the mean position
    (in the adjacent, already-ordered layer) of each unit's neighbors
    there; a unit with none keeps its current index as its own
    barycenter, so it neither jumps to the front nor disturbs a tie.
    Equal barycenters break deterministically on the unit's id
    (:func:`_deterministic_order`), never on input order alone."""
    current_index = {u: i for i, u in enumerate(layer)}
    id_rank = {u: i for i, u in enumerate(_deterministic_order(layer))}

    def bary(unit_id: Id) -> float:
        positions = [
            adjacent_index[n] for n in neighbors[unit_id] if n in adjacent_index
        ]
        if not positions:
            return float(current_index[unit_id])
        return sum(positions) / len(positions)

    return sorted(layer, key=lambda unit_id: (bary(unit_id), id_rank[unit_id]))
