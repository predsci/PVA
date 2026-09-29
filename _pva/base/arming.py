"""Plotter arming: which pick chords (if any) and camera-tracking state
a Plotter's live viewport should apply, derived purely from its wired
event holders (SCHEMA § Plotter).

Arming lives on the holders (:mod:`~_pva.base.nodes.holders`), not on
the Plotter itself: each holder's ``active`` BOOL says whether it is
currently "listening", and (Pick Point/Pick Mesh only) its ``chord``
CHOICE says which modifier-digit right-click fires it.  :func:`plotter_
chords` reads every active holder wired from one Plotter's event ports
and folds them, **per chord**, into the one :class:`ChordArming` the
live viewport arms that chord with (``ViewportController.
apply_plotter_settings``); :func:`plotter_camera` is the simpler,
chordless Track Camera counterpart.  Pure and Qt-free, so the
exclusivity rule and the derived tables are headless-testable.

Target mesh: Pick Point/Pick Mesh additionally carry a
``target`` CHOICE -- which Plot's rendered mesh a firing must land on
to count, when more than one Plot shares the holder's Plotter(s) via
``scene`` edges.  :func:`format_pick_target`/:func:`parse_pick_target`
convert between a Plot node and its CHOICE display string; :func:`refresh_
pick_targets` is the controller-side, quiet domain refresh
(``ViewportController.rearm_plotter``/``on_edge_added``/``on_edge_
removed``, ``GraphEditingController._on_selection``); :func:`plotter_
holders` lists every holder wired to a Plotter (active or not) for that
refresh to sweep.  The winning holder's parsed target rides in
:class:`ChordArming` itself, so the live viewport's per-chord pick
callback (``views/viewport.py``'s ``_PickArming``) can ignore a pick
that lands on the wrong actor.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

from .errors import TopologyError
from .graph import Graph
from .nodes.holders import EventHolderNode
from .nodes.leaves import PlotNode

__all__ = [
    "ChordArming",
    "plotter_chords",
    "plotter_camera",
    "plotter_holders",
    "event_targets",
    "holder_plotters",
    "conflicting_holders",
    "resolve_event_edge",
    "format_pick_target",
    "parse_pick_target",
    "refresh_pick_targets",
]


class ChordArming(NamedTuple):
    """One chord's derived arming on one Plotter: the pick
    mode the live viewport should arm that chord with, that winning
    kind's options, and every active holder of that kind on that chord
    -- a firing reaches all of them (:func:`event_targets`), not just
    the options winner.
    """

    #: ``"point"`` or ``"mesh"`` -- point wins when both kinds are
    #: active on the same chord (mirrors the old, chordless winner
    #: rule).
    mode: str
    #: The lowest-id winning holder's own ``pick_options()``, sorted
    #: into a hashable tuple.
    options: tuple[tuple[str, object], ...]
    #: Every active holder of the winning ``mode`` on this chord,
    #: ascending by id (the lowest is the options winner).
    holders: tuple[int, ...]
    #: The winning (lowest-id) holder's own ``target`` mesh: the Plot
    #: node id a firing must land on to count, or ``None``
    #: for ``"any"`` (never filtered) -- also ``None`` for a holder
    #: kind with no ``target`` param (there is none today; defensive).
    target: int | None = None


def plotter_holders(graph: Graph, plotter_id: int) -> tuple[int, ...]:
    """Every :class:`EventHolderNode` id wired from one of
    ``plotter_id``'s event ports, active or not (a
    ``target``-choice refresh must reach an inactive holder too, so
    its dropdown stays correct while the user is still configuring
    it) -- :func:`holder_plotters`' mirror image."""
    if plotter_id not in graph:
        return ()
    ids: list[int] = []
    for edge in graph.consumers(plotter_id):
        if edge.src_port is None or edge.dst not in graph:
            continue
        if isinstance(graph.node(edge.dst), EventHolderNode):
            ids.append(edge.dst)
    return tuple(ids)


def _active_holders(graph: Graph, plotter_id: int) -> list[EventHolderNode]:
    """Every active :class:`EventHolderNode` wired from one of
    ``plotter_id``'s event ports (an Accumulator or other non-holder
    consumer wired directly to an event never arms anything)."""
    return [
        graph.node(holder_id)
        for holder_id in plotter_holders(graph, plotter_id)
        if bool(graph.node(holder_id).params["active"].value)
    ]


def plotter_chords(graph: Graph, plotter_id: int) -> dict[str, ChordArming]:
    """One :class:`ChordArming` per chord that has an active pick
    holder on Plotter ``plotter_id``.

    Active pick holders (Track Camera excluded -- it has no chord and
    :func:`plotter_camera` covers it separately) group by their own
    ``chord`` (a blank/absent param already reads as ``"none"``, so a
    pre-chord holder and one explicitly set to ``"none"`` land in the
    same group); within one chord's group, ``mode`` is ``"point"`` if
    any point holder is present, else ``"mesh"`` (mirrors the retired,
    chordless winner rule) -- the *other* kind's holders on that same
    chord contribute nothing further (excluded from ``holders``/
    ``options``, matching the pre-chord exclusivity invariant that at
    most one kind is normally active per chord; a transient both-active
    state still resolves deterministically).  ``options`` come from the
    winning kind's lowest-id holder; ``holders`` lists every one of the
    winning kind on that chord, ascending by id.

    Returns
    -------
    dict of str to ChordArming
        Keyed by chord, chord-sorted; ``{}`` for an unknown
        ``plotter_id`` or one with no active pick holder at all.
    """
    by_chord: dict[str, list[EventHolderNode]] = {}
    for holder in _active_holders(graph, plotter_id):
        if holder.pick_kind is None:
            continue
        by_chord.setdefault(holder.chord, []).append(holder)
    table: dict[str, ChordArming] = {}
    for chord in sorted(by_chord):
        holders = by_chord[chord]
        mode = "point" if any(h.pick_kind == "point" for h in holders) else "mesh"
        winners = sorted(
            (h for h in holders if h.pick_kind == mode), key=lambda h: h.id
        )
        winner = winners[0]
        target = (
            parse_pick_target(winner.params["target"].value)
            if "target" in winner.params
            else None
        )
        table[chord] = ChordArming(
            mode=mode,
            options=tuple(sorted(winner.pick_options().items())),
            holders=tuple(h.id for h in winners),
            target=target,
        )
    return table


def plotter_camera(graph: Graph, plotter_id: int) -> bool:
    """True while Plotter ``plotter_id`` has an active Track Camera
    holder wired (chordless -- Track Camera never conflicts and is
    never chorded).  Unknown ``plotter_id`` -> False."""
    return any(holder.pick_kind is None for holder in _active_holders(graph, plotter_id))


def event_targets(
    graph: Graph, plotter_id: int, name: str, holders: Iterable[int]
) -> frozenset[int]:
    """The consumer node ids one firing of event ``name`` on Plotter
    ``plotter_id`` should reach (computed at fire time):
    ``holders`` (the fired chord's active holders,
    :attr:`ChordArming.holders`) plus every **non-holder** consumer
    wired straight to that event -- a template or session may still
    wire an Accumulator directly to ``pick_point``, and such a consumer
    has no chord of its own, so it receives every firing regardless of
    which chord fired (SCHEMA § Plotter, winner rule)."""
    targets = set(holders)
    if plotter_id in graph:
        for edge in graph.consumers(plotter_id):
            if edge.src_port != name or edge.dst not in graph:
                continue
            if not isinstance(graph.node(edge.dst), EventHolderNode):
                targets.add(edge.dst)
    return frozenset(targets)


def resolve_event_edge(
    graph: Graph, src: int, dst: int, port: str, src_port: str | None
) -> str | None:
    """The ``src_port`` an edge ``src -> dst.port`` must carry
    (SCHEMA § Plotter): the resolution rule behind the Plotter's plain
    ``events`` output dot.

    An explicit ``src_port`` (a template drop, a session load, or
    ``GraphEditingController._add_batch``) is returned unchanged --
    these already name the event. Otherwise, when ``src`` is
    Plotter-like (any node declaring events with no ordinary output --
    ``output_kind() is None`` and ``events`` non-empty): a drop onto an
    :class:`~_pva.base.nodes.holders.EventHolderNode`'s ``event`` port
    resolves to that holder's own :attr:`~_pva.base.nodes.holders.
    EventHolderNode.event_name`; a drop onto anything else is refused
    (the dot connects only to a holder -- explicit ``src_port`` edges
    still load and draw normally). A plain data source (an ordinary
    output kind) resolves to ``None`` -- an untouched, ordinary data
    edge.

    Returns
    -------
    str or None
        The ``src_port`` to connect with.

    Raises
    ------
    TopologyError
        Unknown ``src``/``dst`` id, or a Plotter-like ``src`` dropped
        onto a non-holder / wrong port.
    """
    if src_port is not None:
        return src_port
    if src not in graph:
        raise TopologyError(f"no node with id {src} in the graph")
    src_node = graph.node(src)
    if src_node.output_kind() is not None or not src_node.events:
        return None
    if dst not in graph:
        raise TopologyError(f"no node with id {dst} in the graph")
    dst_node = graph.node(dst)
    if port == "event" and isinstance(dst_node, EventHolderNode):
        return dst_node.event_name
    raise TopologyError(
        f"node {src} (Plotter) events connect only to a Pick Point, "
        "Pick Mesh, or Track Camera"
    )


def holder_plotters(graph: Graph, holder_id: int) -> tuple[int, ...]:
    """The Plotter id(s) ``holder_id``'s ``event`` port is wired from
    (its port is single-connection, so this is empty or one long, never
    more -- a tuple keeps the contract honest for a hypothetical future
    multi source)."""
    if holder_id not in graph:
        return ()
    return tuple(
        edge.src
        for edge in graph.producers(holder_id)
        if edge.port == "event" and edge.src_port is not None
    )


def conflicting_holders(graph: Graph, holder_id: int) -> tuple[int, ...]:
    """The other active pick holders (opposite ``pick_kind``, **same
    chord**) sharing a Plotter with ``holder_id`` -- the exclusivity
    rule's target set (``controllers/editing.py`` deactivates them).
    Exclusivity is per Plotter *and* chord: holders on
    different chords never conflict, even same-kind-opposite ones.  A
    Track Camera holder (``pick_kind`` ``None``, no chord) never
    conflicts with anything and always returns ``()``."""
    if holder_id not in graph:
        return ()
    holder = graph.node(holder_id)
    if not isinstance(holder, EventHolderNode) or holder.pick_kind is None:
        return ()
    seen: dict[int, None] = {}
    for plotter_id in holder_plotters(graph, holder_id):
        for other in _active_holders(graph, plotter_id):
            if (
                other.id != holder_id
                and other.pick_kind is not None
                and other.pick_kind != holder.pick_kind
                and other.chord == holder.chord
            ):
                seen[other.id] = None
    return tuple(seen)


# ---------------------------------------------------------------------------
# Target mesh: which Plot's actor a pick must land on
# ---------------------------------------------------------------------------

#: The Plot node id trailing a ``target`` CHOICE value formatted by
#: :func:`format_pick_target`.
_TARGET_ID_RE = re.compile(r"\(#(\d+)\)\s*$")


def format_pick_target(node: PlotNode) -> str:
    """The ``target`` CHOICE display string for producing Plot
    ``node`` -- there is no label/value split on CHOICE, so
    the display string doubles as the stored value; :func:`parse_pick_target`
    parses the id back out of it."""
    return f"{node.title} (#{node.id})"


def parse_pick_target(value: object) -> int | None:
    """The Plot node id encoded in a ``target`` CHOICE value
    (:func:`format_pick_target`'s inverse), or ``None`` for ``"any"``,
    blank, or an unparseable value -- ``None`` means "never
    filtered"."""
    if not value or value == "any":
        return None
    match = _TARGET_ID_RE.search(str(value))
    return int(match.group(1)) if match else None


def refresh_pick_targets(graph: Graph, holder_id: int) -> None:
    """Quietly narrow one Pick Point/Pick Mesh holder's ``target``
    CHOICE to ``"any"`` plus one entry per Plot node feeding its
    Plotter(s) via ``scene`` edges, ascending by id.

    Controller-side bookkeeping, never a user edit --
    ``ViewportController.rearm_plotter`` / ``on_edge_added`` /
    ``on_edge_removed`` and ``GraphEditingController._on_selection``
    call this on every topology change that could affect the domain.
    Quiet throughout (``Parameter.narrow_choices``, and a
    ``notify=False`` reset to ``"any"`` when the current value no
    longer names a live Plot) -- it neither dirties the holder nor
    records an undo entry.

    A no-op for an unknown id, a non-``EventHolderNode``, or one with
    no ``target`` param (Track Camera).
    """
    if holder_id not in graph:
        return
    holder = graph.node(holder_id)
    if not isinstance(holder, EventHolderNode) or "target" not in holder.params:
        return
    plots: dict[int, str] = {}
    for plotter_id in holder_plotters(graph, holder_id):
        if plotter_id not in graph:
            continue
        for edge in graph.producers(plotter_id):
            if edge.port != "scene" or edge.src_port is not None:
                continue
            if edge.src in graph and isinstance(graph.node(edge.src), PlotNode):
                plots[edge.src] = format_pick_target(graph.node(edge.src))
    choices = ["any", *(plots[node_id] for node_id in sorted(plots))]
    param = holder.params["target"]
    param.narrow_choices(choices)
    if param.value not in choices:
        param.set("any", notify=False)
