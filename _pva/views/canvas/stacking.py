"""Pure, Qt-free canvas stacking-order (z-order) bookkeeping (SCHEMA,
"Groups" -- Stacking order).

View-only: never persisted in a session or template, never stored on
base ``Node``/``Group`` -- :class:`StackOrder` resets to creation
(node-id) order on every fresh :class:`~.scene.GraphScene` and is
entirely rebuilt by :meth:`StackOrder.sync` whenever the group tree
changes.  A single global depth-first order is kept over every
top-level entry and every group's members (an *entry* is either a node
or a group, :data:`Entry`); :func:`compute_z` turns that order into
actual z-values, an expanded group's box landing directly under its own
members (the box entry is visited first in the DFS, its members
immediately after -- a contiguous block) so the group reads as one
solid unit against everything else, per :func:`~.scene.GraphScene.
apply_stacking`.  A note's z is derived from its host entry's z (see
:data:`NOTE_LIFT`) by the scene, not computed here; an edge instead
sits at the constant ``Z_EDGE``, beneath the whole ranked band --
always beneath every node, card, and box -- so it is not derived from
this module's order at all.  This module only orders node/group
entries and turns that order into a z-value per entry.

Kept separate from :mod:`.scene` (which owns the live Qt state and
calls into this module) so the ordering math is headless-testable,
mirroring the ``grouping.py`` / ``menu_tree`` / ``action_enablement``
pure-function splits elsewhere in the views layer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from ...base.groups import Group

__all__ = [
    "Entry",
    "node_entry",
    "group_entry",
    "NOTE_LIFT",
    "StackOrder",
    "StackZ",
    "compute_z",
    "selection_entries",
]

#: One stacking entry: a node or a group, named by id.  Group entries
#: also stand in for their (nested) member subtree in :meth:`StackOrder.
#: flatten`'s depth-first walk.
Entry = tuple[Literal["node", "group"], int]

#: A hosted note rides just above its own host entry, expressed as a
#: fraction of the current :attr:`StackZ.unit` so it scales with
#: however fine the current banding is.
NOTE_LIFT = 0.25

#: The four ordering actions :meth:`StackOrder.apply` understands.
_ACTIONS: tuple[str, ...] = (
    "send_to_back",
    "send_backward",
    "send_forward",
    "send_to_front",
)


def node_entry(node_id: int) -> Entry:
    """The stacking :data:`Entry` for a node."""
    return ("node", node_id)


def group_entry(group_id: int) -> Entry:
    """The stacking :data:`Entry` for a group (its box or card)."""
    return ("group", group_id)


class StackOrder:
    """The live stacking order: one ordered list of :data:`Entry` per
    *container* (a group id, or ``None`` for the top level), each list
    running bottom (index 0) to top (last index).

    Never persisted -- constructed fresh by every :class:`~.scene.
    GraphScene` and rebuilt wholesale by :meth:`sync` whenever the
    graph's node/group set or group membership changes.
    """

    __slots__ = ("_containers",)

    def __init__(self) -> None:
        self._containers: dict[int | None, list[Entry]] = {}

    # -- lookups --------------------------------------------------------

    def entries(self, container: int | None) -> tuple[Entry, ...]:
        """``container``'s entries, bottom to top; empty for an unknown
        or empty container."""
        return tuple(self._containers.get(container, ()))

    def containers(self) -> tuple[int | None, ...]:
        """Every non-empty container currently tracked."""
        return tuple(self._containers)

    def _locate(self, entry: Entry) -> tuple[int | None, int] | None:
        for container, entries in self._containers.items():
            if entry in entries:
                return container, entries.index(entry)
        return None

    def container_of(self, entry: Entry) -> int | None:
        """``entry``'s current container.

        Raises
        ------
        KeyError
            If ``entry`` is not tracked.
        """
        loc = self._locate(entry)
        if loc is None:
            raise KeyError(entry)
        return loc[0]

    # -- mutation ---------------------------------------------------------

    def ensure(self, entry: Entry, container: int | None) -> bool:
        """Make sure ``entry`` is in ``container``: appends it on top if
        it is not tracked at all, moves it to the top of ``container``
        if it is currently elsewhere, and is a no-op (returns False) if
        it is already in ``container`` (idempotent -- repeated calls,
        e.g. from a rebuild, never reshuffle an entry already in
        place)."""
        loc = self._locate(entry)
        if loc is not None and loc[0] == container:
            return False
        if loc is not None:
            old_container, idx = loc
            del self._containers[old_container][idx]
            if not self._containers[old_container]:
                del self._containers[old_container]
        self._containers.setdefault(container, []).append(entry)
        return True

    def move(self, entry: Entry, container: int | None) -> bool:
        """Relocate ``entry`` to the top of ``container``, unconditionally
        (even from within the same container); returns False only when
        ``entry`` was already the topmost entry of ``container``."""
        loc = self._locate(entry)
        if loc is not None:
            old_container, idx = loc
            entries = self._containers[old_container]
            was_top_here = old_container == container and idx == len(entries) - 1
            if was_top_here:
                return False
            del entries[idx]
            if not entries:
                del self._containers[old_container]
        self._containers.setdefault(container, []).append(entry)
        return True

    def remove(self, entry: Entry) -> bool:
        """Drop ``entry`` from wherever it is tracked; False (no-op) if
        it was not tracked at all."""
        loc = self._locate(entry)
        if loc is None:
            return False
        container, idx = loc
        del self._containers[container][idx]
        if not self._containers[container]:
            del self._containers[container]
        return True

    def sync(self, node_ids: Iterable[int], groups: Iterable[Group]) -> None:
        """Rebuild the whole order from the live graph's current node
        ids and :class:`~_pva.base.groups.Group` snapshot.

        Desired container: a node's direct group id (or ``None``), a
        group's own ``parent``.  Vanished entries (a removed node/group)
        are dropped.  Every surviving entry (its desired container
        matches where it already sits) keeps its current relative order
        within that container; every arrival (new, or moved to a
        different container -- an ungrouped member, say) is appended on
        top, ordered by its previous global rank (:meth:`flatten`
        index, ``inf`` for a never-before-seen entry) so a fresh scene
        lands in plain id order and a group's freed members keep their
        old relative order, together, on top.
        """
        node_ids = list(node_ids)
        groups = list(groups)
        prev_rank = {entry: i for i, entry in enumerate(self.flatten())}

        old_location: dict[Entry, int | None] = {}
        for container, entries in self._containers.items():
            for entry in entries:
                old_location[entry] = container

        member_group: dict[int, int] = {}
        for group in groups:
            for member_id in group.members:
                member_group[member_id] = group.id

        desired: dict[Entry, int | None] = {}
        for node_id in node_ids:
            desired[node_entry(node_id)] = member_group.get(node_id)
        for group in groups:
            desired[group_entry(group.id)] = group.parent

        missing = object()
        new_containers: dict[int | None, list[Entry]] = {}
        for container, entries in self._containers.items():
            kept = [e for e in entries if desired.get(e, missing) == container]
            if kept:
                new_containers[container] = kept

        arrivals = [
            entry
            for entry, container in desired.items()
            if old_location.get(entry, missing) != container
        ]
        arrivals.sort(key=lambda e: (prev_rank.get(e, math.inf), e))
        for entry in arrivals:
            new_containers.setdefault(desired[entry], []).append(entry)

        self._containers = new_containers

    # -- global order -----------------------------------------------------

    def flatten(self) -> tuple[Entry, ...]:
        """The global depth-first order: every top-level entry, and --
        immediately after each group entry -- that group's own members,
        recursively.  A group's box therefore always precedes its
        members (and every nested descendant), directly, in this
        order (:func:`compute_z` relies on this for "box under its
        members")."""
        return tuple(self._walk(None))

    def _walk(self, container: int | None) -> Iterable[Entry]:
        for entry in self._containers.get(container, ()):
            yield entry
            if entry[0] == "group":
                yield from self._walk(entry[1])

    # -- ordering actions ---------------------------------------------------

    @staticmethod
    def _send_to_back(entries: list[Entry], selected: set[Entry]) -> bool:
        new = [e for e in entries if e in selected] + [
            e for e in entries if e not in selected
        ]
        changed = new != entries
        entries[:] = new
        return changed

    @staticmethod
    def _send_to_front(entries: list[Entry], selected: set[Entry]) -> bool:
        new = [e for e in entries if e not in selected] + [
            e for e in entries if e in selected
        ]
        changed = new != entries
        entries[:] = new
        return changed

    @staticmethod
    def _send_backward(entries: list[Entry], selected: set[Entry]) -> bool:
        changed = False
        for i in range(1, len(entries)):
            if entries[i] in selected and entries[i - 1] not in selected:
                entries[i - 1], entries[i] = entries[i], entries[i - 1]
                changed = True
        return changed

    @staticmethod
    def _send_forward(entries: list[Entry], selected: set[Entry]) -> bool:
        changed = False
        for i in range(len(entries) - 2, -1, -1):
            if entries[i] in selected and entries[i + 1] not in selected:
                entries[i], entries[i + 1] = entries[i + 1], entries[i]
                changed = True
        return changed

    def apply(self, action: str, entries: Sequence[Entry]) -> bool:
        """Apply one ordering ``action`` (a member of the four
        ``send_*`` names below) to ``entries``, independently within
        each container an entry belongs to -- a selection spanning both
        inside and outside a group reorders each side on its own.

        Returns
        -------
        bool
            True iff any container's order actually changed (a no-op
            at an extreme, e.g. Send to Back on an already-bottommost
            selection, returns False).

        Raises
        ------
        ValueError
            If ``action`` is not one of :data:`_ACTIONS`.
        """
        if action not in _ACTIONS:
            raise ValueError(f"unknown stacking action {action!r}")
        fn = getattr(self, f"_{action}")
        selected = set(entries)
        changed = False
        for container_entries in self._containers.values():
            sel_here = selected & set(container_entries)
            if sel_here and fn(container_entries, sel_here):
                changed = True
        return changed

    def send_to_back(self, entries: Sequence[Entry]) -> bool:
        """Send ``entries`` to the back (bottom) of their container(s)."""
        return self.apply("send_to_back", entries)

    def send_backward(self, entries: Sequence[Entry]) -> bool:
        """Move ``entries`` one step back (down) within their
        container(s)."""
        return self.apply("send_backward", entries)

    def send_forward(self, entries: Sequence[Entry]) -> bool:
        """Move ``entries`` one step forward (up) within their
        container(s)."""
        return self.apply("send_forward", entries)

    def send_to_front(self, entries: Sequence[Entry]) -> bool:
        """Send ``entries`` to the front (top) of their container(s)."""
        return self.apply("send_to_front", entries)


@dataclass(frozen=True, slots=True)
class StackZ:
    """A :func:`compute_z` result: a z-value per :data:`Entry`, plus the
    spacing (``unit``) between consecutive ranks -- the scene derives a
    note's z from its host entry's ``z`` and this same ``unit``
    (:data:`NOTE_LIFT`); an edge's z is the constant ``Z_EDGE`` instead,
    unrelated to this band."""

    z: dict[Entry, float]
    unit: float


def compute_z(order: StackOrder, z_lo: float, z_hi: float) -> StackZ:
    """Turn ``order``'s global DFS order (:meth:`StackOrder.flatten`)
    into one z-value per entry, evenly spaced in ``(z_lo, z_hi)``.

    ``unit = (z_hi - z_lo) / (T + 1)`` for ``T`` total entries, so the
    first (bottommost) entry lands at ``z_lo + unit`` and the last
    (topmost) at ``z_lo + T * unit`` -- always strictly inside the open
    band, however many entries there are (precision depends only on the
    total count, never on nesting depth, since :meth:`~StackOrder.
    flatten` is one flat global sequence).
    """
    flat = order.flatten()
    total = len(flat)
    unit = (z_hi - z_lo) / (total + 1)
    z = {entry: z_lo + rank * unit for rank, entry in enumerate(flat, start=1)}
    return StackZ(z=z, unit=unit)


def selection_entries(
    selection: Iterable[int], whole: Iterable[int], groups: Iterable[Group]
) -> list[Entry]:
    """The stacking entries a z-order action over ``selection`` should
    touch: the *outermost* group among ``whole`` (a
    :func:`~_pva.base.groups.whole_groups` result, computed by the
    caller against the live graph) as a single :data:`Entry`, plus every
    selected node with no ancestor group in ``whole`` -- a group fully
    covered by the selection moves as one solid unit; a partially
    selected group's own selected members reorder only among their
    siblings inside it.
    """
    whole_set = set(whole)
    by_id = {group.id: group for group in groups}
    member_group: dict[int, int] = {}
    for group in by_id.values():
        for member_id in group.members:
            member_group[member_id] = group.id

    def is_outermost(group_id: int) -> bool:
        group = by_id.get(group_id)
        parent = group.parent if group is not None else None
        while parent is not None:
            if parent in whole_set:
                return False
            parent_group = by_id.get(parent)
            parent = parent_group.parent if parent_group is not None else None
        return True

    def has_whole_ancestor(node_id: int) -> bool:
        group_id = member_group.get(node_id)
        while group_id is not None:
            if group_id in whole_set:
                return True
            group = by_id.get(group_id)
            group_id = group.parent if group is not None else None
        return False

    outer_groups = sorted(
        gid for gid in whole_set if gid in by_id and is_outermost(gid)
    )
    entries: list[Entry] = [group_entry(gid) for gid in outer_groups]
    for node_id in selection:
        if not has_whole_ancestor(node_id):
            entries.append(node_entry(node_id))
    return entries
