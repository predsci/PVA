"""Pick payloads (SCHEMA § Plotter): what a pick firing carries between
the viewport's VTK callback and the app boundary.

Pick Point delivers :class:`PickHits` -- the raw, plotter-space hits the
boundary converts to the declared ``dataset(stack)`` event payload.  A
Pick Point firing with "Pick through" off still reports exactly one hit
(index 0, the nearest actor) -- every Pick Point firing, on or off,
always carries a ``hit`` value array, so a downstream Accumulator never
sees mixed value-key sets between an ordinary firing and a pick-through
one; one intersection point per hit actor along the ray, nearest first.

Pick Mesh delivers :class:`MeshPick` -- the picked Plot's source dataset
in source form, fired verbatim (no conversion, no ``hit``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy import units as u

from .dataset import StackDataset
from .geometry import stack_from_rtp, stack_from_xyz

__all__ = ["PickHits", "MeshPick", "order_by_distance", "hits_to_stack"]


@dataclass(frozen=True)
class MeshPick:
    """One mesh-pick firing in source form: the Plot node the picked
    actor belongs to and that Plot's resolved input dataset, the
    payload the ``pick_mesh`` event fires verbatim."""

    node_id: int
    data: object


@dataclass(frozen=True)
class PickHits:
    """One pick firing's raw hits in plotter space: ``points`` --
    ``(N, 3)`` float, one row per hit point -- and ``hit`` -- ``(N,)``
    int, the index of the hit each row belongs to (``0`` is always the
    nearest).  Pick Point's rows are one intersection point per hit
    actor; a multi-row group (see :meth:`concatenate`) repeats ``hit``
    once per the group's point count.
    """

    points: np.ndarray
    hit: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float).reshape(-1, 3)
        hit = np.asarray(self.hit).reshape(-1).astype(np.intp)
        if points.shape[0] != hit.shape[0]:
            raise ValueError(
                f"points has {points.shape[0]} rows but hit has {hit.shape[0]} "
                "entries; they must be the same length"
            )
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "hit", hit)

    @classmethod
    def single(cls, xyz: Any) -> PickHits:
        """One row from a bare ``(x, y, z)`` triple, hit index 0."""
        return cls(np.asarray(xyz, dtype=float).reshape(1, 3), np.zeros(1))

    @classmethod
    def nearest(cls, points: Any) -> PickHits:
        """An ``(N, 3)`` array's points, every row hit index 0 -- the
        nearest (and, with pick-through off, only) hit."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return cls(pts, np.zeros(pts.shape[0]))

    @classmethod
    def coerce(cls, payload: Any) -> PickHits:
        """Accept a :class:`PickHits` unchanged; wrap a bare ``(3,)``
        or ``(N, 3)`` array (or list of triples) as a single hit
        (index 0 for every row) -- keeps ``RecordingViewport``-style
        test firings (a plain ``(x, y, z)`` triple) working."""
        if isinstance(payload, cls):
            return payload
        return cls.nearest(payload)

    @classmethod
    def concatenate(cls, groups: Iterable[Any]) -> PickHits:
        """Stack several point groups (one per hit) into one
        :class:`PickHits`, ``hit`` repeating that group's index once
        per row (``hit = repeat(i, len(group_i))``)."""
        points_list: list[np.ndarray] = []
        hit_list: list[np.ndarray] = []
        for i, group in enumerate(groups):
            pts = np.asarray(group, dtype=float).reshape(-1, 3)
            points_list.append(pts)
            hit_list.append(np.full(pts.shape[0], i, dtype=np.intp))
        if not points_list:
            return cls(np.zeros((0, 3)), np.zeros(0))
        return cls(np.concatenate(points_list, axis=0), np.concatenate(hit_list, axis=0))


def order_by_distance(positions: Any, origin: Any) -> np.ndarray:
    """A stable argsort of ``positions`` (``(N, 3)``) by Euclidean
    distance from ``origin`` (``(3,)``), nearest first."""
    pts = np.asarray(positions, dtype=float).reshape(-1, 3)
    center = np.asarray(origin, dtype=float).reshape(3)
    distances = np.linalg.norm(pts - center, axis=1)
    return np.argsort(distances, kind="stable")


def hits_to_stack(hits: PickHits, *, frame: str) -> StackDataset:
    """Convert one pick firing's raw :class:`PickHits` to the declared
    ``dataset(stack)`` event payload: :func:`~_pva.base.geometry.
    stack_from_rtp` on a ``"spherical"`` Plotter (no transform
    anywhere), else :func:`~_pva.base.geometry.stack_from_xyz` -- with
    a dimensionless int ``hit`` value array attached (0 = nearest) on
    every firing, pick-through on or off."""
    to_stack = stack_from_rtp if frame == "spherical" else stack_from_xyz
    plain = to_stack(hits.points)
    hit = u.Quantity(hits.hit, u.dimensionless_unscaled, dtype=int)
    return StackDataset(plain.r, plain.t, plain.p, {"hit": hit})
