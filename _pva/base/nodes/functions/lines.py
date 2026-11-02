"""Line measurements on stacks: Line Endpoints, Arc Length, Point Distance
(SCHEMA, Functions > Structural / Calculus).

All three are pure NumPy on stacks.  A ``FieldLines`` bundle (or any 2-D
stack) is ``M`` lines of ``N`` points, NaN-padded after each line's
last point; a 1-D stack is one line.  The *finite prefix* of a line is
everything before its first non-finite point, and everything from that
point on is ignored.  Lengths are computed in Cartesian space from the
native (R_sun, rad, rad) coordinates (a dimensionless r is taken as
R_sun numbers) and reported in the input's own r unit.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from ...dataset import StackDataset, SurfaceDataset, rebuild_stack
from ...geometry import rtp_native, rtp_to_xyz
from ...params import Parameter, ParamKind, ParameterSet
from ...quantity import is_dimensionless
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import get_input, guard, require

__all__ = ["LineEndpointsNode", "ArcLengthNode", "PointDistanceNode"]


def _as_lines(
    ds: StackDataset,
) -> tuple[np.ndarray, dict[str, u.Quantity], tuple[int, int]]:
    """``(M, 3, N)`` native (r, t, p), the value arrays as ``(M, N)``
    quantities, and ``(M, N)``.  A 1-D stack is one line."""
    shape = ds.r.shape if ds.r.ndim == 2 else (1, ds.r.shape[0])
    rtp = np.moveaxis(rtp_native(ds).reshape(3, *shape), 0, 1)
    values = {
        name: u.Quantity(np.asarray(q.value).reshape(shape), q.unit)
        for name, q in ds.values.items()
    }
    return rtp, values, shape


def _finite_prefix(rtp: np.ndarray) -> np.ndarray:
    """``(M,)`` count of leading finite points of every line."""
    finite = np.all(np.isfinite(rtp), axis=1)
    n = rtp.shape[2]
    return np.where(finite.all(axis=1), n, np.argmin(finite, axis=1)).astype(int)


def _cumulative_arc(rtp: np.ndarray, prefix: np.ndarray) -> np.ndarray:
    """``(M, N)`` cumulative arc length (native r numbers) along each
    line's finite prefix: 0 at the first point, NaN beyond the prefix."""
    m, _, n = rtp.shape
    out = np.full((m, n), np.nan)
    for i in range(m):
        k = int(prefix[i])
        if k == 0:
            continue
        xyz = rtp_to_xyz(rtp[i, :, :k])
        seg = np.sqrt((np.diff(xyz, axis=1) ** 2).sum(axis=0))
        out[i, :k] = np.concatenate(([0.0], np.cumsum(seg)))
    return out


def _length_quantity(native: np.ndarray, ds: StackDataset) -> u.Quantity:
    """Native (R_sun, or bare when ``ds.r`` is dimensionless) lengths in
    ``ds.r``'s unit."""
    if is_dimensionless(ds.r):
        return u.Quantity(native, u.dimensionless_unscaled, dtype=None, copy=False)
    return u.Quantity(native, u.R_sun, dtype=None, copy=False).to(ds.r.unit)


def _require_stack(node: FunctionNode, payload: object, port: str) -> StackDataset:
    require(
        node,
        isinstance(payload, StackDataset),
        f"port {port!r} requires a dataset(stack); got {type(payload).__name__}",
    )
    assert isinstance(payload, StackDataset)
    return payload


@register_node(
    family="functions",
    icon="mdi.ray-end",
    menu_path=("Functions", "Structural"),
    name="Line Endpoints",
)
class LineEndpointsNode(FunctionNode):
    """``[x: dataset(stack)] -> dataset(stack)`` -- the first or last
    finite point of every line, as a 1-D stack with one point per line.

    ``end`` picks the start or the end of each line's finite prefix;
    ``offset`` steps that many finite points inward (0 is the endpoint
    itself).  A line with no finite points, or fewer than ``offset + 1``,
    yields a NaN point, so the point count always equals the line count
    and results from two traces pair line by line.  The result carries
    ``index`` (the chosen point index along the line), ``line`` (the row
    number), ``length`` (arc length of the line's finite part, in the
    input's r unit) and then every input array sampled at the chosen
    point; the node's own arrays replace same-named input arrays.  A
    2-D input's per-line ``time`` is kept; a 1-D stack is one line.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset", "stack"),),
                doc="The field lines (or a 1-D stack as one line) to take endpoints of",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "end",
                    ParamKind.CHOICE,
                    "end",
                    choices=["start", "end"],
                    choice_labels={"start": "Start", "end": "End"},
                    label="End",
                ),
                Parameter("offset", ParamKind.INT, 0, minimum=0, label="Offset"),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            x = _require_stack(self, get_input(self, inputs, "x"), "x")
            require(
                self,
                not isinstance(x, SurfaceDataset),
                "a surface has no line order; connect field lines or a 1-D stack",
            )
            rtp, values, (m, n) = _as_lines(x)
            prefix = _finite_prefix(rtp)
            offset = int(self.params["offset"].value)
            if self.params["end"].value == "start":
                j = np.full(m, offset, dtype=int)
            else:
                j = prefix - 1 - offset
            valid = (prefix > 0) & (j >= 0) & (j < prefix)
            rows = np.arange(m)
            jj = np.where(valid, j, 0)

            def pick(arr: np.ndarray) -> np.ndarray:
                return np.where(valid, np.asarray(arr)[rows, jj], np.nan)

            shape = (m, n)
            r = u.Quantity(pick(x.r.value.reshape(shape)), x.r.unit)
            t = u.Quantity(pick(x.t.value.reshape(shape)), x.t.unit)
            p = u.Quantity(pick(x.p.value.reshape(shape)), x.p.unit)
            arc = _cumulative_arc(rtp, prefix)
            total = np.where(
                prefix > 0, arc[rows, np.maximum(prefix - 1, 0)], np.nan
            )
            out: dict[str, u.Quantity] = {
                "index": u.Quantity(np.where(valid, j, np.nan), u.one),
                "line": u.Quantity(rows.astype(float), u.one),
                "length": _length_quantity(total, x),
            }
            for name, q in values.items():
                if name not in out:
                    out[name] = u.Quantity(pick(q.value), q.unit)
            time = x.time if x.r.ndim == 2 else None
            return StackDataset(r, t, p, out, time=time)


@register_node(
    family="functions",
    icon="mdi.ruler",
    menu_path=("Functions", "Calculus"),
    name="Arc Length",
)
class ArcLengthNode(FunctionNode):
    """``[x: dataset(stack)] -> same type`` -- the stack with a
    cumulative arc length ``s`` along each line attached.

    ``s`` is 0 at each line's first point and grows by the straight
    segment between consecutive points (measured in Cartesian space),
    in the input's r unit; it is NaN from the first non-finite point on.
    The result is the input with ``s`` inserted first (replacing an
    existing ``s``), so Plot colors by it; the other arrays and the
    ``time`` scale are kept.  A 1-D stack is one line, with ``s`` along
    its point order.  A surface has no line order and is refused.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset", "stack"),),
                doc="The field lines (or a 1-D stack as one line) to measure",
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            x = _require_stack(self, get_input(self, inputs, "x"), "x")
            require(
                self,
                not isinstance(x, SurfaceDataset),
                "a surface has no line order; connect field lines or a 1-D stack",
            )
            rtp, _values, _shape = _as_lines(x)
            s = _cumulative_arc(rtp, _finite_prefix(rtp)).reshape(x.r.shape)
            values = {"s": _length_quantity(s, x)}
            for name, q in x.values.items():
                if name != "s":
                    values[name] = q
            return rebuild_stack(x, x.r, x.t, x.p, values, time=x.time)


@register_node(
    family="functions",
    icon="mdi.map-marker-distance",
    menu_path=("Functions", "Calculus"),
    name="Point Distance",
)
class PointDistanceNode(FunctionNode):
    """``[a: dataset(stack), b: dataset(stack)] -> dataset(stack)`` --
    the separation of paired points of two 1-D stacks.

    Point ``i`` of ``a`` is paired with point ``i`` of ``b`` (both stacks
    must have the same point count; take line endpoints first to reduce
    field lines to point stacks).  The result is ``a`` with three arrays
    inserted first: ``distance`` (straight-line chord, in ``a``'s r
    unit), ``angle`` (angular separation as seen from the origin, rad)
    and ``arc`` (great-circle length at ``a``'s radius, ``angle`` times
    r, in ``a``'s r unit).  A NaN coordinate in either point gives NaN.
    ``a``'s own arrays and ``time`` are kept after the new ones.  ``b``
    is converted to ``a``'s units; a dimensionless stack is taken as the
    same numbers as one in solar radii.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "a",
                (Kind("dataset", "stack"),),
                doc="The first point stack; the result is built on its points",
            ),
            Port(
                "b",
                (Kind("dataset", "stack"),),
                doc="The second point stack, paired point by point with a",
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            a = _require_stack(self, get_input(self, inputs, "a"), "a")
            b = _require_stack(self, get_input(self, inputs, "b"), "b")
            for port, ds in (("a", a), ("b", b)):
                require(
                    self,
                    ds.r.ndim == 1,
                    f"port {port!r} must be a 1-D point stack; for field lines "
                    "take their endpoints with Line Endpoints first",
                )
            require(
                self,
                a.r.size == b.r.size,
                f"'a' has {a.r.size} points but 'b' has {b.r.size} points; "
                "the two stacks must pair point by point",
            )
            rtp_a = rtp_native(a)
            xa = rtp_to_xyz(rtp_a)
            xb = rtp_to_xyz(rtp_native(b))
            with np.errstate(invalid="ignore"):
                distance = np.sqrt(((xa - xb) ** 2).sum(axis=0))
                cross = np.cross(xa, xb, axis=0)
                angle = np.arctan2(
                    np.sqrt((cross**2).sum(axis=0)), (xa * xb).sum(axis=0)
                )
                arc = angle * rtp_a[0]
            values: dict[str, u.Quantity] = {
                "distance": _length_quantity(distance, a),
                "angle": u.Quantity(angle, u.rad, dtype=None, copy=False),
                "arc": _length_quantity(arc, a),
            }
            for name, q in a.values.items():
                if name not in values:
                    values[name] = q
            return rebuild_stack(a, a.r, a.t, a.p, values, time=a.time)
