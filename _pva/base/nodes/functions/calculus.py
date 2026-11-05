"""Calculus: neighbor-dependent sequence ops along a chosen axis.

``[x: array|dataset(grid)] -> array|dataset(grid)`` (SCHEMA, Functions >
Calculus).  Every SCHEMA node tree entry is a hand-written,
zero-arg-constructible subclass of :class:`CalculusNode` (the ports and
the shared evaluate pipeline live there); each pins the class-var
``_FUNCTION`` and implements one :meth:`~CalculusNode._apply_op` hook,
which handles the array/grid difference (a ``scale`` argument, ``None``
on a bare array) itself.  On datasets the ops operate on the value(s)
— a vector grid transforms all three components in lockstep; ``axis``
is the dataset axis name (``r`` / ``theta`` / ``phi``) or, on a bare
array, a numeric index (as a string CHOICE).

- gradient — shape-preserving; dataset spacing comes from the axis
  scale, output unit values-unit / scale-unit (index spacing and a
  preserved unit on bare arrays).
- diff — the axis shrinks by one; the axis scale is replaced by pair
  midpoints.
- cumsum — shape- and unit-preserving.
- cumprod — shape-preserving; requires dimensionless values.
- trapezoid — integrates along the axis per the Reducer keepdims rule
  (axis -> size 1, scale -> mean); output unit values-unit x
  scale-unit.  On a bare array the axis is reduced away (index
  spacing, unit preserved).
- pair_average — adjacent-element average; on a dataset, values and
  that axis's scale shrink by one in lockstep (the in-graph remedy for
  grid mismatch).
- smooth — NaN-aware centered rolling mean (hand-written; params:
  ``window`` INT, ``interpolate_missing`` BOOL).  With
  ``interpolate_missing`` False, positions that were NaN in the input
  stay NaN; True lets the window mean fill them from their neighbors.

Vector algebra (separate node shapes): :class:`CrossNode` /
:class:`DotNode` / :class:`MagnitudeNode` operate on vector-variant
grids (strict: exactly the three canonical ``VECTOR_COMPONENTS`` keys)
sharing one aligned grid; dot yields a scalar variant (value array
named ``dot``), cross yields a vector variant under the same canonical
names, and magnitude yields a scalar variant (its one value
array, addressed as ``values``) from its one vector input.  Component units must be
uniform within each input; a two-input op's output unit is the product
of the two, and magnitude's is the components' own unit.
:class:`NullPointsNode` locates magnetic null points in a vector-variant
grid via the trilinear method (``base/nullpoints.py``), returning a
``dataset(mesh)`` point cloud carrying each null's type, spiral flag,
Jacobian determinant, residual, and unit ``spine`` / ``fan_normal``
vectors.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np
from astropy import units as u

from ... import geometry, nullpoints
from ...align import REMEDY, scale_mismatch_detail, scales_close
from ...dataset import AXIS_NAMES, VECTOR_COMPONENTS, GridDataset
from ...errors import AlignmentError, ValidationError
from ...mesh import MeshDataset
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array, Number
from ...quantity import to_unit
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require
from .registry_entries import (
    ARRAY_AXIS_CHOICES,
    CALCULUS,
    live_rtol,
    pair_average,
    rolling_nanmean,
)

_ICON = "mdi.math-integral"

_D = u.dimensionless_unscaled

#: The axis CHOICE domain (dataset names + the shared numeric-index
#: vocabulary for bare arrays).
_AXIS_CHOICES: tuple[str, ...] = (*AXIS_NAMES, *ARRAY_AXIS_CHOICES)


def _midpoints(scale: u.Quantity) -> u.Quantity:
    """Pair midpoints of a 1-D scale (length shrinks by one)."""
    v = scale.value
    return u.Quantity(0.5 * (v[:-1] + v[1:]), scale.unit)


class CalculusNode(FunctionNode):
    """Unregistered base: neighbor-dependent sequence ops (see the
    module docstring).  Every SCHEMA node tree entry under Functions >
    Calculus is a hand-written, zero-arg-constructible subclass pinning
    the class-var :attr:`_FUNCTION` and implementing
    :meth:`_apply_op`; the shared evaluate pipeline (port, params, the
    array/grid iteration) stays here.

    Parameters (declared, shared by every subclass)
    -------------------------------------------------
    axis : CHOICE
        ``r`` / ``theta`` / ``phi`` on datasets; a numeric index (as a
        string) on bare arrays.
    """

    __slots__ = ()

    #: The pinned function name; set per subclass, never on this base.
    _FUNCTION: ClassVar[str] = ""

    @property
    def function(self) -> str:
        """The pinned function name (SCHEMA § Naming)."""
        return type(self)._FUNCTION

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"), Kind("dataset", "grid")),
                doc="The array or grid to operate on",
            ),
        )

    @staticmethod
    def _base_params() -> tuple[Parameter, ...]:
        """The params every Calculus node declares."""
        return (Parameter("axis", ParamKind.CHOICE, choices=list(_AXIS_CHOICES)),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._base_params())

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """The precise kind is input-dependent (dataset(grid) or
        primitive(array)); Rule 1 accepts an edge when either candidate
        matches the destination port."""
        return (Kind("dataset"), Kind("primitive", "array"))

    # -- the per-op hook -------------------------------------------------

    @abstractmethod
    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        """Apply this op to raw values ``v`` along axis ``ax``.

        Overridden by every subclass -- no cross-op name dispatch
        remains: the same hook serves both the bare-array path
        (``scale`` is ``None``) and the grid path (``scale`` is that
        axis's coordinate Quantity), branching on ``scale is None``
        itself where the two differ (gradient's spacing, diff/
        pair_average's midpoint tracking, trapezoid's keepdims rule).

        Parameters
        ----------
        v : ndarray
            The component's raw values.
        ax : int
            The axis index to operate along.
        unit : UnitBase
            The component's unit.
        scale : Quantity or None
            The axis's coordinate scale on a grid; ``None`` on a bare
            array.

        Returns
        -------
        out : ndarray
            The transformed values.
        out_unit : UnitBase
            The output unit.
        out_scale : Quantity or None
            The axis's replacement scale (grid-only; ``None`` when the
            scale is unaffected, or on a bare array where it is
            ignored by the caller).
        """

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if isinstance(x, Array):
                return self._eval_array(x)
            if isinstance(x, GridDataset):
                return self._eval_grid(x)
            raise evaluation_error(
                self,
                f"expected a primitive array or dataset(grid); got {type(x).__name__}",
            )

    def _axis_index(self, x: Array | GridDataset) -> int:
        value = self.params["axis"].value
        require(self, bool(value), "no axis selected")
        axis = str(value)
        if isinstance(x, GridDataset):
            require(
                self,
                axis in AXIS_NAMES,
                f"axis {axis!r} is not a dataset axis (r / theta / phi)",
            )
            return AXIS_NAMES.index(axis)
        require(
            self,
            axis not in AXIS_NAMES,
            f"axis {axis!r} names a dataset axis; a bare array takes a "
            "numeric axis index",
        )
        ax = int(axis)
        require(self, ax < x.ndim, f"axis {ax} out of range for a {x.ndim}-D array")
        return ax

    # -- bare arrays -------------------------------------------------------

    def _eval_array(self, x: Array) -> Array | Number:
        ax = self._axis_index(x)
        q = x.quantity
        with np.errstate(all="ignore"):
            out, unit, _out_scale = self._apply_op(q.value, ax, q.unit, None)
        if np.ndim(out) == 0:
            return Number(u.Quantity(out, unit))
        return Array(u.Quantity(out, unit, dtype=None, copy=False))

    # -- grids -------------------------------------------------------------

    def _eval_grid(self, x: GridDataset) -> GridDataset:
        require(
            self,
            x.variant != "mesh",
            "a mesh grid has no value array for Calculus to operate on",
        )
        ax = self._axis_index(x)
        scale = x.scales[ax]
        out_scales = list(x.scales)
        values: dict[str, u.Quantity] = {}
        with np.errstate(all="ignore"):
            for key, q in x.values.items():
                out, unit, out_scale = self._apply_op(q.value, ax, q.unit, scale)
                values[key] = u.Quantity(out, unit, dtype=None, copy=False)
                if out_scale is not None:
                    out_scales[ax] = out_scale
        return GridDataset(out_scales[0], out_scales[1], out_scales[2], values)

    # -- op helpers shared by more than one hook ----------------------------

    def _require_dimensionless(self, unit: u.UnitBase, what: str) -> None:
        require(
            self,
            u.Unit(unit).is_equivalent(_D),
            f"{what} requires dimensionless values; got unit {unit!r} "
            "(units would otherwise change per element)",
        )


# ---------------------------------------------------------------------------
# The seven hand-written ops
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Gradient",
)
class GradientNode(CalculusNode):
    """``gradient`` — shape-preserving; a grid's spacing comes from the
    axis scale (index spacing, unit preserved, on a bare array)."""

    __slots__ = ()

    _FUNCTION = "gradient"

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        if scale is None:
            return np.gradient(v, axis=ax), unit, None
        require(self, scale.size >= 2, "gradient needs at least 2 points on the axis")
        return np.gradient(v, scale.value, axis=ax), unit / scale.unit, None


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Diff",
)
class DiffNode(CalculusNode):
    """``diff`` — the axis shrinks by one; a grid's axis scale is
    replaced by pair midpoints."""

    __slots__ = ()

    _FUNCTION = "diff"

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        require(self, v.shape[ax] >= 2, "diff needs at least 2 points")
        out = np.diff(v, axis=ax)
        out_scale = None if scale is None else _midpoints(scale)
        return out, unit, out_scale


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Cumsum",
)
class CumsumNode(CalculusNode):
    """``cumsum`` — shape- and unit-preserving."""

    __slots__ = ()

    _FUNCTION = "cumsum"

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        return np.cumsum(v, axis=ax), unit, None


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Cumprod",
)
class CumprodNode(CalculusNode):
    """``cumprod`` — shape-preserving; requires dimensionless values."""

    __slots__ = ()

    _FUNCTION = "cumprod"

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        self._require_dimensionless(unit, "cumprod")
        return np.cumprod(v, axis=ax), _D, None


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Trapezoid",
)
class TrapezoidNode(CalculusNode):
    """``trapezoid`` — integrates along the axis per the Reducer
    keepdims rule on a grid (axis -> size 1, scale -> mean); on a bare
    array the axis is reduced away entirely (index spacing)."""

    __slots__ = ()

    _FUNCTION = "trapezoid"

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        if scale is None:
            return np.trapezoid(v, axis=ax), unit, None
        out = np.expand_dims(np.trapezoid(v, x=scale.value, axis=ax), ax)
        out_scale = u.Quantity(np.mean(scale.value, keepdims=True), scale.unit)
        return out, unit * scale.unit, out_scale


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Pair Average",
)
class PairAverageNode(CalculusNode):
    """``pair_average`` — adjacent-element average; on a grid, values
    and that axis's scale shrink by one in lockstep (the in-graph
    remedy for grid mismatch)."""

    __slots__ = ()

    _FUNCTION = "pair_average"

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        require(self, v.shape[ax] >= 2, "pair_average needs at least 2 points")
        out = pair_average(v, axis=ax)
        out_scale = None if scale is None else _midpoints(scale)
        return out, unit, out_scale


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Calculus"),
    name="Smooth",
)
class SmoothNode(CalculusNode):
    """``smooth`` — NaN-aware centered rolling mean (``window``,
    ``interpolate_missing``; see the module docstring)."""

    __slots__ = ()

    _FUNCTION = "smooth"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("window", ParamKind.INT, 3, minimum=1),
                Parameter("interpolate_missing", ParamKind.BOOL, False),
            )
        )

    def _apply_op(
        self,
        v: np.ndarray,
        ax: int,
        unit: u.UnitBase,
        scale: u.Quantity | None,
    ) -> tuple[np.ndarray, u.UnitBase, u.Quantity | None]:
        window = self.params["window"].value or 3
        require(self, window >= 1, f"smooth window must be >= 1; got {window}")
        out = rolling_nanmean(v, ax, int(window))
        if not bool(self.params["interpolate_missing"].value):
            out = np.where(np.isnan(np.asarray(v, dtype=float)), np.nan, out)
        return out, unit, None


# ---------------------------------------------------------------------------
# Vector algebra
# ---------------------------------------------------------------------------


class _VectorAlgebraBase(FunctionNode):
    """Shared machinery for Cross and Dot on vector-variant grids."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port("a", (Kind("dataset", "grid"),), doc="First vector field"),
            Port("b", (Kind("dataset", "grid"),), doc="Second vector field"),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    def _require_vector(self, ds: object, port: str) -> GridDataset:
        """Require ``ds`` to be a vector-variant grid, returning it typed."""
        if not isinstance(ds, GridDataset) or not ds.is_vector:
            raise evaluation_error(
                self,
                f"port {port!r} requires a vector-variant "
                f"dataset(grid); got "
                f"{getattr(ds, 'variant', type(ds).__name__)}",
            )
        return ds

    def _vector_components(
        self, a: object, b: object
    ) -> tuple[GridDataset, tuple[u.Quantity, ...], tuple[u.Quantity, ...]]:
        """Validate the pair and return aligned, unit-uniform components.

        Both inputs must be vector-variant grids of one shape whose
        per-axis scales are elementwise close (``align.rtol``); each
        input's three components are converted to its first component's
        unit.
        """
        for port, ds in (("a", a), ("b", b)):
            self._require_vector(ds, port)
        assert isinstance(a, GridDataset) and isinstance(b, GridDataset)
        if a.shape != b.shape:
            raise AlignmentError(
                f"vector grids differ in shape: {a.shape} vs {b.shape}",
                remedy=REMEDY,
            )
        rtol = live_rtol()
        for ax, name in enumerate(AXIS_NAMES):
            if a.shape[ax] > 1 and not scales_close(a.scales[ax], b.scales[ax], rtol):
                raise AlignmentError(
                    f"axis {name}: shapes agree but the two grids' scales are "
                    "outside tolerance: "
                    f"{scale_mismatch_detail(a.scales[ax], b.scales[ax], rtol)}",
                    remedy=REMEDY,
                )
        return a, self._uniform(a, "a"), self._uniform(b, "b")

    def _uniform(self, ds: GridDataset, port: str) -> tuple[u.Quantity, ...]:
        """The three canonical components (name-based, in
        ``VECTOR_COMPONENTS`` order -- a vector grid's dict order is
        not guaranteed to be canonical), converted to the first one's
        unit."""
        comps = [ds.component(n) for n in VECTOR_COMPONENTS]
        unit = comps[0].unit
        out = [comps[0]]
        for q in comps[1:]:
            try:
                out.append(to_unit(q, unit))
            except ValidationError as exc:
                raise evaluation_error(
                    self,
                    f"port {port!r}: vector components carry incompatible "
                    f"units ({[str(c.unit) for c in comps]}); convert them "
                    "to a common unit first",
                ) from exc
        return tuple(out)


@register_node(
    family="functions",
    icon="mdi.close-box-outline",
    menu_path=("Functions", "Calculus"),
    name="Cross",
)
class CrossNode(_VectorAlgebraBase):
    """Cross product of two vector-variant grids: ``a x b`` per point,
    on ``a``'s grid, under the canonical ``VECTOR_COMPONENTS`` names;
    output unit is the product of the two."""

    __slots__ = ()

    def evaluate(self, inputs: dict[str, object]) -> GridDataset:
        with guard(self):
            a = get_input(self, inputs, "a")
            b = get_input(self, inputs, "b")
            anchor, (ar, at, ap), (br, bt, bp) = self._vector_components(a, b)
            unit = ar.unit * br.unit
            with np.errstate(all="ignore"):
                cr = at.value * bp.value - ap.value * bt.value
                ct = ap.value * br.value - ar.value * bp.value
                cp = ar.value * bt.value - at.value * br.value
            return GridDataset(
                anchor.r,
                anchor.t,
                anchor.p,
                {
                    VECTOR_COMPONENTS[0]: u.Quantity(cr, unit, dtype=None, copy=False),
                    VECTOR_COMPONENTS[1]: u.Quantity(ct, unit, dtype=None, copy=False),
                    VECTOR_COMPONENTS[2]: u.Quantity(cp, unit, dtype=None, copy=False),
                },
            )


@register_node(
    family="functions",
    icon="mdi.circle-small",
    menu_path=("Functions", "Calculus"),
    name="Dot",
)
class DotNode(_VectorAlgebraBase):
    """Dot product of two vector-variant grids: a scalar-variant grid on
    ``a``'s grid (value array named ``dot``); output unit is the product
    of the two."""

    __slots__ = ()

    def evaluate(self, inputs: dict[str, object]) -> GridDataset:
        with guard(self):
            a = get_input(self, inputs, "a")
            b = get_input(self, inputs, "b")
            anchor, (ar, at, ap), (br, bt, bp) = self._vector_components(a, b)
            unit = ar.unit * br.unit
            with np.errstate(all="ignore"):
                out = ar.value * br.value + at.value * bt.value + ap.value * bp.value
            return GridDataset(
                anchor.r,
                anchor.t,
                anchor.p,
                {"dot": u.Quantity(out, unit, dtype=None, copy=False)},
            )


@register_node(
    family="functions",
    icon="mdi.vector-line",
    menu_path=("Functions", "Calculus"),
    name="Magnitude",
)
class MagnitudeNode(_VectorAlgebraBase):
    """Euclidean magnitude of a vector-variant grid: a scalar-variant
    grid on ``v``'s own grid (its one value array, addressed as
    ``values``), in the unit of the components."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (Port("v", (Kind("dataset", "grid"),), doc="Vector field"),)

    def evaluate(self, inputs: dict[str, object]) -> GridDataset:
        with guard(self):
            v = get_input(self, inputs, "v")
            self._require_vector(v, "v")
            assert isinstance(v, GridDataset)
            vr, vt, vp = self._uniform(v, "v")
            with np.errstate(all="ignore"):
                out = np.sqrt(vr.value**2 + vt.value**2 + vp.value**2)
            return GridDataset(
                v.r,
                v.t,
                v.p,
                {"magnitude": u.Quantity(out, vr.unit, dtype=None, copy=False)},
            )


def _dedupe_seam_nulls(r0: np.ndarray, t0: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Keep-mask dropping physically duplicate nulls that
    ``nullpoints.find_nulls``'s index-space dedupe cannot see: an
    unwrapped ``phi`` scale that closes a full circle (``phi=0`` and
    ``phi=2*pi`` are the same physical point but far apart in index
    space) can make both edge cells report the same null. Two nulls
    are duplicates when ``|dr| < 1e-9 * max(|r|, 1)``, ``|dtheta| <
    1e-9``, and ``|dphi mod 2*pi| < 1e-9``; the first occurrence is
    kept. This never wraps ``phi`` during the cell search itself (the
    module's own no-wrap rule) -- it only merges duplicates the search
    already found on both sides of an unwrapped seam."""
    n = r0.shape[0]
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return keep
    r_scale = max(float(np.max(np.abs(r0))), 1.0)
    two_pi = 2.0 * np.pi
    for a in range(n):
        if not keep[a]:
            continue
        for b in range(a + 1, n):
            if not keep[b]:
                continue
            dr = abs(r0[a] - r0[b])
            dt = abs(t0[a] - t0[b])
            dp = abs(((p0[a] - p0[b] + np.pi) % two_pi) - np.pi)
            if dr < 1e-9 * r_scale and dt < 1e-9 and dp < 1e-9:
                keep[b] = False
    return keep


def _set_point_array(mesh: Any, name: str, arr: np.ndarray) -> None:
    """Attach a point array, working around pyvista's refusal to hold
    a zero-length **multi**-component array (the zero-null case's
    empty ``spine`` / ``fan_normal``) by going straight to the
    underlying vtk array instead."""
    arr = np.asarray(arr)
    if arr.size == 0 and arr.ndim == 2:
        from vtkmodules.util.numpy_support import numpy_to_vtk

        vtk_arr = numpy_to_vtk(arr, deep=True)
        vtk_arr.SetName(name)
        vtk_arr.SetNumberOfComponents(arr.shape[1])
        mesh.GetPointData().AddArray(vtk_arr)
    else:
        mesh.point_data[name] = arr


@register_node(
    family="functions",
    icon="mdi.circle-double",
    menu_path=("Functions", "Calculus"),
    name="Null Points",
)
class NullPointsNode(_VectorAlgebraBase):
    """``[v: dataset(grid)] -> dataset(mesh)`` -- magnetic null points
    of a vector-variant grid, found by the trilinear method (Haynes &
    Parnell 2007, ``base/nullpoints.py``): a vectorized sign-change
    filter over every cell, a bilinear face-curve existence test per
    candidate cell, and Newton refinement on the trilinear
    interpolant.  The method is the trilinear null-point finder of
    Haynes & Parnell 2007 as implemented in PlasmaPy's
    ``plasmapy.analysis.nullpoint``, written independently here without
    that dependency.

    The output is a point cloud (``dataset(mesh)``, one point per
    null) carrying six point arrays, in this order (Plot colors by the
    first array):

    - ``type`` -- ``+1`` positive / B-type (``det(J) < 0``), ``-1``
      negative / A-type (``det(J) > 0``), ``0`` degenerate.
    - ``spiral`` -- ``1`` iff the two non-spine eigenvalues are a
      complex conjugate pair, else ``0``.
    - ``det`` -- the physical Jacobian's determinant.
    - ``residual`` -- the dimensionless Newton residual.
    - ``spine`` -- the unit spine eigenvector.
    - ``fan_normal`` -- the unit normal to the fan plane.

    ``spine`` and ``fan_normal`` are stored in the local orthonormal
    spherical frame (r-hat, theta-hat, phi-hat) at each null, exactly
    like every other 3-component mesh array (rotated by
    :func:`~_pva.base.mesh.to_cartesian` on demand) -- valid because a
    null has ``v = 0`` there, so the frame-rotation terms in the
    Jacobian vanish and the eigenvalues/eigenvectors are the physical
    ones. ``phi`` is not treated as periodic during the cell search
    itself (a MAS ``phi`` scale already carries its own seam overlap);
    a null straddling an unwrapped seam is not found. A null that the
    unwrapped search happens to report from *both* edges of a full
    ``phi`` circle (``phi=0`` and ``phi=2*pi`` are the same physical
    point) is merged into one -- a physical, not index-space, dedupe
    pass after positions are computed.

    Feeding this node MAS ``br``/``bt``/``bp`` files: Vector Field
    the three readers, then Read, then wire the result here.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (Port("v", (Kind("dataset", "grid"),), doc="Vector field"),)

    def output_kind(self) -> Kind:
        return Kind("dataset", "mesh")

    def evaluate(self, inputs: dict[str, object]) -> MeshDataset:
        with guard(self):
            v = self._require_vector(get_input(self, inputs, "v"), "v")
            vr, vt, vp = self._uniform(v, "v")
            require(
                self,
                all(n >= 2 for n in v.shape),
                "Null Points needs at least 2 points along every axis",
            )
            r = geometry._axis_native(v.r, u.R_sun)
            t = geometry._axis_native(v.t, u.rad)
            p = geometry._axis_native(v.p, u.rad)
            comp_unit = vr.unit

            found = nullpoints.find_nulls(vr.value, vt.value, vp.value)
            units = {
                "type": _D,
                "spiral": _D,
                "det": comp_unit**3 / u.R_sun**3,
                "residual": _D,
                "spine": _D,
                "fan_normal": _D,
            }

            import pyvista as pv

            n = found.cells.shape[0]
            if n == 0:
                mesh = pv.PolyData(np.empty((0, 3), dtype=np.float64))
                _set_point_array(mesh, "type", np.empty((0,), dtype=np.int64))
                _set_point_array(mesh, "spiral", np.empty((0,), dtype=np.int64))
                _set_point_array(mesh, "det", np.empty((0,), dtype=np.float64))
                _set_point_array(mesh, "residual", np.empty((0,), dtype=np.float64))
                _set_point_array(mesh, "spine", np.empty((0, 3), dtype=np.float64))
                _set_point_array(mesh, "fan_normal", np.empty((0, 3), dtype=np.float64))
                return MeshDataset(mesh, units)

            i, j, k = found.cells[:, 0], found.cells[:, 1], found.cells[:, 2]
            xx, yy, zz = found.xi[:, 0], found.xi[:, 1], found.xi[:, 2]
            with np.errstate(all="ignore"):
                r0 = r[i] + xx * (r[i + 1] - r[i])
                t0 = t[j] + yy * (t[j + 1] - t[j])
                p0 = p[k] + zz * (p[k + 1] - p[k])
            residual = found.residual

            seam_keep = _dedupe_seam_nulls(r0, t0, p0)
            if not np.all(seam_keep):
                i, j, k = i[seam_keep], j[seam_keep], k[seam_keep]
                xx, yy, zz = xx[seam_keep], yy[seam_keep], zz[seam_keep]
                r0, t0, p0 = r0[seam_keep], t0[seam_keep], p0[seam_keep]
                residual = residual[seam_keep]
            n = r0.shape[0]

            types = np.empty(n, dtype=np.int64)
            spirals = np.empty(n, dtype=np.int64)
            dets = np.empty(n, dtype=np.float64)
            spines = np.empty((n, 3), dtype=np.float64)
            fans = np.empty((n, 3), dtype=np.float64)
            for m in range(n):
                ii, jj, kk = int(i[m]), int(j[m]), int(k[m])
                c1 = vr.value[ii : ii + 2, jj : jj + 2, kk : kk + 2]
                c2 = vt.value[ii : ii + 2, jj : jj + 2, kk : kk + 2]
                c3 = vp.value[ii : ii + 2, jj : jj + 2, kk : kk + 2]
                j_xi = nullpoints.cell_jacobian(
                    c1, c2, c3, np.array([xx[m], yy[m], zz[m]])
                )
                delta = np.array(
                    [r[ii + 1] - r[ii], t[jj + 1] - t[jj], p[kk + 1] - p[kk]]
                )
                h = np.array([1.0, r0[m], r0[m] * max(np.sin(t0[m]), 1e-12)])
                physical_j = j_xi / (delta * h)[np.newaxis, :]
                type_, spiral, det, spine, fan = nullpoints.classify(physical_j)
                types[m] = type_
                spirals[m] = spiral
                dets[m] = det
                spines[m] = spine
                fans[m] = fan

            mesh = pv.PolyData(np.column_stack([r0, t0, p0]))
            mesh.point_data["type"] = types
            mesh.point_data["spiral"] = spirals
            mesh.point_data["det"] = dets
            mesh.point_data["residual"] = residual
            mesh.point_data["spine"] = spines
            mesh.point_data["fan_normal"] = fans
            return MeshDataset(mesh, units)


__all__ = [
    "CalculusNode",
    "CrossNode",
    "DotNode",
    "MagnitudeNode",
    "NullPointsNode",
    "GradientNode",
    "DiffNode",
    "CumsumNode",
    "CumprodNode",
    "TrapezoidNode",
    "PairAverageNode",
    "SmoothNode",
]

# Sanity: every CALCULUS entry has exactly one hand-written subclass
# above -- catches a drifted list at import time.
assert {
    "gradient",
    "diff",
    "cumsum",
    "cumprod",
    "trapezoid",
    "pair_average",
    "smooth",
} == set(CALCULUS)
