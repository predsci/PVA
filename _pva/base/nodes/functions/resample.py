"""Downsample / Upsample: geometry-changing dataset resampling (SCHEMA,
Functions > Dataset).

Two self-contained Function nodes filling the gap Reducers/Calculus/
Structural leave open: nothing in the graph thins a point cloud or
refines a curve/surface/grid's own geometry today (Decimate thins
faces only; Sample probes one mesh onto another; Random is the only
other RNG site, ``base/nodes/primitives.py:598-616`` — its ``seed``
idiom is copied here verbatim: ``None`` draws fresh OS entropy each
evaluation, a set seed reproduces identically).

``DownsampleNode`` ``[x: dataset] -> dataset(grid)|dataset(stack)``
------------------------------------------------------------------
Per-kind semantics (``mode`` CHOICE ``random`` | ``stride``):

======================  =================================  ============================
Input                   random                              stride
======================  =================================  ============================
1-D stack               point subset                        point subset
2-D stack / FieldLines  subset of **lines** (axis 0)         thin **points per line** (axis 1)
SurfaceDataset          point subset, faces dropped          point subset, faces dropped
GridDataset             flattens to a 1-D stack of points    per-axis stride, stays a grid
======================  =================================  ============================

Faces are dropped on any point-count change (the `~_pva.base.dataset.
SurfaceDataset` "faces rule", `~_pva.base.dataset.rebuild_stack`;
Decimate is the face-preserving alternative for thinning a mesh).
``count`` wins over ``fraction`` when both are set; the result must
keep at least one point/line, else `~_pva.base.errors.EvaluationError`.

``UpsampleNode`` ``[x: dataset] -> dataset(grid)|dataset(stack)|dataset(surface)``
-----------------------------------------------------------------------------------
- field lines / 2-D stacks: refined **along each line** (``factor``,
  ``line_method`` linear/cubic/pchip) — geometry is interpolated in
  **Cartesian** (:func:`~_pva.base.geometry.rtp_to_xyz` /
  :func:`~_pva.base.geometry.xyz_to_rtp`, the same physics/colatitude
  convention `~pyvisual.utils.geometry.spherical_to_cartesian` uses) to
  avoid the φ seam and the poles; values interpolate directly, on the
  same index parameter. A NaN-padded line (mapflpy trace padding) only
  interpolates its finite prefix, re-padded with NaN to the batch's
  common width afterward. A 1-D stack is one ordered polyline (an
  Accumulator's picked points, a Line shape): refined along its point
  order the same way and returned as a 1-D stack.
- surfaces: ``to_mesh`` → ``triangulate().subdivide(subdivisions,
  subfilter=surface_method)`` → ``from_mesh`` (``surface_method``
  linear/loop/butterfly).
- grids: each axis refined independently, ``n' = (n - 1) * factor + 1``
  via `numpy.linspace` over the axis's own range (a size-1 axis stays
  size 1); every value array resampled onto the refined grid with
  `scipy.interpolate.RegularGridInterpolator` (``grid_method``
  linear/nearest/cubic).

Both nodes are array-family in/out: the default ``coerce_inputs``
(SCHEMA § ``dataset(mesh)``) demotes a wired `~_pva.base.mesh.
MeshDataset` for free, so a mesh-native producer works unmodified.

The third Functions > Dataset entry, Volume Patch, lives in its own
module (``volume.py``) -- a trilinear-interpolated ``dataset(volume)``
cube out of a 3-D grid, not a resampling of the input's own geometry.
"""

from __future__ import annotations

from collections.abc import Iterable

import astropy.units as u
import numpy as np

from ...dataset import (
    AXIS_NAMES,
    GridDataset,
    StackDataset,
    SurfaceDataset,
    rebuild_stack,
)
from ...geometry import _axis_native, rtp_to_xyz, xyz_to_rtp
from ...mesh import from_mesh, to_mesh
from ...params import Parameter, ParamKind, ParameterSet
from ...quantity import is_dimensionless, to_unit
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require
from .mesh_filters import _ensure_polydata

__all__ = [
    "DownsampleNode",
    "UpsampleNode",
    "random_indices",
    "stride_indices",
    "interp_line",
    "upsample_line",
    "upsample_grid",
]

_MENU: tuple[str, str] = ("Functions", "Dataset")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested directly)
# ---------------------------------------------------------------------------


def random_indices(
    n: int, *, count: int | None, fraction: float | None, seed: int | None
) -> np.ndarray:
    """A sorted, no-replacement random index subset of ``range(n)``.

    ``count`` wins over ``fraction`` when both are given. The seed
    idiom mirrors the Random primitive (``base/nodes/primitives.py``):
    ``seed=None`` draws fresh OS entropy on every call; a set seed
    reproduces identically.

    Parameters
    ----------
    n : int
        The population size.
    count : int or None
        An explicit sample count; wins over ``fraction`` when not
        ``None``.
    fraction : float or None
        A sample fraction of ``n`` (rounded to the nearest int), used
        only when ``count`` is ``None``.
    seed : int or None
        The RNG seed; ``None`` draws fresh entropy.

    Returns
    -------
    numpy.ndarray
        Sorted ``int64`` indices into ``range(n)``, no duplicates.

    Raises
    ------
    ValueError
        If neither ``count`` nor ``fraction`` is given, ``count`` is
        negative, or ``count`` exceeds ``n``.
    """
    if count is not None:
        k = int(count)
        if k < 0:
            raise ValueError(f"count must be >= 0; got {k}")
        if k > n:
            raise ValueError(f"count {k} exceeds the available {n} points")
    elif fraction is not None:
        k = int(round(float(fraction) * n))
        k = max(0, min(k, n))
    else:
        raise ValueError("random_indices requires count or fraction")
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    idx.sort()
    return idx.astype(np.int64)


def stride_indices(n: int, stride: int) -> np.ndarray:
    """``[0, stride, 2*stride, ...]`` — every ``stride``-th index of
    ``range(n)``."""
    return np.arange(0, n, stride, dtype=np.int64)


def interp_line(
    x_old: np.ndarray,
    x_new: np.ndarray,
    points_xyz: np.ndarray,
    values: dict[str, np.ndarray],
    method: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Interpolate one polyline's Cartesian points and value arrays from
    the parameter ``x_old`` onto ``x_new``.

    ``'linear'`` uses `numpy.interp` (NaN outside ``[x_old[0],
    x_old[-1]]`` is *not* produced -- the ends clamp; callers that need
    NaN beyond reach mask it themselves), ``'cubic'``
    `scipy.interpolate.CubicSpline`, ``'pchip'``
    `scipy.interpolate.PchipInterpolator`; every value array
    interpolates the same way, on the same parameter, as the geometry.

    Parameters
    ----------
    x_old : ndarray, shape (N,)
        The strictly increasing parameter of the input points.
    x_new : ndarray, shape (K,)
        The parameter values to evaluate at.
    points_xyz : ndarray, shape (3, N)
        Cartesian x/y/z rows.
    values : mapping of str to ndarray, shape (N,)
        Named per-point value arrays.
    method : {'linear', 'cubic', 'pchip'}

    Returns
    -------
    (xyz, values) : (ndarray (3, K), dict of str to ndarray (K,))

    Raises
    ------
    ValueError
        If ``method`` is unrecognized, or (propagated from scipy) a
        line has too few points for the requested method.
    """

    def _interp(y: np.ndarray) -> np.ndarray:
        if method == "linear":
            return np.interp(x_new, x_old, y)
        if method == "cubic":
            from scipy.interpolate import CubicSpline

            return CubicSpline(x_old, y)(x_new)
        if method == "pchip":
            from scipy.interpolate import PchipInterpolator

            return PchipInterpolator(x_old, y)(x_new)
        raise ValueError(f"unknown line method {method!r}")

    xyz_new = np.stack([_interp(points_xyz[i]) for i in range(3)], axis=0)
    values_new = {name: _interp(np.asarray(arr)) for name, arr in values.items()}
    return xyz_new, values_new


def upsample_line(
    points_xyz: np.ndarray,
    values: dict[str, np.ndarray],
    factor: int,
    method: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Refine one polyline's Cartesian points (and its per-point value
    arrays) by ``factor``.

    ``N' = (N - 1) * factor + 1`` points, parameterized by the original
    point index (``0 .. N - 1``): ``'linear'`` uses `numpy.interp`,
    ``'cubic'`` `scipy.interpolate.CubicSpline`, ``'pchip'``
    `scipy.interpolate.PchipInterpolator` — every value array
    interpolates the same way, on the same parameter, as the geometry.

    Parameters
    ----------
    points_xyz : ndarray, shape (3, N)
        Cartesian x/y/z rows (N >= 2).
    values : mapping of str to ndarray, shape (N,)
        Named per-point value arrays.
    factor : int
        The refinement factor.
    method : {'linear', 'cubic', 'pchip'}

    Returns
    -------
    (xyz, values) : (ndarray (3, N'), dict of str to ndarray (N',))

    Raises
    ------
    ValueError
        If ``method`` is unrecognized, or (propagated from scipy) a
        line has too few points for the requested method.
    """
    n = points_xyz.shape[1]
    n_new = (n - 1) * factor + 1
    x_old = np.arange(n, dtype=np.float64)
    x_new = np.linspace(0.0, float(n - 1), n_new)
    return interp_line(x_old, x_new, points_xyz, values, method)


def upsample_grid(
    r: np.ndarray,
    t: np.ndarray,
    p: np.ndarray,
    values: dict[str, np.ndarray],
    factor: int,
    method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Refine a rectilinear grid's three axes and resample every value
    array onto the result.

    Each axis refines independently by **per-interval subdivision**:
    every existing interval ``[axis[i], axis[i + 1]]`` gets ``factor -
    1`` evenly spaced points inserted inside it, so the original
    samples all survive and each interval's local density is respected
    (a stretched axis stays stretched -- this is not a uniform
    `numpy.linspace` over the axis's overall range). A size-1 axis
    (no intervals) stays size 1. Either way the count is
    ``n' = (n - 1) * factor + 1``. Every value array resamples onto the
    refined grid with `scipy.interpolate.RegularGridInterpolator`.

    Parameters
    ----------
    r, t, p : ndarray, 1-D
        The three axis scales, strictly monotonic.
    values : mapping of str to ndarray, shape (len(r), len(t), len(p))
        Named value arrays.
    factor : int
        The refinement factor.
    method : {'linear', 'nearest', 'cubic'}
        Forwarded to `~scipy.interpolate.RegularGridInterpolator`.

    Returns
    -------
    (r, t, p, values) : the refined axes and resampled value arrays.
    """
    from scipy.interpolate import RegularGridInterpolator

    def _refine(axis: np.ndarray) -> np.ndarray:
        if axis.size < 2:
            return axis.copy()
        segments = [
            np.linspace(axis[i], axis[i + 1], factor, endpoint=False)
            for i in range(axis.size - 1)
        ]
        return np.concatenate([*segments, axis[-1:]])

    r_new, t_new, p_new = _refine(r), _refine(t), _refine(p)
    out_shape = (r_new.size, t_new.size, p_new.size)
    rr, tt, pp = np.meshgrid(r_new, t_new, p_new, indexing="ij")
    query = np.stack([rr.ravel(), tt.ravel(), pp.ravel()], axis=-1)

    values_new: dict[str, np.ndarray] = {}
    for name, arr in values.items():
        interp = RegularGridInterpolator((r, t, p), arr, method=method)
        values_new[name] = interp(query).reshape(out_shape)
    return r_new, t_new, p_new, values_new


# ---------------------------------------------------------------------------
# Quantity <-> native helper (Upsample's Cartesian round trip only --
# Downsample never leaves the dataset's own units, and the grid branch
# of Upsample interpolates directly in each axis's own unit)
# ---------------------------------------------------------------------------


def _requantify_axis(
    native: np.ndarray, original: u.Quantity, target: u.UnitBase
) -> u.Quantity:
    """Inverse of :func:`~_pva.base.geometry._axis_native`: wrap
    ``native`` values (given in ``target``, unless ``original`` was
    dimensionless) back into ``original``'s own unit."""
    if is_dimensionless(original):
        return u.Quantity(native, u.dimensionless_unscaled, dtype=None, copy=False)
    return to_unit(u.Quantity(native, target, dtype=None, copy=False), original.unit)


def _require_int(node: FunctionNode, name: str) -> int:
    param = node.params[name]
    require(node, not param.is_blank, f"'{name}' is blank")
    return int(param.value)


# ---------------------------------------------------------------------------
# Downsample
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.arrow-collapse",
    menu_path=_MENU,
    name="Downsample",
)
class DownsampleNode(FunctionNode):
    """Thin a dataset's own points (module docstring: the per-kind
    semantics table).

    ``mode`` selects ``random`` (``count`` or ``fraction`` of the
    population, optional ``seed``) or ``stride`` (every ``stride``-th
    entry; a `~_pva.base.dataset.GridDataset` strides each axis
    independently via ``stride_r``/``stride_t``/``stride_p`` and stays
    a grid — every other kind uses the single ``stride`` parameter).
    Never returns a `~_pva.base.dataset.SurfaceDataset` — a point-count
    change always drops faces (`~_pva.base.dataset.rebuild_stack`);
    Decimate is the face-preserving alternative.
    """

    __slots__ = ("_input_subtype",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: The wired ``x`` port's dataset subtype ('grid' / 'stack' /
        #: 'surface'), or None while unwired/mixed/non-dataset --
        #: drives :meth:`visible_params` (SCHEMA § Plot relevance
        #: idiom, ``SetScaleNode``).
        self._input_subtype: str | None = None

    def declare_ports(self) -> Iterable[Port]:
        return (Port("x", (Kind("dataset"),), doc="The dataset to downsample"),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "mode", ParamKind.CHOICE, "random", choices=["random", "stride"]
                ),
                Parameter("count", ParamKind.INT, None, minimum=1),
                Parameter("fraction", ParamKind.FLOAT, 0.1, minimum=0.0, maximum=1.0),
                Parameter("seed", ParamKind.INT, None),
                Parameter("stride", ParamKind.INT, 2, minimum=2),
                Parameter("stride_r", ParamKind.INT, 1, minimum=1),
                Parameter("stride_t", ParamKind.INT, 1, minimum=1),
                Parameter("stride_p", ParamKind.INT, 1, minimum=1),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (Kind("dataset", "grid"), Kind("dataset", "stack"))

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        if port != "x":
            return
        if not kinds:
            self._input_subtype = None
            return
        subtypes = {k.subtype for k in kinds if k.currency == "dataset"}
        self._input_subtype = subtypes.pop() if len(subtypes) == 1 else None

    def visible_params(self) -> tuple[str, ...]:
        """``mode`` always gates its own rows: random shows ``count``/
        ``fraction``/``seed``, stride shows the stride rows -- the
        per-axis trio for a grid input, the single ``stride`` for a
        stack/surface, and both sets while the input's subtype is
        unknown (unwired, mixed, or a mesh awaiting demotion), since
        either could apply once wired."""
        if self.params["mode"].value == "random":
            return ("mode", "count", "fraction", "seed")
        subtype = self._input_subtype
        if subtype == "grid":
            return ("mode", "stride_r", "stride_t", "stride_p")
        if subtype in ("stack", "surface"):
            return ("mode", "stride")
        return ("mode", "stride", "stride_r", "stride_t", "stride_p")

    # -- evaluation ----------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if isinstance(x, GridDataset):
                return self._downsample_grid(x)
            if isinstance(x, StackDataset):
                return self._downsample_stack(x)
            raise evaluation_error(
                self, f"expected a dataset input; got {type(x).__name__}"
            )

    def _mode_indices(self, n: int) -> np.ndarray:
        """The subset index array for the current ``mode`` (random or
        stride, using the single ``stride`` row)."""
        if self.params["mode"].value == "stride":
            return stride_indices(n, _require_int(self, "stride"))
        count_param = self.params["count"]
        fraction_param = self.params["fraction"]
        seed_param = self.params["seed"]
        count = None if count_param.is_blank else int(count_param.value)
        fraction = None if fraction_param.is_blank else float(fraction_param.value)
        seed = None if seed_param.is_blank else int(seed_param.value)
        return random_indices(n, count=count, fraction=fraction, seed=seed)

    def _downsample_grid(self, x: GridDataset) -> GridDataset | StackDataset:
        if self.params["mode"].value == "stride":
            idx_r = stride_indices(x.shape[0], _require_int(self, "stride_r"))
            idx_t = stride_indices(x.shape[1], _require_int(self, "stride_t"))
            idx_p = stride_indices(x.shape[2], _require_int(self, "stride_p"))
            for axis, idx in zip(AXIS_NAMES, (idx_r, idx_t, idx_p)):
                require(
                    self, idx.size > 0, f"axis {axis}: the stride selects no points"
                )
            values = {
                name: v[np.ix_(idx_r, idx_t, idx_p)] for name, v in x.values.items()
            }
            return GridDataset(x.r[idx_r], x.t[idx_t], x.p[idx_p], values)
        # random: flattens to a 1-D stack of grid points (the
        # FilterPoints precedent, conditionals.py).
        nr, nt, npp = x.shape
        idx = self._mode_indices(nr * nt * npp)
        require(self, idx.size > 0, "the selection is empty")
        ir, it, ip = np.unravel_index(idx, (nr, nt, npp))
        values = {name: v[ir, it, ip] for name, v in x.values.items()}
        return StackDataset(x.r[ir], x.t[it], x.p[ip], values)

    def _downsample_stack(self, x: StackDataset) -> StackDataset:
        ndim = x.r.ndim
        if ndim == 1:
            idx = self._mode_indices(x.shape[0])
            require(self, idx.size > 0, "the selection is empty")
            values = {name: v[idx] for name, v in x.values.items()}
            time = x.time[idx] if x.time is not None else None
            return rebuild_stack(x, x.r[idx], x.t[idx], x.p[idx], values, time=time)
        if ndim == 2:
            if self.params["mode"].value == "random":
                # Random thins whole lines (axis 0, the entry axis) --
                # the time scale (one stamp per line) is re-indexed
                # right along with them.
                idx = self._mode_indices(x.shape[0])
                require(self, idx.size > 0, "the selection selects no lines")
                values = {name: v[idx, :] for name, v in x.values.items()}
                time = x.time[idx] if x.time is not None else None
                return rebuild_stack(
                    x, x.r[idx, :], x.t[idx, :], x.p[idx, :], values, time=time
                )
            # Stride thins points *within* each line (axis 1) -- the
            # line count (axis 0) is unchanged, so the time scale
            # carries through untouched.
            idx = stride_indices(x.shape[1], _require_int(self, "stride"))
            require(self, idx.size > 0, "the stride selects no points")
            values = {name: v[:, idx] for name, v in x.values.items()}
            return rebuild_stack(
                x, x.r[:, idx], x.t[:, idx], x.p[:, idx], values, time=x.time
            )
        raise evaluation_error(self, f"unsupported stack point rank {ndim}")


# ---------------------------------------------------------------------------
# Upsample
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.arrow-expand",
    menu_path=_MENU,
    name="Upsample",
)
class UpsampleNode(FunctionNode):
    """Refine a dataset's own geometry (module docstring: field lines /
    surfaces / grids, each with their own method CHOICE).

    A 1-D stack is taken as one ordered polyline (its point order is
    the topology) and comes back as a 1-D stack.
    """

    __slots__ = ("_input_subtype",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: See `DownsampleNode._input_subtype`.
        self._input_subtype: str | None = None

    def declare_ports(self) -> Iterable[Port]:
        return (Port("x", (Kind("dataset"),), doc="The dataset to upsample"),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("factor", ParamKind.INT, 2, minimum=2),
                Parameter(
                    "line_method",
                    ParamKind.CHOICE,
                    "linear",
                    choices=["linear", "cubic", "pchip"],
                ),
                Parameter(
                    "grid_method",
                    ParamKind.CHOICE,
                    "linear",
                    choices=["linear", "nearest", "cubic"],
                ),
                Parameter("subdivisions", ParamKind.INT, 1, minimum=1),
                Parameter(
                    "surface_method",
                    ParamKind.CHOICE,
                    "linear",
                    choices=["linear", "loop", "butterfly"],
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (
            Kind("dataset", "grid"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        )

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        if port != "x":
            return
        if not kinds:
            self._input_subtype = None
            return
        subtypes = {k.subtype for k in kinds if k.currency == "dataset"}
        self._input_subtype = subtypes.pop() if len(subtypes) == 1 else None

    def visible_params(self) -> tuple[str, ...] | None:
        subtype = self._input_subtype
        if subtype == "grid":
            return ("factor", "grid_method")
        if subtype == "surface":
            return ("subdivisions", "surface_method")
        if subtype == "stack":
            return ("factor", "line_method")
        return None

    # -- evaluation ----------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if isinstance(x, GridDataset):
                return self._upsample_grid(x)
            if isinstance(x, SurfaceDataset):
                return self._upsample_surface(x)
            if isinstance(x, StackDataset):
                if x.r.ndim == 1:
                    return self._upsample_polyline(x)
                if x.r.ndim == 2:
                    return self._upsample_lines(x)
                raise evaluation_error(self, f"unsupported stack point rank {x.r.ndim}")
            raise evaluation_error(
                self, f"expected a dataset input; got {type(x).__name__}"
            )

    def _upsample_grid(self, x: GridDataset) -> GridDataset:
        factor = _require_int(self, "factor")
        method = self.params["grid_method"].value
        values_native = {name: np.asarray(v.value) for name, v in x.values.items()}
        r_new, t_new, p_new, values_new = upsample_grid(
            x.r.value, x.t.value, x.p.value, values_native, factor, method
        )
        values_q = {
            name: u.Quantity(arr, x.values[name].unit, dtype=None, copy=False)
            for name, arr in values_new.items()
        }
        return GridDataset(
            u.Quantity(r_new, x.r.unit, dtype=None, copy=False),
            u.Quantity(t_new, x.t.unit, dtype=None, copy=False),
            u.Quantity(p_new, x.p.unit, dtype=None, copy=False),
            values_q,
        )

    def _upsample_surface(self, x: SurfaceDataset) -> SurfaceDataset:
        import pyvista as pv

        subdivisions = _require_int(self, "subdivisions")
        method = self.params["surface_method"].value
        mesh_ds = to_mesh(x)
        poly = _ensure_polydata(mesh_ds.mesh, pv)
        subdivided = poly.triangulate().subdivide(subdivisions, subfilter=method)
        result = from_mesh(mesh_ds.with_mesh(subdivided))
        if not isinstance(result, SurfaceDataset):
            raise evaluation_error(
                self, "subdivide produced a mesh with no face connectivity"
            )
        return result

    def _upsample_polyline(self, x: StackDataset) -> StackDataset:
        """A 1-D stack as a single ``(1, N)`` line through
        :meth:`_upsample_lines`, flattened back to 1-D (``rebuild_stack``
        against ``x`` keeps its plain-stack type).

        A 1-D stack's points *are* its entries (axis 0) -- unlike
        `_upsample_lines` (whose entry axis is the untouched line
        count), refining the point count here also refines the time
        scale: it is linearly interpolated (`numpy.interp`, over the
        finite prefix -- always linear regardless of ``line_method``,
        so the result stays monotonic even under a cubic/pchip
        geometry) on the same index parameterization the geometry uses.
        The finite-prefix mask comes from the **geometry** (r/t/p), the
        same one `_upsample_lines`/`upsample_line` uses internally for
        this single line -- not from ``x.time`` (always finite)
        -- so a NaN-padded stack yields the same ``n_new`` for both the
        points and the time scale (a mismatch here would otherwise
        surface as a confusing raw array-length error out of
        `StackDataset` construction instead of a clean node-level one).
        """
        as_line = StackDataset(
            x.r.reshape(1, -1),
            x.t.reshape(1, -1),
            x.p.reshape(1, -1),
            {name: v.reshape(1, -1) for name, v in x.values.items()},
        )
        out = self._upsample_lines(as_line)
        time = None
        if x.time is not None:
            factor = _require_int(self, "factor")
            r_native = _axis_native(x.r, u.R_sun)
            t_native = _axis_native(x.t, u.rad)
            p_native = _axis_native(x.p, u.rad)
            finite = np.isfinite(r_native) & np.isfinite(t_native) & np.isfinite(p_native)
            k = int(np.count_nonzero(finite))
            require(self, k >= 2, "fewer than 2 finite points to upsample")
            n_new = (k - 1) * factor + 1
            x_old = np.arange(k, dtype=np.float64)
            x_new = np.linspace(0.0, float(k - 1), n_new)
            time = u.Quantity(
                np.interp(x_new, x_old, x.time.value[:k]), u.day, dtype=None, copy=False
            )
        return rebuild_stack(
            x,
            out.r[0],
            out.t[0],
            out.p[0],
            {name: v[0] for name, v in out.values.items()},
            time=time,
        )

    def _upsample_lines(self, x: StackDataset) -> StackDataset:
        factor = _require_int(self, "factor")
        method = self.params["line_method"].value
        n_lines, _n_points = x.shape
        r_native = _axis_native(x.r, u.R_sun)
        t_native = _axis_native(x.t, u.rad)
        p_native = _axis_native(x.p, u.rad)
        value_names = list(x.values)
        values_native = {name: np.asarray(v.value) for name, v in x.values.items()}

        new_rtp: list[np.ndarray] = []
        new_values: list[dict[str, np.ndarray]] = []
        for i in range(n_lines):
            finite = (
                np.isfinite(r_native[i])
                & np.isfinite(t_native[i])
                & np.isfinite(p_native[i])
            )
            k = int(np.count_nonzero(finite))
            require(self, k >= 2, f"line {i}: fewer than 2 finite points to upsample")
            rtp_k = np.stack(
                [r_native[i, :k], t_native[i, :k], p_native[i, :k]], axis=0
            )
            xyz_k = rtp_to_xyz(rtp_k)
            line_values = {name: values_native[name][i, :k] for name in value_names}
            xyz_new, values_new = upsample_line(xyz_k, line_values, factor, method)
            new_rtp.append(xyz_to_rtp(xyz_new))
            new_values.append(values_new)

        max_width = max(rtp.shape[1] for rtp in new_rtp)
        r_out = np.full((n_lines, max_width), np.nan)
        t_out = np.full((n_lines, max_width), np.nan)
        p_out = np.full((n_lines, max_width), np.nan)
        values_out = {
            name: np.full((n_lines, max_width), np.nan) for name in value_names
        }
        for i, rtp in enumerate(new_rtp):
            width = rtp.shape[1]
            r_out[i, :width] = rtp[0]
            t_out[i, :width] = rtp[1]
            p_out[i, :width] = rtp[2]
            for name in value_names:
                values_out[name][i, :width] = new_values[i][name]

        r_q = _requantify_axis(r_out, x.r, u.R_sun)
        t_q = _requantify_axis(t_out, x.t, u.rad)
        p_q = _requantify_axis(p_out, x.p, u.rad)
        values_q = {
            name: u.Quantity(
                values_out[name], x.values[name].unit, dtype=None, copy=False
            )
            for name in value_names
        }
        # The entry axis (axis 0, the line count) is untouched by
        # refining points *within* each line -- the time scale carries
        # through unchanged.
        return rebuild_stack(x, r_q, t_q, p_q, values_q, time=x.time)
