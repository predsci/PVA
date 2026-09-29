"""Dataset payloads: GridDataset, StackDataset, FieldLines.

The ``dataset`` currency (SCHEMA, "Graph Schema"). A `GridDataset` is
the canonical rectilinear form: C-order values of shape
``(nr, nt, np)`` on exactly three 1-D strictly monotonic scales
``(r, t, p)``; rank is always 3 — a pinned or reduced axis is size 1,
never dropped. A grid carries any number (0 or more) of named value
arrays: 0 is the mesh variant, 1 is scalar, exactly the three
canonical :data:`VECTOR_COMPONENTS` keys is vector (a strict, key-set
check -- :attr:`GridDataset.is_vector` -- no positional heuristics),
and everything else (two, or three-or-more under other names) is the
**multi** variant. A `StackDataset` is a point bundle (``(r, t, p)``
point arrays sharing one shape, plus named value arrays matching it);
`FieldLines` is the trace currency, a stack of 2-D ``(M, N)`` point
arrays with an ``(M, 3, N)`` bundle convention.

Component addressing (SCHEMA, Functions > "Components")
-------------------------------------------------------
``components()`` lists a dataset's addressable components;
``component(name)`` returns the orientation-tagged Quantity — grid
scales are reshaped to ``(nr, 1, 1)`` / ``(1, nt, 1)`` / ``(1, 1, np)``
so axis orientation travels with the array; ``replace_component(name,
quantity)`` returns a **new** dataset with exactly that component
replaced and everything re-validated (a replaced scale changes the
grid).

Grid component names: ``values`` (scalar variant, an alias for its one
real key) or ``values_r`` / ``values_theta`` / ``values_phi`` (vector
variant -- the literal dict keys, canonical order) or the dataset's own
value-array names verbatim (multi variant), plus ``scale_r`` /
``scale_theta`` / ``scale_phi``. Stack component names: ``points``,
``points_r`` / ``points_t`` / ``points_p`` for the individual point
arrays, plus the value array names.

All validation failures raise
`~_pva.base.errors.ValidationError`. Dtypes are preserved
end-to-end; NaN is never special-cased here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from astropy import units as u

from .errors import ValidationError
from .quantity import as_quantity, is_dimensionless, to_unit

if TYPE_CHECKING:
    import pyvista as pv

__all__ = [
    "AXIS_NAMES",
    "SCALE_COMPONENTS",
    "VECTOR_COMPONENTS",
    "SCALE_AXES",
    "GridDataset",
    "StackDataset",
    "FieldLines",
    "SurfaceDataset",
    "VolumeDataset",
    "rebuild_stack",
]

#: Axis names, in canonical (r, theta, phi) order.
AXIS_NAMES: tuple[str, str, str] = ("r", "theta", "phi")

#: Grid scale component names, by axis.
SCALE_COMPONENTS: tuple[str, str, str] = ("scale_r", "scale_theta", "scale_phi")

#: Grid vector-variant value component names, by insertion order.
VECTOR_COMPONENTS: tuple[str, str, str] = ("values_r", "values_theta", "values_phi")

#: Scale component name -> axis index.
SCALE_AXES: dict[str, int] = {name: i for i, name in enumerate(SCALE_COMPONENTS)}

#: Stack point component names, by coordinate.
POINT_COMPONENTS: tuple[str, str, str] = ("points_r", "points_t", "points_p")


def _c_order(q: u.Quantity) -> u.Quantity:
    """Return ``q`` C-contiguous, preserving unit and dtype."""
    if q.flags["C_CONTIGUOUS"]:
        return q
    return u.Quantity(np.ascontiguousarray(q.value), q.unit, dtype=None, copy=False)


def _validate_time(time: u.Quantity | None, n: int) -> u.Quantity | None:
    """Validate + normalize a stack's optional time scale:
    ``None`` passes through; otherwise the scale must carry a
    time unit (converted to ``u.day``, MJD), be 1-D with exactly one
    stamp per **leading-axis** (axis 0, the entry axis -- N points
    of a 1-D stack, M lines of `FieldLines`; *never*
    ``bundle_axis``, which is 1 on `FieldLines`) entry, finite, and
    strictly increasing.

    Raises
    ------
    ValidationError
        On a non-time unit, wrong rank/length, a non-finite value, or
        (size > 1) a non-strictly-increasing scale.
    """
    if time is None:
        return None
    q = _c_order(as_quantity(time))
    if not q.unit.is_equivalent(u.day):
        got = "dimensionless" if is_dimensionless(q) else str(q.unit)
        raise ValidationError(
            f"time scale must carry a time unit (e.g. day); got {got}"
        )
    q = to_unit(q, u.day)
    if q.ndim != 1:
        raise ValidationError(f"time scale must be 1-D; got shape {q.shape}")
    if q.size != n:
        raise ValidationError(
            f"time scale has {q.size} entries; expected {n} (one stamp "
            "per leading-axis entry)"
        )
    if not np.all(np.isfinite(q.value)):
        raise ValidationError("time scale must be finite")
    if q.size > 1 and not np.all(np.diff(q.value) > 0):
        raise ValidationError("time scale must be strictly increasing")
    return q


def _flatten_time(q: u.Quantity, ndim: int) -> u.Quantity:
    """Accept a 1-D or orientation-tagged (singular off-axis, matching
    ``component('time')``'s own ``(n,) + (1,) * (ndim - 1)`` shape)
    time replacement, flattened to 1-D for re-validation
    (:func:`_validate_time`)."""
    if q.ndim == 1:
        return q
    if q.ndim == ndim:
        non_singular = [n for n in q.shape[1:] if n > 1]
        if not non_singular:
            return q.reshape(-1)
    raise ValidationError(
        f"replacement for 'time' must be 1-D or rank-{ndim} singular "
        f"off-axis; got shape {q.shape}"
    )


def _validate_scale(name: str, q: u.Quantity) -> u.Quantity:
    """Validate one grid scale: 1-D, non-empty, strictly monotonic."""
    if q.ndim != 1:
        raise ValidationError(f"scale {name!r} must be 1-D; got shape {q.shape}")
    if q.size == 0:
        raise ValidationError(f"scale {name!r} is empty")
    if q.size > 1:
        d = np.diff(q.value)
        if not (np.all(d > 0) or np.all(d < 0)):
            raise ValidationError(f"scale {name!r} is not strictly monotonic")
    return q


def _coerce_values(values: Mapping[str, object] | None) -> dict[str, u.Quantity]:
    """Coerce a values mapping to {str: C-order Quantity}."""
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValidationError(
            f"values must be a mapping of name -> array; got {type(values).__name__}"
        )
    out: dict[str, u.Quantity] = {}
    for name, v in values.items():
        if not isinstance(name, str):
            raise ValidationError(f"value array names must be str; got {name!r}")
        out[name] = _c_order(as_quantity(v))
    return out


def _sum_nbytes(*quantities: u.Quantity) -> int:
    return int(sum(q.nbytes for q in quantities))


@dataclass(frozen=True, eq=False)
class GridDataset:
    """A rectilinear dataset in canonical ``(nr, nt, np)`` form.

    Parameters
    ----------
    r, t, p : Quantity
        The three 1-D, strictly monotonic (increasing or decreasing)
        coordinate scales.
    values : mapping of str to Quantity, optional
        Ordered named value arrays, each of shape
        ``(len(r), len(t), len(p))``, C-order. Any number is allowed
        (module docstring): 0 is the mesh variant, 1 scalar, exactly the
        three canonical :data:`VECTOR_COMPONENTS` keys vector, else
        multi.

    Raises
    ------
    ValidationError
        On any violation of the canonical form.
    """

    r: u.Quantity
    t: u.Quantity
    p: u.Quantity
    values: Mapping[str, u.Quantity] = field(default_factory=dict)

    def __post_init__(self) -> None:
        scales = tuple(
            _validate_scale(name, _c_order(as_quantity(q)))
            for name, q in zip(("r", "t", "p"), (self.r, self.t, self.p))
        )
        for attr, q in zip(("r", "t", "p"), scales):
            object.__setattr__(self, attr, q)
        vsets = _coerce_values(self.values)
        expected = self.shape
        for name, v in vsets.items():
            if v.shape != expected:
                raise ValidationError(
                    f"value array {name!r} has shape {v.shape}; expected {expected} "
                    "= (len(r), len(t), len(p))"
                )
        object.__setattr__(self, "values", MappingProxyType(vsets))

    # -- structure -------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int, int]:
        """The canonical grid shape ``(nr, nt, np)``."""
        return (self.r.size, self.t.size, self.p.size)

    @property
    def scales(self) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
        """The three 1-D scales, in axis order ``(r, t, p)``."""
        return (self.r, self.t, self.p)

    @property
    def is_vector(self) -> bool:
        """True iff this grid's value-array key set is exactly the
        three canonical :data:`VECTOR_COMPONENTS` names (a strict,
        key-set check -- three arrays under any other names, e.g. a
        raw ``br``/``bt``/``bp`` split, is ``'multi'``, never
        ``'vector'``; no positional heuristics)."""
        return set(self.values) == set(VECTOR_COMPONENTS)

    @property
    def variant(self) -> str:
        """``'mesh'`` (0 value arrays) | ``'scalar'`` (1) | ``'vector'``
        (:attr:`is_vector`) | ``'multi'`` (any other count/name
        combination)."""
        n = len(self.values)
        if n == 0:
            return "mesh"
        if n == 1:
            return "scalar"
        return "vector" if self.is_vector else "multi"

    @property
    def free_axes(self) -> tuple[str, ...]:
        """Names of the non-singular (size > 1) axes, in axis order.

        The free-axis count drives render dispatch (SCHEMA, Leaves):
        0 -> point, 1 -> 1d-slice, 2 -> 2d-slice, 3 -> volume.
        """
        return tuple(name for name, n in zip(AXIS_NAMES, self.shape) if n > 1)

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes (scales + values)."""
        return _sum_nbytes(self.r, self.t, self.p, *self.values.values())

    # -- component addressing -------------------------------------------

    def components(self) -> tuple[str, ...]:
        """List the addressable component names.

        ``('values',)`` for the scalar variant (an alias for its one
        real key); ``VECTOR_COMPONENTS`` (canonical order) for the
        vector variant; the dataset's own value-array names verbatim,
        in insertion order, for multi (none for mesh) -- followed by
        ``('scale_r', 'scale_theta', 'scale_phi')``.
        """
        variant = self.variant
        if variant == "mesh":
            values: tuple[str, ...] = ()
        elif variant == "scalar":
            values = ("values",)
        elif variant == "vector":
            values = VECTOR_COMPONENTS
        else:  # multi
            values = tuple(self.values)
        return values + SCALE_COMPONENTS

    def component(self, name: str) -> u.Quantity:
        """Return one component as an orientation-tagged Quantity.

        Value arrays return in full ``(nr, nt, np)`` shape; scales
        return reshaped to ``(nr, 1, 1)`` / ``(1, nt, 1)`` / ``(1, 1,
        np)`` so their axis orientation travels with the array. A
        vector grid's ``VECTOR_COMPONENTS`` names are the literal dict
        keys, so they resolve through the plain ``name in
        self.values`` branch below like any multi-variant key.

        Raises
        ------
        ValidationError
            If ``name`` is not a component of this dataset.
        """
        if name in SCALE_AXES:
            axis = SCALE_AXES[name]
            shape = [1, 1, 1]
            shape[axis] = self.shape[axis]
            return self.scales[axis].reshape(tuple(shape))
        if name == "values" and self.variant == "scalar":
            (v,) = self.values.values()
            return v
        if name in self.values:
            return self.values[name]
        raise ValidationError(
            f"{name!r} is not a component of this {self.variant} grid; "
            f"components are {self.components()}"
        )

    def replace_component(self, name: str, quantity: u.Quantity) -> GridDataset:
        """Return a new GridDataset with exactly ``name`` replaced.

        A replaced scale changes the grid; the result is fully
        re-validated (monotonicity, value-array shapes). Scales may be
        given 1-D or orientation-tagged (rank-3, singular off-axis).

        Raises
        ------
        ValidationError
            On unknown component name or any re-validation failure.
        """
        q = as_quantity(quantity)
        scales = list(self.scales)
        vsets = dict(self.values)
        if name in SCALE_AXES:
            scales[SCALE_AXES[name]] = _flatten_scale(name, q)
        elif name == "values" and self.variant == "scalar":
            (key,) = vsets.keys()
            vsets[key] = q
        elif name in vsets:
            vsets[name] = q
        else:
            raise ValidationError(
                f"{name!r} is not a component of this {self.variant} grid; "
                f"components are {self.components()}"
            )
        return GridDataset(*scales, vsets)


def _validate_volume_vector(name: str, q: u.Quantity) -> u.Quantity:
    """Coerce a `VolumeDataset` corner/spacing vector to shape ``(3,)``
    in R_sun."""
    q = _c_order(as_quantity(q))
    if q.shape != (3,):
        raise ValidationError(f"{name} must have shape (3,); got {q.shape}")
    return to_unit(q, u.R_sun)


@dataclass(frozen=True, eq=False)
class VolumeDataset:
    """A small Cartesian uniform-grid cube, render-only (SCHEMA
    ``dataset(volume)``): a `~pyvista.ImageData` payload avant la
    lettre, carried through the graph as three fields instead of a
    native mesh so the type stays pyvista-free until
    :meth:`to_image_data` is actually called (the Plot commit path).

    Cartesian by construction -- never routed through the rtp-only
    `GridDataset`/`MeshDataset` machinery (``apply_mesh_transform``
    would warp it into a spherical shape it was never meant to have),
    and rejected by :func:`~_pva.base.mesh.to_mesh` and every Exporter
    with a clear message: a volume is for rendering only.

    Parameters
    ----------
    origin : Quantity
        The corner point ``(x0, y0, z0)``, shape ``(3,)``, R_sun.
    spacing : Quantity
        The per-axis sample spacing ``(dx, dy, dz)``, shape ``(3,)``,
        R_sun, strictly positive on every axis.
    values : mapping of str to Quantity, optional
        Named value arrays, each shape ``(nx, ny, nz)``; at least one
        is required, every array shares the one shape, and every axis
        must have at least 2 samples (a cube collapsed to a plane or a
        line has nothing to volume render).

    Raises
    ------
    ValidationError
        On any violation of the canonical form.
    """

    origin: u.Quantity
    spacing: u.Quantity
    values: Mapping[str, u.Quantity] = field(default_factory=dict)

    def __post_init__(self) -> None:
        origin = _validate_volume_vector("origin", self.origin)
        spacing = _validate_volume_vector("spacing", self.spacing)
        if not np.all(spacing.value > 0):
            raise ValidationError(
                f"volume spacing must be strictly positive on every axis; "
                f"got {spacing.value}"
            )
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "spacing", spacing)
        vsets = _coerce_values(self.values)
        if not vsets:
            raise ValidationError("a dataset(volume) requires at least one value array")
        shapes = {v.shape for v in vsets.values()}
        if len(shapes) > 1:
            raise ValidationError(
                f"volume value arrays must share one shape; got {sorted(shapes)}"
            )
        (shape,) = shapes
        if len(shape) != 3:
            raise ValidationError(
                f"volume value arrays must be 3-D (nx, ny, nz); got shape {shape}"
            )
        if any(n < 2 for n in shape):
            raise ValidationError(
                f"every volume dimension must have at least 2 samples; "
                f"got shape {shape}"
            )
        object.__setattr__(self, "values", MappingProxyType(vsets))

    # -- structure -------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int, int]:
        """The canonical volume shape ``(nx, ny, nz)``."""
        (one,) = {v.shape for v in self.values.values()}
        return one

    @property
    def dimensions(self) -> tuple[int, int, int]:
        """Alias for :attr:`shape`, matching pyvista's ``ImageData``
        constructor vocabulary."""
        return self.shape

    @property
    def n_points(self) -> int:
        """Total sample count ``nx * ny * nz``."""
        nx, ny, nz = self.shape
        return nx * ny * nz

    @property
    def n_cells(self) -> int:
        """Total voxel (cell) count ``(nx-1) * (ny-1) * (nz-1)``."""
        nx, ny, nz = self.shape
        return (nx - 1) * (ny - 1) * (nz - 1)

    @property
    def center(self) -> u.Quantity:
        """The cube's center point, shape ``(3,)``, R_sun."""
        dims = np.asarray(self.shape, dtype=np.float64)
        return self.origin + self.spacing * (dims - 1) / 2.0

    @property
    def bounds(self) -> u.Quantity:
        """``(3, 2)`` Quantity of ``(low, high)`` per axis, R_sun."""
        dims = np.asarray(self.shape, dtype=np.float64)
        high = self.origin + self.spacing * (dims - 1)
        return u.Quantity(
            np.stack([self.origin.value, high.to_value(self.origin.unit)], axis=1),
            self.origin.unit,
        )

    # -- pyvista bridge (render-only, SCHEMA § Plotter) -------------------

    def to_image_data(self, names: Iterable[str] | None = None) -> pv.ImageData:
        """Build a `~pyvista.ImageData` carrying ``names`` (default:
        every value array) as float32 point data, x-fastest
        (``ravel(order="F")``, VTK convention), stamped
        ``user_dict["MESH_FRAME"] = "cartesian"`` -- pyvista is
        imported lazily, like ``mesh.py``."""
        import pyvista as pv

        image = pv.ImageData(
            dimensions=self.dimensions,
            spacing=tuple(self.spacing.to_value(u.R_sun)),
            origin=tuple(self.origin.to_value(u.R_sun)),
        )
        keys = tuple(names) if names is not None else tuple(self.values)
        for name in keys:
            q = self.values[name]
            image.point_data[name] = np.asarray(
                q.value, dtype=np.float32
            ).ravel(order="F")
        image.user_dict["MESH_FRAME"] = "cartesian"
        return image


def _flatten_scale(name: str, q: u.Quantity) -> u.Quantity:
    """Accept a 1-D or orientation-tagged (singular off-axis) scale."""
    if q.ndim == 1:
        return q
    if q.ndim == 3:
        non_singular = [n for n in q.shape if n > 1]
        if len(non_singular) <= 1:
            return q.reshape(-1)
    raise ValidationError(
        f"replacement for {name!r} must be 1-D or rank-3 singular "
        f"off-axis; got shape {q.shape}"
    )


@dataclass(frozen=True, eq=False)
class StackDataset:
    """A point bundle: ``(r, t, p)`` point arrays plus named value arrays.

    Parameters
    ----------
    r, t, p : Quantity
        Point coordinate arrays sharing one common shape.
    values : mapping of str to Quantity, optional
        Named per-point value arrays, each matching the point shape
        (traces carry ``integral``; spacecraft stacks measured
        quantities). Any number is allowed.
    time : Quantity or None, optional
        Keyword-only (default ``None``). An optional monotonic
        **time scale** — not a value array — with
        exactly one stamp per **leading-axis (axis 0) entry** (N
        points of a 1-D stack, M lines of a `FieldLines`; this is the
        entry axis, **never** :attr:`bundle_axis` — loudly documented
        here because `FieldLines` overrides ``bundle_axis`` to 1 for
        its ``(M, 3, N)`` points convention, a completely different
        axis). Stored converted to ``u.day`` (MJD); must be finite and
        strictly increasing. ``components()`` appends ``"time"``
        (role ``scale``) when present, so Extract / Binary / Unary
        keep working; a value array literally named ``"time"`` is
        rejected only while a scale is attached (:func:`_validate_time`).

    Raises
    ------
    ValidationError
        If the point arrays or value arrays disagree in shape, or
        ``time`` fails :func:`_validate_time`.
    """

    #: Axis along which ``component('points')`` stacks the (r, t, p)
    #: coordinates; subclasses may override (FieldLines uses 1 for the
    #: (M, 3, N) convention).  Public: the
    #: `models.payload` summary reads this to describe the bundle shape.
    #: NOT the time axis -- the time scale always indexes axis 0,
    #: the leading (entry) axis, regardless of this override.
    bundle_axis: ClassVar[int] = 0

    r: u.Quantity
    t: u.Quantity
    p: u.Quantity
    values: Mapping[str, u.Quantity] = field(default_factory=dict)
    #: The optional time scale -- keyword-only,
    #: default ``None`` (drop). See the class docstring.
    time: u.Quantity | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        points = tuple(_c_order(as_quantity(q)) for q in (self.r, self.t, self.p))
        shape = points[0].shape
        if len(shape) == 0:
            raise ValidationError("stack point arrays must be at least 1-D")
        for name, q in zip(("r", "t", "p"), points):
            if q.shape != shape:
                raise ValidationError(
                    f"point array {name!r} has shape {q.shape}; all point "
                    f"arrays must share one shape ({shape})"
                )
            object.__setattr__(self, name, q)
        vsets = _coerce_values(self.values)
        for name, v in vsets.items():
            if v.shape != shape:
                raise ValidationError(
                    f"value array {name!r} has shape {v.shape}; expected the "
                    f"point shape {shape}"
                )
        time = _validate_time(self.time, shape[0])
        if time is not None and "time" in vsets:
            raise ValidationError(
                "'time' names the time scale; rename the value array"
            )
        object.__setattr__(self, "values", MappingProxyType(vsets))
        object.__setattr__(self, "time", time)

    # -- structure -------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The common point-array shape."""
        return tuple(self.r.shape)

    @property
    def time_range(self) -> tuple[float, float] | None:
        """``(first, last)`` MJD (days) of the time scale, or ``None``
        when absent."""
        if self.time is None:
            return None
        return float(self.time.value[0]), float(self.time.value[-1])

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes (points + values + the time scale,
        when present)."""
        extra = (self.time,) if self.time is not None else ()
        return _sum_nbytes(self.r, self.t, self.p, *self.values.values(), *extra)

    # -- component addressing -------------------------------------------

    def components(self) -> tuple[str, ...]:
        """List the addressable components: ``'points'``, the
        individual ``points_r`` / ``points_t`` / ``points_p`` arrays,
        the value array names, and (when present) ``'time'`` last."""
        base = ("points", *POINT_COMPONENTS) + tuple(self.values.keys())
        return base + ("time",) if self.time is not None else base

    def component(self, name: str) -> u.Quantity:
        """Return one component.

        ``'points'`` returns the (r, t, p) coordinates stacked along
        the class bundle axis (``(3, *shape)`` here; ``(M, 3, N)`` on
        `FieldLines`) — this requires the three point arrays to share
        compatible units (t and p are converted to r's unit).
        ``'points_r'`` / ``'points_t'`` / ``'points_p'`` return the
        individual point arrays; ``'time'`` returns the time scale
        orientation-tagged (``(n,)`` 1-D, ``(M, 1)`` 2-D, ``(M, 1,
        1)`` 3-D — one leading-axis stamp per row, broadcastable
        against the point arrays); a value-array name returns that
        value array.

        Raises
        ------
        ValidationError
            On an unknown name, or for ``'points'`` when the point
            units are incompatible.
        """
        if name == "points":
            return self._bundle()
        if name in POINT_COMPONENTS:
            return (self.r, self.t, self.p)[POINT_COMPONENTS.index(name)]
        if name == "time" and self.time is not None:
            shape = (self.time.size,) + (1,) * (self.r.ndim - 1)
            return self.time.reshape(shape)
        if name in self.values:
            return self.values[name]
        raise ValidationError(
            f"{name!r} is not a component of this stack; components are "
            f"{self.components()}"
        )

    def _replacement_fields(
        self, name: str, quantity: u.Quantity
    ) -> tuple[u.Quantity, u.Quantity, u.Quantity, dict[str, u.Quantity], u.Quantity | None]:
        """Resolve one component replacement into new ``(r, t, p,
        values, time)``.

        Shared by :meth:`replace_component` and `SurfaceDataset`'s
        override (whose constructor also needs ``faces``, so it cannot
        reuse this method's ``type(self)(...)`` return directly).

        Raises
        ------
        ValidationError
            On unknown component name, a malformed points bundle, a
            ``'time'`` replacement with no scale already attached, or
            a malformed ``'time'`` shape.
        """
        q = as_quantity(quantity)
        points = {"r": self.r, "t": self.t, "p": self.p}
        vsets = dict(self.values)
        time = self.time
        if name == "points":
            axis = type(self).bundle_axis
            if q.ndim != self.r.ndim + 1 or q.shape[axis] != 3:
                raise ValidationError(
                    f"points bundle must have size 3 along axis {axis} and "
                    f"rank {self.r.ndim + 1}; got shape {q.shape}"
                )
            for key, i in zip(("r", "t", "p"), range(3)):
                points[key] = u.Quantity(
                    np.take(q.value, i, axis=axis), q.unit, dtype=None, copy=False
                )
        elif name in POINT_COMPONENTS:
            points[("r", "t", "p")[POINT_COMPONENTS.index(name)]] = q
        elif name == "time":
            if self.time is None:
                raise ValidationError(
                    "this stack carries no time scale (use Set Time)"
                )
            time = _flatten_time(q, self.r.ndim)
        elif name in vsets:
            vsets[name] = q
        else:
            raise ValidationError(
                f"{name!r} is not a component of this stack; components are "
                f"{self.components()}"
            )
        return points["r"], points["t"], points["p"], vsets, time

    def replace_component(self, name: str, quantity: u.Quantity) -> StackDataset:
        """Return a new stack with exactly ``name`` replaced.

        ``'points'`` takes a bundle shaped like ``component('points')``
        and replaces all three coordinate arrays; ``'points_r'`` /
        ``'points_t'`` / ``'points_p'`` replace one; ``'time'`` replaces
        the time scale (only legal when one is already attached -- use
        Set Time to attach a first one); a value-array name replaces
        that value array. Every other component (including the time
        scale when ``name`` is not ``'time'``) carries through
        unchanged. The result is fully re-validated.

        Raises
        ------
        ValidationError
            On unknown component name or any re-validation failure.
        """
        r, t, p, vsets, time = self._replacement_fields(name, quantity)
        return self._with_fields(r, t, p, vsets, time=time)

    def _with_fields(
        self,
        r: u.Quantity,
        t: u.Quantity,
        p: u.Quantity,
        values: dict[str, u.Quantity],
        *,
        time: u.Quantity | None = None,
    ) -> StackDataset:
        """Construct the replacement instance from new ``(r, t, p,
        values)`` plus an explicit ``time`` (the :meth:`replace_component`
        hook `SurfaceDataset` overrides to also carry its ``faces`` --
        avoids a duplicate `replace_component` solely to pass that one
        extra constructor argument). ``time`` is keyword-only,
        default-drop -- every caller in this codebase passes it
        explicitly."""
        return type(self)(r, t, p, values, time=time)

    def _bundle(self) -> u.Quantity:
        """Stack (r, t, p) along the class bundle axis in r's unit."""
        try:
            t = to_unit(self.t, self.r.unit)
            p = to_unit(self.p, self.r.unit)
        except ValidationError as exc:
            raise ValidationError(
                "cannot bundle points with incompatible units "
                f"(r: {self.r.unit!r}, t: {self.t.unit!r}, p: {self.p.unit!r}); "
                "address them individually via points_r / points_t / points_p"
            ) from exc
        return u.Quantity(
            np.stack([self.r.value, t.value, p.value], axis=type(self).bundle_axis),
            self.r.unit,
            dtype=None,
            copy=False,
        )


@dataclass(frozen=True, eq=False)
class FieldLines(StackDataset):
    """The trace currency: field lines as an ``(M, N)`` point stack.

    Point arrays are 2-D — M lines of N points each — with the
    ``(M, 3, N)`` bundle convention: ``component('points')`` returns
    ``(M, 3, N)``, and `from_bundle` accepts it.  Traces typically
    carry an ``integral`` value array.
    """

    bundle_axis: ClassVar[int] = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.r.ndim != 2:
            raise ValidationError(
                f"FieldLines point arrays must be 2-D (M, N); got shape {self.r.shape}"
            )

    @property
    def n_lines(self) -> int:
        """M — the number of field lines."""
        return self.r.shape[0]

    @property
    def n_points(self) -> int:
        """N — the number of points per line."""
        return self.r.shape[1]

    @classmethod
    def from_bundle(
        cls,
        bundle: u.Quantity,
        values: Mapping[str, u.Quantity] | None = None,
        *,
        time: u.Quantity | None = None,
    ) -> FieldLines:
        """Build FieldLines from an ``(M, 3, N)`` coordinate bundle.

        Parameters
        ----------
        bundle : Quantity or array-like
            Coordinates in the ``(M, 3, N)`` convention: axis 1 holds
            (r, t, p). All three components share the bundle's unit.
        values : mapping of str to Quantity, optional
            Named per-point value arrays of shape ``(M, N)``.
        time : Quantity or None, optional
            Keyword-only (default ``None``): one stamp per line
            (M,) -- axis 0, the entry axis (module docstring; *not*
            ``bundle_axis``, which is 1 here).

        Raises
        ------
        ValidationError
            If the bundle is not rank-3 with size 3 along axis 1.
        """
        q = as_quantity(bundle)
        if q.ndim != 3 or q.shape[1] != 3:
            raise ValidationError(
                f"a FieldLines bundle must have shape (M, 3, N); got {q.shape}"
            )
        return cls(q[:, 0, :], q[:, 1, :], q[:, 2, :], values or {}, time=time)


def _validate_faces(faces: np.ndarray, n_points: int) -> tuple[np.ndarray, int]:
    """Validate a 1-D VTK face-connectivity array against ``n_points``.

    ``faces`` is the ``PolyData.faces`` layout: a flat run of
    ``[n, i0, i1, ..., i(n-1)]`` blocks, one per polygon.

    Returns
    -------
    (faces, n_faces) : (numpy.ndarray, int)
        ``faces`` coerced to a contiguous ``int64`` array, and its
        polygon count -- computed here (``length // stride`` on the
        uniform-arity fast path, tallied for free while walking the
        general path) so the caller never re-walks the array in
        Python just to count it.

    Raises
    ------
    ValidationError
        If ``faces`` is not 1-D, not integral, malformed (a truncated
        block, a degenerate polygon), or any vertex index is out of
        bounds for ``n_points``.
    """
    faces = np.asarray(faces)
    if faces.ndim != 1:
        raise ValidationError(
            f"faces must be a 1-D VTK connectivity array; got shape {faces.shape}"
        )
    if faces.size and not np.issubdtype(faces.dtype, np.integer):
        raise ValidationError(
            f"faces must be an integer array; got dtype {faces.dtype}"
        )
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    length = faces.size
    if length == 0:
        return faces, 0

    # Fast path: uniform arity -- every polygon declares the
    # same vertex count, the common case for a generated mesh (all
    # triangles, all quads, ...).  One reshape plus two whole-array
    # reductions replace the Python loop over every polygon's
    # vertices; a mismatch anywhere falls through to the general,
    # per-polygon walk below.
    stride = int(faces[0]) + 1
    if stride >= 4 and length % stride == 0:
        blocks = faces.reshape(-1, stride)
        if np.all(blocks[:, 0] == stride - 1):
            verts = blocks[:, 1:]
            if verts.size and (int(verts.min()) < 0 or int(verts.max()) >= n_points):
                raise ValidationError(
                    f"faces: vertex index out of bounds; points has {n_points} entries"
                )
            return faces, length // stride

    # General path: mixed arities (or a malformed array) -- walk
    # polygon heads one block at a time; each block's own vertex
    # bounds are still checked with one vectorized min/max, just not
    # across the whole array at once.
    idx = 0
    n_faces = 0
    while idx < length:
        count = int(faces[idx])
        if count < 3:
            raise ValidationError(
                f"faces: a face needs at least 3 vertices; got {count} at offset {idx}"
            )
        idx += 1
        end = idx + count
        if end > length:
            raise ValidationError("faces: connectivity array is truncated")
        block = faces[idx:end]
        if block.size and (int(block.min()) < 0 or int(block.max()) >= n_points):
            raise ValidationError(
                f"faces: vertex index out of bounds; points has {n_points} entries"
            )
        idx = end
        n_faces += 1
    return faces, n_faces


@dataclass(frozen=True, eq=False)
class SurfaceDataset(StackDataset):
    """A `StackDataset` bearing native PolyData face connectivity.

    The mesh-generating variant of the ``dataset`` currency (SCHEMA,
    "Graph Schema" / Datasets): grid -> `GridDataset`, stack ->
    `StackDataset` without faces, **surface -> SurfaceDataset**, a
    stack of points plus a ``faces`` array in the ``PolyData.faces``
    VTK connectivity layout (one flat run of ``[n, i0, ..., i(n-1)]``
    blocks). Point arrays are 1-D (unlike the general `StackDataset`,
    which allows any shared shape) since each point indexes into
    ``faces`` by flat position.

    Faces survive value-only and point-*moving* operations
    (`replace_component`); any operation that changes the point count
    drops them and falls back to a plain `StackDataset`
    (:func:`rebuild_stack`).

    Parameters
    ----------
    r, t, p : Quantity
        1-D point coordinate arrays sharing one shape.
    values : mapping of str to Quantity, optional
        Named per-point value arrays, as `StackDataset`.
    faces : ndarray
        1-D int VTK face connectivity indexing into the point arrays;
        every index must be ``< len(r)``.

    Raises
    ------
    TypeError
        If ``faces`` is omitted (it is a required keyword-only field).
    ValidationError
        If the point arrays are not 1-D, ``faces`` is malformed, or
        any vertex index is out of bounds.
    """

    #: Keyword-only: with ``values`` preceding it and
    #: carrying a default, a plain positional field could not itself be
    #: required by dataclass field ordering -- kw_only sidesteps that
    #: constraint, so ``faces`` can stay genuinely required (no
    #: default): omitting it is a ``TypeError`` from the generated
    #: ``__init__`` itself, not a hand-rolled ``None`` check here.
    faces: np.ndarray = field(kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.r.ndim != 1:
            raise ValidationError(
                f"a SurfaceDataset's point arrays must be 1-D; got shape {self.r.shape}"
            )
        faces, n_faces = _validate_faces(self.faces, self.r.size)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "_n_faces", n_faces)

    @property
    def n_faces(self) -> int:
        """The number of polygons described by :attr:`faces`, computed
        once in :meth:`__post_init__` (a 200k-face mesh no
        longer re-walks its connectivity array on every access)."""
        return self._n_faces

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes (points + values + faces)."""
        return super().nbytes + int(self.faces.nbytes)

    def _with_fields(
        self,
        r: u.Quantity,
        t: u.Quantity,
        p: u.Quantity,
        values: dict[str, u.Quantity],
        *,
        time: u.Quantity | None = None,
    ) -> SurfaceDataset:
        """Overrides `StackDataset._with_fields`: this class's
        constructor also requires ``faces``, which never changes for a
        value-only or point-*moving* replacement (the point count is
        unchanged)."""
        return SurfaceDataset(r, t, p, values, faces=self.faces, time=time)


def rebuild_stack(
    ds: StackDataset,
    r: u.Quantity,
    t: u.Quantity,
    p: u.Quantity,
    values: Mapping[str, u.Quantity] | None = None,
    *,
    time: u.Quantity | None = None,
) -> StackDataset:
    """Reconstruct a stack-family dataset with new point arrays.

    The rule (SCHEMA § Datasets): faces survive value-only and
    point-*moving* operations; any operation that changes the point
    count returns a **plain** `StackDataset`. ``type(ds)`` is preserved
    for a plain `StackDataset` or `FieldLines` (their point count may
    legitimately change). A `SurfaceDataset` keeps its faces only when
    the new point count matches the original; otherwise the faces are
    dropped and the result is a plain `StackDataset`.

    Parameters
    ----------
    ds : StackDataset
        The dataset being rebuilt (only its type and, for a
        `SurfaceDataset`, its ``faces`` and point count are consulted).
    r, t, p : Quantity
        The new point coordinate arrays.
    values : mapping of str to Quantity, optional
        The new named value arrays.
    time : Quantity or None, optional
        Keyword-only (default ``None``): the result's time scale --
        every caller passes it explicitly (carried through unchanged,
        re-sliced to match the new entry count, or dropped, as the
        operation requires); never inherited implicitly from ``ds``.

    Returns
    -------
    StackDataset
        ``type(ds)(r, t, p, values, time=time)`` — or a plain
        `StackDataset` when ``ds`` is a `SurfaceDataset` whose point
        count changed.
    """
    values = values or {}
    if isinstance(ds, SurfaceDataset):
        new_size = as_quantity(r).size
        if new_size == ds.r.size:
            return SurfaceDataset(r, t, p, values, faces=ds.faces, time=time)
        return StackDataset(r, t, p, values, time=time)
    return type(ds)(r, t, p, values, time=time)
