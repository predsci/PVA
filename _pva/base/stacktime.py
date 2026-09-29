"""Stack time-scale helpers: the entry-axis time arithmetic
shared by Stack Slice, Spacecraft Read's ``time_mode``, the Accumulator,
and the Plot/mesh/exporter coloring path.

Every function here operates on the **entry axis** — axis 0 of a stack's
point arrays (N points of a 1-D stack, M lines of a `~_pva.base.dataset.
FieldLines`) — which is `~_pva.base.dataset.StackDataset.time`'s own
indexing convention. This is loudly **not**
`~_pva.base.dataset.StackDataset.bundle_axis` (1 on `FieldLines`, for its
``(M, 3, N)`` points bundle) — a completely different axis that happens
to share a small integer today.

Pure and Qt-free; every failure raises `~_pva.base.errors.ValidationError`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from astropy import units as u

from .dataset import StackDataset, rebuild_stack
from .errors import ValidationError
from .geometry import _axis_native, rtp_to_xyz, xyz_to_rtp
from .quantity import is_dimensionless, to_unit
from .timeaxis import TimeAxis

__all__ = [
    "entry_count",
    "take_entries",
    "require_time",
    "window_mask",
    "instant",
    "sort_by_time",
    "broadcast_time",
    "concat_with_time",
]


def entry_count(ds: StackDataset) -> int:
    """The number of entries along the stack's time axis — axis 0 of
    the point arrays (the *entry* axis, not ``bundle_axis``)."""
    return ds.shape[0]


def take_entries(ds: StackDataset, index: object) -> StackDataset:
    """A plain row selection along the entry axis (axis 0): points,
    every value array, and the time scale (when present) — via
    `~_pva.base.dataset.rebuild_stack`. ``index`` may be a slice, an
    int array, or a boolean mask, anything ``ndarray.__getitem__``
    accepts on axis 0."""
    r = ds.r[index]
    t = ds.t[index]
    p = ds.p[index]
    values = {name: v[index] for name, v in ds.values.items()}
    time = ds.time[index] if ds.time is not None else None
    return rebuild_stack(ds, r, t, p, values, time=time)


def require_time(ds: StackDataset) -> u.Quantity:
    """``ds.time``, or raise naming Set Time when absent.

    Raises
    ------
    ValidationError
        If ``ds`` carries no time scale.
    """
    if ds.time is None:
        raise ValidationError("this stack carries no time scale (use Set Time)")
    return ds.time


def window_mask(
    time_mjd: np.ndarray, lo: float | None, hi: float | None
) -> np.ndarray:
    """A boolean inclusive mask over ``time_mjd`` (MJD, days) for
    ``[lo, hi]``; either bound ``None`` leaves that side open
    (unbounded)."""
    axis = np.asarray(time_mjd, dtype=float)
    mask = np.ones(axis.shape, dtype=bool)
    if lo is not None:
        mask &= axis >= lo
    if hi is not None:
        mask &= axis <= hi
    return mask


def _requantify(native: np.ndarray, original: u.Quantity, target: u.UnitBase) -> u.Quantity:
    """Inverse of `~_pva.base.geometry._axis_native`: wrap ``native``
    values (given in ``target``, unless ``original`` was dimensionless)
    back into ``original``'s own unit — the same idiom
    ``functions/resample.py``'s Upsample uses for its own Cartesian
    round trip."""
    if is_dimensionless(original):
        return u.Quantity(native, u.dimensionless_unscaled, dtype=None, copy=False)
    return to_unit(u.Quantity(native, target, dtype=None, copy=False), original.unit)


def _lerp_entries(a: StackDataset, b: StackDataset, w: float, mjd: float) -> StackDataset:
    """Linearly interpolate two single-entry stacks: geometry
    lerps in Cartesian (rtp -> xyz -> lerp -> rtp, the
    ``resample.upsample_line`` trick) when the point units are
    R_sun/rad-compatible, else a naive per-axis lerp; every value array
    lerps directly (``b``'s converted to ``a``'s unit); the output time
    is the single requested ``mjd``."""
    try:
        ra = _axis_native(a.r, u.R_sun)
        ta = _axis_native(a.t, u.rad)
        pa = _axis_native(a.p, u.rad)
        rb = _axis_native(b.r, u.R_sun)
        tb = _axis_native(b.t, u.rad)
        pb = _axis_native(b.p, u.rad)
        xyz_a = rtp_to_xyz(np.stack([ra, ta, pa], axis=0))
        xyz_b = rtp_to_xyz(np.stack([rb, tb, pb], axis=0))
        xyz = xyz_a * (1.0 - w) + xyz_b * w
        rtp = xyz_to_rtp(xyz)
        r = _requantify(rtp[0], a.r, u.R_sun)
        t = _requantify(rtp[1], a.t, u.rad)
        p = _requantify(rtp[2], a.p, u.rad)
    except ValidationError:
        # Naive fallback: the point units aren't R_sun/rad
        # compatible (and not dimensionless either) -- lerp each axis
        # directly in its own unit instead of round-tripping Cartesian.
        r = a.r * (1.0 - w) + to_unit(b.r, a.r.unit) * w
        t = a.t * (1.0 - w) + to_unit(b.t, a.t.unit) * w
        p = a.p * (1.0 - w) + to_unit(b.p, a.p.unit) * w
    values: dict[str, u.Quantity] = {}
    for name, va in a.values.items():
        vb = to_unit(b.values[name], va.unit)
        values[name] = va * (1.0 - w) + vb * w
    time = u.Quantity([float(mjd)], u.day)
    return rebuild_stack(a, r, t, p, values, time=time)


def instant(ds: StackDataset, mjd: float, mode: str = "nearest") -> StackDataset:
    """The single-entry stack at ``mjd``: ``'nearest'`` picks
    whichever bracketing entry is closer (keeping *that* entry's own
    stamp, not ``mjd``); ``'linear'`` interpolates between the two
    bracketing entries (:func:`_lerp_entries`), the output stamped
    ``mjd`` itself. Out-of-range ``mjd`` clamps to the nearest end
    (`~_pva.base.timeaxis.TimeAxis.neighbors`'s own clamp behavior).

    Raises
    ------
    ValidationError
        If ``ds`` carries no time scale, or ``mode`` is unknown.
    """
    time = require_time(ds)
    n = entry_count(ds)
    axis = TimeAxis(tuple(range(n)), tuple(float(v) for v in time.value))
    lo, hi, w = axis.neighbors(float(mjd))
    if mode == "nearest":
        idx = lo if w <= 0.5 else hi
        return take_entries(ds, np.array([idx]))
    if mode != "linear":
        raise ValidationError(f"stacktime.instant: unknown mode {mode!r}")
    if lo == hi:
        return take_entries(ds, np.array([lo]))
    a = take_entries(ds, np.array([lo]))
    b = take_entries(ds, np.array([hi]))
    return _lerp_entries(a, b, w, float(mjd))


def sort_by_time(ds: StackDataset) -> StackDataset:
    """``ds`` re-ordered by ascending time (a stable sort); identity
    (returned as-is) when ``ds.time`` is ``None``."""
    if ds.time is None:
        return ds
    order = np.argsort(ds.time.value, kind="stable")
    return take_entries(ds, order)


def broadcast_time(ds: StackDataset) -> np.ndarray:
    """``ds.time`` (MJD, days) broadcast to the stack's full point-array
    shape — e.g. a `~_pva.base.dataset.FieldLines`' per-line stamp
    repeated across each line's own points — as a bare ``ndarray``
    (day units implied). Used for mesh ``point_data``, CSV/HDF export
    columns, and the Plot time-coloring path.

    Raises
    ------
    ValidationError
        If ``ds`` carries no time scale (use :func:`require_time`
        first for context, or check ``ds.time is not None``).
    """
    time = require_time(ds)
    shape = ds.shape
    reshaped = time.value.reshape((shape[0],) + (1,) * (len(shape) - 1))
    return np.ascontiguousarray(np.broadcast_to(reshaped, shape), dtype=float)


def concat_with_time(
    entries: Sequence[StackDataset],
) -> tuple[np.ndarray, u.Quantity | None]:
    """The point order and combined time scale for concatenating
    ``entries`` "by points" (Accumulator).

    Every entry's time scale (if present) is broadcast to its own
    point shape (:func:`broadcast_time`) and flattened before
    concatenating — matching how the caller (``nodes/accumulator.py``)
    flattens ``r``/``t``/``p``/values. When every entry carries a time
    scale, the whole batch is **stable-sorted** by time; an exact
    duplicate stamp surviving that sort drops the scale (``time=None``)
    rather than arbitrarily picking a side, but the stable sort order
    is still returned (a harmless, deterministic point order even with
    no scale attached). Any entry missing a time scale also yields
    ``time=None``, with the identity (push) order.

    Returns
    -------
    (order, time) : (ndarray, Quantity or None)
        ``order`` is the permutation to apply to the concatenated
        points/values so they still line up with ``time``.
    """
    sizes = [int(np.asarray(e.r).size) for e in entries]
    identity = np.arange(sum(sizes))
    if any(e.time is None for e in entries):
        return identity, None
    times = np.concatenate([broadcast_time(e).reshape(-1) for e in entries])
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    if sorted_times.size > 1 and bool(np.any(np.diff(sorted_times) == 0)):
        return order, None
    return order, u.Quantity(sorted_times, u.day)
