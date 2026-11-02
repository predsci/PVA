"""Particle advection through a time-dependent velocity field (Qt-free).

The advection library (:class:`SnapshotField`, :class:`SequenceField`,
:func:`advect`) plus the travel-time helpers Flow Along Lines uses.

:class:`SnapshotField` is one velocity snapshot on its native rectilinear
``(r, theta, phi)`` scales: linear interpolation of the three spherical
components, rotated to Cartesian at the query point.  The ``phi`` scale
is padded with wrapped columns so a query anywhere in ``[0, 2 pi)``
interpolates continuously across the seam.  :class:`SequenceField`
blends the two snapshots bracketing a time (linear in time, the first /
last snapshot held beyond the sequence) and never keeps more than those
two in memory.  :func:`advect` integrates seeds with fixed-step RK4 in
Cartesian coordinates; a particle that leaves the field's domain is NaN
from that sample on.

Positions are in the radial unit of the field's scales and times in
days; velocities are in ``radial unit / day``.  RK4 reproduces a
velocity that is piecewise linear in time exactly only when the
snapshot instants fall on step boundaries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from astropy import units as u
from scipy.interpolate import RegularGridInterpolator

from .dataset import VECTOR_COMPONENTS, GridDataset
from .errors import EvaluationError
from .geometry import xyz_to_rtp
from .nodes.functions.resample import interp_line
from .quantity import to_unit

__all__ = [
    "SequenceField",
    "SnapshotField",
    "advect",
    "rotate_to_xyz",
    "resample_by_time",
    "travel_times",
]

_TWO_PI = 2.0 * np.pi


def _increasing(scale: np.ndarray, values: np.ndarray, axis: int):
    """``scale`` / ``values`` flipped along ``axis`` when decreasing."""
    if scale.size > 1 and scale[1] < scale[0]:
        return scale[::-1], np.flip(values, axis=axis)
    return scale, values


def _pad_phi(p: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pad the ``phi`` scale (axis 2 of ``values``) with wrapped columns.

    No padding when the scale already covers the full circle
    (``p[0] <= 0`` and ``p[-1] >= 2 pi (1 - 1e-6)``, the latter absorbing
    a float32-rounded 2 pi); otherwise one wrapped column is prepended
    (the last ``p[j] - 2 pi`` below ``p[0]``) and one appended (the first
    ``p[i] + 2 pi`` above ``p[-1]``).
    """
    if p[0] <= 0.0 and p[-1] >= _TWO_PI * (1.0 - 1e-6):
        return p, values
    j = int(np.searchsorted(p, p[0] + _TWO_PI, side="left")) - 1
    i = int(np.searchsorted(p, p[-1] - _TWO_PI, side="right"))
    pieces_p = [p]
    pieces_v = [values]
    if j >= 0:
        pieces_p.insert(0, np.array([p[j] - _TWO_PI]))
        pieces_v.insert(0, values[:, :, j : j + 1, :])
    if i < p.size:
        pieces_p.append(np.array([p[i] + _TWO_PI]))
        pieces_v.append(values[:, :, i : i + 1, :])
    p_pad = np.concatenate(pieces_p)
    v_pad = np.concatenate(pieces_v, axis=2)
    if not np.all(np.diff(p_pad) > 0):
        raise EvaluationError("the phi scale does not wrap into a strictly increasing axis")
    return p_pad, v_pad


def rotate_to_xyz(v_rtp: np.ndarray, t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Local spherical components ``(3, K)`` at colatitude ``t`` and
    longitude ``p`` (radians) rotated to Cartesian ``(3, K)``."""
    vr, vt, vp = v_rtp
    st, ct, sp, cp = np.sin(t), np.cos(t), np.sin(p), np.cos(p)
    return np.stack(
        (
            vr * st * cp + vt * ct * cp - vp * sp,
            vr * st * sp + vt * ct * sp + vp * cp,
            vr * ct - vt * st,
        )
    )


class SnapshotField:
    """One velocity snapshot as a Cartesian-valued callable.

    Parameters
    ----------
    r, t, p : numpy.ndarray
        Strictly increasing 1-D scales (radial unit, rad, rad).
    values : numpy.ndarray
        ``(nr, nt, np, 3)`` spherical components (v_r, v_theta, v_phi)
        in ``r_unit / day``.
    r_unit : Unit
        The radial scale's unit.
    v_unit : Unit
        The velocity's original unit (for reporting speeds).
    """

    __slots__ = ("r_unit", "v_unit", "_rgi")

    def __init__(
        self,
        r: np.ndarray,
        t: np.ndarray,
        p: np.ndarray,
        values: np.ndarray,
        *,
        r_unit: u.UnitBase,
        v_unit: u.UnitBase,
    ) -> None:
        self.r_unit = r_unit
        self.v_unit = v_unit
        p_pad, v_pad = _pad_phi(np.asarray(p, dtype=np.float64), values)
        self._rgi = RegularGridInterpolator(
            (np.asarray(r, dtype=np.float64), np.asarray(t, dtype=np.float64), p_pad),
            v_pad,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

    @classmethod
    def from_grid(cls, ds: GridDataset, *, r_unit: u.UnitBase) -> SnapshotField:
        """Build from a vector-variant grid.

        Raises
        ------
        EvaluationError
            If the grid lacks the three ``VECTOR_COMPONENTS`` arrays, or
            a scale / velocity unit does not convert.
        """
        missing = [k for k in VECTOR_COMPONENTS if k not in ds.values]
        if missing:
            raise EvaluationError(
                f"velocity snapshot is missing component(s) {missing}"
            )
        try:
            target = r_unit / u.day
            v_unit = ds.values[VECTOR_COMPONENTS[0]].unit
            r = np.asarray(to_unit(ds.r, r_unit).value, dtype=np.float64)
            t = np.asarray(to_unit(ds.t, u.rad).value, dtype=np.float64)
            p = np.asarray(to_unit(ds.p, u.rad).value, dtype=np.float64)
            nr, nt, np_ = ds.shape
            stacked = np.empty((nr, nt, np_, 3), dtype=np.float32)
            for k, name in enumerate(VECTOR_COMPONENTS):
                stacked[..., k] = to_unit(ds.values[name], target).value
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, EvaluationError):
                raise
            raise EvaluationError(f"velocity snapshot units do not convert: {exc}") from exc
        r, stacked = _increasing(r, stacked, 0)
        t, stacked = _increasing(t, stacked, 1)
        p, stacked = _increasing(p, stacked, 2)
        return cls(r, t, p, stacked, r_unit=r_unit, v_unit=v_unit)

    def velocity_xyz(self, xyz: np.ndarray) -> np.ndarray:
        """Cartesian velocity ``(3, N)`` at Cartesian positions ``(3, N)``;
        NaN outside the domain (and for non-finite positions)."""
        xyz = np.asarray(xyz, dtype=np.float64)
        out = np.full(xyz.shape, np.nan)
        ok = np.all(np.isfinite(xyz), axis=0)
        if not ok.any():
            return out
        r, t, p = xyz_to_rtp(xyz[:, ok])
        v = np.asarray(self._rgi(np.column_stack((r, t, p))), dtype=np.float64)
        out[:, ok] = rotate_to_xyz(v.T, t, p)
        return out


class SequenceField:
    """A time-dependent velocity: snapshots blended linearly in time.

    Parameters
    ----------
    loader : callable
        ``loader(k)`` returns snapshot ``k`` as a :class:`SnapshotField`.
    times_days : array-like
        Strictly increasing snapshot times in days.  A single snapshot
        is a steady field.

    Notes
    -----
    Times before the first / after the last snapshot hold that
    snapshot.  At most two snapshots are resident: the bracket of the
    most recent query.
    """

    def __init__(
        self, loader: Callable[[int], SnapshotField], times_days: np.ndarray
    ) -> None:
        times = np.asarray(times_days, dtype=np.float64)
        if times.ndim != 1 or times.size < 1:
            raise EvaluationError("a snapshot sequence needs at least one time")
        if times.size > 1 and not np.all(np.diff(times) > 0):
            raise EvaluationError("snapshot times must be strictly increasing")
        self._loader = loader
        self.times = times
        self._loaded: dict[int, SnapshotField] = {}
        #: How many times the loader has been called.
        self.loads = 0

    @property
    def loaded(self) -> tuple[int, ...]:
        """Indices of the snapshots currently resident."""
        return tuple(sorted(self._loaded))

    def _get(self, k: int) -> SnapshotField:
        field = self._loaded.get(k)
        if field is None:
            field = self._loader(k)
            self.loads += 1
            self._loaded[k] = field
        return field

    def _bracket(self, t: float) -> tuple[int, int, float]:
        n = self.times.size
        if n == 1 or t <= self.times[0]:
            return 0, 0, 0.0
        if t >= self.times[-1]:
            return n - 1, n - 1, 0.0
        lo = int(np.searchsorted(self.times, t, side="right")) - 1
        hi = lo + 1
        w = (t - self.times[lo]) / (self.times[hi] - self.times[lo])
        return lo, hi, float(w)

    @property
    def r_unit(self) -> u.UnitBase | None:
        """The resident snapshots' radial unit (``None`` before a load)."""
        for field in self._loaded.values():
            return field.r_unit
        return None

    @property
    def v_unit(self) -> u.UnitBase | None:
        """The resident snapshots' velocity unit (``None`` before a load)."""
        for field in self._loaded.values():
            return field.v_unit
        return None

    def velocity(self, t: float, xyz: np.ndarray) -> np.ndarray:
        """Cartesian velocity ``(3, N)`` at time ``t`` (days)."""
        lo, hi, w = self._bracket(float(t))
        blended = hi != lo and w != 0.0
        needed = {lo, hi} if blended else {lo}
        for k in [k for k in self._loaded if k not in needed]:
            del self._loaded[k]
        v = self._get(lo).velocity_xyz(xyz)
        if blended:
            v = (1.0 - w) * v + w * self._get(hi).velocity_xyz(xyz)
        return v


def advect(
    field: SequenceField,
    seeds_xyz: np.ndarray,
    t_out: np.ndarray,
    *,
    substeps: int,
    check: Callable[[], None] | None = None,
    return_speed: bool = False,
):
    """Integrate seeds through ``field`` with fixed-step RK4.

    Parameters
    ----------
    field : SequenceField
    seeds_xyz : numpy.ndarray
        ``(3, M)`` Cartesian seed positions at ``t_out[0]``.
    t_out : numpy.ndarray
        ``(N,)`` output instants in days, strictly increasing
        (forward) or strictly decreasing (backward); the first is the
        seed instant.
    substeps : int
        RK4 steps per interval between consecutive output instants.
    check : callable, optional
        Called once per RK4 step (the cooperative-cancel hook).
    return_speed : bool, optional
        Also return ``|v|`` at every sample.

    Returns
    -------
    xyz : numpy.ndarray
        ``(M, 3, N)``; NaN from the first sample at which a particle's
        velocity is undefined (it left the domain) onward.
    speed : numpy.ndarray
        ``(M, N)``, only with ``return_speed``.
    """
    t_out = np.asarray(t_out, dtype=np.float64)
    x = np.array(seeds_xyz, dtype=np.float64, copy=True)
    m = x.shape[1]
    n = t_out.size
    out = np.full((m, 3, n), np.nan)
    speed = np.full((m, n), np.nan)

    v = field.velocity(t_out[0], x)
    alive = np.all(np.isfinite(x), axis=0) & np.all(np.isfinite(v), axis=0)
    out[:, :, 0] = np.where(alive, x, np.nan).T
    speed[:, 0] = np.where(alive, np.sqrt((v * v).sum(axis=0)), np.nan)

    for i in range(n - 1):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        ta = t_out[i]
        h = (t_out[i + 1] - ta) / substeps
        xs = x[:, idx]
        k1 = v[:, idx]
        for s in range(substeps):
            if check is not None:
                check()
            ts = ta + s * h
            if s > 0:
                k1 = field.velocity(ts, xs)
            k2 = field.velocity(ts + 0.5 * h, xs + 0.5 * h * k1)
            k3 = field.velocity(ts + 0.5 * h, xs + 0.5 * h * k2)
            k4 = field.velocity(ts + h, xs + h * k3)
            xs = xs + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[:, idx] = xs
        v = np.full((3, m), np.nan)
        v[:, idx] = field.velocity(t_out[i + 1], xs)
        alive = alive & np.all(np.isfinite(x), axis=0) & np.all(np.isfinite(v), axis=0)
        out[:, :, i + 1] = np.where(alive, x, np.nan).T
        speed[:, i + 1] = np.where(alive, np.sqrt((v * v).sum(axis=0)), np.nan)
    if return_speed:
        return out, speed
    return out


def _segment_lengths(xyz: np.ndarray) -> np.ndarray:
    return np.sqrt((np.diff(xyz, axis=1) ** 2).sum(axis=0))


def travel_times(
    xyz: np.ndarray, v_par: np.ndarray, *, stall: float
) -> np.ndarray:
    """Cumulative travel time along a polyline, in days.

    Parameters
    ----------
    xyz : numpy.ndarray
        ``(3, N)`` finite points.
    v_par : numpy.ndarray
        ``(N - 1,)`` signed along-line speed per segment, in the same
        length unit per day as ``xyz``.
    stall : float
        A segment whose ``v_par`` is not above this (or is not finite)
        takes infinite time, as does everything after it.  Zero-length
        segments take no time.

    Returns
    -------
    numpy.ndarray
        ``(N,)``, ``t[0] = 0``, non-decreasing, ``inf`` once stalled.
    """
    ds = _segment_lengths(xyz)
    v = np.asarray(v_par, dtype=np.float64)
    moving = v > stall
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(ds == 0.0, 0.0, np.where(moving, ds / np.where(moving, v, 1.0), np.inf))
    t = np.concatenate(([0.0], np.cumsum(dt)))
    return t


def resample_by_time(
    xyz: np.ndarray,
    values: Mapping[str, np.ndarray],
    t: np.ndarray,
    t_out: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Resample one polyline at the travel times ``t_out``.

    Linear in time over the finite, strictly increasing prefix of ``t``
    (points repeating an earlier time -- zero-length segments -- are
    dropped); NaN where ``t_out`` lies beyond the reachable span.

    Parameters
    ----------
    xyz : numpy.ndarray
        ``(3, N)`` Cartesian points.
    values : mapping of str to numpy.ndarray
        Per-point arrays ``(N,)``.
    t : numpy.ndarray
        ``(N,)`` travel times from :func:`travel_times`.
    t_out : numpy.ndarray
        ``(K,)`` target instants.

    Returns
    -------
    (xyz, values) : ``(3, K)`` and a dict of ``(K,)`` arrays.
    """
    t = np.asarray(t, dtype=np.float64)
    t_out = np.asarray(t_out, dtype=np.float64)
    reach = np.flatnonzero(~np.isfinite(t))
    n_valid = int(reach[0]) if reach.size else t.size
    keep: list[int] = []
    last = -np.inf
    for k in range(n_valid):
        if t[k] > last:
            keep.append(k)
            last = t[k]
    keep_a = np.asarray(keep, dtype=np.intp)
    k_out = t_out.size
    if keep_a.size == 0:
        return (
            np.full((3, k_out), np.nan),
            {name: np.full(k_out, np.nan) for name in values},
        )
    tp = t[keep_a]
    span = tp[-1] - tp[0]
    tol = 1e-9 * max(span, 1e-300)
    inside = (t_out >= tp[0] - tol) & (t_out <= tp[-1] + tol)
    if keep_a.size == 1:
        xyz_new = np.repeat(xyz[:, keep_a], k_out, axis=1)
        vals_new = {
            name: np.repeat(np.asarray(arr)[keep_a], k_out)
            for name, arr in values.items()
        }
    else:
        xyz_new, vals_new = interp_line(
            tp,
            t_out,
            xyz[:, keep_a],
            {name: np.asarray(arr)[keep_a] for name, arr in values.items()},
            "linear",
        )
    xyz_new = np.where(inside, xyz_new, np.nan)
    vals_new = {name: np.where(inside, arr, np.nan) for name, arr in vals_new.items()}
    return xyz_new, vals_new
