"""Bare spherical <-> Cartesian point conversion (Qt- and pyvista-free).

Shared by the point-generation Functions (``nodes/functions/pointclouds.py``,
which keeps ``_rtp_to_xyz`` / ``_xyz_to_rtp`` re-exports for its own call
sites) and the Shapes constructors (``nodes/shapes.py``): both convert
bare ``(3, k)`` coordinate arrays between the PSI spherical convention
(r, colatitude t, longitude p) and Cartesian (x, y, z) -- native units
only (R_sun in / out, rad in / out), no Quantity wrapping.

:func:`rtp_native` is the shared "dataset r/t/p scales -> flat native
(3, N) array" coercion -- the Shapes constructors' position ports and
the Tracer materializers' / Read's (``method='points'``)
``points_from_payload`` dataset branch (``nodes/materializers.py``)
both flatten a dataset's own coordinate scales to (R_sun, rad, rad)
the same way.

:func:`points_from_payload` is the shared "launch/position payload ->
flat native (3, N) array" coercion, used by the Shapes constructors'
position ports (``nodes/shapes.py``, ``_ShapeNode._position_rtp``) and
the Tracer materializers' and Read's (``method='points'``) shared
launch-points port (``nodes/materializers.py``, where
``launch_points_from`` is kept as an alias for backward compatibility).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy import units as u

from .dataset import GridDataset, StackDataset
from .errors import EvaluationError, ValidationError
from .primitives import Array
from .quantity import is_dimensionless, to_unit

__all__ = [
    "point_from_payload",
    "points_from_payload",
    "rtp_native",
    "rtp_to_xyz",
    "spherical_basis_to_xyz",
    "spherical_basis_to_xyz_many",
    "stack_from_rtp",
    "stack_from_xyz",
    "xyz_to_rtp",
]


def rtp_to_xyz(rtp: np.ndarray) -> np.ndarray:
    """(3, k) spherical (r, colat t, lon p) -> (3, k) Cartesian."""
    r, t, p = rtp
    sin_t = np.sin(t)
    return np.stack(
        (r * sin_t * np.cos(p), r * sin_t * np.sin(p), r * np.cos(t)),
        axis=0,
    )


def xyz_to_rtp(xyz: np.ndarray) -> np.ndarray:
    """(3, k) Cartesian -> (3, k) spherical, t clipped, p wrapped."""
    x, y, z = xyz
    r = np.sqrt(x * x + y * y + z * z)
    ratio = np.divide(
        z, r, out=np.ones_like(np.asarray(z, dtype=np.float64)), where=r > 0
    )
    t = np.where(r > 0, np.arccos(np.clip(ratio, -1.0, 1.0)), 0.0)
    p = np.mod(np.arctan2(y, x), 2.0 * np.pi)
    return np.stack((r, t, p), axis=0)


def spherical_basis_to_xyz(
    v_rtp: tuple[float, float, float], t: float, p: float
) -> np.ndarray:
    """Rotate one local-basis (v_r, v_θ, v_φ) triple, evaluated at
    colatitude ``t`` / longitude ``p`` (radians), into Cartesian
    (vx, vy, vz).

    A thin scalar wrapper around pyvisual's
    ``cartesian_to_spherical_vec(vr, vt, vp, t, p)`` -- despite the
    name, it rotates *from* the local spherical basis *to* the global
    Cartesian basis (per its own docstring); the radial unit vector
    (1, 0, 0) at ``(t, p)`` comes back equal to
    :func:`rtp_to_xyz`'s unit vector for that same point. Imported
    lazily -- this module stays pyvista-free at import time (module
    docstring).

    Used by the Shapes constructors' spherical-basis direction/normal
    rows (``nodes/shapes.py``) and Mesh Filters' Clip Plane / Slice
    Plane spherical ``normal_sph`` (``nodes/functions/mesh_filters.py``).
    """
    from pyvisual.utils.geometry import cartesian_to_spherical_vec

    vr, vt, vp = (float(c) for c in v_rtp)
    vx, vy, vz = cartesian_to_spherical_vec(vr, vt, vp, float(t), float(p))
    return np.array([vx, vy, vz], dtype=np.float64)


def spherical_basis_to_xyz_many(
    v_rtp: tuple[float, float, float], t: np.ndarray, p: np.ndarray
) -> np.ndarray:
    """Broadcast form of :func:`spherical_basis_to_xyz`: one shared
    (v_r, v_θ, v_φ) triple rotated once per evaluation point, ``t`` /
    ``p`` each shape ``(N,)`` -- Ray Trace's per-origin spherical
    ``direction_sph`` (``nodes/functions/mesh_filters.py``).

    Returns
    -------
    numpy.ndarray
        Shape ``(N, 3)`` Cartesian rows.
    """
    from pyvisual.utils.geometry import cartesian_to_spherical_vec

    vr, vt, vp = (float(c) for c in v_rtp)
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    vx, vy, vz = cartesian_to_spherical_vec(vr, vt, vp, t, p)
    return np.stack((np.asarray(vx), np.asarray(vy), np.asarray(vz)), axis=-1)


def _axis_native(q: u.Quantity, target: u.UnitBase) -> np.ndarray:
    """One coordinate scale as bare native values: dimensionless taken
    as-is (the bare-Array / PSI-native convention), else converted to
    ``target``.

    Raises
    ------
    ValidationError
        If the unit does not convert to ``target``.
    """
    if is_dimensionless(q):
        return np.asarray(q.value, dtype=np.float64)
    return np.asarray(to_unit(q, target).value, dtype=np.float64)


def rtp_native(dataset: Any) -> np.ndarray:
    """A dataset's r/t/p scales as one flat ``(3, N)`` native array.

    Each axis converts independently (:func:`_axis_native`): a
    dimensionless scale is taken as-is, anything else converts to
    (R_sun, rad, rad).  A :class:`~_pva.base.dataset.GridDataset`'s
    1-D scales are expanded to the full meshgrid of grid points
    (``indexing="ij"``) before flattening (C order); a stack's point
    arrays are simply flattened.

    Parameters
    ----------
    dataset : GridDataset or StackDataset
        Anything exposing ``r`` / ``t`` / ``p`` Quantity scales.

    Returns
    -------
    numpy.ndarray
        ``dtype=float64``, shape ``(3, N)``.

    Raises
    ------
    ValidationError
        If an axis's unit does not convert to its native target.
    """
    rows = [
        _axis_native(dataset.r, u.R_sun),
        _axis_native(dataset.t, u.rad),
        _axis_native(dataset.p, u.rad),
    ]
    if isinstance(dataset, GridDataset):
        rows = [axis.reshape(-1) for axis in np.meshgrid(*rows, indexing="ij")]
    else:
        rows = [row.reshape(-1) for row in rows]
    return np.stack(rows, axis=0)


def stack_from_xyz(points: Any) -> StackDataset:
    """Convert an ``(N, 3)`` (or list-of-triples) Cartesian array to a
    ``(N,)`` :class:`~_pva.base.dataset.StackDataset` in (R_sun,
    rad, rad) -- the declared ``dataset(stack)`` shape of every Plotter
    interaction-event payload (SCHEMA § Plotter): a viewport pick or
    camera gesture arrives in Cartesian plotter space and is converted
    here, at the app boundary, via the same :func:`xyz_to_rtp`
    convention every other point-generation path in this module uses.

    Parameters
    ----------
    points : array-like
        Reshaped to ``(-1, 3)`` before conversion.

    Returns
    -------
    StackDataset
        r in R_sun, t/p in rad.
    """
    xyz = np.asarray(points, dtype=float).reshape(-1, 3)
    r, t, p = xyz_to_rtp(xyz.T)
    return StackDataset(
        u.Quantity(np.atleast_1d(r), u.R_sun),
        u.Quantity(np.atleast_1d(t), u.rad),
        u.Quantity(np.atleast_1d(p), u.rad),
    )


def stack_from_rtp(points: Any) -> StackDataset:
    """Wrap an ``(N, 3)`` (or list-of-triples) array as a ``(N,)``
    :class:`~_pva.base.dataset.StackDataset` in (R_sun, rad, rad) --
    an :class:`~_pva.base.nodes.plotter.RTPPlotterNode`'s sibling of
    :func:`stack_from_xyz` (SCHEMA § Plotter): an RTP viewport's mesh
    points are never converted (``PLOTTER_FRAME="spherical"``, "no
    transform anywhere"), so a pick or camera gesture already delivers
    the raw ``(r, t, p)`` triple this function just reshapes and
    stamps with units -- no :func:`xyz_to_rtp` conversion, unlike
    :func:`stack_from_xyz`.

    Parameters
    ----------
    points : array-like
        Reshaped to ``(-1, 3)``; assumed already ``(r, t, p)`` native
        units (R_sun / rad).

    Returns
    -------
    StackDataset
        r in R_sun, t/p in rad.
    """
    rtp = np.asarray(points, dtype=float).reshape(-1, 3)
    r, t, p = rtp[:, 0], rtp[:, 1], rtp[:, 2]
    return StackDataset(
        u.Quantity(np.atleast_1d(r), u.R_sun),
        u.Quantity(np.atleast_1d(t), u.rad),
        u.Quantity(np.atleast_1d(p), u.rad),
    )


def points_from_payload(
    payload: object, *, keep_nonfinite: bool = False
) -> np.ndarray:
    """Normalize a launch/position-points payload to the engine's
    ``(3, N)`` form.

    Accepts a bare :class:`~_pva.base.primitives.Array` already shaped
    ``(3, N)`` (r in R_sun, t/p in radians) — a flat 3-element array (a
    picked point) counts as one ``(3, 1)`` launch point — any
    :class:`~_pva.base.dataset.StackDataset` /
    :class:`~_pva.base.dataset.FieldLines` /
    :class:`~_pva.base.dataset.SurfaceDataset` — the point arrays are
    flattened — or a :class:`~_pva.base.dataset.GridDataset`, whose 1-D
    scales are expanded to the full meshgrid of grid points and raveled
    (C order), both via the shared :func:`rtp_native`.  A dataset's
    coordinates convert to (R_sun, rad, rad) where they carry units; an
    Array carries no per-axis unit metadata, so it must already be
    dimensionless (the bare PSI-convention numbers) -- a unit-bearing
    Array is rejected rather than silently misread.  Columns containing
    a non-finite coordinate (NaN trace padding) are dropped unless
    ``keep_nonfinite`` is set (the caller wants one column per input
    point and handles the gaps itself).

    Used by the Tracer materializers' and Read's (``method='points'``)
    shared launch-points port (``nodes/materializers.py``, aliased there
    as ``launch_points_from`` for backward compatibility) and the
    Shapes constructors' position
    ports (``nodes/shapes.py``, ``_ShapeNode._position_rtp``).

    Raises
    ------
    EvaluationError
        On an unsupported payload type, a malformed array, a
        unit-bearing Array, or a dataset unit that cannot convert.
    """
    if isinstance(payload, Array):
        quantity = payload.quantity
        if not is_dimensionless(quantity):
            raise EvaluationError(
                "launch points from an Array must be dimensionless "
                "(bare PSI-convention r, t, p numbers, R_sun/rad); got "
                f"unit {quantity.unit}"
            )
        arr = np.asarray(quantity.value, dtype=np.float64)
        if arr.ndim == 1 and arr.size == 3:
            # A single (r, t, p) triple — a picked point, a manual
            # Array entry — is one launch point.
            arr = arr.reshape(3, 1)
        if arr.ndim != 2 or arr.shape[0] != 3:
            raise EvaluationError(
                "launch points must have shape (3, N) or be a single "
                f"(r, t, p) triple; got {arr.shape}"
            )
    elif isinstance(payload, (GridDataset, StackDataset)):
        try:
            arr = rtp_native(payload)
        except ValidationError as exc:
            raise EvaluationError(
                f"launch-point coordinate unit does not convert: {exc}"
            ) from exc
    else:
        raise EvaluationError(
            "launch points must be a (3, N) Array, a point stack, or a "
            f"grid; got {type(payload).__name__}"
        )
    finite = np.all(np.isfinite(arr), axis=0)
    if not finite.any():
        raise EvaluationError("no finite launch points remain")
    return arr if keep_nonfinite else arr[:, finite]


def point_from_payload(payload: object) -> np.ndarray:
    """Normalize a position payload to one flat ``(3,)`` native
    (r, t, p) point (the Camera node's ``pos`` port,
    ``nodes/leaves.py``).

    A bare :class:`~_pva.base.primitives.Array` is read by **raw
    value, regardless of unit** (today's Camera-node convention,
    unlike :func:`points_from_payload`'s dimensionless-only Array
    rule) -- any shape reshaping to exactly 3 elements (``(3,)``,
    ``(3, 1)``, ``(1, 3)``) is accepted.  Any dataset
    (`GridDataset` / `StackDataset` family, including `FieldLines` /
    `SurfaceDataset`) goes through :func:`points_from_payload`
    (rtp-native units) and takes its **first finite point** -- the
    Shapes convention (``nodes/shapes.py``,
    ``_ShapeNode._position_rtp``).

    Raises
    ------
    EvaluationError
        On a malformed Array (not exactly 3 elements) or an
        unsupported payload type.
    """
    if isinstance(payload, Array):
        flat = np.asarray(payload.quantity.value, dtype=np.float64).reshape(-1)
        if flat.size != 3:
            raise EvaluationError(
                f"a position Array needs 3 elements (r, t, p); got {flat.size}"
            )
        return flat
    if isinstance(payload, (GridDataset, StackDataset)):
        return points_from_payload(payload)[:, 0]
    raise EvaluationError(
        "a position payload must be a 3-element Array or a dataset; got "
        f"{type(payload).__name__}"
    )
