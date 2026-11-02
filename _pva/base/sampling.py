"""Shape-preserving point sampling shared by Read's ``points`` method.

:func:`flatten_points` turns a points payload into a flat native
``(3, N)`` array that remembers its source shape and which columns are
finite; :func:`sample_flat` runs a sampler over the finite columns only
and scatters the result back to ``N`` columns (NaN elsewhere);
:func:`attach_samples` re-attaches the sampled arrays to the payload so
the output keeps the input's dimensionality.

Unlike :func:`~_pva.base.geometry.points_from_payload`, nothing is
dropped: a NaN column (field-line padding) stays in place and samples as
NaN.  A radial scale in ``PSI_rsun`` or ``R_sun`` (or dimensionless) is
read as-is -- the native PSI numbers -- so a grid a reader produced
samples back onto its own nodes exactly; any other length unit converts
to ``R_sun``.  Angles convert to radians.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import psi_io  # noqa: F401  (registers PSI_rsun)
from astropy import units as u

from .dataset import GridDataset, StackDataset, rebuild_stack
from .errors import EvaluationError, ValidationError
from .nearest import point_shape
from .primitives import Array
from .quantity import as_quantity, is_dimensionless, to_unit

__all__ = ["FlatPoints", "attach_samples", "flatten_points", "sample_flat"]

_R_AS_IS = (u.Unit("PSI_rsun"), u.R_sun)


@dataclass(frozen=True)
class FlatPoints:
    """A points payload flattened for sampling.

    Attributes
    ----------
    rtp : numpy.ndarray
        Native ``(3, N)`` float64 (r in PSI numbers, angles in rad).
    shape : tuple of int
        The shape the flat order unravels to (C order).
    finite : numpy.ndarray
        ``(N,)`` bool, True where all three coordinates are finite.
    """

    rtp: np.ndarray
    shape: tuple[int, ...]
    finite: np.ndarray


def _radial_native(q: u.Quantity) -> np.ndarray:
    """Radial scale as bare native values (PSI_rsun/R_sun/dimensionless
    as-is, other lengths converted to ``R_sun``)."""
    q = as_quantity(q)
    if is_dimensionless(q) or any(q.unit == unit for unit in _R_AS_IS):
        return np.asarray(q.value, dtype=np.float64)
    return np.asarray(to_unit(q, u.R_sun).value, dtype=np.float64)


def _angle_native(q: u.Quantity) -> np.ndarray:
    q = as_quantity(q)
    if is_dimensionless(q):
        return np.asarray(q.value, dtype=np.float64)
    return np.asarray(to_unit(q, u.rad).value, dtype=np.float64)


def flatten_points(payload: object) -> FlatPoints:
    """Flatten a points payload to native ``(3, N)`` without dropping
    non-finite columns.

    Parameters
    ----------
    payload : Array, GridDataset or StackDataset
        A dimensionless ``(3, N)`` / ``(3,)`` Array, a grid (meshgridded,
        ``indexing="ij"``, C order), or any stack-family dataset.

    Returns
    -------
    FlatPoints

    Raises
    ------
    EvaluationError
        On an unsupported payload, a malformed or unit-bearing Array, a
        coordinate unit that does not convert, or when no point is
        finite.
    """
    if isinstance(payload, Array):
        quantity = payload.quantity
        if not is_dimensionless(quantity):
            raise EvaluationError(
                "points from an Array must be dimensionless (bare "
                f"PSI-convention r, t, p numbers); got unit {quantity.unit}"
            )
        rtp = np.asarray(quantity.value, dtype=np.float64)
        if rtp.ndim == 1 and rtp.size == 3:
            rtp = rtp.reshape(3, 1)
        if rtp.ndim != 2 or rtp.shape[0] != 3:
            raise EvaluationError(
                "points must have shape (3, N) or be a single (r, t, p) "
                f"triple; got {rtp.shape}"
            )
        shape: tuple[int, ...] = (rtp.shape[1],)
    elif isinstance(payload, (GridDataset, StackDataset)):
        try:
            rows = [
                _radial_native(payload.r),
                _angle_native(payload.t),
                _angle_native(payload.p),
            ]
        except ValidationError as exc:
            raise EvaluationError(
                f"point coordinate unit does not convert: {exc}"
            ) from exc
        if isinstance(payload, GridDataset):
            rows = np.meshgrid(*rows, indexing="ij")
        rtp = np.stack([np.asarray(row).reshape(-1) for row in rows], axis=0)
        shape = point_shape(payload)
    else:
        raise EvaluationError(
            "points must be a (3, N) Array, a point stack, or a grid; got "
            f"{type(payload).__name__}"
        )
    finite = np.all(np.isfinite(rtp), axis=0)
    if not finite.any():
        raise EvaluationError("no finite points to sample")
    return FlatPoints(rtp, shape, finite)


def sample_flat(
    call: Callable[[np.ndarray], object], flat: FlatPoints
) -> u.Quantity:
    """Sample at the finite columns of ``flat`` and scatter to ``N``.

    Parameters
    ----------
    call : callable
        Receives the finite ``(3, n)`` columns; returns an
        :class:`~_pva.base.primitives.Array` or a Quantity/array of
        shape ``(n,)`` or ``(k, n)``.
    flat : FlatPoints

    Returns
    -------
    Quantity
        Shape ``(k, N)``, NaN at the non-finite columns.
    """
    out = call(flat.rtp[:, flat.finite])
    quantity = as_quantity(out.quantity if isinstance(out, Array) else out)
    values = np.atleast_2d(quantity.value)
    n_total = flat.finite.size
    dtype = values.dtype if values.dtype.kind == "f" else np.float64
    full = np.full((values.shape[0], n_total), np.nan, dtype=dtype)
    full[:, flat.finite] = values
    return u.Quantity(full, quantity.unit, copy=False)


def attach_samples(
    payload: object, samples: Mapping[str, u.Quantity], flat: FlatPoints
) -> GridDataset | StackDataset:
    """Attach sampled arrays to the payload they were sampled on.

    The sampled arrays come first; an existing array of the same name is
    replaced, every other existing array (and a stack's ``time``) is
    kept.  A grid stays a grid, FieldLines stay FieldLines, a surface
    keeps its faces; an Array becomes a 1-D stack of its points.

    Parameters
    ----------
    payload : Array, GridDataset or StackDataset
        The payload passed to :func:`flatten_points`.
    samples : mapping of str to Quantity
        Each of shape ``(N,)`` (flat order).
    flat : FlatPoints
        The flattening of ``payload``.
    """
    shaped = {name: q.reshape(flat.shape) for name, q in samples.items()}
    if isinstance(payload, GridDataset):
        kept = {k: v for k, v in payload.values.items() if k not in shaped}
        return GridDataset(payload.r, payload.t, payload.p, {**shaped, **kept})
    if isinstance(payload, StackDataset):
        kept = {k: v for k, v in payload.values.items() if k not in shaped}
        return rebuild_stack(
            payload,
            payload.r,
            payload.t,
            payload.p,
            {**shaped, **kept},
            time=payload.time,
        )
    r, t, p = flat.rtp
    return StackDataset(
        u.Quantity(r, u.R_sun),
        u.Quantity(t, u.rad),
        u.Quantity(p, u.rad),
        shaped,
    )
