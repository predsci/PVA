"""Nearest-point lookup over datasets (Qt-free).

:func:`nearest_index` finds the point of a dataset closest to a query
position and returns its index in the dataset's own point layout;
:func:`take_point` cuts that one entry out, with every value array, as
a one-point 1-D stack; :func:`take_slice` pins chosen axes at that
index and leaves the others free.  The Nearest Index and Nearest
Element nodes are thin wrappers over these.

Index conventions.  Points are flattened in the C order
:func:`~_pva.base.geometry.rtp_native` produces and the flat argmin is
unraveled to the point-array shape:

- ``(point,)`` for a 1-D stack, a surface or a mesh point cloud;
- ``(line, vertex)`` for a bundle (a 2-D stack such as traced field
  lines);
- ``(i_r, i_theta, i_phi)`` for a grid.

The metric is the Euclidean distance in Cartesian space.  Non-finite
points (NaN padding) are ignored; a dataset with no finite point
raises.  A tie resolves to the lowest flat index.

Slice conventions.  The sliceable axes are named by :func:`axis_names`:
``r`` / ``theta`` / ``phi`` for a grid and ``line`` / ``vertex`` for a
bundle; a 1-D stack or surface has none.  :func:`take_slice` follows the
Slice node: no operation lowers rank, so a pinned axis keeps size 1 and
the result is a grid or a stack of the input's own form.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from .dataset import AXIS_NAMES, GridDataset, StackDataset
from .errors import EvaluationError
from .geometry import rtp_native, rtp_to_xyz
from .slicing import slice_grid, slice_stack

__all__ = ["point_shape", "nearest_index", "take_point", "axis_names", "take_slice"]


def point_shape(ds: GridDataset | StackDataset) -> tuple[int, ...]:
    """The shape the flat point order unravels to: the grid shape for
    a `GridDataset`, the common point-array shape for a stack."""
    if isinstance(ds, GridDataset):
        return tuple(ds.shape)
    return tuple(ds.r.shape)


def nearest_index(ds: GridDataset | StackDataset, rtp: np.ndarray) -> tuple[int, ...]:
    """Index of the point of ``ds`` closest to ``rtp``.

    Parameters
    ----------
    ds : GridDataset or StackDataset
        The dataset to search.
    rtp : numpy.ndarray
        The query as a native ``(3,)`` (R_sun, rad, rad) triple.

    Returns
    -------
    tuple of int
        The index into :func:`point_shape` (module docstring).

    Raises
    ------
    EvaluationError
        If no point of ``ds`` is finite.
    """
    shape = point_shape(ds)
    xyz = rtp_to_xyz(rtp_native(ds))
    query = rtp_to_xyz(np.asarray(rtp, dtype=np.float64)[:, None])[:, 0]
    d2 = ((xyz - query[:, None]) ** 2).sum(axis=0)
    d2 = np.where(np.isfinite(d2), d2, np.inf)
    if not np.isfinite(d2).any():
        raise EvaluationError("no finite point")
    flat = int(np.argmin(d2))
    return tuple(int(i) for i in np.unravel_index(flat, shape))


def _one(q: u.Quantity) -> u.Quantity:
    return u.Quantity(np.asarray(q.value).reshape(1), q.unit)


def take_point(ds: GridDataset | StackDataset, index: tuple[int, ...]) -> StackDataset:
    """The single entry of ``ds`` at ``index`` as a one-point 1-D stack.

    Every value array is kept under its own name.  A grid contributes
    its three scale values at ``index``; a stack keeps the time stamp
    of the entry (axis 0) the point belongs to.  The result is always
    a plain `StackDataset`, whatever the class of ``ds``.
    """
    index = tuple(int(i) for i in index)
    if isinstance(ds, GridDataset):
        i, j, k = index
        r = _one(ds.r[i])
        t = _one(ds.t[j])
        p = _one(ds.p[k])
        values = {name: _one(v[i, j, k]) for name, v in ds.values.items()}
        return StackDataset(r, t, p, values)
    r = _one(ds.r[index])
    t = _one(ds.t[index])
    p = _one(ds.p[index])
    values = {name: _one(v[index]) for name, v in ds.values.items()}
    time = _one(ds.time[index[0]]) if ds.time is not None else None
    return StackDataset(r, t, p, values, time=time)


def axis_names(ds: GridDataset | StackDataset) -> tuple[str, ...]:
    """The names of the axes :func:`take_slice` can pin: ``r`` /
    ``theta`` / ``phi`` for a grid, ``line`` / ``vertex`` for a 2-D
    stack, none for a 1-D stack or surface."""
    if isinstance(ds, GridDataset):
        return AXIS_NAMES
    if ds.r.ndim == 2:
        return ("line", "vertex")
    return ()


def take_slice(
    ds: GridDataset | StackDataset, index: tuple[int, ...], pinned: Iterable[str]
) -> GridDataset | StackDataset:
    """``ds`` with the axes named in ``pinned`` cut to size 1 at
    ``index`` and every other axis kept whole.

    Parameters
    ----------
    ds : GridDataset or StackDataset
        The dataset to slice.
    index : tuple of int
        The index into :func:`point_shape`, as :func:`nearest_index`
        returns it.
    pinned : iterable of str
        Axis names from :func:`axis_names`.

    Raises
    ------
    EvaluationError
        If ``ds`` has no axis to slice, or a name in ``pinned`` is not
        one of its axes.
    """
    names = axis_names(ds)
    if not names:
        raise EvaluationError("the dataset has no axis to slice")
    pinned = set(pinned)
    bad = sorted(pinned - set(names))
    if bad:
        raise EvaluationError(
            f"cannot pin {bad!r}; the axes of this dataset are {list(names)!r}"
        )
    windows = tuple(
        slice(int(i), int(i) + 1) if name in pinned else slice(None)
        for name, i in zip(names, index)
    )
    if isinstance(ds, GridDataset):
        return slice_grid(ds, windows)
    return slice_stack(ds, windows)
