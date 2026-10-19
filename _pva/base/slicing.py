"""Index-window slicing of grids and stacks (Qt-free).

:func:`slice_grid` and :func:`slice_stack` cut a dataset down to one
index window per axis and keep the rank: a pinned axis (a window of one
point) becomes size 1 and its scale keeps the pinned coordinate.  The
Slice node resolves its parameters into windows and calls them; Nearest
Element builds its windows from a nearest index.

A window is a :class:`slice` over one axis; ``slice(None)`` is the full
extent.  A grid takes three windows (``r``, ``theta``, ``phi``); a stack
takes one per point axis -- ``(point,)`` for a 1-D stack, ``(line,
point)`` for a 2-D stack such as traced field lines.  A stack's time
scale indexes its first axis, so it is cut by the first window.
"""

from __future__ import annotations

from .dataset import AXIS_NAMES, GridDataset, StackDataset, rebuild_stack
from .errors import EvaluationError

__all__ = ["slice_grid", "slice_stack"]


def slice_grid(ds: GridDataset, windows: tuple[slice, slice, slice]) -> GridDataset:
    """``ds`` cut to one window per axis.

    Raises
    ------
    EvaluationError
        If a window selects no points on its axis.
    """
    scales = [s[w] for s, w in zip(ds.scales, windows)]
    for axis, scale in zip(AXIS_NAMES, scales):
        if scale.size == 0:
            raise EvaluationError(f"axis {axis}: the window selects no points")
    values = {
        name: v[windows[0], windows[1], windows[2]] for name, v in ds.values.items()
    }
    return GridDataset(scales[0], scales[1], scales[2], values)


def slice_stack(ds: StackDataset, windows: tuple[slice, ...]) -> StackDataset:
    """``ds`` cut to one window per point axis (see the module
    docstring); the result keeps the class of ``ds`` where
    :func:`~_pva.base.dataset.rebuild_stack` allows.

    Raises
    ------
    EvaluationError
        If the stack's point rank is neither 1 nor 2.
    """
    ndim = ds.r.ndim
    if ndim not in (1, 2):
        raise EvaluationError(f"unsupported stack point rank {ndim}")
    points = [q[windows] for q in (ds.r, ds.t, ds.p)]
    values = {name: v[windows] for name, v in ds.values.items()}
    # Time indexes axis 0 (the entry axis) -- windows[0] is the line
    # window for a 2-D stack, the point window for a 1-D one; either
    # way it's the same axis a time scale indexes.
    time = ds.time[windows[0]] if ds.time is not None else None
    return rebuild_stack(ds, points[0], points[1], points[2], values, time=time)
