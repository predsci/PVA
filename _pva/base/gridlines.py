"""Structured spherical grid lines: the geometry behind the Plotter's
grid toggle and the Grid Lines node.

SCHEMA (Graph Schema, Plotter / Datasets > Shapes): a grid is three
families of splines over an (r, θ, φ) box -- radial lines, colatitude
lines and longitude lines -- each axis given as ``(min, max, lines,
resolution)`` exactly as pyvisual's ``Plot3d.add_grid`` takes it:
``lines`` is the number of grid lines *across* the axis (the sample
count of the lines that run along the other two axes) and
``resolution`` the number of samples along it for the lines that run
*along* it.  r is in R_sun, θ and φ in radians.

:func:`build_grid_lines` replicates ``add_grid``'s construction but
merges the three families into one :class:`pyvista.PolyData` with
``lines`` connectivity, so it can travel through the graph as a
``dataset(mesh)``; the Plotter instead hands a :class:`GridLinesSpec` to
the viewport, which calls ``add_grid`` itself.  :func:`grid_axis_params`
and :func:`read_grid_axes` are the parameter rows and reader both
consumers share.  pyvista is imported lazily, so this module stays
importable headless.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy import units as u

from .params import Parameter, ParamKind
from .quantity import to_unit

__all__ = [
    "GridAxis",
    "GridLinesSpec",
    "build_grid_lines",
    "grid_axis_params",
    "read_grid_axes",
]

#: One grid axis: ``(min, max, lines, resolution)``.
GridAxis = tuple[float, float, int, int]


@dataclass(frozen=True)
class GridLinesSpec:
    """A Plotter's grid-lines setting: the three axes plus the line
    look (``None`` keeps pyvisual's default for that kwarg).  Frozen and
    hashable so it can sit in the viewport controller's idempotence
    tuple."""

    r: GridAxis
    t: GridAxis
    p: GridAxis
    color: str | None = None
    line_width: float | None = None


def build_grid_lines(r: GridAxis, t: GridAxis, p: GridAxis) -> Any:
    """The grid as one rtp-point :class:`pyvista.PolyData` of polylines.

    Mirrors ``Plot3d.add_grid``'s construction (three spline families
    over :func:`numpy.meshgrid` ``ij`` scales) but merges the families
    into a single ``PolyData`` rather than a ``MultiBlock``.  Points
    stay raw (r, θ, φ) with no frame stamp.
    """
    import pyvista as pv
    from pyvisual.core.mesh3d import build_spline_polydata
    from pyvisual.utils.geometry import ij_meshgrid

    rmin, rmax, rnum, rres = r
    tmin, tmax, tnum, tres = t
    pmin, pmax, pnum, pres = p

    scales = ij_meshgrid(
        np.linspace(rmin, rmax, rnum),
        np.linspace(tmin, tmax, tnum),
        np.linspace(pmin, pmax, pres),
    )
    pgrid = build_spline_polydata(*scales, axis=2)

    scales = ij_meshgrid(
        np.linspace(rmin, rmax, rnum),
        np.linspace(tmin, tmax, tres),
        np.linspace(pmin, pmax, pnum),
    )
    tgrid = build_spline_polydata(*scales, axis=1)

    scales = ij_meshgrid(
        np.linspace(rmin, rmax, rres),
        np.linspace(tmin, tmax, tnum),
        np.linspace(pmin, pmax, pnum),
    )
    rgrid = build_spline_polydata(*scales, axis=0)

    return pv.merge([rgrid, tgrid, pgrid], merge_points=False)


def grid_axis_params(prefix: str = "") -> tuple[Parameter, ...]:
    """The six axis rows -- a range and a ``(lines, res)`` pair for each
    of r, θ and φ -- named ``{prefix}r``, ``{prefix}r_lines``, and so
    on.  The Plotter declares them with the ``grid_`` prefix, the Grid
    Lines node with none."""
    return (
        Parameter(
            f"{prefix}r",
            ParamKind.RANGE,
            (1.0, 5.0),
            unit="R_sun",
            label="r range",
        ),
        Parameter(
            f"{prefix}r_lines",
            ParamKind.INTVECTOR,
            (5, 2),
            length=2,
            component_labels=("lines", "res"),
            label="r lines",
        ),
        Parameter(
            f"{prefix}t",
            ParamKind.RANGE,
            (0.0, 180.0),
            unit_choices=("deg", "rad"),
            label="θ range",
        ),
        Parameter(
            f"{prefix}t_lines",
            ParamKind.INTVECTOR,
            (7, 60),
            length=2,
            component_labels=("lines", "res"),
            label="θ lines",
        ),
        Parameter(
            f"{prefix}p",
            ParamKind.RANGE,
            (0.0, 360.0),
            unit_choices=("deg", "rad"),
            label="φ range",
        ),
        Parameter(
            f"{prefix}p_lines",
            ParamKind.INTVECTOR,
            (13, 120),
            length=2,
            component_labels=("lines", "res"),
            label="φ lines",
        ),
    )


def _axis(params: Any, name: str, unit: u.UnitBase) -> GridAxis:
    """One axis tuple from the ``name`` range row and its ``_lines``
    pair: the range converted to ``unit`` and sorted, both counts
    clamped to at least 1.  A cleared row reads as its declared
    default (in the unit it was declared in), so a blank never
    reaches the geometry."""
    param = params[name]
    value = param.forwarded_value()
    if value is None:
        declared = (param.unit_choices or [param.unit])[0]
        value = u.Quantity(param.default, declared)
    if isinstance(value, u.Quantity):
        value = to_unit(value, unit).value
    lo, hi = sorted(float(v) for v in value)
    lines_param = params[f"{name}_lines"]
    pair = lines_param.value
    if pair is None:
        pair = lines_param.default
    lines, res = pair
    return (lo, hi, max(int(lines), 1), max(int(res), 1))


def read_grid_axes(
    params: Any, prefix: str = ""
) -> tuple[GridAxis, GridAxis, GridAxis]:
    """The ``(r, t, p)`` axis tuples from a parameter set declared with
    :func:`grid_axis_params`: r in R_sun, θ and φ in radians whatever
    unit the rows display.  Never raises on odd values -- a reversed
    range is sorted and a line or sample count below 1 clamps to 1
    (a ``(0, 0, 1, 1)`` axis collapses it to a single value)."""
    return (
        _axis(params, f"{prefix}r", u.R_sun),
        _axis(params, f"{prefix}t", u.rad),
        _axis(params, f"{prefix}p", u.rad),
    )
