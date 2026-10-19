"""Volume Patch: a small Cartesian ``dataset(volume)`` cube trilinearly
interpolated out of a 3-D grid (SCHEMA, Functions > Dataset).

The third Functions > Dataset entry, alongside Downsample / Upsample
(``resample.py``): a cube of edge length ``size`` (R_sun), sampled at
``resolution`` points per axis, centered on a pickable position
(``pos`` port or parameter -- the Shapes position-port pattern,
``nodes/_vectors.py``), trilinearly interpolated
(`scipy.interpolate.RegularGridInterpolator`) out of the wired 3-D
`~_pva.base.dataset.GridDataset`'s own native (R_sun, rad, rad) scales.
Every value array interpolates independently -- a vector grid's three
components keep their own names, each treated as an ordinary scalar
array (no vector reconstruction).

``x`` declares the generic ``Kind("dataset")`` rather than
``dataset(grid)`` specifically, so a Function node feeding it (whose
own output kind is always the generic ``dataset``, data-dependent)
wires in at all -- ``evaluate`` (not the port declaration) is what
actually requires a `~_pva.base.dataset.GridDataset` payload, raising a
clear message otherwise; ``refresh_domains`` silently no-ops on a
non-grid instead.

phi is periodic: a query phi is first folded into the grid's own
``[p[0], p[0] + 2*pi)`` period (:func:`_wrap_phi`); when the grid's own
span falls one spacing short of a full turn (no baked-in seam overlap,
unlike the MAS convention), one extra phi sample is padded in from the
grid's own first phi slab so a query landing in that last sliver still
interpolates -- but only when the grid's span already comes within one
spacing of a full turn, never for a grid that only covers a wedge of
phi. r and theta carry no such wrap: a query outside the grid's r/theta
domain (or, after the phi handling above, still outside the phi
domain) reads NaN in every affected value array -- pyvista's volume
mappers cannot take NaN directly, so the Plot commit path
(``base/plot3d.py``'s ``add_volume_dataset``) fills it with the finite
minimum (or the render row's own ``clim[0]``) on a private copy before
handing the image to ``add_volume``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from ...dataset import GridDataset, VolumeDataset
from ...errors import EvaluationError
from ...geometry import _axis_native, points_from_payload, rtp_to_xyz, xyz_to_rtp
from ...params import Parameter, ParameterSet, ParamKind
from ...quantity import to_unit
from ...registries import register_node
from .._vectors import _position_param, _position_port
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require
from ...align import cell_size
from .registry_entries import live_rtol

__all__ = ["VolumePatchNode"]

#: Two-pi, spelled out once (phi-period arithmetic, :func:`_wrap_phi`).
_TWO_PI = 2.0 * np.pi



def _snap_to_ends(query: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Queries within the alignment tolerance (``align.rtol`` times one
    grid spacing) outside either end of ``axis`` are moved onto that
    end, so a point meant to sit on the boundary is interpolated rather
    than filled with NaN."""
    tol = live_rtol() * cell_size(axis)
    if tol <= 0.0:
        return query
    lo, hi = float(axis[0]), float(axis[-1])
    out = np.array(query, dtype=np.float64, copy=True)
    out[(out < lo) & (out >= lo - tol)] = lo
    out[(out > hi) & (out <= hi + tol)] = hi
    return out

def _wrap_phi(
    p: np.ndarray, arrays: dict[str, np.ndarray], p_q: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Fold query longitudes into the grid's own period, padding one
    extra phi sample when the grid stops just short of a full turn.

    ``p`` (the grid's own, already-increasing phi scale) and ``arrays``
    (every value array, shape ``(nr, nt, np)``) are returned unchanged
    unless a pad is added; ``p_q`` always comes back folded into
    ``[p[0], p[0] + 2*pi)``.

    A grid whose own span (``p[-1] - p[0]``) already reaches a full
    turn (the MAS convention: an overlapping seam sample) needs no
    padding -- every folded query already falls inside ``[p[0],
    p[-1]]``.  A grid that instead stops one spacing short of a full
    turn (no overlap) gets one extra sample appended at ``p[0] +
    2*pi``, copied from the grid's own first phi slab (the physically
    true value there) -- but only when the existing span is already
    within one spacing of a full turn; a grid covering only a wedge of
    phi has no business claiming the rest of the circle, and a query
    landing in that gap is left to interpolate to NaN.
    """
    p_q = p[0] + np.mod(p_q - p[0], _TWO_PI)
    if p.size < 2:
        return p, arrays, p_q
    span = float(p[-1] - p[0])
    if span >= _TWO_PI:
        return p, arrays, p_q
    dp = float(np.mean(np.diff(p)))
    if span < _TWO_PI - dp:
        return p, arrays, p_q
    p_padded = np.concatenate([p, [p[0] + _TWO_PI]])
    arrays_padded = {
        name: np.concatenate([arr, arr[:, :, :1]], axis=2)
        for name, arr in arrays.items()
    }
    return p_padded, arrays_padded, p_q


def _size_r_sun(node: FunctionNode, name: str) -> float:
    """A FLOAT parameter's value, converted to R_sun when it carries a
    unit (mirrors ``_ShapeNode._float``, ``nodes/shapes.py``)."""
    param = node.params[name]
    require(node, not param.is_blank, f"'{name}' is blank")
    value = param.forwarded_value()
    if isinstance(value, u.Quantity):
        value = to_unit(value, u.R_sun).value
    return float(value)


@register_node(
    family="functions",
    icon="mdi.cube-outline",
    menu_path=("Functions", "Dataset"),
    name="Volume Patch",
)
class VolumePatchNode(FunctionNode):
    """``[x: dataset, pos?: position] -> dataset(volume)``

    A small Cartesian cube (edge ``size``, ``resolution`` samples per
    axis) centered on ``pos``, trilinearly interpolated out of the
    wired 3-D grid's own native scales (module docstring). ``x``
    accepts any dataset statically (module docstring) but
    :meth:`evaluate` requires a `~_pva.base.dataset.GridDataset`
    payload at runtime. ``pos`` derives to the grid's own domain
    midpoint (r, theta, phi) once a grid is wired
    (:meth:`refresh_domains`) -- a user-set value is never overwritten,
    and a port connection always overrides both.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset"),),
                doc="The 3-D grid to interpolate the patch from",
            ),
            _position_port("pos"),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("pos", None),
                Parameter(
                    "size",
                    ParamKind.FLOAT,
                    0.2,
                    minimum=1e-6,
                    unit="R_sun",
                    label="Edge Length",
                ),
                Parameter(
                    "resolution",
                    ParamKind.INT,
                    64,
                    minimum=2,
                    maximum=256,
                    label="Samples per Axis",
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "volume")

    # -- interface refresh -------------------------------------------------

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        x = inputs.get("x")
        if not isinstance(x, GridDataset):
            return
        r = _axis_native(x.r, u.R_sun)
        t = _axis_native(x.t, u.rad)
        p = _axis_native(x.p, u.rad)
        mid = tuple(
            float((axis.min() + axis.max()) / 2.0) for axis in (r, t, p)
        )
        self.params["pos"].set_derived(mid)

    # -- evaluation ----------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> VolumeDataset:
        with guard(self):
            grid = get_input(self, inputs, "x")
            require(
                self,
                isinstance(grid, GridDataset),
                "Volume Patch requires a grid dataset (rank-3 r, theta, phi "
                f"scales); got {type(grid).__name__}",
            )
            require(
                self,
                all(n >= 2 for n in grid.shape),
                "Volume Patch requires a 3-D grid (all three axes free)",
            )
            require(
                self,
                len(grid.values) >= 1,
                "Volume Patch requires at least one value array",
            )

            rtp = self._position_rtp(inputs)
            center = rtp_to_xyz(rtp)

            n = int(self.params["resolution"].value)
            size = _size_r_sun(self, "size")
            spacing = size / (n - 1)
            origin_xyz = center - size / 2.0

            axis = spacing * np.arange(n, dtype=np.float64)
            xs, ys, zs = (origin_xyz[i] + axis for i in range(3))
            xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
            points_xyz = np.stack(
                [xx.ravel(order="F"), yy.ravel(order="F"), zz.ravel(order="F")],
                axis=0,
            )
            r_q, t_q, p_q = xyz_to_rtp(points_xyz)

            r_ax, t_ax, p_ax, values_native = self._native_scales(grid)
            # A query on the polar axis or the inner boundary lands a
            # round-off outside a remeshed scale: snap it onto the end
            # within the alignment tolerance of one grid spacing.
            r_q = _snap_to_ends(r_q, r_ax)
            t_q = _snap_to_ends(t_q, t_ax)
            p_ax, values_native, p_q = _wrap_phi(p_ax, values_native, p_q)

            from scipy.interpolate import RegularGridInterpolator

            query = np.column_stack((r_q, t_q, p_q))
            units = {name: q.unit for name, q in grid.values.items()}
            values_out: dict[str, u.Quantity] = {}
            for name, arr in values_native.items():
                interp = RegularGridInterpolator(
                    (r_ax, t_ax, p_ax),
                    arr,
                    method="linear",
                    bounds_error=False,
                    fill_value=np.nan,
                )
                flat = interp(query)
                reshaped = flat.reshape((n, n, n), order="F")
                values_out[name] = u.Quantity(
                    reshaped, units[name], dtype=None, copy=False
                )

            return VolumeDataset(
                u.Quantity(origin_xyz, u.R_sun),
                u.Quantity(np.full(3, spacing), u.R_sun),
                values_out,
            )

    def _position_rtp(self, inputs: dict[str, object]) -> np.ndarray:
        """The (r, t, p) triple for the patch center: the ``pos``
        port's payload (its first point) when connected, else the
        ``pos`` parameter's effective (explicit-or-derived) value
        (mirrors ``_ShapeNode._position_rtp``, ``nodes/shapes.py``)."""
        payload = inputs.get("pos")
        if payload is not None:
            try:
                points = points_from_payload(payload)
            except EvaluationError as exc:
                raise evaluation_error(self, f"port 'pos': {exc}") from exc
            return points[:, 0]
        value = self.params["pos"].effective
        require(self, value is not None, "position is blank -- set 'pos' or wire a point")
        return np.asarray(value, dtype=np.float64)

    @staticmethod
    def _native_scales(
        grid: GridDataset,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """The grid's three native (R_sun, rad, rad) scales and every
        value array as a bare ``ndarray``, each axis flipped (with its
        matching value-array axis) so all three scales come back
        strictly increasing -- `~scipy.interpolate.RegularGridInterpolator`
        requires it."""
        r = _axis_native(grid.r, u.R_sun)
        t = _axis_native(grid.t, u.rad)
        p = _axis_native(grid.p, u.rad)
        arrays = {name: np.asarray(q.value) for name, q in grid.values.items()}
        for axis_index, scale in enumerate((r, t, p)):
            if scale.size > 1 and scale[0] > scale[-1]:
                if axis_index == 0:
                    r = scale[::-1]
                elif axis_index == 1:
                    t = scale[::-1]
                else:
                    p = scale[::-1]
                arrays = {
                    name: np.flip(arr, axis=axis_index) for name, arr in arrays.items()
                }
        return r, t, p, arrays
