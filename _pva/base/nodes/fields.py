"""Analytic field generator nodes: Poloidal Field / Toroidal Field.

SCHEMA (Datasets > Fields): the first param-only `GridDataset`
builders in the app -- a synthetic vector grid built purely from
parameters (no primitive inputs), for teaching and as test fields with
analytically known nulls (a dipole plus a perpendicular uniform field
has exactly two off-axis nulls, closed form in
:class:`PoloidalFieldNode`'s docstring).

Both nodes share one grid (r/theta/phi RANGE plus point-count params,
:meth:`_AnalyticFieldNode._grid_params`) and one output convention (the
three canonical :data:`~_pva.base.dataset.VECTOR_COMPONENTS` keys,
unit Gauss).

- Poloidal Field: an axisymmetric multipole potential field (degree
  ``l``, moment ``M``) plus an optional uniform field along an
  arbitrary Cartesian direction, baked into the one node rather than a
  separate uniform-field node -- summing two vector-variant grids into
  one is not currently supported (Binary Add's target is a single
  selected component of its anchor, not the whole vector).
- Toroidal Field: the corresponding toroidal-potential azimuthal
  field (degree ``l``, amplitude ``A``, radial power ``n``).

Both nodes' associated-Legendre derivative goes through
``scipy.special.lpmv`` (Condon-Shortley phase; the sign is pinned by
the test suite's l=1 / l=2 closed forms), imported lazily inside
:meth:`_AnalyticFieldNode._legendre_sin_dtheta` -- like every other
scipy call in the node registry (``functions/resample.py``
precedent), this module otherwise stays importable with numpy alone.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from ..dataset import VECTOR_COMPONENTS, GridDataset
from ..errors import ValidationError
from ..params import Parameter, ParameterSet, ParamKind
from ..quantity import to_unit
from ..registries import register_node
from ._vectors import _direction_param
from .abc import ConstructorNode, Kind, Port

__all__ = ["PoloidalFieldNode", "ToroidalFieldNode"]

#: The shared Nodes-menu path -- both generators register here so they
#: group under one "Fields" submenu (the single-entry flattening
#: gotcha does not apply -- two types share this path).
_MENU_PATH: tuple[str, str] = ("Datasets", "Fields")


class _AnalyticFieldNode(ConstructorNode):
    """Shared machinery: the r/theta/phi grid params, native-unit
    scale reading, and the vector grid assembly (module docstring)."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return ()

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    @staticmethod
    def _grid_params() -> tuple[Parameter, ...]:
        """The r/theta/phi range and point-count params every subclass
        declares first (module docstring)."""
        return (
            Parameter("r", ParamKind.RANGE, (1.0, 2.5), unit="R_sun", label="r Range"),
            Parameter(
                "theta",
                ParamKind.RANGE,
                (0.0, 180.0),
                unit_choices=("deg", "rad"),
                label="theta Range",
            ),
            Parameter(
                "phi",
                ParamKind.RANGE,
                (0.0, 360.0),
                unit_choices=("deg", "rad"),
                label="phi Range",
            ),
            Parameter(
                "nr",
                ParamKind.INT,
                50,
                minimum=2,
                maximum=2000,
                label="Points along r",
            ),
            Parameter(
                "nt",
                ParamKind.INT,
                91,
                minimum=2,
                maximum=2000,
                label="Points along theta",
            ),
            Parameter(
                "nphi",
                ParamKind.INT,
                181,
                minimum=2,
                maximum=2000,
                label="Points along phi",
            ),
        )

    def _axis_scale(self, name: str, target: u.UnitBase, count_name: str) -> np.ndarray:
        """One RANGE parameter as a native ``linspace`` scale: blank
        fails clearly, and a non-increasing ``(lo, hi)`` fails clearly
        (module docstring)."""
        param = self.params[name]
        value = param.forwarded_value()
        if value is None:
            self._fail(f"parameter {name!r} is blank")
        try:
            arr = to_unit(value, target).value
        except ValidationError as exc:
            self._fail(f"parameter {name!r}: {exc}", cause=exc)
        lo, hi = float(arr[0]), float(arr[1])
        if lo >= hi:
            self._fail(
                f"parameter {name!r} must be increasing (lo < hi); got "
                f"({lo}, {hi})"
            )
        n = int(self.params[count_name].value)
        return np.linspace(lo, hi, n)

    def _scales(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ``(r, t, p)`` native float 1-D scales (R_sun, rad,
        rad)."""
        return (
            self._axis_scale("r", u.R_sun, "nr"),
            self._axis_scale("theta", u.rad, "nt"),
            self._axis_scale("phi", u.rad, "nphi"),
        )

    @staticmethod
    def _mesh(
        r: np.ndarray, t: np.ndarray, p: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The full ``(nr, nt, np)`` meshgrid of the three scales."""
        return np.meshgrid(r, t, p, indexing="ij")

    def _finish(
        self,
        br: np.ndarray,
        bt: np.ndarray,
        bp: np.ndarray,
        r: np.ndarray,
        t: np.ndarray,
        p: np.ndarray,
    ) -> GridDataset:
        """The vector-variant `GridDataset` for one component triple,
        unit Gauss (so a MAS ``MAS_b`` operand converts either way in
        Binary ops)."""
        try:
            return GridDataset(
                u.Quantity(r, u.R_sun),
                u.Quantity(t, u.rad),
                u.Quantity(p, u.rad),
                {
                    VECTOR_COMPONENTS[0]: u.Quantity(br, u.G),
                    VECTOR_COMPONENTS[1]: u.Quantity(bt, u.G),
                    VECTOR_COMPONENTS[2]: u.Quantity(bp, u.G),
                },
            )
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)

    def _float_g(self, name: str) -> float:
        """A FLOAT parameter's value, converted to Gauss (the
        ``_ShapeNode._float`` precedent, ``base/nodes/shapes.py`` --
        reading ``.value`` raw would ignore a non-Gauss unit the user
        set)."""
        param = self.params[name]
        if param.value is None:
            self._fail(f"parameter {name!r} is blank")
        value = param.forwarded_value()
        if isinstance(value, u.Quantity):
            try:
                value = to_unit(value, u.G).value
            except ValidationError as exc:
                self._fail(f"parameter {name!r}: {exc}", cause=exc)
        return float(value)

    def _int(self, name: str) -> int:
        value = self.params[name].value
        if value is None:
            self._fail(f"parameter {name!r} is blank")
        return int(value)

    @staticmethod
    def _legendre(degree: int, x: np.ndarray) -> np.ndarray:
        """``P_l(x)``."""
        import scipy.special as sp

        return sp.eval_legendre(degree, x)

    @staticmethod
    def _legendre_sin_dtheta(degree: int, x: np.ndarray) -> np.ndarray:
        """``sin(theta) * P_l'(cos(theta))`` at ``x = cos(theta)`` --
        via the associated-Legendre identity ``P_l^1(x) = -sin(theta)
        * P_l'(x)`` (module docstring; the sign is pinned by the test
        suite's l=1 / l=2 closed forms)."""
        import scipy.special as sp

        return -sp.lpmv(1, degree, x)


@register_node(
    family="datasets",
    icon="mdi.magnet",
    menu_path=_MENU_PATH,
    name="Poloidal Field",
)
class PoloidalFieldNode(_AnalyticFieldNode):
    """``[] -> dataset(grid)`` -- an axisymmetric multipole potential
    field (degree ``l``, moment ``M``) plus an optional uniform field
    along an arbitrary Cartesian direction (module docstring).

    ``Phi = M P_l(cos(theta)) / r**(l + 1)``, ``B = -grad(Phi)``:

    - ``B_r = (l + 1) M P_l(cos(theta)) / r**(l + 2)``
    - ``B_theta = M sin(theta) P_l'(cos(theta)) / r**(l + 2)``
    - ``B_phi = 0``

    ``l = 1`` reproduces the dipole ``B_r = 2 M cos(theta) / r**3``,
    ``B_theta = M sin(theta) / r**3``.

    The uniform term adds ``B0`` along the unit vector ``d`` (the
    normalized ``uniform_direction``; a zero ``uniform_direction``
    with a nonzero ``uniform`` fails): ``B_r += B0 (d . r_hat)``,
    ``B_theta += B0 (d . theta_hat)``, ``B_phi += B0 (d . phi_hat)``,
    with the local spherical basis

    - ``r_hat = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))``
    - ``theta_hat = (cos(theta) cos(phi), cos(theta) sin(phi), -sin(theta))``
    - ``phi_hat = (-sin(phi), cos(phi), 0)``

    A dipole (``l = 1``) plus a uniform field perpendicular to it
    (``d = x_hat``, ``B0 > 0``) has exactly two off-axis nulls, at
    ``(r, theta, phi) = ((sqrt(2) M / B0)**(1 / 3), pi -
    arctan(sqrt(2)), 0)`` and ``((sqrt(2) M / B0)**(1 / 3),
    arctan(sqrt(2)), pi)`` -- the closed form the test suite checks the
    Null Points node against.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._grid_params(),
                Parameter(
                    "degree",
                    ParamKind.INT,
                    1,
                    minimum=1,
                    maximum=20,
                    label="Degree (l)",
                ),
                Parameter("moment", ParamKind.FLOAT, 1.0, unit="G", label="Moment"),
                Parameter(
                    "uniform", ParamKind.FLOAT, 0.0, unit="G", label="Uniform Field"
                ),
                _direction_param("uniform_direction", (1.0, 0.0, 0.0)),
            )
        )

    def evaluate(self, inputs: dict[str, object]) -> GridDataset:
        r, t, p = self._scales()
        rr, tt, pp = self._mesh(r, t, p)
        degree = self._int("degree")
        moment = self._float_g("moment")
        uniform = self._float_g("uniform")

        cos_t = np.cos(tt)
        pl = self._legendre(degree, cos_t)
        pl_sin = self._legendre_sin_dtheta(degree, cos_t)
        with np.errstate(all="ignore"):
            br = (degree + 1) * moment * pl / rr ** (degree + 2)
            bt = moment * pl_sin / rr ** (degree + 2)
        bp = np.zeros_like(rr)

        if uniform != 0.0:
            direction = self.params["uniform_direction"].value
            if direction is None:
                self._fail("parameter 'uniform_direction' is blank")
            d = np.asarray(direction, dtype=np.float64)
            norm = float(np.linalg.norm(d))
            if norm <= 0.0:
                self._fail(
                    "parameter 'uniform_direction' is the zero vector while "
                    "'uniform' is nonzero"
                )
            d = d / norm
            sin_t = np.sin(tt)
            cos_p = np.cos(pp)
            sin_p = np.sin(pp)
            r_dot_d = sin_t * cos_p * d[0] + sin_t * sin_p * d[1] + cos_t * d[2]
            t_dot_d = cos_t * cos_p * d[0] + cos_t * sin_p * d[1] - sin_t * d[2]
            p_dot_d = -sin_p * d[0] + cos_p * d[1]
            br = br + uniform * r_dot_d
            bt = bt + uniform * t_dot_d
            bp = bp + uniform * p_dot_d

        return self._finish(br, bt, bp, r, t, p)


@register_node(
    family="datasets",
    icon="mdi.rotate-orbit",
    menu_path=_MENU_PATH,
    name="Toroidal Field",
)
class ToroidalFieldNode(_AnalyticFieldNode):
    """``[] -> dataset(grid)`` -- the toroidal-potential azimuthal
    field of degree ``l``, amplitude ``A``, and radial power ``n``
    (module docstring).

    ``T = A P_l(cos(theta)) / r**n``, ``B = curl(T r_hat)``:

    - ``B_r = B_theta = 0``
    - ``B_phi = -d T / d theta = A sin(theta) P_l'(cos(theta)) / r**n``

    ``l = 1`` gives ``B_phi = A sin(theta) / r**n``.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._grid_params(),
                Parameter(
                    "degree",
                    ParamKind.INT,
                    1,
                    minimum=1,
                    maximum=20,
                    label="Degree (l)",
                ),
                Parameter(
                    "amplitude", ParamKind.FLOAT, 1.0, unit="G", label="Amplitude"
                ),
                Parameter(
                    "radial_power",
                    ParamKind.INT,
                    2,
                    minimum=0,
                    maximum=10,
                    label="Radial Power (n)",
                ),
            )
        )

    def evaluate(self, inputs: dict[str, object]) -> GridDataset:
        r, t, p = self._scales()
        rr, tt, _pp = self._mesh(r, t, p)
        degree = self._int("degree")
        amplitude = self._float_g("amplitude")
        n = self._int("radial_power")

        cos_t = np.cos(tt)
        pl_sin = self._legendre_sin_dtheta(degree, cos_t)
        with np.errstate(all="ignore"):
            bp = amplitude * pl_sin / rr**n
        br = np.zeros_like(rr)
        bt = np.zeros_like(rr)
        return self._finish(br, bt, bp, r, t, p)
