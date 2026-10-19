"""Point Generation: lattices of new points around a dataset, or
around a single center (SCHEMA, Datasets > Point Generation).

Each node takes an optional dataset — a grid (whose points are the
full meshgrid of its scales) or a stack (whose points are used
directly) — and, for **each** of its k input points, generates m new
points around it.  Unwired, ``center`` is the single seed instead: one
lattice (m points) is generated around it, ``x``'s absence read as "no
input points to iterate, just the one center."  The output is a
**column-stacked** mesh-variant ``dataset(stack)``: 1-D r / t / p
arrays of length k·m (each input point's lattice contiguous, input
points in C order), ready to feed anything that consumes points — a
trace node's ``lps`` port, Interpolate, Extract, Plot.

- **Fibonacci Sphere** — m = ``n`` points on a golden-spiral lattice
  over the sphere of ``radius`` around each input point (the
  deterministic sibling of mapflpy's default launch lattice, scaled and
  recentered).
- **Cartesian Grid** — an ``nx × ny × nz`` meshgrid of Cartesian
  offsets spanning ``dx`` / ``dy`` / ``dz`` (full widths per axis)
  centered on each input point; generated in xyz space, returned in
  rtp.  A ``spherical`` BOOL (default off) masks the lattice down to
  its inscribed ellipsoid: offsets outside the ellipsoid with
  semi-axes ``dx / 2``, ``dy / 2``, ``dz / 2`` are dropped (an axis
  with a single point or zero width contributes nothing).
- **Spherical Wedge** — an ``nr × nt × np`` meshgrid of spherical
  offsets spanning ``dr`` / ``dt`` / ``dp`` (full widths) centered on
  each input point's own (r, t, p).

All three carry an ``include_seeds`` BOOL (default off): when on, each
input point precedes its lattice in the output (k·(m+1) points); and a
pickable r/θ/φ ``center`` VECTOR, the seed used while ``x`` is
unwired -- wired, ``center`` is ignored (the ``x`` port's tooltip says
so) and every input point gets its own lattice, as before.

Coordinate handling follows the PSI convention (§ Graph Schema):
input r converts to R_sun and t / p to radians where units are
carried (dimensionless arrays are taken as native); non-finite input
points (NaN trace padding) are dropped before generation.  The
generated points are normalized through an xyz round-trip -- an offset
past a pole reflects to the antipodal longitude, and (Spherical Wedge)
an offset past the origin reflects through it -- so the output is
always a valid spherical point set; Spherical Wedge rejects a ``dr``
wide enough to drive a point's radius negative (``dr > 2 * min(r)``)
rather than let it fold back on itself silently.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Iterable
from typing import Any

import astropy.units as u
import numpy as np

from ...errors import ValidationError
from ...dataset import GridDataset, StackDataset
from ...geometry import rtp_to_xyz, xyz_to_rtp
from ...params import ParamKind, Parameter, ParameterSet
from ...registries import register_node
from .._vectors import _position_param
from ..abc import FunctionNode, Kind, Port
from ._scaffold import get_input, guard, require

__all__ = [
    "CartesianGridNode",
    "FibonacciSphereNode",
    "SphericalWedgeNode",
    "seed_points",
]

#: The golden angle (radians) driving the Fibonacci lattice.
_GOLDEN_ANGLE: float = np.pi * (3.0 - np.sqrt(5.0))

#: Datasets > Point Generation's shared menu path (family ``datasets``,
#: like Fields).
_MENU_PATH: tuple[str, ...] = ("Datasets", "Point Generation")

#: The default ``center``: the solar surface, equator, phi = 0.
_DEFAULT_CENTER: tuple[float, float, float] = (1.0, math.pi / 2, 0.0)


def _to_native(q: u.Quantity, target: u.UnitBase, axis: str) -> np.ndarray:
    """One coordinate array as bare native values (R_sun / rad)."""
    if q.unit.physical_type == "dimensionless":
        return np.asarray(q.value, dtype=np.float64)
    try:
        return np.asarray(q.to(target).value, dtype=np.float64)
    except u.UnitConversionError as exc:
        raise ValidationError(
            f"point coordinate {axis!r}: unit {q.unit} does not convert to {target}"
        ) from exc


def seed_points(payload: object) -> np.ndarray:
    """The (3, k) native-unit seed points of a dataset.

    A grid contributes the full meshgrid of its scales (C order); a
    stack contributes its point arrays flattened.  Columns containing a
    non-finite coordinate are dropped.

    Raises
    ------
    ValidationError
        On a non-dataset payload, a unit that cannot convert, or an
        empty result.
    """
    if isinstance(payload, GridDataset):
        r, t, p = (
            _to_native(payload.r, u.R_sun, "r"),
            _to_native(payload.t, u.rad, "t"),
            _to_native(payload.p, u.rad, "p"),
        )
        rr, tt, pp = np.meshgrid(r, t, p, indexing="ij")
        seeds = np.stack((rr.reshape(-1), tt.reshape(-1), pp.reshape(-1)), axis=0)
    elif isinstance(payload, StackDataset):
        seeds = np.stack(
            (
                _to_native(payload.r, u.R_sun, "r").reshape(-1),
                _to_native(payload.t, u.rad, "t").reshape(-1),
                _to_native(payload.p, u.rad, "p").reshape(-1),
            ),
            axis=0,
        )
    else:
        raise ValidationError(
            f"point generation requires a dataset input; got {type(payload).__name__}"
        )
    seeds = seeds[:, np.all(np.isfinite(seeds), axis=0)]
    if seeds.shape[1] == 0:
        raise ValidationError("no finite input points to generate around")
    return seeds


class _PointGeneratorBase(FunctionNode):
    """Shared plumbing: the dataset port, the seeds toggle, the
    column-stacked mesh-stack output."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset"),),
                optional=True,
                doc="Points to generate around; unwired, the center "
                "parameter is the single seed",
            ),
        )

    def declare_params(self) -> ParameterSet:
        entries = [_position_param("center", _DEFAULT_CENTER)]
        entries.extend(self._lattice_params())
        entries.append(
            Parameter(
                "include_seeds",
                ParamKind.BOOL,
                False,
                label="Include Input Points",
            )
        )
        return ParameterSet(tuple(entries))

    def _lattice_params(self) -> Iterable[Parameter]:
        """The lattice-shaping parameters, per concrete node."""
        return ()

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def _center_seed(self) -> np.ndarray:
        """The single seed point from the ``center`` parameter (used
        while ``x`` is unwired): native (r in R_sun, theta/phi in rad)
        shape ``(3, 1)``."""
        value = self.params["center"].value
        require(self, value is not None, "parameter 'center' is blank")
        return np.asarray(value, dtype=np.float64).reshape(3, 1)

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            payload = get_input(self, inputs, "x", required=False)
            seeds = seed_points(payload) if payload is not None else self._center_seed()
            generated = self._generate(seeds, self.params.forwarded())
            require(
                self,
                generated.ndim == 3 and generated.shape[1] == 3,
                f"generator produced shape {generated.shape}; expected (k, 3, m)",
            )
            if bool(self.params["include_seeds"].value):
                generated = np.concatenate(
                    (seeds.T[:, :, np.newaxis], generated), axis=2
                )
            flat = np.concatenate(list(generated), axis=1)  # (3, k*m)
            # normalized through an xyz round-trip (an offset past a
            # pole reflects to the antipodal longitude)
            rtp = xyz_to_rtp(rtp_to_xyz(flat))
            return StackDataset(
                u.Quantity(rtp[0], u.R_sun),
                u.Quantity(rtp[1], u.rad),
                u.Quantity(rtp[2], u.rad),
            )

    @abstractmethod
    def _generate(self, seeds: np.ndarray, forwarded: dict[str, Any]) -> np.ndarray:
        """Per-seed lattices: (3, k) seeds → (k, 3, m) generated points
        in native spherical coordinates."""


@register_node(
    family="datasets",
    icon="mdi.globe-model",
    menu_path=_MENU_PATH,
    name="Fibonacci Sphere",
)
class FibonacciSphereNode(_PointGeneratorBase):
    """``[x: dataset] -> dataset(stack)`` — a golden-spiral lattice of
    ``n`` points on the sphere of ``radius`` around each input point."""

    __slots__ = ()

    def _lattice_params(self) -> Iterable[Parameter]:
        return (
            Parameter(
                "n",
                ParamKind.INT,
                32,
                minimum=1,
                maximum=100_000,
                label="Points per Sphere (n)",
            ),
            Parameter(
                "radius",
                ParamKind.FLOAT,
                0.05,
                minimum=0.0,
                unit="R_sun",
                label="Sphere Radius",
            ),
        )

    def _generate(self, seeds: np.ndarray, forwarded: dict[str, Any]) -> np.ndarray:
        n = int(forwarded["n"])
        radius = forwarded["radius"]
        if isinstance(radius, u.Quantity):
            radius = float(radius.to(u.R_sun).value)
        i = np.arange(n, dtype=np.float64)
        z = 1.0 - 2.0 * (i + 0.5) / n
        rho = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
        phi = i * _GOLDEN_ANGLE
        unit_sphere = np.stack(
            (rho * np.cos(phi), rho * np.sin(phi), z), axis=0
        )  # (3, n)
        centers = rtp_to_xyz(seeds)  # (3, k)
        xyz = centers.T[:, :, np.newaxis] + radius * unit_sphere[np.newaxis]
        return np.stack([xyz_to_rtp(pts) for pts in xyz], axis=0)


@register_node(
    family="datasets",
    icon="mdi.grid",
    menu_path=_MENU_PATH,
    name="Cartesian Grid",
)
class CartesianGridNode(_PointGeneratorBase):
    """``[x: dataset] -> dataset(stack)`` — an nx × ny × nz Cartesian
    meshgrid spanning ``dx`` / ``dy`` / ``dz`` (full widths per axis)
    centered on each input point; a ``spherical`` mask keeps the
    inscribed ellipsoid."""

    __slots__ = ()

    def _lattice_params(self) -> Iterable[Parameter]:
        counts = tuple(
            Parameter(
                name,
                ParamKind.INT,
                3,
                minimum=1,
                maximum=1_000,
                label=f"Points along {name[-1]} (n{name[-1]})",
            )
            for name in ("nx", "ny", "nz")
        )
        widths = tuple(
            Parameter(
                name,
                ParamKind.FLOAT,
                0.1,
                minimum=0.0,
                unit="R_sun",
                label=f"{axis} Width",
            )
            for name, axis in (("dx", "x"), ("dy", "y"), ("dz", "z"))
        )
        return counts + widths + (
            Parameter("spherical", ParamKind.BOOL, False, label="Spherical Mask"),
        )

    def _generate(self, seeds: np.ndarray, forwarded: dict[str, Any]) -> np.ndarray:
        counts = tuple(int(forwarded[name]) for name in ("nx", "ny", "nz"))
        widths = []
        for name in ("dx", "dy", "dz"):
            value = forwarded[name]
            if isinstance(value, u.Quantity):
                value = float(value.to(u.R_sun).value)
            widths.append(float(value))
        axes = [
            np.linspace(-w / 2.0, w / 2.0, n) if n > 1 else np.zeros(1)
            for n, w in zip(counts, widths)
        ]
        ox, oy, oz = np.meshgrid(*axes, indexing="ij")
        offsets = np.stack(
            (ox.reshape(-1), oy.reshape(-1), oz.reshape(-1)), axis=0
        )  # (3, m)
        if bool(forwarded["spherical"]):
            quad = np.zeros(offsets.shape[1])
            for i, (n, w) in enumerate(zip(counts, widths)):
                if n > 1 and w > 0.0:
                    quad += (offsets[i] / (w / 2.0)) ** 2
            keep = quad <= 1.0 + 1e-9
            require(
                self,
                bool(np.any(keep)),
                "spherical mask removed every lattice point; raise "
                "nx/ny/nz or turn the mask off",
            )
            offsets = offsets[:, keep]
        centers = rtp_to_xyz(seeds)  # (3, k)
        xyz = centers.T[:, :, np.newaxis] + offsets[np.newaxis]
        return np.stack([xyz_to_rtp(pts) for pts in xyz], axis=0)


@register_node(
    family="datasets",
    icon="mdi6.globe-model",
    menu_path=_MENU_PATH,
    name="Spherical Wedge",
)
class SphericalWedgeNode(_PointGeneratorBase):
    """``[x: dataset] -> dataset(stack)`` — an nr × nt × np spherical
    meshgrid spanning ``dr`` / ``dt`` / ``dp`` centered on each input
    point's own (r, t, p)."""

    __slots__ = ()

    def _lattice_params(self) -> Iterable[Parameter]:
        return (
            Parameter(
                "nr",
                ParamKind.INT,
                3,
                minimum=1,
                maximum=1_000,
                label="Points along r (nr)",
            ),
            Parameter(
                "nt",
                ParamKind.INT,
                3,
                minimum=1,
                maximum=1_000,
                label="Points along theta (nt)",
            ),
            Parameter(
                "np",
                ParamKind.INT,
                3,
                minimum=1,
                maximum=1_000,
                label="Points along phi (np)",
            ),
            Parameter(
                "dr",
                ParamKind.FLOAT,
                0.05,
                minimum=0.0,
                unit="R_sun",
                label="r Width",
            ),
            Parameter(
                "dt",
                ParamKind.FLOAT,
                5.0,
                minimum=0.0,
                unit_choices=("deg", "rad"),
                label="theta Width",
            ),
            Parameter(
                "dp",
                ParamKind.FLOAT,
                5.0,
                minimum=0.0,
                unit_choices=("deg", "rad"),
                label="phi Width",
            ),
        )

    def _generate(self, seeds: np.ndarray, forwarded: dict[str, Any]) -> np.ndarray:
        counts = tuple(int(forwarded[name]) for name in ("nr", "nt", "np"))
        widths = []
        for name, target in (("dr", u.R_sun), ("dt", u.rad), ("dp", u.rad)):
            value = forwarded[name]
            if isinstance(value, u.Quantity):
                value = float(value.to(target).value)
            widths.append(float(value))
        min_r = float(np.min(seeds[0]))
        require(
            self,
            widths[0] <= 2.0 * min_r,
            f"Spherical Wedge: dr={widths[0]:g} R_sun exceeds 2x the "
            f"smallest input r ({min_r:g} R_sun); it would drive a "
            "generated point's radius negative -- lower dr or increase r",
        )
        axes = [
            np.linspace(-w / 2.0, w / 2.0, n) if n > 1 else np.zeros(1)
            for n, w in zip(counts, widths)
        ]
        orr, ott, opp = np.meshgrid(*axes, indexing="ij")
        offsets = np.stack(
            (orr.reshape(-1), ott.reshape(-1), opp.reshape(-1)), axis=0
        )  # (3, m)
        return seeds.T[:, :, np.newaxis] + offsets[np.newaxis]
