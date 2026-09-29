"""Shared VECTOR-parameter kwargs + factories for a position / direction
row (SCHEMA § Shapes, § Mesh Filters).

Split out so Shapes (``nodes/shapes.py``) and Mesh Filters
(``nodes/functions/mesh_filters.py``) share one definition of each
recurring VECTOR shape instead of two hand-kept copies:

- :data:`_POSITION_VECTOR` -- a pickable r/θ/φ position (a shape's
  ``center`` / ``pointa`` / ``start`` / ``observer``; a mesh filter's
  ``origin`` / ``low_point`` / ``high_point`` / ``source_center``).
- :data:`_DIRECTION_VECTOR` -- a plain Cartesian x/y/z direction/normal
  (Shapes only -- always Cartesian-labeled, unlike a mesh filter's own
  axes-agnostic ``normal``/``direction``).
- :data:`_DIRECTION_SPH_VECTOR` -- the local-basis (r, θ, φ) twin of a
  Cartesian direction/normal row: no units, not pickable -- a
  typed-in rotation input, not a picked point. Every direction/normal
  parameter that can be typed in the
  local spherical basis (a shape's ``direction``/``normal``; a Clip
  Plane / Slice Plane / Ray Trace ``normal``/``direction`` while in
  Cartesian space) gets a ``<name>_sph`` row built from this shape plus
  a shared ``direction_frame`` CHOICE picking which of the two rows is
  shown (the VECTOR ``component_labels``-fixed-at-construction
  constraint, ``views/editors.py`` -- so the established two-rows-one-
  shown ``visible_params`` idiom applies, not a live-relabeled row).
  ``_direction_sph_param`` always takes the *same* ``label`` as the
  Cartesian twin it replaces (``"Direction"`` / ``"Normal"``, never the
  auto-derived ``"Direction Sph"``/``"Normal Sph"``), so flipping
  ``direction_frame`` reads as one row's component labels changing, not
  two differently-named rows.
"""

from __future__ import annotations

from typing import Any

from ..params import Parameter, ParamKind
from .abc import Kind, Port

__all__ = [
    "_POSITION_VECTOR",
    "_DIRECTION_VECTOR",
    "_DIRECTION_SPH_VECTOR",
    "_POSITION_KINDS",
    "_position_param",
    "_direction_param",
    "_direction_sph_param",
    "_direction_frame_param",
    "_position_port",
]

#: Shared VECTOR kwargs for a pickable r/θ/φ position parameter.
_POSITION_VECTOR: dict[str, Any] = {
    "length": 3,
    "component_labels": ("r", "θ", "φ"),
    "component_units": ("R_sun", "rad", "rad"),
    "pickable": True,
}

#: Shared VECTOR kwargs for a plain Cartesian x/y/z direction/normal
#: parameter (no units, not pickable -- not a position).
_DIRECTION_VECTOR: dict[str, Any] = {
    "length": 3,
    "component_labels": ("x", "y", "z"),
}

#: Shared VECTOR kwargs for a local-basis (r, θ, φ) direction/normal
#: row -- the spherical twin of :data:`_DIRECTION_VECTOR` (no units,
#: not pickable: a typed-in rotation input evaluated at the node's own
#: anchor point, not a picked position).
_DIRECTION_SPH_VECTOR: dict[str, Any] = {
    "length": 3,
    "component_labels": ("r", "θ", "φ"),
}


def _position_param(name: str, default: tuple[float, float, float]) -> Parameter:
    """A pickable r/θ/φ VECTOR parameter (a shape's ``center`` /
    ``pointa`` / ``start`` / ``observer``)."""
    return Parameter(name, ParamKind.VECTOR, default, **_POSITION_VECTOR)


def _direction_param(
    name: str,
    default: tuple[float, float, float],
    *,
    port: bool | None = None,
) -> Parameter:
    """A plain Cartesian x/y/z VECTOR parameter (a shape's
    ``direction`` / ``normal``).

    ``port`` forwards to :class:`Parameter` (default: auto) -- a caller
    with no plausible use for driving this row from a numeric port
    (Shapes: only one of the direction/direction_sph twins is ever
    forwarded, so a wired twin is meaningless while hidden) passes
    ``port=False``.  This is the sole surviving use of ``port=False``
    in the node registry: every other opt-out was removed
    when opt-in catalog ports replaced always-on drive ports, but a
    twin's opted-out half would still be an unusable, never-forwarded
    port.
    """
    return Parameter(name, ParamKind.VECTOR, default, port=port, **_DIRECTION_VECTOR)


def _direction_sph_param(
    name: str,
    default: tuple[float, float, float],
    *,
    label: str,
    port: bool | None = None,
) -> Parameter:
    """The local-basis (v_r, v_θ, v_φ) twin of a Cartesian
    direction/normal row -- default is a fixed spherical constant
    (radial, ``(1.0, 0.0, 0.0)``), never derived from the Cartesian
    row's own default (no pyvisual import at declare time). ``label``
    is the *same* row label as the Cartesian twin it replaces (e.g.
    ``"Direction"`` for ``direction_sph``) -- not the auto-derived
    ``name.title()`` -- so flipping ``direction_frame`` reads as one
    row changing its component labels, not two differently-named rows.
    ``port`` forwards to :class:`Parameter` like :func:`_direction_param`.
    """
    return Parameter(
        name,
        ParamKind.VECTOR,
        default,
        label=label,
        port=port,
        **_DIRECTION_SPH_VECTOR,
    )


def _direction_frame_param() -> Parameter:
    """The ``direction_frame`` CHOICE picking which of a direction
    row's two twins (Cartesian / local-basis) is shown and evaluated."""
    return Parameter(
        "direction_frame",
        ParamKind.CHOICE,
        "cartesian",
        choices=["cartesian", "spherical"],
        label="Direction frame",
    )


#: Kinds a position port accepts -- a flat 3-element
#: ``primitive(array)`` (a picked point), a ``dataset(stack)``, or a
#: ``dataset(surface)``; shared by Shapes (a shape's position is a
#: single point, not a lattice) and Volume Patch's ``pos`` port.
_POSITION_KINDS: tuple[Kind, ...] = (
    Kind("primitive", "array"),
    Kind("dataset", "stack"),
    Kind("dataset", "surface"),
)


def _position_port(name: str) -> Port:
    """An optional position-shadowing port for a ``name`` position
    parameter (the Thomson Sphere's ``observer`` port, generalized to
    every position-like parameter across Shapes and Volume Patch)."""
    return Port(
        name,
        _POSITION_KINDS,
        optional=True,
        shadows=(name,),
        label=name.replace("_", " ").title(),
        doc=f"{name} position; overrides the {name} parameter while connected",
    )
