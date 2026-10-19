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
  shown (a non-framed VECTOR's ``component_labels`` are fixed at
  construction, ``views/editors.py`` -- so the established two-rows-one-
  shown ``visible_params`` idiom applies, not a live-relabeled row).
  A *framed* position row (:data:`_POSITION_VECTOR`) is the exception:
  its display frame is switchable, so its labels and units are
  re-read on every editor update.
  ``_direction_sph_param`` always takes the *same* ``label`` as the
  Cartesian twin it replaces (``"Direction"`` / ``"Normal"``, never the
  auto-derived ``"Direction Sph"``/``"Normal Sph"``), so flipping
  ``direction_frame`` reads as one row's component labels changing, not
  two differently-named rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy import units as u

from ..errors import EvaluationError
from ..params import Parameter, ParamKind
from ..primitives import Array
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
    "_direction_port",
    "_triple_from_payload",
]

#: Shared VECTOR kwargs for a pickable r/θ/φ position parameter.
_POSITION_VECTOR: dict[str, Any] = {
    "length": 3,
    "component_labels": ("r", "θ", "φ"),
    "component_units": ("R_sun", "rad", "rad"),
    "pickable": True,
    "framed": True,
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

    ``port`` forwards to :class:`Parameter` (default: auto).  A node
    with a ``direction_frame`` toggle passes ``port=False`` for both
    twins and declares one explicit :func:`_direction_port` instead: the
    twins share one row label, so a drive port on each would show two
    same-named dots, and the explicit port follows whichever frame is
    selected.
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


def _direction_port(name: str, label: str) -> Port:
    """The optional frame-following port of a direction/normal row: one
    3-element ``primitive(array)`` shadowing both the Cartesian ``name``
    row and its ``<name>_sph`` twin, but not ``direction_frame``.  The
    wired triple is read as the visible row would be (Cartesian x/y/z,
    or local r/θ/φ under the spherical frame)."""
    return Port(
        name,
        (Kind("primitive", "array"),),
        optional=True,
        shadows=(name, f"{name}_sph"),
        label=label,
        doc=(
            f"{label} as a 3-element array, read in the current direction "
            f"frame; overrides the {label} row while connected"
        ),
    )


def _triple_from_payload(payload: object, name: str) -> tuple[float, float, float]:
    """The (a, b, c) triple of a wired direction/normal payload: a
    dimensionless array of exactly three elements.

    Raises
    ------
    EvaluationError
        If the payload is not an array, does not hold three elements,
        or carries a unit.
    """
    if not isinstance(payload, Array):
        raise EvaluationError(
            f"port {name!r}: expected a 3-element array; got "
            f"{type(payload).__name__}"
        )
    q = payload.quantity
    if q.size != 3:
        raise EvaluationError(
            f"port {name!r}: expected 3 elements; got array of shape "
            f"{tuple(q.shape)}"
        )
    if not q.unit.is_equivalent(u.dimensionless_unscaled):
        raise EvaluationError(
            f"port {name!r}: a direction must be dimensionless; got unit {q.unit}"
        )
    values = np.asarray(q.to_value(u.dimensionless_unscaled)).ravel()
    return (float(values[0]), float(values[1]), float(values[2]))
