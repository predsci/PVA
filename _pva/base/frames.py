"""Display frames for a framed position VECTOR (Qt-free).

A framed position row (``Parameter(framed=True)``) always *stores* its
point as native ``(r, θ, φ)`` in ``(R_sun, rad, rad)`` -- macros,
animation drivers, picks and ports all index those components.  The
frame is only how the editor *represents* the stored point:

- ``rtp`` -- ``(r, θ, φ)``, the stored frame (default units: the live
  ``units.length`` for ``r``, radians for both angles);
- ``xyz`` -- Cartesian ``(x, y, z)``, all three in a length unit;
- ``latlon`` -- ``(r, lat, lon)`` with ``lat = 90° - θ`` and ``lon = φ``
  (default units: the live ``units.length``, degrees, degrees).

Each component can override the frame's default unit with another member
of its unit family (:func:`frame_unit_family`).  :func:`to_frame` maps a
stored triple to the shown triple and :func:`from_frame` maps a shown
triple back; ``None`` components pass through (a partly blank row stays
partly blank) except in ``xyz``, where a point is meaningful only whole,
so any blank component blanks all three in both directions.

The inverse ``xyz`` conversion wraps φ into ``[0, 2π)``; a point on the
origin maps to ``θ = φ = 0`` and one on the polar axis to ``φ = 0``.
The ``latlon`` conversion neither wraps nor clamps.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .geometry import rtp_to_xyz, xyz_to_rtp
from .params import FRAME_FAMILIES, VECTOR_FRAMES
from .units import ANGLE_UNITS, LENGTH_UNITS, convert, preferred_unit

__all__ = [
    "FRAMES",
    "FRAME_LABELS",
    "FRAME_ORDER",
    "NATIVE_UNITS",
    "effective_display_units",
    "frame_component_labels",
    "frame_default_units",
    "frame_unit_family",
    "from_frame",
    "to_frame",
]

#: The selectable display frames, ``rtp`` first.
FRAMES: tuple[str, ...] = VECTOR_FRAMES

#: The frame combo's item text per frame.
FRAME_LABELS: dict[str, str] = {
    "xyz": "Cartesian Coordinates",
    "rtp": "Spherical Coordinates",
    "latlon": "Longitude-Latitude",
}

#: The order the frame combos list the frames in (display only;
#: :data:`FRAMES` stays the storage/validation tuple).
FRAME_ORDER: tuple[str, ...] = ("xyz", "rtp", "latlon")

#: The stored (native) units of a framed position's ``(r, θ, φ)``.
NATIVE_UNITS: tuple[str, str, str] = ("R_sun", "rad", "rad")

_LABELS: dict[str, tuple[str, str, str]] = {
    "rtp": ("r", "θ", "φ"),
    "xyz": ("x", "y", "z"),
    "latlon": ("r", "lat", "lon"),
}


def _check(frame: str) -> None:
    if frame not in FRAME_FAMILIES:
        raise ValueError(
            f"unknown frame {frame!r} (expected one of {list(FRAME_FAMILIES)})"
        )


def frame_component_labels(frame: str) -> tuple[str, str, str]:
    """The component labels shown in ``frame``.

    Raises
    ------
    ValueError
        For an unknown frame.
    """
    _check(frame)
    return _LABELS[frame]


def frame_default_units(frame: str) -> tuple[str, str, str]:
    """The default display units of ``frame``: the live ``units.length``
    for length components, radians (``rtp``) or degrees (``latlon``) for
    the angle components -- the angle setting is deliberately not
    consulted.

    Raises
    ------
    ValueError
        For an unknown frame.
    """
    _check(frame)
    length = preferred_unit("R_sun")
    if frame == "rtp":
        return (length, "rad", "rad")
    if frame == "xyz":
        return (length, length, length)
    return (length, "deg", "deg")


def frame_unit_family(frame: str, index: int) -> tuple[str, ...]:
    """The units offered for component ``index`` in ``frame``:
    :data:`~_pva.base.units.LENGTH_UNITS` or
    :data:`~_pva.base.units.ANGLE_UNITS`.

    Raises
    ------
    ValueError
        For an unknown frame.
    """
    _check(frame)
    return LENGTH_UNITS if FRAME_FAMILIES[frame][index] == "length" else ANGLE_UNITS


def effective_display_units(
    frame: str, overrides: Sequence[str | None] | None
) -> tuple[str, str, str]:
    """The shown unit per component: the override where one is set, the
    frame default otherwise."""
    defaults = frame_default_units(frame)
    if overrides is None:
        return defaults
    return tuple(  # type: ignore[return-value]
        default if override is None else override
        for default, override in zip(defaults, overrides)
    )


def to_frame(
    rtp: Sequence[float | None] | None,
    frame: str,
    units: Sequence[str],
) -> tuple[float | None, ...] | None:
    """The stored native ``(r, θ, φ)`` triple as shown in ``frame`` and
    ``units`` (one unit per shown component)."""
    _check(frame)
    if rtp is None:
        return None
    r, t, p = rtp
    if frame == "rtp":
        return tuple(
            convert(value, native, unit)
            for value, native, unit in zip((r, t, p), NATIVE_UNITS, units)
        )
    if frame == "latlon":
        lat = None if t is None else np.pi / 2.0 - t
        return (
            convert(r, NATIVE_UNITS[0], units[0]),
            convert(lat, "rad", units[1]),
            convert(p, "rad", units[2]),
        )
    if r is None or t is None or p is None:
        return (None, None, None)
    xyz = rtp_to_xyz(np.array([[r], [t], [p]], dtype=float))[:, 0]
    return tuple(
        convert(float(v), "R_sun", unit) for v, unit in zip(xyz, units)
    )


def from_frame(
    values: Sequence[float | None] | None,
    frame: str,
    units: Sequence[str],
) -> tuple[float | None, ...] | None:
    """The inverse of :func:`to_frame`: a shown triple back to the
    stored native ``(r, θ, φ)``."""
    _check(frame)
    if values is None:
        return None
    a, b, c = values
    if frame == "rtp":
        return tuple(
            convert(value, unit, native)
            for value, unit, native in zip((a, b, c), units, NATIVE_UNITS)
        )
    if frame == "latlon":
        lat = convert(b, units[1], "rad")
        return (
            convert(a, units[0], NATIVE_UNITS[0]),
            None if lat is None else np.pi / 2.0 - lat,
            convert(c, units[2], "rad"),
        )
    if a is None or b is None or c is None:
        return (None, None, None)
    xyz = np.array(
        [[convert(v, unit, "R_sun")] for v, unit in zip((a, b, c), units)],
        dtype=float,
    )
    return tuple(float(v) for v in xyz_to_rtp(xyz)[:, 0])
