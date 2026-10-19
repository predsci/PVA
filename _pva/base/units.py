"""Display-unit policy: convert fixed-unit numeric fields to and from
the user's preferred angle/length unit at the editor boundary.

``units.angle`` (``deg`` / ``rad``) and ``units.length`` (``R_sun`` /
``AU`` / ``km``, :mod:`~_pva.base.settings`) are **display** policy
only: stored parameter values, sessions, ports, picks, and node
evaluation always stay in a parameter's own native unit -- only a
numeric editor's shown value, bounds, and unit label follow the
setting, converting back to the stored unit at commit
(:func:`to_display` / :func:`from_display`, used by ``views/
editors.py``'s ``display_row`` and ``views/camera_tab.py``'s fill/read
boundaries).  A parameter that carries its own unit switch
(``unit_choices``) is untouched by this module except at creation,
where :func:`seed_units` starts it on the preferred unit among its own
choices, converting a non-blank current value into that unit so its
physical meaning is unchanged (a no-op when the preferred unit is not
one of them, or is already current) -- a session or template load
never calls it, since those carry their own units.

Every conversion goes through :mod:`astropy.units`, routed through
:func:`display_factor`'s own cache so a given stored-unit/preferred-
unit pair is only ever resolved once.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import astropy.units as u

from .params import ParameterSet, ParamKind
from .settings import get_settings

__all__ = [
    "ANGLE_UNITS",
    "LENGTH_UNITS",
    "is_angle_unit",
    "is_length_unit",
    "preferred_unit",
    "display_factor",
    "convert",
    "to_display",
    "from_display",
    "to_display_seq",
    "from_display_seq",
    "seed_units",
]

#: The Settings window's "Angle unit" choices (``units.angle``) -- the
#: exact spellings used across the node registry's ``unit`` /
#: ``unit_choices`` / ``component_units``.
ANGLE_UNITS: tuple[str, ...] = ("deg", "rad")

#: The Settings window's "Length unit" choices (``units.length``) --
#: same spelling rule as :data:`ANGLE_UNITS`.
LENGTH_UNITS: tuple[str, ...] = ("R_sun", "AU", "km")


def is_angle_unit(unit: str | None) -> bool:
    """True for one of :data:`ANGLE_UNITS`'s exact spellings."""
    return unit in ANGLE_UNITS


def is_length_unit(unit: str | None) -> bool:
    """True for one of :data:`LENGTH_UNITS`'s exact spellings."""
    return unit in LENGTH_UNITS


def preferred_unit(stored: str | None) -> str | None:
    """The preferred *display* unit for a value stored in ``stored``:
    the live ``units.angle`` setting for an angle unit, ``units.length``
    for a length unit, otherwise ``stored`` unchanged (a time unit,
    something dimensionless, or ``None``)."""
    if is_angle_unit(stored):
        return get_settings().get("units.angle")
    if is_length_unit(stored):
        return get_settings().get("units.length")
    return stored


@cache
def _factor(from_unit: str, to_unit: str) -> float:
    return float(u.Unit(from_unit).to(u.Unit(to_unit)))


def convert(
    value: float | None, from_unit: str | None, to_unit: str | None
) -> float | None:
    """Convert ``value`` from ``from_unit`` to ``to_unit`` (astropy);
    ``None``, matching units, or either unit being ``None`` pass
    through unchanged, without touching astropy at all.

    The general two-explicit-unit primitive :func:`to_display` /
    :func:`from_display` build on -- ``views/camera_tab.py``'s
    ``refresh_units`` needs this more general form directly, since a
    live settings edit must convert a field against the unit it is
    *currently showing*, not necessarily the (already-changed) live
    preferred unit."""
    if value is None or from_unit == to_unit or from_unit is None or to_unit is None:
        return value
    return float(value) * _factor(from_unit, to_unit)


def display_factor(stored: str) -> float:
    """The multiplier from ``stored`` to its own :func:`preferred_unit`
    -- 1.0 when they coincide (never touches astropy for that case)."""
    preferred = preferred_unit(stored)
    if preferred == stored:
        return 1.0
    return _factor(stored, preferred)


def to_display(value: float | None, stored: str | None) -> float | None:
    """``value`` (in ``stored``'s unit) as shown to the user (the live
    preferred unit); ``None`` (or a ``stored`` of ``None``) passes
    through unchanged."""
    if stored is None:
        return value
    return convert(value, stored, preferred_unit(stored))


def from_display(value: float | None, stored: str | None) -> float | None:
    """The inverse of :func:`to_display`: a committed display value
    back to ``stored``'s unit."""
    if stored is None:
        return value
    return convert(value, preferred_unit(stored), stored)


def to_display_seq(
    values: Sequence[float | None] | None,
    stored_units: Sequence[str | None],
) -> tuple[float | None, ...] | None:
    """:func:`to_display` over a RANGE endpoint pair or a VECTOR's
    per-component values, one ``stored_units`` entry per ``values``
    entry (a ``None`` entry passes its component through unchanged);
    ``values`` of ``None`` passes through whole."""
    if values is None:
        return None
    return tuple(to_display(v, s) for v, s in zip(values, stored_units, strict=True))


def from_display_seq(
    values: Sequence[float | None] | None,
    stored_units: Sequence[str | None],
) -> tuple[float | None, ...] | None:
    """The inverse of :func:`to_display_seq`."""
    if values is None:
        return None
    return tuple(from_display(v, s) for v, s in zip(values, stored_units, strict=True))


def seed_units(params: ParameterSet) -> None:
    """Start every ``unit_choices`` parameter of ``params`` on the
    preferred unit among its own choices (a freshly added node's Read/
    Slice windows, point-cloud widths, and the like default to the
    setting instead of the registry's own first choice) -- a non-blank
    value is converted into the new unit along with the switch, so the
    physical default is unchanged (Spherical Wedge's ``dt``/``dp`` seed
    at 5 degrees however the preferred unit reads, e.g. ``~0.08727``
    under ``units.angle="rad"``, never silently relabeled); a blank
    value stays blank, and a RANGE's endpoints both convert.

    A no-op for a parameter whose choices are not an angle/length unit
    CHOICE at all, whose preferred unit is not among its choices, or
    whose current unit already matches."""
    for param in params:
        choices = param.unit_choices
        if choices is None:
            continue
        stored = choices[0]
        if not (is_angle_unit(stored) or is_length_unit(stored)):
            continue
        preferred = preferred_unit(stored)
        if preferred not in choices or preferred == param.unit:
            continue
        old_unit = param.unit
        value = param.value
        param.set_unit(preferred)
        if value is None:
            continue
        if param.kind in (ParamKind.RANGE, ParamKind.INTRANGE):
            param.set(tuple(convert(v, old_unit, preferred) for v in value))
        else:
            param.set(convert(value, old_unit, preferred))
