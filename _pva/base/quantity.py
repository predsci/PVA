"""Small helpers over `astropy.units.Quantity`.

Nothing app-specific lives here: these are the boundary utilities the
payload types and (later) the function-registry unit policies build on.
Values are Quantities throughout base; conversion happens only at
declared boundaries (SCHEMA, "Units end-to-end").

No implicit downcasts (SCHEMA, "Numeric conventions"): coercion always
preserves the source dtype (astropy's ``dtype=None`` semantics), so
integer, float32, and boolean arrays survive wrapping untouched.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import psi_io.units as _psi_units
from astropy import units as u

from .errors import ValidationError

__all__ = ["UnitLike", "MAS_TIME", "as_quantity", "to_unit", "is_dimensionless"]

#: Anything acceptable as a unit specification.
UnitLike = u.UnitBase | str


#: The MAS/POT3D code-time unit (``u.Unit("FNORMT")`` once enabled,
#: :func:`enable_mas_time_unit`) -- psi_io publishes the code-time
#: normalization as a bare Quantity (``psi_io.units.FNORMT``, ~1445.87
#: s) rather than an astropy unit, so this ``def_unit`` call is what
#: makes ``u.Unit("FNORMT")`` parse at all.
MAS_TIME: u.UnitBase = u.def_unit(["FNORMT", "mas_time"], _psi_units.FNORMT)


def enable_mas_time_unit() -> None:
    """Enable :data:`MAS_TIME` (``"FNORMT"``) as a globally-parseable
    astropy unit string.

    Mirrors ``vendor/cohoweb.py``'s ``enable_coho_units`` idempotency
    shape (a function attribute guard, safe to call repeatedly).
    Called once, at import, below.
    """
    if enable_mas_time_unit.done:
        return
    u.add_enabled_units([MAS_TIME])
    enable_mas_time_unit.done = True


enable_mas_time_unit.done = False
enable_mas_time_unit()


def _resolve_unit(unit: UnitLike) -> u.UnitBase:
    """Resolve a unit specification to a `~astropy.units.UnitBase`.

    Raises
    ------
    ValidationError
        If ``unit`` is not a recognizable unit.
    """
    try:
        return u.Unit(unit)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"invalid unit {unit!r}: {exc}") from exc


def as_quantity(value: Any, unit: UnitLike | None = None) -> u.Quantity:
    """Coerce ``value`` to a `~astropy.units.Quantity`, preserving dtype.

    Parameters
    ----------
    value : Quantity or array-like or scalar
        The value to coerce. An existing Quantity is returned as-is
        (converted when ``unit`` is given); anything else is wrapped
        without copying where possible and **without any dtype change**
        (integers stay integers, booleans stay booleans).
    unit : unit-like, optional
        The unit to attach (plain values) or convert to (Quantities).
        Plain values default to dimensionless.

    Returns
    -------
    Quantity
        ``value`` as a Quantity.

    Raises
    ------
    ValidationError
        If ``value`` cannot be represented as a Quantity, ``unit`` is
        not a valid unit, or a requested conversion is incompatible.
    """
    if isinstance(value, u.Quantity):
        return value if unit is None else to_unit(value, unit)
    target = u.dimensionless_unscaled if unit is None else _resolve_unit(unit)
    try:
        return u.Quantity(np.asarray(value), target, dtype=None, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"cannot build a Quantity from {type(value).__name__}: {exc}"
        ) from exc


def to_unit(q: u.Quantity, unit: UnitLike) -> u.Quantity:
    """Convert a Quantity to ``unit``.

    Parameters
    ----------
    q : Quantity
        The quantity to convert (plain values are first coerced
        dimensionless via `as_quantity`).
    unit : unit-like
        The target unit.

    Returns
    -------
    Quantity
        ``q`` expressed in ``unit``.

    Raises
    ------
    ValidationError
        If the units are incompatible or ``unit`` is invalid.
    """
    q = as_quantity(q)
    target = _resolve_unit(unit)
    try:
        return q.to(target)
    except u.UnitConversionError as exc:
        raise ValidationError(
            f"incompatible units: cannot convert {q.unit!r} to {target!r}"
        ) from exc


def is_dimensionless(q: u.Quantity) -> bool:
    """Return True iff ``q`` carries a dimensionless(-equivalent) unit.

    Angles count as dimensioned (astropy's default equivalencies), so
    ``rad`` is *not* dimensionless here; scaled dimensionless units
    (e.g. percent) are.
    """
    return as_quantity(q).unit.is_equivalent(u.dimensionless_unscaled)
