"""Drive-port value conversion (SCHEMA § parameter ports).

A numeric parameter's auto-generated drive port (``Node._param_ports``,
``base/nodes/abc.py``) carries a plain `~_pva.base.primitives.Number` or
`~_pva.base.primitives.Array` payload -- the same primitives any other
``primitive`` port sees.  :func:`wired_value_for` is the one place that
converts such a payload into the plain value a
:class:`~_pva.base.params.Parameter` stores when wired
(:meth:`~_pva.base.params.Parameter.set_wired`): unit handling, integer
rounding, and array-shape checks, one branch per accepted
:class:`~_pva.base.params.ParamKind`.

Qt-free and worker-thread safe: no side effects, no notification --
:meth:`Node.apply_param_ports() <_pva.base.nodes.abc.Node.apply_param_ports>`
calls this once per drive port, per evaluation.
"""

from __future__ import annotations

from typing import Any

import astropy.units as u

from .errors import ValidationError
from .params import ParamKind, Parameter
from .primitives import Array, Number, TimeStamp
from .quantity import is_dimensionless, to_unit

__all__ = ["wired_value_for"]


def wired_value_for(param: Parameter, payload: Any) -> Any:
    """Convert a drive port's upstream payload to ``param``'s wired value.

    Parameters
    ----------
    param : Parameter
        The driven parameter; its ``kind`` selects the conversion rule
        and its ``unit`` (when set) the target unit for INT/FLOAT/RANGE/
        INTRANGE.
    payload : object
        The payload delivered on the drive port -- a `Number` for
        INT/FLOAT, an `Array` for RANGE/INTRANGE/VECTOR.

    Returns
    -------
    object
        The plain, kind-shaped value, already validated via
        ``param._validate`` (bounds included) -- ready for
        :meth:`Parameter.set_wired`.

    Raises
    ------
    ValidationError
        If ``payload`` is the wrong payload type or shape, its unit is
        missing/incompatible, an INT/INTRANGE value is not integral, or
        the converted value fails ``param``'s own bounds check.  Every
        message names the parameter and the expected kind.
    """
    kind = param.kind
    if kind in (ParamKind.INT, ParamKind.FLOAT):
        value = _numeric_from_number(param, payload)
        if kind is ParamKind.INT:
            value = _to_integral(param, value)
        return param._validate(value)
    if kind in (ParamKind.RANGE, ParamKind.INTRANGE):
        lo, hi = _pair_from_array(param, payload)
        if kind is ParamKind.INTRANGE:
            lo = _to_integral(param, lo)
            hi = _to_integral(param, hi)
        return param._validate((lo, hi))
    if kind in (ParamKind.VECTOR, ParamKind.INTVECTOR):
        comps = _vector_from_array(param, payload)
        if kind is ParamKind.INTVECTOR:
            comps = tuple(_to_integral(param, c) for c in comps)
        return param._validate(comps)
    if kind is ParamKind.DATETIME:
        return param._validate(_iso_from_timestamp(param, payload))
    raise ValidationError(
        f"parameter {param.name!r}: {kind.name} has no drive-port conversion"
    )


def _iso_from_timestamp(param: Parameter, payload: Any) -> str:
    """DATETIME: unwrap a `TimeStamp`'s ISO string."""
    if not isinstance(payload, TimeStamp):
        raise ValidationError(
            f"parameter {param.name!r}: drive port for DATETIME expects "
            f"primitive(time), got {type(payload).__name__}"
        )
    return payload.iso


def _numeric_from_number(param: Parameter, payload: Any) -> float:
    """INT/FLOAT: unwrap a `Number`, applying ``param.unit``'s rule."""
    if not isinstance(payload, Number):
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} "
            f"expects primitive(number), got {type(payload).__name__}"
        )
    return float(_convert_scalar(param, payload.quantity).value)


def _pair_from_array(param: Parameter, payload: Any) -> tuple[float, float]:
    """RANGE/INTRANGE: unwrap a two-element `Array` (any shape, e.g.
    ``(2, 1)``), applying ``param.unit``'s rule element-wise."""
    if not isinstance(payload, Array):
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} "
            f"expects primitive(array), got {type(payload).__name__}"
        )
    if payload.quantity.size != 2:
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} "
            f"expects an array of shape (2,), got {payload.shape!r}"
        )
    converted = _convert_scalar(param, payload.quantity)
    lo, hi = (float(v) for v in converted.value.reshape(-1))
    return lo, hi


def _vector_from_array(param: Parameter, payload: Any) -> tuple[float, ...]:
    """VECTOR/INTVECTOR: unwrap an `Array` of ``length`` elements (any shape, e.g.
    ``(3, 1)``), dimensionless only (VECTOR carries no unit of its
    own)."""
    if not isinstance(payload, Array):
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} expects "
            f"primitive(array), got {type(payload).__name__}"
        )
    length = param.length
    if payload.quantity.size != length:
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} expects an "
            f"array of shape ({length},), got {payload.shape!r}"
        )
    q = payload.quantity
    if not is_dimensionless(q):
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} requires a "
            f"dimensionless array, got unit {q.unit!r}"
        )
    return tuple(float(v) for v in q.value.reshape(-1))


def _to_integral(param: Parameter, value: float) -> int:
    """INT/INTRANGE/INTVECTOR: require a whole-number float, else raise."""
    if value != int(value):
        raise ValidationError(
            f"parameter {param.name!r}: drive port for {param.kind.name} "
            f"requires an integral value, got {value!r}"
        )
    return int(value)


def _convert_scalar(param: Parameter, q: u.Quantity) -> u.Quantity:
    """Shared INT/FLOAT/RANGE/INTRANGE unit rule: ``param.unit`` set ->
    convert (a dimensionless payload instead *adopts* the unit --
    ``to_unit`` cannot convert a dimensionless value into a dimensioned
    one, so its bare number is reattached to ``param.unit`` verbatim);
    ``param.unit`` unset -> require a dimensionless payload."""
    if param.unit is not None:
        if is_dimensionless(q):
            return u.Quantity(q.value, param.unit)
        return to_unit(q, param.unit)
    if not is_dimensionless(q):
        raise ValidationError(
            f"parameter {param.name!r}: drive port has no unit but the "
            f"payload carries unit {q.unit!r}"
        )
    return q
