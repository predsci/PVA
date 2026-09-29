"""FUNC_REGISTRY population + the Function nodes' shared vocabulary.

This module is the floor of ``base/nodes/functions/``:

1. It populates :data:`~_pva.base.registries.FUNC_REGISTRY` with every
   SCHEMA function — Unary Functions, Binary Functions, Reducers, the
   Conditionals comparisons / predicates, Calculus, and Augmenters — each
   :class:`~_pva.base.registries.FuncSpec` carrying the numpy callable,
   arity, unit policy, and (for reducers) the nan-safe sibling.  Every
   registered ``func`` is a genuinely working callable: the few
   entries with no numpy equivalent, or whose real implementation needs
   more context than a single positional array (``convert``,
   ``pair_average``, ``smooth``), are backed by the small "app-defined
   callables" below — the *same* functions their owning node calls, not
   placeholders kept only to satisfy ``FuncSpec``'s ``func must be
   callable`` check.
2. It exports the **category tuples** (`UNARY_FUNCTIONS`,
   `BINARY_FUNCTIONS`, ...) that drive each family's per-function node
   registration and back the Nodes menu (SCHEMA § Naming: the Nodes-menu
   entry *is* the specific function -- one registered type per entry,
   named by :func:`~_pva.base.nodes.functions._scaffold.type_name_for`).
3. It exports the **behavior sets** the node evaluators dispatch on
   (angle-in, raw-dimensionless, derived-unit, convert-operand, ...).

The shared node scaffolding (the ``guard`` error boundary, the payload
helper, component-default resolution, and the naming/factory) lives in
``_scaffold.py``; every category module imports it from there
directly -- this module carries no re-export of it.

Everything here is Qt-free and headless.
"""

from __future__ import annotations

import warnings
from fractions import Fraction
from typing import Any

import numpy as np
from astropy import units as u

from ...quantity import to_unit
from ...registries import (
    FUNC_REGISTRY,
    FuncSpec,
    angle_to_dimensionless,
    derive_divide,
    derive_multiply,
    derive_power,
    derive_sqrt,
    dimensionless,
    preserve,
    reciprocal,
)
from ...settings import get_settings
from ...dataset import POINT_COMPONENTS, SCALE_COMPONENTS, VECTOR_COMPONENTS

__all__ = [
    "UNARY_FUNCTIONS",
    "BINARY_FUNCTIONS",
    "PARAM_BEARING_BINARY_FUNCTIONS",
    "REDUCERS",
    "COMPARISONS",
    "PREDICATES",
    "CONDITIONS",
    "CALCULUS",
    "AUGMENTERS",
    "COMPONENT_CHOICES",
    "ARRAY_AXIS_CHOICES",
    "ANGLE_IN_FUNCS",
    "RADIAN_OUT_FUNCS",
    "RAW_DIMENSIONLESS_FUNCS",
    "DERIVED_UNIT_FUNCS",
    "PARAM_BEARING_UNARY_FUNCTIONS",
    "OPTIONAL_PARAM_UNARY_FUNCTIONS",
    "UNIT_CHANGING_UNARY_FUNCS",
    "CONVERT_OPERAND_FUNCS",
    "DERIVE_UNIT_BINARY_FUNCTIONS",
    "RAW_BINARY_FUNCTIONS",
    "BINARY_OUT_OVERRIDES",
    "to_radian",
    "to_degree",
    "derive_cbrt",
    "derive_square",
    "derive_root",
    "pair_average",
    "rolling_nanmean",
    "convert_to_unit",
    "live_rtol",
]

_D = u.dimensionless_unscaled


# ---------------------------------------------------------------------------
# Additional unit policies (beyond base/registries)
# ---------------------------------------------------------------------------


def to_radian(units: tuple[Any, ...]) -> u.UnitBase:
    """Angle-producing ops (arcsin, arctan2, deg2rad): rad out.

    Not consulted for ``unwrap`` -- its unit is data-dependent
    (``q.unit`` for an angular input, else rad) and is computed by
    :meth:`~_pva.base.nodes.functions.unary_functions.UnaryFunctionNode._apply_unit_change`
    directly; the ``unwrap`` registration below still needs *some*
    callable here (manifest completeness), so it points at this one as
    the closest static approximation.
    """
    return u.rad


def to_degree(units: tuple[Any, ...]) -> u.UnitBase:
    """rad2deg: degrees out."""
    return u.deg


def derive_cbrt(units: tuple[Any, ...]) -> u.UnitBase:
    """cbrt: the input unit to the one-third power (m3 -> m)."""
    return u.Unit(units[0]) ** Fraction(1, 3)


def derive_square(units: tuple[Any, ...]) -> u.UnitBase:
    """square (and var): the input unit squared (m -> m2)."""
    return derive_power((units[0], 2))


def derive_root(units: tuple[Any, int]) -> u.UnitBase:
    """root: ``units`` is ``(unit, degree)`` -- the input unit to the
    ``1 / degree`` power (m4 -> m ** Fraction(1, 4)), mirroring
    :func:`derive_cbrt`."""
    unit, degree = units
    return u.Unit(unit) ** Fraction(1, degree)


# ---------------------------------------------------------------------------
# App-defined callables
#
# Entries with no numpy equivalent, or whose real behavior needs more
# than one positional array (``smooth``'s window, ``convert``'s target
# unit).  Each one is the actual implementation its node calls -- not a
# decorative placeholder -- so it lives here, at the dependency
# floor of ``base/nodes/functions/``, and the owning category module
# (``unary_functions.py``'s ConvertNode, ``calculus.py``'s
# PairAverageNode / SmoothNode) imports it back rather than the reverse,
# which would cycle (those modules import this one for the category
# tuples and behavior sets).
# ---------------------------------------------------------------------------


def convert_to_unit(q: u.Quantity, unit: Any) -> u.Quantity:
    """convert: ``Quantity.to`` via the shared unit-coercion helper --
    ConvertNode's real implementation, not a registry placeholder."""
    return to_unit(q, unit)


def _normalize(x: np.ndarray) -> np.ndarray:
    """App-defined normalize: (x - nanmin) / (nanmax - nanmin).

    A constant (zero-range) input normalizes to all zeros; NaNs pass
    through as NaN (the sole missing marker).
    """
    lo = np.nanmin(x)
    rng = np.nanmax(x) - lo
    if rng == 0:
        out = np.zeros_like(np.asarray(x, dtype=np.result_type(x, 1.0)))
        out[np.isnan(np.asarray(x, dtype=float))] = np.nan
        return out
    return (x - lo) / rng


def _nanptp(
    x: np.ndarray, axis: int | None = None, keepdims: bool = False
) -> np.ndarray:
    """NaN-safe peak-to-peak: nanmax - nanmin."""
    return np.nanmax(x, axis=axis, keepdims=keepdims) - np.nanmin(
        x, axis=axis, keepdims=keepdims
    )


def pair_average(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Average adjacent elements along ``axis`` (length shrinks by one)
    -- PairAverageNode's real implementation, not a registry placeholder."""
    lead = np.take(x, range(0, x.shape[axis] - 1), axis=axis)
    lag = np.take(x, range(1, x.shape[axis]), axis=axis)
    return 0.5 * (lead + lag)


def _root(v: np.ndarray, degree: int) -> np.ndarray:
    """RootNode's real implementation, not a registry placeholder: the
    real ``degree``-th root -- an odd degree keeps the sign (a real
    root of a negative value, like ``cbrt``), an even degree matches
    plain ``**`` (a negative input yields NaN)."""
    if degree % 2 == 1:
        return np.sign(v) * np.abs(v) ** (1.0 / degree)
    return v ** (1.0 / degree)


def rolling_nanmean(v: np.ndarray, axis: int, window: int) -> np.ndarray:
    """NaN-aware centered rolling mean along ``axis`` (same length out)
    -- SmoothNode's real implementation, not a registry placeholder.

    Edges use the partial window (the pad is NaN and ignored by
    ``nanmean``); an all-NaN window yields NaN.
    """
    x = np.moveaxis(np.asarray(v, dtype=float), axis, -1)
    left = (window - 1) // 2
    right = window - 1 - left
    pad = [(0, 0)] * (x.ndim - 1) + [(left, right)]
    xp = np.pad(x, pad, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(xp, window, axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(win, axis=-1)
    return np.moveaxis(out, -1, axis)


# ---------------------------------------------------------------------------
# Category tuples (Nodes-menu seeds)
# ---------------------------------------------------------------------------

UNARY_FUNCTIONS: tuple[str, ...] = (
    # trig
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "deg2rad",
    "rad2deg",
    "unwrap",
    # hyperbolic
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
    # exp / log
    "exp",
    "expm1",
    "exp2",
    "log",
    "log10",
    "log2",
    "log1p",
    # powers
    "sqrt",
    "cbrt",
    "square",
    "reciprocal",
    "root",
    # rounding
    "round",
    "rint",
    "floor",
    "ceil",
    "trunc",
    # misc
    "absolute",
    "negative",
    "sign",
    "clip",
    "nan_to_num",
    "heaviside",
    "sinc",
    "normalize",
    "scale",
    "offset",
    # unit
    "convert",
)

BINARY_FUNCTIONS: tuple[str, ...] = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "floor_divide",
    "mod",
    "power",
    "maximum",
    "minimum",
    "fmax",
    "fmin",
    "arctan2",
    "hypot",
    "logaddexp",
    "copysign",
)

REDUCERS: tuple[str, ...] = (
    "sum",
    "prod",
    "mean",
    "std",
    "var",
    "median",
    "percentile",
    "min",
    "max",
    "ptp",
)

COMPARISONS: tuple[str, ...] = (
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "equal",
    "not_equal",
    "isclose",
)

PREDICATES: tuple[str, ...] = ("isnan", "isfinite", "isinf")

#: Every condition a Conditionals node may test: the comparisons (with
#: a threshold or an operand) plus the unary predicates.
CONDITIONS: tuple[str, ...] = COMPARISONS + PREDICATES

CALCULUS: tuple[str, ...] = (
    "gradient",
    "diff",
    "cumsum",
    "cumprod",
    "trapezoid",
    "pair_average",
    "smooth",
)

AUGMENTERS: tuple[str, ...] = (
    "concatenate",
    "stack",
    "tile",
    "repeat",
    "reshape",
    "ravel",
    "transpose",
    "moveaxis",
    "flip",
    "roll",
    "pad",
)


# ---------------------------------------------------------------------------
# Behavior sets (evaluator dispatch)
# ---------------------------------------------------------------------------

#: Unary Functions taking an angle input (converted to rad; a dimensionless
#: input is treated as radians): dimensionless out.
ANGLE_IN_FUNCS: frozenset[str] = frozenset({"sin", "cos", "tan"})

#: Unary Functions whose raw-value result is an angle in radians; the
#: input is required to be dimensionless.
RADIAN_OUT_FUNCS: frozenset[str] = frozenset({"arcsin", "arccos", "arctan"})

#: Unary Functions applied to the raw values in the current unit, yielding a
#: dimensionless result (compose Convert first for a unit reference).
RAW_DIMENSIONLESS_FUNCS: frozenset[str] = frozenset(
    {
        "sinh",
        "cosh",
        "tanh",
        "arcsinh",
        "arccosh",
        "arctanh",
        "exp",
        "expm1",
        "exp2",
        "log",
        "log10",
        "log2",
        "log1p",
        "sinc",
        "sign",
        "normalize",
    }
)

#: Unary Functions whose output unit derives from the input unit.
DERIVED_UNIT_FUNCS: frozenset[str] = frozenset({"sqrt", "cbrt", "square", "reciprocal"})

#: Unary Functions with bespoke parameters (hand-written subclasses that
#: override :meth:`UnaryFunctionNode._apply_quantity` and read their own
#: params), always required: the SCHEMA lists as needing more than
#: ``target``.  Also what Apply excludes from its ``function`` CHOICE --
#: along with :data:`UNIT_CHANGING_UNARY_FUNCS`.  See
#: :data:`OPTIONAL_PARAM_UNARY_FUNCTIONS` for the two hand-written
#: functions whose one bespoke param is optional instead.
PARAM_BEARING_UNARY_FUNCTIONS: frozenset[str] = frozenset(
    {"convert", "clip", "nan_to_num", "round", "heaviside", "root", "scale", "offset"}
)

#: Unary Functions with one bespoke *optional* parameter: hand-written
#: subclasses whose param, left blank, runs the plain numpy function
#: unchanged -- unlike :data:`PARAM_BEARING_UNARY_FUNCTIONS`, these stay
#: in Apply's ``function`` choices (Apply always runs the plain
#: function, never reading the param).
OPTIONAL_PARAM_UNARY_FUNCTIONS: frozenset[str] = frozenset({"log", "exp"})

#: Unary Functions with no extra parameters but bespoke *unit* handling
#: (they change the unit outright, unlike every other param-free entry):
#: factory-built, dispatched through a small table on the base rather
#: than a bespoke subclass.  Excluded from Apply's choices --
#: unlike the param-bearing set, these need no params, but "raw values,
#: unit unchanged" (Apply's rule) does not describe them either.
UNIT_CHANGING_UNARY_FUNCS: frozenset[str] = frozenset({"deg2rad", "rad2deg", "unwrap"})

#: Binary Functions that convert the operand to the target's unit before
#: combining (the target is the unit reference).
CONVERT_OPERAND_FUNCS: frozenset[str] = frozenset(
    {
        "add",
        "subtract",
        "maximum",
        "minimum",
        "fmax",
        "fmin",
        "mod",
        "floor_divide",
        "hypot",
        "arctan2",
    }
)

#: Binary Functions whose output unit derives from both input units, in (a, b)
#: order (no operand conversion).
DERIVE_UNIT_BINARY_FUNCTIONS: frozenset[str] = frozenset({"multiply", "divide"})

#: Binary Functions applied to both operands' raw values, dimensionless out.
RAW_BINARY_FUNCTIONS: frozenset[str] = frozenset({"logaddexp"})

#: Binary Functions with a bespoke fixed-operand parameter (hand-written
#: subclasses of :class:`~_pva.base.nodes.functions.binary_functions.
#: _OptionalOperandBinary`): port ``b`` is optional, and this fallback
#: value is used -- in the target's own unit -- when it is unconnected.
PARAM_BEARING_BINARY_FUNCTIONS: frozenset[str] = frozenset(
    {"power", "mod", "floor_divide"}
)

#: Convert-operand binary functions whose *output* unit is not the target's.
BINARY_OUT_OVERRIDES: dict[str, u.UnitBase] = {
    "arctan2": u.rad,
    "floor_divide": _D,
}


# ---------------------------------------------------------------------------
# FUNC_REGISTRY population
# ---------------------------------------------------------------------------


def _reg(
    name: str,
    func: Any,
    arity: int,
    policy: Any,
    nan_variant: Any = None,
) -> None:
    FUNC_REGISTRY.register(name, FuncSpec(name, func, arity, policy, nan_variant))


def _populate() -> None:
    # -- Unary Functions -------------------------------------------------
    for name in ("sin", "cos", "tan"):
        _reg(name, getattr(np, name), 1, angle_to_dimensionless)
    _reg("arcsin", np.arcsin, 1, to_radian)  # domain: |x| <= 1
    _reg("arccos", np.arccos, 1, to_radian)  # domain: |x| <= 1
    _reg("arctan", np.arctan, 1, to_radian)
    _reg("deg2rad", np.deg2rad, 1, to_radian)
    _reg("rad2deg", np.rad2deg, 1, to_degree)
    # unit owned by _apply_unit_change, not this policy: unwrap
    # returns q.unit for an angular input, rad otherwise.
    _reg("unwrap", np.unwrap, 1, to_radian)
    for name in ("sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh"):
        _reg(name, getattr(np, name), 1, dimensionless)
    for name in ("exp", "expm1", "exp2", "log", "log10", "log2", "log1p"):
        _reg(name, getattr(np, name), 1, dimensionless)
    _reg("sqrt", np.sqrt, 1, derive_sqrt)  # domain: x >= 0
    _reg("cbrt", np.cbrt, 1, derive_cbrt)
    _reg("square", np.square, 1, derive_square)
    _reg(
        "reciprocal",
        lambda x: np.true_divide(1, x),
        1,
        reciprocal,
    )  # domain: x != 0
    _reg("root", _root, 1, derive_root)  # RootNode calls this
    for name in ("rint", "floor", "ceil", "trunc", "absolute", "negative"):
        _reg(name, getattr(np, name), 1, preserve)
    _reg("round", np.round, 1, preserve)
    _reg("sign", np.sign, 1, dimensionless)
    _reg("clip", np.clip, 1, preserve)
    _reg("nan_to_num", np.nan_to_num, 1, preserve)
    _reg("heaviside", np.heaviside, 1, dimensionless)
    _reg("sinc", np.sinc, 1, dimensionless)
    _reg("normalize", _normalize, 1, dimensionless)
    _reg("scale", np.multiply, 1, preserve)  # ScaleNode calls this
    _reg("offset", np.add, 1, preserve)  # OffsetNode calls this
    _reg("convert", convert_to_unit, 1, preserve)  # ConvertNode calls this

    # -- Binary Functions ------------------------------------------------
    _reg("add", np.add, 2, preserve)
    _reg("subtract", np.subtract, 2, preserve)
    _reg("multiply", np.multiply, 2, derive_multiply)
    _reg("divide", np.divide, 2, derive_divide)
    _reg("floor_divide", np.floor_divide, 2, dimensionless)
    _reg("mod", np.mod, 2, preserve)
    _reg("power", np.power, 2, derive_power)
    for name in ("maximum", "minimum", "fmax", "fmin"):
        _reg(name, getattr(np, name), 2, preserve)
    _reg("arctan2", np.arctan2, 2, to_radian)
    _reg("hypot", np.hypot, 2, preserve)
    _reg("logaddexp", np.logaddexp, 2, dimensionless)
    _reg("copysign", np.copysign, 2, preserve)

    # -- Reducers --------------------------------------------------------
    _reg("sum", np.sum, 1, preserve, nan_variant=np.nansum)
    _reg(
        "prod",
        np.prod,
        1,
        dimensionless,
        nan_variant=np.nanprod,
    )  # domain: dimensionless values (ReducerNode checks this)
    _reg("mean", np.mean, 1, preserve, nan_variant=np.nanmean)
    _reg("std", np.std, 1, preserve, nan_variant=np.nanstd)
    _reg("var", np.var, 1, derive_square, nan_variant=np.nanvar)
    _reg("median", np.median, 1, preserve, nan_variant=np.nanmedian)
    _reg("percentile", np.percentile, 1, preserve, nan_variant=np.nanpercentile)
    _reg("min", np.min, 1, preserve, nan_variant=np.nanmin)
    _reg("max", np.max, 1, preserve, nan_variant=np.nanmax)
    _reg("ptp", np.ptp, 1, preserve, nan_variant=_nanptp)

    # -- Conditionals ------------------------------------------------------
    for name in (
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "equal",
        "not_equal",
    ):
        _reg(name, getattr(np, name), 2, dimensionless)
    _reg("isclose", np.isclose, 2, dimensionless)
    for name in PREDICATES:
        _reg(name, getattr(np, name), 1, dimensionless)

    # -- Calculus --------------------------------------------------------
    _reg("gradient", np.gradient, 1, derive_divide)
    _reg("diff", np.diff, 1, preserve)
    _reg("cumsum", np.cumsum, 1, preserve)
    _reg(
        "cumprod",
        np.cumprod,
        1,
        dimensionless,
    )  # domain: dimensionless values (CumprodNode checks this)
    _reg("trapezoid", np.trapezoid, 1, derive_multiply)
    _reg("pair_average", pair_average, 1, preserve)  # PairAverageNode calls this
    _reg("smooth", rolling_nanmean, 1, preserve)  # SmoothNode calls this
    _reg("cross", np.cross, 2, derive_multiply)
    _reg("dot", np.dot, 2, derive_multiply)

    # -- Augmenters ------------------------------------------------------
    _reg("concatenate", np.concatenate, 2, preserve)
    _reg("stack", np.stack, 2, preserve)
    for name in (
        "tile",
        "repeat",
        "reshape",
        "ravel",
        "transpose",
        "moveaxis",
        "flip",
        "roll",
        "pad",
    ):
        _reg(name, getattr(np, name), 1, preserve)


if "sin" not in FUNC_REGISTRY:
    _populate()


# ---------------------------------------------------------------------------
# Shared vocabulary
# ---------------------------------------------------------------------------

#: The full component vocabulary used to declare component CHOICE /
#: MULTICHOICE parameters before an upstream dataset is known;
#: ``refresh_domains`` narrows it to the actual dataset's components
#: (stack value-array names included).
COMPONENT_CHOICES: tuple[str, ...] = (
    "values",
    *VECTOR_COMPONENTS,
    *SCALE_COMPONENTS,
    "points",
    *POINT_COMPONENTS,
)

#: The numeric-index axis CHOICE domain shared by Reducers and Calculus
#: (one definition, composed by each family with its dataset axis
#: names and, for Reducers, ``'all'``) -- a bare array's ``axis`` param
#: takes one of these string indices.
ARRAY_AXIS_CHOICES: tuple[str, ...] = tuple(str(i) for i in range(6))


def live_rtol() -> float:
    """The ``align.rtol`` live policy from the global settings."""
    return float(get_settings().get("align.rtol"))
