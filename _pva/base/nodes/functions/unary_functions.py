"""Unary Functions: unary elementwise, shape-preserving Function nodes.

``[x: array|dataset] -> array|dataset`` (SCHEMA, Functions > Unary
Functions).  One registered type per function (the Nodes-menu entry *is*
the function; SCHEMA § Naming): :class:`UnaryFunctionNode` is an
unregistered base carrying the whole evaluate pipeline, and every entry
in :data:`~_pva.base.nodes.functions.registry_entries.UNARY_FUNCTIONS`
registers its own subclass, pinning the class-var ``_FUNCTION`` in
place of the old ``function`` CHOICE.  On a dataset input a MULTICHOICE
``target`` selects the components to transform (default: the value(s))
and the output is a copy of the input with each targeted component
replaced independently by its transform — a transformed scale changes
the output's grid.  On a ``primitive(array)`` input the array itself is
transformed.

The per-operator unit policy applies to each targeted component
independently, via :meth:`UnaryFunctionNode._apply_quantity`: the
base implementation dispatches the factory-built (name-driven)
functions by consulting the behavior sets below; the hand-written
functions (listed below) are subclasses that override the hook instead
and read their own params — no name re-reads them by string.

- angle-in ops (sin, cos, tan) convert to radians first (a dimensionless
  input is treated as radians); dimensionless out;
- inverse trig requires a dimensionless input and yields radians;
- log/exp take an optional ``base`` field (blank -> the plain natural
  log / e); hyperbolic, sinc, sign, normalize apply to the raw values
  in the current unit and yield dimensionless output (compose Convert
  -> Log for a unit reference);
- powers derive the unit (sqrt of m2 -> m; root derives ``unit **
  (1 / degree)``);
- rounding, scale, and offset preserve it;
- ``deg2rad``/``rad2deg``/``unwrap`` change the unit outright with no
  extra parameters (a small table on the base, not a bespoke subclass);
  ``unwrap`` returns in the input's own unit when it is an angle,
  else in radians (a dimensionless input is treated as radians);
- ``convert`` is `Quantity.to` with a ``unit`` parameter.

Unary Function output preserves the target's names (SCHEMA § Naming and
metadata): ``replace_component`` keeps every value-array name.

Every type keeps ``target`` (+ ``refresh_domains`` narrowing, required
by the component-drag coupling — SCHEMA "Node representation").  Eight
functions need a bespoke required parameter beyond that and are
hand-written: :class:`ClipNode` (``clip_lo``, ``clip_hi``),
:class:`RoundNode` (``decimals``), :class:`NaNToNumNode` (``nan``,
``posinf``, ``neginf``), :class:`HeavisideNode` (``h0``),
:class:`ConvertNode` (``unit``), :class:`RootNode` (``degree``),
:class:`ScaleNode` (``factor``), :class:`OffsetNode` (``offset``) --
:data:`~_pva.base.nodes.functions.registry_entries.PARAM_BEARING_UNARY_FUNCTIONS`.
Two more are hand-written with one bespoke *optional* parameter instead
-- blank runs the plain function: :class:`LogNode` (``base``),
:class:`ExpNode` (``base``) --
:data:`~_pva.base.nodes.functions.registry_entries.OPTIONAL_PARAM_UNARY_FUNCTIONS`.
The rest — including ``normalize`` and the three unit-changing
functions — are factory-built by
:func:`~_pva.base.nodes.functions.registry_entries.make_function_nodes`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

import numpy as np
from astropy import units as u

from ...dataset import GridDataset, StackDataset
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array
from ...registries import FUNC_REGISTRY, register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import (
    default_components,
    evaluation_error,
    get_input,
    guard,
    make_function_nodes,
    refresh_component_param,
    require,
)
from .registry_entries import (
    ANGLE_IN_FUNCS,
    COMPONENT_CHOICES,
    DERIVED_UNIT_FUNCS,
    OPTIONAL_PARAM_UNARY_FUNCTIONS,
    PARAM_BEARING_UNARY_FUNCTIONS,
    RADIAN_OUT_FUNCS,
    RAW_DIMENSIONLESS_FUNCS,
    UNARY_FUNCTIONS,
    UNIT_CHANGING_UNARY_FUNCS,
    _root,
    derive_root,
)

_D = u.dimensionless_unscaled

_ICON = "mdi.function-variant"


def _angle_values_as_rad(
    node: UnaryFunctionNode, q: u.Quantity, what: str
) -> np.ndarray:
    """Raw values in radians: convert angle units; dimensionless passes
    through as radians; anything else errors."""
    if q.unit.physical_type == "angle":
        return q.to_value(u.rad)
    if q.unit.is_equivalent(_D):
        return q.to_value(_D)
    raise evaluation_error(
        node,
        f"{what} requires an angle or dimensionless input; got unit {q.unit!r}",
    )


def _largest_axis(q: u.Quantity) -> int:
    """The axis a sequence op (unwrap) runs along: the last non-singular
    axis (last axis when all are singular)."""
    non_singular = [i for i, n in enumerate(q.shape) if n > 1]
    return non_singular[-1] if non_singular else q.ndim - 1


class UnaryFunctionNode(FunctionNode):
    """Unregistered base: unary elementwise on arrays/datasets.

    Every SCHEMA node tree entry under Functions > Unary is a
    zero-arg-constructible subclass of this base that pins the
    class-var :attr:`_FUNCTION` (in place of the retired ``function``
    CHOICE) and, for the hand-written functions, adds its own
    declared parameters on top of :meth:`_base_params`.  The evaluate
    pipeline stays here, unmodified: it dispatches to
    :meth:`_apply_quantity`, which every subclass either inherits (the
    factory-built, name-driven default) or overrides (the hand-written
    ones).

    Parameters (declared, shared by every subclass)
    -------------------------------------------------
    target : MULTICHOICE
        Dataset component target(s); blank -> the value(s).  The
        domain narrows to the actual upstream components on
        ``refresh_domains``.
    """

    __slots__ = ()

    #: The pinned function name; set per subclass (factory-built or
    #: hand-written), never on this base.
    _FUNCTION: ClassVar[str] = ""

    @property
    def function(self) -> str:
        """The pinned function name (SCHEMA § Naming: the Nodes-menu
        entry is the specific function)."""
        return type(self)._FUNCTION

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"), Kind("dataset")),
                doc="The array or dataset the function is applied to",
                resolves_component=True,
            ),
        )

    @staticmethod
    def _base_params() -> tuple[Parameter, ...]:
        """The params every Unary Function node declares."""
        return (
            Parameter("target", ParamKind.MULTICHOICE, choices=list(COMPONENT_CHOICES)),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._base_params())

    def output_kind(self) -> Kind:
        """Dataset in -> dataset out; primitive in -> primitive out.
        (Statically the currency is data-dependent; report the broadest.)"""
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """The precise kind is input-dependent (dataset or
        primitive(array)); Rule 1 accepts an edge when either matches
        the destination port -- the evaluate-time type check stays the
        precise guard."""
        return (Kind("dataset"), Kind("primitive", "array"))

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        refresh_component_param(self.params["target"], inputs.get("x"))

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if isinstance(x, Array):
                return Array(self._apply_quantity(x.quantity))
            if isinstance(x, (GridDataset, StackDataset)):
                return self._transform_dataset(x)
            raise evaluation_error(
                self,
                f"unsupported input type {type(x).__name__}; expected a "
                "primitive array or a dataset",
            )

    def _targets(self, ds: GridDataset | StackDataset) -> tuple[str, ...]:
        """The component target(s): the MULTICHOICE value, or the default
        value(s); ordered by the dataset's component order."""
        selected = self.params["target"].value
        if not selected:
            return default_components(self, ds)
        order = list(ds.components())
        bad = [item for item in selected if item not in order]
        if bad:
            raise evaluation_error(
                self,
                f"target components {bad!r} are not components of this "
                f"dataset (components: {ds.components()})",
            )
        return tuple(sorted(selected, key=order.index))

    def _transform_dataset(
        self, ds: GridDataset | StackDataset
    ) -> GridDataset | StackDataset:
        out = ds
        for target in self._targets(ds):
            transformed = self._apply_quantity(ds.component(target))
            out = out.replace_component(target, transformed)
        return out

    # -- the unary function hook ------------------------------------------

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        """Apply this node's function to one Quantity, per its unit
        policy.

        The base implementation dispatches every factory-built,
        name-driven function via the behavior sets in
        ``registry_entries``; the hand-written subclasses
        (``PARAM_BEARING_UNARY_FUNCTIONS`` and
        ``OPTIONAL_PARAM_UNARY_FUNCTIONS``) override this instead and
        never call ``super()`` -- their own params replace the name
        lookup entirely.
        """
        name = self.function
        spec = FUNC_REGISTRY.get(name)
        v = q.value
        with np.errstate(all="ignore"):
            if name in UNIT_CHANGING_UNARY_FUNCS:
                return self._apply_unit_change(name, q)
            if name in ANGLE_IN_FUNCS:
                v = _angle_values_as_rad(self, q, name)
                return u.Quantity(spec.func(v), _D, dtype=None, copy=False)
            if name in RADIAN_OUT_FUNCS:
                require(
                    self,
                    q.unit.is_equivalent(_D),
                    f"{name} requires a dimensionless input; got unit {q.unit!r}",
                )
                return u.Quantity(spec.func(v), u.rad, dtype=None, copy=False)
            if name in RAW_DIMENSIONLESS_FUNCS:
                return u.Quantity(spec.func(v), _D, dtype=None, copy=False)
            if name in DERIVED_UNIT_FUNCS:
                units = (q.unit, 2) if name == "square" else (q.unit,)
                return u.Quantity(
                    spec.func(v), spec.unit_policy(units), dtype=None, copy=False
                )
            # unit-preserving remainder (rounding, absolute, negative)
            return u.Quantity(spec.func(v), q.unit, dtype=None, copy=False)

    def _apply_unit_change(self, name: str, q: u.Quantity) -> u.Quantity:
        """The three param-free, unit-changing functions
        (``registry_entries.UNIT_CHANGING_UNARY_FUNCS``) -- a
        small table, not a bespoke subclass, since none of the three
        needs a parameter."""
        if name == "deg2rad":
            deg = (
                q.to_value(u.deg)
                if q.unit.physical_type == "angle"
                else _dimensionless_values(self, q, "deg2rad")
            )
            return u.Quantity(np.deg2rad(deg), u.rad, dtype=None, copy=False)
        if name == "rad2deg":
            rad = _angle_values_as_rad(self, q, "rad2deg")
            return u.Quantity(np.rad2deg(rad), u.deg, dtype=None, copy=False)
        # unwrap: returns in the input's own unit when it is an angle --
        # radians for a dimensionless input, which is treated as
        # radians throughout this module.
        rad = _angle_values_as_rad(self, q, "unwrap")
        axis = _largest_axis(q)
        out = u.Quantity(np.unwrap(rad, axis=axis), u.rad, dtype=None, copy=False)
        if q.unit.physical_type == "angle":
            return out.to(q.unit)
        return out


def _dimensionless_values(
    node: UnaryFunctionNode, q: u.Quantity, what: str
) -> np.ndarray:
    """Raw values of a dimensionless quantity (deg2rad's degree input)."""
    if q.unit.is_equivalent(_D):
        return q.to_value(_D)
    raise evaluation_error(
        node,
        f"{what} requires an angle or dimensionless input; got unit {q.unit!r}",
    )


# ---------------------------------------------------------------------------
# Hand-written: clip, round, nan_to_num, heaviside, convert
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Misc"),
    name="Clip",
)
class ClipNode(UnaryFunctionNode):
    """``clip`` — clamp to ``[clip_lo, clip_hi]`` in the component's own
    unit; at least one bound is required."""

    __slots__ = ()

    _FUNCTION = "clip"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("clip_lo", ParamKind.FLOAT),
                Parameter("clip_hi", ParamKind.FLOAT),
            )
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        lo, hi = self.params["clip_lo"].value, self.params["clip_hi"].value
        require(
            self,
            lo is not None or hi is not None,
            "clip requires clip_lo and/or clip_hi",
        )
        with np.errstate(all="ignore"):
            return u.Quantity(np.clip(q.value, lo, hi), q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Rounding"),
    name="Round",
)
class RoundNode(UnaryFunctionNode):
    """``round`` — round to ``decimals`` places (default 0)."""

    __slots__ = ()

    _FUNCTION = "round"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (*self._base_params(), Parameter("decimals", ParamKind.INT, 0))
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        decimals = self.params["decimals"].value or 0
        with np.errstate(all="ignore"):
            return u.Quantity(
                np.round(q.value, decimals), q.unit, dtype=None, copy=False
            )


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Misc"),
    name="NaN to Num",
)
class NaNToNumNode(UnaryFunctionNode):
    """``nan_to_num`` — replace NaN / +inf / -inf; blank keeps the numpy
    defaults (``nan`` -> 0.0)."""

    __slots__ = ()

    _FUNCTION = "nan_to_num"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("nan", ParamKind.FLOAT),
                Parameter("posinf", ParamKind.FLOAT),
                Parameter("neginf", ParamKind.FLOAT),
            )
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        kwargs = {
            key: self.params[key].value
            for key in ("nan", "posinf", "neginf")
            if self.params[key].value is not None
        }
        kwargs.setdefault("nan", 0.0)
        with np.errstate(all="ignore"):
            return u.Quantity(
                np.nan_to_num(q.value, **kwargs), q.unit, dtype=None, copy=False
            )


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Misc"),
    name="Heaviside",
)
class HeavisideNode(UnaryFunctionNode):
    """``heaviside`` — the step function; ``h0`` is the value at
    ``x == 0`` (default 0.5)."""

    __slots__ = ()

    _FUNCTION = "heaviside"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (*self._base_params(), Parameter("h0", ParamKind.FLOAT, 0.5))
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        h0 = self.params["h0"].value
        h0 = 0.5 if h0 is None else h0
        with np.errstate(all="ignore"):
            return u.Quantity(np.heaviside(q.value, h0), _D, dtype=None, copy=False)


@register_node(
    # A single-entry "Unit" group flattens up one level (menus.py,
    # menu_tree): Convert lands as a bare action of the "Unary"
    # submenu itself, alongside the Trig/Hyperbolic/... subfolders --
    # not promoted all the way up to "Functions" (a 2-level
    # ("Functions", "Unary") path would flatten there instead, since
    # nothing else shares that exact path).
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Unit"),
    name="Convert",
)
class ConvertNode(UnaryFunctionNode):
    """``convert`` — re-express the target in ``unit`` (`Quantity.to`)."""

    __slots__ = ()

    _FUNCTION = "convert"

    def declare_params(self) -> ParameterSet:
        return ParameterSet((*self._base_params(), Parameter("unit", ParamKind.STR)))

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        unit = self.params["unit"].value
        require(self, bool(unit), "convert requires the 'unit' parameter")
        return FUNC_REGISTRY.get("convert").func(q, unit)


# ---------------------------------------------------------------------------
# Hand-written: log/exp, an optional bespoke ``base`` field
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Exp & Log"),
    name="Log",
)
class LogNode(UnaryFunctionNode):
    """``log`` — natural log; a non-blank ``base`` switches to that
    base instead (``log(v) / log(base)``)."""

    __slots__ = ()

    _FUNCTION = "log"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("base", ParamKind.FLOAT, minimum=0.0, label="Base"),
            )
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        base = self.params["base"].value
        v = q.value
        with np.errstate(all="ignore"):
            if base is None:
                return u.Quantity(np.log(v), _D, dtype=None, copy=False)
            require(
                self, base > 0 and base != 1, "log: base must be positive and not 1"
            )
            return u.Quantity(np.log(v) / np.log(base), _D, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Exp & Log"),
    name="Exp",
)
class ExpNode(UnaryFunctionNode):
    """``exp`` — e raised to the value; a non-blank ``base`` raises
    that base instead (``base ** v``)."""

    __slots__ = ()

    _FUNCTION = "exp"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("base", ParamKind.FLOAT, minimum=0.0, label="Base"),
            )
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        base = self.params["base"].value
        v = q.value
        with np.errstate(all="ignore"):
            if base is None:
                return u.Quantity(np.exp(v), _D, dtype=None, copy=False)
            require(self, base > 0, "exp: base must be positive")
            return u.Quantity(np.power(base, v), _D, dtype=None, copy=False)


# ---------------------------------------------------------------------------
# Hand-written: root, scale, offset (bespoke required parameters)
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Powers"),
    name="Root",
)
class RootNode(UnaryFunctionNode):
    """``root`` — the real ``degree``-th root; unit derives as
    ``unit ** (1 / degree)`` (an odd degree keeps the sign of a negative
    input, like ``cbrt``)."""

    __slots__ = ()

    _FUNCTION = "root"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter(
                    "degree", ParamKind.INT, 2, minimum=1, step=1, label="Degree"
                ),
            )
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        degree = self.params["degree"].value or 2
        with np.errstate(all="ignore"):
            return u.Quantity(
                _root(q.value, degree),
                derive_root((q.unit, degree)),
                dtype=None,
                copy=False,
            )


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Misc"),
    name="Scale",
)
class ScaleNode(UnaryFunctionNode):
    """``scale`` — multiply by ``factor`` (default 1.0); unit
    preserved."""

    __slots__ = ()

    _FUNCTION = "scale"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (*self._base_params(), Parameter("factor", ParamKind.FLOAT, 1.0))
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        factor = self.params["factor"].value
        factor = 1.0 if factor is None else factor
        with np.errstate(all="ignore"):
            return u.Quantity(q.value * factor, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Unary", "Misc"),
    name="Offset",
)
class OffsetNode(UnaryFunctionNode):
    """``offset`` — add ``offset`` (default 0.0) in the input's own
    unit; unit preserved."""

    __slots__ = ()

    _FUNCTION = "offset"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (*self._base_params(), Parameter("offset", ParamKind.FLOAT, 0.0))
        )

    def _apply_quantity(self, q: u.Quantity) -> u.Quantity:
        offset = self.params["offset"].value
        offset = 0.0 if offset is None else offset
        with np.errstate(all="ignore"):
            return u.Quantity(q.value + offset, q.unit, dtype=None, copy=False)


# ---------------------------------------------------------------------------
# Factory-generated: every other UNARY_FUNCTIONS entry, grouped into
# sub-submenus mirroring the category-tuple's own comment groups
# ---------------------------------------------------------------------------

_TRIG: tuple[str, ...] = (
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "deg2rad",
    "rad2deg",
    "unwrap",
)
_HYPERBOLIC: tuple[str, ...] = (
    "sinh",
    "cosh",
    "tanh",
    "arcsinh",
    "arccosh",
    "arctanh",
)
_EXP_LOG: tuple[str, ...] = (
    "expm1",
    "exp2",
    "log10",
    "log2",
    "log1p",
)
_POWERS: tuple[str, ...] = ("sqrt", "cbrt", "square", "reciprocal")
_ROUNDING: tuple[str, ...] = ("rint", "floor", "ceil", "trunc")
_MISC: tuple[str, ...] = ("absolute", "negative", "sign", "sinc", "normalize")

_GENERATED = {}
for _names, _group in (
    (_TRIG, "Trig"),
    (_HYPERBOLIC, "Hyperbolic"),
    (_EXP_LOG, "Exp & Log"),
    (_POWERS, "Powers"),
    (_ROUNDING, "Rounding"),
    (_MISC, "Misc"),
):
    _GENERATED.update(
        make_function_nodes(
            UnaryFunctionNode,
            _names,
            family="functions",
            icon=_ICON,
            menu_path=("Functions", "Unary", _group),
        )
    )
del _names, _group

globals().update(_GENERATED)

_GENERATED_NAMES: list[str] = sorted(_GENERATED)

__all__: list[str] = [
    "UnaryFunctionNode",
    "ClipNode",
    "RoundNode",
    "NaNToNumNode",
    "HeavisideNode",
    "ConvertNode",
    "LogNode",
    "ExpNode",
    "RootNode",
    "ScaleNode",
    "OffsetNode",
]
__all__.extend(_GENERATED_NAMES)

# Sanity: every UNARY_FUNCTIONS entry landed exactly once (hand-written
# or factory-generated) -- catches a drifted group tuple at import time.
assert (
    PARAM_BEARING_UNARY_FUNCTIONS
    | OPTIONAL_PARAM_UNARY_FUNCTIONS
    | set(_TRIG + _HYPERBOLIC + _EXP_LOG + _POWERS + _ROUNDING + _MISC)
) == set(UNARY_FUNCTIONS)
