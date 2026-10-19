"""Binary Functions: binary elementwise Function nodes with broadcasting.

``[a, b: array|dataset|number] -> array|dataset`` (SCHEMA, Functions >
Binary Functions).  One registered type per function (SCHEMA §
Naming): :class:`BinaryFunctionNode` is an unregistered base carrying
the whole evaluate pipeline, and every entry in
:data:`~_pva.base.nodes.functions.registry_entries.BINARY_FUNCTIONS`
other than :data:`~_pva.base.nodes.functions.registry_entries.
PARAM_BEARING_BINARY_FUNCTIONS` is factory-built as a zero-extra-param
subclass pinning the class-var ``_FUNCTION`` (SCHEMA § Naming: the
Nodes-menu entry is the specific function).  Port ``a``'s component
selection is the **target** — the component being modified; port
``b``'s is the operand (selections live on `Port.component`).  If
either input is a dataset the output is a dataset — a copy of the
anchor with only the target component replaced; a primitive result
requires all-primitive inputs.

Power, Mod, and Floor Divide additionally carry a fixed operand field
(``exponent`` / ``divisor`` / ``divisor``): hand-written subclasses of
:class:`_OptionalOperandBinary`, whose port ``b`` is optional -- when
unconnected, the field's value stands in for it, read directly in the
target's own unit (mod / floor divide) or as a plain dimensionless
number (power's exponent, which must be dimensionless regardless);
connecting ``b`` overrides the field.

Units: the target is the reference — add/subtract (and the other
convert-operand ops) convert the operand to the target's unit;
multiply / divide / power derive the output unit; a ``primitive(number)``
operand broadcasts as a scalar.  Alignment and singular-axis broadcasting
follow ``base/align`` exactly, at a relative tolerance (floored at that
fraction of one grid spacing, so a remeshed axis starting a round-off
away from zero still aligns with the main mesh) every Binary
Function node carries as its own ``rtol`` param -- blank (the default)
reads the ``align.rtol`` live policy, a set value overrides it for that
node alone (SCHEMA: two independently-remeshed quantities, e.g. current
density against a magnetic field, can legitimately disagree past the
global default); misalignment raises with the standard remedy text.

This module also exports the shared binary machinery (`prepare_binary`,
`finish_binary`) that the Conditionals nodes reuse.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
from astropy import units as u

from ...align import (
    AlignmentResult,
    align_scale_scale,
    align_values_scale,
    align_values_values,
    broadcast_onto,
)
from ...dataset import (
    GridDataset,
    SCALE_AXES,
    SCALE_COMPONENTS,
    StackDataset,
)
from ...errors import ValidationError
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array, Number
from ...quantity import is_dimensionless, to_unit
from ...registries import FUNC_REGISTRY, derive_power, register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import (
    Payload,
    default_component,
    evaluation_error,
    get_input,
    grid_value_key,
    guard,
    make_function_nodes,
    require,
    type_name_for,
)
from .registry_entries import (
    BINARY_OUT_OVERRIDES,
    BINARY_FUNCTIONS,
    CONVERT_OPERAND_FUNCS,
    DERIVE_UNIT_BINARY_FUNCTIONS,
    PARAM_BEARING_BINARY_FUNCTIONS,
    RAW_BINARY_FUNCTIONS,
    live_rtol,
)

_ICON = "mdi.plus-minus-variant"

_D = u.dimensionless_unscaled

#: The accepted kinds of a Binary Function data port.
BINARY_PORT_KINDS: tuple[Kind, ...] = (
    Kind("primitive", "array"),
    Kind("primitive", "number"),
    Kind("dataset"),
)


def _rtol_param() -> Parameter:
    """Every Binary Function node's own alignment-tolerance param: the
    relative tolerance used when comparing the two operands' scales;
    blank (the default) defers to the ``align.rtol`` live policy."""
    return Parameter(
        "rtol",
        ParamKind.FLOAT,
        None,
        minimum=0.0,
        label="Alignment tolerance",
    )


# ---------------------------------------------------------------------------
# Shared binary machinery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prepared:
    """A validated, aligned binary pair, ready to combine.

    Attributes
    ----------
    anchor : GridDataset or StackDataset or None
        The dataset the output copies (``a`` when it is a dataset, else
        ``b`` when it is, else None — all-primitive inputs).
    anchor_is_a : bool
        Whether the anchor came from port ``a``.
    target_sel : str or None
        The anchor's component selection (None without an anchor).
    a_q, b_q : Quantity
        The two quantities in **call order** (a, b), the non-anchor side
        reshaped broadcast-ready.  Units untouched.
    result : AlignmentResult or None
        Surviving-scale bookkeeping (grid values-target alignments only).
    target_is_scale : bool
        Whether the target component is a grid scale.

    Notes
    -----
    ``anchor_is_a`` defaults to ``True`` in the all-primitive case
    (``anchor`` is ``None``) even though there is no dataset to anchor
    on — this is the invariant :attr:`target_q` / :attr:`operand_q`
    rely on: with no anchor, ``a`` is *defined* to be the target side
    (SCHEMA: ``a`` is the target, ``b`` the operand) and
    :attr:`anchor_is_a` being ``True`` is what routes ``target_q`` to
    ``a_q`` in that case too, not just when a dataset anchor exists.
    """

    anchor: GridDataset | StackDataset | None
    anchor_is_a: bool
    target_sel: str | None
    a_q: u.Quantity
    b_q: u.Quantity
    result: AlignmentResult | None
    target_is_scale: bool

    @property
    def target_q(self) -> u.Quantity:
        """The target-side quantity (``a`` without an anchor)."""
        return self.a_q if self.anchor_is_a else self.b_q

    @property
    def operand_q(self) -> u.Quantity:
        """The operand-side quantity."""
        return self.b_q if self.anchor_is_a else self.a_q


def _selected_component(
    node: FunctionNode, ds: GridDataset | StackDataset, port: str
) -> tuple[str, u.Quantity]:
    """Resolve a dataset port's component selection (default per SCHEMA)."""
    selection = node.inputs[port].component
    if not selection:
        selection = default_component(node, ds)
    return selection, ds.component(selection)


def _grid_align_operand(
    node: FunctionNode,
    anchor: GridDataset,
    target_sel: str,
    target_q: u.Quantity,
    operand: object,
    operand_sel: str | None,
    operand_q: u.Quantity,
    rtol: float,
) -> tuple[u.Quantity, AlignmentResult | None]:
    """Align an operand against a grid anchor's target component."""
    target_is_scale = target_sel in SCALE_COMPONENTS
    if isinstance(operand, Number):
        return operand_q, None
    if target_is_scale:
        if isinstance(operand, GridDataset) and operand_sel in SCALE_COMPONENTS:
            res = align_scale_scale(target_q, operand_q, rtol)
            return res.operand, None
        # any values-like operand must broadcast onto the scale target
        return broadcast_onto(operand_q, target_q.shape), None
    # values-like target
    if isinstance(operand, GridDataset) and operand_sel in SCALE_COMPONENTS:
        res = align_values_scale(
            target_q,
            anchor.scales,
            operand_q,
            SCALE_AXES[operand_sel],
            rtol,
        )
        return res.operand, res
    if isinstance(operand, GridDataset):
        res = align_values_values(
            target_q, operand_q, anchor.scales, operand.scales, rtol
        )
        return res.operand, res
    # bare Array (or a stack component): rank-3 aligns by size with no
    # coordinate check; anything else must broadcast onto the target.
    if operand_q.ndim == 3:
        res = align_values_values(
            target_q, operand_q, anchor.scales, (None, None, None), rtol
        )
        return res.operand, res
    return broadcast_onto(operand_q, target_q.shape), None


def prepare_binary(
    node: FunctionNode,
    a: Payload,
    b: Payload,
    *,
    rtol: float,
    port_a: str = "a",
    port_b: str = "b",
    resolved_a: tuple[str | None, u.Quantity] | None = None,
) -> Prepared:
    """Resolve components and align a binary (a, b) payload pair.

    Implements the Binary Function alignment & broadcasting bullets
    (SCHEMA): values vs. values, values vs. scale, scale vs. scale,
    singular-axis broadcast with surviving-scale bookkeeping, the
    operand-onto-target shape rule, and Number-as-scalar broadcast.  The
    anchor is ``a`` when it is a dataset, else ``b`` when it is.

    Parameters
    ----------
    resolved_a : tuple of (str or None, Quantity), optional
        A caller-resolved ``(selection, quantity)`` for port ``a``,
        used verbatim instead of re-deriving it -- the Conditionals
        nodes resolve the tested component once, in
        ``ConditionalNode.condition_mask``, and pass it straight
        through here rather than looking it up a second time.

    Raises
    ------
    EvaluationError
        On unsupported payload types, or — wrapped by the caller's
        guard — any AlignmentError.
    """
    sel_a = sel_b = None
    if resolved_a is not None:
        sel_a, qa = resolved_a
    elif isinstance(a, (GridDataset, StackDataset)):
        sel_a, qa = _selected_component(node, a, port_a)
    elif isinstance(a, (Array, Number)):
        qa = a.quantity
    else:
        raise evaluation_error(
            node, f"unsupported payload on port {port_a!r}: {type(a).__name__}"
        )
    if isinstance(b, (GridDataset, StackDataset)):
        sel_b, qb = _selected_component(node, b, port_b)
    elif isinstance(b, (Array, Number)):
        qb = b.quantity
    else:
        raise evaluation_error(
            node, f"unsupported payload on port {port_b!r}: {type(b).__name__}"
        )

    if isinstance(a, (GridDataset, StackDataset)):
        anchor, anchor_is_a = a, True
        target_sel, target_q = sel_a, qa
        operand, operand_sel, operand_q = b, sel_b, qb
    elif isinstance(b, (GridDataset, StackDataset)):
        anchor, anchor_is_a = b, False
        target_sel, target_q = sel_b, qb
        operand, operand_sel, operand_q = a, sel_a, qa
    else:
        # all-primitive: numpy broadcasting rules apply directly
        return Prepared(None, True, None, qa, qb, None, False)

    if isinstance(anchor, GridDataset):
        aligned, res = _grid_align_operand(
            node,
            anchor,
            target_sel,
            target_q,
            operand,
            operand_sel,
            operand_q,
            rtol,
        )
    else:
        # stack anchor: shape rule only — the operand must broadcast onto
        # the target component's shape (Number broadcasts as a scalar)
        if isinstance(operand, Number):
            aligned, res = operand_q, None
        else:
            aligned, res = broadcast_onto(operand_q, target_q.shape), None

    a_q = target_q if anchor_is_a else aligned
    b_q = aligned if anchor_is_a else target_q
    target_is_scale = isinstance(anchor, GridDataset) and (
        target_sel in SCALE_COMPONENTS
    )
    return Prepared(anchor, anchor_is_a, target_sel, a_q, b_q, res, target_is_scale)


def _rebuild_grown_grid(
    node: FunctionNode,
    anchor: GridDataset,
    target_sel: str,
    out_q: u.Quantity,
    result: AlignmentResult | None,
) -> GridDataset:
    """Build the output grid when a singular anchor axis broadcast up
    against a non-singular operand (the surviving-scale case)."""
    require(
        node,
        result is not None,
        "internal: growth without alignment bookkeeping",
    )
    scales: list[u.Quantity] = []
    for ax in range(3):
        if result.scale_sources[ax] == "operand":
            scale = result.scales[ax]
            if scale is None:
                raise evaluation_error(
                    node,
                    "the operand broadcasts this dataset up along an axis "
                    "but carries no scale for it; wire a dataset operand "
                    "(or align the shapes) so the output grid has "
                    "coordinates",
                )
            scales.append(scale)
        else:
            scales.append(anchor.scales[ax])
    target_key = grid_value_key(anchor, target_sel)
    values: dict[str, u.Quantity] = {}
    for key, v in anchor.values.items():
        if key == target_key:
            values[key] = out_q
        else:
            values[key] = u.Quantity(
                np.broadcast_to(v.value, out_q.shape),
                v.unit,
                dtype=None,
                copy=False,
            )
    return GridDataset(scales[0], scales[1], scales[2], values)


def finish_binary(
    node: FunctionNode,
    prep: Prepared,
    out_q: u.Quantity,
) -> object:
    """Build the output payload from a combined quantity.

    A copy of the anchor with only the target component replaced (grid
    growth carries the surviving operand scale); with no anchor, an
    Array — or a Number when both inputs were Numbers and the result is
    scalar.
    """
    anchor = prep.anchor
    if anchor is None:
        if out_q.ndim == 0:
            return Number(out_q)
        return Array(out_q)

    if isinstance(anchor, StackDataset):
        return anchor.replace_component(prep.target_sel, out_q)

    # grid anchor
    if prep.target_is_scale or out_q.shape == anchor.shape:
        return anchor.replace_component(prep.target_sel, out_q)
    return _rebuild_grown_grid(node, anchor, prep.target_sel, out_q, prep.result)


# ---------------------------------------------------------------------------
# The Binary Function node
# ---------------------------------------------------------------------------


class BinaryFunctionNode(FunctionNode):
    """Unregistered base: binary elementwise with broadcasting.

    Every SCHEMA node tree entry under Functions > Binary is a
    zero-arg-constructible subclass of this base pinning the class-var
    :attr:`_FUNCTION` (in place of the retired ``function`` CHOICE);
    twelve are factory-built with no extra params of their own (beyond
    the shared ``rtol``); Power, Mod, and Floor Divide are hand-written
    subclasses of :class:`_OptionalOperandBinary` carrying a fixed
    operand field on top of it. Ports ``a`` (target) and ``b``
    (operand) each accept array | dataset | number; per-port component
    selections live on ``self.inputs['a'].component`` /
    ``['b'].component`` (set by the component-edge drag or the
    parameter form).
    """

    __slots__ = ()

    #: The pinned function name; set per subclass, never on this base.
    _FUNCTION: ClassVar[str] = ""

    @property
    def function(self) -> str:
        """The pinned function name (SCHEMA § Naming)."""
        return type(self)._FUNCTION

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "a", BINARY_PORT_KINDS, doc="First operand", resolves_component=True
            ),
            Port(
                "b",
                BINARY_PORT_KINDS,
                doc="Second operand",
                resolves_component=True,
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet((_rtol_param(),))

    def _rtol(self) -> float:
        """This node's own alignment tolerance: its ``rtol`` param when
        set, else the ``align.rtol`` live policy."""
        value = self.params["rtol"].value
        return live_rtol() if value is None else float(value)

    def output_kind(self) -> Kind:
        """Dataset if either input is; the broadest currency statically."""
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """The precise kind is input-dependent (dataset when either
        side is, else primitive(array)); Rule 1 accepts an edge when
        either candidate matches the destination port."""
        return (Kind("dataset"), Kind("primitive", "array"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            a = get_input(self, inputs, "a")
            b = get_input(self, inputs, "b")
            name = self.function
            prep = prepare_binary(self, a, b, rtol=self._rtol())
            out_q = self._combine(name, prep)
            return finish_binary(self, prep, out_q)

    # -- unit rules + compute ---------------------------------------------

    def _combine(self, name: str, prep: Prepared) -> u.Quantity:
        spec = FUNC_REGISTRY.get(name)
        a_q, b_q = prep.a_q, prep.b_q
        target_unit = prep.target_q.unit

        with np.errstate(all="ignore"):
            if name in CONVERT_OPERAND_FUNCS:
                operand = prep.operand_q
                try:
                    converted = to_unit(operand, target_unit)
                except ValidationError as exc:
                    raise evaluation_error(
                        self,
                        f"{name}: cannot convert the operand's unit "
                        f"{operand.unit!r} to the target's "
                        f"{target_unit!r} ({exc})",
                    ) from exc
                va = a_q.value if prep.anchor_is_a else converted.value
                vb = converted.value if prep.anchor_is_a else b_q.value
                out_unit = BINARY_OUT_OVERRIDES.get(name, target_unit)
                return u.Quantity(
                    np.asarray(spec.func(va, vb)),
                    out_unit,
                    dtype=None,
                    copy=False,
                )
            if name in DERIVE_UNIT_BINARY_FUNCTIONS:
                out_unit = spec.unit_policy((a_q.unit, b_q.unit))
                return u.Quantity(
                    np.asarray(spec.func(a_q.value, b_q.value)),
                    out_unit,
                    dtype=None,
                    copy=False,
                )
            if name in RAW_BINARY_FUNCTIONS:
                return u.Quantity(
                    np.asarray(spec.func(a_q.value, b_q.value)),
                    _D,
                    dtype=None,
                    copy=False,
                )
            if name == "power":
                return self._power(a_q, b_q)
            if name == "copysign":
                # magnitude of a, sign of b: a's unit passes through
                return u.Quantity(
                    np.asarray(np.copysign(a_q.value, b_q.value)),
                    a_q.unit,
                    dtype=None,
                    copy=False,
                )
        raise evaluation_error(self, f"unhandled binary function {name!r}")

    def _power(self, a_q: u.Quantity, b_q: u.Quantity) -> u.Quantity:
        """power: the exponent must be dimensionless; a dimensioned base
        additionally requires a scalar exponent (per-element units are
        illegal)."""
        require(
            self,
            is_dimensionless(b_q),
            f"power: the exponent must be dimensionless; got {b_q.unit!r}",
        )
        exponent = b_q.to_value(_D)
        if is_dimensionless(a_q):
            out_unit: u.UnitBase = _D
        else:
            require(
                self,
                np.size(exponent) == 1,
                "power: a dimensioned base requires a scalar exponent "
                "(an array exponent would give per-element units)",
            )
            out_unit = derive_power((a_q.unit, float(np.ravel(exponent)[0])))
        with np.errstate(all="ignore"):
            return u.Quantity(
                np.asarray(np.power(a_q.value, exponent)),
                out_unit,
                dtype=None,
                copy=False,
            )


# ---------------------------------------------------------------------------
# Hand-written: Power, Mod, Floor Divide -- a fixed operand field, port
# ``b`` optional and overriding
# ---------------------------------------------------------------------------


class _OptionalOperandBinary(BinaryFunctionNode):
    """Unregistered base: port ``b`` is optional; a fixed operand field
    stands in for it when unconnected (SCHEMA § Functions).

    Every subclass pins :attr:`_PARAM` (the field name) and
    :attr:`_PARAM_LABEL` (its display label) alongside the inherited
    :attr:`_FUNCTION`.
    """

    __slots__ = ()

    #: The fixed-operand field's name; set per subclass.
    _PARAM: ClassVar[str] = ""
    #: The fixed-operand field's display label; set per subclass.
    _PARAM_LABEL: ClassVar[str] = ""

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "a", BINARY_PORT_KINDS, doc="First operand", resolves_component=True
            ),
            Port(
                "b",
                BINARY_PORT_KINDS,
                optional=True,
                doc=f"Second operand; overrides the {self._PARAM} field when connected",
                resolves_component=True,
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _rtol_param(),
                Parameter(self._PARAM, ParamKind.FLOAT, None, label=self._PARAM_LABEL),
            )
        )

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            a = get_input(self, inputs, "a")
            b = inputs.get("b")
            param_supplied = False
            if b is None:
                value = self.params[self._PARAM].value
                require(
                    self,
                    value is not None,
                    f"set {self._PARAM!r} or connect port b",
                )
                b = Number(u.Quantity(float(value), _D))
                param_supplied = True
            name = self.function
            prep = prepare_binary(self, a, b, rtol=self._rtol())
            if param_supplied and name in CONVERT_OPERAND_FUNCS:
                # The field's value is a plain number, read directly in
                # the target's own unit -- retag it there instead of
                # letting the normal dimensionless -> target unit
                # conversion (which would fail) run on it.  The
                # field-supplied operand is always a Number, never an
                # anchor, so it always sits on port b (prep.b_q).
                prep = replace(prep, b_q=u.Quantity(prep.b_q.value, prep.target_q.unit))
            out_q = self._combine(name, prep)
            return finish_binary(self, prep, out_q)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Binary"),
    name="Power",
)
class PowerNode(_OptionalOperandBinary):
    """``power`` — ``a ** exponent``; port ``b`` overrides ``exponent``
    when connected.  The exponent is always dimensionless (a dimensioned
    base additionally requires a scalar exponent -- ``derive_power``)."""

    __slots__ = ()

    _FUNCTION = "power"
    _PARAM = "exponent"
    _PARAM_LABEL = "Exponent"


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Binary"),
    name="Mod",
)
class ModNode(_OptionalOperandBinary):
    """``mod`` — ``a % divisor``, read in the target's own unit; port
    ``b`` overrides ``divisor`` when connected."""

    __slots__ = ()

    _FUNCTION = "mod"
    _PARAM = "divisor"
    _PARAM_LABEL = "Divisor"


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Binary"),
    name=type_name_for("floor_divide"),
)
class FloorDivideNode(_OptionalOperandBinary):
    """``floor_divide`` — ``a // divisor``, read in the target's own
    unit (dimensionless out); port ``b`` overrides ``divisor`` when
    connected."""

    __slots__ = ()

    _FUNCTION = "floor_divide"
    _PARAM = "divisor"
    _PARAM_LABEL = "Divisor"


# ---------------------------------------------------------------------------
# Factory-generated: every other BINARY_FUNCTIONS entry (zero-param)
# ---------------------------------------------------------------------------

_GENERATED = make_function_nodes(
    BinaryFunctionNode,
    (name for name in BINARY_FUNCTIONS if name not in PARAM_BEARING_BINARY_FUNCTIONS),
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Binary"),
)
globals().update(_GENERATED)

_GENERATED_NAMES: list[str] = sorted(_GENERATED)

__all__: list[str] = [
    "BinaryFunctionNode",
    "Prepared",
    "prepare_binary",
    "finish_binary",
    "PowerNode",
    "ModNode",
    "FloorDivideNode",
]
__all__.extend(_GENERATED_NAMES)
