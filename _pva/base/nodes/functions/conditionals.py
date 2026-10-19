"""Conditionals: self-contained condition + action Function nodes.

SCHEMA, Functions > Conditionals.  Each node embeds its own condition —
there are no mask payloads in the graph, and no separate Compare /
Predicate / Logic producers.  :class:`ConditionalNode` is the shared
base for the five self-contained nodes, in three subcategories (Filter,
Replace, Apply):

- :class:`FilterNode` ``[x: primitive(array), operand?] ->
  primitive(array)`` — boolean indexing ``x[cond]``; flattens, so
  array-level only.
- :class:`FilterPointsNode` ``[x: dataset(grid), operand?] ->
  dataset(stack)`` — the numpy-side analog of the pyvista threshold
  filter: pull the condition-true points into a point stack, every
  value array sampled along.
- :class:`ReplaceNode` ``[x: array|dataset, operand?] ->
  array|dataset`` — replace the tested component's elements where the
  condition holds with a fill value (NaN default); acts on the single
  tested/target component only (a vector grid needs an explicit
  component selection) — condition component and action target are
  always the same, one coherent rule.
- :class:`ReplaceWhereNode` ``[x: array|dataset, replacement,
  operand?] -> array|dataset`` — ``np.where(cond, replacement, x)`` on
  the target component; the replacement aligns and unit-converts to
  the target per the Binary Function rules.
- :class:`ApplyNode` ``[x: array|dataset, operand?] -> array|dataset``
  — ``where(cond, f(v), v)`` on the tested component's raw values,
  unit unchanged; ``function`` offers every Unary Function that takes
  no extra parameters and no bespoke unit handling — the
  param-bearing ones (clip, convert, ...) and the three unit-changing
  ones (deg2rad, rad2deg, unwrap) are excluded; compose a Unary
  Function node for those.

Condition RHS
-------------
Every node declares ``condition`` (CHOICE over `CONDITIONS` —
comparisons plus predicates), ``threshold`` (FLOAT, the comparison's
right-hand side in the tested component's own unit), ``rtol`` /
``atol`` (FLOAT, ``isclose`` only), and ``invert`` (BOOL) — negating
the condition.  An optional ``operand`` port overrides ``threshold``:
it supports an array/dataset/number right-hand side, aligned and
unit-converted to the tested component per the Binary Function rules
(``prepare_binary``).  A predicate (``isnan`` / ``isfinite`` /
``isinf``) is unary: ``operand`` must stay unconnected.

Component defaulting: the tested component is the ``x`` port's
component selection (``Port.component``, defaulting per
``default_component``) — which is also the action's target component
on Replace / Replace Where / Apply.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

import numpy as np
from astropy import units as u

from ...align import broadcast_onto
from ...dataset import GridDataset, StackDataset
from ...errors import ValidationError
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array, Number
from ...quantity import to_unit
from ...registries import FUNC_REGISTRY, register_node
from ..abc import FunctionNode, Kind, Port
from .binary_functions import BINARY_PORT_KINDS, finish_binary, prepare_binary
from ._scaffold import (
    Payload,
    default_component,
    evaluation_error,
    get_input,
    guard,
    require,
)
from .registry_entries import (
    COMPARISONS,
    CONDITIONS,
    PARAM_BEARING_UNARY_FUNCTIONS,
    PREDICATES,
    UNARY_FUNCTIONS,
    UNIT_CHANGING_UNARY_FUNCS,
    live_rtol,
)

__all__ = [
    "ConditionalNode",
    "FilterNode",
    "FilterPointsNode",
    "ReplaceNode",
    "ReplaceWhereNode",
    "ApplyNode",
]

#: The Unary Functions Apply may offer: every one that takes no extra
#: parameters and no bespoke unit handling -- the param-bearing
#: ones (clip, convert, round, ...) need a Unary Function node instead,
#: and the three unit-changing ones (deg2rad/rad2deg/unwrap) don't fit
#: Apply's "raw values, unit unchanged" rule either; ``normalize`` has
#: neither restriction and is included.
_APPLY_FUNCS: tuple[str, ...] = tuple(
    name
    for name in UNARY_FUNCTIONS
    if name not in PARAM_BEARING_UNARY_FUNCTIONS
    and name not in UNIT_CHANGING_UNARY_FUNCS
)

#: The optional ``operand`` port's doc, shared by every Conditional that
#: declares one.
_OPERAND_DOC = "Comparison operand; overrides the operand parameter while connected"


def _operand_onto_array(
    node: FunctionNode,
    x_q: u.Quantity,
    operand: Payload,
    port: str,
) -> u.Quantity:
    """Align + unit-convert ``operand`` onto an Array ``x``'s shape/unit.

    SCHEMA: the replacement/operand always targets the tested
    component, even when ``x`` itself is a bare array and the operand is
    a dataset -- the Binary Function convention of anchoring on
    *whichever* side is a dataset does not apply to Conditionals, where
    ``x`` is always the target.
    """
    if isinstance(operand, (GridDataset, StackDataset)):
        selection = node.inputs[port].component
        if not selection:
            selection = default_component(node, operand)
        operand_q = operand.component(selection)
    elif isinstance(operand, (Array, Number)):
        operand_q = operand.quantity
    else:
        raise evaluation_error(
            node,
            f"unsupported payload on port {port!r}: {type(operand).__name__}",
        )
    aligned = broadcast_onto(operand_q, x_q.shape)
    try:
        return to_unit(aligned, x_q.unit)
    except ValidationError as exc:
        raise evaluation_error(
            node,
            f"cannot convert the {port} unit {aligned.unit!r} to the "
            f"target's {x_q.unit!r} ({exc})",
        ) from exc


# ---------------------------------------------------------------------------
# Shared condition machinery
# ---------------------------------------------------------------------------


class ConditionalNode(FunctionNode):
    """Shared base: the condition params, the tested component, and
    :meth:`condition_mask`.  Subclasses declare their own ports (an
    ``x`` data port plus, alongside it, the optional ``operand`` port)
    and add any of their own params on top of :meth:`_condition_params`.
    """

    __slots__ = ()

    #: ``condition`` plus its RHS params (``threshold``/``rtol``/``atol``)
    #: -- the names :meth:`visible_params` decides on itself; every other
    #: declared parameter is a node's own extra and stays visible
    #: regardless of the selected condition.
    _CONDITION_OWN_NAMES: ClassVar[tuple[str, ...]] = (
        "condition",
        "threshold",
        "rtol",
        "atol",
    )

    @staticmethod
    def _condition_params() -> tuple[Parameter, ...]:
        """The condition params every Conditionals node declares."""
        return (
            Parameter("condition", ParamKind.CHOICE, choices=list(CONDITIONS)),
            Parameter("threshold", ParamKind.FLOAT),
            Parameter("rtol", ParamKind.FLOAT),
            Parameter("atol", ParamKind.FLOAT),
            Parameter("invert", ParamKind.BOOL, False),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._condition_params())

    def visible_params(self) -> tuple[str, ...]:
        """The relevance mapping (SCHEMA § Functions, Conditionals):
        ``threshold`` shows for a comparison, plus ``rtol``/``atol`` for
        ``isclose``;
        a predicate or a blank condition shows neither.  ``condition``,
        ``invert``, and every non-condition param the subclass adds
        (``fill``, ``function``, ...) are always visible."""
        condition = self.params["condition"].value
        rhs: tuple[str, ...]
        if condition == "isclose":
            rhs = ("threshold", "rtol", "atol")
        elif condition in COMPARISONS:
            rhs = ("threshold",)
        else:  # blank, or a predicate
            rhs = ()
        extras = tuple(
            param.name
            for param in self.params.declared
            if param.name not in self._CONDITION_OWN_NAMES
        )
        return ("condition",) + rhs + extras

    @property
    def condition(self) -> str:
        """The selected condition name.

        Raises
        ------
        EvaluationError
            While the CHOICE is blank.
        """
        value = self.params["condition"].value
        if not value:
            raise evaluation_error(self, "no condition selected")
        return str(value)

    # -- the tested / target component --------------------------------

    def _tested_component(self, x: Payload) -> tuple[str | None, u.Quantity]:
        """The (selection, quantity) of the tested component: ``x``
        itself for a primitive array, else the ``x`` port's component
        selection (default per SCHEMA) — also the action's target."""
        if isinstance(x, Array):
            return None, x.quantity
        if isinstance(x, (GridDataset, StackDataset)):
            selection = self.inputs["x"].component
            if not selection:
                selection = default_component(self, x)
            return selection, x.component(selection)
        raise evaluation_error(
            self,
            f"unsupported input type {type(x).__name__}; expected a "
            "primitive array or a dataset",
        )

    def _compare(self, condition: str, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        """Evaluate one binary condition (``isclose`` reads rtol/atol)."""
        if condition == "isclose":
            kwargs: dict[str, float] = {}
            if self.params["rtol"].value is not None:
                kwargs["rtol"] = self.params["rtol"].value
            if self.params["atol"].value is not None:
                kwargs["atol"] = self.params["atol"].value
            return np.isclose(va, vb, **kwargs)
        spec = FUNC_REGISTRY.get(condition)
        return spec.func(va, vb)

    # -- the condition itself -------------------------------------------

    def condition_mask(
        self, x: Payload, inputs: dict[str, object]
    ) -> tuple[str | None, u.Quantity, np.ndarray]:
        """The tested component and the condition's boolean result.

        Resolves the tested component's (selection, quantity) exactly
        once and returns it alongside the mask (broadcast to that
        component's shape, ``invert`` applied last) so a caller acting
        on the same component (Replace / Replace Where / Apply) never
        re-resolves it.

        Raises
        ------
        EvaluationError
            A predicate with ``operand`` connected; a comparison with
            neither ``threshold`` nor ``operand`` set; an incompatible
            operand unit; or an unsupported ``x`` payload.
        """
        condition = self.condition
        sel, q = self._tested_component(x)
        operand = inputs.get("operand")
        if condition in PREDICATES:
            require(
                self,
                operand is None,
                f"{condition} is unary; disconnect operand",
            )
            spec = FUNC_REGISTRY.get(condition)
            with np.errstate(all="ignore"):
                out = spec.func(q.value)
        elif operand is not None:
            if isinstance(x, Array):
                converted = _operand_onto_array(self, q, operand, "operand")
            else:
                prep = prepare_binary(
                    self,
                    x,
                    operand,
                    rtol=live_rtol(),
                    port_a="x",
                    port_b="operand",
                    resolved_a=(sel, q),
                )
                try:
                    converted = to_unit(prep.b_q, prep.a_q.unit)
                except ValidationError as exc:
                    raise evaluation_error(
                        self,
                        f"{condition}: cannot convert the operand's unit "
                        f"{prep.b_q.unit!r} to the target's "
                        f"{prep.a_q.unit!r} ({exc})",
                    ) from exc
            with np.errstate(all="ignore"):
                out = self._compare(condition, q.value, converted.value)
        else:
            threshold = self.params["threshold"].value
            require(
                self,
                threshold is not None,
                "set 'threshold' or connect the operand port",
            )
            with np.errstate(all="ignore"):
                out = self._compare(condition, q.value, float(threshold))
        out = np.broadcast_to(np.asarray(out, dtype=np.bool_), q.shape)
        if bool(self.params["invert"].value):
            out = ~out
        return sel, q, out


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.filter-variant",
    menu_path=("Functions", "Conditionals", "Filter"),
    name="Filter",
)
class FilterNode(ConditionalNode):
    """Boolean indexing on a bare array: ``x[cond]``.

    Flattens, so array-level only — the self-contained analog of the
    former MaskExtract.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"),),
                doc="The array to filter",
            ),
            Port(
                "operand",
                BINARY_PORT_KINDS,
                optional=True,
                doc=_OPERAND_DOC,
                resolves_component=True,
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            x = get_input(self, inputs, "x")
            if not isinstance(x, Array):
                raise evaluation_error(
                    self,
                    f"port 'x' requires a primitive array; got {type(x).__name__}",
                )
            _sel, _q, mask = self.condition_mask(x, inputs)
            return Array(x.quantity[mask])


@register_node(
    family="functions",
    icon="mdi.scatter-plot",
    menu_path=("Functions", "Conditionals", "Filter"),
    name="Filter Points",
)
class FilterPointsNode(ConditionalNode):
    """Pull the condition-true points of a grid into a point stack.

    ``dataset(grid) -> dataset(stack)`` — the numpy-side analog of
    the pyvista threshold filter, self-contained (the condition tests
    the selected component, default ``'values'``); the output stack
    carries the selected (r, t, p) points plus every value array
    sampled at those points.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset", "grid"),),
                doc="The grid whose points are filtered",
                resolves_component=True,
            ),
            Port(
                "operand",
                BINARY_PORT_KINDS,
                optional=True,
                doc=_OPERAND_DOC,
                resolves_component=True,
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            x = get_input(self, inputs, "x")
            if not isinstance(x, GridDataset):
                raise evaluation_error(
                    self,
                    f"port 'x' requires a dataset(grid); got {type(x).__name__}",
                )
            _sel, _q, mask = self.condition_mask(x, inputs)
            ir, it, ip = np.nonzero(mask)
            require(
                self,
                ir.size > 0,
                "the condition selects no points",
            )
            points = (x.r[ir], x.t[it], x.p[ip])
            values = {name: v[mask] for name, v in x.values.items()}
            return StackDataset(points[0], points[1], points[2], values)


# ---------------------------------------------------------------------------
# Replace
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.format-color-fill",
    menu_path=("Functions", "Conditionals", "Replace"),
    name="Replace",
)
class ReplaceNode(ConditionalNode):
    """Replace the tested component's elements where the condition
    holds with a fill value.

    Self-contained Fill: acts on the single tested/target component
    only — a vector grid needs an explicit component selection (unlike
    the former Fill, which touched every default component).

    Parameters (declared)
    ---------------------
    fill : FLOAT
        The replacement value, in the tested component's own unit;
        blank -> NaN (the sole missing marker).
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"), Kind("dataset")),
                doc="The array or dataset to modify",
                resolves_component=True,
            ),
            Port(
                "operand",
                BINARY_PORT_KINDS,
                optional=True,
                doc=_OPERAND_DOC,
                resolves_component=True,
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (*self._condition_params(), Parameter("fill", ParamKind.FLOAT))
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """Dataset in -> dataset out, primitive(array) in ->
        primitive(array) out."""
        return (Kind("dataset"), Kind("primitive", "array"))

    def _fill_values(self, v: np.ndarray, mask: np.ndarray) -> np.ndarray:
        fill = self.params["fill"].value
        fill = np.nan if fill is None else fill
        if not np.issubdtype(np.asarray(v).dtype, np.floating) and not (
            np.isfinite(fill) and float(fill) == int(fill)
        ):
            raise evaluation_error(
                self,
                f"cannot fill a {np.asarray(v).dtype} component with "
                f"{fill!r}; set an integral 'fill' value or convert the "
                "data to float first",
            )
        out = np.array(v, copy=True)
        out[mask] = fill
        return out

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            sel, q, mask = self.condition_mask(x, inputs)
            out = self._fill_values(q.value, mask)
            filled = u.Quantity(out, q.unit, dtype=None, copy=False)
            if isinstance(x, Array):
                return Array(filled)
            return x.replace_component(sel, filled)


@register_node(
    family="functions",
    icon="mdi.call-split",
    menu_path=("Functions", "Conditionals", "Replace"),
    name="Replace Where",
)
class ReplaceWhereNode(ConditionalNode):
    """Elementwise select on the target component: ``np.where(cond,
    replacement, x)``.

    The replacement aligns and unit-converts to the target (``x``'s
    tested component) and the output is anchored on ``x``: a
    dataset ``x`` copies through ``finish_binary`` per the Binary
    Function rules (``prepare_binary``); a bare-array ``x`` stays an
    Array regardless of the replacement's own type -- the Binary
    Function "dataset wins the anchor" convention does not apply here.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"), Kind("dataset")),
                doc="The array or dataset to modify",
                resolves_component=True,
            ),
            Port(
                "replacement",
                BINARY_PORT_KINDS,
                doc="Values written where the condition holds",
                resolves_component=True,
            ),
            Port(
                "operand",
                BINARY_PORT_KINDS,
                optional=True,
                doc=_OPERAND_DOC,
                resolves_component=True,
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """Dataset in -> dataset out, primitive(array) in ->
        primitive(array) out."""
        return (Kind("dataset"), Kind("primitive", "array"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            replacement = get_input(self, inputs, "replacement")
            sel, q, mask = self.condition_mask(x, inputs)
            if isinstance(x, Array):
                converted = _operand_onto_array(self, q, replacement, "replacement")
                with np.errstate(all="ignore"):
                    out = np.where(mask, converted.value, q.value)
                return Array(u.Quantity(out, q.unit, dtype=None, copy=False))
            prep = prepare_binary(
                self,
                x,
                replacement,
                rtol=live_rtol(),
                port_a="x",
                port_b="replacement",
                resolved_a=(sel, q),
            )
            target_unit = prep.a_q.unit
            try:
                converted = to_unit(prep.b_q, target_unit)
            except ValidationError as exc:
                raise evaluation_error(
                    self,
                    "replace where: cannot convert the replacement's "
                    f"unit {prep.b_q.unit!r} to the target's "
                    f"{target_unit!r} ({exc})",
                ) from exc
            with np.errstate(all="ignore"):
                out = np.where(mask, converted.value, prep.a_q.value)
            return finish_binary(
                self, prep, u.Quantity(out, target_unit, dtype=None, copy=False)
            )


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.function-variant",
    menu_path=("Functions", "Conditionals", "Apply"),
    name="Apply",
)
class ApplyNode(ConditionalNode):
    """Apply a unary function where the condition holds.

    ``where(cond, f(v), v)`` on the tested component's **raw values,
    unit unchanged** — ``function`` runs on the bare numbers in
    whatever unit the component already carries, and the result keeps
    that same unit (no unit policy, unlike a Unary Function node).

    Parameters (declared)
    ---------------------
    function : CHOICE
        Every Unary Function taking no extra parameters and no bespoke
        unit handling: the param-bearing ones — clip, convert,
        round, ... — are excluded (compose a Unary Function node for
        those), as are the three unit-changing ones — deg2rad, rad2deg,
        unwrap — which don't fit "raw values, unit unchanged" either;
        ``normalize`` has neither restriction and is offered.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"), Kind("dataset")),
                doc="The array or dataset to modify",
                resolves_component=True,
            ),
            Port(
                "operand",
                BINARY_PORT_KINDS,
                optional=True,
                doc=_OPERAND_DOC,
                resolves_component=True,
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._condition_params(),
                Parameter("function", ParamKind.CHOICE, choices=list(_APPLY_FUNCS)),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """Dataset in -> dataset out, primitive(array) in ->
        primitive(array) out."""
        return (Kind("dataset"), Kind("primitive", "array"))

    def _apply_where(self, v: np.ndarray, mask: np.ndarray) -> np.ndarray:
        name = self.params["function"].value
        require(self, bool(name), "no function selected")
        spec = FUNC_REGISTRY.get(str(name))
        with np.errstate(all="ignore"):
            return np.where(mask, spec.func(v), v)

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            sel, q, mask = self.condition_mask(x, inputs)
            out = self._apply_where(q.value, mask)
            applied = u.Quantity(out, q.unit, dtype=None, copy=False)
            if isinstance(x, Array):
                return Array(applied)
            return x.replace_component(sel, applied)
