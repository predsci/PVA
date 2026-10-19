"""Primitive nodes: no-input nodes yielding ``primitive`` payloads.

The Primitives family (SCHEMA, "Graph Schema" > Primitives): Number
(a manual-entry scalar Quantity; Integer, Vector, Integer Vector,
Range and Integer Range are its fixed-shape and integer siblings),
Constant (a curated registry of named physical and mathematical
constants), and Array (one
registered type per numpy array constructor, plus manual entry —
SCHEMA § Naming: the Nodes-menu entry is the specific constructor).
The former File primitive (a bare path handle, fetched via
``psi-data-utils`` when configured) no longer exists as a standalone
node: every Reader node now holds its own path directly
(``base/nodes/readers.py``'s
``_FileSourceMixin`` folds in the old File node's whole
``source``/``path``/``dataset``/``file`` surface).

:class:`ArrayNode` is an unregistered base carrying the shared
machinery (the ``unit`` param, the parameter-reading helpers,
:meth:`ArrayNode.evaluate`); each constructor is a hand-written,
zero-arg-constructible subclass implementing :meth:`ArrayNode._build`
in place of the retired ``constructor`` CHOICE and declaring only the
parameters its own constructor reads.

``ManualArrayNode``'s ``values`` STR is a pick-from-plotter
(``uinput``, ``Parameter(pickable=True)``) target: a picked
``(r, t, p)`` triple writes into it through the standard dirty cycle
(§ Parameter dictionaries).

All evaluation failures raise
`~_pva.base.errors.EvaluationError` carrying the node id; nothing here
touches Qt or disk.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from astropy import constants as astro_const
from astropy import units as u
from sunpy.sun import constants as sun_const

from ...utils.parse import parse_numbers
from ..errors import EvaluationError, ValidationError
from ..params import Parameter, ParameterSet, ParamKind
from ..primitives import Array, Number, TimeStamp, mjd_from_iso
from ..quantity import as_quantity
from ..registries import register_node
from .abc import Kind, PrimitiveNode

__all__ = [
    "CONSTANTS",
    "NumberNode",
    "IntegerNode",
    "DateTimeNode",
    "ConstantNode",
    "VectorNode",
    "IntegerVectorNode",
    "RangeNode",
    "IntegerRangeNode",
    "ArrayNode",
    "ManualArrayNode",
    "ArangeNode",
    "LinspaceNode",
    "LogspaceNode",
    "GeomspaceNode",
    "ZerosNode",
    "OnesNode",
    "EmptyNode",
    "FullNode",
    "RandomNode",
    "EyeNode",
    "IdentityNode",
]


# ---------------------------------------------------------------------------
# Number
# ---------------------------------------------------------------------------


class _ScalarNode(PrimitiveNode):
    """Unregistered base of the manual-entry scalar nodes
    (:class:`NumberNode`, :class:`IntegerNode`): a ``value`` parameter of
    :attr:`value_kind` plus the free ``unit`` STR, emitted as a scalar
    Quantity of :attr:`dtype`."""

    __slots__ = ()

    value_kind: ClassVar[ParamKind]
    value_default: ClassVar[float | int]
    dtype: ClassVar[type]
    blank_message: ClassVar[str] = "value is blank — enter a number"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("value", self.value_kind, self.value_default),
                Parameter("unit", ParamKind.STR, ""),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> Number:
        """Wrap the ``value`` parameter (with its unit) in a Number.

        Raises
        ------
        EvaluationError
            If the value is blank, or the unit is not a recognized
            astropy unit.
        """
        value = self.params["value"]
        if value.is_blank:
            self._fail(self.blank_message)
        unit = value.unit
        if unit is None:
            unit_param = self.params["unit"]
            if not unit_param.is_blank:
                unit = unit_param.value
        try:
            return Number(as_quantity(np.asarray(value.value, dtype=self.dtype), unit))
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)


@register_node(
    family="primitives",
    icon="mdi.numeric",
    menu_path=("Primitives", "Number"),
    name="Number",
)
class NumberNode(_ScalarNode):
    """``[] -> primitive(number)`` — a manual-entry scalar Quantity.

    The single ``value`` parameter is a FLOAT with its unit left open:
    no ``unit_choices`` constraint, so any astropy unit may be attached
    via :meth:`~_pva.base.params.Parameter.set_unit`.  ``unit`` (a free
    STR, mirroring :class:`ArrayNode`'s own ``unit`` param) is a
    fallback applied only while ``value.unit is None`` -- ``set_unit``
    (when ever driven) always wins.  With neither set the result is
    dimensionless.
    """

    __slots__ = ()

    value_kind = ParamKind.FLOAT
    value_default = 0.0
    dtype = np.float64


@register_node(
    family="primitives",
    icon="mdi.numeric-1-box-outline",
    menu_path=("Primitives", "Integer"),
    name="Integer",
)
class IntegerNode(_ScalarNode):
    """``[] -> primitive(number)`` — a manual-entry integer scalar.

    Like :class:`NumberNode`, but ``value`` is an INT and the emitted
    Quantity holds an ``int64``.
    """

    __slots__ = ()

    value_kind = ParamKind.INT
    value_default = 0
    dtype = np.int64
    blank_message = "value is blank — enter an integer"


# ---------------------------------------------------------------------------
# DateTime
# ---------------------------------------------------------------------------


@register_node(
    family="primitives",
    icon="mdi.calendar-clock",
    menu_path=("Primitives", "DateTime"),
    name="DateTime",
)
class DateTimeNode(PrimitiveNode):
    """``[] -> primitive(time)`` -- the DateTime controller (SCHEMA,
    "directory sets"): a manual-entry point in time, wrapped as a
    `~_pva.base.primitives.TimeStamp` with no originating sequence
    (``index=None``) -- feeds Read's ``time`` drive port or a Tracer's
    ``time`` (value mode)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("value", ParamKind.DATETIME, ""),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "time")

    def evaluate(self, inputs: dict[str, object]) -> TimeStamp:
        """Wrap ``value`` in a `TimeStamp`.

        Raises
        ------
        EvaluationError
            If ``value`` is blank.
        """
        value = self.params["value"]
        if value.is_blank:
            self._fail("value is blank — enter a date/time")
        return TimeStamp(index=None, mjd=mjd_from_iso(value.value))


# ---------------------------------------------------------------------------
# Constant
# ---------------------------------------------------------------------------

#: The curated constants table: name -> scalar Quantity.  Entries are
#: added declaratively; the node's CHOICE domain is this dict's keys.
CONSTANTS: dict[str, u.Quantity] = {
    # numpy — mathematical, dimensionless
    "pi": u.Quantity(np.pi),
    "e": u.Quantity(np.e),
    "euler_gamma": u.Quantity(np.euler_gamma),
    # astropy.constants — physical, SI
    "c": u.Quantity(astro_const.c),
    "G": u.Quantity(astro_const.G),
    "M_sun": u.Quantity(astro_const.M_sun),
    "R_sun": u.Quantity(astro_const.R_sun),
    "au": u.Quantity(astro_const.au),
    "k_B": u.Quantity(astro_const.k_B),
    # sunpy.sun.constants — solar
    "sidereal_rotation_rate": u.Quantity(sun_const.sidereal_rotation_rate),
    "mean_synodic_period": u.Quantity(sun_const.mean_synodic_period),
}


@register_node(
    family="primitives",
    icon="mdi.pi",
    menu_path=("Primitives", "Constant"),
    name="Constant",
)
class ConstantNode(PrimitiveNode):
    """``[] -> primitive(number)`` — a named constant from :data:`CONSTANTS`.

    The ``constant`` CHOICE spans numpy's mathematical constants,
    ``astropy.constants``, and ``sunpy.sun.constants``; each entry
    yields a `~_pva.base.primitives.Number` carrying its proper
    unit.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "constant",
                    ParamKind.CHOICE,
                    "pi",
                    choices=tuple(CONSTANTS),
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> Number:
        """Look the chosen constant up in :data:`CONSTANTS`.

        Raises
        ------
        EvaluationError
            If no constant is chosen.
        """
        choice = self.params["constant"]
        if choice.is_blank:
            self._fail("no constant chosen")
        return Number(CONSTANTS[choice.value])


# ---------------------------------------------------------------------------
# Vector / Range (controller primitives, SCHEMA § parameter ports)
# ---------------------------------------------------------------------------


class _ArrayPrimitive(PrimitiveNode):
    """Unregistered base of the manual-entry fixed-length array nodes
    (pair and triple): a ``value`` parameter plus the free ``unit`` STR,
    emitted as an Array of :attr:`dtype`."""

    __slots__ = ()

    dtype: ClassVar[type]
    blank_message: ClassVar[str]

    def declare_value(self) -> Parameter:
        raise NotImplementedError

    def declare_params(self) -> ParameterSet:
        return ParameterSet((self.declare_value(), Parameter("unit", ParamKind.STR, "")))

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        """Wrap ``value`` (with ``unit`` when non-blank) in an Array.

        Raises
        ------
        EvaluationError
            If ``value`` is blank, or ``unit`` is not a recognized
            astropy unit.
        """
        value = self.params["value"]
        if value.is_blank:
            self._fail(self.blank_message)
        unit = self.params["unit"]
        try:
            quantity = as_quantity(
                np.asarray(value.value, dtype=self.dtype),
                None if unit.is_blank else unit.value,
            )
            return Array(quantity)
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)


@register_node(
    family="primitives",
    icon="mdi.axis-arrow",
    menu_path=("Primitives", "Vector"),
    name="Vector",
)
class VectorNode(_ArrayPrimitive):
    """``[] -> primitive(array)`` — a manual-entry 3-component vector,
    shaped to drive a VECTOR drive port (SCHEMA § parameter ports).

    ``value`` is a plain Cartesian x/y/z VECTOR (default ``(0, 0, 0)``,
    no ``pickable`` affordance -- a typed constant, not a picked
    point); ``unit`` (a free STR, blank means dimensionless) attaches
    to the emitted array as a whole.
    """

    __slots__ = ()

    dtype = np.float64
    blank_message = "value is blank — enter a vector"

    def declare_value(self) -> Parameter:
        return Parameter(
            "value",
            ParamKind.VECTOR,
            (0.0, 0.0, 0.0),
            length=3,
            component_labels=("x", "y", "z"),
        )


@register_node(
    family="primitives",
    icon="mdi.axis-arrow-lock",
    menu_path=("Primitives", "Integer Vector"),
    name="Integer Vector",
)
class IntegerVectorNode(_ArrayPrimitive):
    """``[] -> primitive(array)`` — a manual-entry 3-component integer
    vector (an index triple), shaped to drive a VECTOR or INTVECTOR
    drive port.

    ``value`` is an INTVECTOR labeled i/j/k (default ``(0, 0, 0)``) and
    the emitted array holds ``int64``; ``unit`` (a free STR, blank means
    dimensionless) attaches to the array as a whole.
    """

    __slots__ = ()

    dtype = np.int64
    blank_message = "value is blank — enter an integer vector"

    def declare_value(self) -> Parameter:
        return Parameter(
            "value",
            ParamKind.INTVECTOR,
            (0, 0, 0),
            length=3,
            component_labels=("i", "j", "k"),
        )


@register_node(
    family="primitives",
    icon="mdi.arrow-expand-horizontal",
    menu_path=("Primitives", "Range"),
    name="Range",
)
class RangeNode(_ArrayPrimitive):
    """``[] -> primitive(array)`` — a manual-entry ``(lo, hi)`` pair,
    shaped to drive a RANGE/INTRANGE drive port (SCHEMA § parameter
    ports).

    ``value`` is a RANGE (default ``(0, 1)``); ``unit`` (a free STR,
    blank means dimensionless) attaches to the emitted 2-element array
    as a whole.
    """

    __slots__ = ()

    dtype = np.float64
    blank_message = "value is blank — enter a (lo, hi) range"

    def declare_value(self) -> Parameter:
        return Parameter("value", ParamKind.RANGE, (0.0, 1.0))


@register_node(
    family="primitives",
    icon="mdi.arrow-left-right-bold",
    menu_path=("Primitives", "Integer Range"),
    name="Integer Range",
)
class IntegerRangeNode(_ArrayPrimitive):
    """``[] -> primitive(array)`` — a manual-entry integer ``(lo, hi)``
    pair, shaped to drive a RANGE/INTRANGE drive port.

    ``value`` is an INTRANGE (default ``(0, 1)``) and the emitted array
    holds ``int64``; ``unit`` (a free STR, blank means dimensionless)
    attaches to the array as a whole.
    """

    __slots__ = ()

    dtype = np.int64
    blank_message = "value is blank — enter an integer (lo, hi) range"

    def declare_value(self) -> Parameter:
        return Parameter("value", ParamKind.INTRANGE, (0, 1))


# ---------------------------------------------------------------------------
# Array
# ---------------------------------------------------------------------------


def _int_if_whole(value: float) -> int | float:
    """Return ``value`` as an int when it is whole, else unchanged.

    ``arange`` over whole endpoints yields an integer array this way —
    integers stay integers (SCHEMA, "Numeric conventions"); a
    fractional endpoint keeps the call in float space.
    """
    return int(value) if float(value).is_integer() else value


class ArrayNode(PrimitiveNode):
    """Unregistered base: ``[] -> primitive(array)`` — a bare Quantity
    array, no mesh semantics.

    Every SCHEMA node tree entry under Primitives > Array is a
    hand-written, zero-arg-constructible subclass implementing
    :meth:`_build` (in place of the retired ``constructor`` CHOICE) and
    declaring only the parameters its own builder reads on top of
    :meth:`_base_params`:

    - :class:`ManualArrayNode` (``Array``) — ``values``, a
      comma/space-separated float list;
    - :class:`ArangeNode` — ``start`` (default 0) / ``stop`` / ``step``
      (default 1); whole-valued endpoints yield an integer array;
    - :class:`LinspaceNode` / :class:`LogspaceNode` /
      :class:`GeomspaceNode` — ``start`` / ``stop`` / ``num``
      (default 50);
    - :class:`ZerosNode` / :class:`OnesNode` / :class:`EmptyNode` —
      ``num`` elements (1-D); :class:`FullNode` additionally takes
      ``fill_value``;
    - :class:`EyeNode` / :class:`IdentityNode` — ``n`` rows.

    A non-blank ``unit`` string (shared by every subclass) attaches
    that astropy unit to the result; blank means dimensionless.
    """

    __slots__ = ()

    @staticmethod
    def _base_params() -> tuple[Parameter, ...]:
        """The params every Array node declares."""
        return (Parameter("unit", ParamKind.STR, ""),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._base_params())

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def _build(self) -> np.ndarray:
        """Build the raw array (before the ``unit`` parameter is
        applied).  Overridden per subclass."""
        raise NotImplementedError

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> Array:
        """Build the array via :meth:`_build`, then apply the unit.

        Raises
        ------
        EvaluationError
            On an unparsable manual string, a missing required
            parameter, a non-positive or non-integer count, an invalid
            unit, or any numpy-level construction failure.
        """
        try:
            data = self._build()
        except EvaluationError:
            raise
        except Exception as exc:  # numpy-level failures, precise message
            self._fail(f"construction failed: {exc}", cause=exc)
        unit = self.params["unit"]
        try:
            quantity = as_quantity(data, None if unit.is_blank else unit.value)
            return Array(quantity)
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)

    # -- parameter access --------------------------------------------------

    def _float(self, name: str, *, default: float) -> float:
        param = self.params[name]
        return default if param.is_blank else param.value

    def _require_float(self, name: str, constructor: str) -> float:
        param = self.params[name]
        if param.is_blank:
            self._fail(f"{constructor} requires {name!r}")
        return param.value

    def _count(self, name: str, constructor: str, *, default: int | None = None) -> int:
        """A positive count read from INT parameter ``name``."""
        param = self.params[name]
        if param.is_blank:
            if default is None:
                self._fail(f"{constructor} requires {name!r}")
            return default
        count = param.value
        if count <= 0:
            self._fail(f"{constructor} requires {name!r} > 0; got {count}")
        return count

    def _n(self, constructor: str) -> int:
        param = self.params["n"]
        if param.is_blank:
            self._fail(f"{constructor} requires 'n'")
        if param.value < 1:
            self._fail(f"{constructor} requires n >= 1; got {param.value}")
        return param.value


# ---------------------------------------------------------------------------
# Hand-written per-constructor subclasses
# ---------------------------------------------------------------------------

_ARRAY_ICON = "mdi.code-brackets"
_ARRAY_MENU_PATH = ("Primitives", "Array")


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Array",
)
class ManualArrayNode(ArrayNode):
    """``manual`` — ``values``, a comma/space-separated float list."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("values", ParamKind.STR, "", pickable=True),
            )
        )

    def _build(self) -> np.ndarray:
        values = self.params["values"]
        if values.is_blank:
            self._fail(
                "manual entry requires 'values' — a comma/space-separated "
                "list of floats"
            )
        try:
            return parse_numbers(values.value)
        except ValueError as exc:
            self._fail(str(exc), cause=exc)


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Arange",
)
class ArangeNode(ArrayNode):
    """``arange`` — ``start`` (default 0) / ``stop`` / ``step`` (default
    1); whole-valued endpoints yield an integer array."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("start", ParamKind.FLOAT),
                Parameter("stop", ParamKind.FLOAT),
                Parameter("step", ParamKind.FLOAT),
            )
        )

    def _build(self) -> np.ndarray:
        start = self._float("start", default=0.0)
        stop = self._require_float("stop", "arange")
        step = self._float("step", default=1.0)
        return np.arange(_int_if_whole(start), _int_if_whole(stop), _int_if_whole(step))


class _SpanArrayNode(ArrayNode):
    """Shared params for the ``linspace`` / ``logspace`` / ``geomspace``
    trio: ``start`` / ``stop`` / ``num`` (default 50)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("start", ParamKind.FLOAT),
                Parameter("stop", ParamKind.FLOAT),
                Parameter("num", ParamKind.INT),
            )
        )

    def _span(self, constructor: str) -> tuple[float, float, int]:
        """The (start, stop, num) triple every span constructor reads."""
        return (
            self._require_float("start", constructor),
            self._require_float("stop", constructor),
            self._count("num", constructor, default=50),
        )


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Linspace",
)
class LinspaceNode(_SpanArrayNode):
    """``linspace`` — ``num`` evenly spaced points from ``start`` to
    ``stop`` (inclusive)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.linspace(*self._span("linspace"))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Logspace",
)
class LogspaceNode(_SpanArrayNode):
    """``logspace`` — ``num`` points evenly spaced on a log10 scale from
    ``10**start`` to ``10**stop``."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.logspace(*self._span("logspace"))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Geomspace",
)
class GeomspaceNode(_SpanArrayNode):
    """``geomspace`` — ``num`` points evenly spaced on a geometric
    (log) scale from ``start`` to ``stop`` (same sign, nonzero)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.geomspace(*self._span("geomspace"))


class _CountArrayNode(ArrayNode):
    """Shared params for the ``zeros`` / ``ones`` / ``empty`` trio (and
    ``full``, which adds ``fill_value``): ``num`` elements (1-D)."""

    __slots__ = ()

    @staticmethod
    def _count_params() -> tuple[Parameter, ...]:
        return (Parameter("num", ParamKind.INT),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet((*self._base_params(), *self._count_params()))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Zeros",
)
class ZerosNode(_CountArrayNode):
    """``zeros`` — ``num`` zeros (1-D)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.zeros(self._count("num", "zeros"))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Ones",
)
class OnesNode(_CountArrayNode):
    """``ones`` — ``num`` ones (1-D)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.ones(self._count("num", "ones"))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Empty",
)
class EmptyNode(_CountArrayNode):
    """``empty`` — ``num`` uninitialized elements (1-D)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.empty(self._count("num", "empty"))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Full",
)
class FullNode(_CountArrayNode):
    """``full`` — ``num`` elements filled with ``fill_value`` (1-D)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                *self._count_params(),
                Parameter("fill_value", ParamKind.FLOAT),
            )
        )

    def _build(self) -> np.ndarray:
        return np.full(
            self._count("num", "full"),
            self._require_float("fill_value", "full"),
        )


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Random",
)
class RandomNode(_CountArrayNode):
    """``random`` — ``num`` samples (1-D) from a uniform or normal
    distribution (numpy's ``Generator.uniform`` / ``Generator.normal``).

    ``distribution`` selects ``uniform`` (``low``/``high``, default
    ``[0, 1)``) or ``normal`` (``mean``/``std``); ``seed`` fixes the
    generator (Rule 7: identical seed + parameters reproduce
    identically). A blank ``seed`` draws fresh OS entropy each
    evaluation — the one primitive node whose output is deliberately
    non-deterministic unseeded.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                *self._count_params(),
                Parameter(
                    "distribution",
                    ParamKind.CHOICE,
                    "uniform",
                    choices=["uniform", "normal"],
                ),
                Parameter("low", ParamKind.FLOAT, 0.0),
                Parameter("high", ParamKind.FLOAT, 1.0),
                Parameter("mean", ParamKind.FLOAT, 0.0),
                Parameter("std", ParamKind.FLOAT, 1.0, minimum=0.0),
                Parameter("seed", ParamKind.INT, None),
            )
        )

    def visible_params(self) -> tuple[str, ...]:
        """``low``/``high`` show for ``uniform``, ``mean``/``std`` for
        ``normal``; every other declared param is always visible."""
        hidden = (
            ("mean", "std")
            if self.params["distribution"].value == "uniform"
            else ("low", "high")
        )
        return tuple(p.name for p in self.params.declared if p.name not in hidden)

    def _build(self) -> np.ndarray:
        num = self._count("num", "random")
        rng = np.random.default_rng(
            None if self.params["seed"].is_blank else self.params["seed"].value
        )
        distribution = self.params["distribution"].value
        if distribution == "normal":
            mean = self._float("mean", default=0.0)
            std = self._float("std", default=1.0)
            return rng.normal(mean, std, num)
        low = self._float("low", default=0.0)
        high = self._float("high", default=1.0)
        if high <= low:
            self._fail(
                f"random (uniform) requires high > low; got low={low!r}, high={high!r}"
            )
        return rng.uniform(low, high, num)


class _NArrayNode(ArrayNode):
    """Shared params for the ``eye`` / ``identity`` pair: ``n`` rows."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet((*self._base_params(), Parameter("n", ParamKind.INT)))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Eye",
)
class EyeNode(_NArrayNode):
    """``eye`` — an ``n`` x ``n`` identity matrix (numpy's ``eye``)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.eye(self._n("eye"))


@register_node(
    family="primitives",
    icon=_ARRAY_ICON,
    menu_path=_ARRAY_MENU_PATH,
    name="Identity",
)
class IdentityNode(_NArrayNode):
    """``identity`` — an ``n`` x ``n`` identity matrix (numpy's
    ``identity``)."""

    __slots__ = ()

    def _build(self) -> np.ndarray:
        return np.identity(self._n("identity"))
