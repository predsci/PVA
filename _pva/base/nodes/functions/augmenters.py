"""Augmenters: structural array manipulation.

``[a, b?: array] -> array`` (SCHEMA, Functions > Augmenters) —
array-level only: datasets keep the canonical rank-3 form, so
structural ops apply to bare arrays (Extract first).  One registered
type per function (SCHEMA § Naming): :class:`AugmenterNode` is an
unregistered base carrying the shared evaluate pipeline (guard + the
``a``-port type check + wrapping the result back into an `Array`); ports
*and* params differ enough across the eleven functions that every
subclass is hand-written — no factory here — and each pins the
class-var ``_FUNCTION`` (in place of the retired ``function`` CHOICE)
and implements :meth:`~AugmenterNode._apply`: no name-dispatch
ladder remains on the base.

Parameter convention (documented design choice)
-----------------------------------------------
Each subclass declares only the parameters (and, for Concatenate/Stack,
the ``b`` port) its own function reads:

- ``axis`` INT — concatenate / stack (default 0), repeat / flip / roll
  (blank = flattened / all-axes numpy default).
- ``repeats`` INT — repeat.
- ``shift`` INT — roll.
- ``source`` / ``destination`` INT — moveaxis.
- ``shape`` STR — reshape: comma-separated ints (``-1`` allowed), e.g.
  ``"2,-1"``.
- ``reps`` STR — tile: comma-separated ints, e.g. ``"2,3"``.
- ``axes`` STR — transpose: comma-separated permutation (blank =
  reverse all axes).
- ``pad_width`` STR — pad: ``"n"`` (all sides), ``"before,after"``
  (all axes), or per-axis pairs joined by ``;`` (``"1,1;0,2"``).
- ``pad_value`` FLOAT — pad: constant fill; blank = NaN (float data
  only — set an integral value for integer arrays).

The join ops (Concatenate, Stack) are the only two that declare the
optional ``b`` port at all (required by use — evaluate errors without
it) and convert ``b`` to ``a``'s unit; every other function is unary on
``a`` and has no ``b`` port to ignore.  The output unit is ``a``'s.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from typing import ClassVar

import numpy as np
from astropy import units as u

from ...errors import ValidationError
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array
from ...quantity import to_unit
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require
from .registry_entries import AUGMENTERS

_ICON = "mdi.shape-plus"
_MENU_PATH = ("Functions", "Augmenters")

#: The accepted kinds of an Augmenter port (a boolean-dtype array is
#: just data here — flipping or tiling one is legal).
_ARRAY_KINDS: tuple[Kind, ...] = (Kind("primitive", "array"),)


class AugmenterNode(FunctionNode):
    """Unregistered base: structural array manipulation (see the module
    docstring for the per-function parameter convention).  Every SCHEMA
    node tree entry under Functions > Augmenters is a hand-written,
    zero-arg-constructible subclass pinning the class-var
    :attr:`_FUNCTION` and implementing :meth:`_apply`; the shared
    evaluate pipeline (guard + the ``a``-port type check + wrapping)
    and the param-parsing helpers stay here."""

    __slots__ = ()

    #: The pinned function name; set per subclass, never on this base.
    _FUNCTION: ClassVar[str] = ""

    @property
    def function(self) -> str:
        """The pinned function name (SCHEMA § Naming)."""
        return type(self)._FUNCTION

    def declare_ports(self) -> Iterable[Port]:
        """Default: the unary ``a`` port only.  Concatenate/Stack are
        the sole subclasses that add ``b``."""
        return (Port("a", _ARRAY_KINDS, doc="The array to rearrange"),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    # -- param parsing (shared by more than one hook) -----------------------

    def _parse_ints(self, text: str, what: str) -> tuple[int, ...]:
        try:
            items = tuple(int(part) for part in text.split(",") if part.strip() != "")
        except ValueError as exc:
            raise evaluation_error(
                self, f"{what}: cannot parse {text!r} as comma-separated ints"
            ) from exc
        require(self, len(items) > 0, f"{what}: no values in {text!r}")
        return items

    def _required(self, name: str) -> object:
        value = self.params[name].value
        require(
            self,
            value is not None and value != "",
            f"{self.function} requires the {name!r} parameter",
        )
        return value

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            a = get_input(self, inputs, "a")
            if not isinstance(a, Array):
                raise evaluation_error(
                    self,
                    f"port 'a' requires a primitive array; got {type(a).__name__}",
                )
            return Array(self._apply(a.quantity, inputs))

    @abstractmethod
    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        """Apply this node's function to ``a``'s quantity.

        ``inputs`` carries the raw payload dict so the join ops
        (Concatenate/Stack) can read ``b``; every other subclass
        ignores it.  Overridden per subclass -- no name-dispatch
        ladder remains on the base.
        """


class _JoinAugmenterBase(AugmenterNode):
    """Shared ports/params/validation for Concatenate and Stack: the
    only two subclasses that declare the ``b`` port at all."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        # Required by use (evaluate errors without it) -- declared
        # non-optional so the UI/validation treat it as such, unlike
        # every other Augmenter's unary ``a`` port.
        return (
            Port("a", _ARRAY_KINDS, doc="First array to join"),
            Port("b", _ARRAY_KINDS, doc="Second array to join"),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("axis", ParamKind.INT),))

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        b = inputs.get("b")
        require(
            self, b is not None, f"{self.function} joins two arrays; connect port 'b'"
        )
        if not isinstance(b, Array):
            raise evaluation_error(
                self,
                f"port 'b' requires a primitive array; got {type(b).__name__}",
            )
        try:
            qb = to_unit(b.quantity, q.unit)
        except ValidationError as exc:
            raise evaluation_error(
                self,
                f"{self.function}: cannot convert 'b' from "
                f"{b.quantity.unit!r} to 'a''s unit {q.unit!r}",
            ) from exc
        axis = self.params["axis"].value
        axis = 0 if axis is None else axis
        out = self._join_op(q.value, qb.value, axis)
        return u.Quantity(out, q.unit, dtype=None, copy=False)

    @abstractmethod
    def _join_op(self, va: np.ndarray, vb: np.ndarray, axis: int) -> np.ndarray:
        """The numpy join call (``concatenate`` vs. ``stack``)."""


# ---------------------------------------------------------------------------
# Hand-written subclasses: all eleven (ports and/or params differ)
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Concatenate",
)
class ConcatenateNode(_JoinAugmenterBase):
    """``concatenate`` — join ``a`` and ``b`` along ``axis`` (default 0)."""

    __slots__ = ()

    _FUNCTION = "concatenate"

    def _join_op(self, va: np.ndarray, vb: np.ndarray, axis: int) -> np.ndarray:
        return np.concatenate([va, vb], axis=axis)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Stack",
)
class StackNode(_JoinAugmenterBase):
    """``stack`` — stack ``a`` and ``b`` along a new ``axis`` (default 0)."""

    __slots__ = ()

    _FUNCTION = "stack"

    def _join_op(self, va: np.ndarray, vb: np.ndarray, axis: int) -> np.ndarray:
        return np.stack([va, vb], axis=axis)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Repeat",
)
class RepeatNode(AugmenterNode):
    """``repeat`` — repeat each element ``repeats`` times along ``axis``
    (blank axis = flattened, the numpy default)."""

    __slots__ = ()

    _FUNCTION = "repeat"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("axis", ParamKind.INT),
                Parameter("repeats", ParamKind.INT, minimum=0),
            )
        )

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        repeats = self._required("repeats")
        out = np.repeat(q.value, repeats, axis=self.params["axis"].value)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Roll",
)
class RollNode(AugmenterNode):
    """``roll`` — cyclically shift elements by ``shift`` along ``axis``
    (blank axis = the flattened array, the numpy default)."""

    __slots__ = ()

    _FUNCTION = "roll"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("axis", ParamKind.INT),
                Parameter("shift", ParamKind.INT),
            )
        )

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        shift = self._required("shift")
        out = np.roll(q.value, shift, axis=self.params["axis"].value)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Flip",
)
class FlipNode(AugmenterNode):
    """``flip`` — reverse element order along ``axis`` (blank = every
    axis, the numpy default)."""

    __slots__ = ()

    _FUNCTION = "flip"

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("axis", ParamKind.INT),))

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        out = np.flip(q.value, axis=self.params["axis"].value)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Move Axis",
)
class MoveAxisNode(AugmenterNode):
    """``moveaxis`` — move axis ``source`` to position ``destination``."""

    __slots__ = ()

    _FUNCTION = "moveaxis"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("source", ParamKind.INT),
                Parameter("destination", ParamKind.INT),
            )
        )

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        source = self._required("source")
        destination = self._required("destination")
        out = np.moveaxis(q.value, source, destination)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Reshape",
)
class ReshapeNode(AugmenterNode):
    """``reshape`` — ``shape``: comma-separated ints (``-1`` allowed),
    e.g. ``"2,-1"``."""

    __slots__ = ()

    _FUNCTION = "reshape"

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("shape", ParamKind.STR),))

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        shape = self._parse_ints(str(self._required("shape")), "shape")
        out = np.reshape(q.value, shape)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Tile",
)
class TileNode(AugmenterNode):
    """``tile`` — ``reps``: comma-separated ints, e.g. ``"2,3"``."""

    __slots__ = ()

    _FUNCTION = "tile"

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("reps", ParamKind.STR),))

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        reps = self._parse_ints(str(self._required("reps")), "reps")
        out = np.tile(q.value, reps)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Transpose",
)
class TransposeNode(AugmenterNode):
    """``transpose`` — ``axes``: comma-separated permutation (blank =
    reverse all axes, the numpy default)."""

    __slots__ = ()

    _FUNCTION = "transpose"

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("axes", ParamKind.STR),))

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        axes_text = self.params["axes"].value
        axes = self._parse_ints(axes_text, "axes") if axes_text else None
        out = np.transpose(q.value, axes)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Pad",
)
class PadNode(AugmenterNode):
    """``pad`` — ``pad_width``: ``"n"`` (all sides), ``"before,after"``
    (all axes), or per-axis pairs joined by ``;`` (``"1,1;0,2"``);
    ``pad_value``: constant fill, blank = NaN (float data only)."""

    __slots__ = ()

    _FUNCTION = "pad"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("pad_width", ParamKind.STR),
                Parameter("pad_value", ParamKind.FLOAT),
            )
        )

    def _pad_width(
        self, text: str, ndim: int
    ) -> int | tuple[int, int] | list[tuple[int, int]]:
        if ";" in text:
            pairs = []
            for part in text.split(";"):
                pair = self._parse_ints(part, "pad_width")
                require(
                    self,
                    len(pair) == 2,
                    f"pad_width: each ';'-separated entry needs exactly "
                    f"(before, after); got {part!r}",
                )
                pairs.append((pair[0], pair[1]))
            require(
                self,
                len(pairs) == ndim,
                f"pad_width: {len(pairs)} per-axis pairs for a {ndim}-D array",
            )
            return pairs
        items = self._parse_ints(text, "pad_width")
        if len(items) == 1:
            return items[0]
        require(
            self,
            len(items) == 2,
            f"pad_width: expected 'n' or 'before,after'; got {text!r}",
        )
        return (items[0], items[1])

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        v = q.value
        width = self._pad_width(str(self._required("pad_width")), v.ndim)
        value = self.params["pad_value"].value
        value = np.nan if value is None else value
        if not np.issubdtype(v.dtype, np.floating) and not (
            np.isfinite(value) and float(value) == int(value)
        ):
            raise evaluation_error(
                self,
                f"cannot pad a {v.dtype} array with {value!r}; set an "
                "integral 'pad_value' or convert the data to float first",
            )
        out = np.pad(v, width, mode="constant", constant_values=value)
        return u.Quantity(out, q.unit, dtype=None, copy=False)


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=_MENU_PATH,
    name="Ravel",
)
class RavelNode(AugmenterNode):
    """``ravel`` — flatten to 1-D; no parameters."""

    __slots__ = ()

    _FUNCTION = "ravel"

    def _apply(self, q: u.Quantity, inputs: dict[str, object]) -> u.Quantity:
        return u.Quantity(np.ravel(q.value), q.unit, dtype=None, copy=False)


_HAND_WRITTEN: tuple[type[AugmenterNode], ...] = (
    ConcatenateNode,
    StackNode,
    RepeatNode,
    RollNode,
    FlipNode,
    MoveAxisNode,
    ReshapeNode,
    TileNode,
    TransposeNode,
    PadNode,
    RavelNode,
)

__all__ = [
    "AugmenterNode",
    "ConcatenateNode",
    "StackNode",
    "RepeatNode",
    "RollNode",
    "FlipNode",
    "MoveAxisNode",
    "ReshapeNode",
    "TileNode",
    "TransposeNode",
    "PadNode",
    "RavelNode",
]

# Sanity: every AUGMENTERS entry has exactly one hand-written subclass
# above -- derived from the registered subclasses' own `_FUNCTION`,
# not a hand-copied literal set that could drift from AUGMENTERS.
assert {cls._FUNCTION for cls in _HAND_WRITTEN} == set(AUGMENTERS)
