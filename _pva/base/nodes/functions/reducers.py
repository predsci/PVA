"""Reducers: aggregate along an axis.

``[x: array|dataset] -> array|dataset|number`` (SCHEMA, Functions >
Reducers).  One registered type per function (SCHEMA § Naming):
:class:`ReducerNode` is an unregistered base carrying the whole
evaluate pipeline, and every entry in
:data:`~_pva.base.nodes.functions.registry_entries.REDUCERS`
registers its own subclass pinning the class-var ``_FUNCTION`` in
place of the retired ``function`` CHOICE.

- ``nan_safe`` BOOL selects the registered nan-variant; ``percentile``
  additionally reads the ``q`` parameter (hand-written; every other
  entry is factory-built).
- ``axis`` CHOICE: ``'r'`` / ``'theta'`` / ``'phi'`` on datasets, a
  numeric index (as a string choice) on bare arrays, or ``'all'`` for a
  full reduction.
- On datasets **keepdims is forced**: the reduced axis becomes size 1
  and its scale is replaced by the scale's mean (a size-1
  representative coordinate); rank stays 3.  Reducing ``'all'`` yields
  a ``primitive(number)`` (scalar-variant grids and single-value
  stacks only — Extract a vector component first).
- A NaN-masked reduce (excluding elements) composes upstream: Replace
  the elements to skip with NaN (Functions > Conditionals) and set
  ``nan_safe`` here — the existing NaN-safe reducer variants serve
  what a mask port used to.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import ClassVar

import numpy as np
from astropy import units as u

from ...dataset import AXIS_NAMES, GridDataset, StackDataset
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array, Number
from ...registries import FUNC_REGISTRY, FuncSpec, register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import (
    default_component,
    default_components,
    evaluation_error,
    get_input,
    grid_value_key,
    guard,
    make_function_nodes,
    require,
)
from .registry_entries import ARRAY_AXIS_CHOICES, REDUCERS

_ICON = "mdi.sigma"

_D = u.dimensionless_unscaled

#: The axis CHOICE domain: 'all', the dataset axis names, and the shared
#: numeric-index vocabulary for bare arrays.
AXIS_CHOICES: tuple[str, ...] = ("all", *AXIS_NAMES, *ARRAY_AXIS_CHOICES)


class ReducerNode(FunctionNode):
    """Unregistered base: aggregate along an axis (see the module
    docstring).  Every SCHEMA node tree entry under Functions > Reducers
    is a zero-arg-constructible subclass pinning the class-var
    :attr:`_FUNCTION`; the shared evaluate pipeline stays here.

    Parameters (declared, shared by every subclass)
    -------------------------------------------------
    axis : CHOICE over `AXIS_CHOICES` (default ``'all'``)
    nan_safe : BOOL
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
                "x",
                (Kind("primitive", "array"), Kind("dataset")),
                doc="The array or dataset to reduce",
            ),
        )

    @staticmethod
    def _base_params() -> tuple[Parameter, ...]:
        """The params every Reducer node declares."""
        return (
            Parameter("axis", ParamKind.CHOICE, "all", choices=list(AXIS_CHOICES)),
            Parameter("nan_safe", ParamKind.BOOL, False),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._base_params())

    def output_kind(self) -> Kind:
        """Data-dependent (dataset | array | number); the broadest."""
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """The precise kind is input- and axis-dependent (a
        dataset/array, or a primitive(number) on a full ``'all'``
        reduction); Rule 1 accepts an edge when any candidate matches
        the destination port."""
        return (
            Kind("dataset"),
            Kind("primitive", "array"),
            Kind("primitive", "number"),
        )

    # -- helpers -----------------------------------------------------------

    def _out_unit(self, name: str, unit: u.UnitBase) -> u.UnitBase:
        """The reducer's output unit, via the registered unit policy
        -- ``prod`` additionally requires dimensionless values,
        a domain check the registered ``dimensionless`` policy does not
        itself make (it unconditionally returns bare)."""
        if name == "prod":
            require(
                self,
                u.Unit(unit).is_equivalent(_D),
                f"prod requires dimensionless values; got unit {unit!r}",
            )
        return FUNC_REGISTRY.get(name).unit_policy((unit,))

    def _reduce_func(self, spec: FuncSpec) -> Callable[..., np.ndarray]:
        """The callable to run: the nan-variant under nan_safe, else the
        plain one."""
        if bool(self.params["nan_safe"].value):
            require(
                self,
                spec.nan_variant is not None,
                f"{spec.name} has no nan-safe variant",
            )
            return spec.nan_variant
        return spec.func

    def _reduce_kwargs(self) -> dict[str, object]:
        """Extra keyword arguments this reducer's numpy call needs
        beyond ``v``/``axis``/``keepdims`` -- empty on the base;
        :class:`PercentileNode` overrides this to add ``q``."""
        return {}

    def _call(
        self,
        func: Callable[..., np.ndarray],
        v: np.ndarray,
        axis: int | None,
        keepdims: bool,
    ) -> np.ndarray:
        with np.errstate(all="ignore"):
            return func(v, axis=axis, keepdims=keepdims, **self._reduce_kwargs())

    def _axis_choice(self) -> str:
        value = self.params["axis"].value
        require(self, bool(value), "no axis selected")
        return str(value)

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            name = self.function
            spec = FUNC_REGISTRY.get(name)
            func = self._reduce_func(spec)
            axis = self._axis_choice()
            if isinstance(x, Array):
                return self._reduce_array(x, name, func, axis)
            if isinstance(x, GridDataset):
                return self._reduce_grid(x, name, func, axis)
            if isinstance(x, StackDataset):
                return self._reduce_stack(x, name, func, axis)
            raise evaluation_error(
                self,
                f"expected a primitive array or dataset; got {type(x).__name__}",
            )

    def _reduce_array(
        self,
        x: Array,
        name: str,
        func: Callable[..., np.ndarray],
        axis: str,
    ) -> Array | Number:
        v = x.quantity.value
        unit = self._out_unit(name, x.quantity.unit)
        if axis == "all":
            out = self._call(func, v, None, False)
            return Number(u.Quantity(out, unit))
        require(
            self,
            axis not in AXIS_NAMES,
            f"axis {axis!r} names a dataset axis; a bare array takes a "
            "numeric axis index (or 'all')",
        )
        ax = int(axis)
        require(
            self,
            ax < x.ndim,
            f"axis {ax} out of range for a {x.ndim}-D array",
        )
        out = self._call(func, v, ax, False)
        if np.ndim(out) == 0:
            return Number(u.Quantity(out, unit))
        return Array(u.Quantity(out, unit, dtype=None, copy=False))

    def _reduce_grid(
        self,
        x: GridDataset,
        name: str,
        func: Callable[..., np.ndarray],
        axis: str,
    ) -> GridDataset | Number:
        targets = default_components(self, x)
        if axis == "all":
            require(
                self,
                len(targets) == 1,
                "several value arrays cannot yield one Number; Extract "
                "a component first",
            )
            q = x.component(targets[0])
            out = self._call(func, q.value, None, False)
            return Number(u.Quantity(out, self._out_unit(name, q.unit)))
        require(
            self,
            axis in AXIS_NAMES,
            f"axis {axis!r} is not a dataset axis (r / theta / phi / all)",
        )
        ax = AXIS_NAMES.index(axis)
        values: dict[str, u.Quantity] = {}
        for target in targets:
            key = grid_value_key(x, target)
            q = x.component(target)
            out = self._call(func, q.value, ax, True)  # keepdims forced
            values[key] = u.Quantity(
                out, self._out_unit(name, q.unit), dtype=None, copy=False
            )
        # the reduced scale becomes its mean: a size-1 representative
        # coordinate (rank stays 3)
        scale = x.scales[ax]
        mean_scale = u.Quantity(np.mean(scale.value, keepdims=True), scale.unit)
        scales = list(x.scales)
        scales[ax] = mean_scale
        return GridDataset(scales[0], scales[1], scales[2], values)

    def _reduce_stack(
        self,
        x: StackDataset,
        name: str,
        func: Callable[..., np.ndarray],
        axis: str,
    ) -> Number:
        require(
            self,
            axis == "all",
            "a stack has no r/theta/phi axes; reduce with axis 'all' "
            "(or Extract a component and reduce the bare array)",
        )
        target = default_component(self, x)
        q = x.component(target)
        out = self._call(func, q.value, None, False)
        return Number(u.Quantity(out, self._out_unit(name, q.unit)))


# ---------------------------------------------------------------------------
# Hand-written: percentile (the sole bespoke-param reducer)
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Reducers"),
    name="Percentile",
)
class PercentileNode(ReducerNode):
    """``percentile`` — the ``q``-th percentile (0..100; default 50)."""

    __slots__ = ()

    _FUNCTION = "percentile"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *self._base_params(),
                Parameter("q", ParamKind.FLOAT, 50.0, minimum=0.0, maximum=100.0),
            )
        )

    def _reduce_kwargs(self) -> dict[str, object]:
        q = self.params["q"].value
        return {"q": 50.0 if q is None else q}


# ---------------------------------------------------------------------------
# Factory-generated: every other REDUCERS entry (zero extra params)
# ---------------------------------------------------------------------------

_GENERATED = make_function_nodes(
    ReducerNode,
    (name for name in REDUCERS if name != "percentile"),
    family="functions",
    icon=_ICON,
    menu_path=("Functions", "Reducers"),
)
globals().update(_GENERATED)

_GENERATED_NAMES: list[str] = sorted(_GENERATED)

__all__: list[str] = ["ReducerNode", "AXIS_CHOICES", "PercentileNode"]
__all__.extend(_GENERATED_NAMES)
