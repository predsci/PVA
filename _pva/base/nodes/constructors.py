"""Dataset constructor nodes: the only path from primitives to a dataset.

The Datasets family (SCHEMA, "Graph Schema" > Datasets): Grid and Stack
constructors, each in the mesh (3 inputs) / scalar (4) / vector (6)
arity, merge ``primitive(array)`` inputs into a
`~_pva.base.dataset.GridDataset` or
`~_pva.base.dataset.StackDataset`.  The variant is fixed per
instance via six registered classes rather than a per-node CHOICE.

Value-array **names are parameters** (SCHEMA, "Naming and metadata"):
``name`` (default ``'values'``) on the scalar variants;
``values_r_name`` / ``values_theta_name`` / ``values_phi_name``
(defaulting to ``'values_r'`` ...) on the vector variants.  A blank
name parameter falls back to its default.

Shape and monotonicity validation is the dataset constructors' own
(``base/dataset.py``); failures propagate wrapped in
`~_pva.base.errors.EvaluationError` carrying the node id.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

from astropy import units as u

from ..dataset import GridDataset, StackDataset
from ..errors import ValidationError
from ..params import Parameter, ParameterSet, ParamKind
from ..primitives import Array
from ..registries import register_node
from .abc import ConstructorNode, Kind, Port

__all__ = [
    "GridMeshNode",
    "GridScalarNode",
    "GridVectorNode",
    "StackMeshNode",
    "StackScalarNode",
    "StackVectorNode",
]

#: The kind every constructor port accepts.
_ARRAY_KIND = Kind("primitive", "array")

#: The three coordinate ports, in canonical order.
_COORD_PORTS: tuple[str, str, str] = ("r", "t", "p")

#: Port docs shared by every constructor variant, keyed by port name.
_PORT_DOCS: dict[str, str] = {
    "r": "Radial coordinate array",
    "t": "Polar-angle coordinate array",
    "p": "Azimuthal coordinate array",
    "values": "Scalar values on the coordinates",
    "values_r": "Radial vector component",
    "values_theta": "Theta vector component",
    "values_phi": "Phi vector component",
}


class _DatasetConstructorNode(ConstructorNode):
    """Shared machinery of the six Grid/Stack constructor variants.

    Class configuration
    -------------------
    _dataset_cls : type
        `GridDataset` or `StackDataset`.
    _subtype : str
        The output kind subtype: ``'grid'`` or ``'stack'``.
    _value_ports : tuple of str
        Value-array port names, in insertion order (empty for mesh).
    _name_params : tuple of str
        The STR parameter naming each value array, parallel to
        ``_value_ports``.
    _default_names : tuple of str
        Fallback value-array names, parallel to ``_name_params``.
    """

    __slots__ = ()

    _dataset_cls: ClassVar[type[GridDataset] | type[StackDataset]]
    _subtype: ClassVar[str]
    _value_ports: ClassVar[tuple[str, ...]] = ()
    _name_params: ClassVar[tuple[str, ...]] = ()
    _default_names: ClassVar[tuple[str, ...]] = ()

    def declare_ports(self) -> Iterable[Port]:
        return tuple(
            Port(name, (_ARRAY_KIND,), doc=_PORT_DOCS.get(name, ""))
            for name in _COORD_PORTS + type(self)._value_ports
        )

    def declare_params(self) -> ParameterSet:
        cls = type(self)
        return ParameterSet(
            Parameter(pname, ParamKind.STR, default)
            for pname, default in zip(cls._name_params, cls._default_names)
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", type(self)._subtype)

    def evaluate(self, inputs: dict[str, object]) -> GridDataset | StackDataset:
        """Merge the input arrays into the dataset.

        Parameters
        ----------
        inputs : dict of str to object
            `~_pva.base.primitives.Array` payloads keyed by port
            name (``r``/``t``/``p`` plus the variant's value ports).

        Returns
        -------
        GridDataset or StackDataset
            The constructed dataset, value arrays named per the name
            parameters.

        Raises
        ------
        EvaluationError
            On a missing or non-Array input, duplicate value names,
            or any dataset validation failure (shape mismatch,
            non-monotonic scale) — the underlying
            `~_pva.base.errors.ValidationError` is wrapped with the
            node id.
        """
        cls = type(self)
        r, t, p = (self._array(inputs, name) for name in _COORD_PORTS)
        names = self._value_names()
        values = {
            name: self._array(inputs, port)
            for name, port in zip(names, cls._value_ports)
        }
        try:
            return cls._dataset_cls(r, t, p, values)
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)

    # -- helpers -----------------------------------------------------------

    def _array(self, inputs: dict[str, object], port: str) -> u.Quantity:
        """The Quantity behind the Array payload on ``port``."""
        payload = inputs.get(port)
        if payload is None:
            self._fail(f"missing required input on port {port!r}")
        if not isinstance(payload, Array):
            self._fail(
                f"port {port!r} expects a primitive(array); got "
                f"{type(payload).__name__}"
            )
        return payload.quantity

    def _value_names(self) -> tuple[str, ...]:
        """The value-array names, blank parameters falling back to their
        defaults; duplicates are an error."""
        cls = type(self)
        names = tuple(
            default if self.params[pname].is_blank else self.params[pname].value
            for pname, default in zip(cls._name_params, cls._default_names)
        )
        if len(set(names)) != len(names):
            self._fail(f"value names must be distinct; got {names}")
        return names


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@register_node(
    family="datasets",
    icon="mdi.grid",
    menu_path=("Datasets", "Grid", "Mesh"),
    name="GridMesh",
)
class GridMeshNode(_DatasetConstructorNode):
    """``[r, t, p] -> dataset(grid)`` — a mesh-variant grid: three 1-D
    strictly monotonic scales, no value array."""

    __slots__ = ()

    _dataset_cls = GridDataset
    _subtype = "grid"


@register_node(
    family="datasets",
    icon="mdi.grid",
    menu_path=("Datasets", "Grid", "Scalar"),
    name="GridScalar",
)
class GridScalarNode(_DatasetConstructorNode):
    """``[r, t, p, values] -> dataset(grid)`` — a scalar-variant grid:
    one value array of shape ``(len(r), len(t), len(p))``, named by the
    ``name`` parameter (default ``'values'``)."""

    __slots__ = ()

    _dataset_cls = GridDataset
    _subtype = "grid"
    _value_ports = ("values",)
    _name_params = ("name",)
    _default_names = ("values",)


@register_node(
    family="datasets",
    icon="mdi.grid",
    menu_path=("Datasets", "Grid", "Vector"),
    name="GridVector",
)
class GridVectorNode(_DatasetConstructorNode):
    """``[r, t, p, values_r, values_theta, values_phi] -> dataset(grid)``
    — three value arrays on one shared grid, named by the
    ``values_r_name`` / ``values_theta_name`` / ``values_phi_name``
    parameters (default: the canonical ``VECTOR_COMPONENTS`` names).
    The output is the **vector** variant only while all three keep
    their canonical default names; renaming any of them (a distinct
    name per port) instead produces a **multi**-variant grid under
    those literal names -- no positional heuristics."""

    __slots__ = ()

    _dataset_cls = GridDataset
    _subtype = "grid"
    _value_ports = ("values_r", "values_theta", "values_phi")
    _name_params = ("values_r_name", "values_theta_name", "values_phi_name")
    _default_names = ("values_r", "values_theta", "values_phi")


# ---------------------------------------------------------------------------
# Stack
# ---------------------------------------------------------------------------


@register_node(
    family="datasets",
    icon="mdi.layers-outline",
    menu_path=("Datasets", "Stack", "Mesh"),
    name="StackMesh",
)
class StackMeshNode(_DatasetConstructorNode):
    """``[r, t, p] -> dataset(stack)`` — a mesh-variant stack: three
    point arrays sharing one shape, no value array."""

    __slots__ = ()

    _dataset_cls = StackDataset
    _subtype = "stack"


@register_node(
    family="datasets",
    icon="mdi.layers-outline",
    menu_path=("Datasets", "Stack", "Scalar"),
    name="StackScalar",
)
class StackScalarNode(_DatasetConstructorNode):
    """``[r, t, p, values] -> dataset(stack)`` — a scalar-variant
    stack: one per-point value array matching the point shape, named by
    the ``name`` parameter (default ``'values'``)."""

    __slots__ = ()

    _dataset_cls = StackDataset
    _subtype = "stack"
    _value_ports = ("values",)
    _name_params = ("name",)
    _default_names = ("values",)


@register_node(
    family="datasets",
    icon="mdi.layers-outline",
    menu_path=("Datasets", "Stack", "Vector"),
    name="StackVector",
)
class StackVectorNode(_DatasetConstructorNode):
    """``[r, t, p, values_r, values_theta, values_phi] ->
    dataset(stack)`` — a vector-variant stack: three per-point
    value arrays matching the point shape, named by the
    ``values_r_name`` / ``values_theta_name`` / ``values_phi_name``
    parameters."""

    __slots__ = ()

    _dataset_cls = StackDataset
    _subtype = "stack"
    _value_ports = ("values_r", "values_theta", "values_phi")
    _name_params = ("values_r_name", "values_theta_name", "values_phi_name")
    _default_names = ("values_r", "values_theta", "values_phi")
