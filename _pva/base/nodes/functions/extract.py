"""Extract: pull one component out of a dataset as a bare array.

``ExtractNode [dataset] -> primitive(array)`` (SCHEMA, Functions >
Extract) — the explicit exit from dataset-space (a component edge or a
whole dataset into a plain port also yields an array): axis identity is
dropped and the result is a bare `Array` (feed it to Augmenters,
constructors, ``lps``, Exporters).  The extracted component keeps its
unit, and — for scales — its axis orientation tag (``scale_r`` extracts
as shape ``(nr, 1, 1)``).  Component *names* travel only inside datasets
(value-array names); a bare Array carries no name of its own.  A dataset
whose values carry the mesh vocabulary triple ``X_r``, ``X_t``, ``X_p``
also offers ``X``, which extracts the three as one ``(3, *point_shape)``
array (a one-point stack gives ``(3, 1)``); the scalar choices stay.
"""

from __future__ import annotations

from collections.abc import Iterable

from ...adapters import component_array
from ...dataset import GridDataset, StackDataset
from ...mesh import vector_groups
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import (
    default_component,
    evaluation_error,
    get_input,
    guard,
    refresh_component_param,
)
from .registry_entries import COMPONENT_CHOICES

__all__ = ["ExtractNode"]


@register_node(
    family="functions",
    icon="mdi.export-variant",
    menu_path=("Functions", "Extract"),
    name="Extract",
)
class ExtractNode(FunctionNode):
    """Extract one component of a dataset as a ``primitive(array)``.

    Parameters (declared)
    ---------------------
    component : CHOICE
        The component to extract (or a vector group ``X`` of an
        ``X_r`` / ``X_t`` / ``X_p`` triple); blank -> the default (a
        scalar grid's ``values``, a single-value stack's value array).
        The domain narrows to the actual upstream components on
        ``refresh_domains``.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset"),),
                doc="The dataset to extract a component from",
                resolves_component=True,
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "component",
                    ParamKind.CHOICE,
                    choices=list(COMPONENT_CHOICES),
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        ds = inputs.get("x")
        extra = (
            vector_groups(ds.components())
            if isinstance(ds, (GridDataset, StackDataset))
            else ()
        )
        refresh_component_param(self.params["component"], ds, extra=extra)

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            x = get_input(self, inputs, "x")
            if not isinstance(x, (GridDataset, StackDataset)):
                raise evaluation_error(
                    self,
                    f"expected a dataset input; got {type(x).__name__}",
                )
            selection = self.params["component"].value
            if not selection:
                selection = default_component(self, x)
            return component_array(x, selection)
