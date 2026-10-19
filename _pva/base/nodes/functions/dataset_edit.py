"""Dataset editing: Set Scale / Set Values / Set Time (SCHEMA, Functions
> Dataset).

Three self-contained Function nodes that attach hand- or generator-
supplied data onto an existing dataset, filling the gap between a
Reader's placeholder scales and a real render:

- :class:`SetScaleNode` ``[x: dataset, scale?: primitive] -> dataset``
  — replace one of a grid's three scales, or one point coordinate of a
  stack-family dataset (``axis``), from an optional ``scale`` port or
  the ``value`` FLOAT parameter. The Reader pads a missing grid axis
  to a single placeholder point (SCHEMA, Generators > Reader); this is
  how a rank-1/2 file's dropped axis gets a real coordinate (a radius,
  a fixed time) before it reaches a Plot.
- :class:`SetValuesNode` ``[x: dataset, values: primitive|dataset] ->
  dataset`` — attach a named value array to a grid or stack, replacing
  or adding to its existing arrays.  The general "give this dataset
  some values" node — pairs naturally with :class:`~_pva.base.nodes.
  functions.pointclouds.SphericalWedgeNode` / a point-generation node
  that produces bare geometry.
- :class:`SetTimeNode` ``[x: dataset(stack)|dataset(surface), time:
  primitive(array)] -> same`` — attach or replace a stack's
  time **scale** (SCHEMA § Graph Schema, the ``dataset`` currency): a
  time-unit array converts to day (MJD); a dimensionless one is taken
  as MJD days directly. Also the documented recovery path off a
  ``dataset(mesh)`` round trip (:func:`~_pva.base.mesh.from_mesh`
  demotes a promoted stack's time scale back to an ordinary ``"time"``
  value array) — this node drops that colliding value array itself
  when attaching the scale, the one place "this is the scale" is
  unambiguous.

The first two act on the whole dataset (no per-component condition
like Conditionals); unlike a Binary Function, the "operand" here is
not aligned against a component's own shape but against the dataset's
overall shape (`~_pva.base.align.broadcast_onto`).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from ...align import broadcast_onto
from ...dataset import (
    POINT_COMPONENTS,
    SCALE_COMPONENTS,
    FieldLines,
    GridDataset,
    StackDataset,
    rebuild_stack,
)
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array, Number
from ...quantity import is_dimensionless
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import Payload, evaluation_error, get_input, guard, require

__all__ = ["SetScaleNode", "SetValuesNode", "SetTimeNode"]

#: Grid axis short names, in canonical order -- the ``axis`` CHOICE
#: domain, parallel to ``dataset.SCALE_COMPONENTS``.
_AXIS_CHOICES: tuple[str, str, str] = ("r", "t", "p")


def _broadcast_operand(
    operand: u.Quantity,
    x: GridDataset | StackDataset,
    target_shape: tuple[int, ...],
) -> u.Quantity:
    """Broadcast ``operand`` onto ``target_shape``; a `FieldLines`
    target additionally accepts a 1-D per-line operand (length
    ``n_lines``), repeated across each line's points -- the same
    idiom the trace materializers use for their ``values`` array."""
    if (
        isinstance(x, FieldLines)
        and operand.ndim == 1
        and operand.shape[0] == x.n_lines
    ):
        operand = u.Quantity(
            np.repeat(operand.value[:, None], x.n_points, axis=1),
            operand.unit,
            dtype=None,
            copy=False,
        )
    else:
        operand = broadcast_onto(operand, target_shape)
    return u.Quantity(
        np.broadcast_to(operand.value, target_shape),
        operand.unit,
        dtype=None,
        copy=False,
    )


# ---------------------------------------------------------------------------
# Set Scale
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.axis-arrow",
    menu_path=("Functions", "Dataset"),
    name="Set Scale",
)
class SetScaleNode(FunctionNode):
    """Replace one of a grid's three scales, or one point coordinate of
    a stack-family dataset.

    ``axis`` selects which scale (a grid) or point coordinate (a
    stack) — ``r`` / ``t`` / ``p`` — to replace. The new values come
    from the optional ``scale`` port — a `~_pva.base.primitives.Array`
    of length matching the axis (a grid), or matching the stack's own
    point shape (a stack; a 1-D array of ``n_lines`` fills each field
    line instead, the `SetValuesNode` broadcast rule), or a
    `~_pva.base.primitives.Number` for a singleton (size-1) grid axis
    or to fill every point of a stack — or, while unconnected, from
    the ``value`` FLOAT parameter, legal on a grid only when the axis
    is already size 1 (a Reader's placeholder padding, SCHEMA §
    Generators > Reader), and on a stack always (it fills every
    point). A bare (unitless) number or array adopts the axis's/
    coordinate's existing unit; a unit-bearing one keeps its own. On a
    stack-family dataset (stack / surface / field lines) the subclass,
    faces, the other two coordinates, the value arrays, and time all
    survive.
    """

    __slots__ = ("_scale_connected",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        self._scale_connected = False

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset"),),
                doc="The grid whose scale, or the stack whose point coordinate, to replace",
            ),
            Port(
                "scale",
                (Kind("primitive", "array"), Kind("primitive", "number")),
                optional=True,
                shadows=("value",),
                label="Scale",
                doc="New scale values (shadows the value param)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("axis", ParamKind.CHOICE, "r", choices=list(_AXIS_CHOICES)),
                Parameter(
                    "value",
                    ParamKind.FLOAT,
                    None,
                    label="Value (singleton axis / every point)",
                ),
            )
        )

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        """Track the ``scale`` port's connection (SCHEMA § Plot
        relevance idiom) so :meth:`visible_params` can hide ``value``
        while it is shadowed."""
        if port == "scale":
            self._scale_connected = kinds is not None

    def visible_params(self) -> tuple[str, ...]:
        """``value`` shows only while ``scale`` is unconnected — it is
        meaningless (and disabled/unforwarded, ``Port.shadows``) once
        the port supplies the new scale."""
        if self._scale_connected:
            return ("axis",)
        return ("axis", "value")

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """Polymorphic output (`~_pva.base.nodes.functions.
        conditionals.ReplaceNode`'s pattern): mirrors the input's own
        subtype -- grid stays a grid, stack/surface stay themselves."""
        return (
            Kind("dataset", "grid"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        )

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if isinstance(x, GridDataset):
                return self._evaluate_grid(x, inputs)
            if isinstance(x, StackDataset):
                return self._evaluate_stack(x, inputs)
            raise evaluation_error(
                self,
                f"port 'x' requires a dataset(grid) or dataset(stack); "
                f"got {type(x).__name__}",
            )

    def _evaluate_grid(self, x: GridDataset, inputs: dict[str, object]) -> GridDataset:
        axis = self.params["axis"].value
        require(self, bool(axis), "no axis selected")
        axis_index = _AXIS_CHOICES.index(axis)
        existing_unit = x.scales[axis_index].unit

        payload = inputs.get("scale")
        if payload is not None:
            if isinstance(payload, Number):
                q = u.Quantity(
                    np.array([payload.value]),
                    payload.unit,
                    dtype=None,
                    copy=False,
                )
            elif isinstance(payload, Array):
                q = payload.quantity
                size = x.shape[axis_index]
                if q.ndim == 1 and x.values and q.shape[0] != size:
                    raise evaluation_error(
                        self,
                        f"axis {axis!r} has {size} points; connect an "
                        "array of that length",
                    )
            else:
                raise evaluation_error(
                    self,
                    f"port 'scale' requires a primitive array or "
                    f"number; got {type(payload).__name__}",
                )
        else:
            value = self.params["value"]
            if value.is_blank:
                raise evaluation_error(
                    self,
                    "value is blank — enter a number or connect the scale port",
                )
            size = x.shape[axis_index]
            if size != 1:
                raise evaluation_error(
                    self,
                    f"axis {axis!r} has {size} points; connect an "
                    "array of that length",
                )
            q = u.Quantity([value.value])

        if is_dimensionless(q):
            q = u.Quantity(q.value, existing_unit, dtype=None, copy=False)
        return x.replace_component(SCALE_COMPONENTS[axis_index], q)

    def _evaluate_stack(self, x: StackDataset, inputs: dict[str, object]) -> StackDataset:
        axis = self.params["axis"].value
        require(self, bool(axis), "no axis selected")
        axis_index = _AXIS_CHOICES.index(axis)
        existing_unit = (x.r, x.t, x.p)[axis_index].unit
        target_shape = x.r.shape
        n = x.r.size

        payload = inputs.get("scale")
        if payload is not None:
            if isinstance(payload, Number):
                q = u.Quantity(
                    np.full(target_shape, payload.value),
                    payload.unit,
                    dtype=None,
                    copy=False,
                )
            elif isinstance(payload, Array):
                q = payload.quantity
                if q.shape != target_shape:
                    if (
                        isinstance(x, FieldLines)
                        and q.ndim == 1
                        and q.shape[0] == x.n_lines
                    ):
                        q = _broadcast_operand(q, x, target_shape)
                    elif q.ndim == 1 and q.size == n:
                        q = q.reshape(target_shape)
                    else:
                        raise evaluation_error(
                            self,
                            f"stack has {n} points; connect an array of "
                            "that length",
                        )
            else:
                raise evaluation_error(
                    self,
                    f"port 'scale' requires a primitive array or "
                    f"number; got {type(payload).__name__}",
                )
        else:
            value = self.params["value"]
            if value.is_blank:
                raise evaluation_error(
                    self,
                    "value is blank — enter a number or connect the scale port",
                )
            q = u.Quantity(np.full(target_shape, value.value))

        if is_dimensionless(q):
            q = u.Quantity(q.value, existing_unit, dtype=None, copy=False)
        return x.replace_component(POINT_COMPONENTS[axis_index], q)


# ---------------------------------------------------------------------------
# Set Values
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.database-plus-outline",
    menu_path=("Functions", "Dataset"),
    name="Set Values",
)
class SetValuesNode(FunctionNode):
    """Attach a named value array to a grid or stack.

    ``mode='replace'`` (default) leaves exactly one array under
    ``name``; ``mode='add'`` keeps the dataset's existing arrays and
    puts the new one first, replacing an existing array under the same
    ``name`` in place instead of duplicating it (a grid carries any
    number of named value arrays, so ``add`` on a grid simply
    appends/replaces, just as on a stack). ``values`` accepts a
    `~_pva.base.primitives.Number` (fills the whole dataset), an
    `~_pva.base.primitives.Array` (the dataset's own shape, or one
    entry per line on a `~_pva.base.dataset.FieldLines` stack), or a
    dataset (its first value array is used).
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port("x", (Kind("dataset"),), doc="The dataset to attach values to"),
            Port(
                "values",
                (
                    Kind("primitive", "number"),
                    Kind("primitive", "array"),
                    Kind("dataset"),
                ),
                doc=(
                    "The values: a number (filled), an array (dataset "
                    "shape, or per-line on a stack), or a dataset (its "
                    "first value array)"
                ),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("name", ParamKind.STR, "values"),
                Parameter(
                    "mode",
                    ParamKind.CHOICE,
                    "replace",
                    choices=["replace", "add"],
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        """Polymorphic output (`~_pva.base.nodes.functions.
        conditionals.ReplaceNode`'s pattern): mirrors the input's own
        subtype -- grid stays a grid, stack/surface stay themselves."""
        return (
            Kind("dataset", "grid"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        )

    def _operand_quantity(self, payload: Payload) -> u.Quantity:
        if isinstance(payload, (Number, Array)):
            return payload.quantity
        if isinstance(payload, (GridDataset, StackDataset)):
            if not payload.values:
                raise evaluation_error(
                    self, "the values dataset carries no value arrays"
                )
            return next(iter(payload.values.values()))
        raise evaluation_error(
            self,
            f"port 'values' requires a number, array, or dataset; got "
            f"{type(payload).__name__}",
        )

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if not isinstance(x, (GridDataset, StackDataset)):
                raise evaluation_error(
                    self,
                    f"port 'x' requires a dataset; got {type(x).__name__}",
                )
            values_payload = get_input(self, inputs, "values")
            operand = self._operand_quantity(values_payload)

            name = self.params["name"]
            require(self, not name.is_blank, "'name' is blank")
            mode = self.params["mode"].value

            target_shape = x.shape if isinstance(x, GridDataset) else x.r.shape
            q = _broadcast_operand(operand, x, target_shape)

            if mode == "add":
                values = {
                    name.value: q,
                    **{k: v for k, v in x.values.items() if k != name.value},
                }
            else:
                values = {name.value: q}

            if isinstance(x, GridDataset):
                return GridDataset(x.r, x.t, x.p, values)
            return rebuild_stack(x, x.r, x.t, x.p, values, time=x.time)


# ---------------------------------------------------------------------------
# Set Time
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.clock-check-outline",
    menu_path=("Functions", "Dataset"),
    name="Set Time",
)
class SetTimeNode(FunctionNode):
    """Attach or replace a stack's time scale.

    ``[x: dataset(stack)|dataset(surface), time: primitive(array)] ->
    same`` — ``time`` must carry a time unit (converted to day, MJD) or
    be dimensionless (taken as MJD days directly), with one stamp per
    **leading-axis** entry (axis 0 -- N points of a 1-D stack, M
    lines of a `~_pva.base.dataset.FieldLines`). No parameters and no
    drive ports: the array always comes from the explicit ``time`` port
    (unlike Set Scale's ``value`` fallback, a time scale is never a
    single number, so there is nothing for a blank port to fall back
    to). A colliding ``"time"`` **value** array on ``x`` (the reserved
    name; notably what a `~_pva.base.mesh.from_mesh` demotion leaves
    behind, since it has no scale concept) is dropped here rather than
    raised -- this node is the one place "this is the scale" is
    unambiguous, and the documented from-mesh recovery path.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset", "stack"), Kind("dataset", "surface")),
                doc="The stack to attach/replace the time scale on",
            ),
            Port(
                "time",
                (Kind("primitive", "array"),),
                doc=(
                    "One stamp per leading-axis entry (a time unit, or "
                    "dimensionless taken as MJD days)"
                ),
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def output_kinds(self) -> tuple[Kind, ...]:
        """Polymorphic output: mirrors the input's own subtype --
        stack/surface stay themselves (a plain `StackDataset` never
        gains faces)."""
        return (Kind("dataset", "stack"), Kind("dataset", "surface"))

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            x = get_input(self, inputs, "x")
            if not isinstance(x, StackDataset):
                raise evaluation_error(
                    self,
                    f"port 'x' requires a dataset(stack); got {type(x).__name__}",
                )
            time_payload = get_input(self, inputs, "time")
            if not isinstance(time_payload, Array):
                raise evaluation_error(
                    self,
                    "port 'time' requires a primitive array; got "
                    f"{type(time_payload).__name__}",
                )
            q = time_payload.quantity
            if is_dimensionless(q):
                # Dimensionless is taken as MJD days directly --
                # StackDataset's own validation rejects a bare
                # dimensionless scale outright, so this conversion has
                # to happen here, before construction.
                q = u.Quantity(q.value, u.day, dtype=None, copy=False)
            # A "time" value array collides with the reserved scale
            # name -- this is the documented from_mesh -> Set Time
            # recovery path (a promoted stack's time scale demotes
            # back to an ordinary "time" value array on from_mesh), so
            # Set Time is the one place "this is the scale" is
            # unambiguous and drops it rather than erroring.
            values = {k: v for k, v in x.values.items() if k != "time"}
            return rebuild_stack(x, x.r, x.t, x.p, values, time=q)
