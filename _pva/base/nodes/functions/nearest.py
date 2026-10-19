"""Nearest Index and Nearest Element: find the point of a dataset
closest to a position, and take the entry there (SCHEMA, Functions >
Structural).

``NearestIndexNode`` ``[x: dataset, position?] -> primitive(array)``
returns the index of the nearest point as an integer array, ``(k,)``
with ``k`` the rank of the point layout (:mod:`~_pva.base.nearest`).

``NearestElementNode`` ``[x: dataset, position?] -> dataset`` runs the
same lookup and returns the entry itself, by ``output``:

- ``point`` -- the one nearest point with every value array, as a
  one-point 1-D stack (a bundle's vertex keeps its line's time stamp;
  a vector grid's values arrive as its ``values_r`` / ``values_theta``
  / ``values_phi`` arrays), so the result feeds a position port,
  Extract or Plot directly;
- ``slice`` -- the input with the axes named in ``pin`` cut to size 1
  at the nearest index, the others free (Slice semantics; a bundle's
  ``line`` pin is the nearest field line, a grid's ``r`` pin the shell
  through the point).

A mesh input is indexed in its demoted array form (a point cloud or
surface keeps its point order, so the flat index is the mesh point
index).  The position comes from the ``position`` port when it is wired
-- the first finite point of its payload, so a Pick Point holder drives
the node directly -- else from the pickable ``position`` parameter.

Every ``x`` port declares the generic ``Kind("dataset")`` rather than
the kinds it can actually take, so a Function node feeding it (whose
own output kind is the generic ``dataset``, data-dependent) wires in
at all; ``evaluate`` is what requires the right dataset form.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from ...dataset import AXIS_NAMES, GridDataset, StackDataset
from ...errors import EvaluationError
from ...geometry import points_from_payload
from ...nearest import axis_names, nearest_index, take_point, take_slice
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import Array
from ...registries import register_node
from .._vectors import _position_param, _position_port
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require

__all__ = ["NearestIndexNode", "NearestElementNode"]


class _NearestBase(FunctionNode):
    """Shared ports, parameter and query position of the nearest-index
    family.

    Parameters
    ----------
    position : (float, float, float) or None
        The query point as (r, theta, phi); shadowed by the
        ``position`` port while it is connected.
    """

    __slots__ = ()

    def _x_port(self) -> Port:
        raise NotImplementedError

    def declare_ports(self) -> Iterable[Port]:
        return (self._x_port(), _position_port("position"))

    def declare_params(self) -> ParameterSet:
        return ParameterSet((_position_param("position", None),))

    def _position_rtp(self, inputs: dict[str, object]) -> np.ndarray:
        """The (r, t, p) triple of the query point: the ``position``
        port's payload (its first point) when connected, else the
        ``position`` parameter's effective value."""
        payload = inputs.get("position")
        if payload is not None:
            try:
                points = points_from_payload(payload)
            except EvaluationError as exc:
                raise evaluation_error(self, f"port 'position': {exc}") from exc
            return points[:, 0]
        value = self.params["position"].effective
        require(
            self,
            value is not None,
            "position is blank -- set 'position' or wire a point",
        )
        return np.asarray(value, dtype=np.float64)

    def _dataset(self, inputs: dict[str, object]) -> GridDataset | StackDataset:
        """The ``x`` payload, checked to be a grid or stack (a mesh was
        already demoted)."""
        ds = get_input(self, inputs, "x")
        if not isinstance(ds, (GridDataset, StackDataset)):
            raise evaluation_error(
                self, f"port 'x' needs a dataset; got {type(ds).__name__}"
            )
        return ds

    def _index(self, ds: GridDataset | StackDataset, inputs: dict[str, object]):
        return nearest_index(ds, self._position_rtp(inputs))


@register_node(
    family="functions",
    icon="mdi.numeric",
    menu_path=("Functions", "Structural"),
    name="Nearest Index",
)
class NearestIndexNode(_NearestBase):
    """Return the index of the dataset point closest to a position.

    The result is an integer array of the point layout's rank: ``(point,)``
    for a 1-D stack, surface or mesh point cloud, ``(line, vertex)`` for
    a bundle, ``(i_r, i_theta, i_phi)`` for a grid.

    Raises
    ------
    EvaluationError
        If ``x`` is not a dataset; the position is blank; the position
        port's payload has no finite point; or no dataset point is
        finite.
    """

    __slots__ = ()

    def _x_port(self) -> Port:
        return Port(
            "x",
            (Kind("dataset"),),
            doc="The dataset whose points are searched",
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            ds = self._dataset(inputs)
            index = self._index(ds, inputs)
            return Array(
                u.Quantity(
                    np.asarray(index, dtype=np.int64),
                    u.dimensionless_unscaled,
                    dtype=None,
                    copy=False,
                )
            )


@register_node(
    family="functions",
    icon="mdi.map-marker",
    menu_path=("Functions", "Structural"),
    name="Nearest Element",
)
class NearestElementNode(_NearestBase):
    """Return the entry of a dataset closest to a position: that one
    point, or the dataset pinned at it along chosen axes.

    ``output = point`` returns the nearest point as a one-point 1-D
    stack carrying every value array (a bundle's vertex keeps its
    line's time stamp).  ``output = slice`` follows Slice: the axes
    named in ``pin`` are cut to size 1 at the nearest index and the
    other axes stay whole -- pinning ``line`` on a bundle returns the
    nearest field line, pinning ``r`` on a grid the shell through the
    point.  A surface or a 1-D stack has no axis to slice.

    Parameters
    ----------
    output : {"point", "slice"}
        What comes back (default ``point``).
    pin : set of str
        The axes pinned at the nearest index in ``slice`` mode:
        ``r`` / ``theta`` / ``phi`` for a grid, ``line`` / ``vertex``
        for a bundle.  Blank pins the first axis.
    position : (float, float, float) or None
        The query point as (r, theta, phi); shadowed by the
        ``position`` port while it is connected.

    Raises
    ------
    EvaluationError
        If ``x`` is not a dataset; the position is blank; no dataset
        point is finite; or ``output`` is ``slice`` on a dataset with no
        axis to slice.
    """

    __slots__ = ()

    _PIN_CHOICES = (*AXIS_NAMES, "line", "vertex")

    def _x_port(self) -> Port:
        return Port("x", (Kind("dataset"),), doc="The dataset to search")

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "output", ParamKind.CHOICE, "point", choices=["point", "slice"]
                ),
                Parameter(
                    "pin", ParamKind.MULTICHOICE, choices=list(self._PIN_CHOICES)
                ),
                _position_param("position", None),
            )
        )

    def visible_params(self) -> tuple[str, ...]:
        if self.params["output"].value == "slice":
            return ("output", "pin", "position")
        return ("output", "position")

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (Kind("dataset", "stack"), Kind("dataset", "grid"))

    # -- interface refresh ---------------------------------------------

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        if port == "x" and kinds is None:
            self.params["pin"].set_derived(None)

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        ds = inputs.get("x")
        if not isinstance(ds, (GridDataset, StackDataset)):
            return
        param = self.params["pin"]
        names = axis_names(ds)
        param.narrow_choices(names or self._PIN_CHOICES)
        param.set_derived({names[0]} if names else None)
        value = param.value
        if value:
            kept = {item for item in value if item in names}
            param.set(kept or None, notify=False)

    # -- evaluation ----------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> GridDataset | StackDataset:
        with guard(self):
            ds = self._dataset(inputs)
            if self.params["output"].value != "slice":
                return take_point(ds, self._index(ds, inputs))
            names = axis_names(ds)
            require(
                self,
                bool(names),
                "port 'x' has no axis to slice; use output = point",
            )
            pins = self.params["pin"].effective or {names[0]}
            index = self._index(ds, inputs)
            try:
                return take_slice(ds, index, pins)
            except EvaluationError as exc:
                raise evaluation_error(self, str(exc)) from exc
