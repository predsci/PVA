"""Structural: in-memory slicing with keep-dims.

``SliceNode`` / ``VSliceNode [x: dataset] -> dataset`` (SCHEMA,
Functions > Structural) — the in-memory counterparts of the Reader's
Slice (Index) / Slice (Value) materializers.  No operation lowers rank: a pinned axis
becomes **size 1** and its scale becomes the pinned coordinate.

Parameter convention (documented design choice)
-----------------------------------------------
Grids — one range parameter per axis (``r`` / ``theta`` / ``phi``):

- Slice: INTRANGE, an inclusive index window (negative indices
  supported, resolved against the axis size at evaluation time);
- VSlice: RANGE, an inclusive coordinate window in the parameter's
  **own current unit** (``unit_choices`` mirror the Reader's Slice
  (Value) windows) -- converted to the scale's native unit at
  evaluation time, exactly like the Reader materializer.

A **blank** axis parameter selects the full extent (the old
``<axis>_enabled``); ``lo == hi`` **pins** the axis (size 1) — for
Slice this falls out of the ordinary index-window resolution once both
endpoints resolve to the same absolute index; for VSlice it is
explicit: the pin snaps to the *nearest* scale point rather than
requiring an exact match.  :meth:`refresh_domains` derives each axis's
``derived`` default (and, for VSlice, ``minimum``/``maximum``) from the
wired input.

Stacks (Slice only — index space): ``line`` / ``point`` INTRANGE
windows (blank = full extent; ``lo == hi`` pins, same as a grid axis).
``line`` indexes axis 0 of a 2-D stack (a `FieldLines`' M lines),
``point`` its last axis (point i of line j); a 1-D stack has points
only.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable

import astropy.units as u
import numpy as np

from ...align import cell_size
from ...dataset import AXIS_NAMES, GridDataset, StackDataset
from ...errors import EvaluationError
from ...params import Parameter, ParamKind, ParameterSet
from ...registries import register_node
from ...slicing import slice_grid, slice_stack
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require
from .registry_entries import live_rtol

__all__ = ["SliceNode", "VSliceNode", "_inclusive_window"]

#: Per-axis vslice unit choices (first entry = default unit: native
#: R_sun for ``r``, degrees for the angles -- the app-wide angle
#: default) -- mirrors the Reader's Slice (Value)
#: windows (``materializers._AXIS_UNITS``), keyed by the structural
#: axis names.
_AXIS_UNITS: dict[str, tuple[str, ...]] = {
    "r": ("R_sun", "AU", "km"),
    "theta": ("deg", "rad"),
    "phi": ("deg", "rad"),
}


def _stack_window_params() -> list[Parameter]:
    """The two stack-only ``line``/``point`` window params (Slice only
    -- VSlice structurally rejects stack input and stops declaring
    these)."""
    return [Parameter(name, ParamKind.INTRANGE) for name in ("line", "point")]


def _inclusive_window(
    node: FunctionNode, lo: float, hi: float, size: int, what: str
) -> slice:
    """An inclusive ``[lo, hi]`` index window over a length-``size``
    axis: negative endpoints count from the end; ``lo == hi``
    collapses to a size-1 slice (the pin case), no separate branch
    needed.  Shared by Slice's grid-axis and stack-window resolution --
    both used to duplicate this lo/hi -> slice logic."""
    lo_n = lo if lo >= 0 else size + lo
    require(node, 0 <= lo_n < size, f"{what}: index {lo} out of range for size {size}")
    hi_n = hi if hi >= 0 else size + hi
    require(
        node,
        lo_n <= hi_n < size,
        f"{what}: window ({lo}, {hi}) invalid for size {size}",
    )
    return slice(lo_n, hi_n + 1)


class _StructuralBase(FunctionNode):
    """Shared port/param scaffolding for Slice and VSlice."""

    __slots__ = ()

    #: The ParamKind of the per-axis window: INTRANGE for Slice, RANGE
    #: for VSlice.
    _BOUND_KIND: ParamKind = ParamKind.INTRANGE

    def declare_ports(self) -> Iterable[Port]:
        return (Port("x", (Kind("dataset"),), doc="The dataset to slice"),)

    def _grid_params(self) -> list[Parameter]:
        params: list[Parameter] = []
        for axis in AXIS_NAMES:
            if self._BOUND_KIND is ParamKind.INTRANGE:
                params.append(Parameter(axis, ParamKind.INTRANGE))
            else:
                params.append(
                    Parameter(
                        axis, ParamKind.RANGE, unit_choices=list(_AXIS_UNITS[axis])
                    )
                )
        return params

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._grid_params())

    def output_kind(self) -> Kind:
        return Kind("dataset")

    # -- grid helpers ------------------------------------------------------

    def _axis_window(self, ds: GridDataset, axis_index: int, axis: str) -> slice | None:
        """The index window on one grid axis, or None for the full
        extent (a blank axis parameter)."""
        value = self.params[axis].value
        if value is None:
            return None
        lo, hi = value
        return self._resolve_window(ds, axis_index, axis, lo, hi)

    @abstractmethod
    def _resolve_window(
        self,
        ds: GridDataset,
        axis_index: int,
        axis: str,
        lo: object,
        hi: object,
    ) -> slice:
        """The index window for one grid axis's ``(lo, hi)`` param
        value (index space for Slice, value space for VSlice)."""

    def _slice_grid(self, ds: GridDataset) -> GridDataset:
        windows = tuple(
            self._axis_window(ds, i, axis) or slice(None)
            for i, axis in enumerate(AXIS_NAMES)
        )
        try:
            return slice_grid(ds, windows)
        except EvaluationError as exc:
            raise evaluation_error(self, str(exc)) from exc

    # -- stack helpers -----------------------------------------------------

    def _index_window(self, size: int, what: str, param_name: str) -> slice:
        """An inclusive lo/hi index window (blank = full extent;
        ``lo == hi`` pins -- :func:`_inclusive_window` already collapses
        to a size-1 slice once both endpoints resolve to the same
        absolute index, so no separate pin branch is needed)."""
        value = self.params[param_name].value
        if value is None:
            return slice(None)
        lo, hi = value
        return _inclusive_window(self, lo, hi, size, what)

    def _slice_stack(self, ds: StackDataset) -> StackDataset:
        ndim = ds.r.ndim
        if ndim == 1:
            require(
                self,
                self.params["line"].value is None,
                "a 1-D stack has no line axis; use the point window",
            )
            windows: tuple = (self._index_window(ds.shape[0], "points", "point"),)
        elif ndim == 2:
            windows = (
                self._index_window(ds.shape[0], "lines", "line"),
                self._index_window(ds.shape[1], "points", "point"),
            )
        else:
            raise evaluation_error(self, f"unsupported stack point rank {ndim}")
        try:
            return slice_stack(ds, windows)
        except EvaluationError as exc:
            raise evaluation_error(self, str(exc)) from exc

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            if isinstance(x, GridDataset):
                return self._slice_grid(x)
            if isinstance(x, StackDataset):
                return self._handle_stack(x)
            raise evaluation_error(
                self, f"expected a dataset input; got {type(x).__name__}"
            )

    @abstractmethod
    def _handle_stack(self, ds: StackDataset) -> StackDataset:
        """Slice a stack input (Slice: point/line windows; VSlice:
        structurally rejected -- stacks carry no per-axis coordinates)."""

    # -- interface refresh (SCHEMA, derived defaults) -----------------------

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Derive each axis's bounds/derived default from the wired
        input -- a grid's shape and scales, or (Slice only) a stack's
        point-array shape.  Never raises: an unwired or unrecognized
        input simply leaves the domains as they are."""
        x = inputs.get("x")
        if isinstance(x, GridDataset):
            for i, axis in enumerate(AXIS_NAMES):
                self._derive_grid_axis(self.params[axis], x, i)
        elif isinstance(x, StackDataset):
            self._refresh_stack_domains(x)

    @abstractmethod
    def _derive_grid_axis(
        self, param: Parameter, ds: GridDataset, axis_index: int
    ) -> None:
        """Re-derive one grid axis param's bounds/derived default from
        the wired dataset."""

    def _refresh_stack_domains(self, ds: StackDataset) -> None:
        """Default: no stack windows (VSlice)."""


@register_node(
    family="functions",
    icon="mdi.box-cutter",
    menu_path=("Functions", "Structural"),
    name="Slice",
)
class SliceNode(_StructuralBase):
    """Index-space slicing: one inclusive index window per grid axis,
    plus point/line windows on stacks (see the module docstring for the
    parameter convention)."""

    __slots__ = ()

    _BOUND_KIND = ParamKind.INTRANGE

    def declare_params(self) -> ParameterSet:
        return ParameterSet(self._grid_params() + _stack_window_params())

    def _resolve_window(
        self,
        ds: GridDataset,
        axis_index: int,
        axis: str,
        lo: object,
        hi: object,
    ) -> slice:
        # lo == hi pins: size 1, keep-dims (falls out of the general
        # inclusive-window resolution).
        return _inclusive_window(self, lo, hi, ds.shape[axis_index], f"axis {axis}")

    def _handle_stack(self, ds: StackDataset) -> StackDataset:
        return self._slice_stack(ds)

    def _derive_grid_axis(
        self, param: Parameter, ds: GridDataset, axis_index: int
    ) -> None:
        param.set_derived((0, ds.shape[axis_index] - 1))

    def _refresh_stack_domains(self, ds: StackDataset) -> None:
        ndim = ds.r.ndim
        if ndim == 1:
            self.params["point"].set_derived((0, ds.shape[0] - 1))
        elif ndim == 2:
            self.params["line"].set_derived((0, ds.shape[0] - 1))
            self.params["point"].set_derived((0, ds.shape[1] - 1))


@register_node(
    family="functions",
    icon="mdi.box-cutter-off",
    menu_path=("Functions", "Structural"),
    name="VSlice",
)
class VSliceNode(_StructuralBase):
    """Value-space slicing on grids: one inclusive coordinate window per
    axis, in the parameter's own current unit (converted to the axis
    scale's native unit for the pin/window comparison, exactly like the
    Reader's Slice (Value) materializer); ``lo == hi`` pins at the
    *nearest* scale point.  Stacks carry no per-axis coordinates -- use
    Slice's index windows."""

    __slots__ = ("_native_spans",)

    _BOUND_KIND = ParamKind.RANGE

    def __init__(self, title: str | None = None) -> None:
        #: Per-axis (lo, hi, unit) in the *scale's* native unit, from
        #: the last refresh_domains -- kept so a live unit change on a
        #: window param (`_on_param_change`) can re-derive its
        #: bounds/derived default without waiting for the next
        #: stale-domains refresh (mirrors the Reader materializer's
        #: `_last_domains`).
        self._native_spans: dict[str, tuple[float, float, u.UnitBase, int]] = {}
        super().__init__(title)

    def _resolve_window(
        self,
        ds: GridDataset,
        axis_index: int,
        axis: str,
        lo: object,
        hi: object,
    ) -> slice:
        scale = ds.scales[axis_index]
        values = scale.value  # native scale values, in scale.unit
        param = self.params[axis]
        # A dimensionless scale (the raw-HDF path) carries no unit
        # to convert onto -- compare the window's bare numbers, exactly
        # like the Reader materializer's raw path.
        if param.unit is not None and scale.unit.physical_type != "dimensionless":
            span = u.Quantity([lo, hi], param.unit).to(scale.unit)
            scale_lo, scale_hi = float(span[0].value), float(span[1].value)
        else:
            scale_lo, scale_hi = float(lo), float(hi)
        if lo == hi:
            index = int(np.argmin(np.abs(values - scale_lo)))
            return slice(index, index + 1)  # pin at the nearest point
        # A window endpoint typed as an exact 0 or pi must still take a
        # remeshed scale point a round-off away from it: widen the
        # closed window by the alignment tolerance of one grid spacing.
        tol = live_rtol() * cell_size(values)
        selected = (values >= scale_lo - tol) & (values <= scale_hi + tol)
        require(
            self,
            bool(np.any(selected)),
            f"axis {axis}: no scale points in [{lo}, {hi}] ({param.unit})",
        )
        indices = np.nonzero(selected)[0]
        return slice(int(indices[0]), int(indices[-1]) + 1)

    def _handle_stack(self, ds: StackDataset) -> StackDataset:
        raise evaluation_error(
            self,
            "VSlice applies to grids; use Slice's point/line index windows on a stack",
        )

    def _derive_grid_axis(
        self, param: Parameter, ds: GridDataset, axis_index: int
    ) -> None:
        scale = ds.scales[axis_index]
        lo, hi = float(np.min(scale.value)), float(np.max(scale.value))
        self._native_spans[AXIS_NAMES[axis_index]] = (lo, hi, scale.unit, int(scale.size))
        self._apply_derived_from_native(param, lo, hi, scale.unit, int(scale.size))

    @staticmethod
    def _apply_derived_from_native(
        param: Parameter,
        lo: float,
        hi: float,
        native_unit: u.UnitBase | None,
        size: int = 2,
    ) -> None:
        """Convert a native-unit ``(lo, hi)`` span into ``param``'s
        *current* unit and write ``minimum``/``maximum``/``derived``
        via the quiet setters, like the Reader materializer's
        equivalent, so this routine bookkeeping never fires the change
        hook (never a user edit).

        A dimensionless native scale has no unit to convert from --
        the span is left as bare numbers, exactly like the Reader
        materializer's raw path.
        """
        if (
            param.unit is not None
            and native_unit is not None
            and native_unit.physical_type != "dimensionless"
        ):
            span = u.Quantity([lo, hi], native_unit).to(param.unit)
            lo, hi = float(span[0].value), float(span[1].value)
        # The bounds admit the alignment tolerance of one grid spacing
        # beyond the data extent, so a window typed as exactly 0 (or pi)
        # is accepted on a remeshed axis that starts a round-off away.
        slack = live_rtol() * abs(hi - lo) / max(size - 1, 1)
        param.set_bounds(lo - slack, hi + slack)
        param.set_derived((lo, hi))

    def _on_param_change(self, param: Parameter) -> None:
        """Re-derive a window param's bounds/derived default immediately
        on a live edit -- most notably a unit change: without this, a
        stale `minimum`/`maximum` (still in the old unit's numbers)
        would reject every value valid in the newly chosen unit."""
        span = self._native_spans.get(param.name)
        if span is not None:
            self._apply_derived_from_native(param, *span)
        super()._on_param_change(param)
