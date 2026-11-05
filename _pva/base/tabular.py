"""A 2-D read-only projection of one payload component (SCHEMA, "Node
representation (graphical)": the table icon's pop-out values window).

:func:`table_for` is the dispatcher: given a payload and a component
name (``""`` for a primitive's own value), it builds either a
:class:`LongTable` (one row per point, columns of 1-D arrays -- a
stack/fieldlines/surface/mesh component, a grid's 1-D reduction, or a
bare array/number) or a :class:`SlabTable` (a 2-D reduction of a grid
or n-D array component, with any extra axes pinned to a single index).
Neither class copies the underlying arrays beyond what a reshape/take
view needs -- a fieldlines table of a million points costs no more
than its own coordinate reshapes.

Reused from :mod:`.dataset` / :mod:`.mesh` / :mod:`.stacktime` /
:mod:`.primitives`: ``GridDataset.component`` / ``StackDataset``
fields, ``MeshDataset.point_arrays()`` + ``expand_array_name``,
``stacktime.broadcast_time`` + ``iso_from_mjd``.  Every failure raises
`~_pva.base.errors.ValidationError`.  Qt-free throughout -- the Qt
table model consuming :class:`Table` lives in
:mod:`_pva.views.table_view`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from astropy import units as u

from .audio import AudioSignal
from .dataset import (
    AXIS_NAMES,
    POINT_COMPONENTS,
    SCALE_AXES,
    SCALE_COMPONENTS,
    FieldLines,
    GridDataset,
    StackDataset,
    SurfaceDataset,
)
from .errors import ValidationError
from .mesh import MeshDataset, expand_array_name
from .primitives import Array, Number, iso_from_mjd
from .stacktime import broadcast_time
from .summary import PayloadSummary

__all__ = [
    "Column",
    "Axis",
    "Table",
    "LongTable",
    "SlabTable",
    "table_for",
    "slab_axes",
    "format_cell",
    "component_info",
    "tsv",
]


@dataclass(frozen=True)
class Column:
    """One table column.

    Parameters
    ----------
    name : str
        The header text -- a component/array name (``"values"``,
        ``"points_r"``), an axis label (a slab column), or a bare
        vocabulary word (``"index"``, ``"time"``, ``"line"``).
    unit : str
        The column's unit, or ``""`` for a dimensionless/index/bare-
        label column.
    kind : str
        ``"index"`` | ``"coord"`` | ``"value"`` | ``"time"``.
    """

    name: str
    unit: str
    kind: str


@dataclass(frozen=True)
class Axis:
    """One pinned/free array axis of a slab.

    Parameters
    ----------
    name : str
        ``"r"`` / ``"theta"`` / ``"phi"`` (a grid axis) or ``"axis0"``,
        ``"axis1"``, ... (a bare array axis).
    size : int
        The axis's length.
    labels : tuple of str, optional
        One formatted scale value per index, or ``None`` for a bare
        (unlabeled) axis -- the window shows ``str(i)`` instead.
    unit : str
        The axis's own unit (``""`` for a bare array axis) -- distinct
        from any value component's unit, which never appears in a
        slab's row/column headers.
    """

    name: str
    size: int
    labels: tuple[str, ...] | None
    unit: str


class Table(Protocol):
    """What :class:`~_pva.views.table_view.DatasetTableModel` consumes."""

    columns: tuple[Column, ...]
    n_rows: int
    #: Slab: the row axis's formatted scale labels; long: ``None``
    #: (the model shows a bare row index instead).
    row_labels: tuple[str, ...] | None

    def cell(self, row: int, col: int) -> str:
        """The formatted text of one cell."""
        ...

    def raw(self, row: int, col: int) -> object:
        """The unformatted value of one cell (TSV copy / tests)."""
        ...


@dataclass(frozen=True)
class LongTable:
    """Columns of parallel 1-D arrays -- one row per point.

    Parameters
    ----------
    columns : tuple of Column
        In display order.
    n_rows : int
        The row count (every array in ``_data`` has this length).
    _data : tuple of ndarray
        One 1-D array per column, parallel to ``columns``. A ``time``
        column carries the raw MJD floats (:func:`~.stacktime.
        broadcast_time`'s own view) -- converted to ISO text lazily,
        per cell, in :meth:`cell`/:meth:`raw`, never materialized as a
        whole column (cells are computed per call, never materialized).
    row_labels : tuple of str, optional
        Always ``None`` -- a long table shows a bare row index.
    """

    columns: tuple[Column, ...]
    n_rows: int
    _data: tuple[np.ndarray, ...]
    row_labels: tuple[str, ...] | None = None

    def cell(self, row: int, col: int) -> str:
        if self.columns[col].kind == "time":
            return iso_from_mjd(float(self._data[col][row]))
        return format_cell(self._data[col][row])

    def raw(self, row: int, col: int) -> object:
        if self.columns[col].kind == "time":
            return iso_from_mjd(float(self._data[col][row]))
        return self._data[col][row]


@dataclass(frozen=True)
class SlabTable:
    """One 2-D reduction of a grid/array component.

    Parameters
    ----------
    columns : tuple of Column
        One per column of ``_data`` -- named by ``col_axis``'s label
        at that index (or a bare ``str(index)``).
    n_rows : int
        ``_data.shape[0]``.
    row_labels : tuple of str, optional
        ``row_axis``'s formatted scale labels, or ``None`` (bare).
    _data : ndarray
        The 2-D reduction (row axis first, column axis second; any
        other axis already pinned out).
    row_axis, col_axis : Axis
        The two free axes shown as rows/columns.
    pinned : tuple of Axis
        Every other free axis, reduced to a single index (the
        window's axis-bar spinners; the chosen index per axis name is
        the caller's own ``pins`` mapping, not stored here).
    """

    columns: tuple[Column, ...]
    n_rows: int
    row_labels: tuple[str, ...] | None
    _data: np.ndarray
    row_axis: Axis
    col_axis: Axis
    pinned: tuple[Axis, ...] = ()

    def cell(self, row: int, col: int) -> str:
        return format_cell(self._data[row, col])

    def raw(self, row: int, col: int) -> object:
        return self._data[row, col]


# ---------------------------------------------------------------------------
# format_cell
# ---------------------------------------------------------------------------


def format_cell(value: object) -> str:
    """Render one raw cell value as display text.

    Floats format ``%.6g`` (``nan``/``inf`` rendered as-is); ints,
    bools, and complex values use their own ``str()``; a string passes
    through unchanged (a time column's ISO text). NumPy scalars are
    unwrapped through the same branches (checked in an order that
    keeps ``np.bool_`` from ever falling into the integer branch).
    """
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return str(v)
        return f"{v:.6g}"
    if isinstance(value, (np.complexfloating, complex)):
        return str(complex(value))
    if isinstance(value, str):
        return value
    return str(value)


# ---------------------------------------------------------------------------
# slab_axes
# ---------------------------------------------------------------------------


def slab_axes(shape: tuple[int, int, int]) -> tuple[Axis, Axis, tuple[Axis, ...]]:
    """Choose a grid slab's row/column axes from ``shape`` alone.

    Free (size > 1) axes become the slab's row and column: the last
    two free axes in axis order (r, theta, phi) -- three free axes
    pins the first (r) and shows theta/phi; two free axes shows
    exactly those two, nothing pinned. Fewer than two free axes still
    yields a well-formed 2-D slab (a size-1 axis fills whichever of
    row/column has no free axis left to take), with nothing pinned --
    there is no additional free axis to reduce out.

    Returns
    -------
    (row_axis, col_axis, pinned_axes)
        Bare axes (``labels=None``, ``unit=""``) -- shape carries no
        scale data; a caller with the real dataset re-derives the
        labeled/unit-bearing :class:`Axis` triplet from these axes'
        ``name`` alone.
    """
    free = [i for i, n in enumerate(shape) if n > 1]
    if len(free) >= 2:
        row_idx, col_idx = free[-2], free[-1]
    elif len(free) == 1:
        row_idx = free[0]
        col_idx = next(i for i in range(3) if i != row_idx)
    else:
        row_idx, col_idx = 0, 1
    pinned_idx = [i for i in free if i not in (row_idx, col_idx)]

    def _bare(i: int) -> Axis:
        return Axis(AXIS_NAMES[i], shape[i], None, "")

    return _bare(row_idx), _bare(col_idx), tuple(_bare(i) for i in pinned_idx)


def _axis_labels(scale: u.Quantity) -> tuple[str, ...]:
    return tuple(format_cell(v) for v in scale.value)


# ---------------------------------------------------------------------------
# GridDataset
# ---------------------------------------------------------------------------


def _grid_scale_table(ds: GridDataset, name: str) -> LongTable:
    axis_idx = SCALE_AXES[name]
    scale = ds.scales[axis_idx]
    n = scale.size
    columns = (
        Column("index", "", "index"),
        Column(name, str(scale.unit), "coord"),
    )
    return LongTable(columns, n, (np.arange(n), scale.value))


def _grid_long_table(
    ds: GridDataset, component: str, values: u.Quantity, axis_idx: int
) -> LongTable:
    scale = ds.scales[axis_idx]
    n = ds.shape[axis_idx]
    columns = (
        Column("index", "", "index"),
        Column(AXIS_NAMES[axis_idx], str(scale.unit), "coord"),
        Column(component, str(values.unit), "value"),
    )
    data = (np.arange(n), scale.value, values.value.reshape(-1))
    return LongTable(columns, n, data)


def _grid_slab_table(
    ds: GridDataset, component: str, values: u.Quantity, pins: Mapping[str, int]
) -> SlabTable:
    shape = ds.shape
    row_bare, col_bare, pinned_bare = slab_axes(shape)
    row_idx = AXIS_NAMES.index(row_bare.name)
    col_idx = AXIS_NAMES.index(col_bare.name)
    pinned_idx = [AXIS_NAMES.index(a.name) for a in pinned_bare]

    def _full_axis(i: int) -> Axis:
        scale = ds.scales[i]
        return Axis(AXIS_NAMES[i], shape[i], _axis_labels(scale), str(scale.unit))

    row_axis = _full_axis(row_idx)
    col_axis = _full_axis(col_idx)
    pinned_axes = tuple(_full_axis(i) for i in pinned_idx)

    arr = values.value
    axis_map = list(range(3))
    # Reduce out every axis that is neither row nor column: the pinned
    # free axes at their chosen index, and any size-1 axis at 0 (a slice
    # grid keeps its reduced axis at size 1 rather than dropping it).
    reduce_idx = [i for i in range(3) if i not in (row_idx, col_idx)]
    for i in sorted(reduce_idx, reverse=True):
        pos = axis_map.index(i)
        idx = pins.get(AXIS_NAMES[i], 0)
        if not (0 <= idx < shape[i]):
            raise ValidationError(
                f"pin for axis {AXIS_NAMES[i]!r} out of range 0..{shape[i] - 1}"
            )
        arr = np.take(arr, idx, axis=pos)
        axis_map.pop(pos)
    row_pos, col_pos = axis_map.index(row_idx), axis_map.index(col_idx)
    if (row_pos, col_pos) != (0, 1):
        arr = np.transpose(arr, (row_pos, col_pos))

    columns = tuple(
        Column(
            col_axis.labels[j] if col_axis.labels is not None else str(j),
            col_axis.unit,
            "coord",
        )
        for j in range(shape[col_idx])
    )
    return SlabTable(
        columns, shape[row_idx], row_axis.labels, arr, row_axis, col_axis, pinned_axes
    )


def _grid_table(ds: GridDataset, component: str, pins: Mapping[str, int]) -> Table:
    if component in SCALE_COMPONENTS:
        return _grid_scale_table(ds, component)
    values = ds.component(component)
    free = [i for i, n in enumerate(ds.shape) if n > 1]
    if len(free) == 1:
        return _grid_long_table(ds, component, values, free[0])
    return _grid_slab_table(ds, component, values, pins)


# ---------------------------------------------------------------------------
# Stack family (StackDataset / FieldLines / SurfaceDataset)
# ---------------------------------------------------------------------------

#: Component names already carried by a stack table's own index/points/
#: time columns -- selecting one of these adds no extra value column
#: (the model highlights the existing column instead).
_STACK_BUILTIN_COMPONENTS: frozenset[str] = frozenset(
    {"points", "time", *POINT_COMPONENTS}
)


def _stack_table(ds: StackDataset, component: str) -> LongTable:
    shape = ds.shape
    columns: list[Column] = []
    data: list[np.ndarray] = []
    if isinstance(ds, FieldLines):
        line_idx, point_idx = (a.reshape(-1) for a in np.indices(shape))
        columns.append(Column("line", "", "index"))
        data.append(line_idx)
        columns.append(Column("point", "", "index"))
        data.append(point_idx)
    elif len(shape) == 1:
        columns.append(Column("index", "", "index"))
        data.append(np.arange(shape[0]))
    else:
        for i, idx_array in enumerate(np.indices(shape)):
            columns.append(Column(f"i{i}", "", "index"))
            data.append(idx_array.reshape(-1))
    for name, axis in zip(POINT_COMPONENTS, (ds.r, ds.t, ds.p)):
        columns.append(Column(name, str(axis.unit), "coord"))
        data.append(axis.value.reshape(-1))
    if ds.time is not None:
        columns.append(Column("time", "", "time"))
        data.append(broadcast_time(ds).reshape(-1))
    if component not in _STACK_BUILTIN_COMPONENTS:
        value = ds.component(component)
        columns.append(Column(component, str(value.unit), "value"))
        data.append(value.value.reshape(-1))
    n_rows = int(np.prod(shape))
    return LongTable(tuple(columns), n_rows, tuple(data))


# ---------------------------------------------------------------------------
# MeshDataset
# ---------------------------------------------------------------------------

#: Component names already carried by a mesh table's own index/points
#: columns.
_MESH_BUILTIN_COMPONENTS: frozenset[str] = frozenset(
    {"points", "points_r", "points_t", "points_p"}
)


def _mesh_value_column(ds: MeshDataset, component: str) -> tuple[np.ndarray, str]:
    for name, ncomp, _dtype in ds.point_arrays():
        names = expand_array_name(name, ncomp)
        if component in names:
            arr = np.asarray(ds.mesh.point_data[name])
            col = arr if ncomp == 1 else arr[:, names.index(component)]
            unit = str(ds.units.get(name, u.dimensionless_unscaled))
            return col, unit
    raise ValidationError(f"{component!r} is not a component of this mesh")


def _mesh_table(ds: MeshDataset, component: str) -> LongTable:
    n = ds.n_points
    pts = np.asarray(ds.mesh.points)
    columns = [
        Column("index", "", "index"),
        Column("points_r", "R_sun", "coord"),
        Column("points_t", "rad", "coord"),
        Column("points_p", "rad", "coord"),
    ]
    data: list[np.ndarray] = [np.arange(n), pts[:, 0], pts[:, 1], pts[:, 2]]
    if component not in _MESH_BUILTIN_COMPONENTS:
        col, unit = _mesh_value_column(ds, component)
        columns.append(Column(component, unit, "value"))
        data.append(col)
    return LongTable(tuple(columns), n, tuple(data))


# ---------------------------------------------------------------------------
# Primitives (Array / Number)
# ---------------------------------------------------------------------------


def _array_table(a: Array, pins: Mapping[str, int]) -> Table:
    q = a.quantity
    unit = str(q.unit)
    if q.ndim == 1:
        n = q.shape[0]
        columns = (Column("index", "", "index"), Column("values", unit, "value"))
        return LongTable(columns, n, (np.arange(n), q.value))

    shape = q.shape
    ndim = q.ndim
    row_dim, col_dim = ndim - 2, ndim - 1
    pinned_dims = list(range(ndim - 2))

    def _axis_name(i: int) -> str:
        return f"axis{i}"

    arr = q.value
    axis_map = list(range(ndim))
    for i in sorted(pinned_dims, reverse=True):
        pos = axis_map.index(i)
        idx = pins.get(_axis_name(i), 0)
        if not (0 <= idx < shape[i]):
            raise ValidationError(
                f"pin for {_axis_name(i)!r} out of range 0..{shape[i] - 1}"
            )
        arr = np.take(arr, idx, axis=pos)
        axis_map.pop(pos)
    row_pos, col_pos = axis_map.index(row_dim), axis_map.index(col_dim)
    if (row_pos, col_pos) != (0, 1):
        arr = np.transpose(arr, (row_pos, col_pos))

    row_axis = Axis(_axis_name(row_dim), shape[row_dim], None, "")
    col_axis = Axis(_axis_name(col_dim), shape[col_dim], None, "")
    pinned = tuple(Axis(_axis_name(i), shape[i], None, "") for i in pinned_dims)
    columns = tuple(Column(str(j), "", "value") for j in range(shape[col_dim]))
    return SlabTable(columns, shape[row_dim], None, arr, row_axis, col_axis, pinned)


def _number_table(n: Number) -> LongTable:
    unit = str(n.unit)
    columns = (Column("index", "", "index"), Column("value", unit, "value"))
    return LongTable(columns, 1, (np.zeros(1, dtype=int), np.array([n.value])))


def _audio_table(a: AudioSignal) -> LongTable:
    prefix = "mix " if a.voices else ""
    a = a.mixdown()
    n = a.frames
    index = np.arange(n)
    time = index / a.sample_rate
    if a.channels == 1:
        columns = (
            Column("index", "", "index"),
            Column("time", "s", "coord"),
            Column(f"{prefix}sample", "", "value"),
        )
        return LongTable(columns, n, (index, time, a.samples))
    columns = (
        Column("index", "", "index"),
        Column("time", "s", "coord"),
        Column(f"{prefix}left", "", "value"),
        Column(f"{prefix}right", "", "value"),
    )
    return LongTable(columns, n, (index, time, a.samples[:, 0], a.samples[:, 1]))


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def table_for(
    payload: object, component: str = "", pins: Mapping[str, int] | None = None
) -> Table:
    """Build the read-only table for one payload component.

    Parameters
    ----------
    payload : object
        A dataset or primitive payload.
    component : str, optional
        The component name (``ds.components()`` vocabulary); ``""``
        (the default) means "the payload itself" -- only meaningful
        for `Array` / `Number`.
    pins : mapping of str to int, optional
        Per-axis-name pinned index override for a grid/array slab
        (default 0 for every pinned axis).

    Raises
    ------
    ValidationError
        If ``payload`` carries no tabular view (a generator handle, a
        `~_pva.base.leaves.RenderSpec`, ``None``, ...), the component
        name is unknown, or a pin is out of range.
    """
    pins = pins or {}
    if isinstance(payload, MeshDataset):
        return _mesh_table(payload, component)
    if isinstance(payload, (FieldLines, SurfaceDataset, StackDataset)):
        return _stack_table(payload, component)
    if isinstance(payload, GridDataset):
        return _grid_table(payload, component, pins)
    if isinstance(payload, Array):
        return _array_table(payload, pins)
    if isinstance(payload, Number):
        return _number_table(payload)
    if isinstance(payload, AudioSignal):
        return _audio_table(payload)
    raise ValidationError(f"no tabular view for {type(payload).__name__}")


# ---------------------------------------------------------------------------
# Window header rows + TSV copy
# ---------------------------------------------------------------------------


def component_info(summary: PayloadSummary, component: str) -> list[tuple[str, str]]:
    """The ``(label, text)`` rows for the table window's info header:
    Payload, Component, Role, Shape, Dtype, Unit (``"—"`` when blank).

    ``component == ""`` reads the summary's own shape/dtype/unit (a
    primitive with no addressable components); otherwise the matching
    `~_pva.base.summary.ComponentSummary` is looked up by name.
    """
    rows: list[tuple[str, str]] = [("Payload", summary.caption)]
    if component == "":
        rows.append(("Component", "values"))
        shape, dtype, unit = summary.shape, summary.dtype, summary.unit
        role = "value"
    else:
        comp = next((c for c in summary.components if c.name == component), None)
        rows.append(("Component", component))
        if comp is None:
            return rows
        shape, dtype, unit, role = comp.shape, comp.dtype, comp.unit, comp.role
    rows.append(("Role", role))
    rows.append(("Shape", str(tuple(shape)) if shape is not None else "—"))
    rows.append(("Dtype", dtype or "—"))
    rows.append(("Unit", unit or "—"))
    return rows


def tsv(table: Table, rows: Iterable[int], cols: Iterable[int]) -> str:
    """``table``'s selection (``rows`` x ``cols``) as tab-separated
    text, with a header line (``"name [unit]"``, unit omitted when
    blank)."""
    cols = list(cols)

    def _header(c: int) -> str:
        col = table.columns[c]
        return f"{col.name} [{col.unit}]" if col.unit else col.name

    lines = ["\t".join(_header(c) for c in cols)]
    for r in rows:
        lines.append("\t".join(table.cell(r, c) for c in cols))
    return "\n".join(lines)
