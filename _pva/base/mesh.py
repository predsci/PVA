"""The ``dataset(mesh)`` payload: native pyvista meshes in the graph.

SCHEMA (Graph Schema, Mesh Filters): a native pyvista dataset carried
through the graph exactly like any other ``dataset`` payload -- rtp
points, no frame metadata beyond the ``MESH_FRAME`` stamp pyvisual's
own render/filter machinery already understands
(``pyvisual.core.parsers.apply_mesh_transform``).  A `MeshDataset`
wraps one native mesh (:class:`pyvista.PolyData` /
:class:`~pyvista.UnstructuredGrid` / :class:`~pyvista.StructuredGrid` /
:class:`~pyvista.RectilinearGrid` / :class:`~pyvista.ImageData`) plus a
units sidecar (one :class:`~astropy.units.Unit` per point/cell array
name; a missing entry is dimensionless).

- :func:`to_mesh` **promotes** any other dataset payload (`GridDataset`
  / `StackDataset` / `FieldLines` / `SurfaceDataset`) to a
  `MeshDataset`; a `MeshDataset` promotes to itself.
- :func:`from_mesh` **demotes** a `MeshDataset` back to the best-match
  array-family payload (SCHEMA § Mesh Filters demotion rules) --
  cell data is always dropped (documented loss); ragged polylines are
  NaN-padded to the longest line.
- :func:`to_cartesian` / :func:`to_spherical` are the node-internal
  ``space`` round trip the Mesh Filters family uses for geometry that
  is only meaningful in physical (Cartesian) space (warp, glyphs,
  streamlines, normals): points move via pyvisual's own
  ``apply_mesh_transform``, and every 3-component point/cell array is
  rotated between the local (r̂, θ̂, φ̂) basis and (x̂, ŷ, ẑ) using
  pyvisual's ``cartesian_to_spherical_vec`` / ``spherical_to_cartesian_vec``
  (pyvisual's names are inverted: the former maps rtp -> xyz).

pyvista is imported **lazily** inside every function that needs it
(``TYPE_CHECKING`` for annotations, ``mesh`` typed ``Any`` at runtime)
so ``import _pva.base`` stays pyvista-free (precedent: ``shapes.py``,
``leaves.py``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from astropy import units as u

from . import geometry
from .dataset import (
    VECTOR_COMPONENTS,
    FieldLines,
    GridDataset,
    StackDataset,
    SurfaceDataset,
    VolumeDataset,
)
from .errors import ValidationError
from .quantity import to_unit
from .stacktime import broadcast_time

if TYPE_CHECKING:
    import pyvista as pv

__all__ = [
    "MeshDataset",
    "expand_array_name",
    "vector_groups",
    "to_mesh",
    "from_mesh",
    "to_cartesian",
    "to_spherical",
    "is_lines_only",
]


def expand_array_name(name: str, ncomp: int) -> tuple[str, ...]:
    """The naming vocabulary for one mesh array: a scalar array keeps
    its name; a 3-component array ``X`` splits into ``X_r`` / ``X_t`` /
    ``X_p``; any other component count splits ``X_0 .. X_{k-1}``.

    Shared by :meth:`MeshDataset.components`, :func:`from_mesh`, and
    ``models/payload.py``'s mesh summary, so all three agree on one
    vocabulary.
    """
    if ncomp == 1:
        return (name,)
    if ncomp == 3:
        return (f"{name}_r", f"{name}_t", f"{name}_p")
    return tuple(f"{name}_{i}" for i in range(ncomp))


def vector_groups(names: Iterable[str]) -> tuple[str, ...]:
    """The three-component groups present in ``names``: every base
    ``X`` whose ``X_r``, ``X_t`` and ``X_p`` all appear, in order of
    first appearance.  The inverse of :func:`expand_array_name` for a
    3-component array."""
    names = tuple(names)
    present = set(names)
    groups: list[str] = []
    for name in names:
        if not name.endswith(("_r", "_t", "_p")):
            continue
        base = name[:-2]
        if base and base not in groups and all(
            f"{base}{suffix}" in present for suffix in ("_r", "_t", "_p")
        ):
            groups.append(base)
    return tuple(groups)


def is_lines_only(mesh: Any) -> bool:
    """Whether ``mesh`` is a :class:`pyvista.PolyData` made only of
    polylines -- at least one line and no faces, vertices or strips --
    so a Plot has no surface to shade and only the line look applies.
    ``False`` for every other dataset type."""
    import pyvista as pv

    if not isinstance(mesh, pv.PolyData):
        return False
    return int(mesh.n_lines) > 0 and int(mesh.n_cells) == int(mesh.n_lines)


def _ncomp(arr: np.ndarray) -> int:
    return 1 if arr.ndim == 1 else int(arr.shape[1])


# ---------------------------------------------------------------------------
# MeshDataset
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MeshDataset:
    """The ``dataset(mesh)`` payload: one native pyvista dataset in rtp.

    Parameters
    ----------
    mesh : pyvista.DataSet or pyvista.MultiBlock
        The native mesh.  A `~pyvista.MultiBlock` is **combined**
        (``.combine()``) at construction and never stored as such.
    units : mapping of str to unit-like, optional
        Unit per point/cell array name; an array missing from this
        mapping is dimensionless.  Points are always ``(R_sun, rad,
        rad)``.

    Raises
    ------
    ValidationError
        If ``mesh.user_dict["MESH_FRAME"]`` is set to anything other
        than ``"spherical"`` (absent is stamped, not rejected).
    """

    mesh: Any
    units: Mapping[str, u.UnitBase] = field(default_factory=dict)

    def __post_init__(self) -> None:
        import pyvista as pv

        mesh = self.mesh
        if isinstance(mesh, pv.MultiBlock):
            mesh = mesh.combine()
        frame = mesh.user_dict.get("MESH_FRAME")
        if frame is None:
            mesh.user_dict["MESH_FRAME"] = "spherical"
        elif frame != "spherical":
            raise ValidationError(
                "a MeshDataset payload must be in the spherical frame "
                f"(rtp points); got MESH_FRAME={frame!r}"
            )
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(
            self,
            "units",
            MappingProxyType(
                {name: u.Unit(unit) for name, unit in dict(self.units).items()}
            ),
        )

    # -- structure -----------------------------------------------------

    @property
    def n_points(self) -> int:
        """The mesh's point count."""
        return int(self.mesh.n_points)

    @property
    def n_cells(self) -> int:
        """The mesh's cell count."""
        return int(self.mesh.n_cells)

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes (``pyvista``'s own KiB estimate)."""
        return int(self.mesh.actual_memory_size) * 1024

    def point_arrays(self) -> tuple[tuple[str, int, str], ...]:
        """``(name, ncomp, dtype)`` for every point array, in order."""
        return tuple(
            (name, _ncomp(arr), str(arr.dtype))
            for name, arr in (
                (n, np.asarray(self.mesh.point_data[n])) for n in self.mesh.point_data
            )
        )

    def cell_arrays(self) -> tuple[tuple[str, int, str], ...]:
        """``(name, ncomp, dtype)`` for every cell array, in order."""
        return tuple(
            (name, _ncomp(arr), str(arr.dtype))
            for name, arr in (
                (n, np.asarray(self.mesh.cell_data[n])) for n in self.mesh.cell_data
            )
        )

    def components(self) -> tuple[str, ...]:
        """The demotion vocabulary's *value* names, from point-array
        metadata only (cell data never contributes -- it is always
        dropped on demotion)."""
        names: list[str] = []
        for name, ncomp, _dtype in self.point_arrays():
            names.extend(expand_array_name(name, ncomp))
        return tuple(names)

    def with_mesh(self, mesh: Any) -> MeshDataset:
        """A new payload wrapping ``mesh``, same units, re-stamped."""
        return MeshDataset(mesh, self.units)


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------


def to_mesh(payload: object) -> MeshDataset:
    """Promote any dataset payload to a `MeshDataset` (identity on one
    already).

    Raises
    ------
    ValidationError
        If ``payload`` is not a promotable dataset payload, a vector
        grid's three value arrays do not share a convertible unit, or
        a stack's point-array rank is not 1/2/3.
    """
    if isinstance(payload, MeshDataset):
        return payload
    if isinstance(payload, VolumeDataset):
        raise ValidationError(
            "a dataset(volume) cannot be promoted to a mesh; volumes are "
            "for rendering only (Plot)"
        )
    import pyvista as pv

    if isinstance(payload, GridDataset):
        return _grid_to_mesh(payload, pv)
    if isinstance(payload, FieldLines):
        return _polylines_to_mesh(payload, pv)
    if isinstance(payload, SurfaceDataset):
        return _surface_to_mesh(payload, pv)
    if isinstance(payload, StackDataset):
        ndim = payload.r.ndim
        if ndim == 1:
            return _point_cloud_to_mesh(payload, pv)
        if ndim == 2:
            return _polylines_to_mesh(payload, pv)
        if ndim == 3:
            return _structured_to_mesh(payload, pv)
        raise ValidationError(
            f"cannot promote a stack of point-array rank {ndim} to a mesh"
        )
    raise ValidationError(f"{type(payload).__name__} cannot be promoted to a mesh")


def _grid_to_mesh(ds: GridDataset, pv: Any) -> MeshDataset:
    r = geometry._axis_native(ds.r, u.R_sun)
    t = geometry._axis_native(ds.t, u.rad)
    p = geometry._axis_native(ds.p, u.rad)
    mesh = pv.RectilinearGrid(r, t, p)
    units: dict[str, u.UnitBase] = {}
    if ds.variant == "scalar":
        ((name, q),) = ds.values.items()
        mesh.point_data[name] = np.asarray(q.value).ravel(order="F")
        units[name] = q.unit
    elif ds.is_vector or set(VECTOR_COMPONENTS) <= set(ds.values):
        # The three canonical component arrays become one 3-component
        # ``vector`` array, whether they are the grid's only arrays (the
        # vector variant) or ride alongside extra scalar arrays (a multi
        # grid built by attaching a value set to a vector field); every
        # other array is written as its own scalar.
        mesh.point_data["vector"], units["vector"] = _vector_columns(ds)
        for name, q in ds.values.items():
            if name in VECTOR_COMPONENTS:
                continue
            mesh.point_data[name] = np.asarray(q.value).ravel(order="F")
            units[name] = q.unit
    elif ds.variant == "multi":
        for name, q in ds.values.items():
            mesh.point_data[name] = np.asarray(q.value).ravel(order="F")
            units[name] = q.unit
    return MeshDataset(mesh, units)


def _vector_columns(ds: GridDataset) -> tuple[np.ndarray, u.UnitBase]:
    """The grid's canonical component arrays as one flattened
    ``(N, 3)`` array in the first component's unit."""
    unit0 = ds.values[VECTOR_COMPONENTS[0]].unit
    try:
        cols = [
            to_unit(ds.values[k], unit0).value.ravel(order="F")
            for k in VECTOR_COMPONENTS
        ]
    except ValidationError as exc:
        raise ValidationError(
            "promoting a vector grid to a mesh requires its three "
            f"value arrays to share a convertible unit: {exc}"
        ) from exc
    return np.column_stack(cols), unit0


def _rtp_native_points(ds: StackDataset) -> np.ndarray:
    """``ds``'s ``(r, t, p)`` point arrays as one native ``(..., 3)``
    array (native units: dimensionless as-is, else R_sun/rad/rad),
    preserving the point arrays' own shape (no flattening)."""
    r = geometry._axis_native(ds.r, u.R_sun)
    t = geometry._axis_native(ds.t, u.rad)
    p = geometry._axis_native(ds.p, u.rad)
    return np.stack([r, t, p], axis=-1)


def _mesh_values(ds: StackDataset) -> dict[str, np.ndarray]:
    return {name: np.asarray(q.value) for name, q in ds.values.items()}


def _point_cloud_to_mesh(ds: StackDataset, pv: Any) -> MeshDataset:
    points = _rtp_native_points(ds).reshape(-1, 3)
    mesh = pv.PolyData(points)
    units: dict[str, u.UnitBase] = {}
    for name, q in ds.values.items():
        mesh.point_data[name] = np.asarray(q.value).reshape(-1)
        units[name] = q.unit
    if ds.time is not None:
        mesh.point_data["time"] = broadcast_time(ds).reshape(-1)
        units["time"] = u.day
    return MeshDataset(mesh, units)


def _polylines_to_mesh(ds: StackDataset, pv: Any) -> MeshDataset:
    """One polyline per row of a 2-D ``(M, N)`` point stack (FieldLines
    or a plain 2-D stack); NaN-padded points are dropped per line, and
    an all-NaN line is skipped entirely. A time scale (per-line
    stamp) is broadcast across each line's points and dropped
    right alongside the same NaN-padded entries."""
    rtp = _rtp_native_points(ds)  # (M, N, 3)
    values = _mesh_values(ds)
    has_time = ds.time is not None
    time_bcast = broadcast_time(ds) if has_time else None
    point_chunks: list[np.ndarray] = []
    value_chunks: dict[str, list[np.ndarray]] = {name: [] for name in values}
    time_chunks: list[np.ndarray] = []
    connectivity: list[int] = []
    offset = 0
    for i in range(rtp.shape[0]):
        row = rtp[i]
        finite = np.all(np.isfinite(row), axis=-1)
        n = int(np.count_nonzero(finite))
        if n == 0:
            continue
        point_chunks.append(row[finite])
        connectivity.append(n)
        connectivity.extend(range(offset, offset + n))
        offset += n
        for name, arr in values.items():
            value_chunks[name].append(arr[i][finite])
        if has_time:
            time_chunks.append(time_bcast[i][finite])
    points = (
        np.concatenate(point_chunks, axis=0)
        if point_chunks
        else np.zeros((0, 3), dtype=np.float64)
    )
    lines = np.array(connectivity, dtype=np.int64) if connectivity else None
    mesh = pv.PolyData(points, lines=lines)
    units: dict[str, u.UnitBase] = {}
    for name, chunks in value_chunks.items():
        mesh.point_data[name] = (
            np.concatenate(chunks, axis=0) if chunks else np.zeros(0)
        )
        units[name] = ds.values[name].unit
    if has_time:
        mesh.point_data["time"] = (
            np.concatenate(time_chunks, axis=0) if time_chunks else np.zeros(0)
        )
        units["time"] = u.day
    return MeshDataset(mesh, units)


def _surface_to_mesh(ds: SurfaceDataset, pv: Any) -> MeshDataset:
    points = _rtp_native_points(ds)
    mesh = pv.PolyData(points, faces=np.asarray(ds.faces, dtype=np.int64))
    units: dict[str, u.UnitBase] = {}
    for name, q in ds.values.items():
        mesh.point_data[name] = np.asarray(q.value).reshape(-1)
        units[name] = q.unit
    if ds.time is not None:
        mesh.point_data["time"] = broadcast_time(ds).reshape(-1)
        units["time"] = u.day
    return MeshDataset(mesh, units)


def _structured_to_mesh(ds: StackDataset, pv: Any) -> MeshDataset:
    r = geometry._axis_native(ds.r, u.R_sun)
    t = geometry._axis_native(ds.t, u.rad)
    p = geometry._axis_native(ds.p, u.rad)
    mesh = pv.StructuredGrid(r, t, p)
    units: dict[str, u.UnitBase] = {}
    for name, q in ds.values.items():
        mesh.point_data[name] = np.asarray(q.value).ravel(order="F")
        units[name] = q.unit
    if ds.time is not None:
        mesh.point_data["time"] = broadcast_time(ds).ravel(order="F")
        units["time"] = u.day
    return MeshDataset(mesh, units)


# ---------------------------------------------------------------------------
# Demotion
# ---------------------------------------------------------------------------


def from_mesh(ds: MeshDataset) -> GridDataset | StackDataset:
    """Demote a `MeshDataset` to the best-match array-family payload
    (SCHEMA § Mesh Filters demotion rules).  Cell data is always
    dropped (documented loss).  A promoted stack's ``time`` scale
    comes back as an ordinary ``"time"`` *value* array, not a
    scale -- also documented loss; Set Time restores it directly (it
    drops the colliding ``"time"`` value array itself when attaching
    the scale, rather than erroring on the reserved-name collision).

    Raises
    ------
    ValidationError
        If the wrapped mesh type has no demotion rule (a `MultiBlock`
        never reaches here -- combined at `MeshDataset` construction).
    """
    import pyvista as pv

    mesh = ds.mesh
    if isinstance(mesh, pv.RectilinearGrid):
        return _demote_rectilinear(ds)
    if isinstance(mesh, pv.StructuredGrid):
        return _demote_structured(ds)
    if isinstance(mesh, pv.PolyData):
        return _demote_polydata(ds)
    if isinstance(mesh, (pv.UnstructuredGrid, pv.ImageData)):
        return _points_only_stack(ds)
    raise ValidationError(f"cannot demote a mesh of type {type(mesh).__name__}")


def _expand_point_values(
    ds: MeshDataset,
    *,
    reshape: tuple[int, ...] | None = None,
    order: str = "C",
) -> dict[str, u.Quantity]:
    """Every point array, split per the naming vocabulary
    (:func:`expand_array_name`) and optionally reshaped (grid-shaped
    demotions reshape ``(N,)`` per-component slices back to
    ``(nr, nt, np)`` / ``dimensions``, F-order to match the pyvista
    flatten convention)."""
    mesh = ds.mesh
    out: dict[str, u.Quantity] = {}
    for name in mesh.point_data:
        arr = np.asarray(mesh.point_data[name])
        unit = ds.units.get(name, u.dimensionless_unscaled)
        ncomp = _ncomp(arr)
        for i, comp_name in enumerate(expand_array_name(name, ncomp)):
            comp_arr = arr if ncomp == 1 else arr[:, i]
            if reshape is not None:
                comp_arr = comp_arr.reshape(reshape, order=order)
            out[comp_name] = u.Quantity(comp_arr, unit)
    return out


def _demote_rectilinear(ds: MeshDataset) -> GridDataset:
    """Demote a RectilinearGrid mesh to a `GridDataset`: a lone
    3-component point array demotes to the **canonical** vector variant
    (its three columns become the literal ``VECTOR_COMPONENTS`` keys,
    matching :func:`_grid_to_mesh`'s own round trip); every other
    point-array layout (0, 1, or several scalar/N-component arrays)
    demotes to a plain scalar/multi grid via the shared expansion
    vocabulary -- no positional heuristics, and no meshgridded
    `StackDataset` fallback (that ambiguous-count case is now just
    another valid multi-variant grid)."""
    mesh = ds.mesh
    r_scale = np.asarray(mesh.x)
    t_scale = np.asarray(mesh.y)
    p_scale = np.asarray(mesh.z)
    shape = (r_scale.size, t_scale.size, p_scale.size)
    r_q = u.Quantity(r_scale, u.R_sun)
    t_q = u.Quantity(t_scale, u.rad)
    p_q = u.Quantity(p_scale, u.rad)
    names = list(mesh.point_data.keys())
    if len(names) == 1:
        arr = np.asarray(mesh.point_data[names[0]])
        if _ncomp(arr) == 3:
            unit = ds.units.get(names[0], u.dimensionless_unscaled)
            values = {
                key: u.Quantity(arr[:, i].reshape(shape, order="F"), unit)
                for i, key in enumerate(VECTOR_COMPONENTS)
            }
            return GridDataset(r_q, t_q, p_q, values)
    values = _expand_point_values(ds, reshape=shape, order="F")
    if "vector" in names and _ncomp(np.asarray(mesh.point_data["vector"])) == 3:
        # A ``vector`` array among other arrays came from a grid that
        # carried the canonical components alongside extra scalars
        # (:func:`_grid_to_mesh`); hand its columns back under those
        # canonical keys so a re-promotion finds the vector again.
        for i, key in enumerate(VECTOR_COMPONENTS):
            values[key] = values.pop(expand_array_name("vector", 3)[i])
    return GridDataset(r_q, t_q, p_q, values)


def _demote_structured(ds: MeshDataset) -> StackDataset:
    mesh = ds.mesh
    dims = tuple(mesh.dimensions)
    pts = np.asarray(mesh.points)
    r = pts[:, 0].reshape(dims, order="F")
    t = pts[:, 1].reshape(dims, order="F")
    p = pts[:, 2].reshape(dims, order="F")
    values = _expand_point_values(ds, reshape=dims, order="F")
    return StackDataset(
        u.Quantity(r, u.R_sun), u.Quantity(t, u.rad), u.Quantity(p, u.rad), values
    )


def _points_only_stack(ds: MeshDataset) -> StackDataset:
    mesh = ds.mesh
    pts = np.asarray(mesh.points)
    r, t, p = pts[:, 0], pts[:, 1], pts[:, 2]
    values = _expand_point_values(ds)
    return StackDataset(
        u.Quantity(r, u.R_sun), u.Quantity(t, u.rad), u.Quantity(p, u.rad), values
    )


def _fieldlines_from_polylines(ds: MeshDataset) -> FieldLines | None:
    """Reconstruct `FieldLines` from a PolyData's ``lines`` connectivity.

    Lines of different lengths are NaN-padded to the longest one (each
    line's points fill its leading slots, so every row has a finite
    prefix followed by a NaN tail; a zero-length cell is an all-NaN
    row). Integer and boolean point arrays are cast to float64 so the
    padding can be NaN. ``None`` only when the mesh has no line cells."""
    mesh = ds.mesh
    conn = np.asarray(mesh.lines)
    line_indices: list[np.ndarray] = []
    idx = 0
    while idx < conn.size:
        n = int(conn[idx])
        idx += 1
        line_indices.append(conn[idx : idx + n])
        idx += n
    if not line_indices:
        return None
    n_lines = len(line_indices)
    lengths = np.array([ix.size for ix in line_indices], dtype=np.int64)
    width = max(1, int(lengths.max()))
    flat = np.concatenate(line_indices).astype(np.int64)
    rows = np.repeat(np.arange(n_lines), lengths)
    cols = np.arange(flat.size) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    pts = np.asarray(mesh.points)

    def _padded(source: np.ndarray) -> np.ndarray:
        src = np.asarray(source)
        if not np.issubdtype(src.dtype, np.floating):
            src = src.astype(np.float64)
        out = np.full((n_lines, width), np.nan, dtype=src.dtype)
        out[rows, cols] = src[flat]
        return out

    r = _padded(pts[:, 0])
    t = _padded(pts[:, 1])
    p = _padded(pts[:, 2])
    values: dict[str, u.Quantity] = {}
    for name in mesh.point_data:
        arr = np.asarray(mesh.point_data[name])
        unit = ds.units.get(name, u.dimensionless_unscaled)
        ncomp = _ncomp(arr)
        for i, comp_name in enumerate(expand_array_name(name, ncomp)):
            comp = arr if ncomp == 1 else arr[:, i]
            values[comp_name] = u.Quantity(_padded(comp), unit)
    return FieldLines(
        u.Quantity(r, u.R_sun), u.Quantity(t, u.rad), u.Quantity(p, u.rad), values
    )


def _demote_polydata(ds: MeshDataset) -> StackDataset:
    mesh = ds.mesh
    if mesh.n_faces > 0:
        pts = np.asarray(mesh.points)
        r, t, p = pts[:, 0], pts[:, 1], pts[:, 2]
        values = _expand_point_values(ds)
        return SurfaceDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            values,
            faces=np.asarray(mesh.faces, dtype=np.int64),
        )
    if mesh.n_lines > 0:
        fieldlines = _fieldlines_from_polylines(ds)
        if fieldlines is not None:
            return fieldlines
    return _points_only_stack(ds)


# ---------------------------------------------------------------------------
# Frame helpers (the node-internal ``space`` round trip)
# ---------------------------------------------------------------------------


def _theta_phi(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points)
    return pts[:, 1], pts[:, 2]


def _rotate_vector_arrays(
    data_obj: Any, t: np.ndarray, p: np.ndarray, *, to_cartesian: bool
) -> None:
    """Rotate every 3-component array of ``data_obj`` (a pyvista
    ``point_data`` / ``cell_data`` mapping) between the local
    (r̂, θ̂, φ̂) basis and (x̂, ŷ, ẑ), evaluated at each entry's
    ``(t, p)``.

    pyvisual's names are inverted (as in ``geometry.spherical_basis_to_xyz``):
    ``cartesian_to_spherical_vec`` maps rtp -> xyz and
    ``spherical_to_cartesian_vec`` maps xyz -> rtp."""
    from pyvisual.utils.geometry import (
        cartesian_to_spherical_vec,
        spherical_to_cartesian_vec,
    )

    fn = cartesian_to_spherical_vec if to_cartesian else spherical_to_cartesian_vec
    for name in list(data_obj.keys()):
        arr = np.asarray(data_obj[name])
        if arr.ndim == 2 and arr.shape[1] == 3:
            a, b, c = fn(arr[:, 0], arr[:, 1], arr[:, 2], t, p)
            data_obj[name] = np.column_stack([a, b, c])


def _has_vector_array(data_obj: Any) -> bool:
    """True iff a pyvista ``point_data``/``cell_data`` mapping holds at
    least one 3-component array -- gates the (non-trivial)
    ``cell_centers()`` call in :func:`to_cartesian`/:func:`to_spherical`
    so it only runs when there is a cell-data vector array to rotate."""
    for name in data_obj:
        arr = np.asarray(data_obj[name])
        if arr.ndim == 2 and arr.shape[1] == 3:
            return True
    return False


def to_cartesian(ds: MeshDataset) -> pv.DataSet:
    """Node-internal rtp -> Cartesian round trip.

    Points move via pyvisual's ``apply_mesh_transform`` (a
    `~pyvista.Grid` becomes a `~pyvista.StructuredGrid`, fine); every
    3-component point/cell array is rotated from the local
    (r̂, θ̂, φ̂) basis to (x̂, ŷ, ẑ) using pyvisual's
    ``cartesian_to_spherical_vec`` (pyvisual's names are inverted),
    evaluated at each point's (or cell center's) original (θ, φ).  The
    result is re-stamped ``MESH_FRAME='cartesian'``.

    ``apply_mesh_transform`` returns the *same* object, uncopied, when
    ``mesh.is_empty`` (no transform needed) -- the caller's payload mesh
    would otherwise be stamped and rotated in place, violating the
    immutability-by-convention invariant; guarded here with an explicit
    copy in that case.
    """
    from pyvisual.core.parsers import apply_mesh_transform

    mesh = ds.mesh
    t_pts, p_pts = _theta_phi(mesh.points)
    has_cell_vectors = mesh.n_cells > 0 and _has_vector_array(mesh.cell_data)
    if has_cell_vectors:
        t_cells, p_cells = _theta_phi(mesh.cell_centers().points)
    cart = apply_mesh_transform(mesh, "spherical", "cartesian")
    if cart is mesh:
        cart = mesh.copy()
    cart.user_dict.update(MESH_FRAME="cartesian")
    _rotate_vector_arrays(cart.point_data, t_pts, p_pts, to_cartesian=True)
    if has_cell_vectors:
        _rotate_vector_arrays(cart.cell_data, t_cells, p_cells, to_cartesian=True)
    return cart


def to_spherical(mesh: pv.DataSet, units: Mapping[str, u.UnitBase]) -> MeshDataset:
    """Inverse of :func:`to_cartesian`: converts ``mesh``'s points back
    to rtp (φ wrapped to ``[0, 2*pi)`` by pyvisual's own
    ``cartesian_to_spherical``) and rotates every 3-component array
    back to the local spherical basis, then wraps the result as a
    `MeshDataset` re-stamped ``MESH_FRAME='spherical'``.

    Guards the same ``apply_mesh_transform`` same-object case as
    :func:`to_cartesian` -- see its docstring.
    """
    from pyvisual.core.parsers import apply_mesh_transform

    out = apply_mesh_transform(mesh, "cartesian", "spherical")
    if out is mesh:
        out = mesh.copy()
    out.user_dict.update(MESH_FRAME="spherical")
    t_pts, p_pts = _theta_phi(out.points)
    has_cell_vectors = out.n_cells > 0 and _has_vector_array(out.cell_data)
    if has_cell_vectors:
        t_cells, p_cells = _theta_phi(out.cell_centers().points)
    _rotate_vector_arrays(out.point_data, t_pts, p_pts, to_cartesian=False)
    if has_cell_vectors:
        _rotate_vector_arrays(out.cell_data, t_cells, p_cells, to_cartesian=False)
    return MeshDataset(out, units)
