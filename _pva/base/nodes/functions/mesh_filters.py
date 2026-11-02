"""Mesh Filters: one node per pyvista filter (SCHEMA § Mesh Filters).

Plain `FunctionNode`\\ s -- no engine, pure and deterministic, in
memory.  Every node's ``x`` port accepts any dataset (``Kind("dataset")``,
subtype-agnostic) and promotes it via
:func:`~_pva.base.mesh.to_mesh`; the output is always
``dataset(mesh)`` except **From Mesh** (whose whole job is the reverse).

Shared machinery (:class:`_MeshFilterBase`):

- ``coerce_inputs`` is the identity -- this family is mesh-native, the
  one explicit consumer of the ``dataset(mesh)`` currency besides
  Plot/Snapshot/Exporter (SCHEMA § implicit demotion seam).
- :meth:`_MeshFilterBase._run` implements the ``space`` round trip:
  ``space='cartesian'`` runs the pyvista call on
  :func:`~_pva.base.mesh.to_cartesian`'s output and converts the
  result back with :func:`~_pva.base.mesh.to_spherical`; the payload
  itself never leaves rtp.  A `~pyvista.MultiBlock` result (Slice
  Orthogonal) is combined; array units carry over from the input by
  name (a new array -- Normals, a glyph's own arrays, ... -- is
  dimensionless, the `~_pva.base.mesh.MeshDataset` default for an
  unlisted name).
- :meth:`_MeshFilterBase.refresh_domains` narrows array CHOICE params
  (``scalars`` / ``vectors`` / ``orient`` / ``scale``) from the
  promoted input's own array vocabulary and derives numeric bounds
  (array min/max for a ``range``/``value`` param, the mesh's own
  centerc for an ``origin`` param) -- each node overrides
  :meth:`_MeshFilterBase._refresh_mesh_domains` for the params it
  actually declares.

``space`` (a CHOICE, ``'spherical'`` | ``'cartesian'``) is declared by
every filter whose geometry is only meaningful in physical space
(surface normals, a glyph's own orientation, a vector field's (x, y, z)
components) -- default ``'spherical'`` except Warp By Scalar, Glyph,
Streamlines, Compute Normals, Warp By Vector, Rotate, and Mirror, which
default to ``'cartesian'``.
Sample (and, for the same reason, Intersect) requires both its inputs
in the same (spherical) space and so declares no ``space`` param at
all, matching Convert/Extract Surface/Triangulate/Decimate/Clean/
Connectivity/Threshold/Clip Scalar/Contour (whose geometry -- topology,
scalar values -- does not depend on the ambient frame).

Filters that require `~pyvista.PolyData` (``decimate``, ``smooth``,
``clean``, ``connectivity``, ``compute_normals``, ``triangulate``) call
``extract_surface()`` first when the promoted input is not already
PolyData; Decimate triangulates first (mixed-arity faces are not legal
input to ``decimate``).  Intersect triangulates both of its inputs
unconditionally -- ``PolyData.intersection`` (pyvista 0.48.4) silently
returns an empty result on untriangulated input.

Menu: ``("Functions", "Mesh Filters", <group>)`` -- Convert / Geometry
/ Scalars / Vectors / Queries, every group with >= 2 entries (the
single-entry flattening gotcha, SCHEMA § Naming).

Spherical directions: Clip Plane / Slice Plane / Mirror's ``normal``,
Rotate's ``axis``, and Ray Trace's ``direction`` may each be typed in
the local spherical basis instead of raw Cartesian axes -- a
``direction_frame`` CHOICE (``'cartesian'`` | ``'spherical'``) plus a
``<name>_sph`` VECTOR twin
(``r``/``θ``/``φ``, ``nodes/_vectors.py``'s ``_direction_sph_param``),
rotated to Cartesian at the filter's own anchor point
(:func:`~_pva.base.geometry.spherical_basis_to_xyz` /
:func:`~_pva.base.geometry.spherical_basis_to_xyz_many`, Ray Trace's
per-origin form) -- only one of the two rows shows at a time
(:meth:`_MeshFilterBase._direction_frame`, ``visible_params``): a
VECTOR row's ``component_labels`` are fixed at construction
(``views/editors.py``), so it can't be relabeled in place. Clip
Plane/Slice Plane/Mirror/Rotate hide the frame toggle entirely while
``space`` is ``'spherical'`` (a raw-axes ``normal`` has no Cartesian
meaning to rotate); Ray Trace hides both rows while ``directions`` is
connected
(it now shadows ``direction``, ``direction_sph``, and
``direction_frame`` together).

Queries: Line Intersection / Ray Trace / Enclosed Points /
Implicit Distance / Closest Point / Collision -- two-input surface
queries with no ``space`` param: both inputs are always promoted
(``to_mesh``) and converted to Cartesian (``to_cartesian``) before the
pyvista/VTK call, and the result is converted back (``to_spherical``
for a mesh result, :func:`_hits_stack`'s ``xyz_to_rtp`` for a hit
stack).  Line Intersection and Ray Trace build one
`~vtkmodules.vtkCommonDataModel.vtkCellLocator` per ``surface`` and
reuse it across every segment/ray (:func:`_surface_locator`); a
hit-point result is a 1-D `~_pva.base.dataset.StackDataset` carrying
``line`` / ``segment`` / ``origin`` / ``cell`` (dimensionless int) and
``distance`` (R_sun) arrays, with surface-sampled arrays prefixed
``surface_`` and line-interpolated arrays keeping their own name --
the reserved names above win on a clash; coincident hits on shared
edges (or, at a vertex, three) collapse to one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from astropy import units as u
from mapflpy.utils import fetch_default_launch_points

from ...dataset import GridDataset, StackDataset
from ...errors import EvaluationError, ValidationError
from ...geometry import (
    points_from_payload,
    rtp_native,
    rtp_to_xyz,
    spherical_basis_to_xyz,
    spherical_basis_to_xyz_many,
    xyz_to_rtp,
)
from ...mesh import (
    MeshDataset,
    expand_array_name,
    from_mesh,
    to_cartesian,
    to_mesh,
    to_spherical,
)
from ...params import Parameter, ParameterSet, ParamKind
from ...primitives import Array, Number
from ...quantity import as_quantity, to_unit
from ...registries import register_node
from .._vectors import (
    _POSITION_VECTOR,
    _direction_frame_param,
    _direction_port,
    _direction_sph_param,
    _triple_from_payload,
)
from ..abc import FunctionNode, Kind, Port
from ..materializers import _lattice_params
from ._scaffold import evaluation_error, get_input, guard, require

__all__ = [
    "ToMeshNode",
    "FromMeshNode",
    "ClipPlaneNode",
    "ClipBoxNode",
    "SlicePlaneNode",
    "SliceOrthogonalNode",
    "ExtractSurfaceNode",
    "TriangulateNode",
    "DecimateNode",
    "SmoothSurfaceNode",
    "CleanNode",
    "ConnectivityNode",
    "IntersectNode",
    "RotateNode",
    "MirrorNode",
    "ThresholdNode",
    "ClipScalarNode",
    "ContourNode",
    "ElevationNode",
    "WarpByScalarNode",
    "SampleNode",
    "GlyphNode",
    "StreamlinesNode",
    "ComputeNormalsNode",
    "WarpByVectorNode",
    "LineIntersectionNode",
    "RayTraceNode",
    "EnclosedPointsNode",
    "ImplicitDistanceNode",
    "ClosestPointNode",
    "CollisionNode",
]

_MENU: tuple[str, str] = ("Functions", "Mesh Filters")
_MENU_QUERIES: tuple[str, str, str] = (*_MENU, "Queries")

#: A plain, unlabeled 3-component VECTOR -- a filter's ``normal``: its
#: axes are whichever space is active (spherical r/θ/φ or Cartesian
#: x/y/z), so no fixed component labels apply.
_AXES_VECTOR: dict[str, Any] = {"length": 3}


def _space_param(default: str) -> Parameter:
    return Parameter(
        "space", ParamKind.CHOICE, default, choices=["spherical", "cartesian"]
    )


def _position_param(name: str, label: str | None = None) -> Parameter:
    return Parameter(name, ParamKind.VECTOR, None, label=label, **_POSITION_VECTOR)


def _axes_param(
    name: str, default: tuple[float, float, float], *, port: bool | None = None
) -> Parameter:
    return Parameter(name, ParamKind.VECTOR, default, port=port, **_AXES_VECTOR)


def _array_choice_param(name: str, label: str | None = None) -> Parameter:
    """A CHOICE narrowed from a mesh's own array vocabulary
    (``refresh_domains``); the leading blank entry is the "unset"
    choice (the node's own default behavior) and stays offered once
    the real names arrive, so a picked array can be un-picked."""
    return Parameter(name, ParamKind.CHOICE, None, choices=[""], label=label)


def _narrow_array_choice(param: Parameter, names: tuple[str, ...]) -> None:
    """Offer ``names`` behind the blank "unset" entry; a current value
    that vanished from ``names`` is dropped quietly."""
    choices = ("", *names)
    param.narrow_choices(choices)
    if param.value is not None and param.value not in choices:
        param.set(None, notify=False)


def _scalar_names(ds: MeshDataset) -> tuple[str, ...]:
    """Point + cell array names with exactly one component, point
    arrays first, order preserved, duplicates dropped."""
    names = [n for n, c, _dtype in ds.point_arrays() if c == 1]
    names += [n for n, c, _dtype in ds.cell_arrays() if c == 1]
    return tuple(dict.fromkeys(names))


def _vector_names(ds: MeshDataset) -> tuple[str, ...]:
    """Point + cell array names with exactly three components."""
    names = [n for n, c, _dtype in ds.point_arrays() if c == 3]
    names += [n for n, c, _dtype in ds.cell_arrays() if c == 3]
    return tuple(dict.fromkeys(names))


def _vector_component_names(ds: MeshDataset) -> tuple[str, ...]:
    """Each 3-component *point* array's per-component names
    (``X_r`` / ``X_t`` / ``X_p``, :func:`~_pva.base.mesh.
    expand_array_name`), whole array by whole array."""
    out: list[str] = []
    for name, ncomp, _dtype in ds.point_arrays():
        if ncomp == 3:
            out.extend(expand_array_name(name, 3))
    return tuple(out)


def _with_vector_component(ds: MeshDataset, component: str) -> MeshDataset:
    """``ds`` plus one scalar point array named ``component``: the
    absolute value of that component of its parent 3-component point
    array, taken in the mesh's stored (spherical) basis.  ``ds`` itself
    when ``component`` names no such component (an existing scalar
    array, e.g.)."""
    for name, ncomp, _dtype in ds.point_arrays():
        if ncomp != 3:
            continue
        expanded = expand_array_name(name, 3)
        if component not in expanded:
            continue
        mesh = ds.mesh.copy()
        arr = np.asarray(mesh.point_data[name])[:, expanded.index(component)]
        mesh.point_data[component] = np.abs(arr)
        units = dict(ds.units)
        if name in units:
            units[component] = units[name]
        return MeshDataset(mesh, units)
    return ds


def _with_finite_scalars(
    ds: MeshDataset, name: str, *, value: float, keep_below: bool
) -> MeshDataset:
    """``ds`` with every non-finite entry of scalar array ``name``
    replaced by a finite number on the side of ``value`` a clip
    discards, so a NaN / inf region is cut away instead of reaching
    VTK's clipper (which interpolates NaN edge weights into NaN point
    coordinates, or worse).  ``ds`` itself when the array is finite or
    absent."""
    mesh = ds.mesh
    if name in mesh.point_data:
        on_points, arr = True, np.asarray(mesh.point_data[name])
    elif name in mesh.cell_data:
        on_points, arr = False, np.asarray(mesh.cell_data[name])
    else:
        return ds
    bad = ~np.isfinite(arr)
    if not bad.any():
        return ds
    finite = arr[~bad]
    lo = min(float(finite.min()), value) if finite.size else value
    hi = max(float(finite.max()), value) if finite.size else value
    margin = (hi - lo) + 1.0
    fill = hi + margin if keep_below else lo - margin
    mesh = mesh.copy()
    target = mesh.point_data if on_points else mesh.cell_data
    target[name] = np.where(bad, fill, arr)
    return MeshDataset(mesh, ds.units)


def _array_minmax(ds: MeshDataset, name: str | None) -> tuple[float, float] | None:
    if not name:
        return None
    mesh = ds.mesh
    if name in mesh.point_data:
        arr = np.asarray(mesh.point_data[name])
    elif name in mesh.cell_data:
        arr = np.asarray(mesh.cell_data[name])
    else:
        return None
    if arr.size == 0:
        return None
    return float(np.nanmin(arr)), float(np.nanmax(arr))


def _ensure_polydata(mesh: Any, pv: Any) -> Any:
    """Filters that require `~pyvista.PolyData` fall back to
    ``extract_surface()`` on any other dataset type (module docstring)."""
    if isinstance(mesh, pv.PolyData):
        return mesh
    return mesh.extract_surface()


def _isovalues_from_payload(node: FunctionNode, payload: object) -> np.ndarray:
    """Contour's optional ``isovalues`` port payload -> a flat float
    array: a `Number` becomes a single-entry array, an `Array`'s
    values are used raw (its unit is ignored -- the values are assumed
    to already be in the scalar array's own units, module docstring).
    Empty or non-finite arrays are refused."""
    if isinstance(payload, Number):
        values = np.asarray([payload.value], dtype=float)
    elif isinstance(payload, Array):
        values = np.asarray(payload.quantity.value, dtype=float).reshape(-1)
    else:
        raise evaluation_error(
            node,
            "port 'isovalues' requires a primitive array or number; got "
            f"{type(payload).__name__}",
        )
    require(node, values.size > 0, "port 'isovalues' is empty")
    require(
        node,
        bool(np.all(np.isfinite(values))),
        "port 'isovalues' contains non-finite values",
    )
    return values


# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------


class _MeshFilterBase(FunctionNode):
    """Shared port/evaluate/refresh_domains scaffolding for every Mesh
    Filter (see the module docstring)."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset"),),
                doc="The mesh (or any dataset, promoted) to filter",
            ),
        )

    def coerce_inputs(self, inputs: dict[str, object]) -> dict[str, object]:
        """Identity: this family consumes meshes, not their demoted
        array form (SCHEMA § implicit demotion seam)."""
        return inputs

    def output_kind(self) -> Kind:
        return Kind("dataset", "mesh")

    # -- param reading -------------------------------------------------

    def _space(self) -> str:
        if "space" in self.params:
            return self.params["space"].value or "spherical"
        return "spherical"

    def _float(self, name: str, default: float | None = None) -> float | None:
        """A FLOAT/RANGE-endpoint reader over :attr:`Parameter.effective`
        (value when set, else a ``refresh_domains``-derived default) --
        every numeric mesh-filter param with a derived default (a
        scalar's midpoint, a chosen axis bound) is read this way."""
        value = self.params[name].effective
        return default if value is None else float(value)

    def _int(self, name: str, default: int | None = None) -> int | None:
        value = self.params[name].effective
        return default if value is None else int(value)

    def _bool(self, name: str) -> bool:
        return bool(self.params[name].value)

    def _choice(self, name: str) -> str | None:
        """A CHOICE value with the blank "unset" entry read as ``None``."""
        return self.params[name].value or None

    def _vector(self, name: str) -> tuple[float, float, float]:
        """A VECTOR param's ``effective`` triple (value when set, else
        a ``refresh_domains``-derived default -- e.g. ``origin``'s
        mesh centerc)."""
        value = self.params[name].effective
        if value is None:
            self._fail(f"parameter {name!r} is blank")
        return (float(value[0]), float(value[1]), float(value[2]))

    def _range(self, name: str) -> tuple[float, float] | None:
        value = self.params[name].effective
        if value is None:
            return None
        return (float(value[0]), float(value[1]))

    def _position(self, name: str, space: str) -> tuple[float, float, float]:
        """A pickable r/θ/φ VECTOR, converted to the active ``space``:
        Cartesian filters need the geometry in the same Cartesian
        coordinates :meth:`_run` filters on."""
        rtp = self._vector(name)
        if space == "cartesian":
            x, y, z = rtp_to_xyz(np.asarray(rtp, dtype=np.float64))
            return (float(x), float(y), float(z))
        return rtp

    def _direction_frame(self) -> str:
        """The ``direction_frame`` CHOICE's value (``'cartesian'`` when
        this filter declares no direction/normal parameter at all)."""
        if "direction_frame" in self.params:
            return self.params["direction_frame"].value or "cartesian"
        return "cartesian"

    def _spherical_normal_at(
        self,
        sph_name: str,
        origin_name: str = "origin",
        triple: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """``sph_name``'s local-basis (v_r, v_θ, v_φ) triple (or the
        wired ``triple`` in its place), rotated to Cartesian at
        ``origin_name``'s own (θ, φ) -- the rtp origin *before* its xyz
        conversion (:func:`~_pva.base.geometry.spherical_basis_to_xyz`;
        Clip Plane / Slice Plane's ``normal_sph`` while
        ``direction_frame`` is spherical, module docstring)."""
        origin_rtp = self._vector(origin_name)
        if triple is None:
            triple = self._vector(sph_name)
        return spherical_basis_to_xyz(triple, origin_rtp[1], origin_rtp[2])

    def _normal_triple(
        self, wired: object | None, name: str
    ) -> tuple[float, float, float]:
        """The wired ``name`` port's 3-element dimensionless triple, else
        the ``name`` parameter's effective triple."""
        if wired is None:
            return self._vector(name)
        try:
            return _triple_from_payload(wired, name)
        except EvaluationError as exc:
            self._fail(str(exc), cause=exc)

    def _plane_normal(
        self, wired: object | None, name: str = "normal"
    ) -> np.ndarray | tuple[float, float, float]:
        """A plane filter's direction row ``name`` (``normal``, or
        Rotate's ``axis``): raw axes while ``space`` is spherical or the
        frame is Cartesian, else the ``<name>_sph`` local-basis triple
        rotated at ``origin``.  A wired ``name`` port supplies the
        triple read in that same frame."""
        if self._space() == "cartesian" and self._direction_frame() == "spherical":
            triple = self._normal_triple(wired, name) if wired is not None else None
            return self._spherical_normal_at(f"{name}_sph", triple=triple)
        return self._normal_triple(wired, name)

    def _evaluate_plane(
        self, inputs: dict[str, object], port: str = "normal"
    ) -> object:
        """``evaluate`` for the plane filters, which read the optional
        ``port`` (``normal`` unless named otherwise)."""
        with guard(self):
            x = get_input(self, inputs, "x")
            return self._apply(to_mesh(x), inputs.get(port))

    # -- evaluation ------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            ds = to_mesh(x)
            return self._apply(ds)

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        """Run this filter's pyvista call.  Overridden per node."""
        raise NotImplementedError

    def _run(self, ds: MeshDataset, fn: Any) -> MeshDataset:
        """The ``space`` round trip + `~pyvista.MultiBlock` combine +
        unit propagation shared by every filter (module docstring)."""
        import pyvista as pv

        space = self._space()
        working = to_cartesian(ds) if space == "cartesian" else ds.mesh
        result = fn(working)
        if isinstance(result, pv.MultiBlock):
            result = result.combine()
        if space == "cartesian":
            return to_spherical(result, ds.units)
        return MeshDataset(result, ds.units)

    # -- interface refresh -------------------------------------------------

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        x = inputs.get("x")
        if x is None:
            return
        try:
            ds = to_mesh(x)
        except ValidationError:
            return
        self._refresh_mesh_domains(ds)

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        """Default: no domains to derive.  Overridden per node."""
        return None

    def _derive_origin_centre(self, ds: MeshDataset, name: str = "origin") -> None:
        centerc = tuple(float(c) for c in ds.mesh.center)
        self.params[name].set_derived(centerc)

    def _derive_scalar_range(
        self, ds: MeshDataset, *, range_name: str, scalars_name: str = "scalars"
    ) -> None:
        names = _scalar_names(ds)
        _narrow_array_choice(self.params[scalars_name], names)
        chosen = self.params[scalars_name].value or (names[0] if names else None)
        bounds = _array_minmax(ds, chosen)
        if bounds is not None:
            lo, hi = bounds
            self.params[range_name].set_bounds(lo, hi)
            self.params[range_name].set_derived((lo, hi))

    def _derive_scalar_value(
        self, ds: MeshDataset, *, value_name: str, scalars_name: str = "scalars"
    ) -> None:
        names = _scalar_names(ds)
        _narrow_array_choice(self.params[scalars_name], names)
        chosen = self.params[scalars_name].value or (names[0] if names else None)
        bounds = _array_minmax(ds, chosen)
        if bounds is not None:
            lo, hi = bounds
            self.params[value_name].set_derived((lo + hi) / 2.0)


# ---------------------------------------------------------------------------
# Convert
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.cube-outline",
    menu_path=(*_MENU, "Convert"),
    name="To Mesh",
)
class ToMeshNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- the explicit promotion
    bridge; identical to what every other Mesh Filter already
    does to its own ``x`` input."""

    __slots__ = ()

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        return ds


@register_node(
    family="functions",
    icon="mdi.cube-off-outline",
    menu_path=(*_MENU, "Convert"),
    name="From Mesh",
)
class FromMeshNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(grid | stack | surface)`` -- the
    explicit demotion bridge: back to the best-match array-family
    payload for the wrapped mesh's structure."""

    __slots__ = ()

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (
            Kind("dataset", "grid"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        )

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            return from_mesh(to_mesh(x))


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.box-cutter",
    menu_path=(*_MENU, "Geometry"),
    name="Clip Plane",
)
class ClipPlaneNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``pyvista.DataSet.clip``:
    keep the half-space on one side of a plane.  ``normal`` may be
    typed in the local spherical basis at ``origin`` instead of raw
    axes while ``space`` is ``cartesian`` (``direction_frame``, module
    docstring); a spherical-space ``normal`` has no Cartesian meaning
    to rotate, so the frame toggle only shows in Cartesian space.  The
    optional ``normal`` port takes a 3-element array read in the
    current frame (raw axes in spherical space) and overrides both
    rows while connected."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (*super().declare_ports(), _direction_port("normal", "Normal"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self._evaluate_plane(inputs)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("origin"),
                _direction_frame_param(),
                _axes_param("normal", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "normal_sph", (1.0, 0.0, 0.0), label="Normal", port=False
                ),
                Parameter("invert", ParamKind.BOOL, True),
                _space_param("spherical"),
            )
        )

    def visible_params(self) -> tuple[str, ...] | None:
        if self._space() == "spherical":
            return ("origin", "normal", "invert", "space")
        if self._direction_frame() == "spherical":
            return ("origin", "direction_frame", "normal_sph", "invert", "space")
        return ("origin", "direction_frame", "normal", "invert", "space")

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_origin_centre(ds)

    def _apply(self, ds: MeshDataset, wired: object | None = None) -> MeshDataset:
        space = self._space()
        origin = self._position("origin", space)
        normal = self._plane_normal(wired)
        invert = self._bool("invert")
        return self._run(
            ds, lambda mesh: mesh.clip(normal=normal, origin=origin, invert=invert)
        )


@register_node(
    family="functions",
    icon="mdi.cube-scan",
    menu_path=(*_MENU, "Geometry"),
    name="Clip Box",
)
class ClipBoxNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``pyvista.DataSet.clip_box``:
    keep the interior (or, inverted, the exterior) of an axis-aligned
    box; ``bound_0`` / ``bound_1`` / ``bound_2`` are the box's extent
    along the active space's three axes (r/θ/φ or x/y/z), each derived
    from the input's own bounds."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("bound_0", ParamKind.RANGE, label="Axis 0 bounds"),
                Parameter("bound_1", ParamKind.RANGE, label="Axis 1 bounds"),
                Parameter("bound_2", ParamKind.RANGE, label="Axis 2 bounds"),
                Parameter("invert", ParamKind.BOOL, False),
                _space_param("spherical"),
            )
        )

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        mesh = to_cartesian(ds) if self._space() == "cartesian" else ds.mesh
        xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in mesh.bounds)
        for name, lo, hi in (
            ("bound_0", xmin, xmax),
            ("bound_1", ymin, ymax),
            ("bound_2", zmin, zmax),
        ):
            self.params[name].set_derived((lo, hi))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        bounds = []
        for name in ("bound_0", "bound_1", "bound_2"):
            window = self._range(name)
            if window is None:
                self._fail(f"parameter {name!r} is blank")
            bounds.extend(window)
        invert = self._bool("invert")
        return self._run(ds, lambda mesh: mesh.clip_box(bounds=bounds, invert=invert))


@register_node(
    family="functions",
    icon="mdi.knife",
    menu_path=(*_MENU, "Geometry"),
    name="Slice Plane",
)
class SlicePlaneNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``pyvista.DataSet.slice``:
    a planar cross-section through the mesh.  ``normal`` may be typed
    in the local spherical basis at ``origin`` instead of raw axes
    while ``space`` is ``cartesian`` (``direction_frame``, module
    docstring); a spherical-space ``normal`` has no Cartesian meaning
    to rotate, so the frame toggle only shows in Cartesian space.  The
    optional ``normal`` port takes a 3-element array read in the
    current frame (raw axes in spherical space) and overrides both
    rows while connected."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (*super().declare_ports(), _direction_port("normal", "Normal"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self._evaluate_plane(inputs)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("origin"),
                _direction_frame_param(),
                _axes_param("normal", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "normal_sph", (1.0, 0.0, 0.0), label="Normal", port=False
                ),
                _space_param("spherical"),
            )
        )

    def visible_params(self) -> tuple[str, ...] | None:
        if self._space() == "spherical":
            return ("origin", "normal", "space")
        if self._direction_frame() == "spherical":
            return ("origin", "direction_frame", "normal_sph", "space")
        return ("origin", "direction_frame", "normal", "space")

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_origin_centre(ds)

    def _apply(self, ds: MeshDataset, wired: object | None = None) -> MeshDataset:
        space = self._space()
        origin = self._position("origin", space)
        normal = self._plane_normal(wired)
        return self._run(ds, lambda mesh: mesh.slice(normal=normal, origin=origin))


@register_node(
    family="functions",
    icon="mdi.knife-military",
    menu_path=(*_MENU, "Geometry"),
    name="Slice Orthogonal",
)
class SliceOrthogonalNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``pyvista.DataSet.
    slice_orthogonal``: the three axis-aligned cross-sections through
    ``origin``, combined into one `~pyvista.UnstructuredGrid`
    (:meth:`_MeshFilterBase._run`'s `~pyvista.MultiBlock` combine)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet((_position_param("origin"), _space_param("spherical")))

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_origin_centre(ds)

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        space = self._space()
        x, y, z = self._position("origin", space)
        return self._run(ds, lambda mesh: mesh.slice_orthogonal(x=x, y=y, z=z))


@register_node(
    family="functions",
    icon="mdi.triangle-outline",
    menu_path=(*_MENU, "Geometry"),
    name="Extract Surface",
)
class ExtractSurfaceNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.extract_surface``:
    the outer boundary faces as `~pyvista.PolyData`."""

    __slots__ = ()

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        return self._run(ds, lambda mesh: mesh.extract_surface())


@register_node(
    family="functions",
    icon="mdi.vector-triangle",
    menu_path=(*_MENU, "Geometry"),
    name="Triangulate",
)
class TriangulateNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``PolyData.triangulate``
    (surface extracted first when the promoted input is not already
    PolyData)."""

    __slots__ = ()

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        import pyvista as pv

        return self._run(ds, lambda mesh: _ensure_polydata(mesh, pv).triangulate())


@register_node(
    family="functions",
    icon="mdi.vector-polygon",
    menu_path=(*_MENU, "Geometry"),
    name="Decimate",
)
class DecimateNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``PolyData.decimate``
    (surface extracted, then triangulated, first: ``decimate`` requires
    an all-triangle mesh)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "target_reduction", ParamKind.FLOAT, 0.5, minimum=0.0, maximum=1.0
                ),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        import pyvista as pv

        target_reduction = self._float("target_reduction", 0.5)
        return self._run(
            ds,
            lambda mesh: (
                _ensure_polydata(mesh, pv).triangulate().decimate(target_reduction)
            ),
        )


@register_node(
    family="functions",
    icon="mdi.blur",
    menu_path=(*_MENU, "Geometry"),
    name="Smooth Surface",
)
class SmoothSurfaceNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``PolyData.smooth``
    (Laplacian smoothing; surface extracted first when needed)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("n_iter", ParamKind.INT, 20, minimum=0),
                Parameter("relaxation_factor", ParamKind.FLOAT, 0.01),
                _space_param("spherical"),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        import pyvista as pv

        n_iter = self._int("n_iter", 20)
        relaxation_factor = self._float("relaxation_factor", 0.01)
        return self._run(
            ds,
            lambda mesh: _ensure_polydata(mesh, pv).smooth(
                n_iter=n_iter, relaxation_factor=relaxation_factor
            ),
        )


@register_node(
    family="functions",
    icon="mdi.broom",
    menu_path=(*_MENU, "Geometry"),
    name="Clean",
)
class CleanNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``PolyData.clean``: merge
    duplicate points/degenerate cells (surface extracted first when
    needed); a blank ``tolerance`` keeps pyvista's own default."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("tolerance", ParamKind.FLOAT, minimum=0.0),))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        import pyvista as pv

        kwargs: dict[str, Any] = {}
        tolerance = self._float("tolerance")
        if tolerance is not None:
            kwargs["tolerance"] = tolerance
        return self._run(ds, lambda mesh: _ensure_polydata(mesh, pv).clean(**kwargs))


@register_node(
    family="functions",
    icon="mdi.vector-union",
    menu_path=(*_MENU, "Geometry"),
    name="Connectivity",
)
class ConnectivityNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``PolyData.connectivity``:
    keep the largest connected region, or label all of them (surface
    extracted first when needed)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "extraction_mode",
                    ParamKind.CHOICE,
                    "largest",
                    choices=["largest", "all"],
                ),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        import pyvista as pv

        mode = self._choice("extraction_mode") or "largest"
        return self._run(
            ds,
            lambda mesh: _ensure_polydata(mesh, pv).connectivity(extraction_mode=mode),
        )


@register_node(
    family="functions",
    icon="mdi.vector-intersection",
    menu_path=(*_MENU, "Geometry"),
    name="Intersect",
)
class IntersectNode(_MeshFilterBase):
    """``[x, y: dataset] -> dataset(mesh)`` -- ``PolyData.intersection``:
    the surface intersection of ``x`` and ``y`` (usually lines), or
    either mesh split along it (``output``).  Both inputs are surface-
    extracted and triangulated first -- an untriangulated intersection
    silently returns empty (pyvista 0.48.4).  Only the split the
    ``output`` choice actually asks for is computed."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port("y", (Kind("dataset"),), doc="The second mesh to intersect with x"),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "output",
                    ParamKind.CHOICE,
                    "intersection",
                    choices=["intersection", "first_split", "second_split"],
                    label="Output",
                ),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x = to_mesh(get_input(self, inputs, "x"))
            y = to_mesh(get_input(self, inputs, "y"))
            first = _ensure_polydata(x.mesh, pv).triangulate()
            second = _ensure_polydata(y.mesh, pv).triangulate()
            choice = self._choice("output") or "intersection"
            lines, split_x, split_y = first.intersection(
                second,
                split_first=(choice == "first_split"),
                split_second=(choice == "second_split"),
            )
            result = {
                "intersection": lines,
                "first_split": split_x,
                "second_split": split_y,
            }[choice]
            if choice == "intersection":
                require(self, result.n_points > 0, "the meshes do not intersect")
            return MeshDataset(result, {**y.units, **x.units})


def _as_structured(mesh: Any) -> Any:
    """``mesh`` with a `~pyvista.RectilinearGrid` cast to a
    `~pyvista.StructuredGrid` -- a rectilinear grid cannot hold an
    arbitrary rotation or reflection (the spherical-``space`` case,
    where the grid is still rectilinear)."""
    import pyvista as pv

    if isinstance(mesh, pv.RectilinearGrid):
        return mesh.cast_to_structured_grid()
    return mesh


@register_node(
    family="functions",
    icon="mdi.rotate-3d-variant",
    menu_path=(*_MENU, "Geometry"),
    name="Rotate",
)
class RotateNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.rotate_vector``:
    rotate the mesh by ``angle`` (degrees, right-hand rule) about the
    ``axis`` through ``origin``.  ``transform_vectors`` carries the
    mesh's vector arrays along with the rotation.  ``axis`` follows
    Clip Plane's ``normal``: it may be typed in the local spherical
    basis at ``origin`` while ``space`` is ``cartesian``, and the
    optional ``axis`` port overrides both rows while connected.  In
    spherical ``space`` the rotation acts on the raw (r, θ, φ)
    coordinates."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (*super().declare_ports(), _direction_port("axis", "Axis"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self._evaluate_plane(inputs, port="axis")

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("origin"),
                _direction_frame_param(),
                _axes_param("axis", (0.0, 0.0, 1.0), port=False),
                _direction_sph_param(
                    "axis_sph", (1.0, 0.0, 0.0), label="Axis", port=False
                ),
                Parameter("angle", ParamKind.FLOAT, 0.0, unit="deg"),
                Parameter(
                    "transform_vectors",
                    ParamKind.BOOL,
                    True,
                    label="Transform vectors",
                ),
                _space_param("cartesian"),
            )
        )

    def visible_params(self) -> tuple[str, ...] | None:
        tail = ("angle", "transform_vectors", "space")
        if self._space() == "spherical":
            return ("origin", "axis", *tail)
        if self._direction_frame() == "spherical":
            return ("origin", "direction_frame", "axis_sph", *tail)
        return ("origin", "direction_frame", "axis", *tail)

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_origin_centre(ds)

    def _apply(self, ds: MeshDataset, wired: object | None = None) -> MeshDataset:
        space = self._space()
        origin = self._position("origin", space)
        axis = self._plane_normal(wired, name="axis")
        angle = self._float("angle", 0.0)
        transform = self._bool("transform_vectors")
        return self._run(
            ds,
            lambda mesh: _as_structured(mesh).rotate_vector(
                axis, angle, point=origin, transform_all_input_vectors=transform
            ),
        )


@register_node(
    family="functions",
    icon="mdi.mirror",
    menu_path=(*_MENU, "Geometry"),
    name="Mirror",
)
class MirrorNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.flip_normal``:
    reflect the mesh across the plane through ``origin`` with the given
    ``normal``.  ``transform_vectors`` reflects the mesh's vector
    arrays too.  ``normal`` follows Clip Plane's: it may be typed in
    the local spherical basis at ``origin`` while ``space`` is
    ``cartesian``, and the optional ``normal`` port overrides both rows
    while connected.  In spherical ``space`` the reflection acts on the
    raw (r, θ, φ) coordinates."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (*super().declare_ports(), _direction_port("normal", "Normal"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self._evaluate_plane(inputs)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("origin"),
                _direction_frame_param(),
                _axes_param("normal", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "normal_sph", (1.0, 0.0, 0.0), label="Normal", port=False
                ),
                Parameter(
                    "transform_vectors",
                    ParamKind.BOOL,
                    True,
                    label="Transform vectors",
                ),
                _space_param("cartesian"),
            )
        )

    def visible_params(self) -> tuple[str, ...] | None:
        tail = ("transform_vectors", "space")
        if self._space() == "spherical":
            return ("origin", "normal", *tail)
        if self._direction_frame() == "spherical":
            return ("origin", "direction_frame", "normal_sph", *tail)
        return ("origin", "direction_frame", "normal", *tail)

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_origin_centre(ds)

    def _apply(self, ds: MeshDataset, wired: object | None = None) -> MeshDataset:
        space = self._space()
        origin = self._position("origin", space)
        normal = self._plane_normal(wired)
        transform = self._bool("transform_vectors")
        return self._run(
            ds,
            lambda mesh: _as_structured(mesh).flip_normal(
                normal, point=origin, transform_all_input_vectors=transform
            ),
        )


# ---------------------------------------------------------------------------
# Scalars
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.filter-outline",
    menu_path=(*_MENU, "Scalars"),
    name="Threshold",
)
class ThresholdNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.threshold``: keep
    cells whose ``scalars`` value falls inside (or, inverted, outside)
    ``range``."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("scalars"),
                Parameter("range", ParamKind.RANGE),
                Parameter("invert", ParamKind.BOOL, False),
            )
        )

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_scalar_range(ds, range_name="range")

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        scalars = self._choice("scalars")
        window = self._range("range")
        require(self, window is not None, "parameter 'range' is blank")
        invert = self._bool("invert")
        return self._run(
            ds,
            lambda mesh: mesh.threshold(value=window, scalars=scalars, invert=invert),
        )


@register_node(
    family="functions",
    icon="mdi.contrast-box",
    menu_path=(*_MENU, "Scalars"),
    name="Clip Scalar",
)
class ClipScalarNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.clip_scalar``:
    keep the region above (or, inverted, below) a scalar ``value``.
    A blank ``scalars`` means the first scalar array (the one
    ``value``'s derived default came from), and NaN / inf entries
    count as the discarded side."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("scalars"),
                Parameter("value", ParamKind.FLOAT),
                Parameter("invert", ParamKind.BOOL, True),
            )
        )

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_scalar_value(ds, value_name="value")

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        names = _scalar_names(ds)
        scalars = self._choice("scalars") or (names[0] if names else None)
        value = self._float("value", 0.0)
        invert = self._bool("invert")
        if scalars is not None:
            ds = _with_finite_scalars(ds, scalars, value=value, keep_below=invert)
        return self._run(
            ds,
            lambda mesh: mesh.clip_scalar(scalars=scalars, value=value, invert=invert),
        )


@register_node(
    family="functions",
    icon="mdi.chart-bell-curve",
    menu_path=(*_MENU, "Scalars"),
    name="Contour",
)
class ContourNode(_MeshFilterBase):
    """``[x: dataset, isovalues?: primitive] -> dataset(mesh)`` --
    ``DataSet.contour``: isosurfaces of ``scalars``, evenly spaced
    across ``range`` or, while ``isovalues`` is connected, at exactly
    the supplied levels (which then shadow ``isosurfaces`` / ``range``,
    ``Port.shadows``)."""

    __slots__ = ("_isovalues_connected",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        self._isovalues_connected = False

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port(
                "isovalues",
                (Kind("primitive", "array"), Kind("primitive", "number")),
                optional=True,
                shadows=("isosurfaces", "range"),
                label="Isovalues",
                doc=(
                    "Explicit isovalues (raw, in the scalar array's own "
                    "units); overrides isosurfaces and range while connected"
                ),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("scalars"),
                Parameter("isosurfaces", ParamKind.INT, 10, minimum=1),
                Parameter("range", ParamKind.RANGE),
                Parameter(
                    "method",
                    ParamKind.CHOICE,
                    "contour",
                    choices=["contour", "marching_cubes", "flying_edges"],
                ),
            )
        )

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        """Track the ``isovalues`` port's connection (SCHEMA § Plot
        relevance idiom) so :meth:`visible_params` can hide
        ``isosurfaces`` / ``range`` while they are shadowed."""
        if port == "isovalues":
            self._isovalues_connected = kinds is not None

    def visible_params(self) -> tuple[str, ...] | None:
        """``isosurfaces`` / ``range`` show only while ``isovalues`` is
        unconnected -- they are meaningless (and disabled/unforwarded,
        ``Port.shadows``) once the port supplies the levels directly
        (Set Scale's idiom, ``dataset_edit.py``)."""
        if self._isovalues_connected:
            return ("scalars", "method")
        return ("scalars", "isosurfaces", "range", "method")

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        self._derive_scalar_range(ds, range_name="range")

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        scalars = self._choice("scalars")
        isosurfaces = self._int("isosurfaces", 10)
        rng = self._range("range")
        method = self._choice("method") or "contour"
        return self._run(
            ds,
            lambda mesh: mesh.contour(
                isosurfaces=isosurfaces, scalars=scalars, rng=rng, method=method
            ),
        )

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            ds = to_mesh(get_input(self, inputs, "x"))
            payload = inputs.get("isovalues")
            if payload is None:
                return self._apply(ds)  # today's path, untouched
            values = _isovalues_from_payload(self, payload)
            scalars = self._choice("scalars")
            method = self._choice("method") or "contour"
            return self._run(
                ds,
                lambda mesh: mesh.contour(
                    isosurfaces=list(values), scalars=scalars, method=method
                ),
            )


@register_node(
    family="functions",
    icon="mdi.image-filter-hdr",
    menu_path=(*_MENU, "Scalars"),
    name="Elevation",
)
class ElevationNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.elevation``: a
    new scalar array of signed distance along the ``low_point`` ->
    ``high_point`` axis."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("low_point", label="Low Point"),
                _position_param("high_point", label="High Point"),
                _space_param("spherical"),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        space = self._space()
        low = self._position("low_point", space)
        high = self._position("high_point", space)
        return self._run(
            ds, lambda mesh: mesh.elevation(low_point=low, high_point=high)
        )


@register_node(
    family="functions",
    icon="mdi.wave",
    menu_path=(*_MENU, "Scalars"),
    name="Warp By Scalar",
)
class WarpByScalarNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.warp_by_scalar``:
    displace points along their normal by ``scalars * factor``
    (Cartesian by default -- a normal is only meaningful in physical
    space)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("scalars"),
                Parameter("factor", ParamKind.FLOAT, 1.0),
                _space_param("cartesian"),
            )
        )

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        _narrow_array_choice(self.params["scalars"], _scalar_names(ds))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        scalars = self._choice("scalars")
        factor = self._float("factor", 1.0)
        return self._run(
            ds, lambda mesh: mesh.warp_by_scalar(scalars=scalars, factor=factor)
        )


@register_node(
    family="functions",
    icon="mdi.map-marker-distance",
    menu_path=(*_MENU, "Scalars"),
    name="Sample",
)
class SampleNode(_MeshFilterBase):
    """``[x, field: dataset] -> dataset(mesh)`` -- ``DataSet.sample``:
    interpolate ``field``'s point/cell data onto ``x``'s points.  Both
    inputs are promoted and must already share one (spherical) space --
    no ``space`` param (SCHEMA § Mesh Filters)."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port(
                "field",
                (Kind("dataset"),),
                doc="The dataset whose arrays are interpolated onto x",
            ),
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            field = get_input(self, inputs, "field")
            ds = to_mesh(x)
            field_ds = to_mesh(field)
            sampled = ds.mesh.sample(field_ds.mesh)
            units = {**field_ds.units, **ds.units}
            return MeshDataset(sampled, units)


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.arrow-top-right",
    menu_path=(*_MENU, "Vectors"),
    name="Glyph",
)
class GlyphNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.glyph``: one arrow
    (pyvista's default geometry) per (optionally subsampled) point,
    oriented by a 3-component array and optionally scaled by a scalar
    array (its value), a 3-component one (its magnitude), or one of a
    3-component array's own ``_r`` / ``_t`` / ``_p`` components (that
    component's absolute value, in the stored spherical basis); either
    way the length is that number times ``factor``.  Cartesian by
    default -- orientation is only meaningful in physical space."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("orient"),
                _array_choice_param("scale"),
                Parameter("factor", ParamKind.FLOAT, 1.0),
                Parameter("tolerance", ParamKind.FLOAT, minimum=0.0),
                _space_param("cartesian"),
            )
        )

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        _narrow_array_choice(self.params["orient"], _vector_names(ds))
        _narrow_array_choice(
            self.params["scale"],
            _scalar_names(ds) + _vector_names(ds) + _vector_component_names(ds),
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        orient = self._choice("orient") or True
        scale = self._choice("scale") or False
        factor = self._float("factor", 1.0)
        tolerance = self._float("tolerance")
        kwargs: dict[str, Any] = {}
        if tolerance is not None:
            kwargs["tolerance"] = tolerance
        if scale:
            ds = _with_vector_component(ds, scale)
        return self._run(
            ds,
            lambda mesh: mesh.glyph(
                orient=orient, scale=scale, factor=factor, **kwargs
            ),
        )


def _polyline_cells(mesh: Any) -> list[np.ndarray]:
    """The point-index array of every polyline cell of ``mesh``."""
    conn = np.asarray(mesh.lines)
    cells: list[np.ndarray] = []
    idx = 0
    while idx < conn.size:
        n = int(conn[idx])
        idx += 1
        cells.append(conn[idx : idx + n])
        idx += n
    return cells


def _one_line_per_seed(mesh: Any, n_seeds: int, direction: str) -> Any:
    """Reshape a ``streamlines_from_source`` result to exactly one
    polyline per launch point, in launch-point order.

    VTK emits one cell per integration direction (a ``both`` run gives
    a backward and a forward half per seed, each starting at the seed,
    tagged with the same ``SeedIds``); the backward half is the one
    whose ``IntegrationTime`` is non-positive.  With ``both`` the halves
    are joined into one line running backward end, seed, forward end;
    a seed with a single half keeps that half (reversed when it is the
    backward one).  A seed that produced no streamline becomes a single
    NaN point so a row index always names its seed."""
    import pyvista as pv

    cells = _polyline_cells(mesh) if mesh.n_points else []
    seed_ids = (
        np.asarray(mesh.cell_data["SeedIds"]).astype(np.int64)
        if cells and "SeedIds" in mesh.cell_data
        else np.zeros(0, dtype=np.int64)
    )
    if len(seed_ids) != len(cells):
        cells, seed_ids = [], np.zeros(0, dtype=np.int64)
    itime = (
        np.asarray(mesh.point_data["IntegrationTime"], dtype=float)
        if "IntegrationTime" in mesh.point_data
        else None
    )

    def is_backward(ix: np.ndarray) -> bool:
        if itime is None or ix.size < 2:
            return False
        vals = itime[ix]
        return bool(np.nanmax(vals) <= 0.0 and np.nanmin(vals) < 0.0)

    by_seed: dict[int, list[np.ndarray]] = {}
    for sid, ix in zip(seed_ids.tolist(), cells):
        by_seed.setdefault(sid, []).append(ix)

    order: list[np.ndarray | None] = []
    for sid in range(n_seeds):
        halves = by_seed.get(sid, [])
        if not halves:
            order.append(None)
            continue
        if direction != "both":
            order.append(halves[0])
        elif len(halves) == 1:
            order.append(halves[0][::-1] if is_backward(halves[0]) else halves[0])
        else:
            back = [h for h in halves if is_backward(h)]
            fwd = [h for h in halves if not is_backward(h)]
            if back and fwd:
                order.append(np.concatenate([back[0][::-1][:-1], fwd[0]]))
            else:
                order.append(max(halves, key=lambda h: h.size))

    # Cell index of the forward half, for ReasonForTermination.
    cell_pos: dict[int, int] = {}
    for pos, (sid, ix) in enumerate(zip(seed_ids.tolist(), cells)):
        if sid not in cell_pos or not is_backward(ix):
            cell_pos[sid] = pos

    gather: list[np.ndarray] = [
        ix if ix is not None else np.full(1, -1, dtype=np.int64) for ix in order
    ]
    sizes = np.array([g.size for g in gather], dtype=np.int64)
    starts = np.cumsum(sizes) - sizes
    # One polyline per seed: [size, start, start + 1, ...] per cell.
    lines = np.empty(int(sizes.sum()) + sizes.size, dtype=np.int64)
    cell_at = starts + np.arange(sizes.size)
    lines[cell_at] = sizes
    point_slot = np.arange(int(sizes.sum())) + np.repeat(np.arange(sizes.size) + 1, sizes)
    lines[point_slot] = np.arange(int(sizes.sum()))
    take = np.concatenate(gather) if gather else np.zeros(0, dtype=np.int64)
    hole = take < 0

    def regather(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr)
        if hole.any() and not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        out = np.empty((take.size, *arr.shape[1:]), dtype=arr.dtype)
        valid = ~hole
        out[valid] = arr[take[valid]]
        if hole.any():
            out[hole] = np.nan
        return out

    new_points = regather(np.asarray(mesh.points).reshape(-1, 3))
    result = pv.PolyData(
        new_points, lines=lines if lines.size else None
    )
    for name in mesh.point_data:
        result.point_data[name] = regather(mesh.point_data[name])
    result.cell_data["SeedIds"] = np.arange(n_seeds, dtype=np.int64)
    if "ReasonForTermination" in mesh.cell_data:
        reason = np.asarray(mesh.cell_data["ReasonForTermination"])
        picked = np.zeros(n_seeds, dtype=reason.dtype)
        for sid, pos in cell_pos.items():
            if 0 <= sid < n_seeds:
                picked[sid] = reason[pos]
        result.cell_data["ReasonForTermination"] = picked
    return result


@register_node(
    family="functions",
    icon="mdi.chart-line-variant",
    menu_path=(*_MENU, "Vectors"),
    name="Streamlines",
)
class StreamlinesNode(_MeshFilterBase):
    """``[x: dataset, lps?: array | dataset] -> dataset(mesh)`` --
    ``DataSet.streamlines_from_source``: integrate ``vectors`` from a
    set of launch points.

    The output has one polyline per launch point, in launch-point order
    (a seed that produced no streamline is a single NaN point); with
    ``both`` the backward and forward halves are joined into one line
    running from the backward end through the seed to the forward end.

    Without ``lps`` the seeds are the Tracer's deterministic ``n`` / ``r``
    lattice.  With ``lps`` connected (a bare ``(3, N)`` array or single
    point, a point stack, a grid or surface, or a mesh) the connected
    port shadows ``n`` and ``r``: a mesh seeds from its own points, any
    other payload is read as ``(r, theta, phi)`` launch points the way the
    Tracer reads them.  Cartesian by default -- a vector field's
    (x, y, z) components are only meaningful in physical space."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port(
                "lps",
                (Kind("primitive", "array"), Kind("dataset")),
                optional=True,
                shadows=("n", "r"),
                label="Launch points",
                doc=(
                    "Launch points for the streamlines; replaces the n/r "
                    "lattice while connected"
                ),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("vectors"),
                *_lattice_params(),
                Parameter(
                    "integration_direction",
                    ParamKind.CHOICE,
                    "both",
                    choices=["forward", "backward", "both"],
                ),
                Parameter("max_steps", ParamKind.INT, 2000, minimum=1),
                _space_param("cartesian"),
            )
        )

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        params = dict(saved)
        params.pop("source_center", None)
        params.pop("source_radius", None)
        n_points = params.pop("n_points", None)
        if n_points is not None and "n" not in params:
            params["n"] = n_points
        return params

    def legacy_port(self, name: str) -> str:
        return "lps" if name == "source" else name

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        _narrow_array_choice(self.params["vectors"], _vector_names(ds))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs the lps port)

    def _seeds(self, lps: object, space: str) -> Any:
        """The seed mesh, in the frame the working mesh is in."""
        import pyvista as pv

        if isinstance(lps, MeshDataset):
            return to_cartesian(lps) if space == "cartesian" else lps.mesh
        if lps is not None:
            try:
                pts = points_from_payload(lps)
            except EvaluationError as exc:
                raise evaluation_error(
                    self, f"launch points (port 'lps'): {exc}"
                ) from exc
        else:
            radius = to_unit(as_quantity(self.params["r"].forwarded_value()), u.R_sun)
            pts = np.asarray(
                fetch_default_launch_points(
                    n=int(self.params["n"].value), r=float(radius.value)
                ),
                dtype=np.float64,
            )
        coords = rtp_to_xyz(pts).T if space == "cartesian" else pts.T
        return pv.PolyData(np.ascontiguousarray(coords))

    def evaluate(self, inputs: dict[str, object]) -> object:
        with guard(self):
            x = get_input(self, inputs, "x")
            ds = to_mesh(x)
            lps = inputs.get("lps")
            seeds = self._seeds(lps, self._space())
            vectors = self._choice("vectors")
            direction = self._choice("integration_direction") or "both"
            max_steps = self._int("max_steps", 2000)

            def fn(mesh: Any) -> Any:
                return mesh.streamlines_from_source(
                    seeds,
                    vectors=vectors,
                    integration_direction=direction,
                    max_steps=max_steps,
                )

            result = self._run(ds, fn)
            return MeshDataset(
                _one_line_per_seed(result.mesh, int(seeds.n_points), direction),
                result.units,
            )


@register_node(
    family="functions",
    icon="mdi.vector-line",
    menu_path=(*_MENU, "Vectors"),
    name="Compute Normals",
)
class ComputeNormalsNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``PolyData.compute_normals``
    (surface extracted first when needed).  Cartesian by default -- a
    surface normal is only meaningful in physical space; the output
    ``Normals`` array comes back rotated to rtp components."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("flip_normals", ParamKind.BOOL, False),
                _space_param("cartesian"),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        import pyvista as pv

        flip_normals = self._bool("flip_normals")
        return self._run(
            ds,
            lambda mesh: _ensure_polydata(mesh, pv).compute_normals(
                flip_normals=flip_normals
            ),
        )


@register_node(
    family="functions",
    icon="mdi.arrow-expand-all",
    menu_path=(*_MENU, "Vectors"),
    name="Warp By Vector",
)
class WarpByVectorNode(_MeshFilterBase):
    """``[x: dataset] -> dataset(mesh)`` -- ``DataSet.warp_by_vector``:
    displace points by ``vectors * factor`` (Cartesian by default -- a
    displacement is only meaningful in physical space).  A blank
    ``vectors`` uses pyvista's own default (the active or first
    3-component array)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _array_choice_param("vectors"),
                Parameter("factor", ParamKind.FLOAT, 1.0),
                _space_param("cartesian"),
            )
        )

    def _refresh_mesh_domains(self, ds: MeshDataset) -> None:
        _narrow_array_choice(self.params["vectors"], _vector_names(ds))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        vectors = self._choice("vectors")
        factor = self._float("factor", 1.0)
        return self._run(
            ds, lambda mesh: mesh.warp_by_vector(vectors=vectors, factor=factor)
        )


# ---------------------------------------------------------------------------
# Queries: shared helpers
# ---------------------------------------------------------------------------


#: `_segment_hits`'s `IntersectWithLine` tolerance, in Cartesian R_sun
#: (the surface is always `to_cartesian`'d first) -- zero tolerance
#: drops a genuine crossing when a ray passes through an exact mesh
#: vertex, depending on floating-point rounding of the endpoints; any
#: positive value here recovers it (as a duplicate per adjacent
#: triangle, collapsed below).
_LOCATOR_TOL = 1e-6


def _surface_locator(poly: Any) -> Any:
    """One `~vtkmodules.vtkCommonDataModel.vtkCellLocator` built over
    ``poly`` -- the shared engine for Line Intersection and Ray Trace,
    both of which cast many segments/rays against the same surface;
    `~vtkmodules.vtkFiltersGeneral.vtkOBBTree` is avoided here -- it
    misses segments much shorter than its leaf cells (0/500 on a
    fine sphere) and costs ~50x more per query on a 1M-triangle
    surface."""
    from vtkmodules.vtkCommonDataModel import vtkCellLocator

    locator = vtkCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    return locator


def _segment_hits(
    tree: Any, p0: np.ndarray, p1: np.ndarray, *, first: bool
) -> list[tuple[np.ndarray, int, float]]:
    """Every hit of the ``p0 -> p1`` segment against ``tree``'s
    surface, as ``(xyz, cell_id, t)`` sorted by ``t`` (the fraction
    along the segment), with coincident consecutive hits (a segment
    through a shared edge or vertex, widened to a duplicate per
    adjacent triangle by :data:`_LOCATOR_TOL`) collapsed to one;
    ``first=True`` keeps only the smallest-``t`` hit."""
    from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkGenericCell

    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    points = vtkPoints()
    cell_ids = vtkIdList()
    tree.IntersectWithLine(
        list(p0), list(p1), _LOCATOR_TOL, points, cell_ids, vtkGenericCell()
    )
    n = points.GetNumberOfPoints()
    if n == 0:
        return []
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    hits: list[tuple[np.ndarray, int, float]] = []
    for i in range(n):
        xyz = np.array(points.GetPoint(i), dtype=np.float64)
        cell_id = int(cell_ids.GetId(i))
        t = float(np.dot(xyz - p0, seg) / seg_len2) if seg_len2 > 0 else 0.0
        hits.append((xyz, cell_id, t))
    hits.sort(key=lambda hit: hit[2])
    tol = max(10 * _LOCATOR_TOL, 1e-9 * float(np.linalg.norm(p1 - p0)))
    collapsed: list[tuple[np.ndarray, int, float]] = []
    for hit in hits:
        if collapsed and np.allclose(hit[0], collapsed[-1][0], rtol=0, atol=tol):
            continue
        collapsed.append(hit)
    hits = collapsed
    if first and hits:
        hits = hits[:1]
    return hits


def _polyline_segments(poly: Any) -> np.ndarray:
    """``poly``'s ``lines`` connectivity (VTK ``[n, i0, ..., i(n-1),
    ...]`` runs), walked into one row ``(line_index, i0, i1)`` per
    consecutive point pair -- shape ``(S, 3)``, ``int64``, empty when
    ``poly`` has no lines."""
    conn = np.asarray(poly.lines)
    rows: list[tuple[int, int, int]] = []
    idx = 0
    line_index = 0
    while idx < conn.size:
        n = int(conn[idx])
        idx += 1
        pts = conn[idx : idx + n]
        idx += n
        for k in range(len(pts) - 1):
            rows.append((line_index, int(pts[k]), int(pts[k + 1])))
        line_index += 1
    if not rows:
        return np.zeros((0, 3), dtype=np.int64)
    return np.array(rows, dtype=np.int64)


def _line_row_map(payload: object) -> np.ndarray | None:
    """Line Intersection's ``line`` array should name ``x``'s own input
    row (Ray Trace's ``origin`` precedent), not the promoted mesh's own
    polyline index -- the two diverge because
    :func:`~_pva.base.mesh._polylines_to_mesh` skips an all-NaN row
    entirely, shifting every later mesh line index down.  For a 2-D
    array-family ``x`` (`~_pva.base.dataset.StackDataset` /
    `~_pva.base.dataset.FieldLines`), returns the kept-row mapping
    computed the same way ``_polylines_to_mesh`` does (a row survives
    iff at least one of its points has all three coordinates finite);
    ``mesh_line_index -> row_map[mesh_line_index]`` recovers the
    original row.  ``None`` for anything else -- a `MeshDataset` lines
    input has no row notion, so ``line`` stays the mesh's own polyline
    index."""
    if not (isinstance(payload, StackDataset) and payload.r.ndim == 2):
        return None
    finite = (
        np.isfinite(payload.r.value)
        & np.isfinite(payload.t.value)
        & np.isfinite(payload.p.value)
    )
    return np.nonzero(finite.any(axis=1))[0]


def _hits_stack(xyz: np.ndarray, arrays: dict[str, u.Quantity]) -> StackDataset:
    """A 1-D `~_pva.base.dataset.StackDataset` of hit points: ``xyz``
    (``(k, 3)`` Cartesian) converted back to native (r, t, p) via
    :func:`~_pva.base.geometry.xyz_to_rtp`, plus ``arrays`` verbatim."""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    rtp = xyz_to_rtp(xyz.T)
    r = u.Quantity(rtp[0], u.R_sun)
    t = u.Quantity(rtp[1], u.rad)
    p = u.Quantity(rtp[2], u.rad)
    return StackDataset(r, t, p, arrays)


def _closed_surface(mesh: Any, pv: Any) -> Any:
    """A triangulated, duplicate-point-merged `~pyvista.PolyData`: the
    closed, manifold surface every Queries node needs.
    :func:`_ensure_polydata`'s ``extract_surface`` leaves coincident
    points at each face's shared edges unmerged (pyvista's
    ``dataset_surface`` algorithm on a grid-derived mesh), which
    ``select_enclosed_points``'s closure check -- and every other
    VTK-level query here -- would otherwise see as an open,
    non-manifold surface; ``clean()`` merges them."""
    return _ensure_polydata(mesh, pv).triangulate().clean()


def _bounding_diagonal(mesh: Any) -> float:
    """The Cartesian length of ``mesh.bounds``' diagonal -- Ray Trace's
    blank-``length`` default (2x this)."""
    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in mesh.bounds)
    return float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))


def _directions_from_payload(node: FunctionNode, payload: object, n: int) -> np.ndarray:
    """Ray Trace's optional ``directions`` port payload -> an
    ``(n, 3)`` Cartesian direction array: a ``(3,)`` array broadcasts
    to every origin, an ``(n, 3)`` array is used row for row."""
    if not isinstance(payload, Array):
        raise evaluation_error(
            node,
            "port 'directions' requires a primitive array; got "
            f"{type(payload).__name__}",
        )
    arr = np.asarray(payload.quantity.value, dtype=np.float64)
    if arr.shape == (3,):
        return np.tile(arr, (n, 1))
    if arr.shape == (n, 3):
        return arr
    raise evaluation_error(
        node,
        f"port 'directions' must have shape (3,) or ({n}, 3); got {arr.shape}",
    )


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.ray-vertex",
    menu_path=_MENU_QUERIES,
    name="Line Intersection",
)
class LineIntersectionNode(_MeshFilterBase):
    """``[x, surface: dataset] -> dataset(stack)`` -- the intersection
    points of ``x``'s polylines with ``surface``, found via one
    `~vtkmodules.vtkCommonDataModel.vtkCellLocator` built over
    ``surface`` (:func:`_surface_locator`) and reused across every
    segment.  Geometry is
    always computed in Cartesian (``to_cartesian``); the hit points
    come back as a 1-D stack (:func:`_hits_stack`) carrying whichever
    of ``line``/``segment``/``distance`` (``arrays`` includes
    ``'indices'``), ``surface_``-prefixed sampled surface arrays
    (``'surface_values'``), and interpolated line arrays
    (``'line_values'``) are selected.  ``line`` names ``x``'s own input
    row (:func:`_line_row_map`, Ray Trace's ``origin`` precedent) for a
    `~_pva.base.dataset.StackDataset` / `~_pva.base.dataset.FieldLines`
    ``x`` -- an all-NaN row is dropped by promotion and so never
    appears; for a `~_pva.base.mesh.MeshDataset` ``x`` there is no row
    notion and ``line`` is simply the mesh's own polyline index."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port(
                "surface",
                (Kind("dataset"),),
                doc="The surface to intersect x's lines with",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "arrays",
                    ParamKind.MULTICHOICE,
                    ("indices",),
                    choices=["indices", "surface_values", "line_values"],
                ),
                Parameter("first_hit", ParamKind.BOOL, False),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x_payload = get_input(self, inputs, "x")
            x_ds = to_mesh(x_payload)
            surface_ds = to_mesh(get_input(self, inputs, "surface"))
            lines_c = to_cartesian(x_ds)
            require(self, isinstance(lines_c, pv.PolyData), "x has no line segments")
            segments = _polyline_segments(lines_c)
            require(self, segments.shape[0] > 0, "x has no line segments")
            row_map = _line_row_map(x_payload)
            surf = _closed_surface(to_cartesian(surface_ds), pv)
            tree = _surface_locator(surf)
            pts = np.asarray(lines_c.points, dtype=np.float64)
            arrays_selected = self.params["arrays"].value or set()
            first_hit = self._bool("first_hit")

            cumulative: dict[int, float] = {}
            seg_counter: dict[int, int] = {}
            raw_hits: list[tuple[int, int, float, np.ndarray, int, int, float]] = []
            for line_idx_raw, i0, i1 in segments:
                mesh_line_idx = int(line_idx_raw)
                row_idx = (
                    int(row_map[mesh_line_idx])
                    if row_map is not None
                    else mesh_line_idx
                )
                p0 = pts[i0]
                p1 = pts[i1]
                seg_len = float(np.linalg.norm(p1 - p0))
                base = cumulative.get(mesh_line_idx, 0.0)
                seg_idx = seg_counter.get(mesh_line_idx, 0)
                for xyz, _cell_id, t in _segment_hits(tree, p0, p1, first=False):
                    raw_hits.append(
                        (
                            row_idx,
                            seg_idx,
                            base + t * seg_len,
                            xyz,
                            int(i0),
                            int(i1),
                            t,
                        )
                    )
                cumulative[mesh_line_idx] = base + seg_len
                seg_counter[mesh_line_idx] = seg_idx + 1
            raw_hits.sort(key=lambda hit: (hit[0], hit[2]))

            if first_hit:
                best: dict[int, tuple] = {}
                for hit in raw_hits:
                    if hit[0] not in best or hit[2] < best[hit[0]][2]:
                        best[hit[0]] = hit
                raw_hits = sorted(best.values(), key=lambda hit: hit[0])
            require(self, len(raw_hits) > 0, "no intersections")

            hit_xyz = np.array([hit[3] for hit in raw_hits], dtype=np.float64)
            out_arrays: dict[str, u.Quantity] = {}
            if "indices" in arrays_selected:
                line_arr = np.array([hit[0] for hit in raw_hits], dtype=np.int64)
                segment_arr = np.array([hit[1] for hit in raw_hits], dtype=np.int64)
                out_arrays["line"] = u.Quantity(
                    line_arr, u.dimensionless_unscaled, dtype=None, copy=False
                )
                out_arrays["segment"] = u.Quantity(
                    segment_arr, u.dimensionless_unscaled, dtype=None, copy=False
                )
                out_arrays["distance"] = u.Quantity(
                    [hit[2] for hit in raw_hits], u.R_sun
                )
            if "surface_values" in arrays_selected:
                sampled = pv.PolyData(hit_xyz).sample(surf)
                for name in surf.point_data:
                    arr = np.asarray(sampled.point_data[name])
                    unit = surface_ds.units.get(name, u.dimensionless_unscaled)
                    ncomp = 1 if arr.ndim == 1 else arr.shape[1]
                    for i, comp_name in enumerate(expand_array_name(name, ncomp)):
                        comp_arr = arr if ncomp == 1 else arr[:, i]
                        out_arrays.setdefault(
                            f"surface_{comp_name}", u.Quantity(comp_arr, unit)
                        )
            if "line_values" in arrays_selected:
                for name in lines_c.point_data:
                    arr = np.asarray(lines_c.point_data[name])
                    unit = x_ds.units.get(name, u.dimensionless_unscaled)
                    ncomp = 1 if arr.ndim == 1 else arr.shape[1]
                    interp = np.array(
                        [
                            (1 - hit[6]) * arr[hit[4]] + hit[6] * arr[hit[5]]
                            for hit in raw_hits
                        ]
                    )
                    for i, comp_name in enumerate(expand_array_name(name, ncomp)):
                        comp_arr = interp if ncomp == 1 else interp[:, i]
                        out_arrays.setdefault(comp_name, u.Quantity(comp_arr, unit))
            return _hits_stack(hit_xyz, out_arrays)


@register_node(
    family="functions",
    icon="mdi.ray-start-arrow",
    menu_path=_MENU_QUERIES,
    name="Ray Trace",
)
class RayTraceNode(_MeshFilterBase):
    """``[x: dataset, directions?: primitive] -> dataset(stack)`` --
    one `~vtkmodules.vtkCommonDataModel.vtkCellLocator` ray per point
    of ``x`` (its native ``(r, t, p)`` scales,
    :func:`~_pva.base.geometry.rtp_native`), cast toward ``direction``
    (or the connected ``directions`` array -- one triple per origin or
    a single shared triple, ``Port.shadows``) against ``surface``.
    ``direction`` may instead be typed in the local spherical basis
    (``direction_sph``, ``direction_frame``, module docstring), rotated
    once per origin at that origin's own (θ, φ)
    (:func:`~_pva.base.geometry.spherical_basis_to_xyz_many`); both
    rows hide while ``directions`` is connected (it shadows
    ``direction``, ``direction_sph``, and ``direction_frame`` alike)."""

    __slots__ = ("_directions_connected",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        self._directions_connected = False

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port("surface", (Kind("dataset"),), doc="The surface to ray-trace against"),
            Port(
                "directions",
                (Kind("primitive", "array"),),
                optional=True,
                shadows=("direction", "direction_sph", "direction_frame"),
                label="Directions",
                doc=(
                    "Explicit Cartesian (x, y, z) ray directions, shape (3,) "
                    "or (k, 3); overrides direction while connected"
                ),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _direction_frame_param(),
                _axes_param("direction", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "direction_sph", (1.0, 0.0, 0.0), label="Direction", port=False
                ),
                Parameter("length", ParamKind.FLOAT, minimum=0.0),
                Parameter("first_hit", ParamKind.BOOL, True),
            )
        )

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        """Track the ``directions`` port's connection so
        :meth:`visible_params` can hide ``direction_frame`` /
        ``direction`` / ``direction_sph`` while it is shadowed."""
        if port == "directions":
            self._directions_connected = kinds is not None

    def visible_params(self) -> tuple[str, ...] | None:
        if self._directions_connected:
            return ("length", "first_hit")
        if self._direction_frame() == "spherical":
            return ("direction_frame", "direction_sph", "length", "first_hit")
        return ("direction_frame", "direction", "length", "first_hit")

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x_payload = get_input(self, inputs, "x")
            if not isinstance(x_payload, (GridDataset, StackDataset)):
                raise evaluation_error(
                    self,
                    "port 'x' requires a grid or stack dataset; got "
                    f"{type(x_payload).__name__}",
                )
            surface_ds = to_mesh(get_input(self, inputs, "surface"))
            origins_rtp = rtp_native(x_payload)
            origins_xyz = rtp_to_xyz(origins_rtp).T
            finite = np.all(np.isfinite(origins_xyz), axis=1)
            origin_index = np.nonzero(finite)[0]
            origins_xyz = origins_xyz[finite]
            origins_rtp = origins_rtp[:, finite]
            require(self, origins_xyz.shape[0] > 0, "port 'x' has no finite points")

            directions_payload = inputs.get("directions")
            if directions_payload is not None:
                directions = _directions_from_payload(
                    self, directions_payload, origins_xyz.shape[0]
                )
            elif self._direction_frame() == "spherical":
                directions = spherical_basis_to_xyz_many(
                    self._vector("direction_sph"), origins_rtp[1], origins_rtp[2]
                )
            else:
                direction = np.asarray(self._vector("direction"), dtype=np.float64)
                directions = np.tile(direction, (origins_xyz.shape[0], 1))
            norms = np.linalg.norm(directions, axis=1)
            require(self, bool(np.all(norms > 0)), "direction must be non-zero")
            directions = directions / norms[:, None]

            surf = _closed_surface(to_cartesian(surface_ds), pv)
            length = self._float("length")
            if length is None:
                length = 2.0 * _bounding_diagonal(surf)
            first_hit = self._bool("first_hit")

            tree = _surface_locator(surf)
            hits: list[tuple[int, np.ndarray, int, float]] = []
            for i in range(origins_xyz.shape[0]):
                p0 = origins_xyz[i]
                p1 = p0 + directions[i] * length
                for xyz, cell_id, t in _segment_hits(tree, p0, p1, first=first_hit):
                    hits.append((int(origin_index[i]), xyz, cell_id, t * length))
            require(self, len(hits) > 0, "no intersections")

            hit_xyz = np.array([hit[1] for hit in hits], dtype=np.float64)
            origin_arr = np.array([hit[0] for hit in hits], dtype=np.int64)
            cell_arr = np.array([hit[2] for hit in hits], dtype=np.int64)
            arrays: dict[str, u.Quantity] = {
                "origin": u.Quantity(
                    origin_arr, u.dimensionless_unscaled, dtype=None, copy=False
                ),
                "cell": u.Quantity(
                    cell_arr, u.dimensionless_unscaled, dtype=None, copy=False
                ),
                "distance": u.Quantity([hit[3] for hit in hits], u.R_sun),
            }
            return _hits_stack(hit_xyz, arrays)


@register_node(
    family="functions",
    icon="mdi.selection-ellipse",
    menu_path=_MENU_QUERIES,
    name="Enclosed Points",
)
class EnclosedPointsNode(_MeshFilterBase):
    """``[x, surface: dataset] -> dataset(mesh)`` --
    ``DataSet.select_enclosed_points``: which of ``x``'s points lie
    inside (or, ``mode='outside'``, outside) ``surface``;
    ``mode='mask'`` keeps every point of ``x`` and adds an ``inside``
    0/1 array instead of extracting a subset."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port("surface", (Kind("dataset"),), doc="The enclosing surface"),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "mode",
                    ParamKind.CHOICE,
                    "inside",
                    choices=["inside", "outside", "mask"],
                ),
                Parameter("tolerance", ParamKind.FLOAT, 0.001, minimum=0.0),
                Parameter("check_surface", ParamKind.BOOL, True),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x_ds = to_mesh(get_input(self, inputs, "x"))
            surface_ds = to_mesh(get_input(self, inputs, "surface"))
            x_c = to_cartesian(x_ds)
            surf = _closed_surface(to_cartesian(surface_ds), pv)
            mode = self._choice("mode") or "inside"
            tolerance = self._float("tolerance", 0.001)
            check_surface = self._bool("check_surface")
            sel = x_c.select_enclosed_points(
                surf,
                tolerance=tolerance,
                inside_out=(mode == "outside"),
                check_surface=check_surface,
            )
            if mode == "mask":
                sel.rename_array("SelectedPoints", "inside", preference="point")
                sel.point_data["inside"] = np.asarray(sel.point_data["inside"]).astype(
                    np.int64
                )
                return to_spherical(sel, x_ds.units)
            mask = np.asarray(sel.point_data["SelectedPoints"]).astype(bool)
            require(self, bool(np.any(mask)), "no points inside or outside the surface")
            extracted = sel.extract_points(mask, adjacent_cells=False)
            if isinstance(x_c, pv.PolyData) and x_c.n_faces > 0:
                extracted = extracted.extract_surface()
            if "SelectedPoints" in extracted.point_data:
                del extracted.point_data["SelectedPoints"]
            return to_spherical(extracted, x_ds.units)


@register_node(
    family="functions",
    icon="mdi.ruler",
    menu_path=_MENU_QUERIES,
    name="Implicit Distance",
)
class ImplicitDistanceNode(_MeshFilterBase):
    """``[x, surface: dataset] -> dataset(mesh)`` --
    ``DataSet.compute_implicit_distance``: signed Cartesian distance
    from each of ``x``'s points to ``surface`` (negative inside,
    positive outside)."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port("surface", (Kind("dataset"),), doc="The surface to measure against"),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("absolute", ParamKind.BOOL, False),))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x_ds = to_mesh(get_input(self, inputs, "x"))
            surface_ds = to_mesh(get_input(self, inputs, "surface"))
            x_c = to_cartesian(x_ds)
            surf = _closed_surface(to_cartesian(surface_ds), pv)
            out = x_c.compute_implicit_distance(surf)
            arr = np.asarray(out.point_data["implicit_distance"], dtype=np.float64)
            if self._bool("absolute"):
                arr = np.abs(arr)
            out.point_data["implicit_distance"] = arr
            units = {**x_ds.units, "implicit_distance": u.R_sun}
            return to_spherical(out, units)


@register_node(
    family="functions",
    icon="mdi.target",
    menu_path=_MENU_QUERIES,
    name="Closest Point",
)
class ClosestPointNode(_MeshFilterBase):
    """``[x, surface: dataset] -> dataset(stack | mesh)`` --
    ``DataSet.find_closest_cell(..., return_closest_point=True)``:
    ``output='points'`` returns the closest point on ``surface`` to
    each of ``x``'s points as a hit stack (:func:`_hits_stack`,
    carrying ``x``'s own value arrays and the hit ``cell``);
    ``output='distance'`` instead keeps ``x`` itself and adds a
    ``distance`` array."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port("surface", (Kind("dataset"),), doc="The surface to measure against"),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "output",
                    ParamKind.CHOICE,
                    "points",
                    choices=["points", "distance"],
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (Kind("dataset", "stack"), Kind("dataset", "mesh"))

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x_ds = to_mesh(get_input(self, inputs, "x"))
            surface_ds = to_mesh(get_input(self, inputs, "surface"))
            x_c = to_cartesian(x_ds)
            surf = _closed_surface(to_cartesian(surface_ds), pv)
            points_xyz = np.asarray(x_c.points, dtype=np.float64)
            cells, closest = surf.find_closest_cell(
                points_xyz, return_closest_point=True
            )
            cells = np.atleast_1d(np.asarray(cells, dtype=np.int64))
            closest = np.atleast_2d(np.asarray(closest, dtype=np.float64))
            distance = np.linalg.norm(closest - points_xyz, axis=1)
            output = self._choice("output") or "points"
            if output == "distance":
                x_c.point_data["distance"] = distance
                units = {**x_ds.units, "distance": u.R_sun}
                return to_spherical(x_c, units)
            arrays: dict[str, u.Quantity] = {
                "distance": u.Quantity(distance, u.R_sun),
                "cell": u.Quantity(
                    cells, u.dimensionless_unscaled, dtype=None, copy=False
                ),
            }
            for name in x_c.point_data:
                arr = np.asarray(x_c.point_data[name])
                unit = x_ds.units.get(name, u.dimensionless_unscaled)
                ncomp = 1 if arr.ndim == 1 else arr.shape[1]
                for i, comp_name in enumerate(expand_array_name(name, ncomp)):
                    comp_arr = arr if ncomp == 1 else arr[:, i]
                    arrays.setdefault(comp_name, u.Quantity(comp_arr, unit))
            return _hits_stack(closest, arrays)


#: Collision's ``contact_mode`` CHOICE -> pyvista's int codes.
_COLLISION_CONTACT_MODES: dict[str, int] = {"all": 0, "first": 1, "halfway": 2}


@register_node(
    family="functions",
    icon="mdi.circle-double",
    menu_path=_MENU_QUERIES,
    name="Collision",
)
class CollisionNode(_MeshFilterBase):
    """``[x, y: dataset] -> dataset(mesh)`` -- ``PolyData.collision``:
    ``output='contacts'`` returns the colliding cells of ``x``
    (``extract_cells`` on the field-data contact-cell-id list,
    ``field_data['ContactCells']``, surface-extracted back to faces);
    ``output='marked'`` returns the filter's own result mesh with its
    ``collision_rgba`` cell scalars (``generate_scalars=True``) -- cell
    data is dropped on demotion, so only this mesh form keeps them."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            *super().declare_ports(),
            Port(
                "y",
                (Kind("dataset"),),
                doc="The second surface to test collision with x",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "output",
                    ParamKind.CHOICE,
                    "contacts",
                    choices=["contacts", "marked"],
                ),
                Parameter(
                    "contact_mode",
                    ParamKind.CHOICE,
                    "all",
                    choices=["all", "first", "halfway"],
                ),
                Parameter("box_tolerance", ParamKind.FLOAT, 0.001, minimum=0.0),
                Parameter("cell_tolerance", ParamKind.FLOAT, 0.0, minimum=0.0),
            )
        )

    def _apply(self, ds: MeshDataset) -> MeshDataset:
        raise NotImplementedError  # evaluate is overridden (needs both ports)

    def evaluate(self, inputs: dict[str, object]) -> object:
        import pyvista as pv

        with guard(self):
            x_ds = to_mesh(get_input(self, inputs, "x"))
            y_ds = to_mesh(get_input(self, inputs, "y"))
            x_poly = _closed_surface(to_cartesian(x_ds), pv)
            y_poly = _closed_surface(to_cartesian(y_ds), pv)
            output = self._choice("output") or "contacts"
            contact_mode = _COLLISION_CONTACT_MODES[
                self._choice("contact_mode") or "all"
            ]
            box_tolerance = self._float("box_tolerance", 0.001)
            cell_tolerance = self._float("cell_tolerance", 0.0)
            col, n = x_poly.collision(
                y_poly,
                contact_mode=contact_mode,
                box_tolerance=box_tolerance,
                cell_tolerance=cell_tolerance,
                generate_scalars=(output == "marked"),
            )
            units = {**y_ds.units, **x_ds.units}
            if output == "contacts":
                require(self, n > 0, "the surfaces do not collide")
                extracted = x_poly.extract_cells(
                    col.field_data["ContactCells"]
                ).extract_surface()
                return to_spherical(extracted, units)
            return to_spherical(col, units)
