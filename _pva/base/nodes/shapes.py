"""Shape nodes: pyvista primitive-mesh constructors.

SCHEMA (Datasets > Shapes): a menu of basic pyvista meshes -- Sphere,
Cube, Plane, Rectangle, Line, Circle, Disc, Cylinder, Cone, Arrow -- plus a
Thomson Sphere with an observer position, a Curtain spanned from a
path, and a Grid Lines constructor,
each carried through the graph as a faces-bearing ``dataset(surface)``
(`SurfaceDataset`,
``base/dataset.py``) and rendered with its real faces (Leaves' Plot
``mesh`` form, ``base/nodes/leaves.py``) -- **except Line and Circle**: a
pyvista polyline has ``lines`` connectivity, not ``faces``, so it is
not a Surface; `LineNode` and `CircleNode` return a plain
``dataset(stack)`` instead
(a 1-D plain stack already defaults the Plot node's Stack Form to
``splines``, so it renders as a connected line with no manual form
change).  **Grid Lines** is the other exception: its three spline
families have their own sample resolutions and cannot share one
rectangular stack, so `GridLinesNode` returns a ``dataset(mesh)`` of
polylines (``base/gridlines.py``) with no position ports.

``_ShapeNode`` is the shared base: every position-like parameter
(``center``, ``pointa`` / ``pointb`` / ``pointc``, ``start``,
``observer``) gets an optional same-named input port shadowing it
(``dataset(stack)`` / ``dataset(surface)`` / a flat 3-element
``primitive(array)``; first point of a multi-point payload) -- a Shape
otherwise merges no upstream primitives, unlike the Grid/Stack
constructors -- one output kind (``dataset(surface)`` for every shape
but Line and Circle), all registered under the shared ``('Datasets', 'Shapes')``
menu path so they group under one submenu (the single-entry flattening
gotcha). ``evaluate`` lazily imports
``pyvista`` -- this module stays importable headless, like every other
``base/`` module, and pyvista is only ever touched at evaluation time
-- builds the native pyvista `~pyvista.PolyData` (``triangulate()`` is
deliberately **not** applied; native faces are kept as-is), and
converts its Cartesian ``points`` (R_sun) to (r, t, p) via
``base/geometry.py`` (`_ShapeNode._points_rtp`, shared by the
`SurfaceDataset` path and `LineNode`'s plain-stack override).

Position-like parameters (``center``, ``pointa`` / ``pointb`` /
``pointc``, ``start``, ``observer``) are pickable 3-component VECTOR
parameters (r, θ, φ; R_sun, rad, rad) so the plotter's pick affordance
can fill them in as three spinners, with a comma/space-separated
``"r,t,p"`` string still accepted as legacy input
(:meth:`~_pva.base.params.Parameter._validate_vector`); direction /
normal parameters are plain Cartesian VECTOR (x, y, z; no units, not
pickable) by default, or the
local spherical basis (r̂ outward, θ̂ toward increasing colatitude, φ̂
prograde) at the shape's own position -- Plane/Cylinder/Cone/Arrow
``direction`` and Disc ``normal`` each carry a ``direction_frame``
CHOICE (``'cartesian'`` | ``'spherical'``) and a ``<name>_sph`` VECTOR
twin (:data:`~_pva.base.nodes._vectors._DIRECTION_SPH_VECTOR`); exactly
one of the two rows shows at a time (:meth:`_ShapeNode.visible_params`)
because a VECTOR row's ``component_labels`` are fixed at construction
and the editor never re-reads them (``views/editors.py``) -- so the
row can't be relabeled in place and two rows share the one slot
instead, evaluated by :meth:`_ShapeNode._direction` via
:func:`~_pva.base.geometry.spherical_basis_to_xyz`.  Each such shape also
declares one optional catalog port named after the Cartesian row
(``direction`` / ``normal``) accepting a 3-element ``primitive(array)``;
it shadows both twins (not ``direction_frame``) and its triple is read
in the selected frame exactly as the visible row would be. Sizes are FLOAT
seeded with ``unit="R_sun"`` but left free
to change unit (no ``unit_choices`` constraint, matching Number's "any
astropy unit" precedent) -- :meth:`_ShapeNode._float` converts through
:func:`~_pva.base.quantity.to_unit` to R_sun before building, so a
radius entered in km (say) is read correctly rather than as a bare
R_sun number; resolutions are INT.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np
from astropy import units as u

from ..dataset import StackDataset, SurfaceDataset
from ..errors import EvaluationError, ValidationError
from ..geometry import (
    points_from_payload,
    rtp_to_xyz,
    spherical_basis_to_xyz,
    xyz_to_rtp,
)
from ..gridlines import build_grid_lines, grid_axis_params, read_grid_axes
from ..mesh import MeshDataset
from ..params import Parameter, ParameterSet, ParamKind
from ..quantity import to_unit
from ..registries import register_node
from ._vectors import (
    _POSITION_KINDS,
    _direction_frame_param,
    _direction_param,
    _direction_port,
    _direction_sph_param,
    _position_param,
    _position_port,
    _triple_from_payload,
)
from .abc import ConstructorNode, Kind, Port

__all__ = [
    "SphereNode",
    "CubeNode",
    "PlaneNode",
    "RectangleNode",
    "LineNode",
    "CircleNode",
    "GridLinesNode",
    "DiscNode",
    "CylinderNode",
    "ConeNode",
    "ArrowNode",
    "ThomsonSphereNode",
    "CurtainNode",
]

#: The shared Nodes-menu path -- every Shape registers here so they group
#: under one "Shapes" submenu (the single-entry flattening gotcha).
_MENU_PATH: tuple[str, str] = ("Datasets", "Shapes")


def _rtp_tuple(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    """A default (r, t, p) VECTOR value computed from a Cartesian
    default (so every position-like parameter's default matches
    pyvista's own Cartesian default exactly, round-tripped through our
    own conversion)."""
    r, t, p = xyz_to_rtp(np.array(xyz, dtype=np.float64))
    return (float(r), float(t), float(p))


#: Position-parameter defaults, computed from the matching pyvista
#: constructor's own Cartesian default.
_ORIGIN = _rtp_tuple((0.0, 0.0, 0.0))
_LINE_A = _rtp_tuple((-0.5, 0.0, 0.0))
_LINE_B = _rtp_tuple((0.5, 0.0, 0.0))
_RECT_A = _rtp_tuple((1.0, 0.0, 0.0))
_RECT_B = _rtp_tuple((1.0, 1.0, 0.0))
_RECT_C = _rtp_tuple((0.0, 1.0, 0.0))
_THOMSON_OBSERVER = (215.0, 1.5708, 0.0)

# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------


class _ShapeNode(ConstructorNode):
    """Shared machinery: one optional position port per position-like
    parameter, one ``dataset(surface)`` output.

    Subclasses declare their own parameters and override
    :meth:`_build_mesh` to return the pyvista `~pyvista.PolyData`; a
    subclass with position-like parameters sets :attr:`_POSITION_PORTS`
    to their names to get a same-named optional port for each. A
    subclass with a direction/normal parameter sets
    :attr:`_DIRECTION_PARAMS` to its Cartesian name(s) and
    :attr:`_DIRECTION_ANCHOR` to the position parameter its spherical
    twin rotates at, to get the ``direction_frame`` toggle's
    :meth:`visible_params` handling for free.
    """

    __slots__ = ()

    #: Position-parameter names that get a same-named optional port
    #: (``declare_ports``); empty for shapes with no position ports.
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ()

    #: Cartesian direction/normal parameter name(s) that carry a
    #: ``<name>_sph`` local-basis twin (module docstring); empty for a
    #: shape with no direction/normal parameter.
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ()

    #: The position parameter :meth:`_direction`'s spherical twin
    #: rotates at (``center`` for Plane/Disc/Cylinder/Cone, ``start``
    #: for Arrow); required whenever :attr:`_DIRECTION_PARAMS` is set.
    _DIRECTION_ANCHOR: ClassVar[str | None] = None

    def declare_ports(self) -> Iterable[Port]:
        ports = [_position_port(name) for name in self._POSITION_PORTS]
        ports.extend(
            _direction_port(name, name.title()) for name in self._DIRECTION_PARAMS
        )
        return tuple(ports)

    def output_kind(self) -> Kind:
        return Kind("dataset", "surface")

    def visible_params(self) -> tuple[str, ...] | None:
        """Every declared parameter, minus whichever of a direction
        row's two twins (``<name>`` / ``<name>_sph``) the
        ``direction_frame`` CHOICE doesn't select -- the VECTOR
        ``component_labels``-fixed-at-construction constraint means the
        row itself can't be relabeled in place, so two rows share the
        one slot instead (module docstring). ``None`` (every parameter
        shown) for a shape with no direction/normal parameter."""
        if not self._DIRECTION_PARAMS:
            return None
        hidden = {
            f"{name}_sph" if self._direction_frame() == "cartesian" else name
            for name in self._DIRECTION_PARAMS
        }
        return tuple(param.name for param in self.params if param.name not in hidden)

    # -- parameter reading -------------------------------------------------

    def _triple(self, name: str) -> tuple[float, float, float]:
        """A VECTOR parameter's (a, b, c) tuple; blank fails clearly."""
        value = self.params[name].value
        if value is None:
            self._fail(f"parameter {name!r} is blank")
        return value

    def _position_rtp(self, inputs: dict[str, object], name: str) -> np.ndarray:
        """The (r, t, p) triple for a position-like parameter: the
        port's payload (its first point) when connected, else the
        typed parameter."""
        payload = inputs.get(name)
        if payload is not None:
            try:
                points = points_from_payload(payload)
            except EvaluationError as exc:
                self._fail(f"port {name!r}: {exc}", cause=exc)
            return points[:, 0]
        return np.asarray(self._triple(name), dtype=np.float64)

    def _position(self, inputs: dict[str, object], name: str) -> np.ndarray:
        """A pickable (r, t, p) position -- port or VECTOR parameter --
        converted to Cartesian (x, y, z) in R_sun for the pyvista
        constructor."""
        return rtp_to_xyz(self._position_rtp(inputs, name))

    def _direction_frame(self) -> str:
        """The ``direction_frame`` CHOICE's value (``'cartesian'`` when
        the shape declares no direction/normal parameter at all)."""
        if "direction_frame" in self.params:
            return self.params["direction_frame"].value or "cartesian"
        return "cartesian"

    def _direction(self, inputs: dict[str, object], name: str) -> np.ndarray:
        """A direction/normal VECTOR, in Cartesian (x, y, z): the plain
        ``name`` parameter while ``direction_frame`` is ``'cartesian'``;
        otherwise ``name``'s local-basis ``<name>_sph`` twin, rotated to
        Cartesian at :attr:`_DIRECTION_ANCHOR`'s (θ, φ)
        (:func:`~_pva.base.geometry.spherical_basis_to_xyz`).  A wired
        ``name`` port supplies the triple in place of the visible row;
        the frame branch applies to it unchanged."""
        wired = inputs.get(name)
        if wired is not None:
            try:
                triple = _triple_from_payload(wired, name)
            except EvaluationError as exc:
                self._fail(str(exc), cause=exc)
        else:
            triple = None
        if self._direction_frame() == "spherical":
            v = triple if triple is not None else self._triple(f"{name}_sph")
            rtp = self._position_rtp(inputs, self._DIRECTION_ANCHOR)
            return spherical_basis_to_xyz(v, rtp[1], rtp[2])
        if triple is not None:
            return np.asarray(triple, dtype=np.float64)
        return np.asarray(self._triple(name), dtype=np.float64)

    def _float(self, name: str) -> float:
        """A FLOAT parameter's value, converted to R_sun when it
        carries a unit (reading ``.value`` raw ignored a
        non-R_sun unit the user set)."""
        param = self.params[name]
        if param.value is None:
            self._fail(f"parameter {name!r} is blank")
        value = param.forwarded_value()
        if isinstance(value, u.Quantity):
            try:
                value = to_unit(value, u.R_sun).value
            except ValidationError as exc:
                self._fail(f"parameter {name!r}: {exc}", cause=exc)
        return float(value)

    def _int(self, name: str) -> int:
        value = self.params[name].value
        if value is None:
            self._fail(f"parameter {name!r} is blank")
        return int(value)

    def _bool(self, name: str) -> bool:
        return bool(self.params[name].value)

    # -- evaluation ----------------------------------------------------------

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        """Build the pyvista PolyData. Overridden per shape."""
        raise NotImplementedError

    def _points_rtp(self, mesh: Any) -> tuple[u.Quantity, u.Quantity, u.Quantity]:
        """The built mesh's Cartesian ``points`` converted to (r, t, p)
        Quantities (R_sun, rad, rad) -- shared by the `SurfaceDataset`
        path here and `LineNode`'s plain-stack override."""
        points = np.asarray(mesh.points, dtype=np.float64)
        rtp = xyz_to_rtp(points.T)
        return (
            u.Quantity(rtp[0], u.R_sun),
            u.Quantity(rtp[1], u.rad),
            u.Quantity(rtp[2], u.rad),
        )

    def _stack_from_mesh(self, mesh: Any, *, closed: bool) -> StackDataset:
        """The built mesh's points as a plain point stack; ``closed``
        appends the first point again so a spline through the stack
        returns to its start."""
        r, t, p = self._points_rtp(mesh)
        if closed:
            r, t, p = (
                u.Quantity(np.append(q.value, q.value[0]), q.unit) for q in (r, t, p)
            )
        try:
            return StackDataset(r, t, p, {})
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)

    def _run_build(self, inputs: dict[str, object]) -> Any:
        """Lazily import pyvista and build the mesh, wrapping any
        construction failure in a clear `EvaluationError`."""
        import pyvista as pv

        try:
            return self._build_mesh(pv, inputs)
        except EvaluationError:
            raise
        except Exception as exc:  # noqa: BLE001 -- node boundary
            self._fail(str(exc), cause=exc)

    def evaluate(self, inputs: dict[str, object]) -> SurfaceDataset:
        """Build the shape's PolyData and convert it to a `SurfaceDataset`.

        Raises
        ------
        EvaluationError
            On a malformed parameter or a pyvista construction failure.
        """
        mesh = self._run_build(inputs)
        r, t, p = self._points_rtp(mesh)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        try:
            return SurfaceDataset(r, t, p, {}, faces=faces)
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


@register_node(
    family="datasets",
    icon="mdi6.sphere",
    menu_path=_MENU_PATH,
    name="Sphere",
)
class SphereNode(_ShapeNode):
    """``[center?] -> dataset(surface)`` -- a UV sphere (`pyvista.Sphere`).

    ``theta_resolution`` / ``phi_resolution`` follow the application's
    physics convention (theta polar, phi azimuthal).  pyvista names
    them the other way round (its ``theta`` is longitude, its ``phi``
    latitude), so :meth:`_build_mesh` swaps them at the call.
    """

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("radius", ParamKind.FLOAT, 1.0, unit="R_sun"),
                _position_param("center", _ORIGIN),
                Parameter("theta_resolution", ParamKind.INT, 30),
                Parameter("phi_resolution", ParamKind.INT, 30),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        # Physics theta (polar) is pyvista's phi; physics phi
        # (azimuthal) is pyvista's theta.
        return pv.Sphere(
            radius=self._float("radius"),
            center=self._position(inputs, "center"),
            theta_resolution=self._int("phi_resolution"),
            phi_resolution=self._int("theta_resolution"),
        )


@register_node(
    family="datasets",
    icon="mdi.cube-outline",
    menu_path=_MENU_PATH,
    name="Cube",
)
class CubeNode(_ShapeNode):
    """``[center?] -> dataset(surface)`` -- a rectangular box (`pyvista.Cube`)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("center", _ORIGIN),
                Parameter("x_length", ParamKind.FLOAT, 1.0, unit="R_sun"),
                Parameter("y_length", ParamKind.FLOAT, 1.0, unit="R_sun"),
                Parameter("z_length", ParamKind.FLOAT, 1.0, unit="R_sun"),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Cube(
            center=self._position(inputs, "center"),
            x_length=self._float("x_length"),
            y_length=self._float("y_length"),
            z_length=self._float("z_length"),
        )


@register_node(
    family="datasets",
    icon="mdi.square-outline",
    menu_path=_MENU_PATH,
    name="Plane",
)
class PlaneNode(_ShapeNode):
    """``[center?] -> dataset(surface)`` -- a flat quad-mesh patch
    (`pyvista.Plane`); ``direction`` may be typed in the local
    spherical basis at ``center`` instead of Cartesian
    (``direction_frame``, module docstring)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ("direction",)
    _DIRECTION_ANCHOR: ClassVar[str | None] = "center"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("center", _ORIGIN),
                _direction_frame_param(),
                _direction_param("direction", (0.0, 0.0, 1.0), port=False),
                _direction_sph_param(
                    "direction_sph", (1.0, 0.0, 0.0), label="Direction", port=False
                ),
                Parameter("i_size", ParamKind.FLOAT, 1.0, unit="R_sun"),
                Parameter("j_size", ParamKind.FLOAT, 1.0, unit="R_sun"),
                Parameter("i_resolution", ParamKind.INT, 10),
                Parameter("j_resolution", ParamKind.INT, 10),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Plane(
            center=self._position(inputs, "center"),
            direction=self._direction(inputs, "direction"),
            i_size=self._float("i_size"),
            j_size=self._float("j_size"),
            i_resolution=self._int("i_resolution"),
            j_resolution=self._int("j_resolution"),
        )


@register_node(
    family="datasets",
    icon="mdi.rectangle-outline",
    menu_path=_MENU_PATH,
    name="Rectangle",
)
class RectangleNode(_ShapeNode):
    """``[pointa?, pointb?, pointc?] -> dataset(surface)`` -- a flat quad
    through three corners (`pyvista.Rectangle`); the three corners must
    define an orthogonal pair of edge vectors (pyvista's own
    requirement)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("pointa", "pointb", "pointc")

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("pointa", _RECT_A),
                _position_param("pointb", _RECT_B),
                _position_param("pointc", _RECT_C),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Rectangle(
            points=[
                self._position(inputs, "pointa"),
                self._position(inputs, "pointb"),
                self._position(inputs, "pointc"),
            ]
        )


@register_node(
    family="datasets",
    icon="mdi.vector-line",
    menu_path=_MENU_PATH,
    name="Line",
)
class LineNode(_ShapeNode):
    """``[pointa?, pointb?] -> dataset(stack)`` -- a line segment
    (`pyvista.Line`).

    Not a Surface: a pyvista polyline carries ``lines`` connectivity,
    not ``faces`` -- a `SurfaceDataset` with zero faces would render
    nothing under the ``mesh`` form (its default for a Surface input),
    an empty scene by default. Line therefore returns a plain point
    stack instead; a 1-D plain stack already defaults the Plot node's
    Stack Form to ``splines`` (`PlotNode.refresh_domains`), so it
    renders as a connected line with no manual form change.
    """

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("pointa", "pointb")

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("pointa", _LINE_A),
                _position_param("pointb", _LINE_B),
                Parameter("resolution", ParamKind.INT, 1),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Line(
            pointa=self._position(inputs, "pointa"),
            pointb=self._position(inputs, "pointb"),
            resolution=self._int("resolution"),
        )

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        """Build the polyline and return it as a plain point stack.

        Raises
        ------
        EvaluationError
            On a malformed parameter or a pyvista construction failure.
        """
        return self._stack_from_mesh(self._run_build(inputs), closed=False)


@register_node(
    family="datasets",
    icon="mdi.circle-outline",
    menu_path=_MENU_PATH,
    name="Circle",
)
class CircleNode(_ShapeNode):
    """``[center?] -> dataset(stack)`` -- a circle outline
    (`pyvista.Polygon` without fill), closed by repeating its first
    point; ``normal`` may be typed in the local spherical basis at
    ``center`` instead of Cartesian (``direction_frame``, module
    docstring).

    Like Line, the result is a plain point stack that Plot renders as
    splines by default; a filled circle is a Disc with ``inner`` 0.
    """

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ("normal",)
    _DIRECTION_ANCHOR: ClassVar[str | None] = "center"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("center", _ORIGIN),
                Parameter("radius", ParamKind.FLOAT, 1.0, unit="R_sun"),
                _direction_frame_param(),
                _direction_param("normal", (0.0, 0.0, 1.0), port=False),
                _direction_sph_param(
                    "normal_sph", (1.0, 0.0, 0.0), label="Normal", port=False
                ),
                Parameter("resolution", ParamKind.INT, 100),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Polygon(
            center=self._position(inputs, "center"),
            radius=self._float("radius"),
            normal=self._direction(inputs, "normal"),
            n_sides=self._int("resolution"),
            fill=False,
        )

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        """Build the circle and return it as a closed point stack
        (``resolution + 1`` points, first equal to last).

        Raises
        ------
        EvaluationError
            On a malformed parameter or a pyvista construction failure.
        """
        return self._stack_from_mesh(self._run_build(inputs), closed=True)


@register_node(
    family="datasets",
    icon="mdi.grid",
    menu_path=_MENU_PATH,
    name="Grid Lines",
)
class GridLinesNode(_ShapeNode):
    """``[] -> dataset(mesh)`` -- a structured spherical grid of lines,
    as pyvisual's ``Plot3d.add_grid`` draws it.

    Each of r (R_sun), θ and φ (any angle unit, default degrees) takes
    a range plus a ``(lines, res)`` pair: ``lines`` is the number of
    grid lines across that axis (the lines running along the other two
    axes sit at ``lines`` evenly spaced values of it) and ``res`` the
    number of samples along it for the lines that run *along* it; a
    collapsed axis (equal endpoints, one line) pins that coordinate.

    The result is a polyline-only mesh rather than a stack: the three
    line families have their own resolutions and cannot share one
    rectangular stack.  Wired into a Plot it shows the line-look rows
    (``line_width``, ``render_lines_as_tubes``), not ``show_edges``.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(grid_axis_params())

    def output_kind(self) -> Kind:
        return Kind("dataset", "mesh")

    def evaluate(self, inputs: dict[str, object]) -> MeshDataset:
        """Build the grid lines as a spherical `MeshDataset`.

        Raises
        ------
        EvaluationError
            On a malformed parameter or a pyvista construction failure.
        """
        try:
            r, t, p = read_grid_axes(self.params)
            mesh = build_grid_lines(r, t, p)
            return MeshDataset(mesh)
        except EvaluationError:
            raise
        except Exception as exc:  # noqa: BLE001 -- node boundary
            self._fail(str(exc), cause=exc)


@register_node(
    family="datasets",
    icon="mdi.disc",
    menu_path=_MENU_PATH,
    name="Disc",
)
class DiscNode(_ShapeNode):
    """``[center?] -> dataset(surface)`` -- an annular disc
    (`pyvista.Disc`); ``normal`` may be typed in the local spherical
    basis at ``center`` instead of Cartesian (``direction_frame``,
    module docstring)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ("normal",)
    _DIRECTION_ANCHOR: ClassVar[str | None] = "center"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("center", _ORIGIN),
                Parameter("inner", ParamKind.FLOAT, 0.25, unit="R_sun"),
                Parameter("outer", ParamKind.FLOAT, 0.5, unit="R_sun"),
                _direction_frame_param(),
                _direction_param("normal", (0.0, 0.0, 1.0), port=False),
                _direction_sph_param(
                    "normal_sph", (1.0, 0.0, 0.0), label="Normal", port=False
                ),
                Parameter(
                    "r_res", ParamKind.INT, 1, label="R Resolution"
                ),
                Parameter(
                    "c_res", ParamKind.INT, 6, label="C Resolution"
                ),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Disc(
            center=self._position(inputs, "center"),
            inner=self._float("inner"),
            outer=self._float("outer"),
            normal=self._direction(inputs, "normal"),
            r_res=self._int("r_res"),
            c_res=self._int("c_res"),
        )


@register_node(
    family="datasets",
    icon="mdi6.cylinder",
    menu_path=_MENU_PATH,
    name="Cylinder",
)
class CylinderNode(_ShapeNode):
    """``[center?] -> dataset(surface)`` -- a capped cylinder
    (`pyvista.Cylinder`); ``direction`` may be typed in the local
    spherical basis at ``center`` instead of Cartesian
    (``direction_frame``, module docstring)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ("direction",)
    _DIRECTION_ANCHOR: ClassVar[str | None] = "center"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("center", _ORIGIN),
                _direction_frame_param(),
                _direction_param("direction", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "direction_sph", (1.0, 0.0, 0.0), label="Direction", port=False
                ),
                Parameter("radius", ParamKind.FLOAT, 0.5, unit="R_sun"),
                Parameter("height", ParamKind.FLOAT, 1.0, unit="R_sun"),
                Parameter("resolution", ParamKind.INT, 100),
                Parameter("capping", ParamKind.BOOL, True),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Cylinder(
            center=self._position(inputs, "center"),
            direction=self._direction(inputs, "direction"),
            radius=self._float("radius"),
            height=self._float("height"),
            resolution=self._int("resolution"),
            capping=self._bool("capping"),
        )


@register_node(
    family="datasets",
    icon="mdi6.cone",
    menu_path=_MENU_PATH,
    name="Cone",
)
class ConeNode(_ShapeNode):
    """``[center?] -> dataset(surface)`` -- a capped cone
    (`pyvista.Cone`); ``direction`` may be typed in the local
    spherical basis at ``center`` instead of Cartesian
    (``direction_frame``, module docstring)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("center",)
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ("direction",)
    _DIRECTION_ANCHOR: ClassVar[str | None] = "center"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("center", _ORIGIN),
                _direction_frame_param(),
                _direction_param("direction", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "direction_sph", (1.0, 0.0, 0.0), label="Direction", port=False
                ),
                Parameter("height", ParamKind.FLOAT, 1.0, unit="R_sun"),
                Parameter("radius", ParamKind.FLOAT, 0.5, unit="R_sun"),
                Parameter("resolution", ParamKind.INT, 6),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Cone(
            center=self._position(inputs, "center"),
            direction=self._direction(inputs, "direction"),
            height=self._float("height"),
            radius=self._float("radius"),
            resolution=self._int("resolution"),
        )


@register_node(
    family="datasets",
    icon="mdi.arrow-top-right-thick",
    menu_path=_MENU_PATH,
    name="Arrow",
)
class ArrowNode(_ShapeNode):
    """``[start?] -> dataset(surface)`` -- a shafted arrow glyph
    (`pyvista.Arrow`); ``direction`` may be typed in the local
    spherical basis at ``start`` instead of Cartesian
    (``direction_frame``, module docstring)."""

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("start",)
    _DIRECTION_PARAMS: ClassVar[tuple[str, ...]] = ("direction",)
    _DIRECTION_ANCHOR: ClassVar[str | None] = "start"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("start", _ORIGIN),
                _direction_frame_param(),
                _direction_param("direction", (1.0, 0.0, 0.0), port=False),
                _direction_sph_param(
                    "direction_sph", (1.0, 0.0, 0.0), label="Direction", port=False
                ),
                Parameter("tip_length", ParamKind.FLOAT, 0.25),
                Parameter("tip_radius", ParamKind.FLOAT, 0.1),
                Parameter("shaft_radius", ParamKind.FLOAT, 0.05),
                Parameter("scale", ParamKind.FLOAT, 1.0, unit="R_sun"),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        return pv.Arrow(
            start=self._position(inputs, "start"),
            direction=self._direction(inputs, "direction"),
            tip_length=self._float("tip_length"),
            tip_radius=self._float("tip_radius"),
            shaft_radius=self._float("shaft_radius"),
            scale=self._float("scale"),
        )


@register_node(
    family="datasets",
    icon="mdi.weather-sunny",
    menu_path=_MENU_PATH,
    name="Thomson Sphere",
)
class ThomsonSphereNode(_ShapeNode):
    """``[observer?] -> dataset(surface)`` -- the Thomson sphere for an
    observer position (`pyvisual.core.mesh3d.build_thompson_sphere`):
    radius ``|observer| / 2``, centerc ``observer / 2``.

    The optional ``observer`` port shadows the ``observer`` parameter
    (``Port``'s generic ``shadows``): while connected, the payload's
    first point is used in place of the manual entry.

    ``theta_resolution`` (polar, default 180) / ``phi_resolution``
    (azimuthal, default 360) follow the application's physics
    convention and are swapped at the pyvista-convention call, exactly
    like :class:`SphereNode`.
    """

    __slots__ = ()
    _POSITION_PORTS: ClassVar[tuple[str, ...]] = ("observer",)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _position_param("observer", _THOMSON_OBSERVER),
                Parameter("theta_resolution", ParamKind.INT, 180),
                Parameter("phi_resolution", ParamKind.INT, 360),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        from pyvisual.core.mesh3d import build_thompson_sphere

        x, y, z = rtp_to_xyz(self._position_rtp(inputs, "observer"))
        return build_thompson_sphere(
            float(x),
            float(y),
            float(z),
            theta_resolution=self._int("phi_resolution"),
            phi_resolution=self._int("theta_resolution"),
        )


@register_node(
    family="datasets",
    icon="mdi.view-column",
    menu_path=_MENU_PATH,
    name="Curtain",
)
class CurtainNode(_ShapeNode):
    """``path -> dataset(surface)`` -- the ribbon between an inner
    radius and a path: every path point is spanned radially from
    ``r_min`` out to its own radius along its own colatitude and
    longitude.

    ``path`` takes every point of a ``primitive(array)`` ``(3, N)``, a
    ``dataset(stack)`` or a ``dataset(surface)`` (r in R_sun, θ and φ
    in radians), in order -- a spacecraft ephemeris gives a curtain
    hanging below the trajectory.  ``radial_res`` sets the number of
    quads between the inner radius and the path.  Sample the surface
    through a field to color it.  A path point at or inside ``r_min``
    gives a degenerate column, which is allowed.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "path",
                _POSITION_KINDS,
                label="Path",
                doc="Ordered (r, t, p) points the curtain is spanned from",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "r_min", ParamKind.FLOAT, 1.0, unit="R_sun", label="Inner radius"
                ),
                Parameter(
                    "radial_res",
                    ParamKind.INT,
                    1,
                    minimum=1,
                    label="Radial resolution",
                ),
            )
        )

    def _build_mesh(self, pv: Any, inputs: dict[str, object]) -> Any:
        payload = inputs.get("path")
        if payload is None:
            self._fail("port 'path' is not connected")
        try:
            points = points_from_payload(payload)
        except EvaluationError as exc:
            self._fail(f"port 'path': {exc}", cause=exc)
        n = points.shape[1]
        if n < 2:
            self._fail("Curtain needs a path of at least two points")
        r_min = self._float("r_min")
        res = max(self._int("radial_res"), 1)
        fractions = np.arange(res + 1, dtype=np.float64)[:, None] / res
        radii = r_min + (points[0][None, :] - r_min) * fractions
        rows = np.stack(
            (
                radii,
                np.broadcast_to(points[1], radii.shape),
                np.broadcast_to(points[2], radii.shape),
            )
        )
        xyz = rtp_to_xyz(rows.reshape(3, -1))
        base = (np.arange(n - 1)[None, :] + n * np.arange(res)[:, None]).ravel()
        quads = np.stack(
            (np.full(base.shape, 4), base, base + 1, base + 1 + n, base + n), axis=1
        )
        return pv.PolyData(
            np.ascontiguousarray(xyz.T), faces=quads.astype(np.int64).ravel()
        )
