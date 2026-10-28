"""Tests for base/nodes/shapes.py (Datasets > Shapes)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import NODE_REGISTRY, EvaluationError, Graph
from _pva.base.dataset import StackDataset, SurfaceDataset
from _pva.base.geometry import rtp_to_xyz, stack_from_xyz, xyz_to_rtp
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.base.nodes._vectors import _POSITION_KINDS
from _pva.base.nodes.leaves import PlotNode
from _pva.base.params import ParamKind
from _pva.base.primitives import Array, Number
from _pva.base.nodes.shapes import (
    ArrowNode,
    CircleNode,
    ConeNode,
    CubeNode,
    CurtainNode,
    CylinderNode,
    DiscNode,
    GridLinesNode,
    LineNode,
    PlaneNode,
    RectangleNode,
    SphereNode,
    ThomsonSphereNode,
)

#: (node class, Cartesian direction/normal param name, its spherical
#: (r, θ, φ) twin, and the position parameter the twin rotates at) --
#: the five Shapes with a ``direction_frame`` toggle.
DIRECTION_FRAME_CASES = (
    (PlaneNode, "direction", "direction_sph", "center"),
    (CircleNode, "normal", "normal_sph", "center"),
    (DiscNode, "normal", "normal_sph", "center"),
    (CylinderNode, "direction", "direction_sph", "center"),
    (ConeNode, "direction", "direction_sph", "center"),
    (ArrowNode, "direction", "direction_sph", "start"),
)

#: The (cls, cart_name, sph_name) projection of `DIRECTION_FRAME_CASES`,
#: for tests that don't need the anchor column.
_FRAME_CASES = tuple((cls, cart, sph) for cls, cart, sph, _anchor in DIRECTION_FRAME_CASES)

#: Every registered Shape (registration / menu-path / position-port
#: contracts apply regardless of output kind).
SHAPE_CLASSES = (
    ("Sphere", SphereNode),
    ("Cube", CubeNode),
    ("Plane", PlaneNode),
    ("Rectangle", RectangleNode),
    ("Line", LineNode),
    ("Circle", CircleNode),
    ("Disc", DiscNode),
    ("Cylinder", CylinderNode),
    ("Cone", ConeNode),
    ("Arrow", ArrowNode),
    ("Thomson Sphere", ThomsonSphereNode),
)

#: Shapes that output ``dataset(surface)`` -- everything but Line and
#: Circle, whose pyvista polylines have no faces (`LineNode` docstring);
#: each gets its own contract class instead.
SURFACE_SHAPE_CLASSES = tuple(
    (name, cls)
    for name, cls in SHAPE_CLASSES
    if cls not in (LineNode, CircleNode)
)


def _xyz(ds: SurfaceDataset) -> np.ndarray:
    return rtp_to_xyz(np.stack((ds.r.value, ds.t.value, ds.p.value)))


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    @pytest.mark.parametrize("name, cls", SHAPE_CLASSES)
    def test_registered_under_shapes_menu(self, name, cls):
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "datasets"
        assert spec.menu_path == ("Datasets", "Shapes")

    @pytest.mark.parametrize("name, cls", SURFACE_SHAPE_CLASSES)
    def test_output_kind_is_dataset_surface(self, name, cls):
        from _pva.base.nodes.abc import Kind

        assert cls().output_kind() == Kind("dataset", "surface")

    def test_line_output_kind_is_dataset_stack(self):
        from _pva.base.nodes.abc import Kind

        assert LineNode().output_kind() == Kind("dataset", "stack")

    @pytest.mark.parametrize(
        "cls, names",
        [
            (SphereNode, ("center",)),
            (CubeNode, ("center",)),
            (PlaneNode, ("center",)),
            (RectangleNode, ("pointa", "pointb", "pointc")),
            (LineNode, ("pointa", "pointb")),
            (CircleNode, ("center",)),
            (DiscNode, ("center",)),
            (CylinderNode, ("center",)),
            (ConeNode, ("center",)),
            (ArrowNode, ("start",)),
            (ThomsonSphereNode, ("observer",)),
        ],
    )
    def test_position_ports_match_position_params(self, cls, names):
        from _pva.base.nodes._vectors import _POSITION_KINDS

        node = cls()
        assert node.inputs == {}  # nothing exposed by default
        catalog = node.port_catalog()
        # The position ports are the only *explicit* (non-drive) catalog
        # entries -- a shape may also carry auto drive ports on its
        # other numeric params now (SCHEMA § parameter ports), which
        # this position-port-specific check must ignore.
        direction_names = {
            cart for c, cart, _sph, _anchor in DIRECTION_FRAME_CASES if c is cls
        }
        assert {n for n, p in catalog.items() if p.drives is None} == (
            set(names) | direction_names
        )
        for name in names:
            port = catalog[name]
            assert port.optional
            assert port.shadows == (name,)
            assert port.accepted == _POSITION_KINDS
            assert port.doc
        for name in direction_names:
            assert catalog[name].optional
            assert catalog[name].doc


# ---------------------------------------------------------------------------
# Shared contract: every shape evaluates to a valid, finite SurfaceDataset
# ---------------------------------------------------------------------------


class TestEvaluateContract:
    @pytest.mark.parametrize("name, cls", SURFACE_SHAPE_CLASSES)
    def test_evaluates_to_surface_dataset_with_finite_rtp(self, name, cls):
        out = cls().evaluate({})
        assert isinstance(out, SurfaceDataset)
        assert np.all(np.isfinite(out.r.value))
        assert np.all(np.isfinite(out.t.value))
        assert np.all(np.isfinite(out.p.value))
        assert out.r.unit == u.R_sun
        assert out.t.unit == u.rad
        assert out.p.unit == u.rad
        # faces were already validated by the constructor (in-bounds,
        # >= 3 vertices per block); a re-count is a cheap sanity check.
        assert out.n_faces >= 0


# ---------------------------------------------------------------------------
# Sphere
# ---------------------------------------------------------------------------


class TestSphere:
    def test_points_all_at_radius_from_centre(self):
        node = SphereNode()
        node.params.set("radius", 2.5)
        node.params.set("center", "3,1.0,0.5")
        out = node.evaluate({})
        centerc = rtp_to_xyz(np.array([3.0, 1.0, 0.5]))
        dist = np.linalg.norm(_xyz(out) - centerc[:, None], axis=0)
        np.testing.assert_allclose(dist, 2.5, atol=1e-4)

    def test_center_is_pickable(self):
        assert SphereNode().params["center"].pickable

    def test_n_faces_positive(self):
        assert SphereNode().evaluate({}).n_faces > 0

    def test_resolutions_follow_the_physics_convention(self):
        # theta_resolution counts polar rings (pole to pole),
        # phi_resolution counts azimuthal divisions -- the reverse of
        # pyvista's own naming, which the node swaps at the call.
        node = SphereNode()
        node.params.set("theta_resolution", 6)
        node.params.set("phi_resolution", 40)
        x, y, z = _xyz(node.evaluate({}))
        polar = np.round(np.degrees(np.arccos(np.clip(z, -1, 1))), 3)
        assert len(np.unique(polar)) == 6
        off_pole = np.hypot(x, y) > 1e-6
        azimuth = np.round(np.degrees(np.arctan2(y[off_pole], x[off_pole])), 3)
        assert len(np.unique(azimuth)) == 40

    def test_radius_in_km_converts_to_r_sun(self):
        # radius declares unit="R_sun" but used to read
        # `.value` raw, so a km-valued radius built at 1:1 scale
        # instead of converting.  km 1 R_sun's worth of km should
        # produce the same sphere as radius=1 R_sun.
        km_node = SphereNode()
        km_node.params["radius"].set_unit("km")
        km_node.params.set("radius", u.R_sun.to(u.km))
        rsun_node = SphereNode()
        rsun_node.params.set("radius", 1.0)
        np.testing.assert_allclose(
            _xyz(km_node.evaluate({})), _xyz(rsun_node.evaluate({})), atol=1e-6
        )


# ---------------------------------------------------------------------------
# C2: VECTOR migration -- tuples, legacy strings, blank, defaults
# ---------------------------------------------------------------------------


class TestVectorMigration:
    def test_center_accepts_a_tuple_directly(self):
        node = SphereNode()
        node.params.set("radius", 2.5)
        node.params.set("center", (3.0, 1.0, 0.5))
        out = node.evaluate({})
        centerc = rtp_to_xyz(np.array([3.0, 1.0, 0.5]))
        dist = np.linalg.norm(_xyz(out) - centerc[:, None], axis=0)
        np.testing.assert_allclose(dist, 2.5, atol=1e-4)

    def test_center_still_accepts_a_legacy_string(self):
        node = SphereNode()
        node.params.set("center", "1, 2, 0.5")
        assert node.params["center"].value == (1.0, 2.0, 0.5)

    def test_center_is_vector_kind_length_3(self):
        param = SphereNode().params["center"]
        assert param.kind is ParamKind.VECTOR
        assert param.length == 3
        assert param.component_labels == ("r", "θ", "φ")
        assert param.component_units == ("R_sun", "rad", "rad")

    def test_direction_is_vector_with_no_units(self):
        param = PlaneNode().params["direction"]
        assert param.kind is ParamKind.VECTOR
        assert param.component_labels == ("x", "y", "z")
        assert param.component_units is None
        assert param.pickable is False

    def test_blank_center_fails_at_evaluate(self):
        node = SphereNode()
        node.params.set("center", None)
        with pytest.raises(EvaluationError, match="blank"):
            node.evaluate({})

    def test_malformed_string_fails_at_set_not_evaluate(self):
        # C2 Risk: a malformed VECTOR string is now rejected at set()
        # time (session load), never reaching evaluate().
        from _pva.base import ValidationError

        node = SphereNode()
        with pytest.raises(ValidationError):
            node.params.set("center", "1,2")

    def test_origin_matches_pyvista_default(self):
        from _pva.base.geometry import xyz_to_rtp
        from _pva.base.nodes.shapes import _ORIGIN

        assert tuple(float(v) for v in xyz_to_rtp(np.array((0.0, 0.0, 0.0)))) == _ORIGIN

    def test_rectangle_defaults_match_pyvista_corners(self):
        from _pva.base.geometry import xyz_to_rtp
        from _pva.base.nodes.shapes import _RECT_A, _RECT_B, _RECT_C

        assert tuple(float(v) for v in xyz_to_rtp(np.array((1.0, 0.0, 0.0)))) == _RECT_A
        assert tuple(float(v) for v in xyz_to_rtp(np.array((1.0, 1.0, 0.0)))) == _RECT_B
        assert tuple(float(v) for v in xyz_to_rtp(np.array((0.0, 1.0, 0.0)))) == _RECT_C

    def test_line_defaults_match_pyvista_endpoints(self):
        from _pva.base.geometry import xyz_to_rtp
        from _pva.base.nodes.shapes import _LINE_A, _LINE_B

        assert (
            tuple(float(v) for v in xyz_to_rtp(np.array((-0.5, 0.0, 0.0)))) == _LINE_A
        )
        assert tuple(float(v) for v in xyz_to_rtp(np.array((0.5, 0.0, 0.0)))) == _LINE_B


# ---------------------------------------------------------------------------
# Rectangle / Cube / Cylinder etc.: pickable position params
# ---------------------------------------------------------------------------


class TestPickablePositions:
    @pytest.mark.parametrize(
        "cls, names",
        [
            (CubeNode, ("center",)),
            (PlaneNode, ("center",)),
            (RectangleNode, ("pointa", "pointb", "pointc")),
            (LineNode, ("pointa", "pointb")),
            (CircleNode, ("center",)),
            (DiscNode, ("center",)),
            (CylinderNode, ("center",)),
            (ConeNode, ("center",)),
            (ArrowNode, ("start",)),
            (ThomsonSphereNode, ("observer",)),
        ],
    )
    def test_position_params_are_pickable(self, cls, names):
        node = cls()
        for name in names:
            assert node.params[name].pickable, name


# ---------------------------------------------------------------------------
# Position ports: optional ports shadowing every position VECTOR param
# ---------------------------------------------------------------------------


class _ArraySource(PrimitiveNode):
    """A minimal primitive-producing source (a shadowing-test probe,
    mirroring ``test_tracer.py`` / ``test_mesh_filters.py``'s own local
    helper)."""

    __slots__ = ("payload",)

    def __init__(self, payload, title: str | None = None) -> None:
        self.payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self.payload


class TestPositionPorts:
    def test_sphere_center_port_from_one_point_stack(self):
        node = SphereNode()
        node.params.set("radius", 2.0)
        stack = stack_from_xyz([(1.0, 2.0, 3.0)])
        out = node.evaluate({"center": stack})
        centerc = np.array([1.0, 2.0, 3.0])
        dist = np.linalg.norm(_xyz(out) - centerc[:, None], axis=0)
        np.testing.assert_allclose(dist, 2.0, atol=1e-4)
        # the param was left at its default -- only the port drove this
        from _pva.base.nodes.shapes import _ORIGIN

        assert node.params["center"].value == _ORIGIN

    def test_sphere_center_port_from_flat_array(self):
        triple = (3.0, 1.0, 0.5)
        node = SphereNode()
        node.params.set("radius", 2.0)
        out_port = node.evaluate({"center": Array(np.array(triple))})

        typed_node = SphereNode()
        typed_node.params.set("radius", 2.0)
        typed_node.params.set("center", triple)
        out_typed = typed_node.evaluate({})

        np.testing.assert_allclose(_xyz(out_port), _xyz(out_typed), atol=1e-6)

    def test_line_two_endpoint_ports(self):
        # pointa from a port, pointb left at its typed default. A
        # port's payload is Cartesian (stack_from_xyz); the typed
        # comparison must go through the same r/t/p conversion the
        # port's own payload uses.
        pointa_xyz = (1.0, 0.2, 0.3)
        pointa_rtp = tuple(float(v) for v in xyz_to_rtp(np.array(pointa_xyz)))
        node = LineNode()
        out_port = node.evaluate({"pointa": stack_from_xyz([pointa_xyz])})

        typed_node = LineNode()
        typed_node.params.set("pointa", pointa_rtp)
        out_typed = typed_node.evaluate({})

        xyz_port = rtp_to_xyz(
            np.stack((out_port.r.value, out_port.t.value, out_port.p.value))
        )
        xyz_typed = rtp_to_xyz(
            np.stack((out_typed.r.value, out_typed.t.value, out_typed.p.value))
        )
        np.testing.assert_allclose(xyz_port, xyz_typed, atol=1e-6)

    def test_rectangle_three_corner_ports(self):
        pointa_xyz = (1.0, 0.0, 0.0)
        pointb_xyz = (1.0, 1.0, 0.0)
        pointc_xyz = (0.0, 1.0, 0.0)
        node = RectangleNode()
        out_port = node.evaluate(
            {
                "pointa": stack_from_xyz([pointa_xyz]),
                "pointb": stack_from_xyz([pointb_xyz]),
                "pointc": stack_from_xyz([pointc_xyz]),
            }
        )

        typed_node = RectangleNode()
        typed_node.params.set(
            "pointa", tuple(float(v) for v in xyz_to_rtp(np.array(pointa_xyz)))
        )
        typed_node.params.set(
            "pointb", tuple(float(v) for v in xyz_to_rtp(np.array(pointb_xyz)))
        )
        typed_node.params.set(
            "pointc", tuple(float(v) for v in xyz_to_rtp(np.array(pointc_xyz)))
        )
        out_typed = typed_node.evaluate({})

        np.testing.assert_allclose(_xyz(out_port), _xyz(out_typed), atol=1e-6)

    def test_multi_point_payload_uses_first_point(self):
        node = SphereNode()
        node.params.set("radius", 2.0)
        stack = stack_from_xyz([(1.0, 2.0, 3.0), (10.0, 20.0, 30.0)])
        out = node.evaluate({"center": stack})
        centerc = np.array([1.0, 2.0, 3.0])
        dist = np.linalg.norm(_xyz(out) - centerc[:, None], axis=0)
        np.testing.assert_allclose(dist, 2.0, atol=1e-4)

    def test_empty_or_all_nan_payload_fails(self):
        node = SphereNode()
        with pytest.raises(EvaluationError, match="center"):
            node.evaluate({"center": Array(np.full(3, np.nan))})

    def test_unit_bearing_array_rejected(self):
        node = SphereNode()
        with pytest.raises(EvaluationError, match="center"):
            node.evaluate({"center": Array(u.Quantity([1.0, 2.0, 3.0], u.R_sun))})

    def test_port_shadows_param_through_graph(self):
        graph = Graph()
        node = SphereNode()
        source = _ArraySource(Array(np.array([1.0, 2.0, 0.5])))
        graph.add_node(node)
        graph.add_node(source)
        graph.expose_port(node.id, "center")  # catalog-eligible
        graph.connect(source.id, node.id, "center")
        assert node.params["center"].enabled is False
        graph.disconnect(node.id, "center")
        assert node.params["center"].enabled is True


# ---------------------------------------------------------------------------
# Line: a plain point stack, not a Surface (a polyline has no faces)
# ---------------------------------------------------------------------------


class TestLine:
    def test_evaluates_to_a_plain_stack_of_n_points(self):
        node = LineNode()
        node.params.set("resolution", 5)
        out = node.evaluate({})
        assert isinstance(out, StackDataset)
        assert not isinstance(out, SurfaceDataset)
        assert out.r.size == 6  # resolution segments -> resolution + 1 points
        assert np.all(np.isfinite(out.r.value))
        assert np.all(np.isfinite(out.t.value))
        assert np.all(np.isfinite(out.p.value))

    def test_plot_defaults_to_splines(self):
        out = LineNode().evaluate({})
        node = PlotNode()
        node.refresh_domains({"in": out})
        # refresh_domains seeds through set_derived, so the
        # default shows via .effective, not .value.
        assert node.params["form"].effective == "splines"
        assert node.evaluate({"in": out}).call == "add_splines"


# ---------------------------------------------------------------------------
# Circle: a closed outline as a plain point stack
# ---------------------------------------------------------------------------


class TestCircle:
    def test_output_kind_is_dataset_stack(self):
        assert CircleNode().output_kind() == Kind("dataset", "stack")

    def test_closed_ring_of_resolution_plus_one_points(self):
        node = CircleNode()
        node.params.set("resolution", 12)
        out = node.evaluate({})
        assert isinstance(out, StackDataset)
        assert not isinstance(out, SurfaceDataset)
        assert out.r.size == 13
        xyz = _xyz(out)
        np.testing.assert_allclose(xyz[:, 0], xyz[:, -1], atol=1e-9)

    def test_points_on_the_radius_about_an_off_origin_center(self):
        center_rtp = (2.0, np.pi / 2, np.pi / 2)
        center_xyz = rtp_to_xyz(np.array(center_rtp))
        node = CircleNode()
        node.params.set("center", center_rtp)
        node.params.set("radius", 0.75)
        xyz = _xyz(node.evaluate({}))
        dist = np.linalg.norm(xyz - center_xyz[:, None], axis=0)
        np.testing.assert_allclose(dist, 0.75, atol=1e-5)

    def test_points_lie_in_the_plane_perpendicular_to_the_normal(self):
        normal = np.array([1.0, 2.0, 2.0]) / 3.0
        center_rtp = (2.0, np.pi / 2, np.pi / 2)
        center_xyz = rtp_to_xyz(np.array(center_rtp))
        node = CircleNode()
        node.params.set("center", center_rtp)
        node.params.set("normal", tuple(normal))
        xyz = _xyz(node.evaluate({}))
        np.testing.assert_allclose(normal @ (xyz - center_xyz[:, None]), 0.0, atol=1e-5)

    def test_spherical_normal_is_radial_at_the_center(self):
        center_rtp = (2.0, np.pi / 2, np.pi / 2)
        center_xyz = rtp_to_xyz(np.array(center_rtp))
        radial = center_xyz / np.linalg.norm(center_xyz)
        node = CircleNode()
        node.params.set("center", center_rtp)
        node.params.set("direction_frame", "spherical")
        node.params.set("normal_sph", (1.0, 0.0, 0.0))
        xyz = _xyz(node.evaluate({}))
        np.testing.assert_allclose(radial @ (xyz - center_xyz[:, None]), 0.0, atol=1e-5)

    def test_radius_in_km_converts(self):
        km_node = CircleNode()
        km_node.params["radius"].set_unit("km")
        km_node.params.set("radius", u.R_sun.to(u.km))
        rsun_node = CircleNode()
        rsun_node.params.set("radius", 1.0)
        np.testing.assert_allclose(
            _xyz(km_node.evaluate({})), _xyz(rsun_node.evaluate({})), atol=1e-6
        )

    def test_plot_defaults_to_splines(self):
        out = CircleNode().evaluate({})
        node = PlotNode()
        node.refresh_domains({"in": out})
        assert node.params["form"].effective == "splines"
        assert node.evaluate({"in": out}).call == "add_splines"


# ---------------------------------------------------------------------------
# Thomson Sphere
# ---------------------------------------------------------------------------


class TestGridLines:
    def test_registered_under_datasets_shapes(self):
        spec = NODE_REGISTRY.get("Grid Lines")
        assert spec.cls is GridLinesNode
        assert spec.family == "datasets"
        assert spec.menu_path == ("Datasets", "Shapes")

    def test_output_kind_is_dataset_mesh_and_no_ports(self):
        node = GridLinesNode()
        assert node.output_kind() == Kind("dataset", "mesh")
        assert not node.inputs

    def test_default_evaluation(self):
        import pyvista as pv

        from _pva.base.mesh import MeshDataset

        out = GridLinesNode().evaluate({})
        assert isinstance(out, MeshDataset)
        assert isinstance(out.mesh, pv.PolyData)
        assert out.mesh.n_lines == 5 * 7 + 5 * 13 + 7 * 13
        assert out.mesh.user_dict["MESH_FRAME"] == "spherical"
        pts = np.asarray(out.mesh.points)
        assert pts[:, 0].min() >= 1.0 - 1e-9 and pts[:, 0].max() <= 5.0 + 1e-9
        assert pts[:, 1].min() >= -1e-9 and pts[:, 1].max() <= np.pi + 1e-9
        assert pts[:, 2].min() >= -1e-9 and pts[:, 2].max() <= 2 * np.pi + 1e-9

    def test_plot_shows_line_look_rows_not_show_edges(self):
        payload = GridLinesNode().evaluate({})
        plot = PlotNode()
        plot.on_input_kinds("in", (Kind("dataset", "mesh"),))
        plot.refresh_domains({"in": payload})
        rows = plot.visible_params()
        assert "line_width" in rows
        assert "render_lines_as_tubes" in rows
        assert "show_edges" not in rows
        spec = plot.evaluate({"in": payload})
        assert "show_edges" not in spec.passthrough


class TestThomsonSphere:
    def test_radius_and_centre_from_manual_observer(self):
        node = ThomsonSphereNode()
        node.params.set("observer", "215,1.5708,0")
        out = node.evaluate({})
        observer = rtp_to_xyz(np.array([215.0, 1.5708, 0.0]))
        expected_radius = np.linalg.norm(observer) / 2
        expected_centre = observer / 2
        dist = np.linalg.norm(_xyz(out) - expected_centre[:, None], axis=0)
        np.testing.assert_allclose(dist, expected_radius, atol=1e-2)

    def test_bounds_match_build_thompson_sphere_directly(self):
        from pyvisual.core.mesh3d import build_thompson_sphere

        node = ThomsonSphereNode()
        node.params.set("theta_resolution", 60)
        node.params.set("phi_resolution", 120)
        out = node.evaluate({})
        observer = rtp_to_xyz(np.array([215.0, 1.5708, 0.0]))
        # pyvista-convention call: the node's physics theta/phi swap.
        reference = build_thompson_sphere(
            *observer, theta_resolution=120, phi_resolution=60
        )
        xyz = _xyz(out)
        got_bounds = (
            xyz[0].min(),
            xyz[0].max(),
            xyz[1].min(),
            xyz[1].max(),
            xyz[2].min(),
            xyz[2].max(),
        )
        np.testing.assert_allclose(got_bounds, reference.bounds, atol=1e-1)

    def test_resolutions_follow_the_physics_convention(self):
        node = ThomsonSphereNode()
        node.params.set("observer", "215,1.5708,0")
        node.params.set("theta_resolution", 6)
        node.params.set("phi_resolution", 40)
        xyz = _xyz(node.evaluate({}))
        observer = rtp_to_xyz(np.array([215.0, 1.5708, 0.0]))
        rel = xyz - (observer / 2)[:, None]
        rel /= np.linalg.norm(rel, axis=0)
        polar = np.round(np.degrees(np.arccos(np.clip(rel[2], -1, 1))), 3)
        assert len(np.unique(polar)) == 6
        off_pole = np.hypot(rel[0], rel[1]) > 1e-6
        azimuth = np.round(np.degrees(np.arctan2(rel[1][off_pole], rel[0][off_pole])), 3)
        assert len(np.unique(azimuth)) == 40

    def test_observer_port_shadows_the_parameter(self):
        node = ThomsonSphereNode()
        payload = StackDataset(
            u.Quantity([50.0, 60.0], u.R_sun),
            u.Quantity([0.2, 0.3], u.rad),
            u.Quantity([0.4, 0.5], u.rad),
        )
        out = node.evaluate({"observer": payload})
        observer = rtp_to_xyz(np.array([50.0, 0.2, 0.4]))
        expected_radius = np.linalg.norm(observer) / 2
        expected_centre = observer / 2
        dist = np.linalg.norm(_xyz(out) - expected_centre[:, None], axis=0)
        np.testing.assert_allclose(dist, expected_radius, atol=1e-2)

    def test_observer_port_takes_a_surface_too(self):
        node = ThomsonSphereNode()
        faces = np.array([3, 0, 1, 2])
        surface = SurfaceDataset(
            u.Quantity([100.0, 100.0, 100.0], u.R_sun),
            u.Quantity([0.1, 0.2, 0.3], u.rad),
            u.Quantity([0.0, 0.1, 0.2], u.rad),
            {},
            faces=faces,
        )
        out = node.evaluate({"observer": surface})
        observer = rtp_to_xyz(np.array([100.0, 0.1, 0.0]))
        expected_radius = np.linalg.norm(observer) / 2
        expected_centre = observer / 2
        dist = np.linalg.norm(_xyz(out) - expected_centre[:, None], axis=0)
        np.testing.assert_allclose(dist, expected_radius, atol=1e-2)

    def test_bad_observer_kind_raises(self):
        # A dimensionless flat-3 Array is now a valid position payload
        # (widened kinds); a genuinely unsupported payload type (a
        # scalar Number) still raises, naming the port.
        node = ThomsonSphereNode()
        with pytest.raises(EvaluationError, match="observer"):
            node.evaluate({"observer": Number(u.Quantity(5.0))})

    def test_observer_port_accepts_flat_array(self):
        triple = (50.0, 0.2, 0.4)
        node = ThomsonSphereNode()
        out_port = node.evaluate({"observer": Array(np.array(triple))})

        typed_node = ThomsonSphereNode()
        typed_node.params.set("observer", triple)
        out_typed = typed_node.evaluate({})

        np.testing.assert_allclose(_xyz(out_port), _xyz(out_typed), atol=1e-6)


# ---------------------------------------------------------------------------
# Spherical directions: direction_frame toggle + <name>_sph twin
# ---------------------------------------------------------------------------


class TestSphericalDirections:
    @pytest.mark.parametrize("cls, cart_name, sph_name", _FRAME_CASES)
    def test_direction_frame_and_sph_rows_declared(self, cls, cart_name, sph_name):
        node = cls()
        frame = node.params["direction_frame"]
        assert frame.kind is ParamKind.CHOICE
        assert frame.value == "cartesian"
        assert set(frame.choices) == {"cartesian", "spherical"}

        sph = node.params[sph_name]
        assert sph.kind is ParamKind.VECTOR
        assert sph.component_labels == ("r", "θ", "φ")
        assert sph.component_units is None
        assert sph.pickable is False
        # Same row label as its Cartesian twin -- flipping direction_frame
        # reads as one row's component labels changing, not two
        # differently-named rows.
        assert sph.label == node.params[cart_name].label

    @pytest.mark.parametrize("cls, cart_name, sph_name", _FRAME_CASES)
    def test_visible_params_shows_one_direction_row_per_frame(
        self, cls, cart_name, sph_name
    ):
        node = cls()
        visible = node.visible_params()
        assert cart_name in visible
        assert sph_name not in visible

        node.params.set("direction_frame", "spherical")
        visible = node.visible_params()
        assert sph_name in visible
        assert cart_name not in visible

    @pytest.mark.parametrize(
        "cls, sph_name", [(cls, sph) for cls, _cart, sph in _FRAME_CASES]
    )
    def test_direction_sph_default_is_radial(self, cls, sph_name):
        # A fixed spherical constant, not the Cartesian default rotated
        # (no pyvisual import at declare time, module docstring).
        assert cls().params[sph_name].value == (1.0, 0.0, 0.0)

    def test_cone_spherical_radial_direction_points_outward(self):
        # A non-degenerate origin: radial there is +y, not the (1, 0, 0)
        # Cartesian default -- so a passing comparison actually exercises
        # the rotation instead of two coincidentally-equal vectors.
        center_rtp = (2.0, np.pi / 2, np.pi / 2)
        center_xyz = rtp_to_xyz(np.array(center_rtp))
        radial = center_xyz / np.linalg.norm(center_xyz)

        node = ConeNode()
        node.params.set("center", center_rtp)
        node.params.set("direction_frame", "spherical")
        node.params.set("direction_sph", (1.0, 0.0, 0.0))
        out_sph = node.evaluate({})
        xyz_sph = _xyz(out_sph)

        # Project every mesh point onto the radial axis through center:
        # the apex (pyvista.Cone's single tip vertex) sits alone at
        # +height/2 along the cone's axis, the six base-rim vertices
        # together at -height/2 -- so the max is attained by exactly one
        # vertex, and only if the axis is actually radial.
        proj = radial @ (xyz_sph - center_xyz[:, None])
        assert proj.max() == pytest.approx(0.5)
        assert np.sum(np.isclose(proj, proj.max(), atol=1e-9)) == 1

        # Identical to the equivalent Cartesian build, direction set to
        # the same radial unit vector.
        cart_node = ConeNode()
        cart_node.params.set("center", center_rtp)
        cart_node.params.set("direction", tuple(radial))
        out_cart = cart_node.evaluate({})
        np.testing.assert_allclose(xyz_sph, _xyz(out_cart), atol=1e-8)

        # Not identical to a Cartesian (1, 0, 0) build -- at this origin
        # the radial direction is +y, so the two must actually differ.
        wrong_node = ConeNode()
        wrong_node.params.set("center", center_rtp)
        wrong_node.params.set("direction", (1.0, 0.0, 0.0))
        out_wrong = wrong_node.evaluate({})
        assert not np.allclose(xyz_sph, _xyz(out_wrong))

    def test_spherical_direction_uses_position_port_anchor(self):
        # center from a port, not the param -- the rotation must use
        # the port's point, not the (unused, default) center param.
        port_xyz = (0.0, 2.0, 1.0)
        port_rtp = tuple(float(v) for v in xyz_to_rtp(np.array(port_xyz)))

        node_port = ConeNode()
        node_port.params.set("direction_frame", "spherical")
        node_port.params.set("direction_sph", (1.0, 0.0, 0.0))
        out_port = node_port.evaluate({"center": stack_from_xyz([port_xyz])})

        node_typed = ConeNode()
        node_typed.params.set("center", port_rtp)
        node_typed.params.set("direction_frame", "spherical")
        node_typed.params.set("direction_sph", (1.0, 0.0, 0.0))
        out_typed = node_typed.evaluate({})
        np.testing.assert_allclose(_xyz(out_port), _xyz(out_typed), atol=1e-6)

        node_default = ConeNode()
        node_default.params.set("direction_frame", "spherical")
        node_default.params.set("direction_sph", (1.0, 0.0, 0.0))
        out_default = node_default.evaluate({})
        assert not np.allclose(_xyz(out_port), _xyz(out_default))

    def test_spherical_frame_with_blank_sph_row_fails_naming_it(self):
        node = ConeNode()
        node.params.set("direction_frame", "spherical")
        node.params.set("direction_sph", None)
        with pytest.raises(EvaluationError, match="direction_sph"):
            node.evaluate({})


class TestDirectionPorts:
    @pytest.mark.parametrize("cls, cart_name, sph_name", _FRAME_CASES)
    def test_port_in_catalog_shadows_both_twins(self, cls, cart_name, sph_name):
        node = cls()
        port = node.port_catalog()[cart_name]
        assert port.optional
        assert port.drives is None
        assert port.shadows == (cart_name, sph_name)
        assert port.accepted == (Kind("primitive", "array"),)
        assert port.label == node.params[cart_name].label
        assert port.doc
        assert sph_name not in node.port_catalog()

    @pytest.mark.parametrize("cls, cart_name, sph_name, anchor", DIRECTION_FRAME_CASES)
    def test_wired_array_cartesian_frame_drives_geometry(
        self, cls, cart_name, sph_name, anchor
    ):
        triple = (0.0, 1.0, 1.0)
        wired = cls().evaluate({cart_name: Array(np.array(triple))})
        typed = cls()
        typed.params.set(cart_name, triple)
        np.testing.assert_allclose(
            _surface_points(wired), _surface_points(typed.evaluate({})), atol=1e-8
        )
        default = cls().evaluate({})
        assert not np.allclose(_surface_points(wired), _surface_points(default))

    @pytest.mark.parametrize("cls, cart_name, sph_name, anchor", DIRECTION_FRAME_CASES)
    def test_wired_array_spherical_frame_rotated_at_anchor(
        self, cls, cart_name, sph_name, anchor
    ):
        anchor_rtp = (2.0, np.pi / 3, np.pi / 2)
        triple = (0.3, 0.8, -0.2)
        wired = cls()
        wired.params.set(anchor, anchor_rtp)
        wired.params.set("direction_frame", "spherical")
        out_wired = wired.evaluate({cart_name: Array(np.array(triple))})
        typed = cls()
        typed.params.set(anchor, anchor_rtp)
        typed.params.set("direction_frame", "spherical")
        typed.params.set(sph_name, triple)
        np.testing.assert_allclose(
            _surface_points(out_wired), _surface_points(typed.evaluate({})), atol=1e-8
        )

    @pytest.mark.parametrize("cls, cart_name, sph_name, anchor", DIRECTION_FRAME_CASES)
    def test_wrong_size_array_fails_clearly(self, cls, cart_name, sph_name, anchor):
        with pytest.raises(EvaluationError, match=cart_name):
            cls().evaluate({cart_name: Array(np.array([1.0, 2.0]))})

    @pytest.mark.parametrize("cls, cart_name, sph_name, anchor", DIRECTION_FRAME_CASES)
    def test_twins_disabled_while_connected_frame_is_not(
        self, cls, cart_name, sph_name, anchor
    ):
        graph = Graph()
        node = cls()
        source = _ArraySource(Array(np.array([0.0, 0.0, 1.0])))
        graph.add_node(node)
        graph.add_node(source)
        graph.expose_port(node.id, cart_name)
        graph.connect(source.id, node.id, cart_name)
        assert node.params[cart_name].enabled is False
        assert node.params[sph_name].enabled is False
        assert node.params["direction_frame"].enabled is True
        graph.disconnect(node.id, cart_name)
        assert node.params[cart_name].enabled is True
        assert node.params[sph_name].enabled is True


def _surface_points(ds) -> np.ndarray:
    """The (3, N) native point rows of a shape result, in Cartesian."""
    return rtp_to_xyz(
        np.stack(
            [
                np.asarray(ds.r.to_value(u.R_sun)).ravel(),
                np.asarray(ds.t.to_value(u.rad)).ravel(),
                np.asarray(ds.p.to_value(u.rad)).ravel(),
            ]
        )
    )


# ---------------------------------------------------------------------------
# Curtain
# ---------------------------------------------------------------------------


def _path_stack(radii=(2.0, 2.0, 2.0), colats=(1.0, 1.2, 1.4), lons=(0.1, 0.2, 0.3)):
    return StackDataset(
        u.Quantity(radii, u.R_sun),
        u.Quantity(colats, u.rad),
        u.Quantity(lons, u.rad),
        {},
    )


class TestCurtain:
    def test_registered_under_shapes_with_a_required_path_port(self):
        spec = NODE_REGISTRY.get("Curtain")
        assert spec.cls is CurtainNode
        assert spec.family == "datasets"
        assert spec.menu_path == ("Datasets", "Shapes")
        node = CurtainNode()
        assert node.output_kind() == Kind("dataset", "surface")
        port = node.inputs["path"]
        assert not port.optional
        assert port.accepted == _POSITION_KINDS
        assert port.doc

    def test_rows_span_the_inner_radius_to_the_path(self):
        node = CurtainNode()
        out = node.evaluate({"path": _path_stack()})
        assert isinstance(out, SurfaceDataset)
        assert out.r.value.size == 3 * 2
        r = out.r.value
        np.testing.assert_allclose(r[:3], 1.0, atol=1e-6)
        np.testing.assert_allclose(r[3:], 2.0, atol=1e-6)
        assert out.n_faces == 2

    def test_path_order_is_preserved(self):
        node = CurtainNode()
        out = node.evaluate({"path": _path_stack()})
        np.testing.assert_allclose(out.t.value[3:], (1.0, 1.2, 1.4), atol=1e-6)
        np.testing.assert_allclose(out.p.value[3:], (0.1, 0.2, 0.3), atol=1e-6)
        np.testing.assert_allclose(out.t.value[:3], out.t.value[3:], atol=1e-6)

    def test_radial_resolution_adds_rows(self):
        node = CurtainNode()
        node.params.set("radial_res", 3)
        node.params.set("r_min", 0.5)
        out = node.evaluate({"path": _path_stack()})
        assert out.r.value.size == 3 * 4
        np.testing.assert_allclose(
            out.r.value.reshape(4, 3)[:, 0], (0.5, 1.0, 1.5, 2.0), atol=1e-6
        )
        assert out.n_faces == 3 * 2

    def test_a_single_point_is_refused(self):
        node = CurtainNode()
        stack = _path_stack(radii=(2.0,), colats=(1.0,), lons=(0.1,))
        with pytest.raises(EvaluationError, match="at least two points"):
            node.evaluate({"path": stack})

    def test_a_surface_payload_is_accepted(self):
        node = CurtainNode()
        surface = SphereNode().evaluate({})
        out = node.evaluate({"path": surface})
        assert out.r.value.size == surface.r.value.size * 2

    def test_an_array_payload_is_accepted(self):
        node = CurtainNode()
        array = Array(np.array([[2.0, 2.0], [1.0, 1.1], [0.0, 0.1]]))
        out = node.evaluate({"path": array})
        assert out.r.value.size == 4

    def test_a_point_inside_the_inner_radius_is_a_degenerate_column(self):
        node = CurtainNode()
        node.params.set("r_min", 3.0)
        out = node.evaluate({"path": _path_stack()})
        assert out.r.value.size == 6
        assert np.all(np.isfinite(out.r.value))
