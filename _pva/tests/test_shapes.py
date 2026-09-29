"""Tests for base/nodes/shapes.py (Datasets > Shapes)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import NODE_REGISTRY, EvaluationError, Graph
from _pva.base.dataset import StackDataset, SurfaceDataset
from _pva.base.geometry import rtp_to_xyz, stack_from_xyz, xyz_to_rtp
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.base.nodes.leaves import PlotNode
from _pva.base.params import ParamKind
from _pva.base.primitives import Array, Number
from _pva.base.nodes.shapes import (
    ArrowNode,
    ConeNode,
    CubeNode,
    CylinderNode,
    DiscNode,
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
    ("Disc", DiscNode),
    ("Cylinder", CylinderNode),
    ("Cone", ConeNode),
    ("Arrow", ArrowNode),
    ("Thomson Sphere", ThomsonSphereNode),
)

#: Shapes that output ``dataset(surface)`` -- everything but Line,
#: whose pyvista polyline has no faces (`LineNode` docstring); Line
#: gets its own `TestLine` contract instead.
SURFACE_SHAPE_CLASSES = tuple(
    (name, cls) for name, cls in SHAPE_CLASSES if cls is not LineNode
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
        assert {n for n, p in catalog.items() if p.drives is None} == set(names)
        for name in names:
            port = catalog[name]
            assert port.optional
            assert port.shadows == (name,)
            assert port.accepted == _POSITION_KINDS
            assert port.doc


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
# Thomson Sphere
# ---------------------------------------------------------------------------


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
        reference = build_thompson_sphere(
            *observer, theta_resolution=60, phi_resolution=120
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
