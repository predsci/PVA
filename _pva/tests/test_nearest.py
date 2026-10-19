"""Tests for base/nearest.py and base/nodes/functions/nearest.py (Nearest
Index and Nearest Element)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, Graph, GridDataset, NODE_REGISTRY, StackDataset
from _pva.base.dataset import VECTOR_COMPONENTS, FieldLines, SurfaceDataset
from _pva.base.geometry import rtp_to_xyz, spherical_basis_to_xyz
from _pva.base.mesh import from_mesh, to_mesh
from _pva.base.nearest import (
    axis_names,
    nearest_index,
    point_shape,
    take_point,
    take_slice,
)
from _pva.base.nodes.functions.nearest import NearestElementNode
from _pva.base.stacktime import take_entries
from _pva.base.templates import instantiate_template, load_template, stock_groups
from _pva.base.nodes.abc import Kind, Node
from _pva.base.nodes.functions import (
    ExtractNode,
    NearestIndexNode,
    NullPointsNode,
)
from _pva.base.nodes._vectors import _POSITION_KINDS
from _pva.base.nodes.holders import PickPointHolder
from _pva.base.nodes.shapes import PlaneNode
from _pva.tests.helpers import make_stack
from _pva.base.primitives import Array
from _pva.tests.test_nullpoints import _dipole_uniform_grid
from _pva.views import menu_tree

HALF_PI = np.pi / 2

_N = 6


def _bundle(radii=(1.2, 1.5, 1.8)) -> FieldLines:
    """One line per radius: a short arc on the equator at that radius,
    carrying a ``polarity`` value array and a per-line time stamp."""
    m = len(radii)
    r = np.repeat(np.asarray(radii)[:, None], _N, axis=1)
    t = np.full((m, _N), np.pi / 2)
    p = np.tile(np.linspace(0.0, 0.5, _N), (m, 1))
    polarity = np.arange(m, dtype=float)[:, None] * np.ones((1, _N))
    return FieldLines(
        r * u.R_sun,
        t * u.rad,
        p * u.rad,
        {"polarity": polarity * u.one},
        time=u.Quantity(np.arange(float(m)) + 10.0, u.day),
    )


def _pick(r, t=np.pi / 2, p=0.2, extra=()) -> StackDataset:
    """A Pick Point style payload: points plus a ``hit`` value array."""
    rs = [r, *[e[0] for e in extra]]
    ts = [t, *[e[1] for e in extra]]
    ps = [p, *[e[2] for e in extra]]
    return StackDataset(
        u.Quantity(rs, u.R_sun),
        u.Quantity(ts, u.rad),
        u.Quantity(ps, u.rad),
        {"hit": u.Quantity(np.arange(len(rs)), u.one, dtype=int)},
    )


class _StackSource(Node):
    """``[] -> dataset(stack)``: a fixed injected payload."""

    def __init__(self, payload: StackDataset, title: str | None = None) -> None:
        self._payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        return self._payload


def _stack(radii=(1.2, 1.5, 1.8), **kwargs) -> StackDataset:
    n = len(radii)
    return StackDataset(
        np.asarray(radii) * u.R_sun,
        np.full(n, HALF_PI) * u.rad,
        np.full(n, 0.2) * u.rad,
        {"f": np.arange(n, dtype=float) * u.G},
        **kwargs,
    )


def _grid(vector: bool = False) -> GridDataset:
    r = np.array([1.0, 1.5, 2.0])
    t = np.array([0.5, 1.0, 1.5, 2.0])
    p = np.array([0.0, 1.0, 2.0])
    shape = (3, 4, 3)
    if vector:
        values = {
            name: np.full(shape, float(i + 1)) * u.G
            for i, name in enumerate(VECTOR_COMPONENTS)
        }
    else:
        values = {"f": np.arange(36.0).reshape(shape) * u.G}
    return GridDataset(r * u.R_sun, t * u.rad, p * u.rad, values)


def _surface() -> SurfaceDataset:
    return SurfaceDataset(
        np.array([1.0, 1.5, 2.0]) * u.R_sun,
        np.full(3, HALF_PI) * u.rad,
        np.array([0.0, 0.1, 0.2]) * u.rad,
        {"f": np.array([5.0, 6.0, 7.0]) * u.G},
        faces=np.array([3, 0, 1, 2]),
    )


def _rtp(r, t=HALF_PI, p=0.2) -> np.ndarray:
    return np.array([r, t, p], dtype=np.float64)


def _node(cls, position=(1.5, HALF_PI, 0.2)) -> Node:
    node = cls()
    if position is not None:
        node.params.set("position", position)
    return node


class TestNearestIndex:
    def test_stack_gives_point_index(self):
        assert nearest_index(_stack(), _rtp(1.52)) == (1,)

    def test_bundle_gives_line_and_vertex(self):
        bundle = _bundle()
        # Line 1 sits at r = 1.5; vertices run phi = 0 .. 0.5 in 6 steps.
        idx = nearest_index(bundle, _rtp(1.5, p=0.31))
        phis = bundle.p.value[1]
        assert idx == (1, int(np.argmin(np.abs(phis - 0.31))))

    def test_grid_gives_nearest_scale_point(self):
        idx = nearest_index(_grid(), _rtp(1.6, t=1.1, p=1.9))
        assert idx == (1, 1, 2)
        assert point_shape(_grid()) == (3, 4, 3)

    def test_nan_padding_ignored(self):
        bundle = _bundle()
        r = bundle.r.value.copy()
        r[1, :] = np.nan
        padded = FieldLines(r * u.R_sun, bundle.t, bundle.p, bundle.values, time=bundle.time)
        idx = nearest_index(padded, _rtp(1.5, p=0.2))
        assert idx[0] != 1

    def test_all_nan_raises(self):
        nan = np.full(3, np.nan)
        ds = StackDataset(nan * u.R_sun, nan * u.rad, nan * u.rad)
        with pytest.raises(EvaluationError, match="finite point"):
            nearest_index(ds, _rtp(1.0))

    def test_tie_resolves_to_lowest_flat_index(self):
        ds = _stack(radii=(1.5, 1.5, 1.8))
        assert nearest_index(ds, _rtp(1.5)) == (0,)

    def test_units_are_converted(self):
        ds = StackDataset(
            np.array([1.0, 1.5]) * u.R_sun,
            np.array([90.0, 90.0]) * u.deg,
            np.array([0.0, 11.4592]) * u.deg,  # 0.2 rad
        )
        assert nearest_index(ds, _rtp(1.5, p=0.2)) == (1,)


class TestTakePoint:
    def test_scalar_grid(self):
        grid = _grid()
        out = take_point(grid, (1, 2, 0))
        assert type(out) is StackDataset
        assert out.shape == (1,)
        assert out.r.unit == u.R_sun and out.t.unit == u.rad
        np.testing.assert_allclose(out.r.value, [1.5])
        np.testing.assert_allclose(out.t.value, [1.5])
        np.testing.assert_allclose(out.p.value, [0.0])
        assert list(out.values) == ["f"]
        np.testing.assert_allclose(out.values["f"].value, grid.values["f"][1, 2, 0].value)
        assert out.values["f"].unit == u.G
        assert out.time is None

    def test_vector_grid_values_arrive_by_name(self):
        out = take_point(_grid(vector=True), (0, 0, 0))
        assert tuple(out.values) == VECTOR_COMPONENTS
        np.testing.assert_allclose(out.values[VECTOR_COMPONENTS[2]].value, [3.0])

    def test_bundle_keeps_line_time(self):
        bundle = _bundle()
        out = take_point(bundle, (2, 4))
        assert type(out) is StackDataset
        assert out.shape == (1,)
        np.testing.assert_allclose(out.r.value, [bundle.r[2, 4].value])
        np.testing.assert_allclose(out.values["polarity"].value, [2.0])
        np.testing.assert_allclose(out.time.value, [bundle.time[2].value])

    def test_surface_drops_faces(self):
        out = take_point(_surface(), (1,))
        assert type(out) is StackDataset
        np.testing.assert_allclose(out.values["f"].value, [6.0])

    def test_stack_time_stamp_of_the_entry(self):
        ds = _stack(time=u.Quantity([10.0, 11.0, 12.0], u.day))
        out = take_point(ds, (2,))
        np.testing.assert_allclose(out.time.value, [12.0])


class TestAxisNames:
    def test_grid(self):
        assert axis_names(_grid()) == ("r", "theta", "phi")

    def test_bundle(self):
        assert axis_names(_bundle()) == ("line", "vertex")

    @pytest.mark.parametrize("ds", [_stack(), _surface()])
    def test_one_dimensional_has_none(self, ds):
        assert axis_names(ds) == ()


class TestTakeSlice:
    def test_grid_pinned_r_is_the_shell(self):
        grid = _grid()
        out = take_slice(grid, (1, 2, 0), {"r"})
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(out.r.value, [1.5])
        np.testing.assert_allclose(out.values["f"].value, grid.values["f"][1:2].value)

    def test_grid_pinned_theta_phi_is_a_radial_line(self):
        grid = _grid()
        out = take_slice(grid, (1, 2, 1), {"theta", "phi"})
        assert out.shape == (3, 1, 1)
        np.testing.assert_allclose(
            out.values["f"].value[:, 0, 0], grid.values["f"][:, 2, 1].value
        )

    def test_bundle_pinned_line_is_the_nearest_line(self):
        bundle = _bundle()
        idx = nearest_index(bundle, _rtp(1.52))
        out = take_slice(bundle, idx, {"line"})
        expected = take_entries(bundle, slice(idx[0], idx[0] + 1))
        assert type(out) is type(expected)
        for a, b in ((out.r, expected.r), (out.t, expected.t), (out.p, expected.p)):
            np.testing.assert_allclose(a.value, b.value)
        np.testing.assert_allclose(out.time.value, expected.time.value)
        np.testing.assert_allclose(
            out.values["polarity"].value, expected.values["polarity"].value
        )

    def test_bundle_pinned_vertex(self):
        out = take_slice(_bundle(), (1, 3), {"vertex"})
        assert out.r.shape == (3, 1)

    def test_bad_pin_names_the_axes(self):
        with pytest.raises(EvaluationError, match="line"):
            take_slice(_bundle(), (0, 0), {"r"})

    def test_surface_raises(self):
        with pytest.raises(EvaluationError, match="no axis to slice"):
            take_slice(_surface(), (1,), {"line"})


class TestRegistration:
    @pytest.mark.parametrize(
        "name, cls",
        [("Nearest Index", NearestIndexNode), ("Nearest Element", NearestElementNode)],
    )
    def test_registered(self, name, cls):
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Structural")

    @pytest.mark.parametrize(
        "name",
        ["Nearest Point", "Nearest Vertex", "Nearest Grid Point", "Nearest Line"],
    )
    def test_removed_types_absent(self, name):
        with pytest.raises(Exception):
            NODE_REGISTRY.get(name)

    def test_structural_menu_order(self):
        tree = menu_tree(NODE_REGISTRY)
        structural = tree["submenus"]["Functions"]["submenus"]["Structural"]["actions"]
        wanted = {
            "Nearest Index",
            "Nearest Element",
            "Slice",
            "VSlice",
            "Stack Slice",
        }
        assert [n for n in structural if n in wanted] == [
            "Nearest Index",
            "Nearest Element",
            "Slice",
            "VSlice",
            "Stack Slice",
        ]

    @pytest.mark.parametrize("cls", [NearestIndexNode, NearestElementNode])
    def test_ports_documented_and_position_in_catalog(self, cls):
        node = cls()
        assert node.inputs["x"].doc
        port = node.port_catalog()["position"]
        assert port.doc and port.optional
        assert port.accepted == _POSITION_KINDS
        assert port.shadows == ("position",)

    def test_output_kinds(self):
        assert NearestIndexNode().output_kind() == Kind("primitive", "array")
        element = NearestElementNode()
        assert element.output_kind() == Kind("dataset")
        assert element.output_kinds() == (
            Kind("dataset", "stack"),
            Kind("dataset", "grid"),
        )


class TestNearestIndexNode:
    @pytest.mark.parametrize(
        "ds, k",
        [(_stack(), 1), (_surface(), 1), (_bundle(), 2), (_grid(), 3)],
    )
    def test_integer_array_per_kind(self, ds, k):
        out = _node(NearestIndexNode).evaluate({"x": ds})
        assert isinstance(out, Array)
        assert out.quantity.shape == (k,)
        assert np.issubdtype(out.quantity.dtype, np.integer)
        assert out.quantity.unit == u.dimensionless_unscaled

    def test_values(self):
        out = _node(NearestIndexNode, (1.52, HALF_PI, 0.2)).evaluate({"x": _stack()})
        np.testing.assert_array_equal(out.quantity.value, [1])


class _MeshSource(Node):
    def __init__(self, mesh) -> None:
        self._mesh = mesh
        super().__init__(None)

    def output_kind(self):
        return Kind("dataset", "mesh")

    def evaluate(self, inputs):
        return self._mesh


class TestNearestElementPoint:
    def test_stack(self):
        out = _node(NearestElementNode, (1.52, HALF_PI, 0.2)).evaluate({"x": _stack()})
        assert out.shape == (1,)
        np.testing.assert_allclose(out.values["f"].value, [1.0])

    def test_surface_drops_faces(self):
        out = _node(NearestElementNode, (1.95, HALF_PI, 0.2)).evaluate({"x": _surface()})
        assert type(out) is StackDataset
        np.testing.assert_allclose(out.values["f"].value, [7.0])

    def test_bundle_vertex_with_line_time(self):
        out = _node(NearestElementNode, (1.8, HALF_PI, 0.5)).evaluate({"x": _bundle()})
        assert out.shape == (1,)
        np.testing.assert_allclose(out.r.value, [1.8])
        np.testing.assert_allclose(out.p.value, [0.5])
        np.testing.assert_allclose(out.values["polarity"].value, [2.0])
        np.testing.assert_allclose(out.time.value, [12.0])

    def test_scalar_grid(self):
        out = _node(NearestElementNode, (1.6, 1.1, 1.9)).evaluate({"x": _grid()})
        np.testing.assert_allclose(out.values["f"].value, [_grid().values["f"][1, 1, 2].value])

    def test_vector_grid(self):
        out = _node(NearestElementNode, (1.6, 1.1, 1.9)).evaluate({"x": _grid(True)})
        assert tuple(out.values) == VECTOR_COMPONENTS
        np.testing.assert_allclose(out.values[VECTOR_COMPONENTS[1]].value, [2.0])

    def test_mesh_point_cloud_through_a_graph(self):
        mesh = to_mesh(_stack(radii=(1.2, 1.5, 1.8, 2.1)))
        graph = Graph()
        source = _MeshSource(mesh)
        node = _node(NearestElementNode, (2.05, HALF_PI, 0.2))
        graph.add_node(source)
        graph.add_node(node)
        graph.connect(source.id, node.id, "x")
        result = graph.evaluate([node.id])
        assert not result.failed
        np.testing.assert_allclose(result.root_payloads[node.id].values["f"].value, [3.0])


def _slice_node(position=(1.5, HALF_PI, 0.2), pin=None) -> NearestElementNode:
    node = _node(NearestElementNode, position)
    node.params.set("output", "slice")
    if pin is not None:
        node.params.set("pin", pin)
    return node


class TestNearestElementSlice:
    def test_bundle_blank_pin_gives_the_field_line(self):
        bundle = _bundle()
        out = _slice_node((1.52, HALF_PI, 0.2)).evaluate({"x": bundle})
        assert isinstance(out, FieldLines)
        assert out.r.shape == (1, _N)
        np.testing.assert_allclose(out.r.value, bundle.r[1:2].value)
        np.testing.assert_allclose(out.time.value, [11.0])

    def test_bundle_blank_pin_after_refresh_uses_derived_default(self):
        node = _slice_node((1.52, HALF_PI, 0.2))
        node.refresh_domains({"x": _bundle()})
        out = node.evaluate({"x": _bundle()})
        assert out.r.shape == (1, _N)

    def test_bundle_pinned_vertex(self):
        out = _slice_node((1.5, HALF_PI, 0.2), {"vertex"}).evaluate({"x": _bundle()})
        assert out.r.shape == (3, 1)

    def test_grid_pinned_r_is_the_shell(self):
        out = _slice_node((1.6, 1.1, 1.9), {"r"}).evaluate({"x": _grid()})
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(out.r.value, [1.5])

    def test_grid_blank_pin_is_r(self):
        out = _slice_node((1.6, 1.1, 1.9)).evaluate({"x": _grid()})
        assert out.shape == (1, 4, 3)

    def test_grid_pinned_theta_phi_is_a_radial_line(self):
        out = _slice_node((1.6, 1.1, 1.9), {"theta", "phi"}).evaluate({"x": _grid()})
        assert out.shape == (3, 1, 1)

    @pytest.mark.parametrize("ds", [_stack(), _surface()])
    def test_one_dimensional_points_to_point_mode(self, ds):
        with pytest.raises(EvaluationError, match="output = point"):
            _slice_node().evaluate({"x": ds})

    def test_pin_not_an_axis_of_the_dataset_raises(self):
        with pytest.raises(EvaluationError, match="axes"):
            _slice_node(pin={"r"}).evaluate({"x": _bundle()})


class TestNearestElementParams:
    def test_pin_hidden_in_point_mode(self):
        node = NearestElementNode()
        assert "pin" not in node.visible_params()
        node.params.set("output", "slice")
        assert "pin" in node.visible_params()
        assert "position" in node.visible_params()

    def test_refresh_narrows_choices_and_drops_stale_selection(self):
        node = NearestElementNode()
        node.params.set("output", "slice")
        node.params.set("pin", {"r", "phi"})
        node.refresh_domains({"x": _bundle()})
        pin = node.params["pin"]
        assert list(pin.choices) == ["line", "vertex"]
        assert pin.derived == {"line"}
        assert pin.value is None
        node.refresh_domains({"x": _grid()})
        assert list(pin.choices) == ["r", "theta", "phi"]
        assert pin.derived == {"r"}

    def test_refresh_keeps_a_valid_selection(self):
        node = NearestElementNode()
        node.params.set("pin", {"theta"})
        node.refresh_domains({"x": _grid()})
        assert node.params["pin"].value == {"theta"}


class TestPositionSource:
    def test_port_payload_first_point(self):
        node = _node(NearestElementNode, (1.2, HALF_PI, 0.2))
        payload = _pick(1.8, extra=[(1.2, HALF_PI, 0.2)])
        out = node.evaluate({"x": _stack(), "position": payload})
        np.testing.assert_allclose(out.r.value, [1.8])

    def test_slice_port_overrides_param(self):
        bundle = _bundle()
        out = _slice_node((1.2, HALF_PI, 0.2)).evaluate(
            {"x": bundle, "position": _pick(1.8)}
        )
        np.testing.assert_allclose(out.r.value, bundle.r[2:3].value)

    def test_pick_point_holder_through_graph(self):
        graph = Graph()
        source = _StackSource(_stack())
        holder = PickPointHolder()
        holder.restore_state(_pick(1.8))
        node = NearestElementNode()
        for n in (source, holder, node):
            graph.add_node(n)
        graph.connect(source.id, node.id, "x")
        graph.expose_port(node.id, "position")
        graph.connect(holder.id, node.id, "position")
        result = graph.evaluate([node.id])
        assert not result.failed
        np.testing.assert_allclose(result.root_payloads[node.id].r.value, [1.8])

    def test_blank_position_raises(self):
        with pytest.raises(EvaluationError, match="position is blank"):
            _node(NearestElementNode, None).evaluate({"x": _stack()})

    def test_one_dimensional_stack_in_slice_mode_with_blank_position(self):
        with pytest.raises(EvaluationError):
            _slice_node(None).evaluate({"x": make_stack((5,))})


class _GridSource(Node):
    def __init__(self, payload: GridDataset) -> None:
        self._payload = payload
        super().__init__(None)

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    def evaluate(self, inputs):
        return self._payload


class TestNullPipeline:
    def test_null_to_plane_direction(self):
        r, t, p, br, bt, bp = _dipole_uniform_grid()
        field = GridDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            {
                VECTOR_COMPONENTS[0]: u.Quantity(br, u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(bt, u.G),
                VECTOR_COMPONENTS[2]: u.Quantity(bp, u.G),
            },
        )
        nulls = from_mesh(NullPointsNode().evaluate({"v": field}))
        assert nulls.shape[0] == 2
        pick = (
            float(nulls.r.to_value(u.R_sun)[1]) + 0.01,
            float(nulls.t.to_value(u.rad)[1]),
            float(nulls.p.to_value(u.rad)[1]),
        )

        graph = Graph()
        source = _GridSource(field)
        null_node = NullPointsNode()
        nearest = _node(NearestElementNode, pick)
        extract = ExtractNode()
        plane = PlaneNode()
        for n in (source, null_node, nearest, extract, plane):
            graph.add_node(n)
        graph.connect(source.id, null_node.id, "v")
        graph.connect(null_node.id, nearest.id, "x")
        graph.connect(nearest.id, extract.id, "x")
        extract.refresh_domains({"x": from_mesh(NullPointsNode().evaluate({"v": field}))})
        assert "fan_normal" in extract.params["component"].choices
        extract.params.set("component", "fan_normal")
        plane.params.set("direction_frame", "spherical")
        graph.expose_port(plane.id, "center")
        graph.connect(nearest.id, plane.id, "center")
        graph.expose_port(plane.id, "direction")
        graph.connect(extract.id, plane.id, "direction")

        result = graph.evaluate([nearest.id, extract.id, plane.id])
        assert not result.failed, result.failed
        point = result.root_payloads[nearest.id]
        fan = result.root_payloads[extract.id]
        assert fan.quantity.shape == (3, 1)
        assert fan.quantity.unit == u.dimensionless_unscaled
        for i, comp in enumerate(("fan_normal_r", "fan_normal_t", "fan_normal_p")):
            np.testing.assert_allclose(
                fan.quantity.value[i, 0], point.values[comp].value[0]
            )

        theta = float(point.t.to_value(u.rad)[0])
        phi = float(point.p.to_value(u.rad)[0])
        expected = spherical_basis_to_xyz(tuple(fan.quantity.value[:, 0]), theta, phi)
        expected = expected / np.linalg.norm(expected)
        center = rtp_to_xyz(
            np.array([point.r.to_value(u.R_sun)[0], theta, phi])
        )
        surface = result.root_payloads[plane.id]
        pts = rtp_to_xyz(
            np.stack(
                [
                    surface.r.to_value(u.R_sun),
                    surface.t.to_value(u.rad),
                    surface.p.to_value(u.rad),
                ]
            )
        )
        offsets = expected @ (pts - center[:, None])
        np.testing.assert_allclose(offsets, 0.0, atol=1e-6)
        np.testing.assert_allclose(pts.mean(axis=1), center, atol=1e-6)


class _GenericSource(Node):
    """A source whose output kind is the generic ``dataset``, like a
    Function node's data-dependent output."""

    def __init__(self, payload) -> None:
        super().__init__()
        self._payload = payload

    def declare_ports(self):
        return ()

    def output_kind(self):
        return Kind("dataset")

    def evaluate(self, inputs):
        return self._payload


class TestGenericDatasetSources:
    """Every ``x`` port accepts the generic ``dataset`` kind so a
    Function node's output wires in; the dataset form is checked at
    evaluate instead."""

    @pytest.mark.parametrize(
        ("payload", "mode"),
        [
            (_stack(), "point"),
            (_bundle(), "point"),
            (_bundle(), "slice"),
            (_grid(), "point"),
            (_grid(), "slice"),
        ],
    )
    def test_generic_source_wires_and_evaluates(self, payload, mode):
        graph = Graph()
        source = _GenericSource(payload)
        node = _node(NearestElementNode, (1.5, HALF_PI, 0.2))
        node.params.set("output", mode)
        graph.add_node(source)
        graph.add_node(node)
        graph.connect(source.id, node.id, "x")
        result = graph.evaluate([node.id])
        assert not result.failed, result

    def test_wrong_form_is_reported_at_evaluate(self):
        graph = Graph()
        source = _GenericSource(_stack())
        node = _slice_node()
        graph.add_node(source)
        graph.add_node(node)
        graph.connect(source.id, node.id, "x")
        result = graph.evaluate([node.id])
        assert result.failed
        assert "output = point" in str(result)


class TestPickLineGroup:
    def test_group_slices_the_picked_line(self):
        tmpl = load_template(stock_groups().flat()["Interactivity / Pick Line"])
        nodes, _edges, _groups = instantiate_template(tmpl)
        (node,) = [n for n in nodes if isinstance(n, NearestElementNode)]
        assert node.params["output"].value == "slice"
        assert node.params["pin"].value == {"line"}
        bundle = _bundle()
        out = node.evaluate({"x": bundle, "position": _pick(1.8)})
        assert isinstance(out, FieldLines)
        assert out.r.shape == (1, _N)
        np.testing.assert_allclose(out.r.value, bundle.r[2:3].value)
