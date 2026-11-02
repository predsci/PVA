"""Tests for base/nodes/functions/mesh_filters.py: registration,
per-node evaluation, the ``space`` round trip, and the implicit
mesh-demotion seam through the graph.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import (
    FieldLines,
    GridDataset,
    Graph,
    StackDataset,
    SurfaceDataset,
)
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base.errors import EvaluationError
from _pva.base.geometry import rtp_to_xyz
from _pva.base.mesh import MeshDataset, to_cartesian, to_mesh, to_spherical
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.base.nodes.functions.mesh_filters import (
    ClipPlaneNode,
    ClipScalarNode,
    ClosestPointNode,
    CollisionNode,
    ContourNode,
    DecimateNode,
    EnclosedPointsNode,
    FromMeshNode,
    GlyphNode,
    ImplicitDistanceNode,
    IntersectNode,
    LineIntersectionNode,
    MirrorNode,
    RayTraceNode,
    RotateNode,
    SampleNode,
    SlicePlaneNode,
    SmoothSurfaceNode,
    StreamlinesNode,
    ToMeshNode,
    WarpByScalarNode,
    WarpByVectorNode,
    _closed_surface,
    _polyline_segments,
    _segment_hits,
    _surface_locator,
)
from _pva.base.primitives import Array, Number
from _pva.base import NODE_REGISTRY
from _pva.views import menu_tree

_MESH_GROUP = {
    "To Mesh": "Convert",
    "From Mesh": "Convert",
    "Clip Plane": "Geometry",
    "Clip Box": "Geometry",
    "Slice Plane": "Geometry",
    "Slice Orthogonal": "Geometry",
    "Extract Surface": "Geometry",
    "Triangulate": "Geometry",
    "Decimate": "Geometry",
    "Smooth Surface": "Geometry",
    "Clean": "Geometry",
    "Connectivity": "Geometry",
    "Intersect": "Geometry",
    "Rotate": "Geometry",
    "Mirror": "Geometry",
    "Threshold": "Scalars",
    "Clip Scalar": "Scalars",
    "Contour": "Scalars",
    "Elevation": "Scalars",
    "Warp By Scalar": "Scalars",
    "Sample": "Scalars",
    "Glyph": "Vectors",
    "Streamlines": "Vectors",
    "Compute Normals": "Vectors",
    "Warp By Vector": "Vectors",
    "Line Intersection": "Queries",
    "Ray Trace": "Queries",
    "Enclosed Points": "Queries",
    "Implicit Distance": "Queries",
    "Closest Point": "Queries",
    "Collision": "Queries",
}

#: The pyvista type each node's evaluate produces on a scalar rtp grid
#: input (with sensible parameters set), probed against pyvista 0.48.4.
_EXPECTED_MESH_TYPE = {
    "To Mesh": "RectilinearGrid",
    "Clip Plane": "UnstructuredGrid",
    "Clip Box": "UnstructuredGrid",
    "Slice Plane": "PolyData",
    "Slice Orthogonal": "UnstructuredGrid",
    "Extract Surface": "PolyData",
    "Triangulate": "PolyData",
    "Decimate": "PolyData",
    "Smooth Surface": "PolyData",
    "Clean": "PolyData",
    "Connectivity": "PolyData",
    "Threshold": "UnstructuredGrid",
    "Clip Scalar": "UnstructuredGrid",
    "Contour": "PolyData",
    "Elevation": "RectilinearGrid",
    "Warp By Scalar": "StructuredGrid",
    "Sample": "RectilinearGrid",
    "Rotate": "StructuredGrid",
    "Mirror": "StructuredGrid",
}


def scalar_grid(nr=5, nt=6, nphi=7, name="br"):
    r = np.linspace(1.0, 2.0, nr) * u.R_sun
    t = np.linspace(0.3, 2.8, nt) * u.rad
    p = np.linspace(0.0, 5.5, nphi) * u.rad
    values = {
        name: (np.arange(nr * nt * nphi, dtype=float).reshape(nr, nt, nphi) - 100) * u.G
    }
    return GridDataset(r, t, p, values)


def vector_grid(nr=3, nt=4, nphi=5):
    r = np.linspace(1.0, 2.0, nr) * u.R_sun
    t = np.linspace(0.3, 2.5, nt) * u.rad
    p = np.linspace(0.0, 5.0, nphi) * u.rad
    shape = (nr, nt, nphi)
    # 'vector' is a strict canonical-key check -- promoting to one
    # combined 3-component mesh array (the Glyph/Streamlines orient
    # source) requires these three literal names, not vr/vt/vp.
    values = {
        VECTOR_COMPONENTS[0]: np.full(shape, 1.0) * u.km / u.s,
        VECTOR_COMPONENTS[1]: np.full(shape, 0.5) * u.km / u.s,
        VECTOR_COMPONENTS[2]: np.full(shape, 0.2) * u.km / u.s,
    }
    return GridDataset(r, t, p, values)


def box_grid(r_lo, r_hi, nr=3, nt=4, nphi=5, name="br", unit=u.G):
    """A grid whose promoted mesh is an axis-aligned box in (r, t, p)
    coordinate space -- two of these with overlapping ``r`` ranges
    have surfaces that actually intersect (Intersect's test fixture)."""
    r = np.linspace(r_lo, r_hi, nr) * u.R_sun
    t = np.linspace(0.3, 2.5, nt) * u.rad
    p = np.linspace(0.0, 5.0, nphi) * u.rad
    values = {name: np.ones((nr, nt, nphi)) * unit}
    return GridDataset(r, t, p, values)


class _ArraySource(PrimitiveNode):
    """A minimal Array-producing source (a shadowing-test probe,
    mirroring ``test_tracer.py``'s own local helper)."""

    __slots__ = ("payload",)

    def __init__(self, payload, title: str | None = None) -> None:
        self.payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self.payload


def _run(node, inputs):
    node.refresh_domains(dict(inputs))
    return node.evaluate(inputs)


# ---------------------------------------------------------------------------
# Registration / menu shape
# ---------------------------------------------------------------------------


class TestRegistration:
    @pytest.mark.parametrize("type_name,group", sorted(_MESH_GROUP.items()))
    def test_registered_under_functions_mesh_filters(self, type_name, group):
        spec = NODE_REGISTRY.get(type_name)
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Mesh Filters", group)

    def test_menu_groups_have_at_least_two_entries(self):
        tree = menu_tree(NODE_REGISTRY)
        mesh_menu = tree["submenus"]["Functions"]["submenus"]["Mesh Filters"]
        groups = mesh_menu["submenus"]
        assert set(groups) == {
            "Convert",
            "Geometry",
            "Scalars",
            "Vectors",
            "Queries",
        }
        for name, subtree in groups.items():
            assert len(subtree["actions"]) >= 2, name

    def test_every_node_zero_arg_constructible(self):
        for type_name in _MESH_GROUP:
            NODE_REGISTRY.get(type_name).cls()


# ---------------------------------------------------------------------------
# Per-node evaluation
# ---------------------------------------------------------------------------


class TestEvaluate:
    @pytest.mark.parametrize("type_name", sorted(_EXPECTED_MESH_TYPE))
    def test_evaluates_to_expected_mesh_type(self, type_name):
        cls = NODE_REGISTRY.get(type_name).cls
        node = cls()
        grid = scalar_grid()
        inputs = {"x": grid}
        if type_name == "Sample":
            inputs = {"x": grid, "field": grid}
        if type_name == "Elevation":
            # No derived default for low_point/high_point -- set
            # them explicitly.
            node.params.set("low_point", (1.0, 0.3, 0.0))
            node.params.set("high_point", (2.0, 2.8, 5.5))
        out = _run(node, inputs)
        assert isinstance(out, MeshDataset)
        assert type(out.mesh).__name__ == _EXPECTED_MESH_TYPE[type_name]

    @pytest.mark.parametrize(
        "type_name",
        [
            "Warp By Scalar",
            "Glyph",
            "Streamlines",
            "Compute Normals",
            "Warp By Vector",
            "Rotate",
            "Mirror",
        ],
    )
    def test_vector_consuming_filters_default_cartesian(self, type_name):
        cls = NODE_REGISTRY.get(type_name).cls
        node = cls()
        assert node.params["space"].value == "cartesian"
        out = _run(node, {"x": vector_grid()})
        assert isinstance(out, MeshDataset)
        assert out.mesh.user_dict["MESH_FRAME"] == "spherical"

    def test_to_mesh_from_mesh_are_identities(self):
        grid = scalar_grid()
        promoted = _run(ToMeshNode(), {"x": grid})
        assert isinstance(promoted, MeshDataset)
        demoted = _run(FromMeshNode(), {"x": promoted})
        assert isinstance(demoted, GridDataset)
        assert demoted.variant == "scalar"
        np.testing.assert_allclose(demoted.values["br"].value, grid.values["br"].value)

    def test_from_mesh_output_kinds(self):
        node = FromMeshNode()
        assert node.output_kind() == Kind("dataset")
        assert set(node.output_kinds()) == {
            Kind("dataset", "grid"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        }


class TestSample:
    def test_carries_field_arrays_and_units_onto_target(self):
        target = scalar_grid(name="target_val")
        field = scalar_grid(name="field_val")
        node = SampleNode()
        out = _run(node, {"x": target, "field": field})
        assert isinstance(out, MeshDataset)
        assert "field_val" in out.mesh.point_data
        assert out.units.get("field_val") == u.G


class TestClipScalarNonFinite:
    """NaN / inf scalars (log10 of a signed field, e.g.) never reach
    VTK's clipper: they are cut away as the discarded side, so the
    output has finite, in-bounds points."""

    @staticmethod
    def _grid_with_nan_block():
        nr, nt, nphi = 6, 12, 8
        r = np.linspace(1.0, 2.0, nr) * u.R_sun
        t = np.linspace(0.1, 3.0, nt) * u.rad
        p = np.linspace(0.0, 6.0, nphi) * u.rad
        vals = np.random.default_rng(1).random((nr, nt, nphi))
        vals[:, t.value > 1.5, :] = np.nan
        return GridDataset(r, t, p, {"s": vals * u.dimensionless_unscaled})

    @pytest.mark.parametrize("invert", [True, False])
    def test_nan_region_is_cut_away_with_finite_output(self, invert):
        grid = self._grid_with_nan_block()
        node = ClipScalarNode()
        node.refresh_domains({"x": grid})
        node.params.set("value", 0.5)
        node.params.set("invert", invert)
        out = node.evaluate({"x": grid})
        pts = np.asarray(out.mesh.points)
        assert out.mesh.n_cells > 0
        assert np.isfinite(pts).all()
        # Every surviving point sits at or below the NaN boundary
        # (theta 1.5 rad), never inside the NaN block.
        assert pts[:, 1].max() <= 1.5 + 1e-9
        assert np.isfinite(np.asarray(out.mesh.point_data["s"])).all()
        # The input payload is untouched.
        assert np.isnan(grid.values["s"].value).any()

    def test_finite_scalars_are_passed_through_unchanged(self):
        grid = scalar_grid()
        ds = to_mesh(grid)
        from _pva.base.nodes.functions.mesh_filters import _with_finite_scalars

        assert _with_finite_scalars(ds, "br", value=0.0, keep_below=True) is ds
        assert _with_finite_scalars(ds, "missing", value=0.0, keep_below=True) is ds

    def test_inf_counts_as_discarded_side_too(self):
        from _pva.base.nodes.functions.mesh_filters import _with_finite_scalars

        grid = scalar_grid()
        vals = grid.values["br"].value.astype(float)
        vals[0, 0, 0] = np.inf
        vals[1, 0, 0] = -np.inf
        ds = to_mesh(GridDataset(grid.r, grid.t, grid.p, {"br": vals * u.G}))
        below = np.asarray(
            _with_finite_scalars(ds, "br", value=0.0, keep_below=True).mesh.point_data["br"]
        )
        above = np.asarray(
            _with_finite_scalars(ds, "br", value=0.0, keep_below=False).mesh.point_data["br"]
        )
        finite = vals[np.isfinite(vals)]
        assert np.isfinite(below).all() and np.isfinite(above).all()
        assert below.max() > finite.max() and above.min() < finite.min()


class TestStreamlines:
    @staticmethod
    def _node(**params):
        node = StreamlinesNode()
        node.params.set("integration_direction", "forward")
        for name, value in params.items():
            node.params.set(name, value)
        return node

    @staticmethod
    def _record_seeds(monkeypatch):
        """Capture the point count of every seed mesh handed to pyvista."""
        import pyvista as pv

        counts = []
        original = pv.DataSet.streamlines_from_source

        def spy(self, source, *args, **kwargs):
            counts.append(source.n_points)
            return original(self, source, *args, **kwargs)

        monkeypatch.setattr(pv.DataSet, "streamlines_from_source", spy)
        return counts

    @staticmethod
    def _grid():
        return vector_grid(nr=10, nt=20, nphi=30)

    @staticmethod
    def _assert_contains(out, seed):
        pts = np.asarray(out.mesh.points)
        assert np.min(np.linalg.norm(pts - np.asarray(seed), axis=1)) < 1e-6

    @staticmethod
    def _seeds(*columns):
        return Array(np.array(columns, dtype=float).T)

    def test_without_lps_uses_lattice_seeds(self, monkeypatch):
        counts = self._record_seeds(monkeypatch)
        node = self._node(n=12, r=1.5)
        out = _run(node, {"x": self._grid()})
        assert isinstance(out, MeshDataset)
        assert type(out.mesh).__name__ == "PolyData"
        assert out.mesh.n_points > 0
        assert counts and 0 < counts[0] <= 12
        assert 0 < out.mesh.n_cells <= 12

    def test_lps_array_seeds_are_used(self, monkeypatch):
        counts = self._record_seeds(monkeypatch)
        node = self._node()
        seeds = self._seeds((1.5, 1.0, 1.0), (1.4, 1.5, 2.0), (1.6, 2.0, 3.0))
        out = _run(node, {"x": self._grid(), "lps": seeds})
        assert counts == [3]
        assert type(out.mesh).__name__ == "PolyData"
        assert out.mesh.n_cells > 0
        for seed in ((1.5, 1.0, 1.0), (1.4, 1.5, 2.0), (1.6, 2.0, 3.0)):
            self._assert_contains(out, seed)

    def test_lps_single_point(self, monkeypatch):
        counts = self._record_seeds(monkeypatch)
        node = self._node()
        out = _run(node, {"x": self._grid(), "lps": Array(np.array([1.5, 1.0, 1.0]))})
        assert type(out.mesh).__name__ == "PolyData"
        assert counts == [1]

    def test_lps_unit_bearing_array_names_port(self):
        node = self._node()
        bad = Array(np.array([[1.5], [1.0], [1.0]]) * u.km)
        with pytest.raises(EvaluationError, match="lps"):
            _run(node, {"x": self._grid(), "lps": bad})

    def test_forward_gives_one_cell_per_seed_in_seed_order(self):
        from _pva.base.mesh import from_mesh

        node = self._node()
        seeds = self._seeds((1.5, 1.0, 1.0), (1.4, 1.5, 2.0), (1.6, 2.0, 3.0))
        out = _run(node, {"x": self._grid(), "lps": seeds})
        assert out.mesh.n_lines == 3
        np.testing.assert_array_equal(out.mesh.cell_data["SeedIds"], [0, 1, 2])
        lines = from_mesh(out)
        assert isinstance(lines, FieldLines)
        assert lines.n_lines == 3
        pts = np.asarray(out.mesh.points)
        conn = np.asarray(out.mesh.lines)
        idx = 0
        for seed in ((1.5, 1.0, 1.0), (1.4, 1.5, 2.0), (1.6, 2.0, 3.0)):
            n = int(conn[idx])
            first = pts[conn[idx + 1]]
            np.testing.assert_allclose(first, seed, atol=1e-6)
            idx += n + 1

    def test_both_joins_the_halves_into_one_line_per_seed(self):
        node = self._node(integration_direction="both")
        seed_pts = ((1.5, 1.0, 1.0), (1.4, 1.5, 2.0), (1.6, 2.0, 3.0))
        out = _run(node, {"x": self._grid(), "lps": self._seeds(*seed_pts)})
        mesh = out.mesh
        assert mesh.n_lines == 3
        np.testing.assert_array_equal(mesh.cell_data["SeedIds"], [0, 1, 2])
        conn = np.asarray(mesh.lines)
        cells, idx = [], 0
        while idx < conn.size:
            n = int(conn[idx])
            cells.append(conn[idx + 1 : idx + 1 + n])
            idx += n + 1
        pts = np.asarray(mesh.points)
        itime = np.asarray(mesh.point_data["IntegrationTime"])
        for seed, ix in zip(seed_pts, cells):
            dist = np.linalg.norm(pts[ix] - np.asarray(seed), axis=1)
            at_seed = np.flatnonzero(dist < 1e-6)
            assert at_seed.size == 1
            k = int(at_seed[0])
            assert 0 < k < ix.size - 1  # backward end ... seed ... forward end
            t = itime[ix]
            assert np.all(np.diff(t) >= -1e-12)
            assert t[0] < 0 < t[-1]
            assert abs(t[k]) < 1e-12

    def test_seed_outside_the_mesh_is_a_nan_cell_at_its_index(self):
        node = self._node(integration_direction="both")
        seeds = self._seeds((1.5, 1.0, 1.0), (50.0, 1.0, 1.0), (1.6, 2.0, 3.0))
        out = _run(node, {"x": self._grid(), "lps": seeds})
        mesh = out.mesh
        assert mesh.n_lines == 3
        np.testing.assert_array_equal(mesh.cell_data["SeedIds"], [0, 1, 2])
        conn = np.asarray(mesh.lines)
        cells, idx = [], 0
        while idx < conn.size:
            n = int(conn[idx])
            cells.append(conn[idx + 1 : idx + 1 + n])
            idx += n + 1
        assert cells[1].size == 1
        assert np.isnan(np.asarray(mesh.points)[cells[1]]).all()
        assert cells[0].size > 1 and cells[2].size > 1
        assert np.isfinite(np.asarray(mesh.points)[cells[0]]).all()

    def test_lps_nan_columns_dropped(self, monkeypatch):
        counts = self._record_seeds(monkeypatch)
        node = self._node()
        clean = self._seeds((1.5, 1.0, 1.0), (1.4, 1.5, 2.0), (1.6, 2.0, 3.0))
        dirty = Array(
            np.array(
                [[1.5, np.nan, 1.4, 1.6], [1.0, np.nan, 1.5, 2.0], [1.0, np.nan, 2.0, 3.0]]
            )
        )
        base = _run(node, {"x": self._grid(), "lps": clean})
        out = _run(node, {"x": self._grid(), "lps": dirty})
        assert counts == [3, 3]
        assert out.mesh.n_points == base.mesh.n_points
        assert np.isfinite(np.asarray(out.mesh.points)).all()

    def test_lps_stack_grid_and_mesh_payloads(self):
        node = self._node()
        stack = StackDataset(
            u.Quantity([1.5, 1.4], u.R_sun),
            u.Quantity([1.0, 1.5], u.rad),
            u.Quantity([1.0, 2.0], u.rad),
        )
        grid = GridDataset(
            np.array([1.5, 1.6]) * u.R_sun,
            np.array([1.0, 1.5]) * u.rad,
            np.array([1.0, 2.0]) * u.rad,
            {"br": np.ones((2, 2, 2)) * u.G},
        )
        mesh = to_mesh(scalar_grid(nr=3, nt=3, nphi=3))
        for payload in (stack, grid, mesh):
            out = _run(node, {"x": self._grid(), "lps": payload})
            assert isinstance(out, MeshDataset)
            assert type(out.mesh).__name__ == "PolyData"

    def test_lps_spherical_space_runs(self):
        node = self._node(space="spherical")
        seeds = self._seeds((1.5, 1.0, 1.0), (1.4, 1.5, 2.0))
        out = _run(node, {"x": self._grid(), "lps": seeds})
        assert type(out.mesh).__name__ == "PolyData"
        assert out.mesh.n_cells > 0
        for seed in ((1.5, 1.0, 1.0), (1.4, 1.5, 2.0)):
            self._assert_contains(out, seed)

    def test_lps_port_shadows_lattice_while_connected(self):
        assert {p.name: p for p in StreamlinesNode().declare_ports()}[
            "lps"
        ].shadows == ("n", "r")
        graph = Graph()
        node = StreamlinesNode()
        source = _ArraySource(Array(np.array([1.5, 1.0, 1.0])))
        graph.add_node(node)
        graph.add_node(source)
        graph.expose_port(node.id, "lps")
        graph.connect(source.id, node.id, "lps")
        assert node.params["n"].enabled is False
        assert node.params["r"].enabled is False
        graph.disconnect(node.id, "lps")
        assert node.params["n"].enabled is True
        assert node.params["r"].enabled is True

    def test_legacy_params_and_port(self):
        node = StreamlinesNode()
        saved = {
            "source_center": [0.0, 0.0, 0.0],
            "source_radius": 2.0,
            "n_points": 50,
            "max_steps": 10,
        }
        assert node.legacy_params(saved) == {"n": 50, "max_steps": 10}
        assert node.legacy_params({"n_points": 5, "n": 7}) == {"n": 7}
        assert node.legacy_port("source") == "lps"
        assert node.legacy_port("x") == "x"


def _glyph_lengths(out: MeshDataset, n_glyph: int) -> np.ndarray:
    """Each glyph's length: the filter emits the arrow's points glyph
    by glyph in input order, and measured in Cartesian space an
    arrow's longest chord (tail center to tip) is its length."""
    pts = np.asarray(to_cartesian(out).points)
    per_glyph = pts.reshape(n_glyph, -1, 3)
    chords = np.linalg.norm(
        per_glyph[:, :, None, :] - per_glyph[:, None, :, :], axis=-1
    )
    return chords.reshape(n_glyph, -1).max(axis=1)


class TestGlyphDomains:
    def test_orient_domain_lists_only_three_component_arrays(self):
        node = GlyphNode()
        node.refresh_domains({"x": vector_grid()})
        assert node.params["orient"].choices == ["", "vector"]

    def test_scale_domain_lists_scalars_vectors_then_components(self):
        node = GlyphNode()
        node.refresh_domains({"x": vector_grid()})
        assert node.params["scale"].choices == [
            "",
            "vector",
            "vector_r",
            "vector_t",
            "vector_p",
        ]
        node.refresh_domains({"x": scalar_grid()})
        assert node.params["scale"].choices == ["", "br"]

    def test_extra_value_set_on_a_vector_grid_is_offered_for_scale(self):
        grid = vector_grid()
        shape = grid.values[VECTOR_COMPONENTS[0]].shape
        values = dict(grid.values)
        values["density"] = np.full(shape, 3.0) * u.g / u.cm**3
        multi = GridDataset(grid.r, grid.t, grid.p, values)
        node = GlyphNode()
        node.refresh_domains({"x": multi})
        assert node.params["orient"].choices == ["", "vector"]
        assert node.params["scale"].choices == [
            "",
            "density",
            "vector",
            "vector_r",
            "vector_t",
            "vector_p",
        ]
        node.params.set("orient", "vector")
        node.params.set("scale", "density")
        node.params.set("factor", 1.0)
        out = node.evaluate({"x": multi})
        n_glyph = grid.r.size * grid.t.size * grid.p.size
        assert np.allclose(_glyph_lengths(out, n_glyph), 3.0, rtol=0.01)

    def test_scale_by_component_uses_its_absolute_value(self):
        grid = vector_grid()
        node = GlyphNode()
        node.refresh_domains({"x": grid})
        node.params.set("orient", "vector")
        node.params.set("factor", 1.0)
        n_glyph = grid.r.size * grid.t.size * grid.p.size
        # vector_grid's components are (1, 0.5, 0.2) everywhere; the
        # theta component sets every arrow's length to 0.5 and the
        # negative-signed twin gives the same length, not a flipped arrow.
        node.params.set("scale", "vector_t")
        out = node.evaluate({"x": grid})
        assert np.allclose(_glyph_lengths(out, n_glyph), 0.5, rtol=0.01)
        flipped = GridDataset(
            grid.r,
            grid.t,
            grid.p,
            {
                k: (-v if k == VECTOR_COMPONENTS[1] else v)
                for k, v in grid.values.items()
            },
        )
        node.refresh_domains({"x": flipped})
        out = node.evaluate({"x": flipped})
        assert np.allclose(_glyph_lengths(out, n_glyph), 0.5, rtol=0.01)
        # The helper scalar rides along on the glyph output like any
        # other point array pyvista carries, under the component's name.
        assert "vector_t" in out.mesh.point_data
        assert out.units["vector_t"] == out.units["vector"]

    def test_blank_scale_choice_turns_scaling_off_again(self):
        grid = vector_grid()
        node = GlyphNode()
        node.refresh_domains({"x": grid})
        node.params.set("scale", "vector")
        node.params.set("factor", 1.0)
        scaled = node.evaluate({"x": grid})
        node.params.set("scale", "")
        assert node._choice("scale") is None
        plain = node.evaluate({"x": grid})
        # Unscaled arrows are unit length; scaled ones are |v| > 1, so
        # the glyph clouds differ in extent.
        assert plain.mesh.length < scaled.mesh.length

    def test_blank_scalars_choice_means_the_active_scalars(self):
        node = WarpByScalarNode()
        grid = scalar_grid()
        node.refresh_domains({"x": grid})
        node.params.set("scalars", "")
        out = node.evaluate({"x": grid})
        assert isinstance(out, MeshDataset)

    def test_scale_by_vector_uses_its_magnitude(self):
        grid = vector_grid()
        node = GlyphNode()
        node.refresh_domains({"x": grid})
        node.params.set("orient", "vector")
        node.params.set("scale", "vector")
        node.params.set("factor", 1.0)
        out = node.evaluate({"x": grid})
        assert isinstance(out, MeshDataset)
        # The filter emits the arrow's points glyph by glyph in input
        # order; measured in Cartesian space, an arrow's longest chord
        # (tail center to tip) is its length, |v| = sqrt(1 + 0.25 + 0.04)
        # times the unit factor.
        magnitude = np.sqrt(1.0**2 + 0.5**2 + 0.2**2)
        n_glyph = grid.r.size * grid.t.size * grid.p.size
        assert np.allclose(_glyph_lengths(out, n_glyph), magnitude, rtol=0.01)

    def test_warp_by_vector_displaces_by_factor_times_vector(self):
        grid = vector_grid()
        node = WarpByVectorNode()
        node.refresh_domains({"x": grid})
        node.params.set("vectors", "vector")
        node.params.set("factor", 2.0)
        out = node.evaluate({"x": grid})
        assert isinstance(out, MeshDataset)
        assert type(out.mesh).__name__ == "StructuredGrid"
        assert out.mesh.user_dict["MESH_FRAME"] == "spherical"
        before = to_cartesian(to_mesh(grid)).points
        after = to_cartesian(out).points
        shift = np.linalg.norm(after - before, axis=1)
        magnitude = np.sqrt(1.0**2 + 0.5**2 + 0.2**2)
        np.testing.assert_allclose(shift, 2.0 * magnitude, rtol=1e-6)

    def test_warp_by_vector_blank_choice_uses_the_available_vectors(self):
        grid = vector_grid()
        node = WarpByVectorNode()
        node.refresh_domains({"x": grid})
        node.params.set("vectors", "")
        out = node.evaluate({"x": grid})
        assert isinstance(out, MeshDataset)
        before = to_cartesian(to_mesh(grid)).points
        after = to_cartesian(out).points
        assert np.linalg.norm(after - before, axis=1).min() > 0.0

    def test_warp_by_vector_narrows_to_three_component_arrays(self):
        node = WarpByVectorNode()
        node.refresh_domains({"x": vector_grid()})
        assert tuple(node.params["vectors"].choices) == ("", "vector")
        node.refresh_domains({"x": scalar_grid()})
        assert tuple(node.params["vectors"].choices) == ("",)

    def test_warp_by_vector_without_vectors_raises(self):
        with pytest.raises(EvaluationError):
            _run(WarpByVectorNode(), {"x": scalar_grid()})


class TestSpaceRoundTrip:
    def test_clip_plane_cartesian_keeps_the_requested_half_space(self):
        node = ClipPlaneNode()
        grid = scalar_grid()
        node.refresh_domains({"x": grid})
        node.params.set("space", "cartesian")
        node.params.set("normal", (1.0, 0.0, 0.0))
        node.params.set("origin", (0.0, 0.0, 0.0))
        node.params.set("invert", False)
        out = node.evaluate({"x": grid})
        assert isinstance(out, MeshDataset)
        assert out.mesh.user_dict["MESH_FRAME"] == "spherical"
        # points are still stored natively (r, t, p): convert to
        # Cartesian ourselves to check the half-space.
        from pyvisual.utils.geometry import spherical_to_cartesian

        pts = np.asarray(out.mesh.points)
        x, _y, _z = spherical_to_cartesian(pts[:, 0], pts[:, 1], pts[:, 2])
        assert np.all(x >= -1e-8)


# ---------------------------------------------------------------------------
# Spherical directions: direction_frame toggle + normal_sph twin
# ---------------------------------------------------------------------------


class TestVectorBasisRotation:
    def test_to_cartesian_maps_radial_field_outward(self):
        g = vector_grid()
        values = {
            VECTOR_COMPONENTS[0]: np.full(g.shape, 1.0) * u.km / u.s,
            VECTOR_COMPONENTS[1]: np.zeros(g.shape) * u.km / u.s,
            VECTOR_COMPONENTS[2]: np.zeros(g.shape) * u.km / u.s,
        }
        radial = GridDataset(g.r, g.t, g.p, values)
        cart = to_cartesian(to_mesh(radial))
        pts = np.asarray(cart.points)
        expected = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        np.testing.assert_allclose(
            np.asarray(cart.point_data["vector"]), expected, atol=1e-9
        )

    def test_to_cartesian_theta_at_equator_points_minus_z(self):
        shape = (3, 1, 4)
        r = np.linspace(1.0, 2.0, 3) * u.R_sun
        t = np.array([np.pi / 2]) * u.rad
        p = np.linspace(0.0, 5.0, 4) * u.rad
        values = {
            VECTOR_COMPONENTS[0]: np.zeros(shape) * u.km / u.s,
            VECTOR_COMPONENTS[1]: np.full(shape, 1.0) * u.km / u.s,
            VECTOR_COMPONENTS[2]: np.zeros(shape) * u.km / u.s,
        }
        cart = to_cartesian(to_mesh(GridDataset(r, t, p, values)))
        vec = np.asarray(cart.point_data["vector"])
        expected = np.tile([0.0, 0.0, -1.0], (len(vec), 1))
        np.testing.assert_allclose(vec, expected, atol=1e-9)

    def test_round_trip_is_identity(self):
        ds = to_mesh(vector_grid())
        back = to_spherical(to_cartesian(ds), ds.units)
        np.testing.assert_allclose(
            np.asarray(back.mesh.point_data["vector"]),
            np.asarray(ds.mesh.point_data["vector"]),
            atol=1e-9,
        )


class TestRotateMirror:
    @staticmethod
    def _rotate(grid, *, angle=90.0, transform=True):
        node = RotateNode()
        node.refresh_domains({"x": grid})
        node.params.set("origin", (0.0, 0.0, 0.0))
        node.params.set("axis", (0.0, 0.0, 1.0))
        node.params.set("angle", angle)
        node.params.set("transform_vectors", transform)
        return node.evaluate({"x": grid})

    @staticmethod
    def _mirror(grid, *, transform=True):
        node = MirrorNode()
        node.refresh_domains({"x": grid})
        node.params.set("origin", (0.0, 0.0, 0.0))
        node.params.set("normal", (1.0, 0.0, 0.0))
        node.params.set("transform_vectors", transform)
        return node.evaluate({"x": grid})

    def test_rotate_about_z_shifts_phi_by_the_angle(self):
        grid = vector_grid()
        src = to_mesh(grid)
        out = self._rotate(grid)
        pin = np.asarray(src.mesh.points)
        pout = np.asarray(out.mesh.points)
        np.testing.assert_allclose(pout[:, 0], pin[:, 0], atol=1e-9)
        np.testing.assert_allclose(pout[:, 1], pin[:, 1], atol=1e-9)
        dphi = np.mod(pout[:, 2] - pin[:, 2], 2 * np.pi)
        np.testing.assert_allclose(dphi, np.pi / 2, atol=1e-9)
        cin = np.asarray(to_cartesian(src).points)
        cout = np.asarray(to_cartesian(out).points)
        np.testing.assert_allclose(cout[:, 0], -cin[:, 1], atol=1e-9)
        np.testing.assert_allclose(cout[:, 1], cin[:, 0], atol=1e-9)

    def test_rotate_transform_vectors_preserves_local_components(self):
        grid = vector_grid()
        src = np.asarray(to_mesh(grid).mesh.point_data["vector"])
        on = self._rotate(grid, transform=True)
        np.testing.assert_allclose(
            np.asarray(on.mesh.point_data["vector"]), src, atol=1e-9
        )
        off = self._rotate(grid, transform=False)
        flipped = np.asarray(off.mesh.point_data["vector"])
        assert not np.allclose(flipped, src, atol=1e-9)

    def test_rotate_in_spherical_space_casts_to_structured_grid(self):
        grid = scalar_grid()
        node = RotateNode()
        node.refresh_domains({"x": grid})
        node.params.set("space", "spherical")
        node.params.set("angle", 30.0)
        out = node.evaluate({"x": grid})
        assert isinstance(out, MeshDataset)
        assert type(out.mesh).__name__ == "StructuredGrid"
        assert out.mesh.user_dict["MESH_FRAME"] == "spherical"
        assert not np.allclose(
            np.asarray(out.mesh.points), np.asarray(to_mesh(grid).mesh.points)
        )

    def test_mirror_reflects_across_the_plane(self):
        grid = vector_grid()
        cin = np.asarray(to_cartesian(to_mesh(grid)).points)
        out = self._mirror(grid)
        cout = np.asarray(to_cartesian(out).points)
        expected = cin * np.array([-1.0, 1.0, 1.0])
        np.testing.assert_allclose(cout, expected, atol=1e-9)

    def test_mirror_transform_vectors_flips_phi_component(self):
        grid = vector_grid()
        src = np.asarray(to_mesh(grid).mesh.point_data["vector"])
        out = np.asarray(self._mirror(grid, transform=True).mesh.point_data["vector"])
        np.testing.assert_allclose(out[:, 0], src[:, 0], atol=1e-9)
        np.testing.assert_allclose(out[:, 1], src[:, 1], atol=1e-9)
        np.testing.assert_allclose(out[:, 2], -src[:, 2], atol=1e-9)


class TestClipSlicePlaneSphericalFrame:
    def test_mirror_spherical_frame_normal_rotates_at_origin(self):
        grid = scalar_grid()
        origin = (1.5, 1.0, 2.0)
        radial = rtp_to_xyz(np.array([1.0, origin[1], origin[2]]))

        cart = MirrorNode()
        cart.refresh_domains({"x": grid})
        cart.params.set("origin", origin)
        cart.params.set("normal", tuple(radial))
        out_cart = cart.evaluate({"x": grid})

        sph = MirrorNode()
        sph.refresh_domains({"x": grid})
        sph.params.set("origin", origin)
        sph.params.set("direction_frame", "spherical")
        sph.params.set("normal_sph", (1.0, 0.0, 0.0))
        out_sph = sph.evaluate({"x": grid})

        np.testing.assert_allclose(
            np.asarray(out_cart.mesh.points),
            np.asarray(out_sph.mesh.points),
            atol=1e-8,
        )

    def test_rotate_spherical_frame_axis_rotates_at_origin(self):
        grid = scalar_grid()
        origin = (1.5, 1.0, 2.0)
        radial = rtp_to_xyz(np.array([1.0, origin[1], origin[2]]))

        cart = RotateNode()
        cart.refresh_domains({"x": grid})
        cart.params.set("origin", origin)
        cart.params.set("axis", tuple(radial))
        cart.params.set("angle", 60.0)
        out_cart = cart.evaluate({"x": grid})

        sph = RotateNode()
        sph.refresh_domains({"x": grid})
        sph.params.set("origin", origin)
        sph.params.set("direction_frame", "spherical")
        sph.params.set("axis_sph", (1.0, 0.0, 0.0))
        sph.params.set("angle", 60.0)
        out_sph = sph.evaluate({"x": grid})

        np.testing.assert_allclose(
            np.asarray(out_cart.mesh.points),
            np.asarray(out_sph.mesh.points),
            atol=1e-8,
        )

    @pytest.mark.parametrize(
        "cls, row, tail",
        [
            (RotateNode, "axis", ("angle", "transform_vectors", "space")),
            (MirrorNode, "normal", ("transform_vectors", "space")),
        ],
    )
    def test_frame_rows_visibility(self, cls, row, tail):
        node = cls()
        node.params.set("space", "spherical")
        assert node.visible_params() == ("origin", row, *tail)

        node.params.set("space", "cartesian")
        assert node.visible_params() == ("origin", "direction_frame", row, *tail)

        node.params.set("direction_frame", "spherical")
        assert node.visible_params() == (
            "origin",
            "direction_frame",
            f"{row}_sph",
            *tail,
        )

    def test_clip_plane_spherical_frame_normal_rotates_at_origin(self):
        # A non-degenerate origin (radial there is neither +x nor the
        # `normal` default) -- (1, pi/2, 0)'s radial is +x, which would
        # pass even with the rotation stubbed out.
        grid = scalar_grid()
        origin = (1.5, 1.0, 2.0)
        radial = rtp_to_xyz(np.array([1.0, origin[1], origin[2]]))

        cart = ClipPlaneNode()
        cart.refresh_domains({"x": grid})
        cart.params.set("space", "cartesian")
        cart.params.set("origin", origin)
        cart.params.set("normal", tuple(radial))
        cart.params.set("invert", False)
        out_cart = cart.evaluate({"x": grid})

        sph = ClipPlaneNode()
        sph.refresh_domains({"x": grid})
        sph.params.set("space", "cartesian")
        sph.params.set("origin", origin)
        sph.params.set("direction_frame", "spherical")
        sph.params.set("normal_sph", (1.0, 0.0, 0.0))
        sph.params.set("invert", False)
        out_sph = sph.evaluate({"x": grid})

        assert out_cart.mesh.n_points == out_sph.mesh.n_points
        np.testing.assert_allclose(
            np.asarray(out_cart.mesh.points), np.asarray(out_sph.mesh.points)
        )

    def test_clip_plane_frame_rows_hidden_in_spherical_space(self):
        node = ClipPlaneNode()
        visible = node.visible_params()
        assert "direction_frame" not in visible
        assert "normal_sph" not in visible
        assert "normal" in visible

        node.params.set("space", "cartesian")
        visible = node.visible_params()
        assert "direction_frame" in visible
        assert "normal" in visible
        assert "normal_sph" not in visible

        node.params.set("direction_frame", "spherical")
        visible = node.visible_params()
        assert "normal_sph" in visible
        assert "normal" not in visible

    def test_slice_plane_spherical_frame_matches_cartesian_equivalent(self):
        grid = scalar_grid()
        origin = (1.5, 1.0, 2.0)

        cart = SlicePlaneNode()
        cart.refresh_domains({"x": grid})
        cart.params.set("space", "cartesian")
        cart.params.set("origin", origin)
        cart.params.set("normal", (0.0, 1.0, 0.0))
        out_cart = cart.evaluate({"x": grid})

        sph = SlicePlaneNode()
        sph.refresh_domains({"x": grid})
        sph.params.set("space", "cartesian")
        sph.params.set("origin", origin)
        sph.params.set("direction_frame", "spherical")
        # (0, 1, 0) Cartesian expressed in the local spherical basis at
        # this origin, computed via the inverse rotation so the two
        # builds target the same physical plane.
        from pyvisual.utils.geometry import spherical_to_cartesian_vec

        vr, vt, vp = spherical_to_cartesian_vec(0.0, 1.0, 0.0, origin[1], origin[2])
        sph.params.set("normal_sph", (float(vr), float(vt), float(vp)))
        out_sph = sph.evaluate({"x": grid})

        assert out_cart.mesh.n_points == out_sph.mesh.n_points
        np.testing.assert_allclose(
            np.asarray(out_cart.mesh.points),
            np.asarray(out_sph.mesh.points),
            atol=1e-8,
        )


class TestPlaneNormalPort:
    @pytest.mark.parametrize("cls", [ClipPlaneNode, SlicePlaneNode, MirrorNode])
    def test_normal_port_declared(self, cls):
        port = cls().port_catalog()["normal"]
        assert port.optional and port.drives is None
        assert port.shadows == ("normal", "normal_sph")
        assert port.accepted == (Kind("primitive", "array"),)
        assert port.doc

    @staticmethod
    def _build(cls, grid, *, space, frame=None, **params):
        node = cls()
        node.refresh_domains({"x": grid})
        node.params.set("space", space)
        node.params.set("origin", (1.5, 1.0, 2.0))
        if frame is not None:
            node.params.set("direction_frame", frame)
        if cls is ClipPlaneNode:
            node.params.set("invert", False)
        for name, value in params.items():
            node.params.set(name, value)
        return node

    @pytest.mark.parametrize("cls", [ClipPlaneNode, SlicePlaneNode, MirrorNode])
    @pytest.mark.parametrize(
        "space, frame, typed",
        [
            ("cartesian", "cartesian", "normal"),
            ("cartesian", "spherical", "normal_sph"),
            ("spherical", None, "normal"),
        ],
    )
    def test_wired_normal_matches_typed_equivalent(self, cls, space, frame, typed):
        grid = scalar_grid()
        triple = (0.3, 0.8, 0.5)
        wired = self._build(cls, grid, space=space, frame=frame)
        out_wired = wired.evaluate({"x": grid, "normal": Array(np.array(triple))})
        reference = self._build(cls, grid, space=space, frame=frame, **{typed: triple})
        out_typed = reference.evaluate({"x": grid})
        assert out_wired.mesh.n_points == out_typed.mesh.n_points
        np.testing.assert_allclose(
            np.asarray(out_wired.mesh.points),
            np.asarray(out_typed.mesh.points),
            atol=1e-8,
        )

    @pytest.mark.parametrize("cls", [ClipPlaneNode, SlicePlaneNode, MirrorNode])
    def test_wrong_size_normal_fails(self, cls):
        grid = scalar_grid()
        node = self._build(cls, grid, space="cartesian", frame="cartesian")
        with pytest.raises(EvaluationError, match="normal"):
            node.evaluate({"x": grid, "normal": Array(np.array([1.0, 0.0]))})


class TestRotateAxisPort:
    def test_rotate_axis_port_shadows_both_rows(self):
        port = RotateNode().port_catalog()["axis"]
        assert port.optional and port.drives is None
        assert port.shadows == ("axis", "axis_sph")

        grid = scalar_grid()
        wired = RotateNode()
        wired.refresh_domains({"x": grid})
        wired.params.set("angle", 30.0)
        out_wired = wired.evaluate(
            {"x": grid, "axis": Array(np.array([1.0, 0.0, 0.0]))}
        )
        typed = RotateNode()
        typed.refresh_domains({"x": grid})
        typed.params.set("angle", 30.0)
        typed.params.set("axis", (1.0, 0.0, 0.0))
        out_typed = typed.evaluate({"x": grid})
        np.testing.assert_allclose(
            np.asarray(out_wired.mesh.points),
            np.asarray(out_typed.mesh.points),
            atol=1e-8,
        )


class TestNonPolyDataInputs:
    @pytest.mark.parametrize("cls", [DecimateNode, SmoothSurfaceNode])
    def test_extract_surface_runs_first_no_exception(self, cls):
        node = cls()
        out = _run(node, {"x": scalar_grid()})
        assert isinstance(out, MeshDataset)
        assert type(out.mesh).__name__ == "PolyData"


# ---------------------------------------------------------------------------
# Contour: optional isovalues port
# ---------------------------------------------------------------------------


class TestContourIsovalues:
    def test_declares_optional_isovalues_port_shadowing_isosurfaces_and_range(self):
        node = ContourNode()
        ports = {port.name: port for port in node.declare_ports()}
        assert "isovalues" in ports
        port = ports["isovalues"]
        assert port.optional is True
        assert port.shadows == ("isosurfaces", "range")
        assert port.doc

    def test_unwired_evaluation_is_unchanged(self):
        node = ContourNode()
        out = _run(node, {"x": scalar_grid()})
        assert isinstance(out, MeshDataset)
        assert type(out.mesh).__name__ == "PolyData"

    def test_wired_array_gives_exactly_the_requested_levels(self):
        node = ContourNode()
        grid = scalar_grid()
        levels = Array(np.array([-50.0, 0.0, 50.0]))
        out = _run(node, {"x": grid, "isovalues": levels})
        assert isinstance(out, MeshDataset)
        values = set(np.round(np.asarray(out.mesh.point_data["br"]), 6))
        assert values <= {-50.0, 0.0, 50.0}

    def test_wired_number_gives_a_single_level(self):
        node = ContourNode()
        grid = scalar_grid()
        out = _run(node, {"x": grid, "isovalues": Number(0.0)})
        assert isinstance(out, MeshDataset)
        values = set(np.round(np.asarray(out.mesh.point_data["br"]), 6))
        assert values == {0.0}

    def test_empty_array_raises_evaluation_error(self):
        node = ContourNode()
        grid = scalar_grid()
        with pytest.raises(EvaluationError):
            _run(node, {"x": grid, "isovalues": Array(np.array([], dtype=float))})

    def test_non_finite_array_raises_evaluation_error(self):
        node = ContourNode()
        grid = scalar_grid()
        with pytest.raises(EvaluationError):
            _run(
                node,
                {"x": grid, "isovalues": Array(np.array([-50.0, np.nan, 50.0]))},
            )

    def test_on_input_kinds_flips_visible_params(self):
        node = ContourNode()
        assert set(node.visible_params()) == {
            "scalars",
            "isosurfaces",
            "range",
            "method",
        }
        node.on_input_kinds("isovalues", (Kind("primitive", "array"),))
        assert set(node.visible_params()) == {"scalars", "method"}
        node.on_input_kinds("isovalues", None)
        assert set(node.visible_params()) == {
            "scalars",
            "isosurfaces",
            "range",
            "method",
        }

    def test_graph_connect_disables_isosurfaces_and_range_disconnect_reenables(self):
        graph = Graph()
        node = ContourNode()
        source = _ArraySource(Array(np.array([-50.0, 0.0, 50.0])))
        graph.add_node(node)
        graph.add_node(source)
        graph.expose_port(node.id, "isovalues")  # catalog-eligible

        graph.connect(source.id, node.id, "isovalues")
        assert node.params["isosurfaces"].enabled is False
        assert node.params["range"].enabled is False

        graph.disconnect(node.id, "isovalues")
        assert node.params["isosurfaces"].enabled is True
        assert node.params["range"].enabled is True


# ---------------------------------------------------------------------------
# Intersect
# ---------------------------------------------------------------------------


class TestIntersect:
    def test_overlapping_boxes_intersection_yields_lines(self):
        node = IntersectNode()
        x = box_grid(1.0, 2.0)
        y = box_grid(1.5, 2.5)
        out = _run(node, {"x": x, "y": y})
        assert isinstance(out, MeshDataset)
        assert out.mesh.n_points > 0
        assert out.mesh.n_lines > 0
        assert out.mesh.n_cells == out.mesh.n_lines
        assert out.mesh.n_faces == 0
        assert out.mesh.user_dict["MESH_FRAME"] == "spherical"

    @pytest.mark.parametrize("output", ["first_split", "second_split"])
    def test_overlapping_boxes_splits_yield_faces(self, output):
        node = IntersectNode()
        node.params.set("output", output)
        x = box_grid(1.0, 2.0)
        y = box_grid(1.5, 2.5)
        out = _run(node, {"x": x, "y": y})
        assert isinstance(out, MeshDataset)
        assert out.mesh.n_faces > 0

    def test_units_merge_with_x_winning_on_a_name_clash(self):
        node = IntersectNode()
        x = box_grid(1.0, 2.0, name="shared", unit=u.G)
        y = box_grid(1.5, 2.5, name="shared", unit=u.T)
        out = _run(node, {"x": x, "y": y})
        assert out.units["shared"] == u.G

    def test_disjoint_boxes_intersection_raises_mentioning_intersect(self):
        node = IntersectNode()
        x = box_grid(1.0, 2.0)
        y = box_grid(3.0, 4.0)
        with pytest.raises(EvaluationError, match="intersect"):
            _run(node, {"x": x, "y": y})

    def test_disjoint_boxes_second_split_does_not_raise(self):
        node = IntersectNode()
        node.params.set("output", "second_split")
        x = box_grid(1.0, 2.0)
        y = box_grid(3.0, 4.0)
        out = _run(node, {"x": x, "y": y})
        assert isinstance(out, MeshDataset)

    @pytest.mark.parametrize(
        "output,expected_flags",
        [
            ("intersection", (False, False)),
            ("first_split", (True, False)),
            ("second_split", (False, True)),
        ],
    )
    def test_only_requested_split_is_computed(
        self, monkeypatch, output, expected_flags
    ):
        import pyvista as pv

        original = pv.PolyData.intersection
        calls: list[dict] = []

        def recording_intersection(self, other, **kwargs):
            calls.append(kwargs)
            return original(self, other, **kwargs)

        monkeypatch.setattr(pv.PolyData, "intersection", recording_intersection)

        node = IntersectNode()
        node.params.set("output", output)
        x = box_grid(1.0, 2.0)
        y = box_grid(1.5, 2.5)
        _run(node, {"x": x, "y": y})

        assert len(calls) == 1
        assert (calls[0]["split_first"], calls[0]["split_second"]) == expected_flags


# ---------------------------------------------------------------------------
# Implicit demotion through the graph (SCHEMA § dataset(mesh))
# ---------------------------------------------------------------------------


class MeshSource(PrimitiveNode):
    """``[] -> dataset(mesh)``: a fixed scalar-grid mesh, for wiring
    tests (not registered -- a test-only stub).  Dimensionless values
    so a Unary function like Sin accepts them without a unit error."""

    def output_kind(self) -> Kind:
        return Kind("dataset", "mesh")

    def evaluate(self, inputs: dict[str, object]) -> MeshDataset:
        grid = scalar_grid()
        dimensionless = GridDataset(
            grid.r,
            grid.t,
            grid.p,
            {"br": grid.values["br"].value * u.dimensionless_unscaled},
        )
        return to_mesh(dimensionless)


class TestImplicitDemotion:
    def test_unary_function_evaluates_on_a_mesh_input(self):
        sin_cls = NODE_REGISTRY.get("Sin").cls
        graph = Graph()
        src = MeshSource()
        sin = sin_cls()
        graph.add_node(src)
        graph.add_node(sin)
        graph.connect(src.id, sin.id, "x")
        result = graph.evaluate([sin.id])
        assert sin.id in result.root_payloads
        out = result.root_payloads[sin.id]
        assert isinstance(out, GridDataset)

    def test_extract_evaluates_on_a_mesh_input(self):
        extract_cls = NODE_REGISTRY.get("Extract").cls
        graph = Graph()
        src = MeshSource()
        extract = extract_cls()
        graph.add_node(src)
        graph.add_node(extract)
        graph.connect(src.id, extract.id, "x")
        result = graph.evaluate([extract.id])
        assert extract.id in result.root_payloads

    def test_connect_accepts_mesh_to_unary_wire(self):
        sin_cls = NODE_REGISTRY.get("Sin").cls
        graph = Graph()
        src = MeshSource()
        sin = sin_cls()
        graph.add_node(src)
        graph.add_node(sin)
        graph.connect(src.id, sin.id, "x")  # must not raise

    def test_connect_admits_mesh_to_read_lps_by_adaptation(self):
        read_cls = NODE_REGISTRY.get("Read").cls
        graph = Graph()
        src = MeshSource()
        read = read_cls()
        graph.add_node(src)
        graph.add_node(read)
        graph.connect(src.id, read.id, "lps")  # adapts: the mesh's points


# ---------------------------------------------------------------------------
# Queries: Line Intersection, Ray Trace, Enclosed Points,
# Implicit Distance, Closest Point, Collision
# ---------------------------------------------------------------------------


class TestQueriesRegistration:
    def test_queries_nodes_absent_from_expected_mesh_type(self):
        queries = {
            "Line Intersection",
            "Ray Trace",
            "Enclosed Points",
            "Implicit Distance",
            "Closest Point",
            "Collision",
        }
        assert not queries & set(_EXPECTED_MESH_TYPE)


class TestQueriesHelpers:
    def test_polyline_segments_two_lines(self):
        import pyvista as pv

        points = np.array(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float
        )
        lines = np.array([3, 0, 1, 2, 2, 3, 4], dtype=np.int64)
        poly = pv.PolyData(points, lines=lines)
        segments = _polyline_segments(poly)
        expected = np.array([[0, 0, 1], [0, 1, 2], [1, 3, 4]], dtype=np.int64)
        np.testing.assert_array_equal(segments, expected)

    def test_segment_hits_sorted_by_t_and_first_keeps_smallest(self):
        import pyvista as pv

        box = pv.Cube(x_length=2, y_length=2, z_length=2).triangulate()
        tree = _surface_locator(box)
        p0 = np.array([-3.0, 0.0, 0.0])
        p1 = np.array([3.0, 0.0, 0.0])
        hits = _segment_hits(tree, p0, p1, first=False)
        assert len(hits) == 2
        assert hits[0][2] < hits[1][2]
        first = _segment_hits(tree, p0, p1, first=True)
        assert len(first) == 1
        assert first[0][2] == hits[0][2]

    def test_segment_hits_through_shared_vertex_collapses_to_one_per_face(self):
        import pyvista as pv

        box = pv.Cube(x_length=6, y_length=6, z_length=6).triangulate()
        tree = _surface_locator(box)
        p0 = np.array([-3.0, -3.0, -3.0])
        p1 = np.array([3.0, 3.0, 3.0])
        hits = _segment_hits(tree, p0, p1, first=False)
        assert len(hits) == 2
        assert hits[0][2] < hits[1][2]

    def test_short_straddling_segments_all_hit_fine_sphere(self):
        import pyvista as pv

        sphere = pv.Sphere(
            radius=10, theta_resolution=600, phi_resolution=600
        ).triangulate().clean()
        tree = _surface_locator(sphere)
        rng = np.random.default_rng(1)
        directions = rng.normal(size=(500, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        for direction in directions:
            p0 = direction * (10 - 5e-4)
            p1 = direction * (10 + 5e-4)
            hits = _segment_hits(tree, p0, p1, first=False)
            assert len(hits) == 1
            radius = float(np.linalg.norm(hits[0][0]))
            assert radius == pytest.approx(10, abs=1e-3)


#: A stable interior direction, well away from the box's angular edges
#: (``t in (0.3, 2.5)``, ``p in (0, 5.0)``) -- shared by Line
#: Intersection's radial-line fixtures and Ray Trace's origins/direction.
_T0, _P0 = 1.4, 2.5


def _unit_radial(t: float, p: float) -> np.ndarray:
    """The Cartesian unit vector at native ``(t, p)`` -- Ray Trace's
    inward/outward test direction at a fixed angular position."""
    return rtp_to_xyz(np.array([[1.0], [t], [p]]))[:, 0]


def _radial_fieldline(r0: float, r1: float, t: float, p: float, values=None):
    """A one-line `FieldLines` of two points sharing ``(t, p)`` --
    straight and radial in Cartesian too (fixed angle, varying r)."""
    vals = (
        {"ramp": (np.array(values)[None, :]) * u.dimensionless_unscaled}
        if values is not None
        else {}
    )
    return FieldLines(
        (np.array([r0, r1])[None, :]) * u.R_sun,
        (np.array([t, t])[None, :]) * u.rad,
        (np.array([p, p])[None, :]) * u.rad,
        vals,
    )


def _rtp_points(entries: list[tuple[float, float, float]]) -> StackDataset:
    r = np.array([e[0] for e in entries]) * u.R_sun
    t = np.array([e[1] for e in entries]) * u.rad
    p = np.array([e[2] for e in entries]) * u.rad
    return StackDataset(r, t, p)


def _concat_stack(a: StackDataset, b: StackDataset) -> StackDataset:
    r = np.concatenate([a.r.value, b.r.value]) * a.r.unit
    t = np.concatenate([a.t.value, b.t.value]) * a.t.unit
    p = np.concatenate([a.p.value, b.p.value]) * a.p.unit
    return StackDataset(r, t, p)


class TestLineIntersection:
    def test_straight_line_through_box_two_hits_increasing_distance(self):
        node = LineIntersectionNode()
        x = _radial_fieldline(0.5, 3.0, _T0, _P0)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": x, "surface": surf})
        assert out.shape == (2,)
        np.testing.assert_array_equal(out.values["line"].value, [0, 0])
        assert "segment" in out.values
        distance = out.values["distance"].value
        assert distance[0] < distance[1]

    def test_first_hit_returns_one_point_per_line(self):
        node = LineIntersectionNode()
        node.params.set("first_hit", True)
        x = _radial_fieldline(0.5, 3.0, _T0, _P0)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": x, "surface": surf})
        assert out.shape == (1,)

    def test_fieldlines_two_lines_only_crossing_line_contributes(self):
        node = LineIntersectionNode()
        r = np.array([[0.5, 3.0], [0.5, 3.0]])
        t = np.array([[_T0, _T0], [0.05, 0.05]])  # 0.05 < box t_lo (0.3): misses
        p = np.array([[_P0, _P0], [_P0, _P0]])
        x = FieldLines(r * u.R_sun, t * u.rad, p * u.rad)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": x, "surface": surf})
        assert set(out.values["line"].value.tolist()) == {0}

    def test_line_names_input_row_not_mesh_line_index(self):
        """An all-NaN row 0 is dropped entirely by promotion
        (``_polylines_to_mesh``), shifting the crossing line to mesh
        index 0 -- ``line`` must still report the original input row
        (1), not the post-promotion mesh index (0)."""
        node = LineIntersectionNode()
        r = np.array([[np.nan, np.nan], [0.5, 3.0]])
        t = np.array([[np.nan, np.nan], [_T0, _T0]])
        p = np.array([[np.nan, np.nan], [_P0, _P0]])
        x = FieldLines(r * u.R_sun, t * u.rad, p * u.rad)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": x, "surface": surf})
        np.testing.assert_array_equal(out.values["line"].value, [1, 1])

    def test_surface_values_selected_carries_prefixed_array(self):
        node = LineIntersectionNode()
        node.params.set("arrays", {"surface_values"})
        x = _radial_fieldline(0.5, 3.0, _T0, _P0)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": x, "surface": surf})
        assert "surface_br" in out.values
        assert out.values["surface_br"].unit == u.G

    def test_line_values_interpolated_gives_approx_midpoint(self):
        node = LineIntersectionNode()
        node.params.set("arrays", {"line_values"})
        node.params.set("first_hit", True)
        x = _radial_fieldline(0.0, 2.0, _T0, _P0, values=[0.0, 10.0])
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": x, "surface": surf})
        assert out.values["ramp"].value[0] == pytest.approx(5.0, abs=1.5)

    def test_one_dimensional_stack_input_raises(self):
        node = LineIntersectionNode()
        x = _rtp_points([(1.5, 1.0, 1.0)])
        surf = box_grid(1.0, 2.0)
        with pytest.raises(EvaluationError):
            _run(node, {"x": x, "surface": surf})

    def test_line_that_misses_raises_mentioning_intersect(self):
        node = LineIntersectionNode()
        x = _radial_fieldline(0.5, 3.0, 0.05, _P0)  # 0.05 outside t range
        surf = box_grid(1.0, 2.0)
        with pytest.raises(EvaluationError, match="intersect"):
            _run(node, {"x": x, "surface": surf})

    def test_short_radial_segment_hits_outer_face(self):
        """Regression for the vtkOBBTree miss on segments much shorter
        than its leaf cells: a short segment straddling the outer
        shell must still register exactly one hit.  ``box_grid`` is
        made finer (nt=40, nphi=50) so its outer face actually sits
        near r = 1.5 at (_T0, _P0) -- the default (nt=4, nphi=5) sags
        to r ~= 1.40 there."""
        node = LineIntersectionNode()
        x = _radial_fieldline(1.49, 1.51, _T0, _P0)
        surf = box_grid(1.0, 1.5, nt=40, nphi=50)
        out = _run(node, {"x": x, "surface": surf})
        assert out.shape == (1,)
        np.testing.assert_array_equal(out.values["line"].value, [0])
        distance = out.values["distance"].value
        assert distance[0] == pytest.approx(0.0075, abs=2e-4)


class TestRayTrace:
    @staticmethod
    def _origins(radii: list[float]) -> StackDataset:
        r = np.array(radii) * u.R_sun
        t = np.full(len(radii), _T0) * u.rad
        p = np.full(len(radii), _P0) * u.rad
        return StackDataset(r, t, p)

    @staticmethod
    def _inward() -> tuple[float, float, float]:
        return tuple((-_unit_radial(_T0, _P0)).tolist())

    def test_first_hit_default_one_per_origin(self):
        node = RayTraceNode()
        node.params.set("direction", self._inward())
        node.params.set("length", 5.0)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": self._origins([2.5, 3.5]), "surface": surf})
        assert out.shape == (2,)
        np.testing.assert_array_equal(out.values["origin"].value, [0, 1])
        assert np.all(out.values["distance"].value > 0)

    def test_first_hit_false_two_hits_per_origin(self):
        node = RayTraceNode()
        node.params.set("direction", self._inward())
        node.params.set("length", 5.0)
        node.params.set("first_hit", False)
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": self._origins([2.5, 3.5]), "surface": surf})
        assert out.shape == (4,)
        np.testing.assert_array_equal(out.values["origin"].value, [0, 0, 1, 1])

    def test_directions_port_overrides_and_shadows_direction_param(self):
        graph = Graph()
        node = RayTraceNode()
        source = _ArraySource(Array(np.array(self._inward())))
        graph.add_node(node)
        graph.add_node(source)
        graph.expose_port(node.id, "directions")  # catalog-eligible
        graph.connect(source.id, node.id, "directions")
        assert node.params["direction"].enabled is False
        graph.disconnect(node.id, "directions")
        assert node.params["direction"].enabled is True

    def test_rays_pointing_away_raise_mentioning_intersect(self):
        node = RayTraceNode()
        node.params.set("direction", tuple(_unit_radial(_T0, _P0).tolist()))
        node.params.set("length", 5.0)
        surf = box_grid(1.0, 2.0)
        with pytest.raises(EvaluationError, match="intersect"):
            _run(node, {"x": self._origins([2.5]), "surface": surf})

    def test_blank_length_uses_bounding_diagonal(self):
        # box_grid(1.0, 2.0)'s Cartesian bounding diagonal is ~6.25
        # R_sun; an origin ~9 R_sun short of the r=2.0 shell is farther
        # than the diagonal alone but within 2x it -- a blank length
        # using just the diagonal (not 2x it) would fall short and
        # miss, so this pins the 2x factor specifically.
        node = RayTraceNode()
        node.params.set("direction", self._inward())
        surf = box_grid(1.0, 2.0)
        out = _run(node, {"x": self._origins([11.0]), "surface": surf})
        assert out.shape == (1,)

    def test_ray_trace_spherical_direction_per_origin(self):
        # Two origins at different (t, p); direction_sph (-1, 0, 0) is
        # inward at both, but each origin's own inward Cartesian
        # direction differs -- pinning the per-origin rotation, not one
        # shared Cartesian direction.
        origins = StackDataset(
            np.array([2.5, 2.5]) * u.R_sun,
            np.array([_T0, _T0]) * u.rad,
            np.array([0.0, np.pi / 2]) * u.rad,
        )
        surf = box_grid(1.0, 2.0)

        node_sph = RayTraceNode()
        node_sph.params.set("direction_frame", "spherical")
        node_sph.params.set("direction_sph", (-1.0, 0.0, 0.0))
        node_sph.params.set("length", 5.0)
        out_sph = _run(node_sph, {"x": origins, "surface": surf})
        assert out_sph.shape == (2,)
        np.testing.assert_array_equal(out_sph.values["origin"].value, [0, 1])

        # Equals the Cartesian per-origin inward directions supplied
        # explicitly through the ``directions`` port.
        inward = np.stack(
            [-_unit_radial(_T0, 0.0), -_unit_radial(_T0, np.pi / 2)]
        )
        node_cart = RayTraceNode()
        node_cart.params.set("length", 5.0)
        out_cart = _run(
            node_cart, {"x": origins, "surface": surf, "directions": Array(inward)}
        )
        np.testing.assert_allclose(out_sph.r.value, out_cart.r.value)
        np.testing.assert_allclose(out_sph.t.value, out_cart.t.value)
        np.testing.assert_allclose(out_sph.p.value, out_cart.p.value)

    def test_ray_trace_directions_port_hides_and_shadows_frame_rows(self):
        node = RayTraceNode()
        assert set(node.visible_params()) == {
            "direction_frame",
            "direction",
            "length",
            "first_hit",
        }
        node.on_input_kinds("directions", (Kind("primitive", "array"),))
        assert set(node.visible_params()) == {"length", "first_hit"}
        node.on_input_kinds("directions", None)
        assert set(node.visible_params()) == {
            "direction_frame",
            "direction",
            "length",
            "first_hit",
        }

        graph = Graph()
        wired = RayTraceNode()
        source = _ArraySource(Array(np.array(self._inward())))
        graph.add_node(wired)
        graph.add_node(source)
        graph.expose_port(wired.id, "directions")  # catalog-eligible
        graph.connect(source.id, wired.id, "directions")
        assert wired.params["direction"].enabled is False
        assert wired.params["direction_sph"].enabled is False
        assert wired.params["direction_frame"].enabled is False
        graph.disconnect(wired.id, "directions")
        assert wired.params["direction"].enabled is True
        assert wired.params["direction_sph"].enabled is True
        assert wired.params["direction_frame"].enabled is True


#: A comfortably-margined surface + point cloud pair for Enclosed
#: Points / Implicit Distance / Closest Point (higher angular
#: resolution than the default ``box_grid`` to keep the flat-triangle
#: approximation of the curved r-shell close to the true radius).
_QUERY_SURFACE = box_grid(1.0, 2.0, nt=8, nphi=8)
_INSIDE_POINTS = _rtp_points([(1.5, 1.0, 2.0), (1.5, 1.5, 3.0), (1.5, 2.0, 1.0)])
_OUTSIDE_POINTS = _rtp_points([(5.0, 1.0, 2.0), (6.0, 1.5, 3.0)])


class TestEnclosedPoints:
    def test_inside_returns_all_points(self):
        node = EnclosedPointsNode()
        out = _run(node, {"x": _INSIDE_POINTS, "surface": _QUERY_SURFACE})
        assert out.n_points == 3
        assert "SelectedPoints" not in out.mesh.point_data

    def test_outside_mode_on_inside_points_raises(self):
        node = EnclosedPointsNode()
        node.params.set("mode", "outside")
        with pytest.raises(EvaluationError):
            _run(node, {"x": _INSIDE_POINTS, "surface": _QUERY_SURFACE})

    def test_outside_returns_all_outside_points(self):
        node = EnclosedPointsNode()
        node.params.set("mode", "outside")
        out = _run(node, {"x": _OUTSIDE_POINTS, "surface": _QUERY_SURFACE})
        assert out.n_points == 2
        assert "SelectedPoints" not in out.mesh.point_data

    def test_mask_returns_ones_for_inside_points(self):
        node = EnclosedPointsNode()
        node.params.set("mode", "mask")
        out = _run(node, {"x": _INSIDE_POINTS, "surface": _QUERY_SURFACE})
        np.testing.assert_array_equal(
            np.asarray(out.mesh.point_data["inside"]), [1, 1, 1]
        )

    def test_mixed_cloud_splits_correctly(self):
        node = EnclosedPointsNode()
        node.params.set("mode", "mask")
        mixed = _concat_stack(_INSIDE_POINTS, _OUTSIDE_POINTS)
        out = _run(node, {"x": mixed, "surface": _QUERY_SURFACE})
        np.testing.assert_array_equal(
            np.asarray(out.mesh.point_data["inside"]), [1, 1, 1, 0, 0]
        )

    def test_open_surface_with_check_surface_raises(self):
        node = EnclosedPointsNode()
        r_ = np.array([1.0, 1.0, 1.0]) * u.R_sun
        t_ = np.array([1.0, 1.3, 1.6]) * u.rad
        p_ = np.array([1.0, 1.3, 1.6]) * u.rad
        open_surf = SurfaceDataset(
            r_, t_, p_, {}, faces=np.array([3, 0, 1, 2], dtype=np.int64)
        )
        with pytest.raises(EvaluationError):
            _run(node, {"x": _INSIDE_POINTS, "surface": open_surf})


class TestImplicitDistance:
    def test_negative_inside_positive_outside(self):
        node = ImplicitDistanceNode()
        out_in = _run(node, {"x": _INSIDE_POINTS, "surface": _QUERY_SURFACE})
        assert np.all(np.asarray(out_in.mesh.point_data["implicit_distance"]) < 0)
        assert out_in.units["implicit_distance"] == u.R_sun
        out_out = _run(node, {"x": _OUTSIDE_POINTS, "surface": _QUERY_SURFACE})
        assert np.all(np.asarray(out_out.mesh.point_data["implicit_distance"]) > 0)

    def test_absolute_is_non_negative(self):
        node = ImplicitDistanceNode()
        node.params.set("absolute", True)
        mixed = _concat_stack(_INSIDE_POINTS, _OUTSIDE_POINTS)
        out = _run(node, {"x": mixed, "surface": _QUERY_SURFACE})
        assert np.all(np.asarray(out.mesh.point_data["implicit_distance"]) >= 0)


class TestClosestPoint:
    def test_points_output_lies_on_surface_and_carries_arrays(self):
        node = ClosestPointNode()
        x = StackDataset(
            np.array([5.0]) * u.R_sun,
            np.array([1.2]) * u.rad,
            np.array([2.0]) * u.rad,
            {"v": np.array([9.0]) * u.km / u.s},
        )
        out = _run(node, {"x": x, "surface": _QUERY_SURFACE})
        assert out.shape == (1,)
        assert "cell" in out.values
        assert "v" in out.values
        check = ImplicitDistanceNode()
        checked = _run(check, {"x": out, "surface": _QUERY_SURFACE})
        implicit = np.asarray(checked.mesh.point_data["implicit_distance"])
        assert implicit[0] == pytest.approx(0.0, abs=1e-6)

    def test_distance_output_keeps_point_count_and_adds_distance(self):
        node = ClosestPointNode()
        node.params.set("output", "distance")
        x = StackDataset(
            np.array([5.0, 6.0]) * u.R_sun,
            np.array([1.2, 1.5]) * u.rad,
            np.array([2.0, 3.0]) * u.rad,
        )
        out = _run(node, {"x": x, "surface": _QUERY_SURFACE})
        assert out.n_points == 2
        assert out.units["distance"] == u.R_sun


class TestCollision:
    def test_overlapping_boxes_contacts_has_faces_and_fewer_cells(self):
        import pyvista as pv

        node = CollisionNode()
        x = box_grid(1.0, 2.0)
        y = box_grid(1.5, 2.5)
        out = _run(node, {"x": x, "y": y})
        assert out.mesh.n_faces > 0
        x_poly = _closed_surface(to_cartesian(to_mesh(x)), pv)
        assert out.n_cells < x_poly.n_cells

    def test_disjoint_boxes_raises_mentioning_collide(self):
        node = CollisionNode()
        x = box_grid(1.0, 2.0)
        y = box_grid(3.0, 4.0)
        with pytest.raises(EvaluationError, match="collide"):
            _run(node, {"x": x, "y": y})

    def test_disjoint_boxes_marked_does_not_raise(self):
        node = CollisionNode()
        node.params.set("output", "marked")
        x = box_grid(1.0, 2.0)
        y = box_grid(3.0, 4.0)
        out = _run(node, {"x": x, "y": y})
        assert isinstance(out, MeshDataset)
