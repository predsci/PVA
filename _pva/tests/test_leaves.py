"""Tests for base/nodes/leaves.py."""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy import units as u

from _pva.base import FieldLines, GridDataset, StackDataset, SurfaceDataset
from _pva.base.dataset import VolumeDataset
from _pva.base import EvaluationError, ValidationError
from _pva.base import Graph
from _pva.base.engines.geometry_file import GeometryEngine
from _pva.base.mesh import MeshDataset, to_mesh
from _pva.base.nodes.abc import Kind, LeafNode, PrimitiveNode
from _pva.base.nodes.leaves import (
    OPACITY_TRANSFER_FUNCTIONS,
    SLICE_TYPES,
    STACK_FORMS,
    CameraNode,
    CameraSpec,
    CsvExporterNode,
    ExporterNode,
    ExportResult,
    HdfExporterNode,
    PlotNode,
    RenderSpec,
    TextExporterNode,
    colors_rows,
    fieldline_coloring,
    plot_relevant_rows,
    render_counts,
    reorder_point_rows,
)
from _pva.base.nodes.leaves import _CALL_ARGS, _PLOT_ROW_ORDER
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base import Array, Number
from _pva.base import NODE_REGISTRY
from _pva.base import get_settings
from _pva.base.paths import canonical_path, exports_dir
from _pva.base.session import restore_params
from _pva.base import custom_colormaps
from _pva.base.custom_colormaps import CustomColormap
from _pva.base.opacity_functions import (
    OpacityFunction,
    OpacityFunctions,
    register_overlay,
    set_library,
)


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def grid(
    nr: int = 1,
    nt: int = 1,
    np_: int = 1,
    *,
    mesh: bool = False,
    name: str = "br",
    unit: u.UnitBase = u.G,
) -> GridDataset:
    """A grid with the requested per-axis sizes (free axes = sizes > 1)."""
    r = u.Quantity(np.arange(1.0, 1.0 + nr), u.R_sun)
    t = u.Quantity(np.arange(0.1, 0.1 + 0.1 * nt, 0.1)[:nt], u.rad)
    p = u.Quantity(np.arange(0.2, 0.2 + 0.1 * np_, 0.1)[:np_], u.rad)
    values = {} if mesh else {name: u.Quantity(np.ones((nr, nt, np_)), unit)}
    return GridDataset(r, t, p, values)


def stack(name: str = "speed") -> StackDataset:
    pts = u.Quantity(np.linspace(1.0, 2.0, 4), u.R_sun)
    ang = u.Quantity(np.linspace(0.1, 0.4, 4), u.rad)
    return StackDataset(pts, ang, ang, {name: u.Quantity(np.arange(4.0), u.km / u.s)})


def fieldlines(values: str | None = "integral") -> FieldLines:
    shape = (2, 5)
    arrays = {}
    if values == "polarity":
        arrays = {"polarity": u.Quantity(np.ones(shape, dtype=np.int8), u.one)}
    elif values is not None:
        arrays = {values: u.Quantity(np.ones(shape), u.G)}
    return FieldLines(
        u.Quantity(np.ones(shape), u.R_sun),
        u.Quantity(np.ones(shape), u.rad),
        u.Quantity(np.ones(shape), u.rad),
        arrays,
    )


def surface(*, with_values: bool = False) -> SurfaceDataset:
    pts = u.Quantity(np.array([1.0, 1.0, 1.0, 1.0]), u.R_sun)
    ang = u.Quantity(np.array([0.0, 0.5, 1.0, 1.5]), u.rad)
    faces = np.array([3, 0, 1, 2, 3, 0, 2, 3])
    values = {"v": u.Quantity(np.ones(4), u.G)} if with_values else {}
    return SurfaceDataset(pts, ang, ang, values, faces=faces)


def volume(name: str = "br") -> VolumeDataset:
    values = {
        name: u.Quantity(
            np.arange(-4.0, 4.0).reshape(2, 2, 2), u.G
        )
    }
    return VolumeDataset(
        u.Quantity([0.0, 0.0, 0.0], u.R_sun),
        u.Quantity([0.1, 0.1, 0.1], u.R_sun),
        values,
    )


# ---------------------------------------------------------------------------
# Graph stubs
# ---------------------------------------------------------------------------


class GridSource(PrimitiveNode):
    """A dataset source with one editable param (dirty-walk probe)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("k", ParamKind.FLOAT, 1.0)])

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    def evaluate(self, inputs: dict[str, object]) -> GridDataset:
        return grid(3, 4, 1)


class ArraySource(PrimitiveNode):
    __slots__ = ("payload",)

    def __init__(self, payload: Array, title: str | None = None) -> None:
        self.payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return self.payload


class StackSource(PrimitiveNode):
    """A `StackDataset` producer (Camera ``pos``-port tests)."""

    __slots__ = ("payload",)

    def __init__(self, payload: StackDataset, title: str | None = None) -> None:
        self.payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        return self.payload


class MeshSource(PrimitiveNode):
    """A `MeshDataset` producer (Camera ``pos``-port demotion test)."""

    __slots__ = ("payload",)

    def __init__(self, payload: MeshDataset, title: str | None = None) -> None:
        self.payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("dataset", "mesh")

    def evaluate(self, inputs: dict[str, object]) -> MeshDataset:
        return self.payload


# ---------------------------------------------------------------------------
# PlotNode: dispatch
# ---------------------------------------------------------------------------


class TestPlotDispatch:
    @pytest.mark.parametrize(
        ("sizes", "call"),
        [
            ((1, 1, 1), "add_point"),
            ((5, 1, 1), "add_1d_slice"),
            ((5, 4, 1), "add_2d_slice"),
            ((5, 4, 3), "add_3d_slice"),
        ],
    )
    def test_grid_free_axis_dispatch(self, sizes, call):
        spec = PlotNode().evaluate({"in": grid(*sizes)})
        assert isinstance(spec, RenderSpec)
        assert spec.call == call

    def test_point_and_slices_declare_dataid_only(self):
        node = PlotNode()
        node.params.set("dataid", "custom")
        for sizes in ((1, 1, 1), (5, 1, 1), (5, 4, 1)):
            spec = node.evaluate({"in": grid(*sizes)})
            assert dict(spec.args) == {"dataid": "custom"}

    def test_3d_slice_declares_axis_dataid_slice_type(self):
        node = PlotNode()
        node.params.set("axis", 2)
        node.params.set("slice_type", "splines")
        spec = node.evaluate({"in": grid(5, 4, 3)})
        assert spec.call == "add_3d_slice"
        assert dict(spec.args) == {
            "axis": 2,
            "dataid": "br [G]",
            "slice_type": "splines",
        }

    def test_slice_type_choices_are_add_3d_slice_literals(self):
        assert SLICE_TYPES == ("points", "splines", "slices")
        assert PlotNode().params["slice_type"].choices == list(SLICE_TYPES)

    def test_plot_declares_no_isovalue_row(self):
        assert "isovalue" not in PlotNode().params
        assert "isovalue" not in _PLOT_ROW_ORDER
        assert "add_contour" not in _CALL_ARGS

    @pytest.mark.parametrize("slice_type", SLICE_TYPES)
    def test_three_free_axes_always_dispatch_add_3d_slice(self, slice_type):
        node = PlotNode()
        node.params.set("slice_type", slice_type)
        spec = node.evaluate({"in": grid(5, 4, 3)})
        assert spec.call == "add_3d_slice"
        assert spec.args["slice_type"] == slice_type

    @pytest.mark.parametrize(
        ("form", "call"),
        [
            ("points", "add_points"),
            ("splines", "add_splines"),
            ("surface", "add_surface"),
        ],
    )
    def test_stack_choice_dispatch(self, form, call):
        node = PlotNode()
        node.params.set("form", form)
        assert node.evaluate({"in": stack()}).call == call

    def test_1d_stack_defaults_to_splines(self):
        # A 1-D plain stack is a trajectory: blank form renders it as
        # a connected track, not a point cloud.
        assert PlotNode().evaluate({"in": stack()}).call == "add_splines"

    def test_nd_stack_defaults_to_points(self):
        pts = u.Quantity(np.ones((3, 4)), u.R_sun)
        ang = u.Quantity(np.ones((3, 4)), u.rad)
        nd = StackDataset(
            pts, ang, ang, {"speed": u.Quantity(np.ones((3, 4)), u.km / u.s)}
        )
        assert PlotNode().evaluate({"in": nd}).call == "add_points"

    def test_fieldlines_payload_defaults_to_add_fieldlines(self):
        # `_dispatch_stack` recomputes the blank `fieldlines` checkbox's
        # default fresh from the actual payload at evaluate time
        # (mirroring `form`'s own fresh recompute) rather than
        # trusting a possibly-stale `.effective` -- so a bare evaluate
        # (no preceding refresh_domains) dispatches a FieldLines payload
        # to add_fieldlines exactly like one that was refreshed first.
        node = PlotNode()
        node.refresh_domains({"in": fieldlines()})
        spec = node.evaluate({"in": fieldlines()})
        assert spec.call == "add_fieldlines"

        assert PlotNode().evaluate({"in": fieldlines()}).call == "add_fieldlines"

    def test_plot_defaults_for_geometry_lines(self, tmp_path):
        # Integration check: a payload from the Geometry reader
        # (base/engines/geometry_file.py) dispatches through Plot
        # exactly like any other payload of that shape -- no
        # reader-specific Plot handling exists, so a rank-3 geometry
        # dataset (lines) reaches add_fieldlines and a rank-2 one
        # (points) reaches add_splines via the ordinary rules above.
        path = tmp_path / "geom.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("lines", data=np.ones((2, 4, 3)))
            f.create_dataset("pts", data=np.ones((4, 3)))

        lines_out = GeometryEngine(path, geometry="lines").call("readall")
        assert PlotNode().evaluate({"in": lines_out}).call == "add_fieldlines"

        points_out = GeometryEngine(path, geometry="pts").call("readall")
        assert PlotNode().evaluate({"in": points_out}).call == "add_splines"

    def test_fieldlines_declares_coloring_when_set(self):
        # SCHEMA § Plot relevance: an explicit fieldlines coloring masks
        # the scalar-coloring group (dataid included) the same way a
        # solid color does -- polarity coloring needs no named array.
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        spec = node.evaluate({"in": fieldlines("polarity")})
        assert dict(spec.args) == {"axis": 0, "coloring": "polarity"}

    @pytest.mark.parametrize("values", ["length", "integral"])
    def test_polarity_coloring_requires_polarity_array(self, values):
        # pyvisual rejects polarity coloring without a 1..5-valued array,
        # but only at commit time with a truncated message; the Plot node
        # fails at evaluate with the actionable one instead.  A value-less
        # payload is a separate case (below): the polarity row -- and so
        # the checkbox -- is hidden entirely, not an error condition.
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        with pytest.raises(EvaluationError, match="Line Values"):
            node.evaluate({"in": fieldlines(values)})

    def test_valueless_fieldlines_ignores_polarity_checkbox(self):
        # `fieldline_coloring` gates 'polarity' on has_values (SCHEMA §
        # Plot relevance): a value-less FieldLines payload has nothing
        # to encode polarity from, so the row is hidden and a stale
        # `polarity` checkbox is inert rather than an evaluate-time
        # error.
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        spec = node.evaluate({"in": fieldlines(None)})
        assert "coloring" not in spec.args
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines(None)})
        assert "polarity" not in node.visible_params()

    def test_solid_fieldlines_skip_polarity_check(self):
        # Solid color masks the polarity row entirely, so a stale
        # 'polarity' checkbox must not block a solid render.
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        node.params.set("color_by", "solid")
        spec = node.evaluate({"in": fieldlines()})
        assert spec.solid and "coloring" not in spec.args

    def test_surface_declares_method(self):
        node = PlotNode()
        node.params.set("form", "surface")
        spec = node.evaluate({"in": stack()})
        assert spec.args["method"] == "delaunay_2d"

    def test_missing_input_raises(self):
        with pytest.raises(EvaluationError, match="dataset"):
            PlotNode().evaluate({})

    def test_spec_carries_payload_reference(self):
        payload = grid(5, 1, 1)
        spec = PlotNode().evaluate({"in": payload})
        assert spec.data is payload  # unconverted; rtp->xyz at viewport


# ---------------------------------------------------------------------------
# PlotNode: surface (mesh form)
# ---------------------------------------------------------------------------


class TestPlotSurfaceMesh:
    def test_surface_defaults_to_mesh(self):
        spec = PlotNode().evaluate({"in": surface()})
        assert spec.call == "add_surface_mesh"

    def test_mesh_form_puts_faces_in_args(self):
        node = PlotNode()
        payload = surface()
        node.refresh_domains({"in": payload})
        spec = node.evaluate({"in": payload})
        assert spec.call == "add_surface_mesh"
        np.testing.assert_array_equal(spec.args["faces"], payload.faces)

    def test_mesh_form_declares_dataid_only(self):
        # dataid rides the scalar-coloring relevance group (SCHEMA §
        # Plot relevance): a values-bearing surface keeps it forwarded.
        node = PlotNode()
        node.params.set("dataid", "custom")
        spec = node.evaluate({"in": surface(with_values=True)})
        assert spec.args["dataid"] == "custom"
        assert set(spec.args) == {"dataid", "faces"}

    def test_mesh_form_without_values_omits_dataid(self):
        # A values-less surface has nothing for dataid to name -- it
        # drops from the relevant set (and so from args) too.
        node = PlotNode()
        node.params.set("dataid", "custom")
        spec = node.evaluate({"in": surface()})
        assert set(spec.args) == {"faces"}

    def test_explicit_points_form_still_works_on_a_surface(self):
        node = PlotNode()
        node.params.set("form", "points")
        spec = node.evaluate({"in": surface()})
        assert spec.call == "add_points"
        assert "faces" not in spec.args

    def test_mesh_form_rejects_a_plain_stack(self):
        node = PlotNode()
        node.params.set("form", "mesh")
        with pytest.raises(EvaluationError, match="dataset\\(surface\\)"):
            node.evaluate({"in": stack()})


# ---------------------------------------------------------------------------
# PlotNode: dataset(mesh)
# ---------------------------------------------------------------------------


class TestPlotDatasetMesh:
    def _mesh(self) -> MeshDataset:
        return to_mesh(grid(3, 4, 5))

    def test_dispatches_to_add_mesh_dataset(self):
        node = PlotNode()
        mesh = self._mesh()
        node.refresh_domains({"in": mesh})
        spec = node.evaluate({"in": mesh})
        assert spec.call == "add_mesh_dataset"
        assert isinstance(spec.data, MeshDataset)

    def test_coerce_inputs_is_identity(self):
        node = PlotNode()
        mesh = self._mesh()
        assert node.coerce_inputs({"in": mesh})["in"] is mesh

    def test_dataid_default_is_first_point_array(self):
        node = PlotNode()
        mesh = self._mesh()
        node.refresh_domains({"in": mesh})
        assert node.params["dataid"].effective == "br"

    def test_style_and_dataid_relevance_rows(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "mesh"),))
        mesh = self._mesh()
        node.refresh_domains({"in": mesh})
        rows = node.visible_params()
        assert "style" in rows
        assert "dataid" in rows
        # default style is surface -> surface look -> show_edges relevant
        assert "show_edges" in rows
        assert "line_width" not in rows
        assert "point_size" not in rows

    def test_wireframe_style_shows_line_width_not_show_edges_group(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "mesh"),))
        mesh = self._mesh()
        node.refresh_domains({"in": mesh})
        node.params.set("style", "wireframe")
        rows = node.visible_params()
        assert "line_width" in rows

    def test_points_style_shows_point_rows(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "mesh"),))
        mesh = self._mesh()
        node.refresh_domains({"in": mesh})
        node.params.set("style", "points")
        rows = node.visible_params()
        assert "point_size" in rows and "render_points_as_spheres" in rows

    def test_evaluate_forwards_style_and_dataid_args(self):
        node = PlotNode()
        mesh = self._mesh()
        node.refresh_domains({"in": mesh})
        spec = node.evaluate({"in": mesh})
        assert spec.args["style"] == "surface"
        assert spec.args["dataid"] == "br"

    def test_dataid_accepts_a_cell_array_as_the_color_source(self):
        # A cell array is just as legal a scalars= selection for
        # add_mesh as a point array; dataid is a freeform STR, so
        # an explicit cell-array name must forward untouched.
        node = PlotNode()
        mesh = self._mesh()
        mesh.mesh.cell_data["cell_val"] = np.arange(mesh.n_cells, dtype=float)
        node.params.set("dataid", "cell_val")
        node.refresh_domains({"in": mesh})
        spec = node.evaluate({"in": mesh})
        assert spec.args["dataid"] == "cell_val"

    def test_dataid_derived_default_is_the_first_point_array(self):
        node = PlotNode()
        mesh = self._mesh()
        mesh.mesh.cell_data["cell_val"] = np.arange(mesh.n_cells, dtype=float)
        node.refresh_domains({"in": mesh})
        assert node.params["dataid"].effective == "br"

    def test_no_values_omits_colormap_rows(self):
        # dataid is unconditionally relevant on a mesh dispatch -- blank
        # means solid; the colormap group still needs an array to color
        # by.
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "mesh"),))
        mesh_ds = to_mesh(grid(3, 4, 5, mesh=True))
        node.refresh_domains({"in": mesh_ds})
        rows = node.visible_params()
        assert "cmap" not in rows


# ---------------------------------------------------------------------------
# PlotNode: naming, passthrough, show
# ---------------------------------------------------------------------------


class TestPlotParams:
    def test_every_declared_parameter_has_doc(self):
        missing = [p.name for p in PlotNode().params if not p.doc]
        assert not missing
        assert all(len(p.doc) <= 140 for p in PlotNode().params)

    def test_dataid_defaults_from_value_name(self):
        spec = PlotNode().evaluate({"in": grid(name="rho", unit=u.g / u.cm**3)})
        assert spec.args["dataid"] == "rho [g / cm3]"

    def test_dataid_dimensionless_omits_unit(self):
        spec = PlotNode().evaluate(
            {"in": grid(name="beta", unit=u.dimensionless_unscaled)}
        )
        assert spec.args["dataid"] == "beta"

    def test_dataid_default_for_values_less_time_stack(self):
        # A stack with no value arrays but a time scale
        # is colorable by time -- the default dataid names it, and
        # the render is not forced solid.
        pts = u.Quantity(np.linspace(1.0, 2.0, 4), u.R_sun)
        ang = u.Quantity(np.linspace(0.1, 0.4, 4), u.rad)
        timed = StackDataset(pts, ang, ang, time=u.Quantity(np.arange(4.0), u.day))
        spec = PlotNode().evaluate({"in": timed})
        assert spec.args["dataid"] == "time [d]"
        assert spec.solid is False

    def test_dataid_blank_for_values_less_timeless_stack(self):
        pts = u.Quantity(np.linspace(1.0, 2.0, 4), u.R_sun)
        ang = u.Quantity(np.linspace(0.1, 0.4, 4), u.rad)
        bare = StackDataset(pts, ang, ang)
        spec = PlotNode().evaluate({"in": bare})
        assert "dataid" not in spec.args
        assert spec.solid is False  # has_values False -- moot, no data either way

    def test_refresh_domains_seeds_dataid_param(self):
        # refresh_domains seeds through set_derived (never
        # .value) -- the seeded default shows via .effective while the
        # user's own value stays blank.
        node = PlotNode()
        node.refresh_domains({"in": stack(name="flow_speed")})
        assert node.params["dataid"].is_blank
        assert node.params["dataid"].effective == "flow_speed [km / s]"

    def test_refresh_domains_keeps_user_dataid(self):
        node = PlotNode()
        node.params.set("dataid", "mine")
        node.refresh_domains({"in": stack()})
        assert node.params["dataid"].value == "mine"

    def test_refresh_domains_seeds_fieldlines_form(self):
        node = PlotNode()
        node.refresh_domains({"in": fieldlines()})
        assert node.params["form"].is_blank
        assert node.params["form"].effective == "splines"
        assert node.params["fieldlines"].is_blank
        assert node.params["fieldlines"].effective is True

    def test_refresh_domains_seeds_trajectory_form(self):
        node = PlotNode()
        node.refresh_domains({"in": stack()})
        assert node.params["form"].is_blank
        assert node.params["form"].effective == "splines"

    def test_refresh_domains_keeps_user_form(self):
        node = PlotNode()
        node.params.set("form", "points")
        node.refresh_domains({"in": stack()})
        assert node.params["form"].value == "points"

    def test_refresh_domains_rewire_does_not_stick(self):
        # refresh_domains must never *set* the form value, or a rewire
        # to a different payload family would keep the stale seeded
        # value and evaluate would raise ("the 'mesh' Stack Form
        # requires a dataset(surface) input").  Seeding
        # through set_derived (presentation only) means an unconnected
        # form free-floats onto the new payload's own default instead.
        node = PlotNode()
        node.refresh_domains({"in": surface()})
        assert node.params["form"].effective == "mesh"
        spec = node.evaluate({"in": fieldlines()})
        assert spec.call == "add_fieldlines"

    def test_mesh_grid_omits_dataid(self):
        spec = PlotNode().evaluate({"in": grid(5, 1, 1, mesh=True)})
        assert "dataid" not in spec.args

    def test_render_options_are_declared(self):
        # C1: the former "Advanced" passthrough keywords are now plain
        # declared rows -- Plot has no passthrough layer at all.
        settings = get_settings()
        node = PlotNode()
        assert node.params.passthrough == ()
        declared = {p.name for p in node.params.declared}
        assert {
            "color",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "show_edges",
            "line_width",
            "render_lines_as_tubes",
            "point_size",
            "render_points_as_spheres",
        } <= declared
        assert node.params["opacity"].value == settings.get("render.opacity")
        for name in ("line_width", "point_size", "clim", "color"):
            assert node.params[name].is_blank, name

    def test_color_by_declared_right_before_dataid(self):
        node = PlotNode()
        declared = list(node.params.declared)
        names = [p.name for p in declared]
        assert names.index("color_by") == names.index("dataid") - 1
        color_by = node.params["color_by"]
        assert color_by.kind is ParamKind.CHOICE
        assert color_by.choices == ["values", "solid", "rgba"]
        assert color_by.value == "values"
        assert color_by.label == "Color by"

    def test_cmap_blank_omits_key(self):
        node = PlotNode()
        node.params.set("cmap", None)
        spec = node.evaluate({"in": stack()})
        assert "cmap" not in spec.passthrough

    def test_reverse_composes_the_r_suffix(self):
        node = PlotNode()
        node.params.set("cmap", "viridis")
        node.params.set("reverse", True)
        spec = node.evaluate({"in": stack()})
        assert spec.passthrough["cmap"] == "viridis_r"

    def test_points_not_spheres_by_default(self):
        # pyvisual's POINTS_KWARGS defaults render_points_as_spheres to
        # True; the declared default (False) forwards to override it
        # whenever the point-look group is relevant (add_points here).
        node = PlotNode()
        node.params.set("form", "points")
        spec = node.evaluate({"in": stack()})
        assert spec.passthrough["render_points_as_spheres"] is False

    def test_points_as_spheres_opt_in(self):
        node = PlotNode()
        node.params.set("form", "points")
        node.params.set("render_points_as_spheres", True)
        spec = node.evaluate({"in": stack()})
        assert spec.passthrough["render_points_as_spheres"] is True

    def test_lines_not_tubes_by_default(self):
        # pyvisual's SPLINES_KWARGS defaults render_lines_as_tubes to
        # True; the declared default (False) forwards to override it
        # whenever the line-look group is relevant (add_splines here).
        node = PlotNode()
        node.params.set("form", "splines")
        spec = node.evaluate({"in": stack()})
        assert spec.call == "add_splines"
        assert spec.passthrough["render_lines_as_tubes"] is False

    def test_lines_as_tubes_opt_in(self):
        node = PlotNode()
        node.params.set("form", "splines")
        node.params.set("render_lines_as_tubes", True)
        spec = node.evaluate({"in": stack()})
        assert spec.passthrough["render_lines_as_tubes"] is True

    def test_tubes_row_only_for_line_looks(self):
        node = PlotNode()
        node.params.set("form", "points")
        node.params.set("render_lines_as_tubes", True)
        spec = node.evaluate({"in": stack()})
        assert spec.call == "add_points"
        assert "render_lines_as_tubes" not in spec.passthrough
        # A surface with edges shown is a line look too (edge tubes).
        node = PlotNode()
        node.params.set("form", "surface")
        node.params.set("render_lines_as_tubes", True)
        spec = node.evaluate({"in": _nd_stack()})
        assert "render_lines_as_tubes" not in spec.passthrough
        node.params.set("show_edges", True)
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.passthrough["render_lines_as_tubes"] is True

    def test_show_toggle_drives_visible(self):
        node = PlotNode()
        assert node.visible is True
        node.params.set("show", False)
        assert node.visible is False
        assert node.evaluate({"in": stack()}).visible is False

    def test_spec_mappings_read_only(self):
        spec = PlotNode().evaluate({"in": stack()})
        with pytest.raises(TypeError):
            spec.args["dataid"] = "x"  # type: ignore[index]


# ---------------------------------------------------------------------------
# PlotNode: relevance (C3, SCHEMA § Plot relevance)
# ---------------------------------------------------------------------------


class TestPlotRelevance:
    def test_unknown_input_shows_every_row(self):
        assert PlotNode().visible_params() is None

    def test_mixed_kind_input_shows_every_row(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"), Kind("dataset", "stack")))
        assert node.visible_params() is None

    def test_non_dataset_currency_shows_every_row(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("primitive", "array"),))
        assert node.visible_params() is None

    def test_grid_with_no_hint_shows_axis_and_slice_type(self):
        # Unknown n_free is treated as 3 (SCHEMA § Plot relevance): the
        # default slice_type "points" also classifies as a point-look
        # add_3d_slice, so point_size/render_points_as_spheres show too.
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "axis",
            "slice_type",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "point_size",
            "render_points_as_spheres",
        )

    def test_grid_with_small_hint_drops_axis_and_slice_type(self):
        # add_1d_slice is a "line look" call: line_width shows instead
        # of the point-look rows.
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        node.refresh_domains({"in": grid(5, 1, 1)})  # n_free == 1
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "line_width",
            "render_lines_as_tubes",
        )

    def test_grid_with_three_free_axes_shows_axis_and_slice_type(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        node.refresh_domains({"in": grid(5, 4, 3)})  # n_free == 3
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "axis",
            "slice_type",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "point_size",
            "render_points_as_spheres",
        )

    def test_stack_shows_axis_but_not_coloring_or_method_by_default(self):
        # add_points is a "point look" call.
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "form",
            "axis",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "point_size",
            "render_points_as_spheres",
        )

    def test_stack_fieldlines_form_adds_coloring(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.params.set("form", "splines")
        node.params.set("fieldlines", True)
        rows = node.visible_params()
        assert "fieldlines" in rows
        assert "polarity" in rows
        assert "random" not in rows
        assert rows == (
            "show",
            "color_by",
            "dataid",
            "form",
            "fieldlines",
            "axis",
            "polarity",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "line_width",
            "render_lines_as_tubes",
        )

    def test_polarity_on_keeps_show_scalar_bar_row(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines("polarity")})
        node.params.set("form", "splines")
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        rows = node.visible_params()
        assert "show_scalar_bar" in rows
        assert "cmap" not in rows

    def test_stack_derived_fieldlines_form_also_adds_coloring(self):
        # form and fieldlines are both blank, but their *derived*
        # defaults are splines/True (refresh_domains seeding, effective
        # picks them up).
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines()})
        assert node.params["form"].value is None
        assert node.params["fieldlines"].value is None
        rows = node.visible_params()
        assert "fieldlines" in rows
        assert "polarity" in rows
        assert "random" not in rows
        assert rows == (
            "show",
            "color_by",
            "dataid",
            "form",
            "fieldlines",
            "axis",
            "polarity",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "line_width",
            "render_lines_as_tubes",
        )

    def test_stack_surface_form_adds_method(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.params.set("form", "surface")
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "form",
            "axis",
            "method",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "show_edges",
        )

    def test_surface_kind_shows_form_but_not_axis(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "surface"),))
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "form",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "show_edges",
        )

    def test_other_port_is_ignored(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        node.on_input_kinds("other", (Kind("dataset", "stack"),))
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "axis",
            "slice_type",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "point_size",
            "render_points_as_spheres",
        )

    def test_kinds_change_resets_the_hint(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        node.refresh_domains({"in": grid(5, 1, 1)})  # n_free == 1: hint set
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "line_width",
            "render_lines_as_tubes",
        )
        # A rewire to a different producer's kind must drop the stale
        # hint -- otherwise the old (small-grid) shortcut would keep
        # applying to the new, unrelated input.
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        assert node.visible_params() == (
            "show",
            "color_by",
            "dataid",
            "axis",
            "slice_type",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "point_size",
            "render_points_as_spheres",
        )


# ---------------------------------------------------------------------------
# PlotNode: render-option forwarding (plot_relevant_rows, SCHEMA § Plot
# relevance) -- a row hidden by relevance is not forwarded either.
# ---------------------------------------------------------------------------


def _nd_stack(name: str = "speed") -> StackDataset:
    """A non-1-D stack, whose blank ``form`` therefore defaults to
    ``'points'`` (:func:`_default_form`) -- unlike the module-level
    :func:`stack` helper (1-D, defaults to ``'splines'``)."""
    pts = u.Quantity(np.ones((3, 4)), u.R_sun)
    ang = u.Quantity(np.ones((3, 4)), u.rad)
    return StackDataset(pts, ang, ang, {name: u.Quantity(np.ones((3, 4)), u.km / u.s)})


def _big_stack(n_lines: int, n_points: int, *, nan_from: int | None = None) -> StackDataset:
    """An ``(n_lines, n_points)`` stack; columns from ``nan_from`` on
    are NaN-padded like a Tracer's shorter traces."""
    r = np.ones((n_lines, n_points))
    ang = np.linspace(0.1, 1.0, n_points)[None, :].repeat(n_lines, axis=0)
    if nan_from is not None:
        r[:, nan_from:] = np.nan
        ang = ang.copy()
        ang[:, nan_from:] = np.nan
    return StackDataset(
        u.Quantity(r, u.R_sun),
        u.Quantity(ang, u.rad),
        u.Quantity(ang, u.rad),
        {"speed": u.Quantity(np.ones((n_lines, n_points)), u.km / u.s)},
    )


class TestSurfacePointLimit:
    """The surface form refuses stacks VTK's Delaunay triangulation
    would take tens of seconds on, instead of freezing the window."""

    def test_counts_only_finite_points(self):
        from _pva.base.nodes.leaves import surface_point_count

        assert surface_point_count(_big_stack(2, 10)) == 20
        assert surface_point_count(_big_stack(2, 10, nan_from=4)) == 8

    def test_over_the_limit_is_refused_with_the_count(self):
        from _pva.base.nodes.leaves import SURFACE_POINT_LIMIT

        node = PlotNode()
        node.params.set("form", "surface")
        with pytest.raises(EvaluationError, match=f"{SURFACE_POINT_LIMIT:,}") as info:
            node.evaluate({"in": _big_stack(2, SURFACE_POINT_LIMIT // 2 + 1)})
        assert f"{SURFACE_POINT_LIMIT + 2:,}" in str(info.value)
        assert "Downsample" in str(info.value)

    def test_nan_padding_does_not_count(self):
        from _pva.base.nodes.leaves import SURFACE_POINT_LIMIT

        node = PlotNode()
        node.params.set("form", "surface")
        n = SURFACE_POINT_LIMIT // 2 + 1
        spec = node.evaluate({"in": _big_stack(2, n, nan_from=n // 2)})
        assert spec.call == "add_surface"

    def test_at_the_limit_passes(self):
        from _pva.base.nodes.leaves import SURFACE_POINT_LIMIT

        node = PlotNode()
        node.params.set("form", "surface")
        spec = node.evaluate({"in": _big_stack(2, SURFACE_POINT_LIMIT // 2)})
        assert spec.call == "add_surface"

    def test_other_forms_are_not_limited(self):
        from _pva.base.nodes.leaves import SURFACE_POINT_LIMIT

        node = PlotNode()
        node.params.set("form", "splines")
        spec = node.evaluate({"in": _big_stack(2, SURFACE_POINT_LIMIT)})
        assert spec.call == "add_splines"


class TestPlotRenderOptionForwarding:
    def test_default_stack_forwards_relevant_render_kwargs(self):
        node = PlotNode()
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.call == "add_points"
        assert dict(spec.passthrough) == {
            "cmap": "viridis",
            "opacity": 1.0,
            "log_scale": False,
            "show_scalar_bar": True,
            "render_points_as_spheres": False,
        }
        assert "point_size" not in spec.passthrough  # relevant but blank
        assert "show_edges" not in spec.passthrough
        assert "line_width" not in spec.passthrough

    def test_solid_color_forwards_and_drops_colormap_rows(self):
        # A solid color must be requested explicitly through color_by
        # (SCHEMA § Plot relevance): this is the one way a solid color
        # reliably beats pyvista's own scalars-first rule on a surface
        # or native mesh (RenderSpec.solid, honored at the viewport
        # boundary -- see test_viewport.py).
        node = PlotNode()
        node.params.set("color_by", "solid")
        node.params.set("color", "#ff0000")
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.solid is True
        assert spec.passthrough["color"] == "#ff0000"
        for name in ("cmap", "clim", "log_scale", "show_scalar_bar"):
            assert name not in spec.passthrough, name
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        visible = node.visible_params()
        assert "color_by" in visible
        for name in (
            "cmap",
            "reverse",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "dataid",
        ):
            assert name not in visible, name

    def test_values_mode_with_color_set_drops_color_and_stays_not_solid(self):
        # Setting a solid color alone no longer implies solid mode --
        # color_by defaults to 'values', so a set-but-irrelevant color
        # is neither shown nor forwarded.
        node = PlotNode()
        node.params.set("color", "#ff0000")
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.solid is False
        assert "color" not in spec.passthrough
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        assert "color" not in node.visible_params()

    def test_opacity_transfer_function_name_forwards_as_str(self):
        node = PlotNode()
        node.params.set("opacity", "linear")
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.passthrough["opacity"] == "linear"

    def test_blank_line_width_omitted(self):
        node = PlotNode()
        spec = node.evaluate({"in": stack()})  # 1-D: defaults to splines
        assert spec.call == "add_splines"
        assert "line_width" not in spec.passthrough

    def test_line_width_forwards_when_set(self):
        node = PlotNode()
        node.params.set("line_width", 2.0)
        spec = node.evaluate({"in": stack()})
        assert spec.passthrough["line_width"] == 2.0

    def test_polarity_coloring_drops_colormap_rows(self):
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        spec = node.evaluate({"in": fieldlines("polarity")})
        assert "show_scalar_bar" in spec.passthrough
        for name in ("cmap", "clim", "log_scale"):
            assert name not in spec.passthrough, name

    def test_polarity_show_scalar_bar_false_forwards(self):
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("polarity", True)
        node.params.set("show_scalar_bar", False)
        spec = node.evaluate({"in": fieldlines("polarity")})
        assert spec.passthrough["show_scalar_bar"] is False

    def test_mesh_variant_grid_hides_scalar_rows(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        mesh_grid = grid(5, 4, 3, mesh=True)
        node.refresh_domains({"in": mesh_grid})
        visible = node.visible_params()
        for name in (
            "dataid",
            "cmap",
            "reverse",
            "clim",
            "log_scale",
            "show_scalar_bar",
        ):
            assert name not in visible, name
        # has_values False: color_by has nothing to switch between, so
        # it hides; color takes its place (today's behavior).
        assert "color_by" not in visible
        assert "color" in visible
        spec = node.evaluate({"in": mesh_grid})
        assert "cmap" not in spec.passthrough

    def test_show_edges_only_for_surface_calls(self):
        node = PlotNode()
        spec = node.evaluate({"in": stack()})  # splines: no show_edges
        assert spec.call == "add_splines"
        assert "show_edges" not in spec.passthrough

        node = PlotNode()
        node.params.set("form", "surface")
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.call == "add_surface"
        assert spec.passthrough["show_edges"] is False
        assert "line_width" not in spec.passthrough  # show_edges is off

        node.params.set("show_edges", True)
        node.params.set("line_width", 3.0)
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.passthrough["show_edges"] is True
        assert spec.passthrough["line_width"] == 3.0

    def test_point_rows_only_for_point_calls(self):
        node = PlotNode()
        node.params.set("form", "points")
        node.params.set("render_points_as_spheres", True)
        spec = node.evaluate({"in": stack()})
        assert spec.call == "add_points"
        assert spec.passthrough["render_points_as_spheres"] is True

        for form in ("splines", "surface"):
            node = PlotNode()
            node.params.set("form", form)
            node.params.set("render_points_as_spheres", True)
            spec = node.evaluate({"in": _nd_stack()})
            assert "render_points_as_spheres" not in spec.passthrough, form
            assert "point_size" not in spec.passthrough, form

    def test_lines_only_mesh_shows_line_look_not_show_edges(self):
        rows = plot_relevant_rows("add_mesh_dataset", lines_only=True)
        assert "line_width" in rows
        assert "render_lines_as_tubes" in rows
        assert "show_edges" not in rows
        default = plot_relevant_rows("add_mesh_dataset")
        assert "show_edges" in default
        assert "line_width" not in default

    def test_relevance_table_is_pure(self):
        assert plot_relevant_rows(None) == tuple(
            p.name for p in PlotNode().params.declared
        )
        # A few direct table probes.
        assert plot_relevant_rows("add_point") == (
            "show",
            "color_by",
            "dataid",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "point_size",
            "render_points_as_spheres",
        )
        assert plot_relevant_rows("add_fieldlines", coloring="polarity") == (
            "show",
            "color_by",
            "form",
            "fieldlines",
            "axis",
            "polarity",
            "opacity",
            "show_scalar_bar",
            "line_width",
            "render_lines_as_tubes",
        )
        assert plot_relevant_rows("add_surface_mesh", form="mesh") == (
            "show",
            "color_by",
            "dataid",
            "form",
            "cmap",
            "reverse",
            "opacity",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "show_edges",
        )

    def test_solid_flag_relevance(self):
        # SCHEMA § Plot relevance: `solid` makes the values/solid choice
        # explicit -- direct plot_relevant_rows probes for the required
        # cases test_relevance_table_is_pure above doesn't already cover.
        scalar_group = (
            "dataid",
            "cmap",
            "reverse",
            "clim",
            "log_scale",
            "show_scalar_bar",
        )

        solid_point = plot_relevant_rows("add_point", solid=True)
        assert "color" in solid_point
        assert not set(scalar_group) & set(solid_point)
        assert "color_by" in solid_point  # present since has_values

        values_point = plot_relevant_rows("add_point", solid=False)
        assert set(scalar_group) <= set(values_point)
        assert "color" not in values_point

        no_values = plot_relevant_rows("add_point", has_values=False)
        assert "color" in no_values
        assert "color_by" not in no_values

        mesh_solid = plot_relevant_rows("add_mesh_dataset", solid=True)
        assert "dataid" not in mesh_solid

        fieldlines_solid = plot_relevant_rows("add_fieldlines", solid=True)
        assert "polarity" not in fieldlines_solid
        assert "random" in fieldlines_solid

    def test_opacity_names_are_accepted_by_pyvista(self):
        pv = pytest.importorskip("pyvista")
        for name in OPACITY_TRANSFER_FUNCTIONS:
            pv.opacity_transfer_function(name, 256)


# ---------------------------------------------------------------------------
# PlotNode: fieldlines checkbox
# ---------------------------------------------------------------------------


class TestFieldlinesCheckbox:
    def test_stack_forms_have_no_fieldlines(self):
        assert "fieldlines" not in STACK_FORMS
        assert PlotNode().params["form"].choices == list(STACK_FORMS)

    def test_fieldlines_checkbox_visible_for_splines_only(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.params.set("form", "splines")
        assert "fieldlines" in node.visible_params()
        node.params.set("form", "points")
        assert "fieldlines" not in node.visible_params()

    def test_fieldlines_unchecked_renders_plain_splines(self):
        node = PlotNode()
        node.refresh_domains({"in": fieldlines()})
        node.params.set("fieldlines", False)
        spec = node.evaluate({"in": fieldlines()})
        assert spec.call == "add_splines"
        assert "coloring" not in spec.args

    def test_polarity_row_only_with_values_and_not_solid(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.params.set("form", "splines")
        node.params.set("fieldlines", True)
        assert "polarity" in node.visible_params()
        node.params.set("color_by", "solid")
        assert "polarity" not in node.visible_params()
        node.params.set("color_by", "values")
        node.refresh_domains({"in": fieldlines(None)})  # value-less
        assert "polarity" not in node.visible_params()

    def test_random_row_only_when_solid_or_valueless(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.params.set("form", "splines")
        node.params.set("fieldlines", True)
        assert "random" not in node.visible_params()
        node.params.set("color_by", "solid")
        assert "random" in node.visible_params()
        node.params.set("color_by", "values")
        node.refresh_domains({"in": fieldlines(None)})  # value-less
        assert "random" in node.visible_params()

    def test_random_coloring_forwards_and_hides_color(self):
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("color_by", "solid")
        node.params.set("random", True)
        spec = node.evaluate({"in": fieldlines()})
        assert spec.args["coloring"] == "random"
        assert spec.solid is True
        assert "color" not in spec.passthrough
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines()})
        assert "color" not in node.visible_params()

    def test_random_off_solid_keeps_color(self):
        node = PlotNode()
        node.params.set("fieldlines", True)
        node.params.set("color_by", "solid")
        spec = node.evaluate({"in": fieldlines()})
        assert "coloring" not in spec.args
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines()})
        assert "color" in node.visible_params()

    def test_polarity_and_random_never_both_relevant(self):
        for color_by in ("values", "solid"):
            for has_values in (True, False):
                solid = has_values and color_by == "solid"
                rows = plot_relevant_rows(
                    "add_fieldlines", form="splines", has_values=has_values, solid=solid
                )
                assert not ({"polarity", "random"} <= set(rows)), (color_by, has_values)

    def test_fieldline_coloring_helper(self):
        cases = [
            # (color_by, has_values, polarity, random, expected)
            ("values", True, True, False, "polarity"),
            ("values", True, False, False, None),
            ("values", True, False, True, None),
            ("solid", True, True, True, "random"),
            ("solid", True, True, False, None),
            ("values", False, True, False, None),
            ("values", False, False, True, "random"),
            ("solid", False, False, True, "random"),
        ]
        for color_by, has_values, polarity, random, expected in cases:
            node = PlotNode()
            node.params.set("color_by", color_by)
            node.params.set("polarity", polarity)
            node.params.set("random", random)
            got = fieldline_coloring(node.params, has_values=has_values)
            assert got == expected, (color_by, has_values, polarity, random)

    def test_stale_polarity_checkbox_inert_without_fieldlines(self):
        # Inspector fix: the actionable polarity-array error must only
        # fire on an actual add_fieldlines dispatch -- a stale
        # `polarity` checkbox (left True from an earlier payload) must
        # not block an unrelated render, even though `fieldline_coloring`
        # itself does not know about `call`.
        node = PlotNode()
        node.params.set("fieldlines", False)
        node.params.set("polarity", True)
        spec = node.evaluate({"in": fieldlines("length")})
        assert spec.call == "add_splines"
        assert "coloring" not in spec.args

        node = PlotNode()
        node.params.set("polarity", True)
        spec = node.evaluate({"in": grid(5, 4, 3)})
        assert "coloring" not in spec.args


# ---------------------------------------------------------------------------
# PlotNode: rgba coloring (color_by = 'rgba')
# ---------------------------------------------------------------------------


class TestRenderCounts:
    """Pure ``render_counts`` unit tests against manually-derived counts
    (Verified facts) -- the real-pyvisual cross-check lives in
    ``test_viewport.py``."""

    def test_add_point(self):
        assert render_counts("add_point", grid(1, 1, 1), axis=0, slice_type=None) == (
            1,
            1,
        )

    def test_add_1d_slice(self):
        assert render_counts(
            "add_1d_slice", grid(5, 1, 1), axis=0, slice_type=None
        ) == (5, 1)

    def test_add_2d_slice(self):
        assert render_counts(
            "add_2d_slice", grid(1, 3, 4), axis=0, slice_type=None
        ) == (12, 6)

    @pytest.mark.parametrize(("axis", "cells"), [(0, 12), (1, 8), (2, 6)])
    def test_add_3d_slice_splines(self, axis, cells):
        assert render_counts(
            "add_3d_slice", grid(2, 3, 4), axis=axis, slice_type="splines"
        ) == (24, cells)

    @pytest.mark.parametrize(("axis", "cells"), [(0, 12), (1, 9), (2, 8)])
    def test_add_3d_slice_slices(self, axis, cells):
        assert render_counts(
            "add_3d_slice", grid(2, 3, 4), axis=axis, slice_type="slices"
        ) == (24, cells)

    def test_add_3d_slice_points(self):
        assert render_counts(
            "add_3d_slice", grid(2, 3, 4), axis=0, slice_type="points"
        ) == (24, 24)

    def test_add_points(self):
        assert render_counts("add_points", stack(), axis=0, slice_type=None) == (4, 4)

    @pytest.mark.parametrize(("axis", "cells"), [(0, 3), (1, 2)])
    def test_splines_axis_grouping(self, axis, cells):
        pts = u.Quantity(np.ones((2, 3)), u.R_sun)
        ds = StackDataset(pts, pts, pts)
        assert render_counts("add_splines", ds, axis=axis, slice_type=None) == (
            6,
            cells,
        )

    @pytest.mark.parametrize(("axis", "cells"), [(0, 3), (1, 2)])
    def test_fieldlines_axis_grouping(self, axis, cells):
        fl = fieldlines()  # (2, 5)
        # (M, N) = (2, 5): axis=0 groups by M (5 cells), axis=1 by N
        # (2 cells) -- the "one cell per line" convention (axis=1).
        counts = render_counts("add_fieldlines", fl, axis=axis, slice_type=None)
        assert counts == (10, 5 if axis == 0 else 2)

    def test_add_surface_mesh(self):
        assert render_counts(
            "add_surface_mesh", surface(), axis=0, slice_type=None
        ) == (4, 2)

    def test_add_mesh_dataset(self):
        mesh = to_mesh(grid(3, 4, 5))
        assert render_counts("add_mesh_dataset", mesh, axis=0, slice_type=None) == (
            mesh.n_points,
            mesh.n_cells,
        )

    def test_add_surface_refused(self):
        assert render_counts("add_surface", stack(), axis=0, slice_type=None) is None

    def test_add_volume_dataset_returns_none(self):
        assert (
            render_counts("add_volume_dataset", volume(), axis=0, slice_type=None)
            is None
        )

    @pytest.mark.parametrize("call", ["add_points", "add_splines", "add_fieldlines"])
    def test_stack_calls_reject_an_out_of_range_axis(self, call):
        # add_points now also cares about axis
        # (it feeds reorder_point_rows), so it must validate too, not
        # just add_splines/add_fieldlines.
        pts = u.Quantity(np.ones((2, 3)), u.R_sun)
        ds = StackDataset(pts, pts, pts)
        with pytest.raises((IndexError, ValueError)):
            render_counts(call, ds, axis=2, slice_type=None)

    def test_2d_slice_requires_exactly_two_free_axes(self):
        with pytest.raises(ValueError, match="add_2d_slice"):
            render_counts("add_2d_slice", grid(2, 3, 4), axis=0, slice_type=None)


class TestReorderPointRows:
    def test_matches_manual_moveaxis(self):
        rows = np.arange(2 * 5 * 4, dtype=float).reshape(10, 4)
        result = reorder_point_rows(rows, (2, 5), 1)
        expected = np.moveaxis(rows.reshape(2, 5, 4), 1, 0).reshape(-1, 4)
        np.testing.assert_array_equal(result, expected)

    def test_axis_zero_is_identity(self):
        rows = np.arange(2 * 5 * 4, dtype=float).reshape(10, 4)
        result = reorder_point_rows(rows, (2, 5), 0)
        np.testing.assert_array_equal(result, rows)


class TestColorsRows:
    def test_array_three_columns_gets_solid_alpha(self):
        arr = Array(np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))
        rows, has_alpha = colors_rows(arr)
        assert rows.shape == (2, 4)
        assert has_alpha is False
        np.testing.assert_allclose(rows[:, 3], 1.0)
        np.testing.assert_allclose(rows[:, :3], arr.quantity.value)

    def test_array_four_columns_has_alpha(self):
        arr = Array(np.array([[0.1, 0.2, 0.3, 0.5]]))
        rows, has_alpha = colors_rows(arr)
        assert has_alpha is True
        np.testing.assert_allclose(rows[0], [0.1, 0.2, 0.3, 0.5])

    def test_ndim_above_two_flattens_c_order(self):
        arr = Array(np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3) / 100.0)
        rows, has_alpha = colors_rows(arr)
        assert rows.shape == (6, 4)
        assert has_alpha is False

    def test_uint8_divides_by_255(self):
        arr = Array(np.array([[255, 128, 0]], dtype=np.uint8))
        rows, _has_alpha = colors_rows(arr)
        np.testing.assert_allclose(rows[0][:3], [1.0, 128 / 255, 0.0])

    def test_stack_with_alpha(self):
        n = 3
        pt = u.Quantity(np.ones(n), u.R_sun)
        vals = {name: u.Quantity(np.full(n, 0.5), u.one) for name in "rgb"}
        vals["a"] = u.Quantity(np.full(n, 0.25), u.one)
        ds = StackDataset(pt, pt, pt, vals)
        rows, has_alpha = colors_rows(ds)
        assert has_alpha is True
        np.testing.assert_allclose(rows[:, 3], 0.25)

    def test_stack_uppercase_channel_names(self):
        n = 3
        pt = u.Quantity(np.ones(n), u.R_sun)
        vals = {
            "R": u.Quantity(np.full(n, 0.2), u.one),
            "G": u.Quantity(np.full(n, 0.4), u.one),
            "B": u.Quantity(np.full(n, 0.6), u.one),
        }
        ds = StackDataset(pt, pt, pt, vals)
        rows, has_alpha = colors_rows(ds)
        assert has_alpha is False
        np.testing.assert_allclose(rows[0], [0.2, 0.4, 0.6, 1.0])

    def test_stack_full_channel_names_with_alpha(self):
        n = 2
        pt = u.Quantity(np.ones(n), u.R_sun)
        vals = {
            "Red": u.Quantity(np.full(n, 0.1), u.one),
            "green": u.Quantity(np.full(n, 0.3), u.one),
            "BLUE": u.Quantity(np.full(n, 0.5), u.one),
            "Alpha": u.Quantity(np.full(n, 0.7), u.one),
        }
        ds = StackDataset(pt, pt, pt, vals)
        rows, has_alpha = colors_rows(ds)
        assert has_alpha is True
        np.testing.assert_allclose(rows[1], [0.1, 0.3, 0.5, 0.7])

    def test_stack_channel_named_twice_errors(self):
        n = 2
        pt = u.Quantity(np.ones(n), u.R_sun)
        vals = {
            "r": u.Quantity(np.ones(n), u.one),
            "red": u.Quantity(np.ones(n), u.one),
            "g": u.Quantity(np.ones(n), u.one),
            "b": u.Quantity(np.ones(n), u.one),
        }
        ds = StackDataset(pt, pt, pt, vals)
        with pytest.raises(EvaluationError, match="more than once.*r, red"):
            colors_rows(ds)

    def test_stack_missing_g_errors(self):
        n = 3
        pt = u.Quantity(np.ones(n), u.R_sun)
        vals = {
            "r": u.Quantity(np.ones(n), u.one),
            "b": u.Quantity(np.ones(n), u.one),
        }
        ds = StackDataset(pt, pt, pt, vals)
        with pytest.raises(EvaluationError, match="g"):
            colors_rows(ds)

    def test_grid_payload_errors(self):
        with pytest.raises(EvaluationError):
            colors_rows(grid(2, 2, 2))

    def test_1d_array_errors(self):
        with pytest.raises(EvaluationError, match="trailing"):
            colors_rows(Array(np.array([0.1, 0.2, 0.3])))

    def test_out_of_range_names_max(self):
        arr = Array(np.array([[0.1, 0.2, 1.5]]))
        with pytest.raises(EvaluationError, match="1.5"):
            colors_rows(arr)

    def test_non_finite_errors(self):
        arr = Array(np.array([[0.1, 0.2, np.nan]]))
        with pytest.raises(EvaluationError, match="finite"):
            colors_rows(arr)


def _ramp(name: str = "ramp") -> OpacityFunction:
    return OpacityFunction(name, ((0.0, 0.0), (1.0, 1.0)), "linear")


def _long_stack(n: int) -> StackDataset:
    pts = u.Quantity(np.linspace(1.0, 2.0, n), u.R_sun)
    ang = u.Quantity(np.linspace(0.1, 0.4, n), u.rad)
    return StackDataset(pts, ang, ang, {"v": u.Quantity(np.arange(float(n)), u.G)})


class TestPlotWiredDrivePorts:
    """A connected drive port disables its row for editing yet must
    still forward (SCHEMA § parameter ports) -- the Plot's own
    relevance filters admit a wired row like ``ParameterSet.forwarded``
    does."""

    @staticmethod
    def _wire(node: PlotNode, name: str, value) -> None:
        node.params.disable((name,))
        node.params[name].set_wired(value)

    def test_wired_axis_and_clim_reach_the_spec_through_the_graph(self):
        from _pva.base.nodes.primitives import IntegerNode, IntegerRangeNode

        class _Grid(LeafNode):
            __slots__ = ()
            type_name = "Grid Source"

            def declare_ports(self):
                return ()

            def output_kind(self):
                return Kind("dataset", "grid")

            def evaluate(self, inputs):
                return _valued_grid(np.arange(24.0), shape=(2, 3, 4))

        graph = Graph()
        src, plot, axis, clim = _Grid(), PlotNode(), IntegerNode(), IntegerRangeNode()
        for node in (src, plot, axis, clim):
            graph.add_node(node)
        graph.connect(src.id, plot.id, "in")
        assert graph.expose_port(plot.id, "axis")
        assert graph.expose_port(plot.id, "clim")
        graph.connect(axis.id, plot.id, "axis")
        graph.connect(clim.id, plot.id, "clim")
        axis.params.set("value", 1)
        clim.params.set("value", (2, 7))
        specs: dict[int, object] = {}
        result = graph.evaluate([plot.id], on_payload=specs.__setitem__)
        assert not result.failed
        spec = specs[plot.id]
        assert spec.args["axis"] == 1
        assert spec.passthrough["clim"] == (2.0, 7.0)
        # Editing a driver re-dirties the Plot and the new values forward.
        axis.params.set("value", 2)
        clim.params.set("value", (3, 9))
        assert plot.dirty
        graph.evaluate([plot.id], on_payload=specs.__setitem__)
        spec = specs[plot.id]
        assert spec.args["axis"] == 2
        assert spec.passthrough["clim"] == (3.0, 9.0)

    def test_wired_point_size_and_line_width_forward(self):
        node = PlotNode()
        self._wire(node, "point_size", 7.0)
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.passthrough["point_size"] == 7.0
        node = PlotNode()
        node.params.set("form", "splines")
        self._wire(node, "line_width", 3.0)
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.passthrough["line_width"] == 3.0

    def test_wired_clim_windows_a_solid_opacity_function(self):
        set_library(OpacityFunctions([_ramp()], autosave=False))
        node = PlotNode()
        node.params.set("opacity", "@ramp")
        node.params.set("color_by", "solid")
        node.params.set("color", "#ff8000")
        self._wire(node, "clim", (2.0, 6.0))
        spec = node.evaluate({"in": _valued_grid(np.arange(12.0))})
        alpha = spec.colors[:, 3]
        np.testing.assert_allclose(alpha[:3], 0.0, atol=1e-6)
        np.testing.assert_allclose(alpha[6:], 1.0, atol=1e-6)
        np.testing.assert_allclose(alpha[4], 0.5, atol=1e-6)


class TestPlotCustomColormap:
    @staticmethod
    def _map(name: str = "map") -> CustomColormap:
        return CustomColormap(name, ((0.0, "#000000"), (1.0, "#ff0000")))

    def test_overlay_map_forwards_as_a_string(self):
        custom_colormaps.register_overlay([self._map()])
        node = PlotNode()
        node.params.set("cmap", "@map")
        spec = node.evaluate({"in": _valued_grid(np.arange(12.0))})
        assert spec.passthrough["cmap"] == "@map"

    def test_reverse_forwards_the_twin(self):
        custom_colormaps.register_overlay([self._map()])
        node = PlotNode()
        node.params.set("cmap", "@map")
        node.params.set("reverse", True)
        spec = node.evaluate({"in": _valued_grid(np.arange(12.0))})
        assert spec.passthrough["cmap"] == "@map_r"

    def test_renders_through_the_call_kwargs(self):
        import matplotlib

        from _pva.base.plot3d import render_call_kwargs

        custom_colormaps.register_overlay([self._map()])
        node = PlotNode()
        node.params.set("cmap", "@map")
        spec = node.evaluate({"in": _valued_grid(np.arange(12.0))})
        kwargs = render_call_kwargs(spec, first_actor=True)
        assert kwargs["cmap"] == "@map"
        assert matplotlib.colormaps[kwargs["cmap"]](1.0)[:3] == pytest.approx((1, 0, 0))

    def test_unknown_name_fails(self):
        node = PlotNode()
        node.params.set("cmap", "@x")
        with pytest.raises(
            EvaluationError,
            match="unknown colormap '@x': not in the library or this session",
        ):
            node.evaluate({"in": _valued_grid(np.arange(12.0))})


class TestPlotCustomOpacity:
    def test_row_declares_the_opacity_editor(self):
        assert PlotNode().params["opacity"].editor == "opacity_function"

    def test_custom_value_becomes_a_float_array(self):
        set_library(OpacityFunctions([_ramp()], autosave=False))
        node = PlotNode()
        node.params.set("opacity", "@ramp")
        spec = node.evaluate({"in": grid(3, 4, 1)})
        opacity = spec.passthrough["opacity"]
        assert isinstance(opacity, np.ndarray)
        assert opacity.dtype.kind == "f"
        assert opacity.shape == (128,)
        assert opacity[0] == 0.0 and opacity[-1] == 1.0

    def test_overlay_function_resolves_without_the_library(self):
        register_overlay([_ramp("embedded")])
        node = PlotNode()
        node.params.set("opacity", "@embedded")
        spec = node.evaluate({"in": grid(3, 4, 1)})
        assert spec.passthrough["opacity"].shape == (128,)

    def test_unknown_name_fails(self):
        node = PlotNode()
        node.params.set("opacity", "@nope")
        with pytest.raises(EvaluationError, match="unknown opacity function '@nope'"):
            node.evaluate({"in": grid(3, 4, 1)})

    def test_rgba_coloring_refuses_it(self):
        register_overlay([_ramp()])
        node = PlotNode()
        node.params.set("opacity", "@ramp")
        node.params.set("color_by", "rgba")
        with pytest.raises(EvaluationError):
            node.evaluate({"in": grid(3, 4, 1), "colors": Array(np.full((12, 3), 0.5))})

    def test_polarity_coloring_samples_four(self):
        register_overlay([_ramp()])
        node = PlotNode()
        node.params.set("opacity", "@ramp")
        node.params.set("polarity", True)
        spec = node.evaluate({"in": fieldlines("polarity")})
        assert spec.passthrough["opacity"].shape == (4,)

    def test_length_avoids_the_point_count(self):
        register_overlay([_ramp()])
        node = PlotNode()
        node.params.set("opacity", "@ramp")
        spec = node.evaluate({"in": _long_stack(128)})
        assert spec.passthrough["opacity"].shape == (127,)

    def test_volume_gets_the_same_array(self):
        register_overlay([_ramp()])
        node = PlotNode()
        node.params.set("opacity", "@ramp")
        spec = node.evaluate({"in": volume()})
        assert spec.passthrough["opacity"].shape == (128,)

    def test_refresh_domains_lists_library_names(self):
        set_library(OpacityFunctions([_ramp("a"), _ramp("b")], autosave=False))
        node = PlotNode()
        node.refresh_domains({"in": grid(3, 4, 1)})
        choices = node.params["opacity"].choices
        assert choices[: len(OPACITY_TRANSFER_FUNCTIONS)] == list(
            OPACITY_TRANSFER_FUNCTIONS
        )
        assert choices[-2:] == ["@a", "@b"]


def _valued_grid(values: np.ndarray, shape=(1, 3, 4)) -> GridDataset:
    nr, nt, np_ = shape
    r = u.Quantity(np.arange(1.0, 1.0 + nr), u.R_sun)
    t = u.Quantity(0.1 * np.arange(1, nt + 1), u.rad)
    p = u.Quantity(0.1 * np.arange(1, np_ + 1), u.rad)
    return GridDataset(r, t, p, {"v": u.Quantity(values.reshape(shape), u.G)})


class TestPlotSolidOpacityFunction:
    def _node(self, opacity: str = "@ramp") -> PlotNode:
        set_library(OpacityFunctions([_ramp()], autosave=False))
        node = PlotNode()
        node.params.set("opacity", opacity)
        node.params.set("color_by", "solid")
        node.params.set("color", "#ff8000")
        return node

    def test_custom_function_builds_rgba_rows(self):
        from _pva.base.plot3d import render_call_arrays, render_call_kwargs

        values = np.arange(12.0)
        spec = self._node().evaluate({"in": _valued_grid(values)})
        assert spec.solid is True
        assert spec.colors_on == "points"
        assert spec.colors.shape == (12, 4)
        np.testing.assert_allclose(spec.colors[:, 0], 1.0)
        np.testing.assert_allclose(spec.colors[:, 1], 128 / 255, atol=1e-6)
        np.testing.assert_allclose(spec.colors[:, 2], 0.0)
        np.testing.assert_allclose(spec.colors[:, 3], values / 11.0, atol=1e-6)
        assert "opacity" not in spec.passthrough
        assert "color" not in spec.passthrough
        assert "dataid" not in spec.args
        assert render_call_arrays(spec)[3] is None
        kwargs = render_call_kwargs(spec, first_actor=True)
        assert kwargs["rgb"] is True
        assert kwargs["scalars"].shape == (12, 4)

    def test_clim_window_clamps(self):
        node = self._node()
        node.params.set("clim", (2.0, 6.0))
        spec = node.evaluate({"in": _valued_grid(np.arange(12.0))})
        alpha = spec.colors[:, 3]
        np.testing.assert_allclose(alpha[:3], 0.0, atol=1e-6)
        np.testing.assert_allclose(alpha[6:], 1.0, atol=1e-6)
        np.testing.assert_allclose(alpha[4], 0.5, atol=1e-6)
        assert "clim" not in spec.passthrough

    def test_symmetric_clim_is_honored(self):
        node = self._node()
        node.params["clim"].symmetric = True
        values = np.linspace(-2.0, 6.0, 12)
        spec = node.evaluate({"in": _valued_grid(values)})
        np.testing.assert_allclose(
            spec.colors[:, 3], (values + 6.0) / 12.0, atol=1e-6
        )

    def test_nan_is_transparent_and_degenerate_window_is_half(self):
        node = self._node()
        values = np.arange(12.0)
        values[3] = np.nan
        spec = node.evaluate({"in": _valued_grid(values)})
        assert spec.colors[3, 3] == 0.0
        flat = self._node().evaluate({"in": _valued_grid(np.full(12, 4.0))})
        np.testing.assert_allclose(flat.colors[:, 3], 0.5, atol=1e-6)

    def test_named_pyvista_function(self):
        node = self._node("linear")
        values = np.arange(12.0)
        spec = node.evaluate({"in": _valued_grid(values)})
        np.testing.assert_allclose(spec.colors[:, 3], values / 11.0, atol=1 / 255)

    def test_cell_array_colors_cells(self):
        mesh = to_mesh(grid(3, 4, 5))
        mesh.mesh.cell_data["cell_val"] = np.arange(mesh.n_cells, dtype=float)
        node = self._node()
        node.params.set("dataid", "cell_val")
        spec = node.evaluate({"in": mesh})
        assert spec.colors_on == "cells"
        assert spec.colors.shape == (mesh.n_cells, 4)

    def test_vector_mesh_array_uses_magnitude(self):
        mesh = to_mesh(grid(3, 4, 5))
        vec = np.zeros((mesh.n_points, 3))
        vec[:, 0] = np.arange(mesh.n_points, dtype=float)
        mesh.mesh.point_data["vec"] = vec
        node = self._node()
        node.params.set("dataid", "vec")
        spec = node.evaluate({"in": mesh})
        np.testing.assert_allclose(spec.colors[:, 3], vec[:, 0] / vec[:, 0].max(), atol=1e-6)

    def test_refusals(self):
        node = self._node()
        with pytest.raises(EvaluationError, match="rgba coloring is not supported"):
            node._solid_opacity_rows(
                "@ramp", _valued_grid(np.arange(12.0)), "add_surface"
            )
        with pytest.raises(EvaluationError, match="needs a value array"):
            node._solid_opacity_rows(
                "@ramp", grid(1, 3, 4, mesh=True), "add_2d_slice"
            )
        with pytest.raises(EvaluationError, match="unknown opacity function '@nope'"):
            self._node("@nope").evaluate({"in": _valued_grid(np.arange(12.0))})

    def test_relevance(self):
        node = self._node()
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines()})
        node.params.set("fieldlines", True)
        rows = node.visible_params()
        assert "dataid" in rows and "clim" in rows and "random" not in rows
        node.params.set("opacity", 0.5)
        rows = node.visible_params()
        assert "dataid" not in rows and "clim" not in rows and "random" in rows

    def test_random_fieldlines_preset_yields_to_explicit_colors(self):
        node = self._node("linear")
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.params.set("fieldlines", True)
        node.params.set("random", True)
        spec = node.evaluate({"in": fieldlines()})
        assert "coloring" not in spec.args
        assert "color" in node.visible_params()

    def test_blank_color_uses_theme_default(self):
        import pyvista

        from _pva.base.plotter_theme import plotter_value

        node = self._node()
        node.params.set("color", None)
        spec = node.evaluate({"in": _valued_grid(np.arange(12.0))})
        expected = pyvista.Color(plotter_value("color")).float_rgb
        np.testing.assert_allclose(spec.colors[0, :3], expected)


class TestPlotRgba:
    def test_color_by_choices_include_rgba(self):
        assert PlotNode().params["color_by"].choices == ["values", "solid", "rgba"]

    def test_colors_port_declared_after_in(self):
        node = PlotNode()
        names = list(node.inputs)
        assert names.index("colors") == names.index("in") + 1
        port = node.inputs["colors"]
        assert port.optional is True
        assert port.accepts(Kind("primitive", "array"))
        assert port.accepts(Kind("dataset", "stack"))
        assert not port.accepts(Kind("dataset", "grid"))
        assert not port.shadows
        assert port.doc

    def test_colors_port_is_quiet_and_stays_an_input(self):
        node = PlotNode()
        assert node.inputs["colors"].quiet is True
        assert "colors" in node.inputs
        assert node.quiet_ports() == ("colors",)
        assert not node.inputs["in"].quiet

    def test_visible_ports_follows_color_by(self):
        node = PlotNode()
        assert node.visible_ports() is None
        node.params.set("color_by", "rgba")
        assert node.visible_ports() == ("colors",)
        node.params.set("color_by", "solid")
        assert node.visible_ports() is None

    def test_graph_shows_colors_only_when_relevant_wired_or_pinned(self):
        graph = Graph()
        node = PlotNode()
        graph.add_node(node)
        assert graph.visible_inputs(node.id) == ("in",)
        node.params.set("color_by", "rgba")
        assert graph.visible_inputs(node.id) == ("in", "colors")
        node.params.set("color_by", "values")
        graph.expose_port(node.id, "colors")
        assert graph.visible_inputs(node.id) == ("in", "colors")

    def test_exporter_port_is_not_quiet(self):
        for cls in (CsvExporterNode, HdfExporterNode, TextExporterNode):
            node = cls()
            assert node.inputs["x"].optional is True
            assert node.inputs["x"].quiet is False
            assert node.quiet_ports() == ()

    def test_plot_row_order_unchanged(self):
        # rgba adds no new declared row -- only a new CHOICE value and
        # a new port; the declared row universe is unchanged.
        assert plot_relevant_rows(None) == tuple(
            p.name for p in PlotNode().params.declared
        )

    def test_fieldlines_per_line_colors_are_cells(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)
        node.params.set("axis", 1)
        colors = Array(np.full((2, 3), 0.5))
        spec = node.evaluate({"in": fieldlines(), "colors": colors})
        assert spec.call == "add_fieldlines"
        assert spec.colors_on == "cells"
        assert spec.colors.shape == (2, 4)
        np.testing.assert_allclose(spec.colors[:, 3], 1.0)
        assert spec.solid is False
        assert "coloring" not in spec.args
        assert "dataid" not in spec.args
        for name in ("cmap", "clim", "log_scale", "show_scalar_bar", "color"):
            assert name not in spec.passthrough, name

    def test_fieldlines_per_line_colors_with_alpha(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)
        node.params.set("axis", 1)
        colors = Array(np.full((2, 4), 0.5))
        spec = node.evaluate({"in": fieldlines(), "colors": colors})
        assert spec.colors_on == "cells"
        assert spec.colors.shape == (2, 4)

    def test_fieldlines_axis0_error_carries_hint(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)  # axis stays 0 (default)
        colors = Array(np.full((2, 3), 0.5))
        with pytest.raises(EvaluationError, match="axis = 1"):
            node.evaluate({"in": fieldlines(), "colors": colors})

    def test_points_form_out_of_range_axis_raises_a_clean_error(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("form", "points")
        node.params.set("axis", 2)  # out of range for a 1-D stack
        colors = Array(np.full((4, 3), 0.5))
        with pytest.raises(EvaluationError, match="invalid axis"):
            node.evaluate({"in": stack(), "colors": colors})

    def test_fieldlines_per_point_colors_are_reordered(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)
        node.params.set("axis", 1)
        rows = np.arange(10 * 4, dtype=float).reshape(10, 4) / 40.0
        spec = node.evaluate({"in": fieldlines(), "colors": Array(rows)})
        assert spec.colors_on == "points"
        expected = np.moveaxis(rows.reshape(2, 5, 4), 1, 0).reshape(-1, 4)
        np.testing.assert_allclose(spec.colors, expected)

    def test_alpha_hides_and_drops_opacity(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)
        node.params.set("axis", 1)
        node.params.set("opacity", 0.5)
        colors = Array(np.ones((2, 4)))  # 4 columns -- genuine alpha
        spec = node.evaluate({"in": fieldlines(), "colors": colors})
        assert "opacity" not in spec.passthrough
        node.on_input_kinds("in", (Kind("dataset", "stack"),))
        node.refresh_domains({"in": fieldlines(), "colors": colors})
        assert "opacity" not in node.visible_params()

    def test_opacity_numeric_forwards_when_rgb_only(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)
        node.params.set("axis", 1)
        node.params.set("opacity", 0.5)
        colors = Array(np.ones((2, 3)))  # RGB only -- no genuine alpha
        spec = node.evaluate({"in": fieldlines(), "colors": colors})
        assert spec.passthrough["opacity"] == 0.5

    def test_opacity_transfer_function_name_errors_in_rgba(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("fieldlines", True)
        node.params.set("axis", 1)
        node.params.set("opacity", "linear")
        colors = Array(np.ones((2, 3)))
        with pytest.raises(EvaluationError, match="opacity"):
            node.evaluate({"in": fieldlines(), "colors": colors})

    def test_points_form_stack_tie_is_points(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("form", "points")
        payload = stack()  # shape (4,): points == cells, a tie -> points
        colors = Array(np.full((4, 3), 0.5))
        spec = node.evaluate({"in": payload, "colors": colors})
        assert spec.call == "add_points"
        assert spec.colors_on == "points"

    def test_points_form_stack_per_point_colors_are_reordered(self):
        # add_points's own builder
        # (build_point_polydata) does moveaxis(axis -> 0) then ravel
        # exactly like splines/fieldlines/3d-slice, so its per-point
        # colors need the same reorder.
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("form", "points")
        node.params.set("axis", 1)
        pts = u.Quantity(np.ones((2, 3)), u.R_sun)
        payload = StackDataset(pts, pts, pts)
        rows = np.arange(2 * 3 * 4, dtype=float).reshape(6, 4) / 23.0
        spec = node.evaluate({"in": payload, "colors": Array(rows)})
        assert spec.call == "add_points"
        assert spec.colors_on == "points"
        expected = np.moveaxis(rows.reshape(2, 3, 4), 1, 0).reshape(-1, 4)
        np.testing.assert_array_equal(spec.colors, expected)

    def test_2d_slice_cells_vs_points(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        payload = grid(1, 3, 4)
        cells = Array(np.full((6, 3), 0.5))
        spec = node.evaluate({"in": payload, "colors": cells})
        assert spec.call == "add_2d_slice"
        assert spec.colors_on == "cells"
        points = Array(np.full((12, 3), 0.5))
        spec2 = node.evaluate({"in": payload, "colors": points})
        assert spec2.colors_on == "points"

    def test_3d_slices_axis1_cells(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("slice_type", "slices")
        node.params.set("axis", 1)
        payload = grid(2, 3, 4)
        colors = Array(np.full((9, 3), 0.5))
        spec = node.evaluate({"in": payload, "colors": colors})
        assert spec.call == "add_3d_slice"
        assert spec.colors_on == "cells"

    def test_surface_mesh_points_and_cells(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        payload = surface()  # 4 points, 2 faces
        cell_colors = Array(np.full((2, 3), 0.5))
        spec = node.evaluate({"in": payload, "colors": cell_colors})
        assert spec.call == "add_surface_mesh"
        assert spec.colors_on == "cells"
        point_colors = Array(np.full((4, 3), 0.5))
        spec2 = node.evaluate({"in": payload, "colors": point_colors})
        assert spec2.colors_on == "points"

    def test_mesh_dataset_points_and_cells(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        mesh = to_mesh(grid(3, 4, 5))
        colors = Array(np.full((mesh.n_points, 3), 0.5))
        spec = node.evaluate({"in": mesh, "colors": colors})
        assert spec.call == "add_mesh_dataset"
        assert spec.colors_on == "points"

    def test_add_surface_refused(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("form", "surface")
        colors = Array(np.full((4, 3), 0.5))
        with pytest.raises(EvaluationError, match="add_surface"):
            node.evaluate({"in": _nd_stack(), "colors": colors})

    def test_rgba_without_port_errors(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        with pytest.raises(EvaluationError, match="colors"):
            node.evaluate({"in": stack()})

    def test_mismatched_row_count_names_both_counts(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("form", "points")  # 4-point stack: P == K == 4
        colors = Array(np.full((7, 3), 0.5))  # neither 4 (points) nor 4 (cells)
        with pytest.raises(EvaluationError, match="4 points and 4 cells"):
            node.evaluate({"in": stack(), "colors": colors})

    def test_mesh_variant_grid_colors_wired_shows_color_by(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        node.on_input_kinds("colors", (Kind("primitive", "array"),))
        mesh_grid = grid(5, 4, 3, mesh=True)
        node.refresh_domains({"in": mesh_grid})
        assert "color_by" in node.visible_params()

    def test_disconnecting_colors_restores_hidden_color_by(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "grid"),))
        node.on_input_kinds("colors", (Kind("primitive", "array"),))
        mesh_grid = grid(5, 4, 3, mesh=True)
        node.refresh_domains({"in": mesh_grid})
        assert "color_by" in node.visible_params()
        node.on_input_kinds("colors", None)
        assert "color_by" not in node.visible_params()

    def test_fieldline_coloring_none_when_rgba_even_with_polarity_set(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        node.params.set("polarity", True)
        assert fieldline_coloring(node.params, has_values=True) is None


# ---------------------------------------------------------------------------
# PlotNode: auto-symmetric clim (SCHEMA, symmetric ranges)
# ---------------------------------------------------------------------------


def _spanning_grid() -> GridDataset:
    """A scalar-variant grid whose single value array spans -3..7 (the
    auto-symmetric ``clim`` should come out as ``(-7.0, 7.0)``)."""
    r = u.Quantity(np.arange(1.0, 4.0), u.R_sun)
    t = u.Quantity([0.1], u.rad)
    p = u.Quantity([0.2], u.rad)
    values = u.Quantity(np.array([-3.0, 0.0, 7.0]).reshape(3, 1, 1), u.G)
    return GridDataset(r, t, p, {"br": values})


class TestPlotAutoSymmetricClim:
    def test_blank_symmetric_clim_forwards_auto_symmetric_bounds(self):
        node = PlotNode()
        node.params["clim"].set_symmetric(True)
        spec = node.evaluate({"in": _spanning_grid()})
        assert spec.passthrough["clim"] == (-7.0, 7.0)

    def test_volume_symmetric_clim_auto_fills(self):
        node = PlotNode()
        node.params["clim"].set_symmetric(True)
        spec = node.evaluate({"in": volume()})
        assert spec.passthrough["clim"] == (-4.0, 4.0)

    def test_blank_without_symmetric_forwards_no_clim(self):
        node = PlotNode()
        spec = node.evaluate({"in": _spanning_grid()})
        assert "clim" not in spec.passthrough

    def test_typed_symmetric_value_is_forwarded_as_mirrored(self):
        node = PlotNode()
        node.params["clim"].set_symmetric(True)
        node.params.set("clim", (2.0, 5.0))  # mirrored at set-time: (-2.0, 2.0)
        spec = node.evaluate({"in": _nd_stack()})
        assert spec.passthrough["clim"] == (-2.0, 2.0)


# ---------------------------------------------------------------------------
# PlotNode: dataset(volume) (SCHEMA § dataset(volume))
# ---------------------------------------------------------------------------


class TestPlotVolume:
    def test_dispatch_and_args(self):
        node = PlotNode()
        spec = node.evaluate({"in": volume()})
        assert spec.call == "add_volume_dataset"
        assert dict(spec.args) == {"dataid": "br [G]"}
        assert spec.solid is False
        assert spec.colors is None

    def test_blending_and_shade_forwarded(self):
        node = PlotNode()
        node.params.set("blending", "maximum")
        node.params.set("shade", True)
        spec = node.evaluate({"in": volume()})
        assert spec.passthrough["blending"] == "maximum"
        assert spec.passthrough["shade"] is True

    def test_style_show_edges_color_never_forwarded(self):
        node = PlotNode()
        node.params.set("style", "wireframe")
        node.params.set("show_edges", True)
        node.params.set("color", "#ff0000")
        node.params.set("color_by", "solid")
        spec = node.evaluate({"in": volume()})
        assert "style" not in spec.args
        assert "show_edges" not in spec.passthrough
        assert "color" not in spec.passthrough

    def test_color_by_solid_is_ignored(self):
        node = PlotNode()
        node.params.set("color_by", "solid")
        spec = node.evaluate({"in": volume()})
        assert spec.solid is False
        assert spec.call == "add_volume_dataset"

    def test_color_by_rgba_is_ignored_even_with_colors_wired(self):
        node = PlotNode()
        node.params.set("color_by", "rgba")
        colors = np.zeros((8, 3))
        spec = node.evaluate({"in": volume(), "colors": colors})
        assert spec.solid is False
        assert spec.colors is None

    def test_plot_relevant_rows_is_exactly_the_volume_set(self):
        assert plot_relevant_rows("add_volume_dataset") == tuple(
            name
            for name in _PLOT_ROW_ORDER
            if name
            in {
                "show",
                "opacity",
                "dataid",
                "cmap",
                "reverse",
                "clim",
                "log_scale",
                "show_scalar_bar",
                "blending",
                "shade",
            }
        )

    def test_visible_params_narrows_to_the_volume_set(self):
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "volume"),))
        node.refresh_domains({"in": volume()})
        assert node.visible_params() == plot_relevant_rows("add_volume_dataset")

    def test_visible_params_unknown_hint_still_dispatches_volume(self):
        # Even before any refresh_domains payload has arrived, a wired
        # dataset(volume)-only input already narrows to the volume set
        # (has_values is unconditionally True for a volume).
        node = PlotNode()
        node.on_input_kinds("in", (Kind("dataset", "volume"),))
        assert node.visible_params() == plot_relevant_rows("add_volume_dataset")


# ---------------------------------------------------------------------------
# PlotNode: render-only contract (end-to-end on a real Graph)
# ---------------------------------------------------------------------------


class TestRenderOnlyContract:
    def test_plot_edit_dirties_nothing(self):
        graph = Graph()
        source, plot = GridSource(), PlotNode()
        graph.add_node(source)
        graph.add_node(plot)
        graph.connect(source.id, plot.id, "in")
        graph.evaluate([plot.id])
        assert not source.dirty and not plot.dirty

        observed: list[int] = []
        graph.on_dirtied = observed.append
        plot.params.set("cmap", "plasma")
        plot.params.set("show", False)
        plot.params.set("dataid", "renamed")
        assert not plot.dirty and not source.dirty
        # The observation hook still fires for the edited node (redraw).
        assert observed == [plot.id] * 3

    def test_normal_node_edit_still_dirties(self):
        graph = Graph()
        source, plot = GridSource(), PlotNode()
        graph.add_node(source)
        graph.add_node(plot)
        graph.connect(source.id, plot.id, "in")
        graph.evaluate([plot.id])
        source.params.set("k", 2.0)
        assert source.dirty and plot.dirty

    def test_upstream_dirty_walk_still_reaches_plot(self):
        graph = Graph()
        source, plot = GridSource(), PlotNode()
        graph.add_node(source)
        graph.add_node(plot)
        graph.connect(source.id, plot.id, "in")
        graph.evaluate([plot.id])
        graph.mark_dirty(source.id)
        assert plot.dirty

    def test_dirties_on_edit_flags(self):
        assert PlotNode.dirties_on_edit is False
        assert ExporterNode.dirties_on_edit is True
        assert CameraNode.dirties_on_edit is True


# ---------------------------------------------------------------------------
# Scene-terminal output kinds (SCHEMA § Plotter): Plot/Camera are plain
# Nodes now, not LeafNodes -- they have an output (``render``), which
# renders only once wired into a Plotter's ``scene`` port.
# ---------------------------------------------------------------------------


class TestSceneTerminalOutputKinds:
    def test_plot_output_kind_is_render_actor(self):
        assert PlotNode().output_kind() == Kind("render", "actor")

    def test_camera_output_kind_is_render_camera(self):
        assert CameraNode().output_kind() == Kind("render", "camera")

    def test_plot_and_camera_are_not_leaf_nodes(self):
        assert not isinstance(PlotNode(), LeafNode)
        assert not isinstance(CameraNode(), LeafNode)

    def test_exporter_is_still_a_leaf_node(self):
        # ExporterNode itself is abstract; a concrete
        # subclass carries the same LeafNode contract.
        assert isinstance(CsvExporterNode(), LeafNode)
        assert CsvExporterNode().output_kind() is None

    def test_plot_evaluate_still_returns_a_render_spec(self):
        spec = PlotNode().evaluate({"in": grid()})
        assert isinstance(spec, RenderSpec)

    def test_camera_evaluate_still_returns_a_camera_spec(self):
        spec = CameraNode().evaluate({})
        assert isinstance(spec, CameraSpec)


# ---------------------------------------------------------------------------
# Exporter (CSV / HDF / Text per-format split)
# ---------------------------------------------------------------------------

_EXPORTER_CLASSES = (CsvExporterNode, HdfExporterNode, TextExporterNode)


def read_csv(path) -> dict[str, list[float]]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    return {name: [float(row[i]) for row in body] for i, name in enumerate(header)}


def _vector_grid(nr: int = 3, nt: int = 4, np_: int = 2) -> GridDataset:
    base = grid(nr, nt, np_)
    return GridDataset(
        base.r,
        base.t,
        base.p,
        {
            "values_r": u.Quantity(np.ones((nr, nt, np_)), u.G),
            "values_theta": u.Quantity(2 * np.ones((nr, nt, np_)), u.G),
            "values_phi": u.Quantity(3 * np.ones((nr, nt, np_)), u.G),
        },
    )


_VECTOR_NAMES = ["values_r", "values_theta", "values_phi"]


def _browse(node, folder, filename: str = "") -> None:
    node.params.set("destination", "browse")
    node.params.set("directory", str(folder))
    if filename:
        node.params.set("filename", filename)


class TestExporterBase:
    """Shared base-class behavior -- exercised once per subclass."""

    def test_exporter_not_in_registry(self):
        assert "Exporter" not in NODE_REGISTRY

    def test_exporter_node_is_abstract(self):
        with pytest.raises(TypeError):
            ExporterNode()

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_subclasses_are_exporter_leaf_nodes(self, cls):
        node = cls()
        assert isinstance(node, ExporterNode)
        assert isinstance(node, LeafNode)
        assert node.output_kind() is None

    @pytest.mark.parametrize(
        ("cls", "suffix"),
        [(CsvExporterNode, ".csv"), (HdfExporterNode, ".h5"), (TextExporterNode, ".txt")],
    )
    def test_subclasses_declare_destination_rows_and_export(self, cls, suffix):
        node = cls()
        names = [p.name for p in node.params.declared]
        assert names[:3] == ["destination", "directory", "filename"]
        assert names[-2:] == ["auto", "export"]
        assert node.params["auto"].kind is ParamKind.BOOL
        assert node.params["auto"].value is False
        assert node.params["auto"].label == "Auto Export"
        assert "path" not in names
        assert node.params["destination"].kind is ParamKind.CHOICE
        assert node.params["destination"].value == "cache"
        assert node.params["destination"].choices == ["cache", "temp", "browse"]
        assert node.params["directory"].kind is ParamKind.DIRECTORY
        assert node.params["filename"].kind is ParamKind.STR
        assert node.params["filename"].editor == f"suffix:{suffix}"
        assert node.params["export"].kind is ParamKind.BUTTON

    @pytest.mark.parametrize("cls", [CsvExporterNode, TextExporterNode])
    def test_csv_and_text_have_no_format_params(self, cls):
        assert [p.name for p in cls().params.declared] == [
            "destination", "directory", "filename", "auto", "export"
        ]

    @pytest.mark.parametrize("cls", [CsvExporterNode, TextExporterNode])
    def test_directory_visible_only_for_browse(self, cls):
        node = cls()
        assert node.visible_params() == ("destination", "filename", "auto", "export")
        node.params.set("destination", "temp")
        assert node.visible_params() == ("destination", "filename", "auto", "export")
        node.params.set("destination", "browse")
        assert node.visible_params() == (
            "destination", "directory", "filename", "auto", "export"
        )

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_auto_is_visible_before_export(self, cls):
        node = cls()
        assert node.visible_params()[-2:] == ("auto", "export")
        assert node.auto is False
        node.params.set("auto", True)
        assert node.auto is True

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_blank_directory_raises(self, cls):
        node = cls()
        node.params.set("destination", "browse")
        with pytest.raises(EvaluationError, match="directory is blank"):
            node.perform_export(stack())

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_mesh_payload_raises(self, cls, tmp_path):
        node = cls()
        _browse(node, tmp_path)
        with pytest.raises(EvaluationError, match="convert it first"):
            node.perform_export(to_mesh(grid(3, 4, 5)))

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_volume_payload_raises(self, cls, tmp_path):
        node = cls()
        _browse(node, tmp_path)
        with pytest.raises(EvaluationError, match="dataset\\(volume\\)"):
            node.perform_export(volume())

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_evaluate_writes_nothing(self, cls, tmp_path):
        node = cls()
        _browse(node, tmp_path / "never", "x")
        assert node.evaluate({"x": stack()}) is None
        assert not (tmp_path / "never").exists()

    @pytest.mark.parametrize("cls", _EXPORTER_CLASSES)
    def test_optional_port_accepts_dataset_and_primitive(self, cls):
        port = cls().inputs["x"]
        assert port.optional
        assert port.accepts(Kind("dataset", "grid"))
        assert port.accepts(Kind("primitive", "number"))
        assert not port.accepts(Kind("generator", "reader"))


class TestExporterDestinations:
    def test_cache_default_uses_pva_home(self):
        node = CsvExporterNode()
        written = node.perform_export(Array(u.Quantity([1.0, 2.0], u.km)))
        assert written.message == str(exports_dir() / "export.csv")
        assert (exports_dir() / "export.csv").exists()

    def test_cache_honors_export_directory_setting(self, tmp_path, settings):
        folder = tmp_path / "elsewhere"
        settings.set("data.export_directory", str(folder))
        node = HdfExporterNode()
        assert node.perform_export(grid(3, 4, 2)).message == str(folder / "br.h5")

    def test_temp_destination(self):
        import tempfile

        node = HdfExporterNode()
        node.params.set("destination", "temp")
        node.params.set("filename", "sub")
        written = Path(node.perform_export(grid(3, 4, 2)).message)
        try:
            assert written.parent == Path(tempfile.gettempdir()) / "pva-exports"
            assert written.name == "sub.h5"
            assert written.exists()
        finally:
            written.unlink(missing_ok=True)

    def test_browse_directory_is_created(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path / "new" / "deep", "g")
        assert node.perform_export(grid(3, 4, 2)).message == str(
            tmp_path / "new" / "deep" / "g.h5"
        )

    @pytest.mark.parametrize("typed", ["x", "x.h5", "x.H5"])
    def test_typed_suffix_is_not_doubled(self, tmp_path, typed):
        node = HdfExporterNode()
        _browse(node, tmp_path, typed)
        assert node.perform_export(grid(3, 4, 2)).message == str(tmp_path / "x.h5")


class TestExporterLegacy:
    def test_saved_path_becomes_browse(self):
        node = HdfExporterNode()
        restore_params(node, {"path": "/tmp/out/br002001.h5"}, "n1")
        assert node.params["destination"].value == "browse"
        assert node.params["directory"].value == "/tmp/out"
        assert node.params["filename"].value == "br002001"

    def test_blank_saved_path_is_ignored(self):
        node = CsvExporterNode()
        restore_params(node, {"path": "", "filename": "keep"}, "n1")
        assert node.params["destination"].value == "cache"
        assert node.params["filename"].value == "keep"

    def test_file_destination_becomes_browse(self):
        node = TextExporterNode()
        restore_params(node, {"destination": "file"}, "n1")
        assert node.params["destination"].value == "browse"

    def test_earlier_free_text_hdf_rows_are_dropped(self):
        node = HdfExporterNode()
        restore_params(
            node,
            {
                "dataset": "x",
                "scale_names": "a,b,c",
                "name_map": ["a=b"],
                "mesh": "hmm",
                "attributes": ["k=v"],
                "order": "C",
            },
            "n1",
        )
        assert node.params["order"].value == "C"
        assert node.params["mesh"].value == "hmm"
        assert node.params["attributes"].value == ("k=v",)

    def test_default_hook_round_trips(self):
        node = CameraNode()
        saved = {"position": [1.0, 2.0, 3.0]}
        assert node.legacy_params(saved) == saved
        restore_params(node, saved, "n1")
        assert node.params["position"].value == (1.0, 2.0, 3.0)


class TestCsvExporter:
    def test_stack_round_trip(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "stack")
        payload = stack(name="flow_speed")
        target = tmp_path / "stack.csv"
        assert node.perform_export(payload).message == str(target)
        columns = read_csv(target)
        # One column per component: points r/t/p + value-array names.
        assert list(columns) == ["r", "t", "p", "flow_speed"]
        np.testing.assert_allclose(columns["r"], payload.r.value)
        np.testing.assert_allclose(columns["flow_speed"], [0, 1, 2, 3])

    def test_array_single_column(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "array")
        node.perform_export(Array(u.Quantity([1.0, 2.0, 3.0], u.km)))
        columns = read_csv(tmp_path / "array.csv")
        assert list(columns) == ["values"]
        np.testing.assert_allclose(columns["values"], [1, 2, 3])

    def test_stack_time_column_is_last(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "stack_time")
        payload = stack(name="flow_speed")
        payload = StackDataset(
            payload.r,
            payload.t,
            payload.p,
            dict(payload.values),
            time=u.Quantity([0.0, 1.0, 2.0, 3.0], u.day),
        )
        node.perform_export(payload)
        columns = read_csv(tmp_path / "stack_time.csv")
        assert list(columns) == ["r", "t", "p", "flow_speed", "time"]
        np.testing.assert_allclose(columns["time"], [0.0, 1.0, 2.0, 3.0])

    def test_grid_rejected_names_the_hdf_exporter(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "grid")
        with pytest.raises(EvaluationError, match="HDF Exporter"):
            node.perform_export(grid(3, 4, 2))

    def test_number_rejected_names_the_text_exporter(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "n")
        with pytest.raises(EvaluationError, match="Text Exporter"):
            node.perform_export(Number(u.Quantity(3.0, u.G)))


class TestHdfExporterParams:
    def test_format_params_sit_between_filename_and_export(self):
        node = HdfExporterNode()
        assert [p.name for p in node.params.declared][3:-2] == [
            "separate_files", "order", "scales", "values", "files",
            "mesh", "attributes",
        ]
        assert node.params["separate_files"].kind is ParamKind.BOOL
        assert node.params["separate_files"].value is True
        for name in ("scales", "values", "files"):
            assert node.params[name].kind is ParamKind.QUANTITIES
            assert node.params[name].editor == "fixed"
        assert node.params["scales"].choices == ["r", "t", "p"]

    def test_visible_params_follow_separate_files(self):
        node = HdfExporterNode()
        assert node.visible_params() == (
            "destination", "filename", "separate_files", "order", "scales",
            "values", "files", "auto", "export",
        )
        node.params.set("separate_files", False)
        node.params.set("destination", "browse")
        assert node.visible_params() == (
            "destination", "directory", "filename", "separate_files", "order",
            "scales", "values", "mesh", "attributes", "auto", "export",
        )

    def test_scale_hints(self):
        derived = {e["name"]: e["dataset"] for e in HdfExporterNode().params["scales"].derived}
        assert derived == {"r": "dim1", "t": "dim2", "p": "dim3"}

    def test_refresh_domains_narrows_prunes_and_hints(self):
        node = HdfExporterNode()
        node.params["values"].set(
            [{"name": "gone", "dataset": "x"}, {"name": "values_r", "dataset": "A"}]
        )
        node.params["files"].set([{"name": "gone", "prefix": "p"}])
        node.refresh_domains({"x": _vector_grid()})
        for name in ("values", "files"):
            assert node.params[name].choices == _VECTOR_NAMES
        assert [e["name"] for e in node.params["values"].value] == ["values_r"]
        assert node.params["files"].value == ()
        derived = node.params["values"].derived
        assert {e["name"]: e["dataset"] for e in derived} == dict.fromkeys(
            _VECTOR_NAMES, "Data"
        )
        assert {e["name"]: e["variable"] for e in derived} == {
            n: n for n in _VECTOR_NAMES
        }
        node.params.set("separate_files", False)
        node.visible_params()
        derived = node.params["values"].derived
        assert {e["name"]: e["dataset"] for e in derived} == {
            n: n for n in _VECTOR_NAMES
        }
        assert {e["name"]: e["variable"] for e in derived} == {
            n: n for n in _VECTOR_NAMES
        }

    def test_stack_payload_narrows_to_nothing(self):
        node = HdfExporterNode()
        node.refresh_domains({"x": _vector_grid()})
        node.refresh_domains({"x": stack()})
        assert node.params["values"].choices == []
        assert node.params["files"].choices == []


class TestHdfExporter:
    def test_stack_round_trip(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "stack")
        node.perform_export(stack(name="flow_speed"))
        with h5py.File(tmp_path / "stack.h5", "r") as handle:
            assert set(handle) == {"r", "t", "p", "flow_speed"}
            np.testing.assert_allclose(handle["flow_speed"][()], [0, 1, 2, 3])

    def test_stack_time_column_is_last(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "stack_time")
        payload = stack(name="flow_speed")
        payload = StackDataset(
            payload.r,
            payload.t,
            payload.p,
            dict(payload.values),
            time=u.Quantity([0.0, 1.0, 2.0, 3.0], u.day),
        )
        node.perform_export(payload)
        with h5py.File(tmp_path / "stack_time.h5", "r") as handle:
            assert set(handle) == {"r", "t", "p", "flow_speed", "time"}
            np.testing.assert_allclose(handle["time"][()], [0.0, 1.0, 2.0, 3.0])

    def test_scalar_grid_separate_default(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "grid")
        payload = grid(3, 4, 2)
        assert node.perform_export(payload).message == str(tmp_path / "grid.h5")
        with h5py.File(tmp_path / "grid.h5", "r") as handle:
            assert set(handle) == {"Data", "dim1", "dim2", "dim3"}
            assert handle["Data"].shape == (2, 4, 3)
            assert handle["Data"].attrs["name"] == "br"
            assert handle["Data"].attrs["unit"] == "G"
            np.testing.assert_allclose(
                handle["dim1"][()], payload.r.to(u.Unit("PSI_rsun")).value
            )

    def test_separate_files_with_prefixes_and_per_value_attributes(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "002")
        node.params["values"].set(
            [
                {"name": "values_r", "variable": "br"},
                {"name": "values_theta", "variable": "bt"},
                {"name": "values_phi", "variable": "bp"},
            ]
        )
        node.params["files"].set(
            [
                {"name": "values_r", "prefix": "br", "mesh": "hmm", "attributes": "a=1; b=2"},
                {"name": "values_theta", "prefix": "bt", "attributes": "c=3"},
                {"name": "values_phi", "prefix": "bp"},
            ]
        )
        result = node.perform_export(_vector_grid()).message
        expected = [tmp_path / f"{n}002.h5" for n in ("br", "bt", "bp")]
        assert result == "; ".join(str(p) for p in expected)
        with h5py.File(expected[0], "r") as handle:
            assert set(handle) == {"Data", "dim1", "dim2", "dim3"}
            assert handle["Data"].attrs["name"] == "br"
            assert handle["Data"].attrs["mesh"] == "hmm"
            assert handle["Data"].attrs["a"] == "1"
            assert handle["Data"].attrs["b"] == "2"
        with h5py.File(expected[1], "r") as handle:
            assert handle["Data"].attrs["c"] == "3"
            assert "mesh" not in handle["Data"].attrs
            assert "a" not in handle["Data"].attrs
        with h5py.File(expected[2], "r") as handle:
            assert "c" not in handle["Data"].attrs
        for path, name in zip(expected[1:], ("bt", "bp")):
            with h5py.File(path, "r") as handle:
                assert handle["Data"].attrs["name"] == name

    def test_separate_files_suffix_and_dataset_name(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "run")
        payload = grid(3, 4, 2)
        node.params["files"].set([{"name": "br", "suffix": "_x"}])
        node.params["values"].set([{"name": "br", "dataset": "Field"}])
        assert node.perform_export(payload).message == str(tmp_path / "run_x.h5")
        with h5py.File(tmp_path / "run_x.h5", "r") as handle:
            assert "Field" in handle

    def test_separate_files_blank_name_uses_value_names(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path)
        result = node.perform_export(_vector_grid()).message
        assert result == "; ".join(str(tmp_path / f"{n}.h5") for n in _VECTOR_NAMES)

    def test_separate_files_duplicate_paths_raise(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path, "x")
        with pytest.raises(EvaluationError, match="unique"):
            node.perform_export(_vector_grid())
        assert not list(tmp_path.glob("*.h5"))

    def test_separate_files_bad_second_row_writes_nothing(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path)
        node.params["files"].set(
            [{"name": "values_theta", "attributes": "order=X"}]
        )
        with pytest.raises(EvaluationError, match="cannot be replaced"):
            node.perform_export(_vector_grid())
        assert not list(tmp_path.glob("*.h5"))

    def test_one_file_vector_grid_default_names(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path)
        assert node.perform_export(_vector_grid()).message == str(
            tmp_path / "export.h5"
        )
        with h5py.File(tmp_path / "export.h5", "r") as handle:
            assert set(handle) == {*_VECTOR_NAMES, "dim1", "dim2", "dim3"}

    def test_one_file_scalar_grid(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path)
        assert node.perform_export(grid(3, 4, 2)).message == str(tmp_path / "br.h5")
        with h5py.File(tmp_path / "br.h5", "r") as handle:
            assert "br" in handle

    def test_one_file_typed_dataset_names_and_shared_attributes(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        node.params.set("mesh", "hmm")
        node.params.set("attributes", ["k=v"])
        _browse(node, tmp_path, "all")
        node.params["values"].set(
            [
                {"name": "values_r", "dataset": "br"},
                {"name": "values_theta", "dataset": "bt"},
            ]
        )
        node.perform_export(_vector_grid())
        with h5py.File(tmp_path / "all.h5", "r") as handle:
            assert set(handle) == {"br", "bt", "values_phi", "dim1", "dim2", "dim3"}
            for name in ("br", "bt", "values_phi"):
                assert handle[name].attrs["mesh"] == "hmm"
                assert handle[name].attrs["k"] == "v"

    def test_one_file_typed_variable_is_the_name_attribute(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path, "all")
        node.params["values"].set([{"name": "values_r", "variable": "br"}])
        node.perform_export(_vector_grid())
        with h5py.File(tmp_path / "all.h5", "r") as handle:
            assert handle["values_r"].attrs["name"] == "br"
            assert handle["values_theta"].attrs["name"] == "values_theta"

    def test_one_file_duplicate_dataset_names_raise(self, tmp_path):
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path, "all")
        node.params["values"].set(
            [
                {"name": "values_r", "dataset": "same"},
                {"name": "values_theta", "dataset": "same"},
            ]
        )
        with pytest.raises(EvaluationError, match="unique"):
            node.perform_export(_vector_grid())

    def test_scale_names_from_the_scales_box(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "named")
        node.params["scales"].set(
            [
                {"name": "r", "dataset": "R"},
                {"name": "t", "dataset": "T"},
                {"name": "p", "dataset": "P"},
            ]
        )
        node.perform_export(grid(3, 4, 2))
        with h5py.File(tmp_path / "named.h5", "r") as handle:
            assert set(handle) == {"Data", "R", "T", "P"}
        node.params["scales"].set(())
        node.perform_export(grid(3, 4, 2))
        with h5py.File(tmp_path / "named.h5", "r") as handle:
            assert set(handle) == {"Data", "dim1", "dim2", "dim3"}

    def test_empty_grid_has_nothing_to_export(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path, "m")
        with pytest.raises(EvaluationError, match="no values"):
            node.perform_export(grid(3, 4, 2, mesh=True))

    def test_end_to_end_vector_field_export_reread_trace(
        self, tmp_path, fake_tracer
    ):
        from _pva.base.engines.reader import ReaderEngine
        from _pva.base.nodes.generators import TracerNode

        exported = _vector_grid()
        exporter = HdfExporterNode()
        _browse(exporter, tmp_path, "run")
        exporter.params["values"].set(
            [
                {"name": "values_r", "variable": "br"},
                {"name": "values_theta", "variable": "bt"},
                {"name": "values_phi", "variable": "bp"},
            ]
        )
        exporter.params["files"].set(
            [
                {"name": "values_r", "prefix": "br_"},
                {"name": "values_theta", "prefix": "bt_"},
                {"name": "values_phi", "prefix": "bp_"},
            ]
        )
        written = [Path(p) for p in exporter.perform_export(exported).message.split("; ")]
        inputs = {}
        for path, name, source in zip(
            written, ("br", "bt", "bp"), _VECTOR_NAMES, strict=True
        ):
            handle = ReaderEngine(path, mode="mas", model="mas")
            handle.build()
            reread = handle.call("readall")
            np.testing.assert_allclose(
                reread.values[name].value, exported.values[source].value
            )
            assert reread.values[name].unit == exported.values[source].unit
            inputs[name] = ReaderEngine(path, mode="mas", model="mas")
        assert TracerNode().evaluate(inputs) is not None

    def test_array(self, tmp_path):
        h5py = pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "array")
        node.perform_export(Array(u.Quantity([1.0, 2.0, 3.0], u.km)))
        with h5py.File(tmp_path / "array.h5", "r") as handle:
            assert set(handle) == {"values"}
            np.testing.assert_allclose(handle["values"][()], [1, 2, 3])

    def test_number_rejected_names_the_text_exporter(self, tmp_path):
        pytest.importorskip("h5py")
        node = HdfExporterNode()
        _browse(node, tmp_path, "n")
        with pytest.raises(EvaluationError, match="Text Exporter"):
            node.perform_export(Number(u.Quantity(3.0, u.G)))


class TestTextExporter:
    def test_number_echo_and_file(self, tmp_path):
        node = TextExporterNode()
        _browse(node, tmp_path, "value")
        echoed = node.perform_export(Number(u.Quantity(3.0, u.G))).message
        assert echoed == "3.0 G"
        assert (tmp_path / "value.txt").read_text(encoding="utf-8") == "3.0 G\n"

    def test_small_array_with_unit(self, tmp_path):
        node = TextExporterNode()
        _browse(node, tmp_path, "value")
        echoed = node.perform_export(Array(u.Quantity([1.0, 2.0], u.km))).message
        assert "km" in echoed and (tmp_path / "value.txt").exists()

    def test_stack_rejected(self, tmp_path):
        node = TextExporterNode()
        _browse(node, tmp_path, "s")
        with pytest.raises(EvaluationError, match="Number"):
            node.perform_export(stack())


class TestExportResult:
    def test_csv_reports_one_path(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "s")
        result = node.perform_export(stack())
        assert isinstance(result, ExportResult)
        assert result.message == str(tmp_path / "s.csv")
        assert result.paths == (tmp_path / "s.csv",)

    def test_hdf_combined_reports_one_path(self, tmp_path):
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path, "c")
        result = node.perform_export(_vector_grid())
        assert result.message == str(tmp_path / "c.h5")
        assert result.paths == (tmp_path / "c.h5",)

    def test_hdf_separate_reports_three_paths(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path)
        result = node.perform_export(_vector_grid())
        expected = tuple(tmp_path / f"{n}.h5" for n in _VECTOR_NAMES)
        assert result.paths == expected
        assert result.message == "; ".join(str(p) for p in expected)

    def test_text_message_is_the_echo(self, tmp_path):
        node = TextExporterNode()
        _browse(node, tmp_path, "v")
        result = node.perform_export(Number(u.Quantity(3.0, u.G)))
        assert result.message == "3.0 G"
        assert result.paths == (tmp_path / "v.txt",)


class TestExportOverOpenReader:
    def test_re_export_over_an_open_reader(self, tmp_path):
        from _pva.base.engines.reader import ReaderEngine

        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path, "br")
        node.perform_export(grid(3, 4, 2))
        target = tmp_path / "br.h5"
        reader = ReaderEngine(target, mode="mas", model="mas")
        reader.build()
        try:
            doubled = grid(3, 4, 2)
            doubled = GridDataset(
                doubled.r, doubled.t, doubled.p,
                {n: v * 2 for n, v in doubled.values.items()},
            )
            node.perform_export(doubled)
            fresh = ReaderEngine(target, mode="mas", model="mas")
            fresh.build()
            try:
                new = fresh.call("readall").values["br"].value
            finally:
                fresh.dispose()
            np.testing.assert_allclose(new, doubled.values["br"].value)
        finally:
            reader.dispose()


class TestProtectedTargets:
    def test_single_target_is_refused(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "s")
        target = tmp_path / "s.csv"
        target.write_text("keep")
        protected = {canonical_path(target): "MAS File"}
        with pytest.raises(EvaluationError, match="refusing to overwrite.*MAS File"):
            node.perform_export(stack(), protected=protected)
        assert target.read_text() == "keep"
        assert not list(tmp_path.glob(".*.partial"))

    def test_combined_hdf_is_refused(self, tmp_path):
        node = HdfExporterNode()
        node.params.set("separate_files", False)
        _browse(node, tmp_path, "c")
        target = tmp_path / "c.h5"
        target.write_bytes(b"keep")
        with pytest.raises(EvaluationError, match="refusing to overwrite.*MAS File"):
            node.perform_export(
                _vector_grid(), protected={canonical_path(target): "MAS File"}
            )
        assert target.read_bytes() == b"keep"

    def test_protected_second_separate_target_writes_nothing(self, tmp_path):
        node = HdfExporterNode()
        _browse(node, tmp_path)
        second = tmp_path / f"{_VECTOR_NAMES[1]}.h5"
        protected = {canonical_path(second): "MAS File"}
        with pytest.raises(EvaluationError, match="refusing to overwrite.*MAS File"):
            node.perform_export(_vector_grid(), protected=protected)
        assert not list(tmp_path.iterdir())


class TestAtomicWriters:
    def _check(self, node, payload, target, tmp_path):
        target.write_bytes(b"old")
        node.perform_export(payload)
        assert not list(tmp_path.glob(".*.partial"))

    def test_csv(self, tmp_path):
        node = CsvExporterNode()
        _browse(node, tmp_path, "s")
        target = tmp_path / "s.csv"
        self._check(node, stack(), target, tmp_path)
        assert target.read_text().splitlines()[0].startswith("r,t,p")

    def test_flat_hdf(self, tmp_path):
        import h5py

        node = HdfExporterNode()
        _browse(node, tmp_path, "s")
        target = tmp_path / "s.h5"
        self._check(node, stack(), target, tmp_path)
        with h5py.File(target, "r") as handle:
            assert {"r", "t", "p"} <= set(handle)

    def test_text(self, tmp_path):
        node = TextExporterNode()
        _browse(node, tmp_path, "v")
        target = tmp_path / "v.txt"
        self._check(node, Number(u.Quantity(3.0, u.G)), target, tmp_path)
        assert target.read_text().startswith("3.0")


# ---------------------------------------------------------------------------
# CameraNode
# ---------------------------------------------------------------------------


class TestCamera:
    def test_position_and_focal_are_pickable(self):
        node = CameraNode()
        assert node.params["position"].pickable is True
        assert node.params["focal"].pickable is True

    def test_spec_from_params(self):
        node = CameraNode()
        node.params.set("position", "2.5, 1.0, 0.5")
        node.params.set("active", True)
        spec = node.evaluate({})
        assert isinstance(spec, CameraSpec)
        assert spec.position == (2.5, 1.0, 0.5)
        assert spec.focal is None
        assert not hasattr(spec, "up")
        assert spec.active is True and node.active is True

    def test_port_payload_wins(self):
        node = CameraNode()
        node.params.set("position", "9,9,9")
        payload = Array(u.Quantity([1.0, 2.0, 3.0], u.R_sun))
        spec = node.evaluate({"pos": payload})
        assert spec.position == (1.0, 2.0, 3.0)

    def test_bad_triple_raises(self):
        # C2: VECTOR validates a malformed string at set() time (never
        # accepted, so evaluate() can never see it) -- the Risk this
        # migration accepts: legacy malformed strings now fail at
        # session load rather than evaluate.
        node = CameraNode()
        with pytest.raises(ValidationError, match="expected 3"):
            node.params.set("position", "1,2")
        with pytest.raises(EvaluationError, match="3 elements"):
            node.evaluate({"pos": Array(u.Quantity([1.0, 2.0], u.R_sun))})

    def test_tuple_and_legacy_string_both_accepted(self):
        # C2: VECTOR accepts a plain tuple directly, and still parses a
        # legacy comma-separated string.
        node = CameraNode()
        node.params.set("position", (2.5, 1.0, 0.5))
        assert node.params["position"].value == (2.5, 1.0, 0.5)
        node.params.set("position", "9, 8, 7")
        assert node.params["position"].value == (9.0, 8.0, 7.0)

    def test_position_focal_are_vector_kind(self):
        node = CameraNode()
        for name in ("position", "focal"):
            param = node.params[name]
            assert param.kind is ParamKind.VECTOR
            assert param.length == 3
            assert param.component_labels == ("r", "θ", "φ")
            assert param.component_units == ("R_sun", "rad", "rad")
        assert node.params["position"].value is None  # blank default

    def test_single_pos_port(self):
        # pos is the sole *explicit* port (focal is a
        # param only); pos/focal/los_view/p_angle/fov_rmin are all
        # catalog-eligible -- opt-in, none exposed by default.
        node = CameraNode()
        assert node.inputs == {}
        catalog = node.port_catalog()
        assert set(catalog) == {
            "pos",
            "focal",
            "los_view",
            "p_angle",
            "fov_rmin",
        }
        assert catalog["pos"].shadows == ("position",)
        assert catalog["pos"].accepts(Kind("primitive", "array"))
        assert catalog["pos"].accepts(Kind("dataset", "stack"))
        assert catalog["pos"].accepts(Kind("dataset", "grid"))
        assert catalog["pos"].accepts(Kind("dataset", "mesh"))

    def test_graph_honors_shadowing(self):
        graph = Graph()
        source = ArraySource(Array(u.Quantity([1.0, 2.0, 3.0], u.R_sun)))
        camera = CameraNode()
        graph.add_node(source)
        graph.add_node(camera)
        graph.expose_port(camera.id, "pos")
        camera.params.set("position", "9,9,9")
        graph.connect(source.id, camera.id, "pos")
        assert camera.params["position"].enabled is False
        spec = graph.evaluate([camera.id]).root_payloads[camera.id]
        assert spec.position == (1.0, 2.0, 3.0)
        graph.disconnect(camera.id, "pos")
        assert camera.params["position"].enabled is True

    def test_pos_accepts_array_shapes(self):
        node = CameraNode()
        for shape in ((3,), (3, 1), (1, 3)):
            payload = Array(u.Quantity(np.array([1.0, 2.0, 3.0]).reshape(shape), u.R_sun))
            spec = node.evaluate({"pos": payload})
            assert spec.position == (1.0, 2.0, 3.0)
        with pytest.raises(EvaluationError, match="3 elements"):
            node.evaluate({"pos": Array(u.Quantity(np.zeros(4), u.R_sun))})

    def test_pos_accepts_stack_first_point(self):
        node = CameraNode()
        two_points = StackDataset(
            u.Quantity([1.0, 2.0], u.R_sun),
            u.Quantity([0.1, 0.2], u.rad),
            u.Quantity([0.3, 0.4], u.rad),
        )
        spec = node.evaluate({"pos": two_points})
        assert spec.position == pytest.approx((1.0, 0.1, 0.3))

        grid_spec = CameraNode().evaluate({"pos": grid(3, 4, 2)})
        assert grid_spec.position is not None

        surf_spec = CameraNode().evaluate({"pos": surface()})
        assert surf_spec.position is not None

    def test_pos_accepts_mesh_via_graph(self):
        graph = Graph()
        source = MeshSource(to_mesh(grid(3, 4, 5)))
        camera = CameraNode()
        graph.add_node(source)
        graph.add_node(camera)
        graph.expose_port(camera.id, "pos")
        graph.connect(source.id, camera.id, "pos")
        spec = graph.evaluate([camera.id]).root_payloads[camera.id]
        assert spec.position is not None

    def test_trajectory_slice_camera_chain(self):
        # The driving use case: Spacecraft Read (dataset(stack)) ->
        # Slice (pinned to one index) -> Camera.pos; stepping the pin
        # moves the camera along the trajectory.
        from _pva.base.nodes.functions.structural import SliceNode

        n = 5
        trajectory = StackDataset(
            u.Quantity(np.linspace(1.0, 5.0, n), u.R_sun),
            u.Quantity(np.linspace(0.1, 0.5, n), u.rad),
            u.Quantity(np.linspace(0.2, 0.6, n), u.rad),
        )
        graph = Graph()
        source = StackSource(trajectory)
        pin = SliceNode()
        camera = CameraNode()
        graph.add_node(source)
        graph.add_node(pin)
        graph.add_node(camera)
        graph.expose_port(camera.id, "pos")
        graph.connect(source.id, pin.id, "x")
        graph.connect(pin.id, camera.id, "pos")

        for k in (0, 2, 4):
            pin.params.set("point", (k, k))
            spec = graph.evaluate([camera.id]).root_payloads[camera.id]
            assert spec.position == pytest.approx(
                (trajectory.r.value[k], trajectory.t.value[k], trajectory.p.value[k])
            )

    def test_spec_has_no_solar_north(self):
        fields = {f.name for f in dataclasses.fields(CameraSpec)}
        assert "solar_north" not in fields


# ---------------------------------------------------------------------------
# Camera: focus modes
# ---------------------------------------------------------------------------


class TestCameraFocusModes:
    def test_declared_param_table(self):
        node = CameraNode()
        names = [p.name for p in node.params.declared]
        assert names == [
            "position",
            "p_angle",
            "focus_mode",
            "focal",
            "los_view",
            "fov_rmin",
            "active",
        ]
        p_angle = node.params["p_angle"]
        assert p_angle.kind is ParamKind.FLOAT
        assert p_angle.value == 0.0
        assert p_angle.unit == "deg"
        assert p_angle.label == "P-angle"

        focus_mode = node.params["focus_mode"]
        assert focus_mode.kind is ParamKind.CHOICE
        assert focus_mode.value == "explicit"
        from _pva.base.observer import FOCUS_MODE_LABELS, VIEW_MODE_ORDER

        assert list(focus_mode.choices) == list(VIEW_MODE_ORDER)
        assert focus_mode.choice_labels == FOCUS_MODE_LABELS
        assert focus_mode.label == "View"

        los_view = node.params["los_view"]
        assert los_view.kind is ParamKind.VECTOR
        assert los_view.length == 4
        assert los_view.value == (-2.0, 2.0, -2.0, 2.0)
        assert los_view.component_labels == ("x0", "x1", "y0", "y1")
        assert los_view.component_units == ("deg", "deg", "deg", "deg")
        assert los_view.label == "LOS view"

        fov_rmin = node.params["fov_rmin"]
        assert fov_rmin.kind is ParamKind.FLOAT
        assert fov_rmin.value == 2.0
        assert fov_rmin.minimum == 0.0
        assert fov_rmin.unit == "R_sun"
        assert fov_rmin.label == "FOV rmin"

        assert "solar_north" not in node.params

    def test_visible_params_per_mode(self):
        node = CameraNode()
        assert set(node.visible_params()) >= {"focal", "focus_mode"}
        assert "los_view" not in node.visible_params()
        assert "fov_rmin" not in node.visible_params()

        node.params.set("focus_mode", "los")
        visible = node.visible_params()
        assert "los_view" in visible
        assert "focal" not in visible
        assert "fov_rmin" not in visible

        node.params.set("focus_mode", "fov")
        visible = node.visible_params()
        assert "fov_rmin" in visible
        assert "focal" not in visible
        assert "los_view" not in visible

    def test_explicit_mode_spec_has_focal_and_no_los_or_fov(self):
        node = CameraNode()
        node.params.set("focal", "3,0.1,0.2")
        spec = node.evaluate({})
        assert spec.focus_mode == "explicit"
        assert spec.focal == (3.0, 0.1, 0.2)
        # los_view/fov_rmin still forwarded (the pane's fill needs them
        # regardless of mode), but the viewport ignores them outside
        # their own mode.
        assert spec.los_view == (-2.0, 2.0, -2.0, 2.0)
        assert spec.fov_rmin == 2.0

    def test_los_mode_spec_has_no_focal(self):
        node = CameraNode()
        node.params.set("focus_mode", "los")
        node.params.set("focal", "3,0.1,0.2")
        node.params.set("los_view", (-1.0, 1.0, -1.0, 1.0))
        spec = node.evaluate({})
        assert spec.focus_mode == "los"
        assert spec.focal is None
        assert spec.los_view == (-1.0, 1.0, -1.0, 1.0)

    def test_fov_mode_spec_has_no_focal(self):
        node = CameraNode()
        node.params.set("focus_mode", "fov")
        node.params.set("focal", "3,0.1,0.2")
        node.params.set("fov_rmin", 3.0)
        node.params.set("position", "10,0,0")
        spec = node.evaluate({})
        assert spec.focus_mode == "fov"
        assert spec.focal is None
        assert spec.fov_rmin == 3.0

    def test_fov_mode_validates_against_a_known_position(self):
        node = CameraNode()
        node.params.set("focus_mode", "fov")
        node.params.set("position", "10,0,0")
        node.params.set("fov_rmin", 20.0)  # >= observer distance
        with pytest.raises(EvaluationError, match="observer distance"):
            node.evaluate({})

    def test_fov_mode_defers_validation_without_a_known_position(self):
        node = CameraNode()
        node.params.set("focus_mode", "fov")
        node.params.set("fov_rmin", 20.0)  # would fail if validated now
        spec = node.evaluate({})  # position stays blank -> None
        assert spec.position is None
        assert spec.fov_rmin == 20.0

    def test_p_angle_forwarded_regardless_of_mode(self):
        node = CameraNode()
        node.params.set("p_angle", 12.5)
        for mode in ("explicit", "los", "fov"):
            node.params.set("focus_mode", mode)
            if mode == "fov":
                node.params.set("position", "10,0,0")
            spec = node.evaluate({})
            assert spec.p_angle == 12.5

    def test_bad_focus_mode_value_refused_at_set_time(self):
        node = CameraNode()
        with pytest.raises(ValidationError, match="not in choices"):
            node.params.set("focus_mode", "bogus")

    def test_evaluate_time_guard_on_a_narrowed_bad_focus_mode(self):
        # restore_params admits an unknown saved CHOICE value via
        # narrow_choices (base/session.py) rather than rejecting the
        # load outright, so an on-disk value evaluate() has never
        # actually validated can still reach it -- exercise that path
        # directly instead of going through save/load.
        node = CameraNode()
        param = node.params["focus_mode"]
        param.narrow_choices([*param.choices, "bogus"])
        node.params.set("focus_mode", "bogus")
        with pytest.raises(EvaluationError, match="focus_mode must be one of"):
            node.evaluate({})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestRegistry:
    @pytest.mark.parametrize(
        ("name", "menu_path"),
        [
            ("Plot", ("Plotter", "Plot")),
            ("Camera", ("Plotter", "Camera")),
            ("CSV Exporter", ("Export",)),
            ("HDF Exporter", ("Export",)),
            ("Text Exporter", ("Export",)),
        ],
    )
    def test_registered_as_leaves(self, name, menu_path):
        spec = NODE_REGISTRY.get(name)
        assert spec.family == "leaves"
        assert spec.cls.type_name == name
        assert spec.menu_path == menu_path
