"""Tests for base/nodes/functions/colors.py: Colormap, Random Colors,
Compose RGBA -- the Functions ▸ Colors family feeding the Plot node's
``colors`` port."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import Array, EvaluationError, Graph, NODE_REGISTRY, Number
from _pva.base.custom_colormaps import CustomColormap, register_overlay
from _pva.base.dataset import FieldLines, GridDataset, StackDataset
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.functions.colors import (
    ColormapNode,
    ComposeRgbaNode,
    RandomColorsNode,
)
from _pva.base.nodes.leaves import PlotNode
from _pva.tests.helpers import DatasetSource

D = u.dimensionless_unscaled


def _array(values, unit=u.G) -> Array:
    return Array(u.Quantity(np.asarray(values, dtype=float), unit))


# ---------------------------------------------------------------------------
# Registration + menu
# ---------------------------------------------------------------------------


class TestRegistration:
    @pytest.mark.parametrize(
        "name, cls",
        [
            ("Colormap", ColormapNode),
            ("Random Colors", RandomColorsNode),
            ("Compose RGBA", ComposeRgbaNode),
        ],
    )
    def test_registered_under_functions_colors(self, name, cls):
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Colors")

    def test_menu_groups_all_three_under_colors(self):
        from _pva.views.menus import menu_tree

        tree = menu_tree(NODE_REGISTRY)
        colors_menu = tree["submenus"]["Functions"]["submenus"]["Colors"]
        assert set(colors_menu["actions"]) == {
            "Colormap",
            "Random Colors",
            "Compose RGBA",
        }

    def test_every_node_outputs_a_primitive_array(self):
        for cls in (ColormapNode, RandomColorsNode, ComposeRgbaNode):
            assert cls().output_kind() == Kind("primitive", "array")


# ---------------------------------------------------------------------------
# Colormap
# ---------------------------------------------------------------------------


class TestColormap:
    def test_output_shape_and_endpoints_match_matplotlib(self):
        import matplotlib

        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        node.params.set("cmap", "viridis")
        x = _array([0.0, 10.0])
        out = node.evaluate({"x": x})
        rgba = out.quantity.value
        assert rgba.shape == (2, 4)
        assert out.quantity.unit == D
        cmap = matplotlib.colormaps["viridis"]
        np.testing.assert_allclose(rgba[0], cmap(0.0))
        np.testing.assert_allclose(rgba[1], cmap(1.0))

    def test_blank_clim_auto_ranges_to_finite_min_max(self):
        node = ColormapNode()
        node.params.set("cmap", "viridis")
        x = _array([2.0, 5.0, 8.0, np.nan])
        out = node.evaluate({"x": x})
        rgba = out.quantity.value
        # min (2.0) -> cmap(0.0); max (8.0) -> cmap(1.0)
        import matplotlib

        cmap = matplotlib.colormaps["viridis"]
        np.testing.assert_allclose(rgba[0], cmap(0.0))
        np.testing.assert_allclose(rgba[2], cmap(1.0))

    def test_reverse_flips_the_endpoints(self):
        node = ColormapNode()
        node.params.set("cmap", "viridis")
        node.params.set("clim", (0.0, 10.0))
        forward = node.evaluate({"x": _array([0.0, 10.0])}).quantity.value

        node_r = ColormapNode()
        node_r.params.set("cmap", "viridis")
        node_r.params.set("clim", (0.0, 10.0))
        node_r.params.set("reverse", True)
        reversed_ = node_r.evaluate({"x": _array([0.0, 10.0])}).quantity.value
        np.testing.assert_allclose(forward[0], reversed_[1])
        np.testing.assert_allclose(forward[1], reversed_[0])

    def test_symmetric_clim_centers_on_zero(self):
        import matplotlib

        node = ColormapNode()
        node.params.set("cmap", "viridis")
        node.params["clim"].set_symmetric(True)
        out = node.evaluate({"x": _array([-2.0, 7.0])}).quantity.value
        # symmetric range is (-7, 7): 7.0 sits at the very top (norm 1.0).
        cmap = matplotlib.colormaps["viridis"]
        np.testing.assert_allclose(out[1], cmap(1.0))
        # -2.0 sits at (−2 − −7) / 14 = 5/14, strictly between 0 and 1 --
        # not what a plain (non-symmetric) min/max range would give (0.0).
        assert not np.allclose(out[0], cmap(0.0))

    def test_nan_gets_alpha_zero(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        node.params.set("alpha", 0.8)
        out = node.evaluate({"x": _array([0.0, np.nan, 10.0])})
        rgba = out.quantity.value
        assert rgba[1, 3] == 0.0
        assert rgba[0, 3] == pytest.approx(0.8)
        assert rgba[2, 3] == pytest.approx(0.8)

    def test_alpha_param_broadcasts(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        node.params.set("alpha", 0.25)
        out = node.evaluate({"x": _array([1.0, 2.0, 3.0])})
        np.testing.assert_allclose(out.quantity.value[:, 3], 0.25)

    def test_blank_alpha_param_defaults_to_opaque(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        node.params.set("alpha", None)
        out = node.evaluate({"x": _array([1.0, 2.0, 3.0])})
        np.testing.assert_allclose(out.quantity.value[:, 3], 1.0)

    def test_alpha_port_scalar_override(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        out = node.evaluate(
            {"x": _array([1.0, 2.0]), "alpha": Number(u.Quantity(0.4, D))}
        )
        np.testing.assert_allclose(out.quantity.value[:, 3], 0.4)

    def test_alpha_port_array_override(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        alpha = _array([0.1, 0.9], unit=D)
        out = node.evaluate({"x": _array([1.0, 2.0]), "alpha": alpha})
        np.testing.assert_allclose(out.quantity.value[:, 3], [0.1, 0.9])

    def test_alpha_port_length_mismatch_errors(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        alpha = _array([0.1, 0.9, 0.5], unit=D)
        with pytest.raises(EvaluationError, match="alpha"):
            node.evaluate({"x": _array([1.0, 2.0]), "alpha": alpha})

    def test_stack_component_selection(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 10.0))
        pts = u.Quantity(np.linspace(1.0, 2.0, 3), u.R_sun)
        ds = StackDataset(
            pts, pts, pts, {"speed": u.Quantity([0.0, 5.0, 10.0], u.km / u.s)}
        )
        node.refresh_domains({"x": ds})  # narrows "component"'s choices
        node.params.set("component", "speed")
        out = node.evaluate({"x": ds})
        assert out.quantity.value.shape == (3, 4)

    def test_grid_component_default(self):
        node = ColormapNode()
        node.params.set("clim", (0.0, 4.0))
        r = u.Quantity(np.linspace(1.0, 2.0, 2), u.R_sun)
        t = u.Quantity([0.1], u.rad)
        p = u.Quantity([0.2, 0.3], u.rad)
        values = u.Quantity(np.arange(4.0).reshape(2, 1, 2), u.G)
        grid = GridDataset(r, t, p, {"br": values})
        out = node.evaluate({"x": grid})
        assert out.quantity.value.shape == (4, 4)

    def test_log_scale_requires_positive_lower_limit(self):
        node = ColormapNode()
        node.params.set("clim", (-1.0, 10.0))
        node.params.set("log_scale", True)
        with pytest.raises(EvaluationError, match="log_scale"):
            node.evaluate({"x": _array([1.0, 2.0])})

    def test_log_scale_maps_correctly(self):
        import matplotlib
        from matplotlib.colors import LogNorm

        node = ColormapNode()
        node.params.set("clim", (1.0, 100.0))
        node.params.set("log_scale", True)
        node.params.set("cmap", "viridis")
        out = node.evaluate({"x": _array([1.0, 10.0, 100.0])})
        norm = LogNorm(vmin=1.0, vmax=100.0)
        cmap = matplotlib.colormaps["viridis"]
        expected = cmap(norm(np.array([1.0, 10.0, 100.0])))
        np.testing.assert_allclose(out.quantity.value, expected)

    def test_non_array_non_dataset_input_raises(self):
        node = ColormapNode()
        with pytest.raises(EvaluationError):
            node.evaluate({"x": object()})

    def test_custom_map_resolves(self):
        register_overlay(
            [CustomColormap("map", ((0.0, "#000000"), (1.0, "#ff0000")))]
        )
        node = ColormapNode()
        node.params.set("cmap", "@map")
        node.params.set("clim", (0.0, 10.0))
        rgba = node.evaluate({"x": _array([0.0, 10.0])}).quantity.value
        np.testing.assert_allclose(rgba[0, :3], (0, 0, 0), atol=1e-6)
        np.testing.assert_allclose(rgba[1, :3], (1, 0, 0), atol=1e-6)
        node.params.set("reverse", True)
        rgba = node.evaluate({"x": _array([0.0, 10.0])}).quantity.value
        np.testing.assert_allclose(rgba[0, :3], (1, 0, 0), atol=1e-6)

    def test_unknown_custom_map_fails(self):
        node = ColormapNode()
        node.params.set("cmap", "@nope")
        with pytest.raises(EvaluationError, match="unknown colormap '@nope'"):
            node.evaluate({"x": _array([0.0, 10.0])})

    def test_refresh_domains_narrows_component_choices(self):
        node = ColormapNode()
        pts = u.Quantity(np.linspace(1.0, 2.0, 3), u.R_sun)
        ds = StackDataset(pts, pts, pts, {"speed": u.Quantity([0.0, 1.0, 2.0], u.one)})
        node.refresh_domains({"x": ds})
        assert "speed" in node.params["component"].choices


# ---------------------------------------------------------------------------
# Random Colors
# ---------------------------------------------------------------------------


class TestRandomColors:
    def test_seed_determinism(self):
        a = RandomColorsNode()
        a.params.set("seed", 5)
        b = RandomColorsNode()
        b.params.set("seed", 5)
        np.testing.assert_array_equal(
            a.evaluate({}).quantity.value, b.evaluate({}).quantity.value
        )

    def test_different_seeds_differ(self):
        a = RandomColorsNode()
        a.params.set("seed", 1)
        b = RandomColorsNode()
        b.params.set("seed", 2)
        assert not np.array_equal(
            a.evaluate({}).quantity.value, b.evaluate({}).quantity.value
        )

    def test_default_shape_and_range(self):
        node = RandomColorsNode()
        out = node.evaluate({}).quantity.value
        assert out.shape == (32, 4)
        assert np.all((out[:, :3] >= 0.0) & (out[:, :3] <= 1.0))
        np.testing.assert_allclose(out[:, 3], 1.0)

    def test_n_param_controls_row_count(self):
        node = RandomColorsNode()
        node.params.set("n", 7)
        assert node.evaluate({}).quantity.value.shape == (7, 4)

    def test_like_array_first_dimension(self):
        node = RandomColorsNode()
        like = _array(np.zeros((5, 3)))
        assert node.evaluate({"like": like}).quantity.value.shape == (5, 4)

    def test_like_fieldlines_line_count(self):
        node = RandomColorsNode()
        fl = FieldLines(
            u.Quantity(np.ones((4, 6)), u.R_sun),
            u.Quantity(np.ones((4, 6)), u.rad),
            u.Quantity(np.ones((4, 6)), u.rad),
        )
        assert node.evaluate({"like": fl}).quantity.value.shape == (4, 4)

    def test_like_stack_point_count(self):
        node = RandomColorsNode()
        pts = u.Quantity(np.linspace(1.0, 2.0, 9), u.R_sun)
        ds = StackDataset(pts, pts, pts)
        assert node.evaluate({"like": ds}).quantity.value.shape == (9, 4)

    def test_like_grid_point_count(self):
        node = RandomColorsNode()
        r = u.Quantity(np.linspace(1.0, 2.0, 2), u.R_sun)
        t = u.Quantity(np.linspace(0.1, 1.0, 3), u.rad)
        p = u.Quantity([0.1], u.rad)
        grid = GridDataset(r, t, p, {"br": u.Quantity(np.ones((2, 3, 1)), u.G)})
        assert node.evaluate({"like": grid}).quantity.value.shape == (6, 4)

    def test_like_mesh_dataset_point_count(self):
        from _pva.base.mesh import to_mesh

        node = RandomColorsNode()
        r = u.Quantity(np.linspace(1.0, 2.0, 2), u.R_sun)
        t = u.Quantity(np.linspace(0.1, 1.0, 3), u.rad)
        p = u.Quantity([0.1, 0.2], u.rad)
        grid = GridDataset(r, t, p, {"br": u.Quantity(np.ones((2, 3, 2)), u.G)})
        mesh = to_mesh(grid)
        out = node.evaluate({"like": mesh}).quantity.value
        assert out.shape == (mesh.n_points, 4)

    def test_alpha_param_and_port(self):
        node = RandomColorsNode()
        node.params.set("alpha", 0.3)
        out = node.evaluate({}).quantity.value
        np.testing.assert_allclose(out[:, 3], 0.3)
        node2 = RandomColorsNode()
        out2 = node2.evaluate(
            {"alpha": Number(u.Quantity(0.6, D))}
        ).quantity.value
        np.testing.assert_allclose(out2[:, 3], 0.6)

    def test_blank_alpha_param_defaults_to_opaque(self):
        # A blanked alpha param must default to 1.0 (opaque), not 0.0 --
        # `value or 0.0` sends a deliberately-set 0.0 straight through
        # (harmlessly) but must not treat a blanked (None) value as 0.0.
        node = RandomColorsNode()
        node.params.set("alpha", None)
        out = node.evaluate({}).quantity.value
        np.testing.assert_allclose(out[:, 3], 1.0)

    def test_n_disabled_while_like_wired(self):
        graph = Graph()
        source = DatasetSource()
        node = RandomColorsNode()
        graph.add_node(source)
        graph.add_node(node)
        assert node.params["n"].enabled is True
        graph.expose_port(node.id, "like")  # catalog-eligible
        graph.connect(source.id, node.id, "like")
        assert node.params["n"].enabled is False
        graph.disconnect(node.id, "like")
        assert node.params["n"].enabled is True

    def test_bad_like_payload_raises(self):
        node = RandomColorsNode()
        with pytest.raises(EvaluationError, match="like"):
            node.evaluate({"like": object()})


# ---------------------------------------------------------------------------
# Compose RGBA
# ---------------------------------------------------------------------------


class TestComposeRgba:
    def test_number_channels_broadcast(self):
        node = ComposeRgbaNode()
        out = node.evaluate(
            {
                "r": Number(u.Quantity(1.0, D)),
                "g": Number(u.Quantity(0.5, D)),
                "b": Number(u.Quantity(0.0, D)),
            }
        ).quantity.value
        np.testing.assert_allclose(out, [[1.0, 0.5, 0.0, 1.0]])

    def test_array_channel_broadcasts_scalars(self):
        node = ComposeRgbaNode()
        out = node.evaluate(
            {
                "r": _array([1.0, 0.5, 0.0], unit=D),
                "g": Number(u.Quantity(0.2, D)),
                "b": Number(u.Quantity(0.0, D)),
            }
        ).quantity.value
        assert out.shape == (3, 4)
        np.testing.assert_allclose(out[:, 1], 0.2)

    def test_alpha_defaults_to_one(self):
        node = ComposeRgbaNode()
        out = node.evaluate(
            {
                "r": _array([1.0, 0.0], unit=D),
                "g": _array([1.0, 0.0], unit=D),
                "b": _array([1.0, 0.0], unit=D),
            }
        ).quantity.value
        np.testing.assert_allclose(out[:, 3], 1.0)

    def test_alpha_channel_honored(self):
        node = ComposeRgbaNode()
        out = node.evaluate(
            {
                "r": _array([1.0, 0.0], unit=D),
                "g": _array([1.0, 0.0], unit=D),
                "b": _array([1.0, 0.0], unit=D),
                "a": _array([0.5, 0.25], unit=D),
            }
        ).quantity.value
        np.testing.assert_allclose(out[:, 3], [0.5, 0.25])

    def test_input_range_0_255_divides(self):
        node = ComposeRgbaNode()
        node.params.set("input_range", "0-255")
        out = node.evaluate(
            {
                "r": Number(u.Quantity(255.0, D)),
                "g": Number(u.Quantity(0.0, D)),
                "b": Number(u.Quantity(0.0, D)),
            }
        ).quantity.value
        np.testing.assert_allclose(out, [[1.0, 0.0, 0.0, 1.0]])

    def test_mismatched_array_lengths_error(self):
        node = ComposeRgbaNode()
        with pytest.raises(EvaluationError, match="expected"):
            node.evaluate(
                {
                    "r": _array([1.0, 0.0, 0.5], unit=D),
                    "g": _array([1.0, 0.0], unit=D),
                    "b": Number(u.Quantity(0.0, D)),
                }
            )

    def test_out_of_range_values_are_clipped(self):
        node = ComposeRgbaNode()
        out = node.evaluate(
            {
                "r": Number(u.Quantity(1.5, D)),
                "g": Number(u.Quantity(-0.5, D)),
                "b": Number(u.Quantity(0.5, D)),
            }
        ).quantity.value
        np.testing.assert_allclose(out, [[1.0, 0.0, 0.5, 1.0]])

    def test_non_number_non_array_channel_raises(self):
        node = ComposeRgbaNode()
        with pytest.raises(EvaluationError):
            node.evaluate({"r": object(), "g": 0.0, "b": 0.0})


# ---------------------------------------------------------------------------
# End-to-end: feeding the Plot node's colors port
# ---------------------------------------------------------------------------


class TestFeedsPlotColorsPort:
    def test_colormap_output_accepted_by_plot_colors_port(self):
        plot = PlotNode()
        assert plot.inputs["colors"].accepts(Kind("primitive", "array"))
        node = ColormapNode()
        node.params.set("clim", (0.0, 1.0))
        out = node.evaluate({"x": _array([0.0, 1.0])})
        assert out.quantity.value.shape == (2, 4)
