"""Tests for base/nodes/functions/resample.py (Downsample / Upsample)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, GridDataset, StackDataset, SurfaceDataset
from _pva.base import NODE_REGISTRY
from _pva.base.dataset import FieldLines
from _pva.base.mesh import to_mesh
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.functions import DownsampleNode, UpsampleNode
from _pva.base.nodes.functions.resample import (
    random_indices,
    stride_indices,
    upsample_grid,
    upsample_line,
)
from _pva.tests.helpers import make_grid, make_surface
from _pva.views import menu_tree


def _stack(n: int = 10) -> StackDataset:
    """A 1-D stack whose ``idx`` value array equals each point's own
    index -- lets a downsample test verify point/value alignment."""
    idx = np.arange(n, dtype=float)
    return StackDataset(
        u.Quantity(idx, u.R_sun),
        u.Quantity(idx, u.rad),
        u.Quantity(idx, u.rad),
        {"idx": u.Quantity(idx, u.one)},
    )


def _fieldlines(n_lines: int = 2, n_points: int = 3) -> FieldLines:
    shape = (n_lines, n_points)
    r = np.arange(1.0, 1.0 + n_points)[None, :].repeat(n_lines, axis=0)
    t = np.full(shape, 0.5)
    p = np.linspace(0.1, 0.4, n_points)[None, :].repeat(n_lines, axis=0)
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    return FieldLines(
        u.Quantity(r, u.R_sun),
        u.Quantity(t, u.rad),
        u.Quantity(p, u.rad),
        {"integral": u.Quantity(values, u.G)},
    )


def _nan_padded_fieldlines() -> FieldLines:
    """Two lines, width 4: line 0 is fully finite; line 1's last point
    is NaN-padded (the mapflpy trace-buffer convention)."""
    r = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, np.nan]])
    t = np.full((2, 4), 0.6)
    p = np.array([[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, np.nan]])
    values = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, np.nan]])
    return FieldLines(
        u.Quantity(r, u.R_sun),
        u.Quantity(t, u.rad),
        u.Quantity(p, u.rad),
        {"integral": u.Quantity(values, u.G)},
    )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    @pytest.mark.parametrize(
        "name, cls",
        [("Downsample", DownsampleNode), ("Upsample", UpsampleNode)],
    )
    def test_registered(self, name, cls):
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Dataset")
        assert cls.type_name == name
        cls()  # zero-arg constructible

    def test_icons_resolve(self):
        pytest.importorskip("qtawesome")
        import json
        from pathlib import Path

        import qtawesome as qta

        fonts_dir = Path(qta.__file__).parent / "fonts"
        charmaps = {
            prefix: set(json.loads((fonts_dir / charmap).read_text()))
            for prefix, _ttf, charmap in qta._BUNDLED_FONTS
        }
        for name in ("Downsample", "Upsample"):
            icon = NODE_REGISTRY.get(name).icon
            prefix, _, glyph = icon.partition(".")
            assert glyph in charmaps.get(prefix, set()), icon

    def test_dataset_submenu_lists_all_four(self):
        tree = menu_tree(NODE_REGISTRY)
        dataset_menu = tree["submenus"]["Functions"]["submenus"]["Dataset"]
        assert set(dataset_menu["actions"]) >= {
            "Set Scale",
            "Set Values",
            "Downsample",
            "Upsample",
        }


# ---------------------------------------------------------------------------
# random_indices / stride_indices
# ---------------------------------------------------------------------------


class TestRandomIndices:
    def test_no_replacement_sorted(self):
        idx = random_indices(20, count=8, fraction=None, seed=1)
        assert idx.size == 8
        assert len(set(idx.tolist())) == 8
        assert np.all(np.diff(idx) > 0)

    def test_count_wins_over_fraction(self):
        idx = random_indices(10, count=3, fraction=0.9, seed=1)
        assert idx.size == 3

    def test_fraction_used_when_count_none(self):
        idx = random_indices(10, count=None, fraction=0.3, seed=1)
        assert idx.size == 3

    def test_seeded_reproducible(self):
        a = random_indices(50, count=10, fraction=None, seed=7)
        b = random_indices(50, count=10, fraction=None, seed=7)
        np.testing.assert_array_equal(a, b)

    def test_unseeded_draws_differ(self):
        a = random_indices(10_000, count=100, fraction=None, seed=None)
        b = random_indices(10_000, count=100, fraction=None, seed=None)
        assert not np.array_equal(a, b)

    def test_count_exceeds_n_raises(self):
        with pytest.raises(ValueError):
            random_indices(5, count=10, fraction=None, seed=None)


class TestStrideIndices:
    def test_stride_sequence(self):
        np.testing.assert_array_equal(stride_indices(10, 3), [0, 3, 6, 9])

    def test_stride_one_is_identity(self):
        np.testing.assert_array_equal(stride_indices(4, 1), [0, 1, 2, 3])


# ---------------------------------------------------------------------------
# Downsample
# ---------------------------------------------------------------------------


class TestDownsampleStack1D:
    def test_random_with_seed_aligns_values_to_points(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 4)
        node.params.set("seed", 3)
        out = node.evaluate({"x": _stack(10)})
        assert out.shape == (4,)
        # idx value array equals each point's own r (both were seeded
        # from the same index range) -- values stayed aligned to points.
        np.testing.assert_array_equal(out.r.value, out.values["idx"].value)

    def test_fraction_path(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", None)
        node.params.set("fraction", 0.4)
        node.params.set("seed", 1)
        out = node.evaluate({"x": _stack(10)})
        assert out.shape == (4,)

    def test_stride_path(self):
        node = DownsampleNode()
        node.params.set("mode", "stride")
        node.params.set("stride", 3)
        out = node.evaluate({"x": _stack(10)})
        np.testing.assert_array_equal(out.r.value, [0.0, 3.0, 6.0, 9.0])

    def test_random_carries_time(self):
        s = _stack(10)
        s = StackDataset(s.r, s.t, s.p, dict(s.values), time=u.Quantity(s.r.value, u.day))
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 4)
        node.params.set("seed", 3)
        out = node.evaluate({"x": s})
        np.testing.assert_array_equal(out.time.value, out.r.value)

    def test_stride_carries_time(self):
        s = _stack(10)
        s = StackDataset(s.r, s.t, s.p, dict(s.values), time=u.Quantity(s.r.value, u.day))
        node = DownsampleNode()
        node.params.set("mode", "stride")
        node.params.set("stride", 3)
        out = node.evaluate({"x": s})
        np.testing.assert_array_equal(out.time.value, [0.0, 3.0, 6.0, 9.0])

    def test_empty_result_raises(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", None)
        node.params.set("fraction", 0.0)
        with pytest.raises(EvaluationError):
            node.evaluate({"x": _stack(10)})

    def test_count_exceeds_population_raises(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 100)
        with pytest.raises(EvaluationError):
            node.evaluate({"x": _stack(10)})


class TestDownsampleFieldLines:
    def test_random_selects_a_subset_of_lines(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 2)
        node.params.set("seed", 5)
        out = node.evaluate({"x": _fieldlines(n_lines=5, n_points=4)})
        assert isinstance(out, FieldLines)
        assert out.n_lines == 2
        assert out.n_points == 4

    def test_stride_thins_points_per_line(self):
        node = DownsampleNode()
        node.params.set("mode", "stride")
        node.params.set("stride", 2)
        out = node.evaluate({"x": _fieldlines(n_lines=3, n_points=5)})
        assert isinstance(out, FieldLines)
        assert out.n_lines == 3
        assert out.n_points == 3  # stride_indices(5, 2) == [0, 2, 4]

    def test_random_re_indexes_time_with_lines(self):
        fl = _fieldlines(n_lines=5, n_points=4)
        fl = FieldLines(
            fl.r, fl.t, fl.p, dict(fl.values), time=u.Quantity(np.arange(5.0), u.day)
        )
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 2)
        node.params.set("seed", 5)
        out = node.evaluate({"x": fl})
        assert out.time is not None and out.time.size == 2

    def test_stride_leaves_time_unchanged(self):
        fl = _fieldlines(n_lines=3, n_points=5)
        fl = FieldLines(
            fl.r, fl.t, fl.p, dict(fl.values), time=u.Quantity([0.0, 1.0, 2.0], u.day)
        )
        node = DownsampleNode()
        node.params.set("mode", "stride")
        node.params.set("stride", 2)
        out = node.evaluate({"x": fl})
        np.testing.assert_allclose(out.time.value, [0.0, 1.0, 2.0])


class TestDownsampleSurface:
    def test_random_drops_faces(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 3)
        node.params.set("seed", 2)
        surf = make_surface(n=6, nvals=1)
        out = node.evaluate({"x": surf})
        assert type(out) is StackDataset  # faces rule: point count changed
        assert out.shape == (3,)
        assert set(out.values) == set(surf.values)
        for name in out.values:
            assert out.values[name].shape == (3,)


class TestDownsampleGrid:
    def test_stride_per_axis_stays_a_grid(self):
        node = DownsampleNode()
        node.params.set("mode", "stride")
        node.params.set("stride_r", 2)
        node.params.set("stride_t", 1)
        node.params.set("stride_p", 3)
        grid = make_grid(nr=5, nt=4, nphi=7, nvals=1)
        out = node.evaluate({"x": grid})
        assert isinstance(out, GridDataset)
        assert out.shape == (
            stride_indices(5, 2).size,
            stride_indices(4, 1).size,
            stride_indices(7, 3).size,
        )
        for value in out.values.values():
            assert value.shape == out.shape

    def test_random_flattens_to_a_1d_stack(self):
        node = DownsampleNode()
        node.params.set("mode", "random")
        node.params.set("count", 6)
        node.params.set("seed", 4)
        grid = make_grid(nr=3, nt=3, nphi=3, nvals=1)
        out = node.evaluate({"x": grid})
        assert type(out) is StackDataset
        assert out.shape == (6,)


class TestDownsampleVisibleParams:
    def test_unknown_subtype_random_mode_hides_every_stride_row(self):
        assert DownsampleNode().visible_params() == ("mode", "count", "fraction", "seed")

    def test_unknown_subtype_stride_mode_shows_both_stride_sets(self):
        node = DownsampleNode()
        node.params.set("mode", "stride")
        assert node.visible_params() == (
            "mode", "stride", "stride_r", "stride_t", "stride_p"
        )

    def test_mesh_subtype_follows_mode(self):
        node = DownsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "mesh"),))
        assert node.visible_params() == ("mode", "count", "fraction", "seed")
        node.params.set("mode", "stride")
        assert node.visible_params() == (
            "mode", "stride", "stride_r", "stride_t", "stride_p"
        )

    def test_switching_mode_back_to_random_restores_the_random_rows(self):
        node = DownsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "grid"),))
        node.params.set("mode", "stride")
        node.params.set("mode", "random")
        assert node.visible_params() == ("mode", "count", "fraction", "seed")

    def test_random_mode(self):
        node = DownsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "stack"),))
        assert node.visible_params() == ("mode", "count", "fraction", "seed")

    def test_grid_stride_mode(self):
        node = DownsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "grid"),))
        node.params.set("mode", "stride")
        assert node.visible_params() == ("mode", "stride_r", "stride_t", "stride_p")

    def test_stack_stride_mode(self):
        node = DownsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "stack"),))
        node.params.set("mode", "stride")
        assert node.visible_params() == ("mode", "stride")

    def test_surface_stride_mode(self):
        node = DownsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "surface"),))
        node.params.set("mode", "stride")
        assert node.visible_params() == ("mode", "stride")


class TestDownsampleMeshCoercion:
    def test_mesh_input_demoted_then_strided(self):
        node = DownsampleNode()
        node.params.set("mode", "stride")
        node.params.set("stride_r", 2)
        grid = make_grid(nr=4, nt=3, nphi=2, nvals=1)
        mesh_ds = to_mesh(grid)
        coerced = node.coerce_inputs({"x": mesh_ds})
        assert isinstance(coerced["x"], GridDataset)
        out = node.evaluate(coerced)
        assert isinstance(out, GridDataset)
        assert out.shape[0] == stride_indices(4, 2).size


# ---------------------------------------------------------------------------
# Upsample: pure helpers
# ---------------------------------------------------------------------------


class TestUpsampleLine:
    def test_linear_doubles_minus_one_and_hits_midpoints(self):
        xyz = np.array([[0.0, 2.0, 4.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        xyz_new, values_new = upsample_line(xyz, {}, factor=2, method="linear")
        assert xyz_new.shape == (3, 5)  # (3 - 1) * 2 + 1
        np.testing.assert_allclose(xyz_new[0], [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_pchip_monotone_data_stays_monotone(self):
        xyz = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0], [0.0] * 4])
        xyz_new, _values = upsample_line(xyz, {}, factor=3, method="pchip")
        assert np.all(np.diff(xyz_new[0]) >= 0)

    def test_cubic_monotone_data_stays_monotone(self):
        xyz = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0], [0.0] * 4])
        xyz_new, _values = upsample_line(xyz, {}, factor=3, method="cubic")
        assert np.all(np.diff(xyz_new[0]) >= -1e-9)

    def test_values_interpolate_alongside_geometry(self):
        xyz = np.array([[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
        _xyz_new, values_new = upsample_line(
            xyz, {"v": np.array([0.0, 10.0])}, factor=2, method="linear"
        )
        np.testing.assert_allclose(values_new["v"], [0.0, 5.0, 10.0])


class TestUpsampleGridHelper:
    def test_shapes_and_singleton_axis(self):
        r = np.array([1.0])
        t = np.linspace(0.0, 1.0, 3)
        p = np.linspace(0.0, 1.0, 2)
        values = {"v": np.arange(1 * 3 * 2, dtype=float).reshape(1, 3, 2)}
        r_new, t_new, p_new, values_new = upsample_grid(r, t, p, values, 2, "linear")
        assert r_new.shape == (1,)
        assert t_new.shape == (5,)
        assert p_new.shape == (3,)
        assert values_new["v"].shape == (1, 5, 3)

    def test_per_interval_subdivision_on_a_stretched_axis(self):
        # Each interval gets its own evenly spaced subdivision -- a
        # uniform linspace over the overall range would instead give
        # [1, 1.667, 2.333, 3, 3.667, 4.333, 5], losing the original
        # samples and the axis's local density.
        r = np.array([1.0, 1.2, 2.0, 5.0])
        trivial = np.array([0.0])
        r_new, _t_new, _p_new, _values_new = upsample_grid(
            r, trivial, trivial, {}, 2, "linear"
        )
        np.testing.assert_allclose(r_new, [1.0, 1.1, 1.2, 1.6, 2.0, 3.5, 5.0])

    def test_original_samples_survive_refinement(self):
        r = np.array([1.0, 1.2, 2.0, 5.0])
        trivial = np.array([0.0])
        r_new, _t_new, _p_new, _values_new = upsample_grid(
            r, trivial, trivial, {}, 3, "linear"
        )
        assert np.isin(r, r_new).all()


# ---------------------------------------------------------------------------
# Upsample: node evaluate
# ---------------------------------------------------------------------------


class TestUpsampleFieldLines:
    def test_factor_refines_uniform_lines(self):
        node = UpsampleNode()
        node.params.set("factor", 3)
        node.params.set("line_method", "linear")
        out = node.evaluate({"x": _fieldlines(n_lines=2, n_points=3)})
        assert isinstance(out, FieldLines)
        assert out.n_points == (3 - 1) * 3 + 1
        assert out.values["integral"].shape == out.r.shape

    def test_nan_padded_line_keeps_its_tail_nan(self):
        node = UpsampleNode()
        node.params.set("factor", 2)
        node.params.set("line_method", "linear")
        out = node.evaluate({"x": _nan_padded_fieldlines()})
        assert isinstance(out, FieldLines)
        full_width = (4 - 1) * 2 + 1  # line 0's finite prefix is 4 points
        short_width = (3 - 1) * 2 + 1  # line 1's finite prefix is 3 points
        assert out.n_points == full_width
        assert np.all(np.isfinite(out.r.value[0]))
        assert np.all(np.isfinite(out.r.value[1, :short_width]))
        assert np.all(np.isnan(out.r.value[1, short_width:]))
        assert np.all(np.isnan(out.values["integral"].value[1, short_width:]))

    def test_r_unit_restored_after_cartesian_round_trip(self):
        # The geometry round-trips through native (R_sun, rad) space
        # (_axis_native / _requantify_axis) -- a non-native r unit must
        # come back out as itself, not silently left in R_sun.
        r = np.array([[100.0, 200.0, 300.0]])
        t = np.full((1, 3), 0.5)
        p = np.linspace(0.1, 0.4, 3)[None, :]
        line = FieldLines(
            u.Quantity(r, u.km), u.Quantity(t, u.rad), u.Quantity(p, u.rad), {}
        )
        node = UpsampleNode()
        node.params.set("factor", 2)
        out = node.evaluate({"x": line})
        assert out.r.unit == u.km

    def test_phi_seam_interpolates_the_short_way(self):
        r = np.array([[1.0, 1.0]])
        t = np.array([[1.0, 1.0]])
        p = np.array([[6.2, 0.1]])
        line = FieldLines(
            u.Quantity(r, u.R_sun), u.Quantity(t, u.rad), u.Quantity(p, u.rad), {}
        )
        node = UpsampleNode()
        node.params.set("factor", 2)
        out = node.evaluate({"x": line})
        midpoint = out.p.value[0, 1]
        assert not np.isclose(midpoint, np.pi, atol=0.5)

    def test_time_scale_unchanged_the_entry_axis_is_untouched(self):
        # Refining points *within* each line doesn't touch the line
        # count (the entry axis) -- the time scale carries through
        # verbatim.
        fl = _fieldlines(n_lines=2, n_points=3)
        fl = FieldLines(
            fl.r, fl.t, fl.p, dict(fl.values), time=u.Quantity([0.0, 1.0], u.day)
        )
        node = UpsampleNode()
        node.params.set("factor", 3)
        out = node.evaluate({"x": fl})
        np.testing.assert_allclose(out.time.value, [0.0, 1.0])


class TestUpsampleStack1D:
    def test_flat_stack_is_one_polyline(self):
        # An Accumulator's picked points (a 1-D stack) refine along
        # their point order and come back as a 1-D plain stack.
        stk = _stack(5)
        node = UpsampleNode()
        node.params.set("factor", 3)
        node.params.set("line_method", "linear")
        out = node.evaluate({"x": stk})
        assert type(out) is StackDataset
        assert out.r.ndim == 1
        assert out.r.shape == ((5 - 1) * 3 + 1,)
        assert out.values["idx"].shape == out.r.shape
        # endpoints survive; the value array interpolates on the index
        np.testing.assert_allclose(out.r.value[[0, -1]], stk.r.value[[0, -1]])
        np.testing.assert_allclose(out.values["idx"].value[:4], [0, 1 / 3, 2 / 3, 1])

    def test_single_point_raises(self):
        stk = _stack(1)
        node = UpsampleNode()
        with pytest.raises(EvaluationError, match="fewer than 2"):
            node.evaluate({"x": stk})

    def test_time_scale_interpolates_linearly_even_under_pchip_geometry(self):
        # A 1-D stack's points *are* its entries -- refining the
        # point count also refines the time scale, always linearly
        # (np.interp) regardless of line_method, so it stays monotonic
        # even when the geometry itself refines with pchip/cubic.
        stk = _stack(5)
        stk = StackDataset(
            stk.r, stk.t, stk.p, dict(stk.values), time=u.Quantity(stk.r.value, u.day)
        )
        node = UpsampleNode()
        node.params.set("factor", 3)
        node.params.set("line_method", "pchip")
        out = node.evaluate({"x": stk})
        assert out.time is not None
        np.testing.assert_allclose(out.time.value[[0, -1]], [0.0, 4.0])
        assert np.all(np.diff(out.time.value) > 0)
        np.testing.assert_allclose(out.time.value[:4], [0, 1 / 3, 2 / 3, 1])


class TestUpsampleGridNode:
    def test_factor_two_linear_scales_and_midpoint_mean(self):
        r = u.Quantity([1.0, 2.0], u.R_sun)
        t = u.Quantity([0.0, 1.0], u.rad)
        p = u.Quantity([0.0, 1.0], u.rad)
        # A genuinely additive-linear field: trilinear interpolation
        # reproduces it exactly, so the midpoint equals the mean of
        # the nearest corner values.
        values = np.zeros((2, 2, 2))
        for i, rv in enumerate((1.0, 2.0)):
            for j, tv in enumerate((0.0, 1.0)):
                for k, pv in enumerate((0.0, 1.0)):
                    values[i, j, k] = rv + tv + pv
        grid = GridDataset(r, t, p, {"v": u.Quantity(values, u.G)})
        node = UpsampleNode()
        node.params.set("factor", 2)
        node.params.set("grid_method", "linear")
        out = node.evaluate({"x": grid})
        assert out.shape == (3, 3, 3)
        np.testing.assert_allclose(out.r.value, [1.0, 1.5, 2.0])
        mean_of_corners = np.mean(values)
        assert out.values["v"].value[1, 1, 1] == pytest.approx(mean_of_corners)

    def test_vector_grid_keeps_three_arrays(self):
        grid = make_grid(nr=2, nt=2, nphi=2, nvals=3, names=["vr", "vt", "vp"])
        node = UpsampleNode()
        node.params.set("factor", 2)
        out = node.evaluate({"x": grid})
        assert set(out.values) == {"vr", "vt", "vp"}
        for value in out.values.values():
            assert value.shape == out.shape


class TestUpsampleSurfaceNode:
    def test_subdivide_linear_quadruples_faces(self):
        surf = make_surface(n=4, nvals=1)
        node = UpsampleNode()
        node.params.set("subdivisions", 1)
        node.params.set("surface_method", "linear")
        out = node.evaluate({"x": surf})
        assert isinstance(out, SurfaceDataset)
        assert out.n_faces == surf.n_faces * 4
        assert set(out.values) == set(surf.values)


class TestUpsampleVisibleParams:
    def test_unknown_subtype_shows_everything(self):
        assert UpsampleNode().visible_params() is None

    def test_grid_subtype(self):
        node = UpsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "grid"),))
        assert node.visible_params() == ("factor", "grid_method")

    def test_surface_subtype(self):
        node = UpsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "surface"),))
        assert node.visible_params() == ("subdivisions", "surface_method")

    def test_stack_subtype(self):
        node = UpsampleNode()
        node.on_input_kinds("x", (Kind("dataset", "stack"),))
        assert node.visible_params() == ("factor", "line_method")


class TestUpsampleMeshCoercion:
    def test_mesh_input_demoted_then_refined(self):
        node = UpsampleNode()
        node.params.set("factor", 2)
        node.params.set("grid_method", "linear")
        grid = make_grid(nr=3, nt=2, nphi=2, nvals=1)
        mesh_ds = to_mesh(grid)
        coerced = node.coerce_inputs({"x": mesh_ds})
        assert isinstance(coerced["x"], GridDataset)
        out = node.evaluate(coerced)
        assert isinstance(out, GridDataset)
        assert out.shape[0] == (3 - 1) * 2 + 1
