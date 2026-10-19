"""Tests for the Datasets > Point Generation nodes (SCHEMA): Fibonacci
Sphere, Cartesian Grid, Spherical Wedge."""

from __future__ import annotations

import math

import astropy.units as u
import numpy as np
import pytest

from _pva.base import NODE_REGISTRY, EvaluationError, ValidationError
from _pva.base.dataset import FieldLines, GridDataset, StackDataset
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.functions.pointclouds import (
    CartesianGridNode,
    FibonacciSphereNode,
    SphericalWedgeNode,
    seed_points,
)

#: The 1 × 2 × 3 grid of the SCHEMA example: k = 6 input points.
GRID = GridDataset(np.array([1.5]), np.linspace(0.5, 1.0, 2), np.linspace(0.0, 1.0, 3))


def _native(q: u.Quantity, target: u.UnitBase) -> np.ndarray:
    if q.unit.physical_type == "dimensionless":
        return np.asarray(q.value, dtype=float)
    return np.asarray(q.to(target).value, dtype=float)


def _xyz(stack: StackDataset) -> np.ndarray:
    r = _native(stack.r, u.R_sun)
    t = _native(stack.t, u.rad)
    p = _native(stack.p, u.rad)
    return np.stack(
        (r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t))
    )


# ---------------------------------------------------------------------------
# Registration and shared contract
# ---------------------------------------------------------------------------


class TestRegistration:
    @pytest.mark.parametrize(
        "name, cls",
        [
            ("Fibonacci Sphere", FibonacciSphereNode),
            ("Cartesian Grid", CartesianGridNode),
            ("Spherical Wedge", SphericalWedgeNode),
        ],
    )
    def test_registered_as_datasets(self, name, cls):
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "datasets"
        assert spec.menu_path == ("Datasets", "Point Generation")

    def test_shared_contract(self):
        # center/n/radius are each catalog-eligible (SCHEMA § parameter
        # ports) -- opt-in, unexposed by default; x is optional (SCHEMA,
        # Datasets > Point Generation).
        node = FibonacciSphereNode()
        assert set(node.inputs) == {"x"}
        assert node.inputs["x"].optional is True
        assert set(node.port_catalog()) == {"center", "n", "radius"}
        assert node.inputs["x"].accepts(Kind("dataset", "grid"))
        assert node.inputs["x"].accepts(Kind("dataset", "stack"))
        assert node.output_kind() == Kind("dataset", "stack")
        assert "include_seeds" in node.params
        assert node.params["center"].value == pytest.approx((1.0, math.pi / 2, 0.0))

    def test_non_dataset_input_raises(self):
        node = FibonacciSphereNode()
        with pytest.raises(EvaluationError, match="requires a dataset"):
            node.evaluate({"x": object()})


# ---------------------------------------------------------------------------
# x unwired: center is the single seed
# ---------------------------------------------------------------------------

_ALL_TYPES = (FibonacciSphereNode, CartesianGridNode, SphericalWedgeNode)


class TestCenterSeed:
    """``x`` unwired: the ``center`` parameter is the single seed
    (SCHEMA, Datasets > Point Generation)."""

    @pytest.mark.parametrize("cls", _ALL_TYPES)
    def test_unwired_yields_one_lattice_around_center(self, cls):
        node = cls()
        node.params.set("center", (2.0, 1.0, 0.5))
        out = node.evaluate({})
        assert isinstance(out, StackDataset)
        assert out.shape[0] > 0

    @pytest.mark.parametrize("cls", _ALL_TYPES)
    def test_include_seeds_prepends_the_center(self, cls):
        node = cls()
        node.params.set("include_seeds", True)
        node.params.set("center", (2.0, 1.0, 0.5))
        out = node.evaluate({})
        assert out.r.value[0] == pytest.approx(2.0)
        assert out.t.value[0] == pytest.approx(1.0)
        assert out.p.value[0] == pytest.approx(0.5)

    @pytest.mark.parametrize("cls", _ALL_TYPES)
    def test_blank_center_raises_naming_the_parameter(self, cls):
        node = cls()
        node.params.set("center", None)
        with pytest.raises(EvaluationError, match="center"):
            node.evaluate({})

    @pytest.mark.parametrize("cls", _ALL_TYPES)
    def test_wired_x_output_unchanged_center_ignored(self, cls):
        baseline = cls()
        out_baseline = baseline.evaluate({"x": GRID})

        node = cls()
        node.params.set("center", (9.0, 9.0, 9.0))  # would fail if ever used
        out_wired = node.evaluate({"x": GRID})

        assert np.array_equal(out_wired.r.value, out_baseline.r.value)
        assert np.array_equal(out_wired.t.value, out_baseline.t.value)
        assert np.array_equal(out_wired.p.value, out_baseline.p.value)


# ---------------------------------------------------------------------------
# Seed extraction
# ---------------------------------------------------------------------------


class TestSeedPoints:
    def test_grid_meshgrid_c_order(self):
        seeds = seed_points(GRID)
        assert seeds.shape == (3, 6)
        # C order: p varies fastest.
        assert np.allclose(seeds[2, :3], [0.0, 0.5, 1.0])
        assert np.allclose(seeds[1, :3], 0.5)

    def test_stack_flattens_and_drops_nonfinite(self):
        lines = FieldLines(
            u.Quantity([[1.0, np.nan]], u.R_sun),
            u.Quantity([[0.5, 0.5]], u.rad),
            u.Quantity([[0.1, 0.2]], u.rad),
        )
        seeds = seed_points(lines)
        assert seeds.shape == (3, 1)

    def test_units_convert_to_native(self):
        grid = GridDataset(
            u.Quantity([1.0], u.AU),
            u.Quantity([90.0], u.deg),
            u.Quantity([180.0], u.deg),
        )
        seeds = seed_points(grid)
        assert seeds[0, 0] == pytest.approx((1.0 * u.AU).to(u.R_sun).value)
        assert seeds[1, 0] == pytest.approx(np.pi / 2)

    def test_incompatible_unit_raises(self):
        grid = GridDataset(u.Quantity([1.0], u.s), np.array([0.5]), np.array([0.1]))
        with pytest.raises(ValidationError, match="does not convert"):
            seed_points(grid)

    def test_all_nan_raises(self):
        stack = StackDataset(np.array([np.nan]), np.array([0.5]), np.array([0.1]))
        with pytest.raises(ValidationError, match="no finite input points"):
            seed_points(stack)


# ---------------------------------------------------------------------------
# Fibonacci sphere
# ---------------------------------------------------------------------------


class TestFibonacciSphere:
    def test_schema_example_column_stack(self):
        """The SCHEMA example: a 1 × 2 × 3 meshgrid × 5 points → 30."""
        node = FibonacciSphereNode()
        node.params.set("n", 5)
        out = node.evaluate({"x": GRID})
        assert isinstance(out, StackDataset)
        assert out.shape == (30,)
        assert out.r.unit == u.R_sun and out.t.unit == u.rad
        assert not out.values  # mesh variant

    def test_points_lie_on_the_sphere(self):
        node = FibonacciSphereNode()
        node.params.set("n", 16)
        node.params.set("radius", 0.02)
        stack = StackDataset(np.array([1.5]), np.array([1.0]), np.array([2.0]))
        out = node.evaluate({"x": stack})
        center = _xyz(StackDataset(np.array([1.5]), np.array([1.0]), np.array([2.0])))
        distances = np.linalg.norm(_xyz(out) - center, axis=0)
        assert np.allclose(distances, 0.02)

    def test_include_seeds_prepends_each_seed(self):
        node = FibonacciSphereNode()
        node.params.set("n", 5)
        node.params.set("include_seeds", True)
        out = node.evaluate({"x": GRID})
        assert out.shape == (36,)  # 6 * (5 + 1)
        seeds = seed_points(GRID)
        # Each block of 6 starts with its seed point.
        for k in range(6):
            assert out.r.value[6 * k] == pytest.approx(seeds[0, k])
            assert out.t.value[6 * k] == pytest.approx(seeds[1, k])
            assert out.p.value[6 * k] == pytest.approx(seeds[2, k])

    def test_deterministic(self):
        node = FibonacciSphereNode()
        a = node.evaluate({"x": GRID})
        b = node.evaluate({"x": GRID})
        assert np.array_equal(a.r.value, b.r.value)
        assert np.array_equal(a.p.value, b.p.value)

    def test_output_ranges_valid(self):
        node = FibonacciSphereNode()
        node.params.set("radius", 0.5)
        out = node.evaluate({"x": GRID})
        assert float(out.t.value.min()) >= 0.0
        assert float(out.t.value.max()) <= np.pi
        assert float(out.p.value.min()) >= 0.0
        assert float(out.p.value.max()) < 2.0 * np.pi


# ---------------------------------------------------------------------------
# Cartesian grid
# ---------------------------------------------------------------------------


class TestCartesianGrid:
    def test_counts_multiply(self):
        node = CartesianGridNode()
        node.params.set("nx", 2)
        node.params.set("ny", 3)
        node.params.set("nz", 1)
        out = node.evaluate({"x": GRID})
        assert out.shape == (36,)  # 6 * (2 * 3 * 1)

    def test_declares_per_axis_widths_not_extent(self):
        node = CartesianGridNode()
        assert "extent" not in node.params
        for name, axis in (("dx", "x"), ("dy", "y"), ("dz", "z")):
            param = node.params[name]
            assert param.value == pytest.approx(0.1)
            assert param.unit == "R_sun"
            assert param.minimum == 0.0
            assert param.label == f"{axis} Width"

    def test_widths_bound_offsets_per_axis(self):
        node = CartesianGridNode()
        for name in ("nx", "ny", "nz"):
            node.params.set(name, 2)
        for name, width in (("dx", 0.2), ("dy", 0.4), ("dz", 0.6)):
            node.params.set(name, width)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([0.0]))
        out = node.evaluate({"x": stack})
        offsets = _xyz(out) - _xyz(stack)
        assert np.allclose(
            np.abs(offsets), np.array([[0.1], [0.2], [0.3]])
        )  # corners of the box

    def test_singular_axis_stays_centered(self):
        node = CartesianGridNode()
        node.params.set("nx", 1)
        node.params.set("ny", 1)
        node.params.set("nz", 1)
        stack = StackDataset(np.array([2.0]), np.array([1.2]), np.array([0.3]))
        out = node.evaluate({"x": stack})
        assert out.shape == (1,)
        assert out.r.value[0] == pytest.approx(2.0)
        assert out.t.value[0] == pytest.approx(1.2)
        assert out.p.value[0] == pytest.approx(0.3)

    def test_spherical_mask_is_the_inscribed_ellipsoid(self):
        node = CartesianGridNode()
        for name in ("nx", "ny", "nz"):
            node.params.set(name, 3)
        widths = (0.2, 0.4, 0.6)
        for name, width in zip(("dx", "dy", "dz"), widths):
            node.params.set(name, width)
        node.params.set("spherical", True)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([0.0]))
        out = node.evaluate({"x": stack})
        assert out.shape == (7,)  # center + 6 face centers
        offsets = _xyz(out) - _xyz(stack)
        halves = np.array(widths)[:, np.newaxis] / 2.0
        assert np.all(np.sum((offsets / halves) ** 2, axis=0) <= 1.0 + 1e-6)

    def test_spherical_mask_ignores_a_zero_width_axis(self):
        node = CartesianGridNode()
        for name in ("nx", "ny", "nz"):
            node.params.set(name, 3)
        node.params.set("dx", 0.0)
        node.params.set("spherical", True)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([0.0]))
        out = node.evaluate({"x": stack})
        # 3 x-copies of the 5-point (3 x 3 minus corners) disc in y/z
        assert out.shape == (15,)

    def test_spherical_mask_ignores_a_single_point_axis(self):
        node = CartesianGridNode()
        node.params.set("nx", 1)
        node.params.set("ny", 3)
        node.params.set("nz", 3)
        node.params.set("spherical", True)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([0.0]))
        out = node.evaluate({"x": stack})
        assert out.shape == (5,)

    def test_spherical_mask_rejects_when_every_point_is_dropped(self):
        node = CartesianGridNode()
        for name in ("nx", "ny", "nz"):
            node.params.set(name, 2)
        node.params.set("spherical", True)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([0.0]))
        with pytest.raises(EvaluationError, match="spherical mask"):
            node.evaluate({"x": stack})

    def test_spherical_false_is_unchanged(self):
        node = CartesianGridNode()
        for name in ("nx", "ny", "nz"):
            node.params.set(name, 3)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([0.0]))
        out = node.evaluate({"x": stack})
        assert out.shape == (27,)


# ---------------------------------------------------------------------------
# Spherical wedge
# ---------------------------------------------------------------------------


class TestSphericalWedge:
    def test_counts_multiply(self):
        node = SphericalWedgeNode()
        out = node.evaluate({"x": GRID})
        assert out.shape == (6 * 27,)

    def test_offsets_span_widths(self):
        node = SphericalWedgeNode()
        node.params.set("nt", 1)
        node.params.set("np", 1)
        node.params.set("nr", 3)
        node.params.set("dr", 0.2)
        stack = StackDataset(np.array([2.0]), np.array([1.0]), np.array([1.0]))
        out = node.evaluate({"x": stack})
        assert np.allclose(sorted(out.r.value), [1.9, 2.0, 2.1])
        assert np.allclose(out.t.value, 1.0)

    def test_angle_widths_default_to_degrees(self):
        """Degrees are the app-wide angle default -- the
        width params open in degrees (radians stay selectable)."""
        node = SphericalWedgeNode()
        for name in ("dt", "dp"):
            assert node.params[name].unit == "deg"
            assert node.params[name].unit_choices == ["deg", "rad"]
            assert node.params[name].value == 5.0

    def test_angle_width_unit_converts(self):
        node = SphericalWedgeNode()
        node.params.set("nr", 1)
        node.params.set("np", 1)
        node.params.set("nt", 3)
        node.params["dt"].set_unit("deg")
        node.params.set("dt", 90.0)
        stack = StackDataset(np.array([2.0]), np.array([np.pi / 2]), np.array([1.0]))
        out = node.evaluate({"x": stack})
        assert np.allclose(
            sorted(out.t.value),
            [np.pi / 2 - np.pi / 4, np.pi / 2, np.pi / 2 + np.pi / 4],
        )

    def test_dr_exceeding_twice_min_r_is_rejected(self):
        # A dr wide enough to drive a generated point's radius
        # negative is rejected with a clear error, rather than letting
        # the xyz round-trip silently reflect it through the origin.
        node = SphericalWedgeNode()
        node.params.set("nt", 1)
        node.params.set("np", 1)
        node.params.set("dr", 5.0)  # > 2 * r (2.0)
        stack = StackDataset(np.array([2.0]), np.array([1.0]), np.array([1.0]))
        with pytest.raises(EvaluationError, match="dr"):
            node.evaluate({"x": stack})

    def test_dr_at_exactly_twice_min_r_is_accepted(self):
        node = SphericalWedgeNode()
        node.params.set("nt", 1)
        node.params.set("np", 1)
        node.params.set("nr", 3)
        node.params.set("dr", 4.0)  # == 2 * r (2.0): boundary, not rejected
        stack = StackDataset(np.array([2.0]), np.array([1.0]), np.array([1.0]))
        out = node.evaluate({"x": stack})
        assert out.shape == (3,)

    def test_theta_clipped_phi_wrapped(self):
        node = SphericalWedgeNode()
        node.params.set("nr", 1)
        node.params.set("nt", 3)
        node.params.set("np", 3)
        node.params["dt"].set_unit("rad")
        node.params["dp"].set_unit("rad")
        node.params.set("dt", 2.0)
        node.params.set("dp", 8.0)
        stack = StackDataset(np.array([2.0]), np.array([0.1]), np.array([6.2]))
        out = node.evaluate({"x": stack})
        assert float(out.t.value.min()) >= 0.0
        assert float(out.t.value.max()) <= np.pi
        assert float(out.p.value.min()) >= 0.0
        assert float(out.p.value.max()) < 2.0 * np.pi
