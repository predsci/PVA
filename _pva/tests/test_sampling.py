"""Tests for base/sampling.py."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import Array, FieldLines, GridDataset, StackDataset, SurfaceDataset
from _pva.base.errors import EvaluationError
from _pva.base.sampling import attach_samples, flatten_points, sample_flat

from .helpers import make_grid, make_surface


def _fieldlines(m=2, n=4, nan_tail=1):
    r = np.linspace(1.0, 2.0, m * n).reshape(m, n)
    t = np.full((m, n), 1.0)
    p = np.full((m, n), 0.5)
    r[:, n - nan_tail :] = np.nan
    t[:, n - nan_tail :] = np.nan
    p[:, n - nan_tail :] = np.nan
    return FieldLines(
        r * u.R_sun,
        t * u.rad,
        p * u.rad,
        {"integral": np.ones((m, n)) * u.s},
        time=np.array([1.0, 2.0])[:m] * u.day,
    )


class TestFlattenPoints:
    def test_grid_ij_order(self):
        grid = make_grid(4, 3, 2)
        flat = flatten_points(grid)
        assert flat.rtp.shape == (3, 24)
        assert flat.shape == grid.shape
        rr, tt, pp = np.meshgrid(
            grid.r.value, grid.t.value, grid.p.value, indexing="ij"
        )
        np.testing.assert_allclose(flat.rtp[0], rr.ravel())
        np.testing.assert_allclose(flat.rtp[1], tt.ravel())
        np.testing.assert_allclose(flat.rtp[2], pp.ravel())
        assert flat.finite.all()

    def test_fieldlines_nan_tail_kept(self):
        fl = _fieldlines(2, 4, 1)
        flat = flatten_points(fl)
        assert flat.rtp.shape == (3, 8)
        assert flat.shape == (2, 4)
        expected = np.array([True, True, True, False] * 2)
        np.testing.assert_array_equal(flat.finite, expected)

    def test_surface_shape(self):
        flat = flatten_points(make_surface(4))
        assert flat.shape == (4,)
        assert flat.rtp.shape == (3, 4)

    def test_triple_array_is_one_point(self):
        flat = flatten_points(Array(np.array([1.5, 1.0, 2.0])))
        assert flat.shape == (1,)
        np.testing.assert_allclose(flat.rtp[:, 0], [1.5, 1.0, 2.0])

    def test_unit_bearing_array_raises(self):
        with pytest.raises(EvaluationError, match="dimensionless"):
            flatten_points(Array(np.ones((3, 2)) * u.m))

    def test_all_nan_raises(self):
        with pytest.raises(EvaluationError, match="no finite"):
            flatten_points(Array(np.full((3, 2), np.nan)))

    def test_psi_rsun_read_as_is(self):
        grid = GridDataset(
            np.array([1.0, 2.0]) * u.Unit("PSI_rsun"),
            np.array([0.5, 1.0]) * u.rad,
            np.array([0.0, 1.0]) * u.rad,
            {"f": np.zeros((2, 2, 2)) * u.G},
        )
        flat = flatten_points(grid)
        assert flat.rtp[0].max() == 2.0  # no 2.00086 conversion

    def test_other_length_unit_converts(self):
        grid = GridDataset(
            np.array([1.0, 2.0]) * u.Unit("PSI_rsun").to(u.km) * u.km,
            np.array([0.5, 1.0]) * u.rad,
            np.array([0.0, 1.0]) * u.rad,
        )
        flat = flatten_points(grid)
        assert flat.rtp[0].max() == pytest.approx(
            (2.0 * u.Unit("PSI_rsun").to(u.km) * u.km).to_value(u.R_sun)
        )

    def test_degree_angles_convert(self):
        grid = GridDataset(
            np.array([1.0, 2.0]) * u.R_sun,
            np.array([90.0, 100.0]) * u.deg,
            np.array([0.0, 180.0]) * u.deg,
        )
        flat = flatten_points(grid)
        assert flat.rtp[2].max() == pytest.approx(np.pi)


class TestSampleFlat:
    def test_scatters_nan(self):
        flat = flatten_points(_fieldlines(2, 4, 1))
        seen = {}

        def call(pts):
            seen["shape"] = pts.shape
            return Array(np.arange(pts.shape[1], dtype=float) * u.G)

        out = sample_flat(call, flat)
        assert seen["shape"] == (3, 6)
        assert out.shape == (1, 8)
        assert out.unit == u.G
        np.testing.assert_array_equal(np.isnan(out.value[0]), ~flat.finite)
        np.testing.assert_array_equal(out.value[0][flat.finite], np.arange(6))

    def test_k_rows(self):
        flat = flatten_points(Array(np.array([[1.0, np.nan, 2.0], [1, 1, 1], [0, 0, 0]])))
        out = sample_flat(
            lambda pts: np.ones((2, pts.shape[1])) * u.G, flat
        )
        assert out.shape == (2, 3)
        assert np.isnan(out.value[:, 1]).all()


class TestAttachSamples:
    def test_grid_sampled_first_kept_rest(self):
        grid = make_grid(3, 3, 2, nvals=2)
        flat = flatten_points(grid)
        s = {"sampled": np.zeros(flat.rtp.shape[1]) * u.G}
        out = attach_samples(grid, s, flat)
        assert isinstance(out, GridDataset)
        assert list(out.values) == ["sampled", "v0", "v1"]
        assert out.values["sampled"].shape == grid.shape

    def test_same_name_replaced(self):
        grid = make_grid(3, 3, 2, nvals=2)
        flat = flatten_points(grid)
        out = attach_samples(
            grid, {"v1": np.zeros(flat.rtp.shape[1]) * u.G}, flat
        )
        assert list(out.values) == ["v1", "v0"]
        assert (out.values["v1"].value == 0).all()

    def test_fieldlines_nan_preserved(self):
        fl = _fieldlines(2, 4, 1)
        flat = flatten_points(fl)
        vals = np.where(flat.finite, 1.0, np.nan)
        out = attach_samples(fl, {"sampled": vals * u.G}, flat)
        assert isinstance(out, FieldLines)
        assert out.shape == (2, 4)
        np.testing.assert_array_equal(
            np.isnan(out.values["sampled"].value), np.isnan(fl.r.value)
        )
        assert "integral" in out.values
        assert list(out.values)[0] == "sampled"
        np.testing.assert_array_equal(out.time.value, fl.time.value)

    def test_surface_keeps_faces(self):
        surf = make_surface(4, nvals=1)
        flat = flatten_points(surf)
        out = attach_samples(surf, {"sampled": np.ones(4) * u.G}, flat)
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, surf.faces)

    def test_stack_keeps_time_and_values(self):
        stack = StackDataset(
            np.linspace(1, 2, 5) * u.R_sun,
            np.linspace(0, 3, 5) * u.rad,
            np.linspace(0, 6, 5) * u.rad,
            {"v0": np.arange(5.0) * u.s},
            time=np.arange(5.0) * u.day,
        )
        flat = flatten_points(stack)
        out = attach_samples(stack, {"sampled": np.ones(5) * u.G}, flat)
        assert type(out) is StackDataset
        assert list(out.values) == ["sampled", "v0"]
        np.testing.assert_array_equal(out.time.value, stack.time.value)

    def test_array_gives_full_length_stack(self):
        arr = Array(np.array([[1.0, np.nan, 2.0], [1, 1, 1], [0, 0, 0]]))
        flat = flatten_points(arr)
        out = attach_samples(arr, {"sampled": np.ones(3) * u.G}, flat)
        assert isinstance(out, StackDataset)
        assert out.shape == (3,)
