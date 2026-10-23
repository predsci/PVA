"""Tests for base/gridlines.py (structured spherical grid lines) and
``base.mesh.is_lines_only``."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from _pva.base.gridlines import (
    GridLinesSpec,
    build_grid_lines,
    grid_axis_params,
    read_grid_axes,
)
from _pva.base.mesh import is_lines_only
from _pva.base.params import ParameterSet


class TestBuildGridLines:
    def test_line_and_point_counts_and_ranges(self):
        r, t, p = (1, 2, 2, 2), (0.5, 1.0, 3, 4), (0.0, 1.5, 4, 5)
        mesh = build_grid_lines(r, t, p)
        assert isinstance(mesh, pv.PolyData)
        assert mesh.n_lines == 2 * 3 + 2 * 4 + 3 * 4
        assert mesh.n_points == 2 * 3 * 5 + 2 * 4 * 4 + 3 * 4 * 2
        assert mesh.n_cells == mesh.n_lines
        pts = np.asarray(mesh.points)
        for col, (lo, hi, *_rest) in enumerate((r, t, p)):
            assert pts[:, col].min() >= lo - 1e-9
            assert pts[:, col].max() <= hi + 1e-9


class TestReadGridAxes:
    def _params(self) -> ParameterSet:
        return ParameterSet(grid_axis_params("grid_"))

    def test_defaults_convert_to_rad(self):
        r, t, p = read_grid_axes(self._params(), "grid_")
        assert r == (1.0, 5.0, 5, 2)
        assert np.allclose(t[:2], (0.0, np.pi))
        assert t[2:] == (7, 60)
        assert np.allclose(p[:2], (0.0, 2 * np.pi))
        assert p[2:] == (13, 120)

    def test_cleared_rows_read_as_their_defaults(self):
        params = self._params()
        params.set("grid_t", None)
        params.set("grid_t_lines", None)
        params["grid_r"].set_unit("R_sun")
        params.set("grid_r", None)
        r, t, _p = read_grid_axes(params, "grid_")
        assert r == (1.0, 5.0, 5, 2)
        assert np.allclose(t[:2], (0.0, np.pi))
        assert t[2:] == (7, 60)

    def test_reversed_pair_is_sorted(self):
        class _Row:
            def __init__(self, value):
                self.value = value

            def forwarded_value(self):
                return self.value

        rows = {
            "r": _Row((4.0, 2.0)),
            "r_lines": _Row((3, 2)),
            "t": _Row((1.0, 0.5)),
            "t_lines": _Row((3, 2)),
            "p": _Row((2.0, 1.0)),
            "p_lines": _Row((3, 2)),
        }
        r, t, p = read_grid_axes(rows)
        assert (r[:2], t[:2], p[:2]) == ((2.0, 4.0), (0.5, 1.0), (1.0, 2.0))

    def test_zero_counts_clamp_to_one(self):
        params = self._params()
        params.set("grid_t_lines", (0, 0))
        assert read_grid_axes(params, "grid_")[1][2:] == (1, 1)

    def test_unit_switch_to_rad_is_honored(self):
        params = self._params()
        params["grid_t"].set_unit("rad")
        params.set("grid_t", (0.5, 1.0))
        assert read_grid_axes(params, "grid_")[1][:2] == (0.5, 1.0)

    def test_unprefixed_rows(self):
        params = ParameterSet(grid_axis_params())
        assert [p.name for p in params.declared] == [
            "r",
            "r_lines",
            "t",
            "t_lines",
            "p",
            "p_lines",
        ]
        assert read_grid_axes(params)[0] == (1.0, 5.0, 5, 2)

    def test_spec_is_hashable(self):
        spec = GridLinesSpec((1, 2, 1, 1), (0, 1, 1, 1), (0, 1, 1, 1))
        assert hash(spec) == hash(
            GridLinesSpec((1, 2, 1, 1), (0, 1, 1, 1), (0, 1, 1, 1))
        )


class TestIsLinesOnly:
    def test_true_for_grid_lines(self):
        mesh = build_grid_lines((1, 2, 2, 2), (0.5, 1.0, 3, 4), (0.0, 1.5, 4, 5))
        assert is_lines_only(mesh) is True

    def test_false_for_a_surface(self):
        assert is_lines_only(pv.Sphere()) is False

    def test_false_for_faces_and_lines(self):
        sphere = pv.Sphere()
        line = pv.Line((0, 0, 0), (1, 1, 1))
        assert is_lines_only(sphere.merge(line)) is False

    def test_false_for_other_dataset_types(self):
        assert is_lines_only(pv.ImageData(dimensions=(3, 3, 3))) is False
