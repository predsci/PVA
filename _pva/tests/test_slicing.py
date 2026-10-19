"""Tests for base/slicing.py (the index-window slicers)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, GridDataset, StackDataset
from _pva.base.dataset import FieldLines
from _pva.base.slicing import slice_grid, slice_stack

_ALL = slice(None)


def _grid() -> GridDataset:
    shape = (3, 4, 5)
    return GridDataset(
        np.array([1.0, 1.5, 2.0]) * u.R_sun,
        np.linspace(0.5, 2.0, 4) * u.rad,
        np.linspace(0.0, 4.0, 5) * u.rad,
        {"f": np.arange(60.0).reshape(shape) * u.G},
    )


def _bundle(m: int = 3, n: int = 6) -> FieldLines:
    r = np.repeat(np.linspace(1.2, 1.8, m)[:, None], n, axis=1)
    return FieldLines(
        r * u.R_sun,
        np.full((m, n), np.pi / 2) * u.rad,
        np.tile(np.linspace(0.0, 0.5, n), (m, 1)) * u.rad,
        {"f": np.arange(m * n, dtype=float).reshape(m, n) * u.G},
        time=u.Quantity(np.arange(float(m)) + 10.0, u.day),
    )


class TestSliceGrid:
    def test_pins_one_axis_and_keeps_the_others(self):
        grid = _grid()
        out = slice_grid(grid, (slice(1, 2), _ALL, _ALL))
        assert out.shape == (1, 4, 5)
        np.testing.assert_allclose(out.r.value, [1.5])
        np.testing.assert_allclose(out.values["f"].value, grid.values["f"][1:2].value)

    def test_all_axes_pinned(self):
        out = slice_grid(_grid(), (slice(2, 3), slice(1, 2), slice(4, 5)))
        assert out.shape == (1, 1, 1)
        np.testing.assert_allclose(out.values["f"].value, [[[_grid().values["f"][2, 1, 4].value]]])

    def test_empty_window_raises(self):
        with pytest.raises(EvaluationError, match="axis theta"):
            slice_grid(_grid(), (_ALL, slice(2, 2), _ALL))


class TestSliceStack:
    def test_pin_line_of_a_bundle(self):
        bundle = _bundle()
        out = slice_stack(bundle, (slice(1, 2), _ALL))
        assert isinstance(out, FieldLines)
        assert out.r.shape == (1, 6)
        np.testing.assert_allclose(out.r.value, bundle.r[1:2].value)
        np.testing.assert_allclose(out.values["f"].value, bundle.values["f"][1:2].value)
        np.testing.assert_allclose(out.time.value, [11.0])

    def test_pin_vertex_of_a_bundle(self):
        bundle = _bundle()
        out = slice_stack(bundle, (_ALL, slice(4, 5)))
        assert out.r.shape == (3, 1)
        np.testing.assert_allclose(out.p.value[:, 0], bundle.p[:, 4].value)
        np.testing.assert_allclose(out.time.value, bundle.time.value)

    def test_one_dimensional_stack(self):
        ds = StackDataset(
            np.array([1.0, 1.5, 2.0]) * u.R_sun,
            np.full(3, np.pi / 2) * u.rad,
            np.array([0.0, 0.1, 0.2]) * u.rad,
            {"f": np.array([5.0, 6.0, 7.0]) * u.G},
        )
        out = slice_stack(ds, (slice(1, 3),))
        assert out.r.shape == (2,)
        np.testing.assert_allclose(out.values["f"].value, [6.0, 7.0])

    def test_rank_three_raises(self):
        shape = (2, 2, 2)
        ds = StackDataset(
            np.ones(shape) * u.R_sun, np.ones(shape) * u.rad, np.ones(shape) * u.rad
        )
        with pytest.raises(EvaluationError, match="rank 3"):
            slice_stack(ds, (_ALL, _ALL, _ALL))
