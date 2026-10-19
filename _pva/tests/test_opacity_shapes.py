"""Tests for ``base/opacity_shapes.py`` (pure, no Qt)."""

from __future__ import annotations

import numpy as np
import pytest

from _pva.base.errors import ValidationError
from _pva.base.opacity_functions import OpacityFunction
from _pva.base.opacity_shapes import (
    SHAPE_SAMPLES,
    Shape,
    get_shape,
    sample_shape,
    shape_names,
    shape_points,
)
from _pva.base import opacity_shapes


@pytest.mark.parametrize("name", shape_names())
class TestEveryShape:
    def test_samples_are_squashed(self, name) -> None:
        values = sample_shape(name)
        assert values.shape == (SHAPE_SAMPLES,)
        assert np.all(np.isfinite(values))
        assert values.min() == 0.0 and values.max() == 1.0

    def test_points_form_a_valid_function(self, name) -> None:
        pts = shape_points(name)
        assert len(pts) == 17
        assert pts[0][0] == 0.0 and pts[-1][0] == 1.0
        OpacityFunction("_", pts)

    @pytest.mark.parametrize("count", [2, 256])
    def test_extreme_counts_are_valid(self, name, count) -> None:
        assert len(shape_points(name, count)) == count
        OpacityFunction("_", shape_points(name, count))


class TestCountClamping:
    def test_low_and_high(self) -> None:
        assert len(shape_points("linear", 1)) == 2
        assert len(shape_points("linear", 0)) == 2
        assert len(shape_points("linear", 999)) == 256


class TestValues:
    def test_linear(self) -> None:
        for i, (x, y) in enumerate(shape_points("linear")):
            assert x == pytest.approx(i / 16) and y == pytest.approx(i / 16)

    def test_gaussian_peaks_in_the_middle_and_is_symmetric(self) -> None:
        pts = shape_points("gaussian")
        assert pts[8] == (0.5, 1.0)
        ys = [p[1] for p in pts]
        assert ys == pytest.approx(ys[::-1], abs=1e-3)

    def test_step_keeps_its_hard_edge(self) -> None:
        for x, y in shape_points("step"):
            assert y == (0.0 if x < 0.5 else 1.0)

    def test_staircase_values(self) -> None:
        assert {y for _, y in shape_points("staircase")} == {0.0, 0.5, 1.0}


class TestMenu:
    def test_shape_names(self) -> None:
        assert shape_names() == (
            "linear",
            "quadratic",
            "square root",
            "cubic",
            "exponential",
            "logarithmic",
            "sigmoid",
            "smoothstep",
            "gaussian",
            "sine bump",
            "triangle",
            "step",
            "staircase",
        )

    def test_no_shape_is_a_flip_of_another(self) -> None:
        names = shape_names()
        for a in names:
            for b in names:
                if a == b:
                    continue
                va, vb = sample_shape(a), sample_shape(b)
                for other in (vb[::-1], 1.0 - vb, 1.0 - vb[::-1]):
                    assert not np.allclose(va, other), (a, b)


class TestErrors:
    def test_unknown_shape(self) -> None:
        with pytest.raises(ValidationError):
            get_shape("nope")

    def test_constant_function_squashes_to_zeros(self, monkeypatch) -> None:
        flat = Shape("flat", lambda x: np.full_like(x, 3.0), "linear")
        monkeypatch.setattr(opacity_shapes, "SHAPES", (flat,))
        values = sample_shape("flat")
        assert np.all(values == 0.0)
