"""Tests for base/nodes/functions/lines.py (Line Endpoints, Arc Length,
Point Distance)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import NODE_REGISTRY, EvaluationError, StackDataset
from _pva.base.dataset import FieldLines
from _pva.base.nodes.functions import (
    ArcLengthNode,
    LineEndpointsNode,
    PointDistanceNode,
)
from _pva.tests.helpers import make_surface
from _pva.tests.test_resample import _fieldlines, _nan_padded_fieldlines, _stack
from _pva.views import menu_tree

_TYPES = {
    "Line Endpoints": (LineEndpointsNode, "Structural"),
    "Arc Length": (ArcLengthNode, "Calculus"),
    "Point Distance": (PointDistanceNode, "Calculus"),
}


def _node(cls, **params):
    node = cls()
    for key, value in params.items():
        node.params.set(key, value)
    return node


def _points(r, t, p, unit=u.R_sun) -> StackDataset:
    return StackDataset(
        u.Quantity(r, unit), u.Quantity(t, u.rad), u.Quantity(p, u.rad)
    )


def _xyz(ds: FieldLines, i: int, k: int) -> np.ndarray:
    r, t, p = (q.value[i, :k] for q in (ds.r, ds.t, ds.p))
    return np.stack(
        (r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t))
    )


def _length(ds: FieldLines, i: int, k: int) -> float:
    return float(np.sqrt((np.diff(_xyz(ds, i, k), axis=1) ** 2).sum(axis=0)).sum())


class TestRegistration:
    @pytest.mark.parametrize("name", list(_TYPES))
    def test_registered(self, name):
        cls, menu = _TYPES[name]
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", menu)
        node = cls()
        for port in node.declare_ports():
            assert port.doc

    @pytest.mark.parametrize("name", list(_TYPES))
    def test_menu_placement(self, name):
        cls, menu = _TYPES[name]
        tree = menu_tree(NODE_REGISTRY)
        sub = tree["submenus"]["Functions"]["submenus"][menu]
        assert name in sub["actions"]


class TestLineEndpoints:
    def test_end(self):
        ds = _nan_padded_fieldlines()
        out = _node(LineEndpointsNode).evaluate({"x": ds})
        assert out.r.shape == (2,)
        assert out.r.value.tolist() == [4.0, 3.0]
        assert out.values["index"].value.tolist() == [3.0, 2.0]
        assert out.values["line"].value.tolist() == [0.0, 1.0]
        assert out.values["integral"].value.tolist() == [4.0, 3.0]
        assert out.values["integral"].unit == u.G
        np.testing.assert_allclose(
            out.values["length"].value, [_length(ds, 0, 4), _length(ds, 1, 3)]
        )
        assert out.values["length"].unit == u.R_sun
        assert list(out.values)[:3] == ["index", "line", "length"]

    def test_start(self):
        out = _node(LineEndpointsNode, end="start").evaluate(
            {"x": _nan_padded_fieldlines()}
        )
        assert out.r.value.tolist() == [1.0, 1.0]
        assert out.values["index"].value.tolist() == [0.0, 0.0]

    def test_offset(self):
        out = _node(LineEndpointsNode, offset=1).evaluate(
            {"x": _nan_padded_fieldlines()}
        )
        assert out.values["index"].value.tolist() == [2.0, 1.0]
        assert out.r.value.tolist() == [3.0, 2.0]

    def test_offset_beyond_prefix_is_nan_row(self):
        out = _node(LineEndpointsNode, offset=3).evaluate(
            {"x": _nan_padded_fieldlines()}
        )
        assert out.r.shape == (2,)
        assert out.r.value[0] == 1.0
        assert np.isnan(out.r.value[1])
        assert np.isnan(out.values["index"].value[1])
        assert out.values["line"].value.tolist() == [0.0, 1.0]

    def test_all_nan_line(self):
        ds = _nan_padded_fieldlines()
        r = ds.r.value.copy()
        r[1] = np.nan
        ds = FieldLines(
            u.Quantity(r, u.R_sun), ds.t, ds.p, dict(ds.values), time=None
        )
        out = _node(LineEndpointsNode).evaluate({"x": ds})
        assert out.r.shape == (2,)
        assert out.r.value[0] == 4.0
        assert np.isnan(out.r.value[1])
        assert np.isnan(out.values["length"].value[1])

    def test_one_d_stack(self):
        out = _node(LineEndpointsNode).evaluate({"x": _stack(5)})
        assert out.r.shape == (1,)
        assert out.values["index"].value.tolist() == [4.0]
        assert out.values["idx"].value.tolist() == [4.0]

    def test_time_carried(self):
        ds = _fieldlines(3, 4)
        ds = FieldLines(
            ds.r, ds.t, ds.p, dict(ds.values), time=u.Quantity([1.0, 2.0, 3.0], u.day)
        )
        out = _node(LineEndpointsNode).evaluate({"x": ds})
        assert out.time is not None and out.time.shape == (3,)
        np.testing.assert_allclose(out.time.to_value(u.day), [1.0, 2.0, 3.0])

    def test_existing_length_replaced(self):
        base = _fieldlines(2, 3)
        ds = FieldLines(
            base.r,
            base.t,
            base.p,
            {"length": u.Quantity(np.full((2, 3), 99.0), u.km), "integral": base.values["integral"]},
        )
        out = _node(LineEndpointsNode).evaluate({"x": ds})
        assert list(out.values) == ["index", "line", "length", "integral"]
        assert out.values["length"].unit == u.R_sun
        assert np.all(out.values["length"].value < 99.0)

    def test_non_stack_raises(self):
        with pytest.raises(EvaluationError):
            _node(LineEndpointsNode).evaluate({"x": np.arange(3.0)})


class TestArcLength:
    def _line(self, unit=u.R_sun, n=4, nan_from=None) -> FieldLines:
        r = np.arange(1.0, 1.0 + n)[None, :].copy()
        if nan_from is not None:
            r[0, nan_from:] = np.nan
        z = np.zeros_like(r)
        return FieldLines(
            u.Quantity(r, unit),
            u.Quantity(z, u.rad),
            u.Quantity(z, u.rad),
            {"integral": u.Quantity(np.ones_like(r), u.G)},
        )

    def test_radial_line(self):
        out = _node(ArcLengthNode).evaluate({"x": self._line()})
        np.testing.assert_allclose(out.values["s"].value[0], [0, 1, 2, 3])
        assert out.values["s"].unit == u.R_sun

    def test_dimensionless_stays_dimensionless(self):
        out = _node(ArcLengthNode).evaluate({"x": self._line(unit=u.one)})
        assert out.values["s"].unit == u.dimensionless_unscaled
        np.testing.assert_allclose(out.values["s"].value[0], [0, 1, 2, 3])

    def test_nan_tail(self):
        out = _node(ArcLengthNode).evaluate({"x": self._line(nan_from=2)})
        s = out.values["s"].value[0]
        np.testing.assert_allclose(s[:2], [0, 1])
        assert np.all(np.isnan(s[2:]))

    def test_type_and_order(self):
        ds = _nan_padded_fieldlines()
        out = _node(ArcLengthNode).evaluate({"x": ds})
        assert type(out) is FieldLines
        assert list(out.values) == ["s", "integral"]
        np.testing.assert_array_equal(
            out.values["integral"].value, ds.values["integral"].value
        )
        assert out.values["s"].value[1, 2] == pytest.approx(_length(ds, 1, 3))

    def test_one_d_stack(self):
        out = _node(ArcLengthNode).evaluate({"x": _stack(4)})
        assert out.r.shape == (4,)
        assert out.values["s"].shape == (4,)
        assert out.values["s"].value[0] == 0.0
        assert list(out.values) == ["s", "idx"]

    def test_surface_refused(self):
        with pytest.raises(EvaluationError):
            _node(ArcLengthNode).evaluate({"x": make_surface()})


class TestPointDistance:
    def _eval(self, a, b):
        return _node(PointDistanceNode).evaluate({"a": a, "b": b})

    def test_antipodal(self):
        a = _points([1.0], [np.pi / 2], [0.0])
        b = _points([1.0], [np.pi / 2], [np.pi])
        out = self._eval(a, b)
        assert out.values["distance"].value[0] == pytest.approx(2.0)
        assert out.values["angle"].value[0] == pytest.approx(np.pi)
        assert out.values["arc"].value[0] == pytest.approx(np.pi)
        assert out.values["angle"].unit == u.rad

    def test_coincident(self):
        a = _points([2.0, 3.0], [0.7, 1.0], [0.3, 2.0])
        out = self._eval(a, a)
        np.testing.assert_allclose(out.values["distance"].value, 0.0, atol=1e-12)
        np.testing.assert_allclose(out.values["angle"].value, 0.0, atol=1e-12)
        np.testing.assert_allclose(out.values["arc"].value, 0.0, atol=1e-12)

    def test_right_angle_at_r2(self):
        a = _points([2.0], [np.pi / 2], [0.0])
        b = _points([2.0], [np.pi / 2], [np.pi / 2])
        out = self._eval(a, b)
        assert out.values["distance"].value[0] == pytest.approx(2 * np.sqrt(2))
        assert out.values["angle"].value[0] == pytest.approx(np.pi / 2)
        assert out.values["arc"].value[0] == pytest.approx(np.pi)

    def test_nan_row(self):
        a = _points([1.0, np.nan], [1.0, 1.0], [0.0, 0.0])
        b = _points([1.0, 1.0], [1.0, 1.0], [1.0, 1.0])
        out = self._eval(a, b)
        assert np.isfinite(out.values["distance"].value[0])
        for name in ("distance", "angle", "arc"):
            assert np.isnan(out.values[name].value[1])

    def test_count_mismatch(self):
        a = _points([1.0, 1.0], [1.0, 1.0], [0.0, 0.0])
        b = _points([1.0, 1.0, 1.0], [1.0] * 3, [0.0] * 3)
        with pytest.raises(EvaluationError, match=r"2 points.*3 points"):
            self._eval(a, b)

    def test_two_d_raises(self):
        with pytest.raises(EvaluationError, match="Line Endpoints"):
            self._eval(_fieldlines(), _stack(3))

    def test_arrays_and_time_carried(self):
        a = StackDataset(
            u.Quantity([1.0, 2.0], u.R_sun),
            u.Quantity([1.0, 1.0], u.rad),
            u.Quantity([0.0, 0.0], u.rad),
            {"v": u.Quantity([5.0, 6.0], u.G)},
            time=u.Quantity([1.0, 2.0], u.day),
        )
        out = self._eval(a, a)
        assert list(out.values) == ["distance", "angle", "arc", "v"]
        assert out.values["v"].value.tolist() == [5.0, 6.0]
        np.testing.assert_allclose(out.time.to_value(u.day), [1.0, 2.0])

    def test_other_length_unit_matches(self):
        a = _points([1.0], [np.pi / 2], [0.0])
        b = _points([2.0], [np.pi / 2], [1.0])
        b_km = _points([(2.0 * u.R_sun).to_value(u.km)], [np.pi / 2], [1.0], u.km)
        ref = self._eval(a, b)
        out = self._eval(a, b_km)
        for name in ("distance", "angle", "arc"):
            assert out.values[name].value[0] == pytest.approx(
                ref.values[name].value[0]
            )
