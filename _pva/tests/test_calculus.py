"""Tests for base/nodes/functions/calculus.py (per-function node
types)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset
from _pva.base import EvaluationError
from _pva.base import NODE_REGISTRY
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base.nodes.functions import CalculusNode, CrossNode, DotNode, MagnitudeNode
from _pva.base import Array, Number
from _pva.base.nodes.functions._scaffold import type_name_for
from _pva.base.nodes.functions.registry_entries import CALCULUS

D = u.dimensionless_unscaled

R = [1.0, 2.0, 4.0]  # non-uniform spacing on purpose
T = [0.5, 1.0]
P = [0.0, 1.0, 2.0, 3.0]


def grid(values=None, unit=u.km) -> GridDataset:
    if values is None:
        # linear in r: values = 2 * r (broadcast over theta, phi)
        values = np.broadcast_to(2.0 * np.asarray(R)[:, None, None], (3, 2, 4)).copy()
    return GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {"br": u.Quantity(np.asarray(values), unit)},
    )


def vector_grid(comps, unit=u.G, r=R) -> GridDataset:
    ones = np.ones((3, 2, 4))
    return GridDataset(
        u.Quantity(r, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {
            VECTOR_COMPONENTS[0]: u.Quantity(comps[0] * ones, unit),
            VECTOR_COMPONENTS[1]: u.Quantity(comps[1] * ones, unit),
            VECTOR_COMPONENTS[2]: u.Quantity(comps[2] * ones, unit),
        },
    )


def node(function: str, axis: str | None = None) -> CalculusNode:
    """The registered per-function node instance for ``function``."""
    n = NODE_REGISTRY.get(type_name_for(function)).cls()
    if axis is not None:
        n.params.set("axis", axis)
    return n


# -- grids ------------------------------------------------------------------


def test_gradient_uses_scale_spacing_and_units():
    out = node("gradient", "r").evaluate({"x": grid()})
    assert isinstance(out, GridDataset)
    assert out.shape == (3, 2, 4)  # shape-preserving
    q = out.component("values")
    assert q.unit == u.km / u.R_sun
    np.testing.assert_allclose(q.value, 2.0)  # d(2r)/dr = 2, any spacing


def test_diff_shrinks_axis_and_midpoints_scale():
    out = node("diff", "r").evaluate({"x": grid()})
    assert out.shape == (2, 2, 4)
    np.testing.assert_allclose(out.r.value, [1.5, 3.0])  # pair midpoints
    q = out.component("values")
    assert q.unit == u.km
    np.testing.assert_allclose(q.value[:, 0, 0], [2.0, 4.0])


def test_cumsum_preserves_shape_and_unit():
    out = node("cumsum", "phi").evaluate({"x": grid()})
    assert out.shape == (3, 2, 4)
    q = out.component("values")
    assert q.unit == u.km
    np.testing.assert_allclose(q.value[0, 0], 2.0 * np.arange(1, 5))


def test_cumprod_requires_dimensionless():
    with pytest.raises(EvaluationError, match="dimensionless"):
        node("cumprod", "r").evaluate({"x": grid()})
    out = node("cumprod", "r").evaluate(
        {"x": grid(values=2.0 * np.ones((3, 2, 4)), unit=D)}
    )
    np.testing.assert_allclose(out.component("values").value[:, 0, 0], [2.0, 4.0, 8.0])


def test_trapezoid_keepdims_units():
    out = node("trapezoid", "r").evaluate({"x": grid()})
    assert out.shape == (1, 2, 4)  # Reducer keepdims rule
    np.testing.assert_allclose(out.r.value, [np.mean(R)])  # scale -> mean
    q = out.component("values")
    assert q.unit == u.km * u.R_sun
    # integral of 2r from 1 to 4 (trapezoid on [1, 2, 4] is exact): 15
    np.testing.assert_allclose(q.value, 15.0)


def test_pair_average_lockstep():
    out = node("pair_average", "r").evaluate({"x": grid()})
    assert out.shape == (2, 2, 4)
    np.testing.assert_allclose(out.r.value, [1.5, 3.0])
    np.testing.assert_allclose(out.component("values").value[:, 0, 0], [3.0, 6.0])


def test_smooth_nan_aware():
    values = np.ones((3, 2, 4))
    values[0, 0, 1] = np.nan
    values[0, 0, 2] = 3.0
    n = node("smooth", "phi")
    n.params.set("window", 3)
    out = n.evaluate({"x": grid(values=values)})
    v = out.component("values").value
    # NaN position stays NaN without interpolate_missing
    assert np.isnan(v[0, 0, 1])
    # neighbors smooth over the gap
    assert v[0, 0, 0] == pytest.approx(1.0)  # mean(1, nan) -> 1
    assert v[0, 0, 3] == pytest.approx(2.0)  # mean(3, 1)


def test_smooth_interpolate_missing():
    values = np.ones((3, 2, 4))
    values[0, 0, 1] = np.nan
    n = node("smooth", "phi")
    n.params.set("window", 3)
    n.params.set("interpolate_missing", True)
    out = n.evaluate({"x": grid(values=values)})
    assert out.component("values").value[0, 0, 1] == pytest.approx(1.0)


def test_grid_rejects_numeric_axis():
    with pytest.raises(EvaluationError, match="not a dataset axis"):
        node("diff", "0").evaluate({"x": grid()})


# -- arrays -----------------------------------------------------------------


def test_array_gradient_index_spacing():
    x = Array(u.Quantity([0.0, 2.0, 4.0], u.km))
    out = node("gradient", "0").evaluate({"x": x})
    assert out.quantity.unit == u.km
    np.testing.assert_allclose(out.quantity.value, 2.0)


def test_array_diff():
    x = Array(u.Quantity([1.0, 3.0, 6.0], u.km))
    out = node("diff", "0").evaluate({"x": x})
    np.testing.assert_allclose(out.quantity.value, [2.0, 3.0])


def test_array_trapezoid_reduces_to_number():
    x = Array(u.Quantity([0.0, 1.0, 2.0], u.km))
    out = node("trapezoid", "0").evaluate({"x": x})
    assert isinstance(out, Number)
    assert out.value == pytest.approx(2.0)


def test_array_pair_average():
    x = Array(u.Quantity([1.0, 2.0, 4.0], u.km))
    out = node("pair_average", "0").evaluate({"x": x})
    np.testing.assert_allclose(out.quantity.value, [1.5, 3.0])


def test_array_rejects_named_axis():
    x = Array(u.Quantity([1.0, 2.0], u.km))
    with pytest.raises(EvaluationError, match="numeric axis"):
        node("diff", "r").evaluate({"x": x})


# -- vector algebra ---------------------------------------------------------


def test_cross_orthonormal():
    a = vector_grid((1.0, 0.0, 0.0))
    b = vector_grid((0.0, 1.0, 0.0))
    out = CrossNode().evaluate({"a": a, "b": b})
    assert out.variant == "vector"
    assert set(out.values.keys()) == set(VECTOR_COMPONENTS)  # canonical names
    np.testing.assert_allclose(out.component("values_r").value, 0.0)
    np.testing.assert_allclose(out.component("values_theta").value, 0.0)
    np.testing.assert_allclose(out.component("values_phi").value, 1.0)
    assert out.component("values_phi").unit == u.G**2


def test_cross_anticommutes():
    a = vector_grid((1.0, 2.0, 3.0))
    b = vector_grid((4.0, 5.0, 6.0))
    ab = CrossNode().evaluate({"a": a, "b": b})
    ba = CrossNode().evaluate({"a": b, "b": a})
    np.testing.assert_allclose(
        ab.component("values_r").value, -ba.component("values_r").value
    )


def test_dot_scalar_variant():
    a = vector_grid((1.0, 2.0, 3.0))
    b = vector_grid((4.0, 5.0, 6.0))
    out = DotNode().evaluate({"a": a, "b": b})
    assert out.variant == "scalar"
    assert list(out.values.keys()) == ["dot"]
    np.testing.assert_allclose(out.component("values").value, 32.0)
    assert out.component("values").unit == u.G**2


def test_vector_algebra_rejects_scalar_grid():
    with pytest.raises(EvaluationError, match="vector-variant"):
        DotNode().evaluate({"a": grid(), "b": grid()})


def test_vector_algebra_rejects_multi_variant():
    """A three-array grid under non-canonical names (br/bt/bp) is
    'multi', not 'vector' -- Cross/Dot must refuse it, naming the
    variant it actually got."""
    ones = np.ones((3, 2, 4))
    multi = GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {
            "br": u.Quantity(1.0 * ones, u.G),
            "bt": u.Quantity(2.0 * ones, u.G),
            "bp": u.Quantity(3.0 * ones, u.G),
        },
    )
    with pytest.raises(EvaluationError, match="vector-variant.*multi"):
        DotNode().evaluate({"a": multi, "b": multi})


def test_vector_algebra_accepts_shuffled_canonical_insertion_order():
    """A vector-variant grid's dict insertion order need not be
    canonical (key-set check only) -- Cross/Dot must still resolve
    components by name, not position."""
    shape = (3, 2, 4)
    ones = np.ones(shape)

    def shuffled_vector_grid(comps):
        # Insert phi, then r, then theta -- deliberately not canonical
        # order.
        return GridDataset(
            u.Quantity(R, u.R_sun),
            u.Quantity(T, u.rad),
            u.Quantity(P, u.rad),
            {
                VECTOR_COMPONENTS[2]: u.Quantity(comps[2] * ones, u.G),
                VECTOR_COMPONENTS[0]: u.Quantity(comps[0] * ones, u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(comps[1] * ones, u.G),
            },
        )

    a = shuffled_vector_grid((1.0, 0.0, 0.0))
    b = shuffled_vector_grid((0.0, 1.0, 0.0))
    out = DotNode().evaluate({"a": a, "b": b})
    np.testing.assert_allclose(out.component("values").value, 0.0)
    cross = CrossNode().evaluate({"a": a, "b": b})
    np.testing.assert_allclose(cross.component("values_phi").value, 1.0)


def test_vector_algebra_misaligned_grids():
    a = vector_grid((1.0, 0.0, 0.0))
    b = vector_grid((0.0, 1.0, 0.0), r=[1.1, 2.1, 4.1])
    with pytest.raises(EvaluationError, match="pair-average"):
        CrossNode().evaluate({"a": a, "b": b})


# -- magnitude ----------------------------------------------------------------


def test_magnitude_scalar_variant():
    v = vector_grid((3.0, 4.0, 12.0))
    out = MagnitudeNode().evaluate({"v": v})
    assert out.variant == "scalar"
    assert list(out.values.keys()) == ["magnitude"]
    np.testing.assert_allclose(out.component("magnitude").value, 13.0)
    assert out.component("magnitude").unit == u.G


def test_magnitude_unifies_component_units():
    ones = np.ones((3, 2, 4))
    v = GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {
            VECTOR_COMPONENTS[0]: u.Quantity(3.0 * ones, u.G),
            VECTOR_COMPONENTS[1]: u.Quantity(0.0004 * ones, u.T),  # == 4 G
            VECTOR_COMPONENTS[2]: u.Quantity(12.0 * ones, u.G),
        },
    )
    out = MagnitudeNode().evaluate({"v": v})
    np.testing.assert_allclose(out.component("magnitude").value, 13.0)
    assert out.component("magnitude").unit == u.G


def test_magnitude_rejects_scalar_grid():
    with pytest.raises(EvaluationError, match="vector-variant"):
        MagnitudeNode().evaluate({"v": grid()})


def test_magnitude_rejects_multi_variant():
    ones = np.ones((3, 2, 4))
    multi = GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {
            "br": u.Quantity(1.0 * ones, u.G),
            "bt": u.Quantity(2.0 * ones, u.G),
            "bp": u.Quantity(3.0 * ones, u.G),
        },
    )
    with pytest.raises(EvaluationError, match="vector-variant.*multi"):
        MagnitudeNode().evaluate({"v": multi})


# -- per-function registration -----------------------------------------------


@pytest.mark.parametrize("function", CALCULUS)
def test_every_calculus_function_has_a_registered_type(function):
    type_name = type_name_for(function)
    spec = NODE_REGISTRY.get(type_name)
    assert issubclass(spec.cls, CalculusNode)
    assert spec.cls.type_name == type_name
    # A factory-generated class must report its real origin module, not
    # 'abc' (type()'s default without an explicit __module__).
    assert spec.cls.__module__ == CalculusNode.__module__
    instance = spec.cls()
    assert instance.function == function


def test_fresh_node_has_no_function_selected_error_path():
    x = Array(u.Quantity([1.0, 2.0, 3.0], u.km))
    out = node("diff", "0").evaluate({"x": x})
    assert isinstance(out, Array)
    with pytest.raises(EvaluationError, match="not connected"):
        node("diff", "0").evaluate({})


def _vector_grid_with_phi(comps, p):
    ones = np.ones((3, 2, 4))
    return GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(p, u.rad),
        {VECTOR_COMPONENTS[i]: u.Quantity(comps[i] * ones, u.G) for i in range(3)},
    )


def test_cross_accepts_round_off_next_to_zero_scale():
    p = P.copy()
    p[0] = 1e-9  # a remeshed phi next to the main mesh's exact zero
    out = CrossNode().evaluate({"a": vector_grid((1.0, 0.0, 0.0)), "b": _vector_grid_with_phi((0.0, 1.0, 0.0), p)})
    np.testing.assert_allclose(out.component("values_phi").value, 1.0)


def test_cross_tolerance_failure_names_the_deviation():
    p = P.copy()
    p[0] = 0.5  # a fraction of a cell: a genuine mesh offset
    with pytest.raises(EvaluationError) as info:
        CrossNode().evaluate({"a": vector_grid((1.0, 0.0, 0.0)), "b": _vector_grid_with_phi((0.0, 1.0, 0.0), p)})
    message = str(info.value)
    assert "shapes agree" in message
    assert "max deviation 0.5 rad at index 0" in message
