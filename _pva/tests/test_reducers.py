"""Tests for base/nodes/functions/reducers.py (per-function node
types)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset, StackDataset
from _pva.base import EvaluationError
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base import NODE_REGISTRY
from _pva.base.nodes.functions import ReducerNode
from _pva.base import Array, Number
from _pva.base.nodes.functions._scaffold import type_name_for
from _pva.base.nodes.functions.registry_entries import REDUCERS

D = u.dimensionless_unscaled

R = [1.0, 2.0, 3.0]
T = [0.5, 1.0]
P = [0.0, 1.0, 2.0, 3.0]


def grid(values=None, unit=u.km) -> GridDataset:
    if values is None:
        values = np.arange(24.0).reshape(3, 2, 4)
    return GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {"br": u.Quantity(np.asarray(values), unit)},
    )


def node(function: str, axis: str = "all") -> ReducerNode:
    """The registered per-function node instance for ``function``."""
    n = NODE_REGISTRY.get(type_name_for(function)).cls()
    n.params.set("axis", axis)
    return n


# -- grids ------------------------------------------------------------------


def test_grid_mean_keepdims_scale_mean():
    ds = grid()
    out = node("mean", "theta").evaluate({"x": ds})
    assert isinstance(out, GridDataset)
    assert out.shape == (3, 1, 4)  # keepdims forced
    np.testing.assert_allclose(out.t.value, [0.75])  # scale -> its mean
    np.testing.assert_allclose(
        out.component("values").value,
        np.mean(ds.component("values").value, axis=1, keepdims=True),
    )
    assert out.component("values").unit == u.km
    assert list(out.values.keys()) == ["br"]  # name preserved


def test_grid_all_yields_number():
    out = node("sum", "all").evaluate({"x": grid()})
    assert isinstance(out, Number)
    assert out.value == pytest.approx(np.arange(24.0).sum())
    assert out.unit == u.km


def test_anomaly_wiring_shape():
    # keepdims exists so field - mean(field) broadcasts; check the shape
    out = node("mean", "phi").evaluate({"x": grid()})
    assert out.shape == (3, 2, 1)
    np.testing.assert_allclose(out.p.value, [1.5])


def test_nan_safe():
    values = np.ones((3, 2, 4))
    values[0, 0, 0] = np.nan
    n = node("sum", "all")
    n.params.set("nan_safe", True)
    out = n.evaluate({"x": grid(values=values)})
    assert out.value == pytest.approx(23.0)
    # without nan-safe the NaN wins
    out2 = node("sum", "all").evaluate({"x": grid(values=values)})
    assert np.isnan(out2.value)


def test_var_unit_squared():
    out = node("var", "all").evaluate({"x": grid()})
    assert out.unit == u.km**2


def test_prod_requires_dimensionless():
    with pytest.raises(EvaluationError, match="dimensionless"):
        node("prod", "all").evaluate({"x": grid()})
    out = node("prod", "all").evaluate({"x": grid(values=np.ones((3, 2, 4)), unit=D)})
    assert out.value == pytest.approx(1.0)


def test_percentile_q():
    n = node("percentile", "all")
    n.params.set("q", 100.0)
    out = n.evaluate({"x": grid()})
    assert out.value == pytest.approx(23.0)


def test_vector_axis_reduce_and_all_error():
    ones = np.ones((3, 2, 4))
    ds = GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {
            VECTOR_COMPONENTS[0]: u.Quantity(1 * ones, u.G),
            VECTOR_COMPONENTS[1]: u.Quantity(2 * ones, u.G),
            VECTOR_COMPONENTS[2]: u.Quantity(3 * ones, u.G),
        },
    )
    out = node("mean", "r").evaluate({"x": ds})
    assert out.variant == "vector"
    assert out.shape == (1, 2, 4)
    np.testing.assert_allclose(out.component("values_theta").value, 2.0)
    with pytest.raises(EvaluationError, match="Extract"):
        node("mean", "all").evaluate({"x": ds})


def test_multi_axis_reduce_and_all_error():
    """A 'multi' grid (non-canonical names) reduces per-array along an
    axis and refuses 'all' with the same generalized message."""
    ones = np.ones((3, 2, 4))
    ds = GridDataset(
        u.Quantity(R, u.R_sun),
        u.Quantity(T, u.rad),
        u.Quantity(P, u.rad),
        {
            "br": u.Quantity(1 * ones, u.G),
            "bt": u.Quantity(2 * ones, u.G),
            "bp": u.Quantity(3 * ones, u.G),
        },
    )
    out = node("mean", "r").evaluate({"x": ds})
    assert out.variant == "multi"
    assert out.shape == (1, 2, 4)
    np.testing.assert_allclose(out.component("bt").value, 2.0)
    with pytest.raises(EvaluationError, match="Extract"):
        node("mean", "all").evaluate({"x": ds})


# -- arrays -----------------------------------------------------------------


def test_array_axis_reduce():
    x = Array(u.Quantity(np.arange(6.0).reshape(2, 3), u.km))
    out = node("max", "1").evaluate({"x": x})
    assert isinstance(out, Array)
    np.testing.assert_allclose(out.quantity.value, [2.0, 5.0])


def test_array_all_yields_number():
    x = Array(u.Quantity([1.0, 2.0, 3.0], u.km))
    out = node("median", "all").evaluate({"x": x})
    assert isinstance(out, Number)
    assert out.value == pytest.approx(2.0)


def test_array_rejects_axis_names():
    x = Array(u.Quantity([1.0], u.km))
    with pytest.raises(EvaluationError, match="numeric axis"):
        node("sum", "r").evaluate({"x": x})


def test_array_axis_out_of_range():
    x = Array(u.Quantity([1.0], u.km))
    with pytest.raises(EvaluationError, match="out of range"):
        node("sum", "1").evaluate({"x": x})


def test_ptp_nan_variant():
    x = Array(u.Quantity([1.0, np.nan, 4.0], u.km))
    n = node("ptp", "all")
    n.params.set("nan_safe", True)
    out = n.evaluate({"x": x})
    assert out.value == pytest.approx(3.0)


# -- stacks -----------------------------------------------------------------


def test_stack_all_reduce():
    pts = u.Quantity(np.arange(5.0), u.R_sun)
    stack = StackDataset(
        pts, pts, pts, {"integral": u.Quantity([1.0, 2.0, 3.0, 4.0, 5.0], u.s)}
    )
    out = node("mean", "all").evaluate({"x": stack})
    assert isinstance(out, Number)
    assert out.value == pytest.approx(3.0)
    assert out.unit == u.s


def test_stack_axis_reduce_rejected():
    pts = u.Quantity(np.arange(5.0), u.R_sun)
    stack = StackDataset(pts, pts, pts, {"v": u.Quantity(np.ones(5), D)})
    with pytest.raises(EvaluationError, match="'all'"):
        node("mean", "r").evaluate({"x": stack})


# -- per-function registration -----------------------------------------------


@pytest.mark.parametrize("function", REDUCERS)
def test_every_reducer_has_a_registered_type(function):
    type_name = type_name_for(function)
    spec = NODE_REGISTRY.get(type_name)
    assert issubclass(spec.cls, ReducerNode)
    assert spec.cls.type_name == type_name
    # A factory-generated class must report its real origin module, not
    # 'abc' (type()'s default without an explicit __module__).
    assert spec.cls.__module__ == ReducerNode.__module__
    instance = spec.cls()
    assert instance.function == function


def test_fresh_node_has_no_function_selected_error_path():
    x = Array(u.Quantity([1.0, 2.0], u.km))
    out = node("sum").evaluate({"x": x})
    assert isinstance(out, Number)
    with pytest.raises(EvaluationError, match="not connected"):
        node("sum").evaluate({})
