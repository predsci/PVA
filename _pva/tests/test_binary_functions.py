"""Tests for base/nodes/functions/binary_functions.py (per-function
node types)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset
from _pva.base import EvaluationError
from _pva.base import NODE_REGISTRY
from _pva.base.nodes.functions import BinaryFunctionNode
from _pva.base import Array, Number
from _pva.base.nodes.functions._scaffold import type_name_for
from _pva.base.nodes.functions.registry_entries import BINARY_FUNCTIONS

D = u.dimensionless_unscaled

R = [1.0, 2.0, 3.0]
T = [0.5, 1.0]
P = [0.0, 1.0, 2.0, 3.0]


def grid(values=None, unit=u.km, name="br", r=R, t=T, p=P) -> GridDataset:
    shape = (len(r), len(t), len(p))
    if values is None:
        values = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    return GridDataset(
        u.Quantity(r, u.R_sun),
        u.Quantity(t, u.rad),
        u.Quantity(p, u.rad),
        {name: u.Quantity(np.asarray(values), unit)},
    )


def node(function: str) -> BinaryFunctionNode:
    """The registered per-function node instance for ``function``."""
    return NODE_REGISTRY.get(type_name_for(function)).cls()


# -- values vs values -------------------------------------------------------


def test_add_aligned_grids():
    a, b = grid(), grid()
    out = node("add").evaluate({"a": a, "b": b})
    assert isinstance(out, GridDataset)
    assert list(out.values.keys()) == ["br"]  # inherits a's names
    np.testing.assert_allclose(
        out.component("values").value, 2 * a.component("values").value
    )
    np.testing.assert_allclose(out.r.value, a.r.value)


def test_singular_broadcast_surviving_scale():
    a = grid(t=[0.75], values=np.ones((3, 1, 4)))
    b = grid()
    out = node("add").evaluate({"a": a, "b": b})
    assert out.shape == (3, 2, 4)
    # the non-singular operand's theta scale survives
    np.testing.assert_allclose(out.t.value, b.t.value)
    np.testing.assert_allclose(
        out.component("values").value, 1.0 + b.component("values").value
    )


def test_misaligned_scales_error_with_remedy():
    a = grid()
    b = grid(r=[1.1, 2.1, 3.1])
    with pytest.raises(EvaluationError, match="pair-average"):
        node("add").evaluate({"a": a, "b": b})


def test_size_mismatch_error():
    a = grid()
    b = grid(p=[0.0, 1.0, 2.0], values=np.ones((3, 2, 3)))
    with pytest.raises(EvaluationError, match="does not align"):
        node("add").evaluate({"a": a, "b": b})


# -- values vs scale --------------------------------------------------------


def test_values_plus_operand_scale():
    a = grid(unit=u.R_sun)
    b = grid()
    n = node("add")
    n.inputs["b"].component = "scale_r"
    out = n.evaluate({"a": a, "b": b})
    expected = a.component("values").value + np.reshape(b.r.value, (3, 1, 1))
    np.testing.assert_allclose(out.component("values").value, expected)
    assert out.component("values").unit == u.R_sun
    np.testing.assert_allclose(out.r.value, a.r.value)  # scales untouched


# -- scale vs scale ---------------------------------------------------------


def test_scale_minus_scale_changes_grid():
    a = grid()
    b = grid(r=[0.9, 1.7, 2.4])
    n = node("subtract")
    n.inputs["a"].component = "scale_r"
    n.inputs["b"].component = "scale_r"
    out = n.evaluate({"a": a, "b": b})
    # no coordinate check: comparing two grids is legal
    np.testing.assert_allclose(out.r.value, [0.1, 0.3, 0.6])
    # values untouched
    np.testing.assert_allclose(
        out.component("values").value, a.component("values").value
    )


def test_full_values_cannot_modify_scale_target():
    a, b = grid(), grid()
    n = node("add")
    n.inputs["a"].component = "scale_r"
    with pytest.raises(EvaluationError, match="broadcast"):
        n.evaluate({"a": a, "b": b})


# -- units ------------------------------------------------------------------


def test_operand_unit_conversion():
    a = grid(unit=u.km)
    b = Number(u.Quantity(500.0, u.m))
    out = node("add").evaluate({"a": a, "b": b})
    np.testing.assert_allclose(
        out.component("values").value, grid().component("values").value + 0.5
    )
    assert out.component("values").unit == u.km


def test_incompatible_units_error():
    a = grid(unit=u.km)
    b = Number(u.Quantity(1.0, u.s))
    with pytest.raises(EvaluationError, match="cannot convert"):
        node("add").evaluate({"a": a, "b": b})


def test_multiply_derives_unit():
    a = grid(unit=u.km)
    b = Number(u.Quantity(2.0, u.s**-1))
    out = node("multiply").evaluate({"a": a, "b": b})
    assert out.component("values").unit == u.km / u.s
    np.testing.assert_allclose(
        out.component("values").value, 2 * grid().component("values").value
    )


def test_divide_derives_unit():
    a = Array(u.Quantity([4.0, 8.0], u.m))
    b = Array(u.Quantity([2.0, 2.0], u.s))
    out = node("divide").evaluate({"a": a, "b": b})
    assert out.quantity.unit == u.m / u.s
    np.testing.assert_allclose(out.quantity.value, [2.0, 4.0])


def test_power_scalar_exponent():
    a = Array(u.Quantity([2.0, 3.0], u.m))
    b = Number(u.Quantity(2.0, D))
    out = node("power").evaluate({"a": a, "b": b})
    assert out.quantity.unit == u.m**2
    np.testing.assert_allclose(out.quantity.value, [4.0, 9.0])


def test_power_array_exponent_on_dimensioned_base_errors():
    a = Array(u.Quantity([2.0, 3.0], u.m))
    b = Array(u.Quantity([1.0, 2.0], D))
    with pytest.raises(EvaluationError, match="scalar exponent"):
        node("power").evaluate({"a": a, "b": b})


def test_power_dimensioned_exponent_errors():
    a = Array(u.Quantity([2.0], D))
    b = Number(u.Quantity(2.0, u.m))
    with pytest.raises(EvaluationError, match="dimensionless"):
        node("power").evaluate({"a": a, "b": b})


def test_power_exponent_param_without_b():
    n = node("power")
    n.params.set("exponent", 2.0)
    a = Array(u.Quantity([2.0, 3.0], u.km))
    out = n.evaluate({"a": a})
    assert out.quantity.unit == u.km**2
    np.testing.assert_allclose(out.quantity.value, [4.0, 9.0])


def test_power_port_b_overrides_exponent_param():
    n = node("power")
    n.params.set("exponent", 5.0)
    a = Array(u.Quantity([2.0, 3.0], u.km))
    b = Number(u.Quantity(2.0, D))
    out = n.evaluate({"a": a, "b": b})
    assert out.quantity.unit == u.km**2
    np.testing.assert_allclose(out.quantity.value, [4.0, 9.0])


def test_power_requires_exponent_or_b():
    n = node("power")
    a = Array(u.Quantity([2.0, 3.0], u.km))
    with pytest.raises(EvaluationError, match="set 'exponent' or connect port b"):
        n.evaluate({"a": a})


def test_mod_divisor_param_in_target_unit():
    n = node("mod")
    n.params.set("divisor", 3.0)
    a = Array(u.Quantity([5.0, 7.0], u.km))
    out = n.evaluate({"a": a})
    assert out.quantity.unit == u.km
    np.testing.assert_allclose(out.quantity.value, [2.0, 1.0])


def test_floor_divide_divisor_param():
    n = node("floor_divide")
    n.params.set("divisor", 4.0)
    a = Array(u.Quantity([7.0, 9.0], u.km))
    out = n.evaluate({"a": a})
    # floor_divide is registered dimensionless-out (BINARY_OUT_OVERRIDES),
    # unaffected by the fixed-operand path.
    assert out.quantity.unit == D
    np.testing.assert_allclose(out.quantity.value, [1.0, 2.0])


def test_param_bearing_binary_nodes_are_zero_arg_constructible_and_named():
    for type_name, function in (
        ("Power", "power"),
        ("Mod", "mod"),
        ("Floor Divide", "floor_divide"),
    ):
        spec = NODE_REGISTRY.get(type_name)
        assert issubclass(spec.cls, BinaryFunctionNode)
        assert spec.cls.type_name == type_name
        instance = spec.cls()
        assert instance.function == function


def test_arctan2_yields_radians():
    a = Array(u.Quantity([1.0], u.km))
    b = Array(u.Quantity([1000.0], u.m))
    out = node("arctan2").evaluate({"a": a, "b": b})
    assert out.quantity.unit == u.rad
    np.testing.assert_allclose(out.quantity.value, [np.pi / 4])


# -- typing -----------------------------------------------------------------


def test_all_primitive_yields_array():
    a = Array(u.Quantity([1.0, 2.0], u.km))
    b = Array(u.Quantity([3.0, 4.0], u.km))
    out = node("add").evaluate({"a": a, "b": b})
    assert isinstance(out, Array)
    np.testing.assert_allclose(out.quantity.value, [4.0, 6.0])


def test_number_pair_yields_number():
    a = Number(u.Quantity(1.0, u.km))
    b = Number(u.Quantity(2.0, u.km))
    out = node("add").evaluate({"a": a, "b": b})
    assert isinstance(out, Number)
    assert out.value == pytest.approx(3.0)


def test_dataset_operand_anchors_output():
    a = Array(u.Quantity(np.ones((3, 2, 4)), u.km))
    b = grid()
    out = node("add").evaluate({"a": a, "b": b})
    assert isinstance(out, GridDataset)


# -- per-function registration -----------------------------------------------


@pytest.mark.parametrize("function", BINARY_FUNCTIONS)
def test_every_binary_function_has_a_registered_type(function):
    type_name = type_name_for(function)
    spec = NODE_REGISTRY.get(type_name)
    assert issubclass(spec.cls, BinaryFunctionNode)
    assert spec.cls.type_name == type_name
    # A factory-generated class must report its real origin module, not
    # 'abc' (type()'s default without an explicit __module__).
    assert spec.cls.__module__ == BinaryFunctionNode.__module__
    instance = spec.cls()
    assert instance.function == function


def test_fresh_node_has_no_function_selected_error_path():
    a = Array(u.Quantity([1.0], u.km))
    b = Array(u.Quantity([2.0], u.km))
    out = node("add").evaluate({"a": a, "b": b})
    assert isinstance(out, Array)
    with pytest.raises(EvaluationError, match="not connected"):
        node("add").evaluate({})


# -- per-node alignment tolerance (rtol) -------------------------------------


def test_rtol_default_fails_at_the_global_setting():
    a = grid()
    b = grid(t=[t * 1.001 for t in T])  # theta scales differ by ~1e-3 relative
    with pytest.raises(EvaluationError, match="pair-average"):
        node("divide").evaluate({"a": a, "b": b})


def test_rtol_param_widens_the_tolerance():
    a = grid()
    b = grid(t=[t * 1.001 for t in T])
    n = node("divide")
    n.params.set("rtol", 5e-3)
    out = n.evaluate({"a": a, "b": b})
    assert isinstance(out, GridDataset)


def test_rtol_blank_uses_live_setting(settings):
    n = node("divide")
    assert n.params["rtol"].value is None
    settings.set("align.rtol", 5e-3)
    a = grid()
    b = grid(t=[t * 1.001 for t in T])
    out = n.evaluate({"a": a, "b": b})
    assert isinstance(out, GridDataset)
