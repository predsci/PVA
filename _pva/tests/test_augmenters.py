"""Tests for base/nodes/functions/augmenters.py (per-function node
types)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError
from _pva.base import NODE_REGISTRY
from _pva.base.nodes.functions import AugmenterNode
from _pva.base import Array
from _pva.base.nodes.functions._scaffold import type_name_for
from _pva.base.nodes.functions.registry_entries import AUGMENTERS

D = u.dimensionless_unscaled


def arr(values, unit=D) -> Array:
    return Array(u.Quantity(np.asarray(values), unit))


def node(function: str, **params) -> AugmenterNode:
    """The registered per-function node instance for ``function``; each
    hand-written subclass declares only the params its own function
    reads."""
    n = NODE_REGISTRY.get(type_name_for(function)).cls()
    for name, value in params.items():
        n.params.set(name, value)
    return n


# -- joins ------------------------------------------------------------------


def test_concatenate_converts_units():
    out = node("concatenate").evaluate(
        {"a": arr([1.0, 2.0], u.km), "b": arr([500.0], u.m)}
    )
    assert out.quantity.unit == u.km
    np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 0.5])


def test_concatenate_axis():
    out = node("concatenate", axis=1).evaluate(
        {"a": arr(np.ones((2, 2))), "b": arr(np.zeros((2, 1)))}
    )
    assert out.shape == (2, 3)


def test_stack_new_axis():
    out = node("stack").evaluate({"a": arr([1.0, 2.0]), "b": arr([3.0, 4.0])})
    assert out.shape == (2, 2)
    np.testing.assert_allclose(out.quantity.value, [[1.0, 2.0], [3.0, 4.0]])


def test_join_requires_b():
    with pytest.raises(EvaluationError, match="connect port 'b'"):
        node("concatenate").evaluate({"a": arr([1.0])})


def test_join_incompatible_units():
    with pytest.raises(EvaluationError, match="cannot convert"):
        node("stack").evaluate({"a": arr([1.0], u.km), "b": arr([1.0], u.s)})


# -- tile / repeat ----------------------------------------------------------


def test_tile():
    out = node("tile", reps="2").evaluate({"a": arr([1.0, 2.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 1.0, 2.0])
    assert out.quantity.unit == u.km


def test_tile_multi_reps():
    out = node("tile", reps="2,3").evaluate({"a": arr([[1.0]])})
    assert out.shape == (2, 3)


def test_repeat_axis():
    out = node("repeat", repeats=2, axis=0).evaluate({"a": arr([[1.0, 2.0]])})
    assert out.shape == (2, 2)


def test_repeat_requires_repeats():
    with pytest.raises(EvaluationError, match="repeats"):
        node("repeat").evaluate({"a": arr([1.0])})


# -- reshape family ---------------------------------------------------------


def test_reshape_with_minus_one():
    out = node("reshape", shape="2,-1").evaluate({"a": arr(np.arange(6.0))})
    assert out.shape == (2, 3)


def test_reshape_bad_text():
    with pytest.raises(EvaluationError, match="comma-separated"):
        node("reshape", shape="2,x").evaluate({"a": arr(np.arange(6.0))})


def test_reshape_incompatible_shape():
    with pytest.raises(EvaluationError):
        node("reshape", shape="4,4").evaluate({"a": arr(np.arange(6.0))})


def test_ravel():
    out = node("ravel").evaluate({"a": arr(np.ones((2, 3)))})
    assert out.shape == (6,)


def test_transpose_default_reverses():
    out = node("transpose").evaluate({"a": arr(np.ones((2, 3)))})
    assert out.shape == (3, 2)


def test_transpose_permutation():
    out = node("transpose", axes="0,2,1").evaluate({"a": arr(np.ones((2, 3, 4)))})
    assert out.shape == (2, 4, 3)


def test_moveaxis():
    out = node("moveaxis", source=0, destination=2).evaluate(
        {"a": arr(np.ones((2, 3, 4)))}
    )
    assert out.shape == (3, 4, 2)


# -- rearrange --------------------------------------------------------------


def test_flip_axis():
    out = node("flip", axis=0).evaluate({"a": arr([1.0, 2.0, 3.0])})
    np.testing.assert_allclose(out.quantity.value, [3.0, 2.0, 1.0])


def test_roll():
    out = node("roll", shift=1, axis=0).evaluate({"a": arr([1.0, 2.0, 3.0])})
    np.testing.assert_allclose(out.quantity.value, [3.0, 1.0, 2.0])


def test_pad_nan_default():
    out = node("pad", pad_width="1").evaluate({"a": arr([1.0, 2.0], u.km)})
    assert out.shape == (4,)
    assert np.isnan(out.quantity.value[0]) and np.isnan(out.quantity.value[-1])
    assert out.quantity.unit == u.km


def test_pad_asymmetric():
    out = node("pad", pad_width="0,2", pad_value=0.0).evaluate({"a": arr([1.0])})
    np.testing.assert_allclose(out.quantity.value, [1.0, 0.0, 0.0])


def test_pad_per_axis_pairs():
    out = node("pad", pad_width="1,1;0,0", pad_value=0.0).evaluate(
        {"a": arr(np.ones((2, 2)))}
    )
    assert out.shape == (4, 2)


def test_pad_int_with_nan_errors():
    with pytest.raises(EvaluationError, match="int"):
        node("pad", pad_width="1").evaluate(
            {"a": Array(u.Quantity(np.array([1, 2]), D, dtype=None))}
        )


def test_pad_wrong_pair_count():
    with pytest.raises(EvaluationError, match="per-axis"):
        node("pad", pad_width="1,1;2,2;3,3", pad_value=0.0).evaluate(
            {"a": arr(np.ones((2, 2)))}
        )


# -- boolean data + misc -----------------------------------------------------


def test_flip_boolean_dtype_preserved():
    m = Array(u.Quantity(np.array([True, False]), D))
    out = node("flip", axis=0).evaluate({"a": m})
    assert out.quantity.dtype == np.bool_
    np.testing.assert_array_equal(out.quantity.value, [False, True])


def test_non_array_input():
    from _pva.base import Number

    with pytest.raises(EvaluationError, match="primitive array"):
        node("ravel").evaluate({"a": Number(u.Quantity(1.0, D))})


# -- per-function registration -----------------------------------------------


@pytest.mark.parametrize("function", AUGMENTERS)
def test_every_augmenter_has_a_registered_type(function):
    type_name = type_name_for(function)
    spec = NODE_REGISTRY.get(type_name)
    assert issubclass(spec.cls, AugmenterNode)
    assert spec.cls.type_name == type_name
    instance = spec.cls()
    assert instance.function == function


@pytest.mark.parametrize("function", AUGMENTERS)
def test_port_b_absent_except_concatenate_and_stack(function):
    n = node(function)
    if function in ("concatenate", "stack"):
        assert "b" in n.inputs
        # Required by use (evaluate errors without it) -- declared
        # non-optional so the UI/validation treat it as such.
        assert n.inputs["b"].optional is False
    else:
        assert "b" not in n.inputs


def test_fresh_node_has_no_function_selected_error_path():
    out = node("ravel").evaluate({"a": arr(np.ones((2, 3)))})
    assert isinstance(out, Array)
    with pytest.raises(EvaluationError, match="not connected"):
        node("ravel").evaluate({})
