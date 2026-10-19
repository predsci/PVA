"""Tests for base/nodes/functions/extract.py."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import FieldLines, GridDataset, StackDataset
from _pva.base import EvaluationError
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base.nodes.functions import ExtractNode
from _pva.base import Array

D = u.dimensionless_unscaled


def scalar_grid() -> GridDataset:
    return GridDataset(
        u.Quantity([1.0, 2.0, 3.0], u.R_sun),
        u.Quantity([0.5, 1.0], u.rad),
        u.Quantity([0.0, 1.0, 2.0, 3.0], u.rad),
        {"br": u.Quantity(np.arange(24.0).reshape(3, 2, 4), u.G)},
    )


def vector_grid() -> GridDataset:
    ones = np.ones((3, 2, 4))
    return GridDataset(
        u.Quantity([1.0, 2.0, 3.0], u.R_sun),
        u.Quantity([0.5, 1.0], u.rad),
        u.Quantity([0.0, 1.0, 2.0, 3.0], u.rad),
        {
            VECTOR_COMPONENTS[0]: u.Quantity(1 * ones, u.G),
            VECTOR_COMPONENTS[1]: u.Quantity(2 * ones, u.G),
            VECTOR_COMPONENTS[2]: u.Quantity(3 * ones, u.G),
        },
    )


def test_default_extracts_scalar_values():
    ds = scalar_grid()
    out = ExtractNode().evaluate({"x": ds})
    assert isinstance(out, Array)
    assert out.quantity.unit == u.G  # unit kept
    np.testing.assert_allclose(out.quantity.value, ds.component("values").value)


def test_scale_keeps_orientation_and_unit():
    n = ExtractNode()
    n.params.set("component", "scale_r")
    out = n.evaluate({"x": scalar_grid()})
    assert out.shape == (3, 1, 1)  # orientation-tagged
    assert out.quantity.unit == u.R_sun


def test_vector_grid_needs_explicit_choice():
    with pytest.raises(EvaluationError, match="no default component"):
        ExtractNode().evaluate({"x": vector_grid()})


def test_vector_component_choice():
    n = ExtractNode()
    n.params.set("component", "values_theta")
    out = n.evaluate({"x": vector_grid()})
    np.testing.assert_allclose(out.quantity.value, 2.0)


def test_stack_value_and_points():
    pts = u.Quantity(np.arange(6.0).reshape(2, 3), u.R_sun)
    fl = FieldLines(pts, pts, pts, {"integral": u.Quantity(pts.value, u.s)})
    n = ExtractNode()
    n.refresh_domains({"x": fl})  # interface refresh derives the domain
    n.params.set("component", "integral")
    out = n.evaluate({"x": fl})
    assert out.quantity.unit == u.s
    n2 = ExtractNode()
    n2.params.set("component", "points")
    bundle = n2.evaluate({"x": fl})
    assert bundle.shape == (2, 3, 3)  # (M, 3, N) convention


def test_stack_time_component_orientation_tagged():
    # 'time' extracts orientation-tagged, (M, 1) for a
    # 2-D (FieldLines) stack.
    pts = u.Quantity(np.arange(6.0).reshape(2, 3), u.R_sun)
    fl = FieldLines(pts, pts, pts, time=u.Quantity([0.0, 1.0], u.day))
    n = ExtractNode()
    n.refresh_domains({"x": fl})
    n.params.set("component", "time")
    out = n.evaluate({"x": fl})
    assert out.shape == (2, 1)
    assert out.quantity.unit == u.day


def test_non_dataset_errors():
    with pytest.raises(EvaluationError, match="expected a dataset"):
        ExtractNode().evaluate({"x": Array(u.Quantity([1.0], D))})


def test_refresh_domains():
    n = ExtractNode()
    n.refresh_domains({"x": scalar_grid()})
    assert n.params["component"].choices == list(scalar_grid().components())


def test_refresh_domains_keeps_a_points_r_selection_against_a_stack():
    """The CHOICE half of the refresh regression (the MULTICHOICE half
    lives in test_unary_functions): before points_r/t/p entered
    ``StackDataset.components()``, refresh_component_param reset a
    CHOICE holding one of them to None on the very next refresh."""
    pts = u.Quantity(np.linspace(1.0, 2.0, 5), u.R_sun)
    stack = StackDataset(pts, pts, pts)
    n = ExtractNode()
    n.params["component"].choices = list(n.params["component"].choices) + ["points_r"]
    n.params.set("component", "points_r")
    n.refresh_domains({"x": stack})
    assert "points_r" in n.params["component"].choices
    assert n.params["component"].value == "points_r"


def test_points_of_a_mixed_unit_stack_extract_dimensionless_rtp():
    stack = StackDataset(
        u.Quantity(np.linspace(1.0, 2.0, 4), u.R_sun),
        u.Quantity(np.linspace(0.1, 1.0, 4), u.rad),
        u.Quantity(np.linspace(0.0, 2.0, 4), u.rad),
    )
    n = ExtractNode()
    n.params.set("component", "points")
    out = n.evaluate({"x": stack})
    assert isinstance(out, Array)
    assert out.shape == (3, 4)
    assert out.quantity.unit == u.dimensionless_unscaled
    np.testing.assert_allclose(out.quantity.value[0], np.linspace(1.0, 2.0, 4))


def _vector_group_stack(units=("G", "G", "G")) -> StackDataset:
    pts = u.Quantity(np.linspace(1.0, 2.0, 4), u.R_sun)
    values = {
        "spine_r": np.arange(4.0) * u.Unit(units[0]),
        "spine_t": np.arange(4.0) * 2 * u.Unit(units[1]),
        "spine_p": np.arange(4.0) * 3 * u.Unit(units[2]),
        "fan_normal_r": np.ones(4) * u.one,
        "fan_normal_t": np.zeros(4) * u.one,
        "fan_normal_p": np.zeros(4) * u.one,
    }
    return StackDataset(pts, pts, pts, values)


def test_stack_offers_vector_groups_and_keeps_scalar_choices():
    n = ExtractNode()
    n.refresh_domains({"x": _vector_group_stack()})
    choices = n.params["component"].choices
    assert "spine" in choices and "fan_normal" in choices
    assert "spine_r" in choices and "points" in choices
    assert choices.count("points") == 1  # points_r/t/p is not a second group


def test_vector_group_extracts_stacked_array_with_shared_unit():
    stack = _vector_group_stack()
    n = ExtractNode()
    n.refresh_domains({"x": stack})
    n.params.set("component", "spine")
    out = n.evaluate({"x": stack})
    assert out.shape == (3, 4)
    assert out.quantity.unit == u.G
    np.testing.assert_allclose(out.quantity.value[1], np.arange(4.0) * 2)
    np.testing.assert_allclose(out.quantity.value[2], np.arange(4.0) * 3)


def test_vector_group_converts_to_the_first_components_unit():
    stack = _vector_group_stack(units=("m", "km", "m"))
    n = ExtractNode()
    n.refresh_domains({"x": stack})
    n.params.set("component", "spine")
    out = n.evaluate({"x": stack})
    assert out.quantity.unit == u.m
    np.testing.assert_allclose(out.quantity.value[1], np.arange(4.0) * 2000.0)


def test_vector_group_with_incompatible_units_raises():
    stack = _vector_group_stack(units=("G", "s", "G"))
    n = ExtractNode()
    n.refresh_domains({"x": stack})
    n.params.set("component", "spine")
    with pytest.raises(EvaluationError, match="spine"):
        n.evaluate({"x": stack})


def test_grid_with_a_triple_offers_the_group():
    shape = (3, 2, 4)
    grid = GridDataset(
        u.Quantity([1.0, 2.0, 3.0], u.R_sun),
        u.Quantity([0.5, 1.0], u.rad),
        u.Quantity([0.0, 1.0, 2.0, 3.0], u.rad),
        {
            "e_r": np.ones(shape) * u.G,
            "e_t": 2 * np.ones(shape) * u.G,
            "e_p": 3 * np.ones(shape) * u.G,
        },
    )
    n = ExtractNode()
    n.refresh_domains({"x": grid})
    assert "e" in n.params["component"].choices
    assert "e_r" in n.params["component"].choices
    n.params.set("component", "e")
    out = n.evaluate({"x": grid})
    assert out.shape == (3, 3, 2, 4)


def test_blank_default_choice_is_unchanged_by_groups():
    n = ExtractNode()
    n.refresh_domains({"x": _vector_group_stack()})
    assert n.params["component"].value is None
    with pytest.raises(EvaluationError, match="no single default"):
        n.evaluate({"x": _vector_group_stack()})


def test_one_point_stack_group_is_three_by_one():
    one = StackDataset(
        u.Quantity([1.0], u.R_sun),
        u.Quantity([1.0], u.rad),
        u.Quantity([1.0], u.rad),
        {"v_r": [1.0] * u.one, "v_t": [2.0] * u.one, "v_p": [3.0] * u.one},
    )
    n = ExtractNode()
    n.refresh_domains({"x": one})
    n.params.set("component", "v")
    assert n.evaluate({"x": one}).shape == (3, 1)


def test_real_component_wins_over_a_same_named_triple():
    pts = u.Quantity(np.linspace(1.0, 2.0, 4), u.R_sun)
    stack = StackDataset(
        pts,
        pts,
        pts,
        {
            "x": np.full(4, 7.0) * u.G,
            "x_r": np.ones(4) * u.G,
            "x_t": np.ones(4) * u.G,
            "x_p": np.ones(4) * u.G,
        },
    )
    n = ExtractNode()
    n.refresh_domains({"x": stack})
    assert n.params["component"].choices.count("x") == 1
    n.params.set("component", "x")
    out = n.evaluate({"x": stack})
    assert out.shape == (4,)
    np.testing.assert_allclose(out.quantity.value, 7.0)
