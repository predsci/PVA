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
