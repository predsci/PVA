"""Tests for base/nodes/functions/conditionals.py."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset, StackDataset, SurfaceDataset
from _pva.base import EvaluationError
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base.nodes.functions import (
    ApplyNode,
    FilterNode,
    FilterPointsNode,
    ReplaceNode,
    ReplaceWhereNode,
)
from _pva.base import Array, Number

D = u.dimensionless_unscaled

R = [1.0, 2.0, 3.0]
T = [0.5, 1.0]
P = [0.0, 1.0, 2.0, 3.0]


def arr(values, unit=D) -> Array:
    return Array(u.Quantity(np.asarray(values, dtype=float), unit))


def grid(values=None, unit=u.km, name="br", r=R, t=T, p=P) -> GridDataset:
    shape = (len(r), len(t), len(p))
    if values is None:
        values = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    return GridDataset(
        u.Quantity(r, u.R_sun),
        u.Quantity(t, u.rad),
        u.Quantity(p, u.rad),
        {name: u.Quantity(np.asarray(values, dtype=float), unit)},
    )


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


class TestFilter:
    def test_threshold_condition(self):
        x = arr([1.0, 2.0, 3.0, 4.0], u.km)
        n = FilterNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        out = n.evaluate({"x": x})
        assert isinstance(out, Array)
        np.testing.assert_allclose(out.quantity.value, [3.0, 4.0])
        assert out.quantity.unit == u.km

    def test_flattens(self):
        x = Array(u.Quantity(np.arange(6.0).reshape(2, 3), u.km))
        n = FilterNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        out = n.evaluate({"x": x})
        assert out.quantity.ndim == 1
        np.testing.assert_allclose(out.quantity.value, [3.0, 4.0, 5.0])

    def test_operand_unit_conversion(self):
        x = arr([1.0, 2.0, 3.0], u.m)
        operand = Number(u.Quantity(0.0015, u.km))  # 1.5 m
        n = FilterNode()
        n.params.set("condition", "greater")
        out = n.evaluate({"x": x, "operand": operand})
        np.testing.assert_allclose(out.quantity.value, [2.0, 3.0])

    def test_operand_incompatible_unit_error(self):
        x = arr([1.0, 2.0], u.m)
        operand = Number(u.Quantity(1.0, u.s))
        n = FilterNode()
        n.params.set("condition", "greater")
        with pytest.raises(EvaluationError, match="cannot convert"):
            n.evaluate({"x": x, "operand": operand})

    def test_predicate_condition(self):
        x = arr([1.0, np.nan, 3.0], u.km)
        n = FilterNode()
        n.params.set("condition", "isnan")
        out = n.evaluate({"x": x})
        assert out.quantity.value.shape == (1,)
        assert np.isnan(out.quantity.value[0])

    def test_predicate_rejects_operand(self):
        x = arr([1.0, 2.0], u.km)
        n = FilterNode()
        n.params.set("condition", "isnan")
        with pytest.raises(EvaluationError, match="unary"):
            n.evaluate({"x": x, "operand": arr([1.0, 2.0])})

    def test_invert_flips_selection(self):
        x = arr([1.0, 2.0, 3.0, 4.0], u.km)
        n = FilterNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        n.params.set("invert", True)
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.0])

    def test_isclose_rtol(self):
        x = arr([1.0, 1.2, 2.0], u.km)
        n = FilterNode()
        n.params.set("condition", "isclose")
        n.params.set("threshold", 1.0)
        n.params.set("rtol", 0.25)
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(sorted(out.quantity.value), [1.0, 1.2])

    def test_isclose_atol(self):
        x = arr([1.0, 1.2, 2.0], u.km)
        n = FilterNode()
        n.params.set("condition", "isclose")
        n.params.set("threshold", 1.0)
        n.params.set("rtol", 0.0)
        n.params.set("atol", 0.25)
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(sorted(out.quantity.value), [1.0, 1.2])

    def test_threshold_blank_and_no_operand_errors(self):
        x = arr([1.0, 2.0], u.km)
        n = FilterNode()
        n.params.set("condition", "greater")
        with pytest.raises(EvaluationError, match="threshold"):
            n.evaluate({"x": x})


# ---------------------------------------------------------------------------
# Filter Points
# ---------------------------------------------------------------------------


class TestFilterPoints:
    def test_threshold_condition_and_sampling(self):
        x = grid()
        n = FilterPointsNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 20.0)
        out = n.evaluate({"x": x})
        assert isinstance(out, StackDataset)
        values = x.component("values").value
        mask = values > 20.0
        ir, it, ip = np.nonzero(mask)
        np.testing.assert_allclose(out.r.value, x.r.value[ir])
        np.testing.assert_allclose(out.t.value, x.t.value[it])
        np.testing.assert_allclose(out.p.value, x.p.value[ip])
        np.testing.assert_allclose(out.component("br").value, values[mask])

    def test_operand_singular_axis_broadcast(self):
        x = grid()  # (3, 2, 4), values 1..24
        # operand shares x's r/t scales but is singular on phi -- it
        # broadcasts onto x without growing it.
        operand_values = np.full((3, 2, 1), 10.0)
        operand = grid(values=operand_values, unit=u.km, name="thresh", p=[0.0])
        n = FilterPointsNode()
        n.params.set("condition", "greater")
        out = n.evaluate({"x": x, "operand": operand})
        expected = x.component("values").value > 10.0
        assert out.shape == (int(expected.sum()),)

    def test_empty_selection_error(self):
        x = grid()
        n = FilterPointsNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 1000.0)
        with pytest.raises(EvaluationError, match="no points"):
            n.evaluate({"x": x})

    def test_misaligned_operand_grid_error(self):
        x = grid()
        operand = grid(r=[1.1, 2.1, 3.1], name="op")
        n = FilterPointsNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 0.0)
        with pytest.raises(EvaluationError, match="pair-average"):
            n.evaluate({"x": x, "operand": operand})

    def test_requires_grid_input(self):
        n = FilterPointsNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 0.0)
        with pytest.raises(EvaluationError, match="dataset\\(grid\\)"):
            n.evaluate({"x": arr([1.0, 2.0])})


# ---------------------------------------------------------------------------
# Replace
# ---------------------------------------------------------------------------


class TestReplace:
    def test_threshold_condition_default_nan_fill(self):
        x = arr([1.0, 2.0, 3.0, 4.0], u.km)
        n = ReplaceNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        out = n.evaluate({"x": x})
        assert isinstance(out, Array)
        np.testing.assert_allclose(out.quantity.value[:2], [1.0, 2.0])
        assert np.all(np.isnan(out.quantity.value[2:]))

    def test_explicit_fill(self):
        x = arr([1.0, 2.0, 3.0], u.km)
        n = ReplaceNode()
        n.params.set("condition", "greater_equal")
        n.params.set("threshold", 2.0)
        n.params.set("fill", -1.0)
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(out.quantity.value, [1.0, -1.0, -1.0])

    def test_int_dtype_guard(self):
        x = Array(
            u.Quantity(
                np.array([1, 2, 3], dtype=np.int64), u.km, dtype=None, copy=False
            )
        )
        n = ReplaceNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 1.0)
        with pytest.raises(EvaluationError, match="integral"):
            n.evaluate({"x": x})

    def test_predicate_condition_replaces_nans(self):
        x = arr([1.0, np.nan, 3.0], u.km)
        n = ReplaceNode()
        n.params.set("condition", "isnan")
        n.params.set("fill", -1.0)
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(out.quantity.value, [1.0, -1.0, 3.0])

    def test_predicate_rejects_operand(self):
        x = arr([1.0, 2.0], u.km)
        n = ReplaceNode()
        n.params.set("condition", "isnan")
        with pytest.raises(EvaluationError, match="unary"):
            n.evaluate({"x": x, "operand": arr([1.0, 2.0])})

    def test_invert_flips_selection(self):
        x = arr([1.0, 2.0, 3.0, 4.0], u.km)
        n = ReplaceNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        n.params.set("invert", True)
        n.params.set("fill", -1.0)
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(out.quantity.value, [-1.0, -1.0, 3.0, 4.0])

    def test_dataset_target_uses_selected_component(self):
        ones = np.ones((3, 2, 4))
        ds = GridDataset(
            u.Quantity(R, u.R_sun),
            u.Quantity(T, u.rad),
            u.Quantity(P, u.rad),
            {
                VECTOR_COMPONENTS[0]: u.Quantity(1 * ones, u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(5 * ones, u.G),
                VECTOR_COMPONENTS[2]: u.Quantity(9 * ones, u.G),
            },
        )
        n = ReplaceNode()
        n.inputs["x"].component = "values_theta"
        n.params.set("condition", "greater")
        n.params.set("threshold", 4.0)
        n.params.set("fill", 0.0)
        out = n.evaluate({"x": ds})
        assert out.variant == "vector"
        np.testing.assert_allclose(out.component("values_r").value, 1.0)
        np.testing.assert_allclose(out.component("values_theta").value, 0.0)
        np.testing.assert_allclose(out.component("values_phi").value, 9.0)

    def test_surface_target_keeps_faces(self):
        # A value-only op (SCHEMA § Datasets): Replace never touches the
        # point count, so a SurfaceDataset's faces survive unchanged.
        pts = np.array([1.0, 1.0, 1.0, 1.0])
        ang = np.array([0.0, 0.5, 1.0, 1.5])
        faces = np.array([3, 0, 1, 2, 3, 0, 2, 3])
        ds = SurfaceDataset(
            u.Quantity(pts, u.R_sun),
            u.Quantity(ang, u.rad),
            u.Quantity(ang, u.rad),
            {"speed": u.Quantity([1.0, 2.0, 3.0, 4.0], u.km / u.s)},
            faces=faces,
        )
        n = ReplaceNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        n.params.set("fill", 0.0)
        out = n.evaluate({"x": ds})
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, faces)
        np.testing.assert_allclose(out.component("speed").value, [1.0, 2.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# Replace Where
# ---------------------------------------------------------------------------


class TestReplaceWhere:
    def test_threshold_condition(self):
        x = arr([1.0, 2.0, 3.0, 4.0], u.km)
        replacement = arr([0.0, 0.0, 0.0, 0.0], u.km)
        n = ReplaceWhereNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        out = n.evaluate({"x": x, "replacement": replacement})
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 0.0, 0.0])

    def test_replacement_unit_conversion(self):
        x = arr([1000.0, 2000.0, 3000.0], u.m)
        replacement = Number(u.Quantity(1.0, u.km))  # 1000 m
        n = ReplaceWhereNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 1500.0)
        out = n.evaluate({"x": x, "replacement": replacement})
        np.testing.assert_allclose(out.quantity.value, [1000.0, 1000.0, 1000.0])
        assert out.quantity.unit == u.m

    def test_replacement_incompatible_unit_error(self):
        x = arr([1.0, 2.0], u.m)
        replacement = Number(u.Quantity(1.0, u.s))
        n = ReplaceWhereNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 0.0)
        with pytest.raises(EvaluationError, match="cannot convert"):
            n.evaluate({"x": x, "replacement": replacement})

    def test_replacement_misalignment_error(self):
        x = grid()
        replacement = grid(r=[1.1, 2.1, 3.1], name="op")
        n = ReplaceWhereNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 0.0)
        with pytest.raises(EvaluationError, match="pair-average"):
            n.evaluate({"x": x, "replacement": replacement})

    def test_replacement_dataset_anchors_on_array_x(self):
        # x is a bare Array and replacement is a dataset -- the
        # output must stay an Array (anchored on x), not silently
        # become a copy of the replacement's own dataset (the Binary
        # Function "dataset wins the anchor" rule does not apply here).
        x = Array(u.Quantity(np.arange(30.0).reshape(5, 2, 3), u.km))
        replacement = GridDataset(
            u.Quantity([1.0, 2.0, 3.0, 4.0, 5.0], u.R_sun),
            u.Quantity([0.1, 0.2], u.rad),
            u.Quantity([0.0, 1.0, 2.0], u.rad),
            {"val": u.Quantity(np.zeros((5, 2, 3)), u.km)},
        )
        n = ReplaceWhereNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 10.0)
        out = n.evaluate({"x": x, "replacement": replacement})
        assert isinstance(out, Array)
        expected = np.where(x.quantity.value > 10.0, 0.0, x.quantity.value)
        np.testing.assert_allclose(out.quantity.value, expected)

    def test_operand_dataset_aligns_onto_array_x(self):
        # Second site: condition_mask's operand path has the same
        # anchor-picking bug when x is an Array and operand is a
        # dataset.
        x = Array(u.Quantity(np.arange(30.0).reshape(5, 2, 3), u.km))
        operand = GridDataset(
            u.Quantity([1.0, 2.0, 3.0, 4.0, 5.0], u.R_sun),
            u.Quantity([0.1, 0.2], u.rad),
            u.Quantity([0.0, 1.0, 2.0], u.rad),
            {"thresh": u.Quantity(np.full((5, 2, 3), 10.0), u.km)},
        )
        replacement = arr([0.0], u.km)
        n = ReplaceWhereNode()
        n.params.set("condition", "greater")
        out = n.evaluate({"x": x, "replacement": replacement, "operand": operand})
        assert isinstance(out, Array)
        expected = np.where(x.quantity.value > 10.0, 0.0, x.quantity.value)
        np.testing.assert_allclose(out.quantity.value, expected)


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


class TestConditionalVisibility:
    """The relevance mapping proven on Conditionals: the ``condition``
    dropdown repopulates the visible parameters."""

    def test_blank_condition_hides_threshold_rtol_atol(self):
        n = FilterNode()
        visible = set(n.visible_params())
        assert visible == {"condition", "invert"}

    def test_comparison_shows_threshold_only(self):
        n = FilterNode()
        n.params.set("condition", "greater")
        visible = set(n.visible_params())
        assert visible == {"condition", "invert", "threshold"}

    def test_isclose_shows_threshold_rtol_and_atol(self):
        n = FilterNode()
        n.params.set("condition", "isclose")
        visible = set(n.visible_params())
        assert visible == {"condition", "invert", "threshold", "rtol", "atol"}

    def test_predicate_shows_neither_threshold_nor_tolerances(self):
        n = FilterNode()
        n.params.set("condition", "isnan")
        visible = set(n.visible_params())
        assert visible == {"condition", "invert"}

    def test_switching_back_to_blank_hides_threshold_again(self):
        n = FilterNode()
        n.params.set("condition", "greater")
        assert "threshold" in n.visible_params()
        n.params.set("condition", None)
        assert "threshold" not in n.visible_params()

    def test_node_extras_always_visible_regardless_of_condition(self):
        n = ReplaceNode()
        assert "fill" in n.visible_params()
        n.params.set("condition", "isclose")
        assert "fill" in n.visible_params()

        a = ApplyNode()
        assert "function" in a.visible_params()
        a.params.set("condition", "isnan")
        assert "function" in a.visible_params()


class TestApply:
    def test_threshold_condition_raw_value_unit_preserved(self):
        x = arr([1.0, 4.0, 9.0], u.km)
        n = ApplyNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        n.params.set("function", "sqrt")
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 3.0])
        assert out.quantity.unit == u.km  # raw-value rule: unit unchanged

    def test_special_functions_excluded_from_choices(self):
        # The param-bearing Unary Functions and the three param-free
        # but unit-changing ones are excluded; normalize has neither
        # restriction and is included.
        n = ApplyNode()
        choices = n.params["function"].choices
        assert "sqrt" in choices
        assert "normalize" in choices
        for special in (
            "clip",
            "convert",
            "round",
            "nan_to_num",
            "heaviside",
            "deg2rad",
            "rad2deg",
            "unwrap",
            "root",
            "scale",
            "offset",
        ):
            assert special not in choices

    def test_optional_param_functions_stay_in_choices(self):
        # log/exp have one optional bespoke param (base) -- Apply runs
        # the plain function, so they stay available like any other
        # zero-param entry.
        n = ApplyNode()
        choices = n.params["function"].choices
        assert "log" in choices
        assert "exp" in choices

    def test_invert_flips_selection(self):
        x = arr([1.0, 4.0, 9.0], u.km)
        n = ApplyNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 2.0)
        n.params.set("invert", True)
        n.params.set("function", "sqrt")
        out = n.evaluate({"x": x})
        np.testing.assert_allclose(out.quantity.value, [1.0, 4.0, 9.0])

    def test_dataset_target_uses_selected_component(self):
        x = grid()
        n = ApplyNode()
        n.params.set("condition", "greater")
        n.params.set("threshold", 9.0)
        n.params.set("function", "negative")
        out = n.evaluate({"x": x})
        expected = x.component("values").value.copy()
        mask = expected > 9.0
        expected[mask] = -expected[mask]
        np.testing.assert_allclose(out.component("values").value, expected)
        assert out.component("values").unit == u.km
