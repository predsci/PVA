"""Tests for base/nodes/functions/unary_functions.py (per-function
node types)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset, StackDataset
from _pva.base import EvaluationError
from _pva.base import NODE_REGISTRY
from _pva.base.nodes.functions import UnaryFunctionNode
from _pva.base import Array
from _pva.base.nodes.functions._scaffold import default_component, type_name_for
from _pva.base.nodes.functions.registry_entries import UNARY_FUNCTIONS

D = u.dimensionless_unscaled


def arr(values, unit=D) -> Array:
    return Array(u.Quantity(np.asarray(values), unit))


def scalar_grid(unit=u.G, name="br") -> GridDataset:
    r = u.Quantity([1.0, 2.0, 3.0], u.R_sun)
    t = u.Quantity([0.5, 1.0], u.rad)
    p = u.Quantity([0.0, 1.0, 2.0, 3.0], u.rad)
    values = u.Quantity(np.arange(1.0, 25.0).reshape(3, 2, 4), unit)
    return GridDataset(r, t, p, {name: values})


def node(function: str) -> UnaryFunctionNode:
    """The registered per-function node instance for ``function``
    (the Nodes-menu entry *is* the function; no CHOICE any more)."""
    return NODE_REGISTRY.get(type_name_for(function)).cls()


# -- primitives -------------------------------------------------------------


def test_log_on_primitive_array():
    out = node("log").evaluate({"x": arr([1.0, np.e, np.e**2])})
    assert isinstance(out, Array)
    assert out.quantity.unit == D
    np.testing.assert_allclose(out.quantity.value, [0.0, 1.0, 2.0])


def test_absolute_preserves_unit():
    out = node("absolute").evaluate({"x": arr([-1.0, 2.0], u.km)})
    assert out.quantity.unit == u.km
    np.testing.assert_allclose(out.quantity.value, [1.0, 2.0])


def test_sin_converts_degrees():
    out = node("sin").evaluate({"x": arr([0.0, 90.0], u.deg)})
    assert out.quantity.unit == D
    np.testing.assert_allclose(out.quantity.value, [0.0, 1.0], atol=1e-12)


def test_sin_rejects_lengths():
    with pytest.raises(EvaluationError, match="angle or dimensionless"):
        node("sin").evaluate({"x": arr([1.0], u.km)})


def test_rad2deg():
    out = node("rad2deg").evaluate({"x": arr([np.pi], u.rad)})
    assert out.quantity.unit == u.deg
    np.testing.assert_allclose(out.quantity.value, [180.0])


def test_arcsin_rejects_a_dimensioned_input():
    # Inverse trig (RADIAN_OUT_FUNCS) requires a dimensionless
    # input -- unlike the raw-value exp/log family, it must not accept
    # an arbitrary unit like Gauss.
    with pytest.raises(EvaluationError, match="dimensionless"):
        node("arcsin").evaluate({"x": arr([0.5], u.G)})


def test_arcsin_accepts_dimensionless():
    out = node("arcsin").evaluate({"x": arr([0.5])})
    assert out.quantity.unit == u.rad
    np.testing.assert_allclose(out.quantity.value, [np.arcsin(0.5)])


def test_unwrap_returns_in_the_input_angle_unit():
    # unwrap is the "unit-preserving in spirit" op in the group --
    # a degree input must come back in degrees, not silently convert
    # to radians.
    out = node("unwrap").evaluate({"x": arr([0.0, 350.0, 10.0], u.deg)})
    assert out.quantity.unit == u.deg
    np.testing.assert_allclose(
        out.quantity.value, np.rad2deg(np.unwrap(np.deg2rad([0.0, 350.0, 10.0])))
    )


def test_unwrap_dimensionless_input_stays_radians():
    out = node("unwrap").evaluate({"x": arr([0.0, 6.0, 0.5])})
    assert out.quantity.unit == u.rad
    np.testing.assert_allclose(out.quantity.value, np.unwrap([0.0, 6.0, 0.5]))


def test_sqrt_derives_unit():
    out = node("sqrt").evaluate({"x": arr([4.0, 9.0], u.m**2)})
    assert out.quantity.unit == u.m
    np.testing.assert_allclose(out.quantity.value, [2.0, 3.0])


def test_reciprocal_inverts_unit():
    out = node("reciprocal").evaluate({"x": arr([2.0], u.s)})
    assert out.quantity.unit == u.s**-1
    np.testing.assert_allclose(out.quantity.value, [0.5])


def test_clip_params():
    n = node("clip")
    n.params.set("clip_lo", 1.0)
    n.params.set("clip_hi", 2.0)
    out = n.evaluate({"x": arr([0.0, 1.5, 5.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [1.0, 1.5, 2.0])
    assert out.quantity.unit == u.km


def test_clip_requires_a_bound():
    with pytest.raises(EvaluationError, match="clip_lo"):
        node("clip").evaluate({"x": arr([1.0])})


def test_round_decimals_param():
    n = node("round")
    n.params.set("decimals", 2)
    out = n.evaluate({"x": arr([1.2345, 2.71828], u.km)})
    np.testing.assert_allclose(out.quantity.value, [1.23, 2.72])
    assert out.quantity.unit == u.km


def test_round_defaults_to_zero_decimals():
    out = node("round").evaluate({"x": arr([1.2345, 2.71828])})
    np.testing.assert_allclose(out.quantity.value, [1.0, 3.0])


def test_nan_to_num_substitutions():
    n = node("nan_to_num")
    n.params.set("nan", -1.0)
    n.params.set("posinf", 100.0)
    n.params.set("neginf", -100.0)
    out = n.evaluate({"x": arr([np.nan, np.inf, -np.inf, 2.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [-1.0, 100.0, -100.0, 2.0])
    assert out.quantity.unit == u.km


def test_nan_to_num_blank_nan_defaults_to_zero():
    out = node("nan_to_num").evaluate({"x": arr([np.nan, 3.0])})
    np.testing.assert_allclose(out.quantity.value, [0.0, 3.0])


def test_heaviside_h0_param():
    n = node("heaviside")
    n.params.set("h0", 1.0)
    out = n.evaluate({"x": arr([-1.0, 0.0, 1.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [0.0, 1.0, 1.0])
    assert out.quantity.unit == D


def test_heaviside_defaults_to_half_at_zero():
    out = node("heaviside").evaluate({"x": arr([0.0])})
    np.testing.assert_allclose(out.quantity.value, [0.5])


def test_convert_unit_param():
    n = node("convert")
    n.params.set("unit", "m")
    out = n.evaluate({"x": arr([1.0, 2.0], u.km)})
    assert out.quantity.unit == u.m
    np.testing.assert_allclose(out.quantity.value, [1000.0, 2000.0])


def test_convert_requires_unit():
    with pytest.raises(EvaluationError, match="unit"):
        node("convert").evaluate({"x": arr([1.0], u.km)})


def test_normalize():
    out = node("normalize").evaluate({"x": arr([2.0, 4.0, 6.0], u.km)})
    assert out.quantity.unit == D
    np.testing.assert_allclose(out.quantity.value, [0.0, 0.5, 1.0])


def test_unconnected_port():
    with pytest.raises(EvaluationError, match="not connected"):
        node("log").evaluate({})


def test_log_base_blank_is_natural_log():
    out = node("log").evaluate({"x": arr([1.0, np.e, np.e**2])})
    assert out.quantity.unit == D
    np.testing.assert_allclose(out.quantity.value, [0.0, 1.0, 2.0])


def test_log_base_10_matches_log10():
    n = node("log")
    n.params.set("base", 10.0)
    out = n.evaluate({"x": arr([1.0, 10.0, 100.0])})
    np.testing.assert_allclose(out.quantity.value, [0.0, 1.0, 2.0])
    assert out.quantity.unit == D


def test_log_base_2_matches_log2():
    n = node("log")
    n.params.set("base", 2.0)
    out = n.evaluate({"x": arr([1.0, 2.0, 8.0])})
    np.testing.assert_allclose(out.quantity.value, [0.0, 1.0, 3.0])


def test_log_rejects_base_one_and_nonpositive():
    n = node("log")
    n.params.set("base", 1.0)
    with pytest.raises(EvaluationError, match="base"):
        n.evaluate({"x": arr([2.0])})
    # base=0.0 passes the Parameter's own minimum=0.0 bound but still
    # fails the node's own positivity requirement at evaluate.
    n2 = node("log")
    n2.params.set("base", 0.0)
    with pytest.raises(EvaluationError, match="base"):
        n2.evaluate({"x": arr([2.0])})
    # a fractional base < 1 is otherwise legal.
    n3 = node("log")
    n3.params.set("base", 0.5)
    out = n3.evaluate({"x": arr([0.25])})
    np.testing.assert_allclose(out.quantity.value, [2.0])


def test_exp_base_blank_is_exp():
    out = node("exp").evaluate({"x": arr([0.0, 1.0, 2.0])})
    np.testing.assert_allclose(out.quantity.value, np.exp([0.0, 1.0, 2.0]))
    assert out.quantity.unit == D


def test_exp_base_2_matches_exp2():
    n = node("exp")
    n.params.set("base", 2.0)
    out = n.evaluate({"x": arr([0.0, 1.0, 3.0])})
    np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 8.0])


def test_exp_rejects_nonpositive_base():
    # The Parameter's own minimum=0.0 bound already refuses a negative
    # base at set-time; zero passes that bound but still fails the
    # node's own positivity requirement at evaluate.
    n = node("exp")
    n.params.set("base", 0.0)
    with pytest.raises(EvaluationError, match="base"):
        n.evaluate({"x": arr([1.0])})


def test_root_degree_2_matches_sqrt():
    out = node("root").evaluate({"x": arr([4.0, 9.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [2.0, 3.0])
    assert out.quantity.unit == u.km**0.5


def test_root_degree_3_matches_cbrt_including_negatives():
    n = node("root")
    n.params.set("degree", 3)
    out = n.evaluate({"x": arr([-8.0, 27.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [-2.0, 3.0])
    assert out.quantity.unit == u.km ** (1.0 / 3.0)


def test_root_degree_4_unit_exponent():
    from fractions import Fraction

    n = node("root")
    n.params.set("degree", 4)
    out = n.evaluate({"x": arr([16.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [2.0])
    assert out.quantity.unit == u.km ** Fraction(1, 4)


def test_scale_factor_preserves_unit():
    n = node("scale")
    n.params.set("factor", 3.0)
    out = n.evaluate({"x": arr([1.0, 2.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [3.0, 6.0])
    assert out.quantity.unit == u.km


def test_offset_adds_in_input_unit():
    n = node("offset")
    n.params.set("offset", 5.0)
    out = n.evaluate({"x": arr([1.0, 2.0], u.km)})
    np.testing.assert_allclose(out.quantity.value, [6.0, 7.0])
    assert out.quantity.unit == u.km


# -- datasets ---------------------------------------------------------------


def test_dataset_default_target_is_value():
    ds = scalar_grid(unit=D)
    out = node("log").evaluate({"x": ds})
    assert isinstance(out, GridDataset)
    assert list(out.values.keys()) == ["br"]  # name preserved
    np.testing.assert_allclose(
        out.component("values").value, np.log(ds.component("values").value)
    )
    # grid untouched
    np.testing.assert_allclose(out.r.value, ds.r.value)


def test_dataset_scale_target_changes_grid():
    ds = scalar_grid()
    n = node("log")
    n.params.set("target", {"scale_r"})
    out = n.evaluate({"x": ds})
    np.testing.assert_allclose(out.r.value, np.log([1.0, 2.0, 3.0]))
    assert out.r.unit == D
    # values untouched (unit kept)
    assert out.component("values").unit == u.G
    np.testing.assert_allclose(
        out.component("values").value, ds.component("values").value
    )


def test_dataset_multi_target_independent():
    ds = scalar_grid(unit=D)
    n = node("log")
    n.params.set("target", {"values", "scale_r"})
    out = n.evaluate({"x": ds})
    np.testing.assert_allclose(out.r.value, np.log([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(
        out.component("values").value, np.log(ds.component("values").value)
    )


def test_dataset_bad_target():
    ds = scalar_grid()
    n = node("log")
    n.params.set("target", {"values_r"})
    with pytest.raises(EvaluationError, match="not components"):
        n.evaluate({"x": ds})


def test_stack_transform():
    pts = u.Quantity(np.linspace(1.0, 2.0, 5), u.R_sun)
    stack = StackDataset(
        pts, pts, pts, {"integral": u.Quantity(np.full(5, 4.0), u.m**2)}
    )
    out = node("sqrt").evaluate({"x": stack})
    assert isinstance(out, StackDataset)
    q = out.component("integral")
    assert q.unit == u.m
    np.testing.assert_allclose(q.value, 2.0)


def test_stack_transform_single_point_component():
    r = u.Quantity(np.linspace(1.0, 2.0, 5), u.R_sun)
    t = u.Quantity(np.linspace(0.1, 0.5, 5), u.rad)
    p = u.Quantity(np.linspace(0.2, 0.6, 5), u.rad)
    stack = StackDataset(r, t, p, {"integral": u.Quantity(np.full(5, 4.0), u.m**2)})
    n = node("sqrt")
    n.params.set("target", {"points_r"})
    out = n.evaluate({"x": stack})
    assert isinstance(out, StackDataset)
    np.testing.assert_allclose(out.r.value, np.sqrt(r.value))
    assert out.r.unit == u.R_sun**0.5
    np.testing.assert_allclose(out.t.value, t.value)
    np.testing.assert_allclose(out.p.value, p.value)
    q = out.component("integral")
    np.testing.assert_allclose(q.value, 4.0)
    assert q.unit == u.m**2


def test_stack_transform_overlapping_points_targets_apply_in_component_order():
    """Documented aliasing (SCHEMA § Components, decision 4a): a target
    of {'points', 'points_r'} applies in ``ds.components()`` order, so
    ``points_r`` (applied second) overwrites the r slice the bundle
    target ('points', applied first) already wrote."""
    r = u.Quantity(np.linspace(1.0, 2.0, 5), u.R_sun)
    t = u.Quantity(np.linspace(0.1, 0.5, 5), u.R_sun)
    p = u.Quantity(np.linspace(0.2, 0.6, 5), u.R_sun)
    stack = StackDataset(r, t, p)
    n = node("sqrt")
    n.params.set("target", {"points", "points_r"})
    # The order pin itself: _targets sorts by ds.components() order, so
    # the bundle applies first and points_r second (an order flip in
    # components() flips this tuple).
    assert n._targets(stack) == ("points", "points_r")
    out = n.evaluate({"x": stack})
    # 'points_r' is applied after 'points' and is computed from the
    # *original* r (not the already-transformed bundle), so it matches
    # the single-target result exactly -- not sqrt applied twice.
    np.testing.assert_allclose(out.r.value, np.sqrt(r.value))
    np.testing.assert_allclose(out.t.value, np.sqrt(t.value))
    np.testing.assert_allclose(out.p.value, np.sqrt(p.value))


def test_time_target_monotone_op_works():
    # 'time' is a valid unary target -- a
    # monotone- and unit-preserving op (absolute, on an already-positive
    # time scale) round trips cleanly through replace_component's
    # re-validation.
    pts = u.Quantity(np.linspace(1.0, 2.0, 3), u.R_sun)
    stack = StackDataset(pts, pts, pts, time=u.Quantity([1.0, 2.0, 3.0], u.day))
    n = node("absolute")
    n.refresh_domains({"x": stack})
    n.params.set("target", {"time"})
    out = n.evaluate({"x": stack})
    assert isinstance(out, StackDataset)
    np.testing.assert_allclose(out.time.value, [1.0, 2.0, 3.0])
    assert out.time.unit == u.day


def test_time_target_negate_raises_a_clean_error():
    # Reversing the time scale violates its strictly-increasing
    # invariant -- replace_component's re-validation must surface
    # a clean EvaluationError, not an unguarded crash.
    pts = u.Quantity(np.linspace(1.0, 2.0, 3), u.R_sun)
    stack = StackDataset(pts, pts, pts, time=u.Quantity([1.0, 2.0, 3.0], u.day))
    n = node("negative")
    n.refresh_domains({"x": stack})
    n.params.set("target", {"time"})
    with pytest.raises(EvaluationError, match="increasing"):
        n.evaluate({"x": stack})


def test_default_component_is_values_only_even_with_a_time_scale():
    # 'time' lives in components() (Extract/target reach it
    # explicitly), but the *default* single-component pick stays
    # values-only -- default_component reads ds.values directly, which
    # never contains "time" (a scale, not a value array).
    pts = u.Quantity(np.linspace(1.0, 2.0, 3), u.R_sun)
    stack = StackDataset(
        pts,
        pts,
        pts,
        {"speed": u.Quantity([1.0, 2.0, 3.0], u.km / u.s)},
        time=u.Quantity([0.0, 1.0, 2.0], u.day),
    )
    assert default_component(node("sqrt"), stack) == "speed"


def test_refresh_domains_narrows_target():
    ds = scalar_grid()
    n = node("log")
    n.refresh_domains({"x": ds})
    assert n.params["target"].choices == list(ds.components())


def test_refresh_domains_keeps_a_points_r_selection_against_a_stack():
    """Regression: before points_r/t/p were added to StackDataset.
    components(), refresh_component_param pruned choices to
    ds.components() and dropped a points_r selection on the very next
    interface refresh (the choices list no longer contained it). It
    must now survive against a real stack."""
    pts = u.Quantity(np.linspace(1.0, 2.0, 5), u.R_sun)
    stack = StackDataset(
        pts, pts, pts, {"integral": u.Quantity(np.full(5, 4.0), u.m**2)}
    )
    n = node("log")
    n.params.set("target", {"points_r"})
    n.refresh_domains({"x": stack})
    assert "points_r" in n.params["target"].choices
    assert n.params["target"].value == {"points_r"}


def test_component_multichoice_accepts_points_r_before_any_upstream():
    """Session-restore hazard closed: COMPONENT_CHOICES (the static
    vocabulary a MULTICHOICE target param is seeded with, before any
    upstream payload/refresh) now lists points_r/t/p, so the session
    restore path's params.set (models/session admit-path covers CHOICE
    only -- MULTICHOICE relies on the static vocabulary already
    containing the value) accepts it directly."""
    n = node("log")
    n.params.set("target", {"points_r"})
    assert n.params["target"].value == {"points_r"}


# -- per-function registration -----------------------------------------------


@pytest.mark.parametrize("function", UNARY_FUNCTIONS)
def test_every_unary_function_has_a_registered_type(function):
    """Every UNARY_FUNCTIONS entry registers under the naming rule as a
    zero-arg-constructible UnaryFunctionNode subclass, pinned to that
    function -- the loop test required by the split."""
    type_name = type_name_for(function)
    spec = NODE_REGISTRY.get(type_name)
    assert issubclass(spec.cls, UnaryFunctionNode)
    assert spec.cls.type_name == type_name
    # A factory-generated class must report its real origin module, not
    # 'abc' (type()'s default without an explicit __module__).
    assert spec.cls.__module__ == UnaryFunctionNode.__module__
    instance = spec.cls()
    assert instance.function == function


def test_fresh_node_has_no_function_selected_error_path():
    """A freshly constructed per-function node has its function pinned
    from birth -- it evaluates (or fails only on inputs), never with
    the old "no function selected" error."""
    n = node("log")
    out = n.evaluate({"x": arr([1.0, np.e])})
    assert isinstance(out, Array)
    with pytest.raises(EvaluationError, match="not connected"):
        node("log").evaluate({})
