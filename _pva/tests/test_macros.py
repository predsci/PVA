"""Tests for base/macros.py + the ``Graph`` macros API (SCHEMA, "Macros")."""

from __future__ import annotations

import pytest

from _pva.base import Graph, ValidationError
from _pva.base.macros import (
    Macro,
    action_text,
    apply_macro,
    describe_macro,
    target_label,
    validate_macro,
)
from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.params import ParamKind, Parameter, ParameterSet


class Widget(FunctionNode):
    """A fixture node covering every macro-relevant ``ParamKind``, plus
    a disabled (port-shadowed) row and a passthrough entry -- notes
    never touch ports, but macros' ``validate_macro`` cares about
    ``enabled``/declared-vs-passthrough, so this fixture is richer than
    ``test_notes.py``'s bare ``Src``."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        params = ParameterSet(
            [
                Parameter("n", ParamKind.INT, 5, minimum=0, maximum=10, step=2),
                Parameter("x", ParamKind.FLOAT, 1.0, minimum=0.0, maximum=2.0, step=0.5),
                Parameter("blank", ParamKind.FLOAT, minimum=0.0, maximum=10.0),
                Parameter("flag", ParamKind.BOOL, True),
                Parameter("choice", ParamKind.CHOICE, "b", choices=["a", "b", "c"]),
                Parameter(
                    "num",
                    ParamKind.NUMCHOICE,
                    1.0,
                    choices=["auto", "manual"],
                    minimum=0.0,
                    maximum=5.0,
                ),
                Parameter("go", ParamKind.BUTTON),
                Parameter("window", ParamKind.RANGE, (2.0, 8.0), minimum=0.0, maximum=10.0),
                Parameter("iwindow", ParamKind.INTRANGE, (2, 8), minimum=0, maximum=10),
                Parameter(
                    "vec",
                    ParamKind.VECTOR,
                    (1.0, 2.0, 3.0),
                    length=3,
                    minimum=0.0,
                    maximum=5.0,
                    component_labels=("x", "y", "z"),
                ),
                Parameter(
                    "ivec",
                    ParamKind.INTVECTOR,
                    (1, 2, 3),
                    length=3,
                    minimum=0,
                    maximum=10,
                    component_labels=("i", "j", "k"),
                ),
                Parameter("label", ParamKind.STR, "hi"),
                Parameter("shadowed", ParamKind.INT, 3, enabled=False),
                Parameter(
                    "when",
                    ParamKind.DATETIME,
                    "2024-01-01T00:00:00",
                    minimum="2024-01-01T00:00:00",
                    maximum="2024-01-02T00:00:00",
                ),
            ]
        )
        params.add_passthrough(Parameter("adv", ParamKind.INT, 1))
        return params

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


class VectorNoLabels(FunctionNode):
    """A VECTOR-only fixture node whose component carries no
    ``component_labels`` -- :func:`target_label`'s plain-index
    fallback branch."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [
                Parameter(
                    "vec", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3,
                    minimum=0.0, maximum=5.0,
                ),
            ]
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


def _macro(node_id: int, param: str, action, keys: str = "K", **kwargs) -> Macro:
    return Macro(0, node_id, param, action, keys, **kwargs)


# ---------------------------------------------------------------------------
# actions_for_kind
# ---------------------------------------------------------------------------


class TestActionsForKind:
    def test_int_and_float(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.INT) == ("increment", "decrement")
        assert actions_for_kind(ParamKind.FLOAT) == ("increment", "decrement")

    def test_numchoice(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.NUMCHOICE) == (
            "increment",
            "decrement",
            "next",
            "previous",
        )

    def test_bool(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.BOOL) == ("toggle", "on", "off")

    def test_choice(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.CHOICE) == ("next", "previous")

    def test_button(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.BUTTON) == ("trigger",)

    def test_range_and_intrange(self):
        from _pva.base.macros import actions_for_kind

        expected = ("shift_up", "shift_down", "widen", "narrow")
        assert actions_for_kind(ParamKind.RANGE) == expected
        assert actions_for_kind(ParamKind.INTRANGE) == expected

    def test_vector(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.VECTOR) == ("increment", "decrement")

    def test_kinds_with_no_actions_are_empty(self):
        from _pva.base.macros import actions_for_kind

        for kind in (
            ParamKind.STR,
            ParamKind.PATH,
            ParamKind.COLOR,
            ParamKind.MULTICHOICE,
        ):
            assert actions_for_kind(kind) == ()

    def test_datetime(self):
        from _pva.base.macros import actions_for_kind

        assert actions_for_kind(ParamKind.DATETIME) == ("increment", "decrement")


# ---------------------------------------------------------------------------
# apply_macro
# ---------------------------------------------------------------------------


class TestApplyMacroNumeric:
    def test_int_increment_and_decrement(self):
        node = Widget()
        param = node.params["n"]
        assert apply_macro(param, _macro(node.id, "n", "increment", amount=2)) == 7
        assert apply_macro(param, _macro(node.id, "n", "decrement", amount=2)) == 3

    def test_int_clamps_at_maximum_and_minimum(self):
        node = Widget()
        param = node.params["n"]
        assert apply_macro(param, _macro(node.id, "n", "increment", amount=100)) == 10
        assert apply_macro(param, _macro(node.id, "n", "decrement", amount=100)) == 0

    def test_float_increment_and_clamp(self):
        node = Widget()
        param = node.params["x"]
        assert apply_macro(
            param, _macro(node.id, "x", "increment", amount=0.5)
        ) == pytest.approx(1.5)
        assert apply_macro(param, _macro(node.id, "x", "increment", amount=100.0)) == 2.0

    def test_blank_starts_from_derived(self):
        node = Widget()
        param = node.params["blank"]
        param.set_derived(5.0)
        assert apply_macro(param, _macro(node.id, "blank", "increment", amount=1.0)) == 6.0

    def test_blank_without_derived_errors(self):
        node = Widget()
        param = node.params["blank"]
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "blank", "increment", amount=1.0))


class TestApplyMacroNumchoice:
    def test_numeric_increment_decrement(self):
        node = Widget()
        param = node.params["num"]
        assert apply_macro(
            param, _macro(node.id, "num", "increment", amount=1.0)
        ) == pytest.approx(2.0)

    def test_str_current_on_increment_errors(self):
        node = Widget()
        param = node.params["num"]
        param.set("auto")
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "num", "increment", amount=1.0))

    def test_next_previous_cycle_and_wrap(self):
        node = Widget()
        param = node.params["num"]
        param.set("auto")
        assert apply_macro(param, _macro(node.id, "num", "next")) == "manual"
        param.set("manual")
        assert apply_macro(param, _macro(node.id, "num", "next")) == "auto"
        param.set("auto")
        assert apply_macro(param, _macro(node.id, "num", "previous")) == "manual"

    def test_next_previous_when_current_not_in_choices(self):
        node = Widget()
        param = node.params["num"]  # currently the numeric 1.0
        assert apply_macro(param, _macro(node.id, "num", "next")) == "auto"
        assert apply_macro(param, _macro(node.id, "num", "previous")) == "manual"


class TestApplyMacroChoice:
    def test_next_previous_wrap(self):
        node = Widget()
        param = node.params["choice"]  # a, b, c -- value "b"
        assert apply_macro(param, _macro(node.id, "choice", "next")) == "c"
        param.set("c")
        assert apply_macro(param, _macro(node.id, "choice", "next")) == "a"
        param.set("a")
        assert apply_macro(param, _macro(node.id, "choice", "previous")) == "c"

    def test_not_in_choices_resolves_to_first_or_last(self):
        node = Widget()
        param = node.params["choice"]
        param.narrow_choices(["x", "y"])  # "b" no longer a member
        assert apply_macro(param, _macro(node.id, "choice", "next")) == "x"
        assert apply_macro(param, _macro(node.id, "choice", "previous")) == "y"

    def test_empty_choices_errors(self):
        node = Widget()
        param = node.params["choice"]
        param.narrow_choices([])
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "choice", "next"))


class TestApplyMacroBool:
    def test_toggle_from_effective(self):
        node = Widget()
        param = node.params["flag"]
        assert apply_macro(param, _macro(node.id, "flag", "toggle")) is False

    def test_toggle_from_derived_when_blank(self):
        node = Widget()
        param = node.params["flag"]
        param.set(None)
        param.set_derived(True)
        assert apply_macro(param, _macro(node.id, "flag", "toggle")) is False

    def test_on_off(self):
        node = Widget()
        param = node.params["flag"]
        assert apply_macro(param, _macro(node.id, "flag", "on")) is True
        assert apply_macro(param, _macro(node.id, "flag", "off")) is False


class TestApplyMacroRange:
    def test_shift_keeps_width_and_clamps(self):
        node = Widget()
        param = node.params["window"]  # (2, 8), bounds 0..10
        assert apply_macro(param, _macro(node.id, "window", "shift_up", amount=1.0)) == (
            3.0,
            9.0,
        )
        assert apply_macro(
            param, _macro(node.id, "window", "shift_up", amount=5.0)
        ) == (4.0, 10.0)
        assert apply_macro(
            param, _macro(node.id, "window", "shift_down", amount=5.0)
        ) == (0.0, 6.0)

    def test_widen_and_narrow(self):
        node = Widget()
        param = node.params["window"]
        assert apply_macro(param, _macro(node.id, "window", "widen", amount=1.0)) == (
            1.0,
            9.0,
        )
        assert apply_macro(param, _macro(node.id, "window", "narrow", amount=1.0)) == (
            3.0,
            7.0,
        )

    def test_narrow_crossing_errors(self):
        node = Widget()
        param = node.params["window"]
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "window", "narrow", amount=10.0))

    def test_widen_clamps_at_both_bounds_without_erroring(self):
        node = Widget()
        param = node.params["window"]  # bounds 0..10
        param.set((0.0, 10.0))  # already sitting on both bounds
        result = apply_macro(param, _macro(node.id, "window", "widen", amount=5.0))
        assert result == (0.0, 10.0)

    def test_widen_with_one_open_bound_clamps_only_the_bounded_side(self):
        param = Parameter("w", ParamKind.RANGE, (2.0, 8.0), minimum=0.0)  # no maximum
        macro = _macro(0, "w", "widen", amount=100.0)
        lo, hi = apply_macro(param, macro)
        assert lo == 0.0  # clamped to the declared minimum
        assert hi == 108.0  # unclamped: no maximum declared

    def test_widen_clamped_intrange_stays_integral(self):
        node = Widget()
        param = node.params["iwindow"]  # (2, 8), bounds 0..10
        lo, hi = apply_macro(param, _macro(node.id, "iwindow", "widen", amount=100))
        assert (lo, hi) == (0, 10)
        assert isinstance(lo, int) and isinstance(hi, int)

    def test_lock_refuses_widen_narrow_but_shift_works(self):
        node = Widget()
        param = node.params["window"]
        param.set_lock(True)
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "window", "widen", amount=1.0))
        assert apply_macro(param, _macro(node.id, "window", "shift_up", amount=1.0)) == (
            3.0,
            9.0,
        )

    def test_symmetric_refuses_shift(self):
        node = Widget()
        param = node.params["window"]
        param.set_symmetric(True)
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "window", "shift_up", amount=1.0))

    def test_symmetric_widen_narrow_act_on_lo_only(self):
        node = Widget()
        param = node.params["window"]
        param.set_symmetric(True)
        new_lo, _new_hi = apply_macro(
            param, _macro(node.id, "window", "widen", amount=1.0)
        )
        assert new_lo == 1.0
        new_lo, _new_hi = apply_macro(
            param, _macro(node.id, "window", "narrow", amount=1.0)
        )
        assert new_lo == 3.0

    def test_intrange_result_is_integral(self):
        node = Widget()
        param = node.params["iwindow"]  # (2, 8)
        lo, hi = apply_macro(param, _macro(node.id, "iwindow", "widen", amount=1))
        assert (lo, hi) == (1, 9)
        assert isinstance(lo, int) and isinstance(hi, int)


class TestApplyMacroDatetime:
    def test_increment_and_decrement_by_seconds(self):
        node = Widget()
        param = node.params["when"]  # 2024-01-01T00:00:00
        assert apply_macro(
            param, _macro(node.id, "when", "increment", amount=3600.0)
        ) == "2024-01-01T01:00:00"
        # Pure (apply_macro never writes back): decrementing the
        # still-unchanged value from the minimum clamps right back to it.
        assert apply_macro(
            param, _macro(node.id, "when", "decrement", amount=3600.0)
        ) == "2024-01-01T00:00:00"

    def test_clamps_to_bounds(self):
        node = Widget()
        param = node.params["when"]  # bounds 2024-01-01..2024-01-02
        result = apply_macro(
            param, _macro(node.id, "when", "increment", amount=3600.0 * 48)
        )
        assert result == "2024-01-02T00:00:00"

    def test_blank_without_value_errors(self):
        node = Widget()
        param = node.params["when"]
        param.set("", notify=False)
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "when", "increment", amount=3600.0))

    def test_default_amount_is_one_hour_in_seconds(self):
        from _pva.base.macros import default_amount

        node = Widget()
        assert default_amount(node.params["when"]) == 3600.0


class TestApplyMacroVector:
    def test_increment_decrement_one_component_clamped(self):
        node = Widget()
        param = node.params["vec"]  # (1, 2, 3), bounds 0..5
        assert apply_macro(
            param, _macro(node.id, "vec", "increment", amount=10.0, component=1)
        ) == (1.0, 5.0, 3.0)
        assert apply_macro(
            param, _macro(node.id, "vec", "decrement", amount=10.0, component=0)
        ) == (0.0, 2.0, 3.0)


class TestApplyMacroIntvector:
    def test_increment_keeps_ints_and_clamps(self):
        node = Widget()
        param = node.params["ivec"]  # (1, 2, 3), bounds 0..10
        out = apply_macro(
            param, _macro(node.id, "ivec", "increment", amount=2, component=1)
        )
        assert out == (1, 4, 3)
        assert all(type(v) is int for v in out)
        assert apply_macro(
            param, _macro(node.id, "ivec", "increment", amount=50, component=2)
        ) == (1, 2, 10)
        assert apply_macro(
            param, _macro(node.id, "ivec", "decrement", amount=50, component=0)
        ) == (0, 2, 3)

    def test_non_integer_amount_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(
                node, param="ivec", action="increment", amount=0.5, component=0
            )
        validate_macro(
            node, param="ivec", action="increment", amount=2.0, component=0
        )


class TestApplyMacroButton:
    def test_raises(self):
        node = Widget()
        param = node.params["go"]
        with pytest.raises(ValidationError):
            apply_macro(param, _macro(node.id, "go", "trigger"))


# ---------------------------------------------------------------------------
# validate_macro
# ---------------------------------------------------------------------------


class TestValidateMacro:
    def test_unknown_param_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(node, param="nope", action="toggle", amount=None, component=None)

    def test_passthrough_param_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(
                node, param="adv", action="increment", amount=1.0, component=None
            )

    def test_bad_action_for_kind_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(
                node, param="flag", action="increment", amount=1.0, component=None
            )

    def test_missing_amount_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(node, param="x", action="increment", amount=None, component=None)

    def test_amount_given_when_not_needed_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(node, param="flag", action="toggle", amount=1.0, component=None)

    def test_non_integral_amount_on_int_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(node, param="n", action="increment", amount=0.5, component=None)

    def test_integral_amount_on_int_ok(self):
        node = Widget()
        validate_macro(node, param="n", action="increment", amount=2.0, component=None)

    def test_component_missing_for_vector_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(
                node, param="vec", action="increment", amount=1.0, component=None
            )

    def test_component_out_of_range_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(node, param="vec", action="increment", amount=1.0, component=5)

    def test_component_given_when_not_needed_refused(self):
        node = Widget()
        with pytest.raises(ValidationError):
            validate_macro(node, param="x", action="increment", amount=1.0, component=0)

    def test_ok_case_does_not_raise(self):
        node = Widget()
        validate_macro(node, param="vec", action="increment", amount=1.0, component=0)


# ---------------------------------------------------------------------------
# target_label / action_text (describe_macro split into
# these two composable pieces for the Macro editor's cards)
# ---------------------------------------------------------------------------


class TestTargetLabel:
    def test_plain(self):
        node = Widget()
        macro = _macro(node.id, "x", "increment", amount=0.1)
        assert target_label(macro, node) == "X"

    def test_component_with_labels(self):
        node = Widget()
        macro = _macro(node.id, "vec", "decrement", amount=0.5, component=1)
        assert target_label(macro, node) == "Vec[y]"

    def test_component_without_labels(self):
        node = VectorNoLabels()
        macro = _macro(node.id, "vec", "decrement", amount=0.5, component=1)
        assert target_label(macro, node) == "Vec[1]"

    def test_param_missing_falls_back_to_raw_name(self):
        node = Widget()
        macro = _macro(node.id, "gone", "toggle")
        assert target_label(macro, node) == "gone"


class TestActionText:
    def test_amount_verb(self):
        macro = _macro(0, "x", "increment", amount=0.1)
        assert action_text(macro) == "increment by 0.1"

    def test_plain_verb(self):
        macro = _macro(0, "flag", "toggle")
        assert action_text(macro) == "toggle"


# ---------------------------------------------------------------------------
# describe_macro
# ---------------------------------------------------------------------------


class TestDescribeMacro:
    def test_amount_action(self):
        node = Widget()
        node.title = "Plot 3"
        macro = _macro(node.id, "x", "increment", keys="Shift+Up", amount=0.1)
        assert describe_macro(macro, node) == "Shift+Up → Plot 3 · X: increment by 0.1"

    def test_toggle_action(self):
        node = Widget()
        node.title = "Plot 3"
        macro = _macro(node.id, "flag", "toggle", keys="T")
        assert describe_macro(macro, node) == "T → Plot 3 · Flag: toggle"

    def test_vector_component_label(self):
        node = Widget()
        node.title = "Shape"
        macro = _macro(
            node.id, "vec", "decrement", keys="Shift+Down", amount=0.5, component=1
        )
        assert describe_macro(macro, node) == "Shift+Down → Shape · Vec[y]: decrement by 0.5"


# ---------------------------------------------------------------------------
# Graph macros API
# ---------------------------------------------------------------------------


class TestGraphMacros:
    def test_add_update_remove(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        macro = graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        assert macro.id == 0
        assert graph.macro(macro.id) is macro
        updated = graph.update_macro(macro.id, keys="Shift+Down", action="decrement")
        assert updated.action == "decrement"
        assert updated.keys == "Shift+Down"
        removed = graph.remove_macro(macro.id)
        assert removed.id == macro.id
        with pytest.raises(ValidationError):
            graph.macro(macro.id)

    def test_update_validates_the_merged_record(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        macro = graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        with pytest.raises(ValidationError):
            graph.update_macro(macro.id, action="toggle")  # not legal for FLOAT

    def test_update_keys_uniqueness_excludes_self(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        macro = graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        graph.update_macro(macro.id, keys="Shift+Up")  # same keys as itself: fine

    def test_macros_for_node_and_macro_for_keys(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        m1 = graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        m2 = graph.add_macro(node.id, "x", "decrement", "Shift+Down", amount=0.1)
        assert {m.id for m in graph.macros_for_node(node.id)} == {m1.id, m2.id}
        assert graph.macro_for_keys("Shift+Up") is m1
        assert graph.macro_for_keys("Nope") is None

    def test_duplicate_keys_refused(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        with pytest.raises(ValidationError):
            graph.add_macro(node.id, "x", "decrement", "Shift+Up", amount=0.1)

    def test_unknown_node_refused(self):
        graph = Graph()
        with pytest.raises(ValidationError):
            graph.add_macro(999_999, "x", "increment", "Shift+Up", amount=0.1)

    def test_cascade_on_remove_node(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        macro = graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        graph.remove_node(node.id)
        assert macro.id not in {m.id for m in graph.macros()}
        with pytest.raises(ValidationError):
            graph.macro(macro.id)

    def test_macro_id_restore_advances_counter(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1, macro_id=5)
        macro = graph.add_macro(node.id, "x", "decrement", "Shift+Down", amount=0.1)
        assert macro.id == 6
        with pytest.raises(ValidationError):
            graph.add_macro(node.id, "flag", "toggle", "T", macro_id=5)

    def test_copy_does_not_clone_macros(self):
        """Copy/Deep Copy/Group Copy never call a macro-clone helper
        (there is none) -- a hand-cloned node (mirroring
        ``GraphEditingController._clone_shallow_node``) proves the
        invariant: the clone starts with zero macros of its own."""
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        clone = Widget()
        clone.params.copy_values_from(node.params)
        graph.add_node(clone)
        assert graph.macros_for_node(clone.id) == ()
        assert len(graph.macros()) == 1


class TestSeveralMacrosPerParameter:
    """Uniqueness is per ``keys`` only, never
    per ``(node, param)`` -- several macros may target the same
    parameter."""

    def test_two_macros_on_the_same_parameter(self):
        graph = Graph()
        node = Widget()
        graph.add_node(node)
        inc = graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.1)
        dec = graph.add_macro(node.id, "x", "decrement", "Shift+Down", amount=0.1)
        assert inc.param == dec.param == "x"
        assert inc.id != dec.id
        assert {m.id for m in graph.macros_for_node(node.id)} == {inc.id, dec.id}
