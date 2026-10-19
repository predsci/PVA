"""Tests for base/animation.py + the Graph/GraphModel animations API
(SCHEMA, "Animations")."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from _pva.base import Graph, SessionError, ValidationError
from _pva.base.animation import (
    Assignment,
    DEFAULT_BITRATE,
    Driver,
    animation_entry,
    animation_from_entry,
    apply_assignments,
    checked_animation_entry,
    ffmpeg_command,
    find_ffmpeg,
    frame_assignments,
    frame_count,
    driver_values,
)
from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.base.params import ParamKind, Parameter, ParameterSet
from _pva.base.registries import register_node
from _pva.base.session import load_session, save_session
from _pva.models.graph import GraphModel

# ---------------------------------------------------------------------------
# Fixture node
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.test-tube",
    menu_path=("Test",),
    name="Animation_Widget_24",
)
class Widget(FunctionNode):
    """A fixture node covering every animation-relevant ``ParamKind``,
    plus a port-shadowed row and a passthrough entry -- animations
    never drive either."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        params = ParameterSet(
            [
                Parameter("n", ParamKind.INT, 5, minimum=0, maximum=10),
                Parameter("x", ParamKind.FLOAT, 1.0, minimum=0.0, maximum=10.0),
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
                Parameter(
                    "window",
                    ParamKind.INTRANGE,
                    (0, 10),
                    minimum=0,
                    maximum=10,
                ),
                Parameter(
                    "wrange",
                    ParamKind.RANGE,
                    (0.0, 10.0),
                    minimum=0.0,
                    maximum=10.0,
                ),
            ]
        )
        params.add_passthrough(Parameter("adv", ParamKind.INT, 1))
        return params

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


def _driver(node: Widget, param: str, **kwargs) -> Driver:
    kwargs.setdefault("component", None)
    kwargs.setdefault("mode", "range")
    kwargs.setdefault("start", None)
    kwargs.setdefault("stop", None)
    kwargs.setdefault("steps", None)
    kwargs.setdefault("delta", None)
    kwargs.setdefault("values", ())
    return Driver(node_id=node.id, param=param, **kwargs)


def _graph_with_widget() -> tuple[Graph, Widget]:
    graph = Graph()
    node = Widget()
    graph.add_node(node)
    return graph, node


# ---------------------------------------------------------------------------
# driver_values
# ---------------------------------------------------------------------------


class TestDriverValuesRange:
    def test_int_stride_inclusive_stop(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="range", start=0, stop=10, steps=2)
        values = driver_values(driver, node.params["n"])
        assert values == (0, 2, 4, 6, 8, 10)

    def test_int_stride_not_landing_on_stop_excludes_it(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="range", start=0, stop=10, steps=3)
        values = driver_values(driver, node.params["n"])
        assert values == (0, 3, 6, 9)

    def test_intvector_component_integer_stride(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "ivec", component=1, mode="range", start=0, stop=10, steps=3
        )
        values = driver_values(driver, node.params["ivec"])
        assert values == (0, 3, 6, 9)
        assert all(type(v) is int for v in values)

    def test_intvector_range_requires_component_and_stride(self):
        graph, node = _graph_with_widget()
        no_component = _driver(node, "ivec", mode="range", start=0, stop=10, steps=2)
        with pytest.raises(ValidationError):
            driver_values(no_component, node.params["ivec"])
        bad_stride = _driver(
            node, "ivec", component=0, mode="range", start=0, stop=10, steps=0
        )
        with pytest.raises(ValidationError):
            driver_values(bad_stride, node.params["ivec"])

    def test_float_steps_inclusive_endpoints(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        values = driver_values(driver, node.params["x"])
        assert values[0] == pytest.approx(0.0)
        assert values[-1] == pytest.approx(10.0)
        assert len(values) == 5

    def test_datetime_steps_iso_first_last_exact(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node,
            "when",
            mode="range",
            start="2024-01-01T00:00:00",
            stop="2024-01-01T10:00:00",
            steps=3,
        )
        values = driver_values(driver, node.params["when"])
        assert values[0] == "2024-01-01T00:00:00"
        assert values[-1] == "2024-01-01T10:00:00"
        assert values[1] == "2024-01-01T05:00:00"

    def test_vector_component_values_only(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "vec", component=1, mode="range", start=0.0, stop=4.0, steps=5
        )
        values = driver_values(driver, node.params["vec"])
        assert values == (0.0, 1.0, 2.0, 3.0, 4.0)

    def test_vector_range_without_component_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "vec", mode="range", start=0.0, stop=4.0, steps=5)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["vec"])

    def test_choice_range_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "choice", mode="range", start="a", stop="c", steps=2)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["choice"])

    def test_bound_violation_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=20.0, steps=5)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["x"])

    def test_int_stride_below_one_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="range", start=0, stop=10, steps=0)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["n"])

    def test_float_steps_below_two_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=1)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["x"])


class TestDriverValuesList:
    def test_list_mode_float(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="list", values=(1.0, 5.0, 9.0))
        assert driver_values(driver, node.params["x"]) == (1.0, 5.0, 9.0)

    def test_list_mode_choice(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "choice", mode="list", values=("a", "c"))
        assert driver_values(driver, node.params["choice"]) == ("a", "c")

    def test_list_mode_bool(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "flag", mode="list", values=(True, False))
        assert driver_values(driver, node.params["flag"]) == (True, False)

    def test_list_mode_vector_component(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "vec", component=2, mode="list", values=(0.5, 1.5))
        assert driver_values(driver, node.params["vec"]) == (0.5, 1.5)

    def test_list_mode_intvector_component(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "ivec", component=2, mode="list", values=(4, 5))
        values = driver_values(driver, node.params["ivec"])
        assert values == (4, 5)
        assert all(type(v) is int for v in values)

    def test_list_mode_intvector_rejects_float_component(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "ivec", component=0, mode="list", values=(1, 2.5))
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["ivec"])

    def test_list_mode_empty_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="list", values=())
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["x"])

    def test_list_mode_bound_violation_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="list", values=(1.0, 50.0))
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["x"])


# ---------------------------------------------------------------------------
# Delta drivers (start + delta + count)
# ---------------------------------------------------------------------------


class TestDriverValuesDelta:
    def test_int_positive_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=2, delta=2, steps=3)
        assert driver_values(driver, node.params["n"]) == (2, 4, 6)

    def test_int_negative_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=8, delta=-2, steps=3)
        assert driver_values(driver, node.params["n"]) == (8, 6, 4)

    def test_intvector_component_delta_is_integer(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "ivec", component=0, mode="delta", start=2, delta=3, steps=3
        )
        assert driver_values(driver, node.params["ivec"]) == (2, 5, 8)

    def test_intvector_float_delta_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "ivec", component=0, mode="delta", start=2, delta=0.5, steps=3
        )
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["ivec"])

    def test_float_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="delta", start=1.0, delta=2.5, steps=3)
        values = driver_values(driver, node.params["x"])
        assert values == pytest.approx((1.0, 3.5, 6.0))

    def test_vector_component_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "vec", component=1, mode="delta", start=0.5, delta=1.0, steps=3
        )
        values = driver_values(driver, node.params["vec"])
        assert values == pytest.approx((0.5, 1.5, 2.5))

    def test_datetime_delta_hourly(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node,
            "when",
            mode="delta",
            start="2024-01-01T00:00:00",
            delta=3600,
            steps=3,
        )
        values = driver_values(driver, node.params["when"])
        assert values == (
            "2024-01-01T00:00:00",
            "2024-01-01T01:00:00",
            "2024-01-01T02:00:00",
        )

    def test_intrange_delta_slides_fixed_width(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="delta", start=(0, 2), delta=(1, 1), steps=3
        )
        values = driver_values(driver, node.params["window"])
        assert values == ((0, 2), (1, 3), (2, 4))

    def test_intrange_delta_grows_hi_only(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="delta", start=(0, 2), delta=(0, 1), steps=3
        )
        values = driver_values(driver, node.params["window"])
        assert values == ((0, 2), (0, 3), (0, 4))

    def test_range_pair_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node,
            "wrange",
            mode="delta",
            start=(1.0, 2.0),
            delta=(1.0, 1.5),
            steps=3,
        )
        values = driver_values(driver, node.params["wrange"])
        assert values == ((1.0, 2.0), (2.0, 3.5), (3.0, 5.0))

    def test_choice_delta_backward_to_first_entry(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "choice", mode="delta", start="b", delta=-1, steps=2)
        values = driver_values(driver, node.params["choice"])
        assert values == ("b", "a")


class TestDeltaDriverRefusals:
    def test_zero_scalar_delta_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=2, delta=0, steps=3)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["n"])

    def test_zero_pair_delta_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="delta", start=(0, 2), delta=(0, 0), steps=3
        )
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["window"])

    def test_count_below_one_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=2, delta=1, steps=0)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["n"])

    def test_choice_start_not_in_choices_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "choice", mode="delta", start="z", delta=1, steps=2)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["choice"])

    def test_choice_delta_runs_past_the_list_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "choice", mode="delta", start="b", delta=1, steps=3)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["choice"])

    def test_int_delta_out_of_bounds_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=8, delta=2, steps=3)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["n"])

    def test_delta_mode_on_bool_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "flag", mode="delta", start=True, delta=1, steps=2)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["flag"])

    def test_delta_mode_on_numchoice_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "num", mode="delta", start=1.0, delta=0.5, steps=2)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["num"])

    def test_missing_delta_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=2, delta=None, steps=3)
        with pytest.raises(ValidationError):
            driver_values(driver, node.params["n"])

    def test_locked_window_delta_requires_equal_dlo_dhi(self):
        graph, node = _graph_with_widget()
        node.params["window"].set_lock(True)
        driver = _driver(
            node, "window", mode="delta", start=(0, 2), delta=(1, 2), steps=2
        )
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])


# ---------------------------------------------------------------------------
# Window (INTRANGE / RANGE) drivers -- start/stop pairs
# ---------------------------------------------------------------------------


class TestWindowDriverValues:
    def test_intrange_window_driver_fixed_width_stride(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 0), stop=(4, 4), steps=2
        )
        assert driver_values(driver, node.params["window"]) == (
            (0, 0),
            (2, 2),
            (4, 4),
        )
        anim = graph.add_animation("a", None, [driver])
        assert frame_count(anim) == 3

    def test_intrange_window_driver_growing_hi(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 0), stop=(0, 4), steps=1
        )
        assert driver_values(driver, node.params["window"]) == (
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
        )
        anim = graph.add_animation("a", None, [driver])
        assert frame_count(anim) == 5

    def test_intrange_window_driver_mixed_widths_rounds_hi(self):
        # start width 2, stop width 1: hi is interpolated by lo's own
        # fraction of travel from lo0 to lo1 (a fractional midpoint
        # rounded to the nearest int) while lo strides from 0 to 4 --
        # every produced pair stays valid (lo <= hi throughout).
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 2), stop=(4, 5), steps=2
        )
        values = driver_values(driver, node.params["window"])
        assert values == ((0, 2), (2, 4), (4, 5))
        for lo, hi in values:
            assert lo <= hi

    def test_intrange_window_driver_hi_rounding_tie_is_banker_s(self):
        # A tie -- exactly halfway between two ints -- rounds to the
        # nearest *even* one (Python's own round()), not always up:
        # start (0, 2), stop (2, 3), stride 1 puts lo=1 at fraction 1/2
        # of the way from lo0=0 to lo1=2, so hi = 2 + round(1 * 0.5) =
        # 2 + round(0.5) = 2 + 0 = 2 (not 3, which "round half up"
        # would give -- 0.5's nearest even int is 0, not 1). Both
        # start and stop are themselves valid (lo <= hi) windows, so
        # this actually reaches the interpolation step, unlike a tie
        # built from an already-inverted endpoint pair.
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 2), stop=(2, 3), steps=1
        )
        values = driver_values(driver, node.params["window"])
        assert values == ((0, 2), (1, 2), (2, 3))

    def test_intrange_window_driver_hi_tracks_lo_fraction_not_step_index(self):
        # A fixed-width window whose stride does not land exactly on
        # stop must stay fixed-width throughout -- hi is interpolated
        # by lo's actual fraction of travel (span 7, stride 3 stops
        # short of stop at lo=6), not by step index (which would have
        # produced (3, 4) and (6, 7), inflating the width).
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 0), stop=(7, 7), steps=3
        )
        values = driver_values(driver, node.params["window"])
        assert values == ((0, 0), (3, 3), (6, 6))

    def test_descending_window_hi_tracks_lo_fraction(self):
        # A descending window whose hi and lo travel the same span:
        # hi at each step is lo's own fraction of the way from lo0 to
        # lo1, applied to hi0/hi1 -- so hi descends in exact lockstep
        # with lo and every intermediate pair stays valid.
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(9, 9), stop=(0, 0), steps=4
        )
        values = driver_values(driver, node.params["window"])
        assert values == ((9, 9), (5, 5), (1, 1))

    def test_range_window_driver_linspace_steps(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node,
            "wrange",
            mode="range",
            start=(1.0, 2.0),
            stop=(3.0, 5.0),
            steps=3,
        )
        values = driver_values(driver, node.params["wrange"])
        assert values == ((1.0, 2.0), (2.0, 3.5), (3.0, 5.0))

    def test_window_driver_refuses_out_of_bounds_and_inverted_pairs(self):
        graph, node = _graph_with_widget()
        out_of_bounds = _driver(
            node, "window", mode="range", start=(0, 0), stop=(0, 11), steps=1
        )
        with pytest.raises(ValidationError):
            driver_values(out_of_bounds, node.params["window"])

        inverted = _driver(
            node, "window", mode="range", start=(5, 3), stop=(6, 6), steps=1
        )
        with pytest.raises(ValidationError):
            driver_values(inverted, node.params["window"])

    def test_window_list_driver_validates_pairs(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "window", mode="list", values=((0, 0), (5, 5)))
        assert driver_values(driver, node.params["window"]) == ((0, 0), (5, 5))

        scalar = _driver(node, "window", mode="list", values=(0,))
        with pytest.raises(ValidationError):
            driver_values(scalar, node.params["window"])

        three_list = _driver(node, "window", mode="list", values=((0, 0, 0),))
        with pytest.raises(ValidationError):
            driver_values(three_list, node.params["window"])

    def test_window_driver_component_must_be_none(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node,
            "window",
            component=0,
            mode="range",
            start=(0, 0),
            stop=(4, 4),
            steps=2,
        )
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_locked_window_param_refuses_varying_width(self):
        graph, node = _graph_with_widget()
        node.params["window"].set_lock(True)
        driver = _driver(
            node, "window", mode="range", start=(0, 0), stop=(0, 4), steps=1
        )
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_intrange_window_driver_degenerate_start_stop_gives_one_frame(self):
        # A window driver's start == stop is not treated as degenerate
        # (unlike a scalar range) -- it seeds a valid, if static,
        # one-frame animation.
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 0), stop=(0, 0), steps=1
        )
        anim = graph.add_animation("a", None, [driver])
        assert frame_count(anim) == 1


# ---------------------------------------------------------------------------
# frame_count / frame_assignments
# ---------------------------------------------------------------------------


class TestFrameCountAndAssignments:
    def test_nested_order_and_count(self):
        graph, node = _graph_with_widget()
        s1 = _driver(node, "n", mode="range", start=0, stop=1, steps=1)  # 0, 1
        s2 = _driver(node, "flag", mode="list", values=(True, False, True))  # 3
        anim = graph.add_animation("a", None, [s1, s2], combine="nested")
        assert frame_count(anim) == 6
        frames = frame_assignments(anim, graph)
        assert len(frames) == 6
        # First driver (n) outermost -- slowest-varying: two full cycles
        # of the second driver's three values.
        n_sequence = [f[0].value for f in frames]
        flag_sequence = [f[1].value for f in frames]
        assert n_sequence == [0, 0, 0, 1, 1, 1]
        assert flag_sequence == [True, False, True, True, False, True]

    def test_zipped_common_length(self):
        graph, node = _graph_with_widget()
        s1 = _driver(node, "n", mode="list", values=(1, 2, 3))
        s2 = _driver(node, "x", mode="list", values=(1.0, 2.0, 3.0))
        anim = graph.add_animation("a", None, [s1, s2], combine="zipped")
        assert frame_count(anim) == 3
        frames = frame_assignments(anim, graph)
        assert len(frames) == 3
        assert [f[0].value for f in frames] == [1, 2, 3]
        assert [f[1].value for f in frames] == [1.0, 2.0, 3.0]

    def test_zipped_mismatch_refused_by_validate(self):
        graph, node = _graph_with_widget()
        s1 = _driver(node, "n", mode="list", values=(1, 2, 3))
        s2 = _driver(node, "x", mode="list", values=(1.0, 2.0))
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [s1, s2], combine="zipped")

    def test_sequential_hold_rule_exact(self):
        graph, node = _graph_with_widget()
        s1 = _driver(node, "n", mode="list", values=(1, 2))
        s2 = _driver(node, "x", mode="list", values=(4.0, 8.0))
        anim = graph.add_animation("a", None, [s1, s2], combine="sequential")
        assert frame_count(anim) == 4
        frames = frame_assignments(anim, graph)
        # Driver 1's own frames: driver 2 held at its own first value.
        assert frames[0] == (
            Assignment(node.id, "n", None, 1),
            Assignment(node.id, "x", None, 4.0),
        )
        assert frames[1] == (
            Assignment(node.id, "n", None, 2),
            Assignment(node.id, "x", None, 4.0),
        )
        # Driver 2's own frames: driver 1 held at its own last value.
        assert frames[2] == (
            Assignment(node.id, "n", None, 2),
            Assignment(node.id, "x", None, 4.0),
        )
        assert frames[3] == (
            Assignment(node.id, "n", None, 2),
            Assignment(node.id, "x", None, 8.0),
        )


class TestDeltaDriverFrameCount:
    def test_frame_count_equals_the_delta_drivers_count(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=0, delta=1, steps=4)
        anim = graph.add_animation("a", None, [driver])
        assert frame_count(anim) == 4

    def test_nested_mix_with_a_range_driver(self):
        graph, node = _graph_with_widget()
        delta_driver = _driver(node, "n", mode="delta", start=0, delta=1, steps=2)
        range_driver = _driver(node, "x", mode="range", start=0.0, stop=1.0, steps=2)
        anim = graph.add_animation(
            "a", None, [delta_driver, range_driver], combine="nested"
        )
        assert frame_count(anim) == 4

    def test_zipped_mix_with_a_range_driver_of_equal_length(self):
        graph, node = _graph_with_widget()
        delta_driver = _driver(node, "n", mode="delta", start=0, delta=1, steps=2)
        range_driver = _driver(node, "x", mode="range", start=0.0, stop=1.0, steps=2)
        anim = graph.add_animation(
            "a", None, [delta_driver, range_driver], combine="zipped"
        )
        assert frame_count(anim) == 2

    def test_sequential_mix_with_a_range_driver(self):
        graph, node = _graph_with_widget()
        delta_driver = _driver(node, "n", mode="delta", start=0, delta=1, steps=2)
        range_driver = _driver(node, "x", mode="range", start=0.0, stop=1.0, steps=2)
        anim = graph.add_animation(
            "a", None, [delta_driver, range_driver], combine="sequential"
        )
        assert frame_count(anim) == 4


# ---------------------------------------------------------------------------
# apply_assignments
# ---------------------------------------------------------------------------


class TestApplyAssignments:
    def test_sets_a_float(self):
        graph, node = _graph_with_widget()
        apply_assignments(graph, (Assignment(node.id, "x", None, 7.0),))
        assert node.params["x"].effective == 7.0

    def test_sets_a_vector_component_others_untouched(self):
        graph, node = _graph_with_widget()
        apply_assignments(graph, (Assignment(node.id, "vec", 1, 4.5),))
        assert node.params["vec"].effective == (1.0, 4.5, 3.0)

    def test_sets_a_datetime(self):
        graph, node = _graph_with_widget()
        apply_assignments(
            graph, (Assignment(node.id, "when", None, "2024-01-01T06:00:00"),)
        )
        assert node.params["when"].effective == "2024-01-01T06:00:00"

    def test_sets_a_choice(self):
        graph, node = _graph_with_widget()
        apply_assignments(graph, (Assignment(node.id, "choice", None, "c"),))
        assert node.params["choice"].effective == "c"

    def test_skips_when_value_already_equal(self, monkeypatch):
        graph, node = _graph_with_widget()
        param = node.params["x"]
        calls: list[object] = []
        original_set = Parameter.set

        def spy(self, value, **kwargs):
            calls.append(value)
            return original_set(self, value, **kwargs)

        monkeypatch.setattr(Parameter, "set", spy)
        apply_assignments(graph, (Assignment(node.id, "x", None, param.effective),))
        assert calls == []

    def test_vector_skip_compares_merged_tuple(self, monkeypatch):
        graph, node = _graph_with_widget()
        calls: list[object] = []
        original_set = Parameter.set

        def spy(self, value, **kwargs):
            calls.append(value)
            return original_set(self, value, **kwargs)

        monkeypatch.setattr(Parameter, "set", spy)
        # Component 0 is already 1.0 -- the merged tuple equals effective.
        apply_assignments(graph, (Assignment(node.id, "vec", 0, 1.0),))
        assert calls == []

    def test_apply_assignments_writes_window_pairs(self):
        graph, node = _graph_with_widget()
        apply_assignments(graph, (Assignment(node.id, "window", None, (3, 3)),))
        assert node.params["window"].effective == (3, 3)


# ---------------------------------------------------------------------------
# validate_animation refusals
# ---------------------------------------------------------------------------


class TestValidateAnimation:
    def test_unknown_node_refused(self):
        graph, node = _graph_with_widget()
        driver = Driver(999_999, "x", None, "range", 0.0, 10.0, 5, ())
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_unknown_param_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "nope", mode="range", start=0.0, stop=10.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_non_drivable_kind_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "label", mode="list", values=("a", "b"))
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_port_wired_param_refused(self):
        graph, node = _graph_with_widget()
        node.params["x"].set_wired(3.0)
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_zero_drivers_is_legal_with_zero_frames(self):
        graph, node = _graph_with_widget()
        anim = graph.add_animation("a", None, [])
        assert anim.drivers == ()
        assert frame_count(anim) == 0

    def test_odd_width_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver], width=1281)

    def test_odd_height_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver], height=721)

    def test_bad_codec_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver], codec="nope")

    def test_duplicate_name_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        graph.add_animation("a", None, [driver])
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_plotter_id_must_be_a_plotter_node(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", node.id, [driver])

    def test_plotter_id_accepts_a_plotter_node(self):
        graph, node = _graph_with_widget()
        plotter = XYZPlotterNode()
        graph.add_node(plotter)
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", plotter.id, [driver])
        assert anim.plotter_id == plotter.id

    def test_vector_component_out_of_range_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "vec", component=5, mode="range", start=0.0, stop=4.0, steps=5
        )
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_vector_missing_component_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "vec", mode="range", start=0.0, stop=4.0, steps=5)
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_non_vector_with_component_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "x", component=0, mode="range", start=0.0, stop=10.0, steps=5
        )
        with pytest.raises(ValidationError):
            graph.add_animation("a", None, [driver])

    def test_libopenh264_rejects_non_420(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        for pix_fmt in ("yuv444p", "rgb24"):
            with pytest.raises(ValidationError, match="encodes only yuv420p"):
                graph.add_animation(
                    "a", None, [driver], codec="libopenh264", pix_fmt=pix_fmt
                )

    def test_libx264_accepts_yuv444p(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation(
            "a", None, [driver], codec="libx264", pix_fmt="yuv444p"
        )
        assert anim.pix_fmt == "yuv444p"

    def test_bitrate_out_of_range_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        for bad in (0.0, 300.0, True):
            with pytest.raises(ValidationError):
                graph.add_animation("a", None, [driver], bitrate=bad)


# ---------------------------------------------------------------------------
# ffmpeg_command / find_ffmpeg
# ---------------------------------------------------------------------------


class TestFfmpegCommand:
    def test_libx264_has_crf(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver], codec="libx264", crf=20)
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mp4"))
        assert "-crf" in cmd
        assert "-q:v" not in cmd
        assert cmd[cmd.index("-crf") + 1] == "20"

    def test_prores_has_qv_not_crf(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver], codec="prores_ks", crf=5)
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mov"))
        assert "-q:v" in cmd
        assert "-crf" not in cmd
        assert cmd[cmd.index("-q:v") + 1] == "5"

    def test_extra_args_shell_split_and_appended(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation(
            "a", None, [driver], extra_args="-movflags +faststart -an"
        )
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mp4"))
        assert cmd[-1] == "/out.mp4"
        assert "-movflags" in cmd
        assert "+faststart" in cmd
        assert "-an" in cmd
        assert cmd.index("-movflags") < cmd.index("/out.mp4")

    def test_pads_odd_frames_to_even_before_the_codec(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mp4"))
        assert cmd[cmd.index("-vf") + 1] == "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        assert cmd.index("-i") < cmd.index("-vf") < cmd.index("-c:v")

    def test_libopenh264_emits_bitrate_not_crf(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation(
            "a", None, [driver], codec="libopenh264", bitrate=4.5
        )
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mp4"))
        assert cmd[cmd.index("-b:v") + 1] == "4.5M"
        assert "-crf" not in cmd
        assert "-q:v" not in cmd

    def test_vp9_constant_quality_zeros_bitrate(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver], codec="libvpx-vp9", crf=30)
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mp4"))
        assert cmd[cmd.index("-crf") + 1] == "30"
        assert cmd[cmd.index("-b:v") + 1] == "0"

    def test_svtav1_has_crf(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver], codec="libsvtav1", crf=25)
        cmd = ffmpeg_command("ffmpeg", anim, Path("/frames"), Path("/out.mp4"))
        assert cmd[cmd.index("-crf") + 1] == "25"
        assert "-b:v" not in cmd

    def test_default_codec_is_libopenh264(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        assert anim.codec == "libopenh264"


class TestFindFfmpeg:
    def test_prefers_the_setting(self, monkeypatch):
        settings = MagicMock()
        settings.get.return_value = "/configured/ffmpeg"
        assert find_ffmpeg(settings) == "/configured/ffmpeg"

    def test_falls_back_to_imageio_ffmpeg(self, monkeypatch):
        import sys as _sys

        settings = MagicMock()
        settings.get.return_value = ""
        monkeypatch.delattr(_sys, "frozen", raising=False)
        fake_module = MagicMock()
        fake_module.get_ffmpeg_exe.return_value = "/imageio/ffmpeg"
        monkeypatch.setitem(_sys.modules, "imageio_ffmpeg", fake_module)
        assert find_ffmpeg(settings) == "/imageio/ffmpeg"

    def test_imageio_runtime_error_falls_through_to_path(self, monkeypatch):
        import sys as _sys

        settings = MagicMock()
        settings.get.return_value = ""
        monkeypatch.delattr(_sys, "frozen", raising=False)
        fake_module = MagicMock()
        fake_module.get_ffmpeg_exe.side_effect = RuntimeError("no binary found")
        monkeypatch.setitem(_sys.modules, "imageio_ffmpeg", fake_module)
        monkeypatch.setattr(
            "_pva.base.animation.shutil.which", lambda name: "/usr/bin/ffmpeg"
        )
        assert find_ffmpeg(settings) == "/usr/bin/ffmpeg"

    def test_bundled_binary_preferred_when_frozen(self, monkeypatch, tmp_path):
        import sys as _sys

        exe = tmp_path / "ffmpeg"
        exe.write_text("")
        exe.chmod(0o755)
        monkeypatch.setattr(_sys, "frozen", True, raising=False)
        monkeypatch.setattr(_sys, "_MEIPASS", str(tmp_path), raising=False)
        settings = MagicMock()
        settings.get.return_value = ""
        assert find_ffmpeg(settings) == str(exe)

    def test_bundled_ignored_when_not_frozen(self, monkeypatch, tmp_path):
        import sys as _sys

        exe = tmp_path / "ffmpeg"
        exe.write_text("")
        exe.chmod(0o755)
        monkeypatch.delattr(_sys, "frozen", raising=False)
        monkeypatch.setattr(_sys, "_MEIPASS", str(tmp_path), raising=False)
        settings = MagicMock()
        settings.get.return_value = ""
        fake_module = MagicMock()
        fake_module.get_ffmpeg_exe.return_value = "/imageio/ffmpeg"
        monkeypatch.setitem(_sys.modules, "imageio_ffmpeg", fake_module)
        assert find_ffmpeg(settings) == "/imageio/ffmpeg"

    def test_bundled_ffmpeg_none_when_file_missing(self, monkeypatch, tmp_path):
        import sys as _sys

        monkeypatch.setattr(_sys, "frozen", True, raising=False)
        monkeypatch.setattr(_sys, "_MEIPASS", str(tmp_path), raising=False)
        settings = MagicMock()
        settings.get.return_value = ""
        fake_module = MagicMock()
        fake_module.get_ffmpeg_exe.return_value = "/imageio/ffmpeg"
        monkeypatch.setitem(_sys.modules, "imageio_ffmpeg", fake_module)
        assert find_ffmpeg(settings) == "/imageio/ffmpeg"

    def test_falls_back_to_path(self, monkeypatch):
        import sys as _sys

        settings = MagicMock()
        settings.get.return_value = ""
        monkeypatch.setitem(_sys.modules, "imageio_ffmpeg", None)
        monkeypatch.setattr(
            "_pva.base.animation.shutil.which", lambda name: "/usr/bin/ffmpeg"
        )
        assert find_ffmpeg(settings) == "/usr/bin/ffmpeg"

    def test_raises_when_nothing_found(self, monkeypatch):
        import sys as _sys

        settings = MagicMock()
        settings.get.return_value = ""
        monkeypatch.setitem(_sys.modules, "imageio_ffmpeg", None)
        monkeypatch.setattr("_pva.base.animation.shutil.which", lambda name: None)
        from _pva.base import PvaError

        with pytest.raises(PvaError):
            find_ffmpeg(settings)


# ---------------------------------------------------------------------------
# Graph animations API
# ---------------------------------------------------------------------------


class TestGraphAnimations:
    def test_add_update_remove(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        assert anim.id == 0
        assert graph.animation(anim.id) is anim
        updated = graph.update_animation(anim.id, name="renamed")
        assert updated.name == "renamed"
        removed = graph.remove_animation(anim.id)
        assert removed.id == anim.id
        with pytest.raises(ValidationError):
            graph.animation(anim.id)

    def test_animation_named(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        assert graph.animation_named("a") is anim
        assert graph.animation_named("nope") is None

    def test_node_removal_drops_that_nodes_drivers(self):
        graph, node = _graph_with_widget()
        other = Widget()
        graph.add_node(other)
        s1 = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        s2 = _driver(other, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [s1, s2])
        graph.remove_node(node.id)
        remaining = graph.animation(anim.id).drivers
        assert len(remaining) == 1
        assert remaining[0].node_id == other.id

    def test_animation_id_restore_advances_counter(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        graph.add_animation("a", None, [driver], animation_id=5)
        anim = graph.add_animation("b", None, [driver])
        assert anim.id == 6

    def test_bitrate_stored_via_add_and_update(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver], bitrate=5.0)
        assert anim.bitrate == 5.0
        updated = graph.update_animation(anim.id, bitrate=9.0)
        assert updated.bitrate == 9.0

    def test_default_codec_is_libopenh264(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        assert anim.codec == "libopenh264"


# ---------------------------------------------------------------------------
# Session round trip
# ---------------------------------------------------------------------------


class TestSessionRoundTrip:
    def test_round_trip_reproduces_animation_with_camera(self, tmp_path: Path):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        camera = {
            "position": [1.0, 2.0, 3.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "view_angle": 30.0,
            "parallel": False,
        }
        graph.add_animation("a", None, [driver], camera=camera)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        (anim,) = loaded.animations()
        assert anim.name == "a"
        assert anim.camera == camera
        assert anim.drivers[0].param == "x"

    def test_animations_key_absent_on_read_loads_as_empty(self, tmp_path: Path):
        import yaml

        graph, node = _graph_with_widget()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["animations"] == []  # the writer always emits the key
        del doc["animations"]  # simulate a file predating this key
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        loaded = load_session(target)
        assert loaded.animations() == ()

    def test_malformed_animations_entry_refused(self, tmp_path: Path):
        graph, node = _graph_with_widget()
        target = save_session(graph, tmp_path / "case")
        import yaml

        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["animations"] = [{"id": 0}]
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        with pytest.raises(SessionError):
            load_session(target)


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


class TestEntries:
    def test_animation_entry_round_trips_via_checked_entry(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        checked = checked_animation_entry(entry)
        rebuilt = animation_from_entry(checked)
        assert rebuilt.name == anim.name
        assert rebuilt.drivers[0].param == "x"

    def test_encode_round_trips_defaults_and_is_checked(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver], encode=False)
        entry = animation_entry(anim)
        assert entry["encode"] is False
        assert animation_from_entry(checked_animation_entry(entry)).encode is False
        del entry["encode"]
        assert animation_from_entry(checked_animation_entry(entry)).encode is True
        entry["encode"] = "yes"
        with pytest.raises(SessionError, match="'encode' must be a bool"):
            checked_animation_entry(entry)

    def test_frames_kept(self):
        from _pva.base.animation import frames_kept

        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        assert frames_kept(anim) is False
        assert frames_kept(graph.update_animation(anim.id, keep_frames=True)) is True
        assert (
            frames_kept(
                graph.update_animation(anim.id, keep_frames=False, encode=False)
            )
            is True
        )

    def test_frames_directory_is_a_sibling_of_the_movie(self):
        from _pva.base.animation import frames_directory

        assert frames_directory(Path("/a/b/movie.mp4")) == Path("/a/b/movie-frames")

    def test_clear_frames(self, tmp_path: Path):
        from _pva.base.animation import clear_frames

        folder = tmp_path / "f"
        assert clear_frames(folder) == 0 and folder.is_dir()
        for name in ("frame-00000.png", "frame-00099.png", "notes.txt", "frame-x.png"):
            (folder / name).write_text("x")
        assert clear_frames(folder) == 2
        assert sorted(p.name for p in folder.iterdir()) == ["frame-x.png", "notes.txt"]

    def test_checked_entry_missing_key_refused(self):
        with pytest.raises(SessionError):
            checked_animation_entry({"id": 0})

    def test_checked_entry_bad_combine_refused(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        entry["combine"] = "nope"
        with pytest.raises(SessionError):
            checked_animation_entry(entry)

    def test_window_driver_entry_round_trip(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="range", start=(0, 0), stop=(4, 4), steps=2
        )
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        assert entry["drivers"][0]["start"] == [0, 0]
        assert entry["drivers"][0]["stop"] == [4, 4]
        checked = checked_animation_entry(entry)
        rebuilt = animation_from_entry(checked)
        assert rebuilt.drivers[0].start == (0, 0)
        assert rebuilt.drivers[0].stop == (4, 4)

        entry["drivers"][0]["start"] = [0, 0, 0]
        with pytest.raises(SessionError):
            checked_animation_entry(entry)

    def test_delta_entry_round_trips_pair_as_list(self):
        graph, node = _graph_with_widget()
        driver = _driver(
            node, "window", mode="delta", start=(0, 2), delta=(1, 1), steps=3
        )
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        assert entry["drivers"][0]["delta"] == [1, 1]
        rebuilt = animation_from_entry(checked_animation_entry(entry))
        assert rebuilt.drivers[0].delta == (1, 1)

    def test_delta_entry_round_trips_scalar(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "n", mode="delta", start=0, delta=2, steps=3)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        assert entry["drivers"][0]["delta"] == 2
        rebuilt = animation_from_entry(checked_animation_entry(entry))
        assert rebuilt.drivers[0].delta == 2

    def test_checked_entry_refuses_driver_missing_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        del entry["drivers"][0]["delta"]
        with pytest.raises(SessionError):
            checked_animation_entry(entry)

    def test_checked_entry_refuses_bool_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        entry["drivers"][0]["delta"] = True
        with pytest.raises(SessionError):
            checked_animation_entry(entry)

    def test_checked_entry_refuses_three_list_delta(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        entry["drivers"][0]["delta"] = [1, 2, 3]
        with pytest.raises(SessionError):
            checked_animation_entry(entry)

    def test_checked_entry_refuses_mode_step(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        entry["drivers"][0]["mode"] = "step"
        with pytest.raises(SessionError):
            checked_animation_entry(entry)

    def test_entry_carries_bitrate_and_round_trips(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation(
            "a", None, [driver], codec="libopenh264", bitrate=6.5
        )
        entry = animation_entry(anim)
        assert entry["bitrate"] == 6.5
        rebuilt = animation_from_entry(checked_animation_entry(entry))
        assert rebuilt.bitrate == 6.5

    def test_checked_entry_tolerates_missing_bitrate(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        del entry["bitrate"]
        rebuilt = animation_from_entry(checked_animation_entry(entry))
        assert rebuilt.bitrate == DEFAULT_BITRATE

    def test_checked_entry_refuses_bool_bitrate(self):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim = graph.add_animation("a", None, [driver])
        entry = animation_entry(anim)
        entry["bitrate"] = True
        with pytest.raises(SessionError):
            checked_animation_entry(entry)


# ---------------------------------------------------------------------------
# GraphModel signals
# ---------------------------------------------------------------------------


class _Recorder:
    """Replaces a model's ``_emit`` seam; records (name, *args) tuples
    (the same fake-emitter pattern ``tests/test_models.py`` uses)."""

    def __init__(self, model) -> None:
        self.events: list[tuple] = []
        model._emit = self

    def __call__(self, name: str, *args: object) -> None:
        self.events.append((name, *args))

    def named(self, name: str) -> list[tuple]:
        return [event for event in self.events if event[0] == name]


class TestGraphModelSignals:
    def test_add_animation_emits_after_base_mutation(self):
        graph, node = _graph_with_widget()
        model = GraphModel(graph)
        rec = _Recorder(model)
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim_id = model.add_animation("a", None, [driver])
        assert rec.named("animationAdded") == [("animationAdded", anim_id)]
        assert graph.animation(anim_id).name == "a"

    def test_update_animation_emits_animation_changed(self):
        graph, node = _graph_with_widget()
        model = GraphModel(graph)
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim_id = model.add_animation("a", None, [driver])
        rec = _Recorder(model)
        model.update_animation(anim_id, name="b")
        assert rec.named("animationChanged") == [("animationChanged", anim_id)]
        assert graph.animation(anim_id).name == "b"

    def test_remove_animation_emits_animation_removed(self):
        graph, node = _graph_with_widget()
        model = GraphModel(graph)
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim_id = model.add_animation("a", None, [driver])
        rec = _Recorder(model)
        model.remove_animation(anim_id)
        assert rec.named("animationRemoved") == [("animationRemoved", anim_id)]
        with pytest.raises(ValidationError):
            graph.animation(anim_id)

    def test_remove_node_emits_animation_changed_for_trimmed_drivers(self):
        graph, node = _graph_with_widget()
        other = Widget()
        graph.add_node(other)
        model = GraphModel(graph)
        s1 = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        s2 = _driver(other, "x", mode="range", start=0.0, stop=10.0, steps=5)
        anim_id = model.add_animation("a", None, [s1, s2])
        rec = _Recorder(model)
        model.remove_node(node.id)
        assert rec.named("animationChanged") == [("animationChanged", anim_id)]
        assert rec.named("animationRemoved") == []
        assert len(graph.animation(anim_id).drivers) == 1


class TestCameraView:
    def _anim(self, **kwargs):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        return graph, graph.add_animation("a", None, [driver], **kwargs)

    def test_default_is_none_and_written_as_null(self):
        _, anim = self._anim()
        assert anim.camera_view is None
        assert animation_entry(anim)["camera_view"] is None

    def test_entry_round_trip(self):
        _, anim = self._anim(camera_view="Corona")
        entry = animation_entry(anim)
        assert entry["camera_view"] == "Corona"
        rebuilt = animation_from_entry(checked_animation_entry(entry))
        assert rebuilt.camera_view == "Corona"

    def test_optional_on_read(self):
        _, anim = self._anim()
        entry = animation_entry(anim)
        del entry["camera_view"]
        assert animation_from_entry(checked_animation_entry(entry)).camera_view is None

    @pytest.mark.parametrize("bad", [3, "", ["x"], True])
    def test_bad_entry_value_refused(self, bad):
        _, anim = self._anim()
        entry = animation_entry(anim)
        entry["camera_view"] = bad
        with pytest.raises(SessionError, match="camera_view"):
            checked_animation_entry(entry)

    def test_session_round_trip(self, tmp_path: Path):
        graph, node = _graph_with_widget()
        driver = _driver(node, "x", mode="range", start=0.0, stop=10.0, steps=5)
        graph.add_animation("a", None, [driver], camera_view="Corona")
        loaded = load_session(save_session(graph, tmp_path / "case"))
        (anim,) = loaded.animations()
        assert anim.camera_view == "Corona"

    def test_validate_refuses_blank_accepts_any_name(self):
        graph, anim = self._anim(camera_view="Not In Any Store")
        assert anim.camera_view == "Not In Any Store"
        with pytest.raises(ValidationError):
            graph.update_animation(anim.id, camera_view="")
        with pytest.raises(ValidationError):
            graph.update_animation(anim.id, camera_view="   ")
