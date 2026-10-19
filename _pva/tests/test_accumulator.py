"""Tests for base/nodes/accumulator.py (SCHEMA § Accumulator)."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
from astropy import units as u

from _pva.base import (
    Array,
    FieldLines,
    Graph,
    NODE_REGISTRY,
    Number,
    StackDataset,
    SurfaceDataset,
)
from _pva.tests.helpers import mas_reader_node, write_mas_file
from _pva.base.errors import EvaluationError, ValidationError
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.accumulator import AccumulatorNode, payload_equal
from _pva.base.nodes.leaves import PlotNode
from _pva.base.nodes.materializers import TraceForwardNode
from _pva.base.nodes.plotter import PlotterNode
from _pva.base.nodes.shapes import SphereNode
from _pva.base.nodes.generators import TracerNode
from _pva.tests.helpers import point_stack


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_registered_under_datasets(self):
        spec = NODE_REGISTRY.get("Accumulator")
        assert spec.cls is AccumulatorNode
        assert spec.family == "datasets"
        assert spec.menu_path == ("Datasets", "Accumulator")

    def test_slotted(self):
        assert AccumulatorNode.__slots__ == ("_entries", "_last_input", "_popped")


class TestShape:
    def test_x_port_accepts_stack_surface_array_number_not_grid(self):
        port = AccumulatorNode().inputs["x"]
        assert port.accepts(Kind("dataset", "stack"))
        assert port.accepts(Kind("dataset", "surface"))
        assert port.accepts(Kind("primitive", "array"))
        assert port.accepts(Kind("primitive", "number"))
        assert not port.accepts(Kind("dataset", "grid"))

    def test_params(self):
        node = AccumulatorNode()
        names = [p.name for p in node.params.declared]
        assert names == ["size", "auto_push", "push", "pop", "clear"]
        assert node.params["size"].value == 5
        assert node.params["size"].minimum == 1
        assert node.params["auto_push"].value is True

    def test_cache_policy_pinned_always(self):
        node = AccumulatorNode()
        assert node.cache_policy == "always"
        with pytest.raises(ValidationError):
            node.cache_policy = "auto"
        node.cache_policy = "always"  # idempotent set allowed


# ---------------------------------------------------------------------------
# payload_equal
# ---------------------------------------------------------------------------


class TestPayloadEqual:
    def test_different_types_are_unequal(self):
        assert not payload_equal(point_stack(1.0), Array(np.array([1.0])))

    def test_equal_stacks(self):
        assert payload_equal(point_stack(1.0), point_stack(1.0))

    def test_unequal_stacks(self):
        assert not payload_equal(point_stack(1.0), point_stack(2.0))

    def test_stacks_with_different_units_are_unequal(self):
        a = point_stack(1.0)
        b = StackDataset(
            u.Quantity([1.0], u.AU), u.Quantity([0.0], u.rad), u.Quantity([0.0], u.rad)
        )
        assert not payload_equal(a, b)

    def test_equal_arrays(self):
        a = Array(np.array([1.0, 2.0]) * u.km)
        b = Array(np.array([1.0, 2.0]) * u.km)
        assert payload_equal(a, b)

    def test_equal_numbers(self):
        assert payload_equal(Number(3.0 * u.km), Number(3.0 * u.km))

    def test_unequal_numbers(self):
        assert not payload_equal(Number(3.0 * u.km), Number(4.0 * u.km))

    def test_surface_entries_with_same_faces_are_equal(self):
        # isinstance(a, SurfaceDataset), not a getattr probe.
        def _surface(faces):
            pts = u.Quantity([1.0, 1.0, 1.0], u.R_sun)
            ang = u.Quantity([0.0, 0.5, 1.0], u.rad)
            return SurfaceDataset(pts, ang, ang, {}, faces=faces)

        faces = np.array([3, 0, 1, 2])
        assert payload_equal(_surface(faces), _surface(faces.copy()))

    def test_surface_entries_with_different_faces_are_unequal(self):
        def _surface(faces):
            pts = u.Quantity([1.0, 1.0, 1.0], u.R_sun)
            ang = u.Quantity([0.0, 0.5, 1.0], u.rad)
            return SurfaceDataset(pts, ang, ang, {}, faces=faces)

        a = _surface(np.array([3, 0, 1, 2]))
        b = _surface(np.array([3, 2, 1, 0]))
        assert not payload_equal(a, b)

    def test_stacks_with_equal_time_are_equal(self):
        def _timed(t):
            return StackDataset(
                u.Quantity([1.0], u.R_sun),
                u.Quantity([0.0], u.rad),
                u.Quantity([0.0], u.rad),
                time=u.Quantity([t], u.day),
            )

        assert payload_equal(_timed(1.0), _timed(1.0))

    def test_stacks_with_different_time_are_unequal(self):
        def _timed(t):
            return StackDataset(
                u.Quantity([1.0], u.R_sun),
                u.Quantity([0.0], u.rad),
                u.Quantity([0.0], u.rad),
                time=u.Quantity([t], u.day),
            )

        assert not payload_equal(_timed(1.0), _timed(2.0))

    def test_one_with_time_one_without_are_unequal(self):
        a = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            time=u.Quantity([1.0], u.day),
        )
        b = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
        )
        assert not payload_equal(a, b)


# ---------------------------------------------------------------------------
# Push / dedupe / trim / clear
# ---------------------------------------------------------------------------


def _padded_line(scale: float = 1.0, values: dict | None = None) -> FieldLines:
    """A one-line FieldLines NaN-padded past its third point, as a
    Tracer pads every trace shorter than the longest."""
    r = np.ones((1, 5)) * scale
    r[0, 3:] = np.nan
    ang = np.ones((1, 5))
    ang[0, 3:] = np.nan
    return FieldLines(
        u.Quantity(r, u.R_sun),
        u.Quantity(ang, u.rad),
        u.Quantity(ang, u.rad),
        values if values is not None else {"polarity": u.Quantity(np.ones((1, 5)))},
    )


class TestNaNPaddedEntries:
    """NaN never equals NaN under a plain array comparison, which made a
    NaN-padded line unequal to itself: every pull pushed it again and a
    Pop was undone by the next pull."""

    def test_nan_padded_line_equals_itself(self):
        assert payload_equal(_padded_line(), _padded_line())

    def test_finite_difference_still_differs(self):
        other = _padded_line()
        other.r.value[0, 0] = 2.0
        assert not payload_equal(_padded_line(), other)

    def test_repeated_pulls_hold_one_entry(self):
        node = AccumulatorNode()
        for _ in range(3):
            node.evaluate({"x": _padded_line()})
        assert len(node.entries) == 1

    def test_pop_sticks_and_a_new_line_is_held(self):
        node = AccumulatorNode()
        node.evaluate({"x": _padded_line(1.0)})
        node.evaluate({"x": _padded_line(2.0)})
        assert len(node.entries) == 2
        node.handle_action("pop")
        node.evaluate({"x": _padded_line(2.0)})
        assert len(node.entries) == 1
        node.evaluate({"x": _padded_line(3.0)})
        assert len(node.entries) == 2
        assert float(node.entries[-1].r.value[0, 0]) == 3.0

    def test_integer_hit_arrays_still_compare(self):
        hit = {"hit": u.Quantity(np.zeros((1, 5), dtype=np.int64))}
        assert payload_equal(_padded_line(values=hit), _padded_line(values=hit))


class TestPushRule:
    def test_push_appends_new_entries(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        assert len(node.entries) == 2

    def test_repeated_identical_payload_does_not_grow(self):
        node = AccumulatorNode()
        stack = point_stack(1.0)
        node.evaluate({"x": stack})
        node.evaluate({"x": point_stack(1.0)})  # value-equal, not identical
        node.evaluate({"x": point_stack(1.0)})
        assert len(node.entries) == 1

    def test_dedupe_is_against_the_last_entry_only(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        node.evaluate({"x": point_stack(1.0)})  # differs from the *last* (2.0)
        assert len(node.entries) == 3

    def test_trim_drops_the_oldest_on_overflow(self):
        node = AccumulatorNode()
        node.params.set("size", 3)
        for r in (1.0, 2.0, 3.0, 4.0):
            node.evaluate({"x": point_stack(r)})
        assert len(node.entries) == 3
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [2.0, 3.0, 4.0]

    def test_lowering_size_trims_on_next_demand_without_a_push(self):
        # Trimming used to run only on a push, so lowering
        # `size` had no effect until the next new payload arrived.
        # Trimming now runs unconditionally at the top of evaluate.
        node = AccumulatorNode()
        for r in (1.0, 2.0, 3.0, 4.0, 5.0):
            node.evaluate({"x": point_stack(r)})
        assert len(node.entries) == 5
        node.params.set("size", 2)
        result = node.evaluate({})  # no push -- a bare demand
        assert len(node.entries) == 2
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [4.0, 5.0]
        assert result.shape == (2,)

    def test_blank_size_defaults_to_five(self):
        # A blank `size` (legal for INT) used to crash
        # `capacity` with TypeError; it now defaults to 5.
        node = AccumulatorNode()
        node.params.set("size", None)
        for r in range(1, 8):
            node.evaluate({"x": point_stack(float(r))})
        assert len(node.entries) == 5
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [3.0, 4.0, 5.0, 6.0, 7.0]

    def test_missing_x_input_reuses_existing_entries(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        result = node.evaluate({})  # 'x' disconnected; entries persist
        assert isinstance(result, StackDataset)
        assert result.shape == (1,)

    def test_empty_accumulator_is_an_evaluation_error(self):
        with pytest.raises(EvaluationError, match="empty"):
            AccumulatorNode().evaluate({})

    def test_clear_action_drops_every_entry(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.handle_action("clear")
        assert node.entries == ()
        with pytest.raises(EvaluationError, match="empty"):
            node.evaluate({})

    def test_unknown_action_rejected(self):
        with pytest.raises(ValidationError):
            AccumulatorNode().handle_action("nope")


# ---------------------------------------------------------------------------
# auto_push off + explicit Push / Pop
# ---------------------------------------------------------------------------


class TestAutoPushOff:
    def test_evaluate_caches_but_does_not_append(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})  # auto_push default True
        node.params.set("auto_push", False)
        node.evaluate({"x": point_stack(2.0)})  # cached only, not appended
        assert len(node.entries) == 1
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0]
        node.handle_action("push")
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0, 2.0]

    def test_push_appends_the_last_evaluated_input(self):
        node = AccumulatorNode()
        node.params.set("auto_push", False)
        with pytest.raises(EvaluationError, match="empty"):
            node.evaluate({"x": point_stack(1.0)})  # caches despite failing
        node.handle_action("push")
        assert len(node.entries) == 1
        assert float(node.entries[0].r.value[0]) == 1.0

    def test_push_allows_duplicates(self):
        node = AccumulatorNode()
        node.params.set("auto_push", False)
        with pytest.raises(EvaluationError, match="empty"):
            node.evaluate({"x": point_stack(1.0)})
        node.handle_action("push")
        node.handle_action("push")  # same cached _last_input, again
        assert len(node.entries) == 2
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0, 1.0]

    def test_push_before_any_evaluate_is_rejected(self):
        with pytest.raises(ValidationError, match="evaluate first"):
            AccumulatorNode().handle_action("push")

    def test_push_trims_to_capacity_on_overflow(self):
        node = AccumulatorNode()
        node.params.set("auto_push", False)
        node.params.set("size", 2)
        for r in (1.0, 2.0, 3.0):
            with contextlib.suppress(EvaluationError):
                node.evaluate({"x": point_stack(r)})  # empty on the first pass
            node.handle_action("push")
        assert len(node.entries) == 2
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [2.0, 3.0]

    def test_pop_drops_the_newest_entry(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        node.handle_action("pop")
        assert len(node.entries) == 1
        assert float(node.entries[0].r.value[0]) == 1.0

    def test_pop_survives_the_follow_up_auto_push_evaluate(self):
        # The button press dirties the node; the re-evaluation that
        # follows still sees the popped payload on 'x' and must not
        # append it back.
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        node.handle_action("pop")
        node.evaluate({"x": point_stack(2.0)})
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0]
        node.evaluate({"x": point_stack(2.0)})  # still suppressed
        assert [float(e.r.value[0]) for e in node.entries] == [1.0]

    def test_pop_suppression_clears_on_a_new_payload(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        node.handle_action("pop")
        node.evaluate({"x": point_stack(3.0)})  # new value accumulates
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0, 3.0]
        node.evaluate({"x": point_stack(2.0)})  # the old value is fair game again
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0, 3.0, 2.0]

    def test_push_after_pop_re_appends_the_popped_payload(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        node.handle_action("pop")
        node.handle_action("push")  # explicit push re-appends the cached input
        rs = [float(e.r.value[0]) for e in node.entries]
        assert rs == [1.0, 2.0]
        node.evaluate({"x": point_stack(2.0)})  # and clears the suppression
        assert [float(e.r.value[0]) for e in node.entries] == [1.0, 2.0]

    def test_pop_on_empty_accumulator_is_rejected(self):
        with pytest.raises(ValidationError, match="empty"):
            AccumulatorNode().handle_action("pop")

    def test_empty_accumulator_error_mentions_push(self):
        with pytest.raises(EvaluationError, match="Push"):
            AccumulatorNode().evaluate({})


# ---------------------------------------------------------------------------
# Macro trigger on push
# ---------------------------------------------------------------------------


class TestMacroTriggersPush:
    def test_trigger_macro_pushes_the_cached_input(self):
        # tests/test_macro_controller.py style: MacroController.fire
        # routes a `trigger` macro through the injected request_action
        # hook, which here calls the node's handle_action directly
        # (GraphEditingController.request_action's own job, exercised
        # end to end in test_macro_controller.py / test_controllers.py).
        from _pva.controllers.macros import MacroController
        from _pva.models.graph import GraphModel

        graph = Graph()
        model = GraphModel(graph)
        model.subscribe()
        node = AccumulatorNode()
        node.params.set("auto_push", False)
        graph.add_node(node)
        graph.add_macro(node.id, "push", "trigger", "K")

        def _request_action(node_id: int, name: str) -> None:
            graph.node(node_id).handle_action(name)

        controller = MacroController(model, request_action=_request_action)
        controller.set_active(True)

        with pytest.raises(EvaluationError, match="empty"):
            node.evaluate({"x": point_stack(1.0)})  # caches despite failing
        assert controller.fire("K") is True
        assert len(node.entries) == 1
        assert float(node.entries[0].r.value[0]) == 1.0


# ---------------------------------------------------------------------------
# Concatenation per input kind
# ---------------------------------------------------------------------------


class TestConcatenation:
    def test_stack_entries_concatenate_points_and_values(self):
        node = AccumulatorNode()
        a = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            {"speed": u.Quantity([10.0], u.km / u.s)},
        )
        b = StackDataset(
            u.Quantity([2.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            {"speed": u.Quantity([20.0], u.km / u.s)},
        )
        node.evaluate({"x": a})
        result = node.evaluate({"x": b})
        assert isinstance(result, StackDataset)
        np.testing.assert_allclose(result.r.value, [1.0, 2.0])
        np.testing.assert_allclose(result.values["speed"].value, [10.0, 20.0])

    def test_mismatched_value_names_raise(self):
        node = AccumulatorNode()
        a = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            {"speed": u.Quantity([10.0], u.km / u.s)},
        )
        b = StackDataset(
            u.Quantity([2.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
        )
        node.evaluate({"x": a})
        with pytest.raises(EvaluationError, match="mismatched"):
            node.evaluate({"x": b})

    def test_surface_entries_concatenate_as_plain_stacks(self):
        node = AccumulatorNode()
        second_sphere = SphereNode()
        second_sphere.params.set("radius", 2.0)
        first = SphereNode().evaluate({})
        second = second_sphere.evaluate({})
        node.evaluate({"x": first})
        result = node.evaluate({"x": second})
        assert type(result) is StackDataset  # faces dropped, not SurfaceDataset
        assert result.shape[0] == first.shape[0] + second.shape[0]
        assert node.output_kind() == Kind("dataset", "stack")

    def test_array_entries_concatenate_after_unit_conversion(self):
        node = AccumulatorNode()
        node.evaluate({"x": Array(np.array([1.0]) * u.km)})
        result = node.evaluate({"x": Array(np.array([1000.0]) * u.m)})
        assert isinstance(result, Array)
        assert result.quantity.unit == u.km
        np.testing.assert_allclose(result.quantity.value, [1.0, 1.0])
        assert node.output_kind() == Kind("primitive", "array")

    def test_number_entries_become_a_1d_array(self):
        node = AccumulatorNode()
        node.evaluate({"x": Number(1.0 * u.km)})
        result = node.evaluate({"x": Number(2.0 * u.km)})
        assert isinstance(result, Array)
        np.testing.assert_allclose(result.quantity.value, [1.0, 2.0])

    def test_output_kind_defaults_to_stack_before_any_push(self):
        assert AccumulatorNode().output_kind() == Kind("dataset", "stack")

    def test_ragged_fieldlines_concatenate_by_points(self):
        # Two FieldLines with different
        # (M, N) shapes used to blow up with a raw numpy ValueError
        # (concatenation along axis 0 without flattening).  Flattening
        # each entry first makes them concatenate "by points".
        node = AccumulatorNode()
        a = FieldLines(
            u.Quantity(np.ones((1, 3)), u.R_sun),
            u.Quantity(np.ones((1, 3)), u.rad),
            u.Quantity(np.ones((1, 3)), u.rad),
        )
        b = FieldLines(
            u.Quantity(np.full((2, 5), 2.0), u.R_sun),
            u.Quantity(np.zeros((2, 5)), u.rad),
            u.Quantity(np.zeros((2, 5)), u.rad),
        )
        node.evaluate({"x": a})
        result = node.evaluate({"x": b})
        assert isinstance(result, StackDataset)
        assert result.shape == (1 * 3 + 2 * 5,)

    def test_pick_plus_fieldlines_concatenate_by_points(self):
        # The canonical mixed case -- a (1,) pick point
        # alongside an (M, N) FieldLines entry, both carrying no value
        # arrays, feeding a Tracer's lps.
        node = AccumulatorNode()
        pick = point_stack(1.0)
        lines = FieldLines(
            u.Quantity(np.full((2, 4), 2.0), u.R_sun),
            u.Quantity(np.zeros((2, 4)), u.rad),
            u.Quantity(np.zeros((2, 4)), u.rad),
        )
        node.evaluate({"x": pick})
        result = node.evaluate({"x": lines})
        assert isinstance(result, StackDataset)
        assert result.shape == (1 + 2 * 4,)

    def test_time_bearing_entries_are_stable_sorted(self):
        # Pushed out of chronological order -- the concatenation
        # comes back stable-sorted by time, points/values reordered to
        # match.
        node = AccumulatorNode()
        first = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            time=u.Quantity([2.0], u.day),
        )
        second = StackDataset(
            u.Quantity([2.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            time=u.Quantity([0.0], u.day),
        )
        node.evaluate({"x": first})
        result = node.evaluate({"x": second})
        np.testing.assert_allclose(result.time.value, [0.0, 2.0])
        np.testing.assert_allclose(result.r.value, [2.0, 1.0])

    def test_duplicate_time_stamps_drop_the_scale(self):
        node = AccumulatorNode()
        first = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            time=u.Quantity([1.0], u.day),
        )
        second = StackDataset(
            u.Quantity([2.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            time=u.Quantity([1.0], u.day),
        )
        node.evaluate({"x": first})
        result = node.evaluate({"x": second})
        assert result.time is None

    def test_family_change_after_rewire_fails_clearly(self):
        # After an x rewire to an Array source, the held
        # stack entries plus a new Array entry used to reach
        # _concat_stacks and raise a bare AttributeError on
        # entry.values.  A family mismatch now fails clearly instead,
        # and the held (still-valid) entries survive the rejected push.
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        with pytest.raises(EvaluationError, match="switching families"):
            node.evaluate({"x": Array(np.array([1.0]))})
        assert len(node.entries) == 1


# ---------------------------------------------------------------------------
# Persistent state (session sidecar)
# ---------------------------------------------------------------------------


class TestPersistentState:
    def test_empty_accumulator_has_no_state(self):
        assert AccumulatorNode().persistent_state() is None

    def test_persistent_state_is_the_entry_list(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        state = node.persistent_state()
        assert state == list(node.entries)

    def test_restore_state_round_trip(self):
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        state = node.persistent_state()

        restored = AccumulatorNode.from_state(state)
        assert len(restored.entries) == 2
        result = restored.evaluate({})
        np.testing.assert_allclose(result.r.value, [1.0, 2.0])


# ---------------------------------------------------------------------------
# Golden loop: Plotter pick_point -> Accumulator(5) -> Trace Forward
# (stub tracer) -> Plot -> Plotter scene
# ---------------------------------------------------------------------------


class TestGoldenLoop:
    def _build(self, tmp_path):
        graph = Graph()
        plotter = PlotterNode()
        accumulator = AccumulatorNode()
        tracer = TracerNode()
        trace = TraceForwardNode()
        plot = PlotNode()
        for node in (plotter, accumulator, tracer, trace, plot):
            graph.add_node(node)
        for name in ("br", "bt", "bp"):
            path = tmp_path / f"{name}002001.h5"
            write_mas_file(path)
            rnode = mas_reader_node(path)
            graph.add_node(rnode)
            graph.connect(rnode.id, tracer.id, name)
        graph.connect(plotter.id, accumulator.id, "x", src_port="pick_point")
        graph.connect(tracer.id, trace.id, "tracer")
        graph.expose_port(trace.id, "lps")  # catalog-eligible
        graph.connect(accumulator.id, trace.id, "lps")
        graph.connect(trace.id, plot.id, "in")
        graph.connect(plot.id, plotter.id, "scene")
        return graph, plotter, accumulator, trace, plot

    def test_five_picks_give_a_five_point_launch_stack(self, fake_tracer, tmp_path):
        graph, plotter, accumulator, trace, plot = self._build(tmp_path)
        for r in (1.0, 2.0, 3.0, 4.0, 5.0):
            plotter.emit_event("pick_point", point_stack(r))
            result = graph.evaluate([plot.id])
            assert plot.id in result.root_payloads
        assert len(accumulator.entries) == 5
        assert result.root_payloads[plot.id].data.n_lines == 5

    def test_a_sixth_pick_drops_the_first(self, fake_tracer, tmp_path):
        graph, plotter, accumulator, trace, plot = self._build(tmp_path)
        for r in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            plotter.emit_event("pick_point", point_stack(r))
            result = graph.evaluate([plot.id])
        assert len(accumulator.entries) == 5
        rs = [float(e.r.value[0]) for e in accumulator.entries]
        assert rs == [2.0, 3.0, 4.0, 5.0, 6.0]
        assert result.root_payloads[plot.id].data.n_lines == 5
