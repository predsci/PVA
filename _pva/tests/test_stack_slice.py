"""Tests for base/nodes/functions/stack_slice.py (Stack Slice)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, Graph, NODE_REGISTRY, StackDataset
from _pva.base.dataset import FieldLines, SurfaceDataset
from _pva.base.nodes.abc import Kind, Node
from _pva.base.nodes.functions.stack_slice import StackSliceNode
from _pva.base.nodes.primitives import DateTimeNode
from _pva.base.primitives import iso_from_mjd
from _pva.tests.helpers import make_stack, make_surface


def _timed_stack(n=5):
    return make_stack((n,), time=u.Quantity(np.arange(float(n)), u.day))


class _StackSource(Node):
    """``[] -> dataset(stack)``: a fixed injected payload (test-local
    producer, mirroring the ``ArraySource``/``DatasetSource`` idiom in
    ``tests/helpers.py`` -- neither carries an injectable stack)."""

    def __init__(self, payload: StackDataset, title: str | None = None) -> None:
        self._payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        return self._payload


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Stack Slice")
        assert spec.cls is StackSliceNode
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Structural")
        assert StackSliceNode.type_name == "Stack Slice"

    def test_four_drive_ports(self):
        node = StackSliceNode()
        drives = {name for name, port in node.port_catalog().items() if port.drives}
        assert drives == {"window", "time", "t_start", "t_end"}
        assert len(node.port_catalog()) <= 5

    def test_output_kinds(self):
        node = StackSliceNode()
        assert node.output_kind() == Kind("dataset", "stack")
        assert set(node.output_kinds()) == {
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        }


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------


class TestVisibleParams:
    def test_index_method_shows_window_only(self):
        node = StackSliceNode()
        assert node.visible_params() == ("method", "window")

    def test_value_instant_shows_time_and_interp(self):
        node = StackSliceNode()
        node.params.set("method", "value")
        assert node.visible_params() == ("method", "time_mode", "time", "time_interp")

    def test_value_window_shows_t_start_t_end(self):
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time_mode", "window")
        assert node.visible_params() == ("method", "time_mode", "t_start", "t_end")


# ---------------------------------------------------------------------------
# Index method
# ---------------------------------------------------------------------------


class TestIndexMethod:
    def test_blank_window_is_identity(self):
        s = make_stack((5,))
        out = StackSliceNode().evaluate({"x": s})
        assert out is s

    def test_window_selects_an_inclusive_range(self):
        s = make_stack((5,))
        node = StackSliceNode()
        node.params.set("window", (1, 3))
        out = node.evaluate({"x": s})
        np.testing.assert_allclose(out.r.value, s.r.value[1:4])

    def test_pin_selects_one_entry(self):
        s = make_stack((5,))
        node = StackSliceNode()
        node.params.set("window", (2, 2))
        out = node.evaluate({"x": s})
        assert out.shape == (1,)

    def test_out_of_range_raises(self):
        s = make_stack((5,))
        node = StackSliceNode()
        node.params.set("window", (0, 10))
        with pytest.raises(EvaluationError):
            node.evaluate({"x": s})

    def test_surface_pin_drops_faces(self):
        s = make_surface(n=4)
        node = StackSliceNode()
        node.params.set("window", (1, 1))
        out = node.evaluate({"x": s})
        assert type(out) is StackDataset
        assert not isinstance(out, SurfaceDataset)

    def test_surface_full_window_keeps_faces(self):
        s = make_surface(n=4)
        node = StackSliceNode()
        node.params.set("window", (0, 3))
        out = node.evaluate({"x": s})
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, s.faces)

    def test_fieldlines_in_out(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity(np.arange(4.0), u.day))
        node = StackSliceNode()
        node.params.set("window", (1, 2))
        out = node.evaluate({"x": fl})
        assert isinstance(out, FieldLines)
        assert out.n_lines == 2
        np.testing.assert_allclose(out.time.value, [1.0, 2.0])


# ---------------------------------------------------------------------------
# Value method
# ---------------------------------------------------------------------------


class TestValueMethod:
    def test_no_time_scale_raises_naming_set_time(self):
        s = make_stack((5,))
        node = StackSliceNode()
        node.params.set("method", "value")
        with pytest.raises(EvaluationError, match="Set Time"):
            node.evaluate({"x": s})

    def test_instant_nearest_uses_the_derived_default_when_blank(self):
        s = _timed_stack(3)
        node = StackSliceNode()
        node.refresh_domains({"x": s})
        node.params.set("method", "value")
        out = node.evaluate({"x": s})
        np.testing.assert_allclose(out.time.value, [0.0])

    def test_instant_linear_interpolates(self):
        s = _timed_stack(3)
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time_interp", "linear")
        node.params.set("time", iso_from_mjd(0.5))
        out = node.evaluate({"x": s})
        np.testing.assert_allclose(out.time.value, [0.5])

    def test_instant_clamps_out_of_range(self):
        s = _timed_stack(3)
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time", iso_from_mjd(100.0))
        out = node.evaluate({"x": s})
        np.testing.assert_allclose(out.time.value, [2.0])

    def test_window_inclusive(self):
        s = _timed_stack(5)
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time_mode", "window")
        node.params.set("t_start", iso_from_mjd(1.0))
        node.params.set("t_end", iso_from_mjd(3.0))
        out = node.evaluate({"x": s})
        np.testing.assert_allclose(out.time.value, [1.0, 2.0, 3.0])

    def test_window_open_end(self):
        s = _timed_stack(5)
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time_mode", "window")
        node.params.set("t_start", iso_from_mjd(2.0))
        out = node.evaluate({"x": s})
        np.testing.assert_allclose(out.time.value, [2.0, 3.0, 4.0])

    def test_window_empty_raises_listing_the_span(self):
        s = _timed_stack(5)
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time_mode", "window")
        node.params.set("t_start", iso_from_mjd(10.0))
        node.params.set("t_end", iso_from_mjd(20.0))
        with pytest.raises(EvaluationError, match="no entries"):
            node.evaluate({"x": s})

    def test_window_reversed_raises(self):
        s = _timed_stack(5)
        node = StackSliceNode()
        node.params.set("method", "value")
        node.params.set("time_mode", "window")
        node.params.set("t_start", iso_from_mjd(3.0))
        node.params.set("t_end", iso_from_mjd(1.0))
        with pytest.raises(EvaluationError, match="after"):
            node.evaluate({"x": s})


# ---------------------------------------------------------------------------
# refresh_domains / on_input_kinds
# ---------------------------------------------------------------------------


class TestRefreshDomains:
    def test_window_bounds_and_derived(self):
        s = make_stack((5,))
        node = StackSliceNode()
        node.refresh_domains({"x": s})
        assert node.params["window"].minimum == 0
        assert node.params["window"].maximum == 4
        assert node.params["window"].derived == (0, 4)

    def test_time_derived_from_span(self):
        s = _timed_stack(3)
        node = StackSliceNode()
        node.refresh_domains({"x": s})
        assert node.params["time"].derived == iso_from_mjd(0.0)
        assert node.params["t_start"].derived == iso_from_mjd(0.0)
        assert node.params["t_end"].derived == iso_from_mjd(2.0)

    def test_timeless_stack_clears_time_derived(self):
        s = make_stack((5,))
        node = StackSliceNode()
        node.refresh_domains({"x": s})
        assert node.params["time"].derived is None
        assert node.params["t_start"].derived is None
        assert node.params["t_end"].derived is None

    def test_disconnect_clears_derived(self):
        s = _timed_stack(3)
        node = StackSliceNode()
        node.refresh_domains({"x": s})
        node.on_input_kinds("x", None)
        assert node.params["window"].derived is None
        assert node.params["time"].derived is None
        assert node.params["t_start"].derived is None
        assert node.params["t_end"].derived is None


# ---------------------------------------------------------------------------
# DateTime controller -> 'time' end-to-end
# ---------------------------------------------------------------------------


class TestDateTimeDrivesTime:
    def test_datetime_controller_drives_the_instant(self):
        graph = Graph()

        source = _StackSource(_timed_stack(3))
        graph.add_node(source)
        dt = DateTimeNode()
        dt.params.set("value", iso_from_mjd(1.0))
        graph.add_node(dt)
        node = StackSliceNode()
        node.params.set("method", "value")
        graph.add_node(node)
        graph.connect(source.id, node.id, "x")
        graph.expose_port(node.id, "time")  # catalog-eligible
        graph.connect(dt.id, node.id, "time")

        result = graph.evaluate([node.id])
        assert not result.failed and not result.skipped
        out = result.root_payloads[node.id]
        np.testing.assert_allclose(out.time.value, [1.0])
