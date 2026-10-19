"""Sync end-to-end test: one DateTime controller
driving both a directory-backed reader's ``time`` port (nearest file on
the model's own sequence axis, read through a Read node) and a Stack Slice over an ephemeris-shaped stack (its
own time scale) -- the exact scenario the library's Ephemeris Camera
template uses, exercised here against synthetic data so it needs no
real MAS files or network access.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import Graph, StackDataset
from _pva.base.nodes.functions.stack_slice import StackSliceNode
from _pva.base.nodes.materializers import ReadNode
from _pva.base.nodes.primitives import DateTimeNode
from _pva.base.nodes.readers import MASFileNode
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.primitives import mjd_from_iso
from _pva.tests.helpers import write_mas_file


def _directory_reader(directory) -> MASFileNode:
    node = MASFileNode()
    node.params.set("source", "directory")
    node.params.set("directory", str(directory))
    node.params.set("pattern", "{var}{seq:06d}.h5")
    node.params.set("quantities", [{"name": "br"}])
    node.params.set("time_mode", "value")
    node.params.set("t0", "2024-01-01T00:00:00")
    node.params.set("sequence_scale", "linear")
    node.params["dt"].set_unit("h")
    node.params.set("dt", 1.0)
    return node


def _ephemeris_snapshot() -> SnapshotNode:
    """A 3-entry ephemeris-shaped stack, one hourly stamp per entry
    (hours 0, 1, 2 past the same 2024-01-01T00:00:00 origin as the MAS
    directory) -- deliberately *narrower* than the MAS directory's own
    4-sequence (hours 0..3) span, so a request at hour 3 stays a valid
    Read but falls past this stack's own time scale."""
    t0_mjd = mjd_from_iso("2024-01-01T00:00:00")
    r = u.Quantity([100.0, 200.0, 300.0], u.R_sun)
    t = u.Quantity([0.0, 0.0, 0.0], u.rad)
    p = u.Quantity([0.0, 0.0, 0.0], u.rad)
    time = u.Quantity(t0_mjd + np.array([0.0, 1.0, 2.0]) / 24.0, u.day)
    stack = StackDataset(r, t, p, time=time)
    return SnapshotNode(stack, title="ephemeris")


def _build_graph(tmp_path):
    directory = tmp_path / "mas_dir"
    directory.mkdir()
    for seq, scale in enumerate((10.0, 20.0, 30.0, 40.0), start=1):
        write_mas_file(directory / f"br{seq:06d}.h5", scale=scale)

    graph = Graph()
    reader = _directory_reader(directory)
    read = ReadNode()
    read.params.set("method", "all")
    graph.add_node(reader)
    graph.add_node(read)
    graph.connect(reader.id, read.id, "reader")

    snapshot = _ephemeris_snapshot()
    graph.add_node(snapshot)
    stack_slice = StackSliceNode()
    stack_slice.params.set("method", "value")
    graph.add_node(stack_slice)
    graph.connect(snapshot.id, stack_slice.id, "x")

    dt_node = DateTimeNode()
    dt_node.params.set("value", "2024-01-01T01:00:00")
    graph.add_node(dt_node)
    graph.expose_port(reader.id, "time")  # catalog-eligible
    graph.expose_port(stack_slice.id, "time")
    graph.connect(dt_node.id, reader.id, "time")
    graph.connect(dt_node.id, stack_slice.id, "time")

    return graph, read, stack_slice, dt_node


class TestDateTimeControllerSyncsModelAndEphemeris:
    def test_hour_one_position_and_model_slice_agree(self, tmp_path):
        graph, read, stack_slice, dt_node = _build_graph(tmp_path)
        # Warm up: builds both engines and refreshes domains.
        graph.evaluate([read.id, stack_slice.id])
        result = graph.evaluate([read.id, stack_slice.id])
        assert not result.failed and not result.skipped
        model = result.root_payloads[read.id]
        pos = result.root_payloads[stack_slice.id]
        assert model.values["br"].value[0, 0, 0] == pytest.approx(20.0)
        np.testing.assert_allclose(pos.r.value, [200.0])

    def test_moving_the_controller_advances_both(self, tmp_path):
        graph, read, stack_slice, dt_node = _build_graph(tmp_path)
        graph.evaluate([read.id, stack_slice.id])  # warm up
        dt_node.params.set("value", "2024-01-01T02:00:00")
        result = graph.evaluate([read.id, stack_slice.id])
        assert not result.failed and not result.skipped
        model = result.root_payloads[read.id]
        pos = result.root_payloads[stack_slice.id]
        assert model.values["br"].value[0, 0, 0] == pytest.approx(30.0)
        np.testing.assert_allclose(pos.r.value, [300.0])

    def test_controller_past_the_stack_span_clamps_while_the_model_advances(
        self, tmp_path
    ):
        graph, read, stack_slice, dt_node = _build_graph(tmp_path)
        graph.evaluate([read.id, stack_slice.id])  # warm up
        # Hour 3 is a legitimate Read request (the MAS directory has 4
        # sequences, hours 0..3) but past the 3-entry ephemeris stack's
        # own span (hours 0..2) -- Stack Slice clamps to its last
        # entry instead of erroring, while the model read advances
        # normally to the fourth sequence.
        dt_node.params.set("value", "2024-01-01T03:00:00")
        result = graph.evaluate([read.id, stack_slice.id])
        assert not result.failed and not result.skipped
        model = result.root_payloads[read.id]
        pos = result.root_payloads[stack_slice.id]
        assert model.values["br"].value[0, 0, 0] == pytest.approx(40.0)
        np.testing.assert_allclose(pos.r.value, [300.0])  # clamped, unchanged
