"""Golden-graph reproducibility exit check (Rule 7).

End-to-end seam test over the landed base concretes, entirely headless
in ``tmp_path``: build a representative graph, evaluate it, save the
``.pyv`` session, reload, re-evaluate, and compare payloads and
RenderSpecs.  Scenarios:

1. Reader chain — synthetic MAS-like HDF -> MAS File (root generator,
   holding its own path) -> Read (method=index, r window) -> Log ->
   Plot;
2. Tracer chain — Tracer over three MAS File nodes (FakeTracerMP) ->
   Trace Domain -> Plot; edits rerun the trace (no frozen dicts);
3. Dirty-propagation sanity on the reloaded reader graph.

This module re-tests no unit behavior: it guards the *contracts between*
graph, session, generators, materializers, functions, and leaves.
Fixtures follow ``test_reader.py`` (synthetic PSI HDF) and
``test_tracer.py`` (FakeTracerMP monkeypatch).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from _pva.base import FieldLines, GridDataset
from _pva.base import Graph
from _pva.base import NODE_REGISTRY
from _pva.base.nodes.generators import TracerNode
from _pva.base.nodes.readers import MASFileNode
from _pva.base.nodes.materializers import ReadNode, TraceDomainNode
from _pva.base.nodes.leaves import PlotNode, RenderSpec
from _pva.base.session import load_session, save_session
from _pva.tests.helpers import MAS_F as F_MAS
from _pva.tests.helpers import N_POINTS, write_mas_file

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# ---------------------------------------------------------------------------
# Fixtures (synthetic_mas_br / fake_tracer live in conftest.py; only the
# tracer-chain field paths are local to this module)
# ---------------------------------------------------------------------------


@pytest.fixture()
def field_paths(tmp_path: Path) -> dict[str, Path]:
    # The Tracer's ports now wire through a real MAS reader
    # node, which builds its engine (a real metadata read) at
    # evaluate() time -- unlike the old File primitive, an empty file
    # no longer works here.
    out = {}
    for name in ("br", "bt", "bp"):
        path = tmp_path / f"{name}002001.h5"
        write_mas_file(path)
        out[name] = path
    return out


def _mas_reader_node(path: Path) -> MASFileNode:
    node = MASFileNode()
    node.params.set("path", str(path))
    return node


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def _assert_grid_equal(a: GridDataset, b: GridDataset) -> None:
    """Payload equality per Rule 7: values + scales + units."""
    assert isinstance(a, GridDataset) and isinstance(b, GridDataset)
    assert a.shape == b.shape
    assert list(a.values) == list(b.values)
    va, vb = a.component("values"), b.component("values")
    assert va.unit == vb.unit
    np.testing.assert_array_equal(va.value, vb.value)
    for axis in ("r", "t", "p"):
        sa, sb = getattr(a, axis), getattr(b, axis)
        assert sa.unit == sb.unit
        np.testing.assert_array_equal(sa.value, sb.value)


def _assert_fieldlines_equal(a: FieldLines, b: FieldLines) -> None:
    assert isinstance(a, FieldLines) and isinstance(b, FieldLines)
    assert a.n_lines == b.n_lines and a.n_points == b.n_points
    np.testing.assert_array_equal(
        a.component("points").value, b.component("points").value
    )
    assert set(a.values) == set(b.values)
    for name, value in a.values.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(b.values[name]))


def _assert_specs_equal(a: RenderSpec, b: RenderSpec) -> None:
    """RenderSpec equality minus the payload (compared separately)."""
    assert isinstance(a, RenderSpec) and isinstance(b, RenderSpec)
    assert a.node_id == b.node_id  # ids are preserved verbatim
    assert a.call == b.call
    assert dict(a.args) == dict(b.args)
    assert dict(a.passthrough) == dict(b.passthrough)
    assert a.visible == b.visible


def _assert_graphs_equal(orig: Graph, loaded: Graph) -> None:
    """Node ids/types/titles/params and edges equal."""
    assert sorted(n.id for n in orig.nodes()) == sorted(n.id for n in loaded.nodes())
    for node in orig.nodes():
        copy = loaded.node(node.id)
        assert type(copy) is type(node)
        assert copy.title == node.title
        assert copy.params.freeze() == node.params.freeze()

    def edge_key(edge):
        return (edge.src, edge.dst, edge.port, edge.component or "")

    assert sorted(orig.data_edges(), key=edge_key) == sorted(
        loaded.data_edges(), key=edge_key
    )


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _build_reader_graph(synthetic_mas_br: Path):
    """MAS File -> Read (method=index, r window) -> Log -> Plot."""
    graph = Graph()
    reader = _mas_reader_node(synthetic_mas_br)
    read = ReadNode()
    read.params.set("method", "index")
    read.params.set("r_index", (1, 3))
    log = NODE_REGISTRY.get("Log").cls()
    plot = PlotNode()
    for node in (reader, read, log, plot):
        graph.add_node(node)
    graph.connect(reader.id, read.id, "reader")
    graph.connect(read.id, log.id, "x")
    graph.connect(log.id, plot.id, "in")
    return graph, reader, read, log, plot


def _build_array_graph():
    """Arange -> Log: exercises an ArrayNode subtype alongside a
    per-function Unary type in one golden round trip (Log's
    ``array -> array`` output has no Plot-compatible dataset to hand
    downstream, so the chain ends at Log)."""
    graph = Graph()
    arange = NODE_REGISTRY.get("Arange").cls()
    arange.params.set("start", 1.0)
    arange.params.set("stop", 5.0)
    log = NODE_REGISTRY.get("Log").cls()
    for node in (arange, log):
        graph.add_node(node)
    graph.connect(arange.id, log.id, "x")
    return graph, arange, log


def _build_tracer_graph(field_paths: dict[str, Path]):
    """Three Files -> Tracer (cubic_ override) -> Trace Domain (n=4)
    -> Plot."""
    graph = Graph()
    tracer = TracerNode()
    graph.add_node(tracer)
    for name, path in field_paths.items():
        reader = _mas_reader_node(path)
        graph.add_node(reader)
        graph.connect(reader.id, tracer.id, name)
    tracer.params.set("cubic_", True)  # mapfl passthrough on the Tracer
    trace = TraceDomainNode()
    trace.params.set("direction", "forward")
    trace.params.set("n", 4)
    graph.add_node(trace)
    graph.connect(tracer.id, trace.id, "tracer")
    plot = PlotNode()
    graph.add_node(plot)
    graph.connect(trace.id, plot.id, "in")
    return graph, tracer, trace, plot


# ---------------------------------------------------------------------------
# 1. Reader chain round trip
# ---------------------------------------------------------------------------


class TestReaderChainRoundTrip:
    def test_round_trip_reproduces_payloads_and_spec(
        self, synthetic_mas_br: Path, tmp_path: Path
    ) -> None:
        graph, reader, read, log, plot = _build_reader_graph(
            synthetic_mas_br
        )

        first = graph.evaluate([log.id, plot.id])
        assert not first.failed and not first.skipped
        orig_ds = first.root_payloads[log.id]
        orig_spec = first.root_payloads[plot.id]
        # Sanity anchors (not a re-test of the units): sliced window,
        # log applied, 3 free axes -> add_3d_slice.
        assert orig_ds.shape == (3, 4, 5)
        np.testing.assert_array_equal(
            orig_ds.component("values").value, np.log(F_MAS[1:4])
        )
        assert orig_spec.call == "add_3d_slice"
        assert orig_spec.data is orig_ds

        target = save_session(graph, tmp_path / "golden")
        loaded = load_session(target)
        assert loaded.active_camera_id is None

        _assert_graphs_equal(graph, loaded)
        # Loaded nodes start dirty; re-evaluation is the caller's job.
        assert all(node.dirty for node in loaded.nodes())

        second = loaded.evaluate([log.id, plot.id])
        assert not second.failed and not second.skipped
        _assert_grid_equal(orig_ds, second.root_payloads[log.id])
        _assert_specs_equal(orig_spec, second.root_payloads[plot.id])
        _assert_grid_equal(orig_ds, second.root_payloads[plot.id].data)

    def test_resave_after_reload_is_byte_stable(
        self, synthetic_mas_br: Path, tmp_path: Path
    ) -> None:
        graph, _, _, log, plot = _build_reader_graph(synthetic_mas_br)
        graph.evaluate([log.id, plot.id])
        target = save_session(graph, tmp_path / "one")
        loaded = load_session(target)
        loaded.evaluate([log.id, plot.id])
        again = save_session(loaded, tmp_path / "two")
        assert again.read_text(encoding="utf-8") == target.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Tracer + result-node round trip
# ---------------------------------------------------------------------------


class TestTracerRoundTrip:
    def test_round_trip_reruns_the_trace(
        self, fake_tracer, field_paths, tmp_path: Path
    ) -> None:
        graph, tracer, trace, plot = _build_tracer_graph(field_paths)

        first = graph.evaluate([plot.id])
        assert not first.failed and not first.skipped
        orig_spec = first.root_payloads[plot.id]
        orig_lines = orig_spec.data
        assert isinstance(orig_lines, FieldLines)
        assert orig_lines.n_lines == 4
        assert orig_lines.n_points == N_POINTS
        assert orig_spec.call == "add_fieldlines"

        target = save_session(graph, tmp_path / "trace")
        loaded = load_session(target)
        _assert_graphs_equal(graph, loaded)

        # The recipe survived intact: the trace node's own params and
        # the tracer's sparse mapfl override (Rule 7 — reload re-traces).
        copy = loaded.node(trace.id)
        assert isinstance(copy, TraceDomainNode)
        assert copy.params["n"].value == 4
        tracer_copy = loaded.node(tracer.id)
        assert tracer_copy.params.is_changed("cubic_")
        assert tracer_copy.params["cubic_"].value is True

        second = loaded.evaluate([plot.id])
        assert not second.failed and not second.skipped
        spec2 = second.root_payloads[plot.id]
        _assert_fieldlines_equal(orig_lines, spec2.data)
        _assert_specs_equal(orig_spec, spec2)
        # The saved params drove the reloaded engine identically.
        rerun_call = fake_tracer.instances[-1].calls[-1]
        assert rerun_call[0] == "f"
        assert rerun_call[1].shape == (3, 4)
        assert rerun_call[3]["cubic_"] is True

    def test_edits_rerun_the_trace(
        self, fake_tracer, field_paths, tmp_path: Path
    ) -> None:
        # No frozen dicts: a trace-node edit (and a tracer mapfl edit)
        # dirties downstream and the next demanded pass re-traces with
        # the current values.
        graph, tracer, trace, plot = _build_tracer_graph(field_paths)
        first = graph.evaluate([plot.id])
        assert first.root_payloads[plot.id].data.n_lines == 4

        trace.params.set("n", 2)
        assert trace.dirty and graph.node(plot.id).dirty
        assert not tracer.dirty
        second = graph.evaluate([plot.id])
        assert second.root_payloads[plot.id].data.n_lines == 2

        tracer.params.set("dsmult_", 2.0)
        assert tracer.dirty and trace.dirty and graph.node(plot.id).dirty
        third = graph.evaluate([plot.id])
        assert not third.failed
        last_call = fake_tracer.instances[-1].calls[-1]
        assert last_call[1].shape == (3, 2)  # the edited n survived
        assert last_call[3]["dsmult_"] == 2.0
        assert last_call[3]["cubic_"] is True


# ---------------------------------------------------------------------------
# 3. Dirty propagation after reload
# ---------------------------------------------------------------------------


class TestReloadDirtyPropagation:
    def test_slice_edit_dirties_through_to_plot(
        self, synthetic_mas_br: Path, tmp_path: Path
    ) -> None:
        graph, reader, read, log, plot = _build_reader_graph(synthetic_mas_br)
        graph.evaluate([plot.id])
        target = save_session(graph, tmp_path / "golden")
        loaded = load_session(target)

        clean = loaded.evaluate([plot.id])
        assert not clean.failed
        assert not loaded.node(plot.id).dirty

        # A window edit dirties the materializer and walks downstream
        # through Log to the Plot node; the reader (an ancestor) stays
        # clean.
        loaded.node(read.id).params.set("r_index", (1, 2))
        assert not loaded.node(reader.id).dirty
        assert loaded.node(read.id).dirty
        assert loaded.node(log.id).dirty
        assert loaded.node(plot.id).dirty

        redo = loaded.evaluate([plot.id])
        assert not redo.failed and not redo.skipped
        spec = redo.root_payloads[plot.id]
        assert spec.data.shape == (2, 4, 5)  # the smaller window
        assert spec.call == "add_3d_slice"
        np.testing.assert_array_equal(
            spec.data.component("values").value, np.log(F_MAS[1:3])
        )
        assert not loaded.node(plot.id).dirty


# ---------------------------------------------------------------------------
# 4. Per-function / per-constructor split round trip
# ---------------------------------------------------------------------------


class TestArraySourceRoundTrip:
    """Arange (a per-constructor ArrayNode subtype) -> Log (a
    per-function UnaryFunctionNode subtype) -> Plot: guards the
    split's own Rule 7 contract, alongside the reader chain's Log
    coverage above."""

    def test_round_trip_reproduces_payload(self, tmp_path: Path) -> None:
        graph, arange, log = _build_array_graph()

        first = graph.evaluate([log.id])
        assert not first.failed and not first.skipped
        orig = first.root_payloads[log.id]
        np.testing.assert_allclose(orig.quantity.value, np.log([1.0, 2.0, 3.0, 4.0]))

        target = save_session(graph, tmp_path / "array_golden")
        loaded = load_session(target)
        _assert_graphs_equal(graph, loaded)
        assert type(loaded.node(arange.id)) is type(arange)
        assert type(loaded.node(log.id)) is type(log)

        second = loaded.evaluate([log.id])
        assert not second.failed and not second.skipped
        reloaded = second.root_payloads[log.id]
        assert reloaded.quantity.unit == orig.quantity.unit
        np.testing.assert_array_equal(reloaded.quantity.value, orig.quantity.value)


# ---------------------------------------------------------------------------
# 5. Plotter round trip (SCHEMA § Plotter): a wired Plot renders only
# once connected to a Plotter's "scene" port; the wiring, the main
# Plotter id, and the reproduced RenderSpec must all survive save/load.
# ---------------------------------------------------------------------------


class TestPlotterRoundTrip:
    def test_round_trip_reproduces_the_render_spec(
        self, synthetic_mas_br: Path, tmp_path: Path
    ) -> None:
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph, reader, read, log, plot = _build_reader_graph(
            synthetic_mas_br
        )
        plotter = XYZPlotterNode()
        graph.add_node(plotter)
        graph.connect(plot.id, plotter.id, "scene")
        graph.main_plotter_id = plotter.id

        first = graph.evaluate([log.id, plot.id])
        assert not first.failed and not first.skipped
        orig_spec = first.root_payloads[plot.id]
        assert orig_spec.call == "add_3d_slice"

        target = save_session(graph, tmp_path / "golden_plotter")
        doc_text = target.read_text(encoding="utf-8")
        assert f"plotter: {plotter.id}" in doc_text
        loaded = load_session(target)

        _assert_graphs_equal(graph, loaded)
        assert loaded.main_plotter_id == plotter.id
        (scene_edge,) = [e for e in loaded.data_edges() if e.port == "scene"]
        assert scene_edge.src == plot.id and scene_edge.dst == plotter.id

        second = loaded.evaluate([log.id, plot.id])
        assert not second.failed and not second.skipped
        _assert_specs_equal(orig_spec, second.root_payloads[plot.id])
