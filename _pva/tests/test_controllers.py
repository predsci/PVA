"""Tests for the controllers layer.

Headless by construction: every scheduling decision lives in plain
classes (:class:`EvaluationScheduler`, the controllers) exercised
synchronously — no QThread, no event loop.  Qt appears only as plain
QObject construction and direct-connection signal emission, which this
environment supports without a live QApplication.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u

from _pva.base.engines.abc import Engine
from _pva.base import FieldLines
from _pva.base import EvaluationError, TopologyError, ValidationError
from _pva.base import DataEdge, Graph, PassResult
from _pva.base.nodes.abc import (
    FunctionNode,
    GeneratorNode,
    Kind,
    Port,
    PrimitiveNode,
)
from _pva.base.nodes.materializers import (
    ReadNode,
    SpacecraftReadNode,
    TraceDomainNode,
    launch_points_from,
)
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.nodes.sonification import SpeakerNode
from _pva.base.arming import plotter_chords
from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base.nodes.holders import (
    PickMeshHolder,
    PickPointHolder,
    TrackCameraHolder,
)
from _pva.base.nodes.plotter import PlotterNode, RTPPlotterNode, XYZPlotterNode
from _pva.base.nodes.generators import SpacecraftNode, TracerNode, VectorFieldNode
from _pva.base.dataset import StackDataset
from _pva.base.picking import MeshPick, PickHits
from _pva.base.nodes.readers import MASFileNode
from _pva.base.nodes.leaves import (
    CameraNode,
    CameraSpec,
    CsvExporterNode,
    HdfExporterNode,
    PlotNode,
    RenderSpec,
)
from _pva.base.nodes.constructors import GridScalarNode
from _pva.base.nodes.functions.conditionals import ApplyNode
from _pva.base.nodes.primitives import ManualArrayNode
from _pva.base.nodes.primitives import NumberNode
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base.paths import pva_home
from _pva.base.settings import Settings
import _pva.controllers.dispatch as dispatch_mod
import _pva.controllers.uinput as uinput_mod
import _pva.controllers.worker as worker_mod
from _pva.base.templates import (
    Template,
    TemplateEdge,
    TemplateGroup,
    TemplateNode,
    TemplateNote,
    load_template,
    stock_groups,
    template_from_graph,
)
from _pva.base import Array
from _pva.base import NODE_REGISTRY
from _pva.controllers import (
    Controller,
    EvaluationScheduler,
    EvaluationWorker,
    FeedbackRelay,
    GraphEditingController,
    PassDispatch,
    SessionController,
    UInputController,
    ViewportController,
    ViewportLike,
)
from _pva.controllers.viewport import scene_plotters
from _pva.models import (
    ComponentSummary,
    GraphModel,
    LogRecord,
    MetricsModel,
    ParameterSetModel,
    PayloadSummary,
    TerminalModel,
)
from _pva.tests.helpers import (
    DatasetSource,
    PickViewport,
    RecordingViewport,
    StubEngine,
    StubGenerator,
    make_grid,
    write_mas_file,
)
from _pva.tests.helpers import ArraySource as _BaseArraySource
from _pva.tests.helpers import StubPlot as _BaseStubPlot


# ---------------------------------------------------------------------------
# Stubs (patterned on tests/test_graph.py / test_models.py)
# ---------------------------------------------------------------------------


class ArraySource(_BaseArraySource):
    """``[] -> primitive(array)``: a 3-element float array; counts."""

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def evaluate(self, inputs: dict[str, object]) -> Array:
        self.count += 1
        return super().evaluate(inputs)


class ValueNode(PrimitiveNode):
    """``[] -> primitive(number)``: a plain numeric source."""

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("p", ParamKind.FLOAT, 0.0),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> float:
        return float(self.params["p"].value)


class FileSource(PrimitiveNode):
    """``[] -> primitive(file)`` (Rule 2 test fodder)."""

    def output_kind(self) -> Kind:
        return Kind("primitive", "file")

    def evaluate(self, inputs: dict[str, object]) -> str:
        return "path"


class TapNode(FunctionNode):
    """Unary passthrough with an evaluate hook and a failure switch."""

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        self.fail = False
        self.on_evaluate = None
        super().__init__(title)

    def declare_ports(self):
        return (Port("x", (Kind("primitive", "array"), Kind("dataset"))),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        if self.on_evaluate is not None:
            self.on_evaluate()
        if self.fail:
            raise EvaluationError("tap failure", node_id=self.id)
        return inputs["x"]


class NumberOnlyNode(TapNode):
    """A tap whose single port takes only ``primitive(number)``."""

    def declare_ports(self):
        return (Port("x", (Kind("primitive", "number"),)),)


class MultiFn(FunctionNode):
    """``[xs: primitive*] -> primitive(number)``: unlimited fan-in
    (the Plotter's ``scene`` port shape) -- test fodder for
    ``_apply_component_selection``'s multi-port guard."""

    def declare_ports(self):
        return (Port("xs", (Kind("primitive"),), multi=True),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("xs")


class MultiDatasetFn(FunctionNode):
    """``[a: dataset*] -> primitive(number)``: an unlimited fan-in sink
    over datasets -- test fodder for two component edges landing on
    the same (multi) port, each with a distinct ``DataEdge.
    component``."""

    def declare_ports(self):
        return (Port("a", (Kind("dataset"),), multi=True),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("a")


class FloatParamNode(FunctionNode):
    """``[] -> primitive(number)``: a FunctionNode with one FLOAT param
    -- grows an auto drive port (SCHEMA § parameter ports, unlike
    ``ValueNode``'s ``PrimitiveNode`` base, which never does)."""

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("p", ParamKind.FLOAT, 0.0),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> float:
        return float(self.params["p"].value)


class StubPlot(_BaseStubPlot):
    """A PlotNode accepting primitives; evaluates to a plain spec."""

    def evaluate(self, inputs: dict[str, object]) -> dict:
        return {"node": self.id, "payload": inputs.get("in")}


class SpecPlot(_BaseStubPlot):
    """A PlotNode that evaluates to a real RenderSpec."""

    def evaluate(self, inputs: dict[str, object]) -> RenderSpec:
        return RenderSpec(node_id=self.id, call="add_2d_slice", data=None)


class InterruptibleEngine(StubEngine):
    supports_interrupt = True

    def __init__(self) -> None:
        super().__init__()
        self.interrupted = False

    def interrupt(self) -> None:
        self.interrupted = True


class InterruptGen(GeneratorNode):
    """A generator whose evaluate can trigger a mid-pass supersede."""

    def __init__(self, title: str | None = None) -> None:
        self.during = None
        super().__init__(title)

    def build_engine(self) -> Engine:
        return InterruptibleEngine()

    def output_kind(self) -> Kind:
        return Kind("generator", "tracer")

    def evaluate(self, inputs: dict[str, object]) -> Engine:
        engine = self.engine
        if self.during is not None:
            self.during()
        return engine


class IdentityGen(GeneratorNode):
    """A generator with one identity (upstream generator) port; counts
    engine builds."""

    def __init__(self, title: str | None = None) -> None:
        self.builds = 0
        super().__init__(title)

    def declare_ports(self):
        return (Port("src", (Kind("generator"),), optional=True),)

    def build_engine(self) -> Engine:
        self.builds += 1
        return StubEngine()

    def output_kind(self) -> Kind:
        return Kind("generator", "tracer")

    def evaluate(self, inputs: dict[str, object]) -> Engine:
        return self.engine


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class Rig:
    """One graph + models + scheduler + worker + dispatch, with
    recording hooks.

    The scheduler reports only plain data; a real
    :class:`EvaluationWorker` + :class:`PassDispatch` pair applies it to
    the real models below, exactly as production does -- pre-start,
    every connection resolves direct (same thread), so
    ``rig.scheduler.request_pass()`` still runs synchronously and
    ``rig.model`` / ``rig.terminal`` / ``rig.metrics`` observe the
    result immediately, with no extra plumbing at test call sites.
    """

    def __init__(self, *, timer_factory=None) -> None:
        self.graph = Graph()
        self.model = GraphModel(self.graph)
        self.model.subscribe()
        self.terminal = TerminalModel()
        self.metrics = MetricsModel(self.graph)
        self.commits: list[tuple[int, object]] = []
        self.results: list[tuple[PassResult, tuple[int, ...]]] = []
        self.scheduler = EvaluationScheduler(
            self.graph,
            commit=lambda rid, payload: self.commits.append((rid, payload)),
        )
        self.scheduler.on_pass_completed = lambda result, roots: self.results.append(
            (result, roots)
        )
        self.worker = EvaluationWorker(self.scheduler)
        self.dispatch = PassDispatch(
            self.worker,
            graph_model=self.model,
            terminal_model=self.terminal,
            metrics_model=self.metrics,
            timer_factory=timer_factory,
        )

    def add(self, *nodes):
        return [self.model.add_node(node) for node in nodes]

    def errors(self) -> list[LogRecord]:
        return [r for r in self.terminal.records() if r.severity == "error"]

    def badge(self, node_id: int) -> str:
        return self.model.node_model(node_id).badge


@pytest.fixture()
def rig() -> Rig:
    return Rig()


def plot_chain(rig: Rig, *, hidden: bool = False):
    """src -> tap -> plot -> plotter; returns the three pipeline nodes
    (the Plotter is wired but not returned -- a Plot only counts as a
    demand root once wired into one, SCHEMA § Plotter)."""
    src, tap, plot, plotter = ArraySource(), TapNode(), StubPlot(), XYZPlotterNode()
    rig.add(src, tap, plot, plotter)
    rig.model.connect(src.id, tap.id, "x")
    rig.model.connect(tap.id, plot.id, "in")
    rig.model.connect(plot.id, plotter.id, "scene")
    if hidden:
        plot.params.set("show", False)
    return src, tap, plot


# ---------------------------------------------------------------------------
# 5.0 — the error boundary
# ---------------------------------------------------------------------------


class TestGuard:
    def test_success_returns_result(self, rig: Rig) -> None:
        controller = Controller(rig.model, rig.terminal)
        assert controller.guard(lambda: 42) == (True, 42)
        assert not rig.terminal.records()

    def test_pva_error_routed_to_terminal(self, rig: Rig) -> None:
        (src,) = rig.add(ArraySource())
        controller = Controller(rig.model, rig.terminal)

        def boom():
            raise ValidationError("bad input")

        assert controller.guard(boom, node_id=src, context="edit") == (False, None)
        (record,) = rig.errors()
        assert record.node_id == src
        assert record.title == "ArraySource"
        assert record.message == "edit: bad input"

    def test_evaluation_error_node_id_used(self, rig: Rig) -> None:
        controller = Controller(rig.model, rig.terminal)

        def boom():
            raise EvaluationError("engine died", node_id=7)

        controller.guard(boom)
        assert rig.errors()[0].node_id == 7

    def test_non_pva_error_propagates(self, rig: Rig) -> None:
        controller = Controller(rig.model, rig.terminal)
        with pytest.raises(RuntimeError):
            controller.guard(lambda: (_ for _ in ()).throw(RuntimeError("bug")))

    def test_log_warning_appends_a_warning_record(self, rig: Rig) -> None:
        (src,) = rig.add(ArraySource())
        controller = Controller(rig.model, rig.terminal)
        controller.log("warning", "heads up", node_id=src)
        (record,) = rig.terminal.records()
        assert record.severity == "warning"
        assert record.node_id == src
        assert record.message == "heads up"

    def test_no_terminal_is_silent(self) -> None:
        controller = Controller()

        def boom():
            raise ValidationError("bad")

        assert controller.guard(boom) == (False, None)  # no crash without a sink


# ---------------------------------------------------------------------------
# 5.1 — demand roots
# ---------------------------------------------------------------------------


class TestDemandRoots:
    def test_visible_plot_is_root_hidden_is_not(self, rig: Rig) -> None:
        _, _, shown = plot_chain(rig)
        _, _, hidden = plot_chain(rig, hidden=True)
        roots = rig.scheduler.demand_roots()
        assert shown.id in roots
        assert hidden.id not in roots

    def test_camera_roots(self, rig: Rig) -> None:
        src = ArraySource()
        plotter = XYZPlotterNode()
        connected = CameraNode()
        unconnected = CameraNode()
        unwired = CameraNode()
        inactive = CameraNode()
        rig.add(src, plotter, connected, unconnected, unwired, inactive)
        rig.model.base.expose_port(connected.id, "pos")  # catalog-eligible
        rig.model.base.expose_port(unwired.id, "pos")
        rig.model.connect(src.id, connected.id, "pos")
        rig.model.connect(src.id, unwired.id, "pos")
        rig.model.connect(connected.id, plotter.id, "scene")
        rig.model.connect(unconnected.id, plotter.id, "scene")
        connected.params.set("active", True)
        unconnected.params.set("active", True)
        unwired.params.set("active", True)
        roots = rig.scheduler.demand_roots()
        assert connected.id in roots
        assert unconnected.id not in roots  # active but no connected ports
        assert unwired.id not in roots  # active + connected but no Plotter
        assert inactive.id not in roots

    def test_speaker_roots(self, rig: Rig, sonification) -> None:
        from _pva.base.audio import AudioSignal

        snap = SnapshotNode(AudioSignal(np.zeros(100), 8000))
        speaker = SpeakerNode()
        off = SpeakerNode()
        unwired = SpeakerNode()
        rig.add(snap, speaker, off, unwired)
        rig.model.connect(snap.id, speaker.id, "x")
        rig.model.connect(snap.id, off.id, "x")
        off.params.set("active", False)
        roots = rig.scheduler.demand_roots()
        assert speaker.id in roots  # no Plotter anywhere in the graph
        assert off.id not in roots
        assert unwired.id not in roots  # nothing to play yet

    def test_speaker_is_not_a_root_without_the_feature(self, rig: Rig) -> None:
        from _pva.base.audio import AudioSignal

        snap = SnapshotNode(AudioSignal(np.zeros(100), 8000))
        speaker = SpeakerNode()
        rig.add(snap, speaker)
        rig.model.connect(snap.id, speaker.id, "x")
        assert speaker.id not in rig.scheduler.demand_roots()

    def test_auto_exporter_roots(self, rig: Rig) -> None:
        src, on, unwired, off = (
            ArraySource(),
            CsvExporterNode(),
            CsvExporterNode(),
            CsvExporterNode(),
        )
        rig.add(src, on, unwired, off)
        rig.model.connect(src.id, on.id, "x")
        rig.model.connect(src.id, off.id, "x")
        on.params.set("auto", True)
        unwired.params.set("auto", True)
        roots = rig.scheduler.demand_roots()
        assert on.id in roots and src.id in roots
        assert roots.index(on.id) < roots.index(src.id)
        assert unwired.id not in roots
        assert off.id not in roots

    def test_evaluate_now_one_shot_consumed(self, rig: Rig) -> None:
        src, _, plot = plot_chain(rig)
        seen: list[list[int]] = []
        rig.scheduler._evaluate_override = lambda roots, cancel=None, on_payload=None, on_node_start=None: (
            seen.append(list(roots)),
            PassResult(),
        )[1]
        rig.scheduler.evaluate_now(src.id)
        rig.scheduler.request_pass()
        assert seen[0] == [plot.id, src.id]  # one-shot appended
        assert seen[1] == [plot.id]  # and consumed after one pass


# ---------------------------------------------------------------------------
# 5.1 — passes: coalescing, supersede, interrupt, application
# ---------------------------------------------------------------------------


class TestSchedulerPasses:
    def test_clean_pass_commits_and_cleans(self, rig: Rig) -> None:
        src, tap, plot = plot_chain(rig)
        rig.scheduler.request_pass()
        assert [rid for rid, _ in rig.commits] == [plot.id]
        assert rig.commits[0][1]["node"] == plot.id
        for nid in (src.id, tap.id, plot.id):
            assert rig.badge(nid) == "clean"
        result, roots = rig.results[0]
        assert result.evaluated == [src.id, tap.id, plot.id]
        assert roots == (plot.id,)

    def test_coalescing_n_requests_one_queued_pass(self, rig: Rig) -> None:
        _, tap, _ = plot_chain(rig)

        def trigger_five():  # one-shot: five triggers arrive mid-pass
            tap.on_evaluate = None
            for _ in range(5):
                rig.scheduler.request_pass()

        tap.on_evaluate = trigger_five
        rig.scheduler.request_pass()
        # Five mid-pass triggers absorb into one queued pass: 2 total.
        assert len(rig.results) == 2
        assert rig.results[0][0].canceled is True
        assert rig.results[1][0].canceled is False

    def test_supersede_commits_completed_roots(self, rig: Rig) -> None:
        srcA, tapA, plotA = plot_chain(rig)
        srcB, tapB, plotB = plot_chain(rig)

        def trigger_once():
            tapB.on_evaluate = None
            rig.scheduler.request_pass()

        tapB.on_evaluate = trigger_once
        rig.scheduler.request_pass()
        first, _ = rig.results[0]
        assert first.canceled is True
        assert plotA.id in first.root_payloads  # completed before the cancel
        assert plotB.id not in first.root_payloads
        committed = [rid for rid, _ in rig.commits]
        assert committed[0] == plotA.id  # superseded pass still committed it
        assert committed.count(plotB.id) == 1  # the queued pass caught up
        assert rig.badge(plotB.id) == "clean"

    def test_mark_supersede_leaves_plot_pending(self, rig: Rig) -> None:
        srcA, tapA, plotA = plot_chain(rig)
        srcB, tapB, plotB = plot_chain(rig)
        tapB.on_evaluate = rig.scheduler.mark_supersede
        rig.scheduler.request_pass()
        tapB.on_evaluate = None
        assert len(rig.results) == 1  # no queued pass: flag-only supersede
        assert rig.results[0][0].canceled is True
        assert [rid for rid, _ in rig.commits] == [plotA.id]
        assert rig.badge(plotB.id) == "pending"  # actor awaits recommit
        assert plotB.dirty is True

    def test_supersede_interrupts_identity_dirty_engine(self, rig: Rig) -> None:
        # A mid-pass identity edit (repointed file): the engine is
        # scheduled for dispose-and-rebuild, so the kill costs nothing.
        gen = InterruptGen()
        rig.add(gen)

        def edit_identity_mid_pass() -> None:
            gen.mark_identity_dirty()
            rig.scheduler.mark_supersede()

        gen.during = edit_identity_mid_pass
        rig.scheduler.evaluate_now(gen.id)
        engine = gen._engine
        assert isinstance(engine, InterruptibleEngine)
        assert engine.interrupted is True

    def test_supersede_spares_live_engine(self, rig: Rig) -> None:
        # A mid-pass non-identity edit (materializer / mapfl params):
        # the subprocess stays alive; the stale call runs to completion
        # and the fresh pass reuses the live engine.
        gen = InterruptGen()
        rig.add(gen)
        gen.during = rig.scheduler.mark_supersede
        rig.scheduler.evaluate_now(gen.id)
        engine = gen._engine
        assert isinstance(engine, InterruptibleEngine)
        assert engine.interrupted is False
        assert engine.built is True

    def test_pending_marks_during_evaluation(self, rig: Rig) -> None:
        src, tap, plot = plot_chain(rig)
        observed: list[str] = []
        src_evaluate = src.evaluate

        def spy(inputs):
            observed.append(rig.badge(plot.id))
            return src_evaluate(inputs)

        src.evaluate = spy  # instance attribute shadows the method
        rig.scheduler.request_pass()
        assert observed == ["pending"]  # dirty demanded node, marked at start
        assert rig.badge(plot.id) == "clean"  # cleared on completion

    def test_failure_applied_to_models_terminal_metrics(self, rig: Rig) -> None:
        src, tap, plot = plot_chain(rig)
        tap.fail = True
        rig.scheduler.request_pass()
        (record,) = rig.errors()
        assert record.node_id == tap.id
        assert record.title == tap.title
        assert "tap failure" in record.message
        assert rig.badge(tap.id) == "error"
        assert rig.badge(plot.id) == "pending"  # visible root, uncommitted
        snapshot = rig.metrics.snapshot()
        assert snapshot["failed"] == 1
        assert snapshot["skipped"] == 1
        assert src.id in snapshot["timings"]
        assert rig.commits == []

    def test_retry_next_pass_recovers(self, rig: Rig) -> None:
        src, tap, plot = plot_chain(rig)
        tap.fail = True
        rig.scheduler.request_pass()
        tap.fail = False
        rig.graph.mark_dirty(tap.id)  # a re-dirty (edit) clears the error
        rig.scheduler.request_pass()
        assert rig.badge(tap.id) == "clean"
        assert [rid for rid, _ in rig.commits] == [plot.id]

    def test_no_roots_no_pass(self, rig: Rig) -> None:
        plot_chain(rig, hidden=True)
        rig.scheduler.request_pass()
        assert rig.results == []
        assert rig.commits == []

    def test_stuck_pending_clears_on_next_commit(self, rig: Rig) -> None:
        """The stuck-pending regression, scheduler-level: a superseded
        pass that never reaches the visible Plot root's evaluate leaves
        it re-marked ``'pending'``; the *next* pass that actually
        commits the root clears the mark (the settle-every-touched-node
        invariant) -- the user's exact "pick while a slice is visible"
        loop."""
        src, tap, plot = plot_chain(rig)
        # Warm-up pass: the bug needs the Plot CLEAN AND UNCACHED at
        # the recovering pass's start -- a dirty plot would land in
        # ``marked`` and be cleared by the pre-existing loop, never
        # exercising the per-root settle.
        rig.scheduler.request_pass()
        assert not plot.dirty and not plot.has_cache
        states: list[tuple[int, str]] = []
        _prev_on_state = rig.scheduler.on_node_state  # chain, don't replace

        def _record(nid: int, action: str) -> None:
            _prev_on_state(nid, action)
            states.append((nid, action))

        rig.scheduler.on_node_state = _record
        rig.commits.clear()

        # Pass 1: canceled before the root ever reaches root_payloads
        # (the double already accepts on_payload=None).
        rig.scheduler._evaluate_override = lambda roots, cancel=None, on_payload=None, on_node_start=None: (
            PassResult(canceled=True)
        )
        rig.scheduler.request_pass()
        assert rig.model.node_model(plot.id).runtime_state == "pending"
        assert (plot.id, "pending") in states

        # Pass 2: a normal evaluate commits the root.
        rig.scheduler._evaluate_override = None
        states.clear()
        rig.scheduler.request_pass()
        assert rig.model.node_model(plot.id).runtime_state is None
        assert (plot.id, "clear") in states
        assert rig.badge(plot.id) == "clean"
        assert [rid for rid, _ in rig.commits] == [plot.id]

    def test_failed_root_clears_pending_override(self, rig: Rig) -> None:
        """A previously re-marked visible Plot root that then fails on
        its own evaluate shows its error badge, not a stale pending
        override -- clearing is what lets error win
        (``NodeModel._derive_badge``)."""
        src, tap, plot = plot_chain(rig)
        # Same precondition as the stuck-pending test: clean, uncached.
        rig.scheduler.request_pass()
        assert not plot.dirty and not plot.has_cache
        rig.scheduler._evaluate_override = lambda roots, cancel=None, on_payload=None, on_node_start=None: (
            PassResult(canceled=True)
        )
        rig.scheduler.request_pass()
        assert rig.badge(plot.id) == "pending"

        rig.scheduler._evaluate_override = None

        def boom(inputs):
            raise EvaluationError("plot failure", node_id=plot.id)

        plot.evaluate = boom  # instance attribute shadows the method
        rig.scheduler.request_pass()
        assert rig.model.node_model(plot.id).runtime_state is None
        assert rig.badge(plot.id) == "error"


# ---------------------------------------------------------------------------
# Coalescing: a replayed dirty-walk request sequence, generation-stamped,
# and evaluate_many's N-roots-one-pass batching.
# ---------------------------------------------------------------------------


class TestCoalescing:
    def test_replayed_dirty_walk_requests_collapse_to_one_pass(self, rig: Rig) -> None:
        """One edit's dirty walk fires ``request_pass`` once per
        downstream node (4, for a 4-node chain).  ``PassDispatch``'s
        frame latch stamps every request in one batch with the same
        generation before it ever reaches the worker; replaying that
        here (4 requests, one generation) collapses to exactly one
        pass."""
        plot_chain(rig)
        rig.scheduler.request_pass()  # settle to clean/uncached
        rig.results.clear()
        for _ in range(4):
            rig.scheduler.request_pass(generation=1)
        assert len(rig.results) == 1

    def test_request_at_or_before_the_last_pass_start_is_skipped(
        self, rig: Rig
    ) -> None:
        plot_chain(rig)
        rig.scheduler.request_pass(generation=1)
        assert len(rig.results) == 1
        rig.scheduler.request_pass(generation=1)  # already covered
        assert len(rig.results) == 1
        rig.scheduler.request_pass(generation=2)  # a newer batch always runs
        assert len(rig.results) == 2

    def test_generation_none_is_never_deduped(self, rig: Rig) -> None:
        """Every caller but ``PassDispatch`` omits ``generation`` --
        always runs (``evaluate_now`` / ``evaluate_many``, mid-pass
        supersede, every other headless test call site in this
        module)."""
        plot_chain(rig)
        rig.scheduler.request_pass(generation=1)
        assert len(rig.results) == 1
        rig.scheduler.request_pass()
        assert len(rig.results) == 2


class TestEvaluateMany:
    def test_one_pass_with_n_one_shot_roots(self, rig: Rig) -> None:
        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        rig.scheduler.evaluate_many([a.id, b.id, c.id])
        assert len(rig.results) == 1
        result, roots = rig.results[0]
        assert set(roots) == {a.id, b.id, c.id}
        assert set(result.evaluated) == {a.id, b.id, c.id}


class TestPassDispatchFrameLatch:
    """``PassDispatch.request_pass`` arms a ``QTimer`` only once
    ``EvaluationWorker.started`` is True (headless tests never start
    the worker thread, so every other test in this module exercises
    the direct-emit branch instead -- this class monkeypatches both
    seams to reach the latch itself)."""

    def test_n_calls_in_one_tick_fire_the_trigger_signal_once(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End-to-end: one edit's dirty walk calling ``request_pass``
        once per downstream node, replayed through the real latch --
        firing the one armed tick runs exactly one pass, not just one
        emitted trigger signal."""
        plot_chain(rig)
        monkeypatch.setattr(type(rig.worker), "started", property(lambda self: True))
        fired: list[int] = []
        rig.dispatch._passRequested.connect(fired.append)
        callbacks: list = []
        monkeypatch.setattr(
            "_pva.controllers.dispatch.QTimer.singleShot",
            lambda ms, cb: callbacks.append(cb),
        )
        for _ in range(4):
            rig.dispatch.request_pass()
        assert len(callbacks) == 1  # only the first call armed the timer
        assert fired == []  # not fired until the timer callback runs
        callbacks[0]()
        assert fired == [1]  # one emit, generation 1
        assert len(rig.results) == 1  # and exactly one pass ran

    def test_a_second_tick_arms_again(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(type(rig.worker), "started", property(lambda self: True))
        fired: list[int] = []
        rig.dispatch._passRequested.connect(fired.append)
        callbacks: list = []
        monkeypatch.setattr(
            "_pva.controllers.dispatch.QTimer.singleShot",
            lambda ms, cb: callbacks.append(cb),
        )
        rig.dispatch.request_pass()
        callbacks.pop()()
        rig.dispatch.request_pass()
        assert len(callbacks) == 1
        callbacks.pop()()
        assert fired == [1, 2]

    def test_supersede_runs_once_per_latched_tick_not_per_call(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One dirty walk (N calls in one tick) interrupts an executing
        pass exactly once, not N times."""
        monkeypatch.setattr(type(rig.worker), "started", property(lambda self: True))
        supersedes: list[None] = []
        monkeypatch.setattr(rig.worker, "supersede", lambda: supersedes.append(None))
        monkeypatch.setattr(
            "_pva.controllers.dispatch.QTimer.singleShot",
            lambda ms, cb: None,
        )
        for _ in range(4):
            rig.dispatch.request_pass()
        assert len(supersedes) == 1


# ---------------------------------------------------------------------------
# FeedbackRelay (controllers/feedback.py) -- canvas evaluation feedback
# and nested-payload-box orchestration, injected with fake ducks.
# ---------------------------------------------------------------------------


class FakeFeedbackState:
    def __init__(self) -> None:
        self.active: int | None = None


class FakeFeedback:
    """Records every call ``FeedbackRelay`` makes; ``state.active``
    mirrors the real :class:`~_pva.views.canvas.feedback.
    FeedbackStateMachine`'s one-slot "currently animating" field."""

    def __init__(self) -> None:
        self.state = FakeFeedbackState()
        self.dirtied: list[int] = []
        self.failed: list[int] = []
        self.began: list[int] = []
        self.completed: list[int] = []

    def node_dirtied(self, node_id: int) -> None:
        self.dirtied.append(node_id)

    def fail_node(self, node_id: int) -> None:
        self.failed.append(node_id)

    def begin_node(self, node_id: int) -> None:
        self.began.append(node_id)
        self.state.active = node_id

    def complete_node(self, node_id: int) -> None:
        self.completed.append(node_id)
        if self.state.active == node_id:
            self.state.active = None


class FakeGraph:
    def __init__(self, ids) -> None:
        self._ids = set(ids)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._ids


class FakeScene:
    """``graph_model.base`` is a bare ``__contains__`` graph -- the
    payload-box refresh only ever needs membership, never node
    lookups, when every evaluated id already has a ``summaries``
    entry."""

    def __init__(self, in_graph_ids) -> None:
        self.graph_model = type("_GM", (), {"base": FakeGraph(in_graph_ids)})()
        self.payloads: list[tuple[int, object]] = []
        self.missing_item_ids: set[int] = set()

    def node_item(self, node_id: int) -> object | None:
        return None if node_id in self.missing_item_ids else object()

    def set_node_payload(self, node_id: int, summary: object) -> None:
        self.payloads.append((node_id, summary))


class TestFeedbackRelay:
    def test_pass_completed_fails_nodes(self) -> None:
        feedback = FakeFeedback()
        scene = FakeScene(in_graph_ids=())
        relay = FeedbackRelay(scene, feedback)
        result = PassResult(failed={7: "boom", 8: "bang"})
        relay.pass_completed(result, (7, 8))
        assert feedback.failed == [7, 8]

    def test_pass_completed_does_not_replay_evaluated_nodes(self) -> None:
        feedback = FakeFeedback()
        relay = FeedbackRelay(FakeScene(in_graph_ids=()), feedback)
        relay.pass_completed(PassResult(evaluated=[1, 2, 3]), (1, 2, 3))
        assert feedback.began == []  # the per-node "started" feed owns this
        assert feedback.completed == []

    def test_pass_completed_completes_the_active_node(self) -> None:
        feedback = FakeFeedback()
        feedback.state.active = 42
        relay = FeedbackRelay(FakeScene(in_graph_ids=()), feedback)
        relay.pass_completed(PassResult(evaluated=[41, 42]), ())
        assert feedback.completed == [42]

    def test_pass_completed_without_an_active_node_completes_nothing(self) -> None:
        feedback = FakeFeedback()
        relay = FeedbackRelay(FakeScene(in_graph_ids=()), feedback)
        relay.pass_completed(PassResult(), ())
        assert feedback.completed == []

    def test_node_state_started_begins_each_node(self) -> None:
        feedback = FakeFeedback()
        relay = FeedbackRelay(FakeScene(in_graph_ids=()), feedback)
        relay.node_state(5, "started")
        relay.node_state(6, "started")  # per-node hand-off: no idle gate
        assert feedback.began == [5, 6]

    def test_node_state_ignores_pending_and_other_actions(self) -> None:
        feedback = FakeFeedback()
        relay = FeedbackRelay(FakeScene(in_graph_ids=()), feedback)
        relay.node_state(5, "pending")
        relay.node_state(5, "clear")
        assert feedback.began == []

    def test_node_dirtied_forwards_to_feedback(self) -> None:
        feedback = FakeFeedback()
        relay = FeedbackRelay(FakeScene(in_graph_ids=()), feedback)
        relay.node_dirtied(3)
        assert feedback.dirtied == [3]

    def test_payload_boxes_fed_for_in_graph_ids_only(self) -> None:
        feedback = FakeFeedback()
        scene = FakeScene(in_graph_ids=(1,))  # 2 is evaluated but gone
        relay = FeedbackRelay(scene, feedback)
        result = PassResult(
            evaluated=[1, 2], summaries={1: "summary-1", 2: "summary-2"}
        )
        relay.pass_completed(result, (1, 2))
        assert scene.payloads == [(1, "summary-1")]


# ---------------------------------------------------------------------------
# The worker touches no model; PassDispatch is the only applier.
# ---------------------------------------------------------------------------


class TestWorkerTouchesNoModel:
    def test_scheduler_holds_no_model_reference(self, rig: Rig) -> None:
        """Structurally: the scheduler holds no reference to any model
        type at all -- everything it reports through its hooks is
        plain data (ints, strings, ``PassResult``, ``LogRecord``,
        ``Graph``)."""
        for value in vars(rig.scheduler).values():
            assert not isinstance(value, (GraphModel, MetricsModel, TerminalModel))

    def test_node_model_state_methods_called_only_from_pass_dispatch(
        self, rig: Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dynamically: wrap ``NodeModel.set_runtime_state`` (the
        ``'pending'`` mark every real pass installs) and record the
        calling function's name -- it is always
        ``PassDispatch._relay_state``, never anything inside the
        scheduler."""
        import inspect

        from _pva.models.node import NodeModel

        original = NodeModel.set_runtime_state
        callers: set[str] = set()

        def wrapper(self, *args, **kwargs):
            callers.add(inspect.currentframe().f_back.f_code.co_name)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(NodeModel, "set_runtime_state", wrapper)
        plot_chain(rig)
        rig.scheduler.request_pass()
        assert callers == {"_relay_state"}


# ---------------------------------------------------------------------------
# Rebind through the worker's queued slot, then a pass on the new
# graph (PassDispatch.rebind).
# ---------------------------------------------------------------------------


class TestRebindThroughDispatch:
    def test_rebind_then_pass_targets_the_new_graph(self, rig: Rig) -> None:
        plot_chain(rig)
        rig.scheduler.request_pass()
        assert len(rig.results) == 1

        fresh_graph = Graph()
        fresh_model = GraphModel(fresh_graph)
        fresh_model.subscribe()
        rig.dispatch.rebind(fresh_graph, fresh_model)
        assert rig.scheduler.graph is fresh_graph
        assert rig.dispatch.graph_model is fresh_model

        src, tap, plot, plotter = ArraySource(), TapNode(), StubPlot(), XYZPlotterNode()
        for node in (src, tap, plot, plotter):
            fresh_model.add_node(node)
        fresh_model.connect(src.id, tap.id, "x")
        fresh_model.connect(tap.id, plot.id, "in")
        fresh_model.connect(plot.id, plotter.id, "scene")

        rig.results.clear()
        rig.scheduler.request_pass()
        assert len(rig.results) == 1
        result, roots = rig.results[0]
        assert roots == (plot.id,)
        assert fresh_model.node_model(plot.id).badge == "clean"


# ---------------------------------------------------------------------------
# Slow-computation terminal warning (PassDispatch._arm_slow_timer): a
# 'started' node state arms a single-shot timer for that node, read
# live from evaluation.slow_warning; 'clear' / 'refresh' for it and
# pass completion cancel it.
# ---------------------------------------------------------------------------


class FakeTimer:
    """A recording double for the ``QTimer`` seam: records the
    started interval and exposes :meth:`fire` to run the connected
    slot manually, without a real Qt event loop."""

    def __init__(self) -> None:
        self.interval: int | None = None
        self.running = False
        self._slot = None

    def setParent(self, parent) -> None:  # noqa: N802 (Qt naming)
        pass

    def setSingleShot(self, value: bool) -> None:  # noqa: N802
        pass

    @property
    def timeout(self) -> FakeTimer:
        return self

    def connect(self, slot) -> None:
        self._slot = slot

    def start(self, ms: int) -> None:
        self.interval = ms
        self.running = True

    def stop(self) -> None:
        self.running = False

    def fire(self) -> None:
        if self.running and self._slot is not None:
            self.running = False
            self._slot()


class TestSlowNodeWarning:
    """The worker reports ``'started'`` when a node begins computing;
    the dispatch arms one per-node single-shot timer (a later node's
    start replaces it) and, if it fires, logs one ``warning`` naming
    that node."""

    def _rig_with_settings(self, **overrides) -> tuple[Rig, list[FakeTimer]]:
        timers: list[FakeTimer] = []

        def factory() -> FakeTimer:
            timer = FakeTimer()
            timers.append(timer)
            return timer

        rig = Rig(timer_factory=factory)
        settings = Settings()
        for key, value in overrides.items():
            settings.set(key, value)
        self._settings = settings
        return rig, timers

    def _patched(self, monkeypatch, **overrides):
        rig, timers = self._rig_with_settings(**overrides)
        monkeypatch.setattr(dispatch_mod, "get_settings", lambda: self._settings)
        return rig, timers

    def test_started_arms_a_timer_at_the_threshold(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        (nid,) = rig.add(ArraySource())
        rig.dispatch._relay_state(nid, "started")
        assert len(timers) == 1
        assert timers[0].interval == 3000
        assert timers[0].running is True

    def test_started_sets_the_evaluating_runtime_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, _timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        (nid,) = rig.add(ArraySource())
        rig.dispatch._relay_state(nid, "started")
        assert rig.model.node_model(nid).runtime_state == "evaluating"
        rig.dispatch._relay_state(nid, "clear")
        assert rig.model.node_model(nid).runtime_state is None

    def test_a_second_started_replaces_the_first_timer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        first, second = rig.add(ArraySource(), ArraySource())
        rig.dispatch._relay_state(first, "started")
        rig.dispatch._relay_state(second, "started")
        assert len(timers) == 2
        assert timers[0].running is False
        assert timers[1].running is True

    def test_firing_logs_one_warning_naming_the_node(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        _a, b = rig.add(ArraySource(), ArraySource())
        rig.model.node_model(b).title = "Slow Reader"
        rig.dispatch._relay_state(b, "started")
        timers[0].fire()
        (record,) = rig.terminal.records()
        assert record.severity == "warning"
        assert record.node_id == b
        assert record.title == "Slow Reader"
        assert "Slow Reader" in record.message
        assert "still computing after 3 s" in record.message
        assert "may take a moment" in record.message
        assert "tracer times out" not in record.message

    def test_a_fired_timer_does_not_refire(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        (nid,) = rig.add(ArraySource())
        rig.dispatch._relay_state(nid, "started")
        timers[0].fire()
        timers[0].fire()
        assert len(rig.terminal.records()) == 1
        assert len(timers) == 1

    def test_trace_node_message_carries_the_tracer_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(
            monkeypatch, **{"evaluation.slow_warning": 3.0, "tracer.timeout": 45.0}
        )
        (nid,) = rig.add(TracerNode())
        rig.dispatch._relay_state(nid, "started")
        timers[0].fire()
        assert "the tracer times out after 45 s" in rig.terminal.records()[0].message

    @pytest.mark.parametrize("action", ["clear", "refresh"])
    def test_clear_or_refresh_of_the_armed_node_cancels_the_timer(
        self, monkeypatch: pytest.MonkeyPatch, action: str
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        a, b = rig.add(ArraySource(), ArraySource())
        rig.dispatch._relay_state(b, "started")
        rig.dispatch._relay_state(a, action)  # another node: timer stays
        assert timers[0].running is True
        rig.dispatch._relay_state(b, action)
        assert timers[0].running is False
        timers[0].fire()
        assert rig.terminal.records() == ()

    def test_pass_completion_cancels_the_timer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 3.0})
        (nid,) = rig.add(ArraySource())
        rig.dispatch._relay_state(nid, "started")
        rig.dispatch._relay_pass(PassResult(), ())
        assert timers[0].running is False
        timers[0].fire()
        assert rig.terminal.records() == ()

    def test_threshold_zero_arms_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig, timers = self._patched(monkeypatch, **{"evaluation.slow_warning": 0.0})
        (nid,) = rig.add(ArraySource())
        rig.dispatch._relay_state(nid, "started")
        assert timers == []
        assert rig.model.node_model(nid).runtime_state == "evaluating"

    def test_scheduler_reports_started_for_every_computing_node(
        self, rig: Rig
    ) -> None:
        src, tap, plot = plot_chain(rig)
        states: list[tuple[int, str]] = []
        previous = rig.scheduler.on_node_state

        def record(nid: int, action: str) -> None:
            previous(nid, action)
            states.append((nid, action))

        rig.scheduler.on_node_state = record
        rig.scheduler.request_pass()
        started = [nid for nid, action in states if action == "started"]
        assert started == [src.id, tap.id, plot.id]
        first_started = states.index((src.id, "started"))
        assert all(
            states.index((nid, "pending")) < first_started
            for nid in (src.id, tap.id, plot.id)
        )


class TestQuietPortWiring:
    def test_edge_hooks_refresh_the_visible_ports(self, rig: Rig) -> None:
        from _pva.base.nodes.leaves import PlotNode
        from _pva.base.nodes.primitives import ManualArrayNode

        editing = GraphEditingController(rig.model, rig.terminal)
        editing.attach()
        plot_id = rig.model.add_node(PlotNode())
        src_id = rig.model.add_node(ManualArrayNode())
        node_model = rig.model.node_model(plot_id)
        fired: list[int] = []
        node_model.portsChanged.connect(lambda: fired.append(1))
        assert node_model.visible_inputs() == ("in",)
        rig.graph.connect(src_id, plot_id, "colors")
        editing._on_edge_added(rig.graph.producers(plot_id)[0])
        assert node_model.visible_inputs() == ("in", "colors")
        assert len(fired) == 1
        edge = rig.graph.disconnect(plot_id, "colors")
        editing._on_edge_removed(edge)
        assert node_model.visible_inputs() == ("in",)
        assert len(fired) == 2

    def test_unpinning_a_connected_quiet_port_disconnects_first(
        self, rig: Rig
    ) -> None:
        from _pva.base.nodes.leaves import PlotNode
        from _pva.base.nodes.primitives import ManualArrayNode

        editing = GraphEditingController(rig.model, rig.terminal)
        editing.attach()
        plot_id = rig.model.add_node(PlotNode())
        src_id = rig.model.add_node(ManualArrayNode())
        assert editing.set_port_exposed(plot_id, "colors", True) is True
        rig.graph.connect(src_id, plot_id, "colors")
        assert editing.set_port_exposed(plot_id, "colors", False) is True
        assert rig.graph.producers(plot_id) == []
        assert not rig.graph.node(plot_id).is_exposed("colors")


class TestDeepCopyBusyGuard:
    def test_clean_uncached_deep_copy_refused_while_busy(self, rig: Rig) -> None:
        editing = GraphEditingController(rig.model, rig.terminal, is_busy=lambda: True)
        editing.attach()
        (sid,) = rig.add(ArraySource())
        rig.graph.evaluate([sid])  # auto policy, fan-out 0: clean, uncached
        src = rig.graph.node(sid)
        assert not src.dirty and not src.has_cache
        assert editing.duplicate_deep(sid) is None
        assert any("evaluation in progress" in r.message for r in rig.errors())

    def test_clean_uncached_deep_copy_succeeds_when_idle(self, rig: Rig) -> None:
        editing = GraphEditingController(rig.model, rig.terminal, is_busy=lambda: False)
        editing.attach()
        (sid,) = rig.add(ArraySource())
        rig.graph.evaluate([sid])
        assert editing.duplicate_deep(sid) is not None


# ---------------------------------------------------------------------------
# set_force_cache -- the card's cache-override radio (display/retention-
# only; the busy gate mirrors TestDeepCopyBusyGuard's is_busy precedent).
# ---------------------------------------------------------------------------


class TestSetForceCache:
    def test_toggle_on_returns_true_and_does_not_dirty(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        rig.graph.evaluate([sid])
        node = rig.graph.node(sid)
        assert not node.dirty
        assert editing.set_force_cache(sid, True) is True
        assert node.cache_policy == "always"
        assert not node.dirty  # display/retention-only, never dirties

    def test_pinned_node_rejected_with_error_log_no_raise(self, rig: Rig) -> None:
        editing = GraphEditingController(rig.model, rig.terminal)
        editing.attach()
        snap = SnapshotNode(Array(np.arange(3.0)))
        sid = rig.model.add_node(snap)
        assert editing.set_force_cache(sid, False) is False
        assert any("cache policy" in r.message for r in rig.errors())

    def test_turning_off_clears_cache_when_idle(self, rig: Rig) -> None:
        editing = GraphEditingController(rig.model, rig.terminal, is_busy=lambda: False)
        editing.attach()
        (sid,) = rig.add(ArraySource())
        node = rig.graph.node(sid)
        node.cache_policy = "always"
        rig.graph.evaluate([sid])
        assert node.has_cache
        assert editing.set_force_cache(sid, False) is True
        assert node.cache_policy == "auto"
        assert not node.has_cache  # fan-out 0, fast eval: no trigger holds

    def test_turning_off_leaves_cache_while_busy(self, rig: Rig) -> None:
        editing = GraphEditingController(rig.model, rig.terminal, is_busy=lambda: True)
        editing.attach()
        (sid,) = rig.add(ArraySource())
        node = rig.graph.node(sid)
        node.cache_policy = "always"
        rig.graph.evaluate([sid])
        assert node.has_cache
        assert editing.set_force_cache(sid, False) is True
        assert node.cache_policy == "auto"
        assert node.has_cache  # busy: eager drop skipped (known edge)


# ---------------------------------------------------------------------------
# validate_connect's reason strings equal check_connect's own.
# ---------------------------------------------------------------------------


class TestCheckConnectParity:
    def test_validate_connect_reason_matches_check_connect(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b, tap = ArraySource(), ArraySource(), TapNode()
        rig.add(a, b, tap)
        rig.model.connect(a.id, tap.id, "x")
        ok, reason = editing.validate_connect(b.id, tap.id, "x")
        assert not ok
        try:
            rig.graph.check_connect(b.id, tap.id, "x")
        except TopologyError as exc:
            expected = str(exc)
        else:  # pragma: no cover - the drop must be illegal for this test
            raise AssertionError("expected check_connect to raise")
        assert reason == expected


# ---------------------------------------------------------------------------
# Spacecraft Read warnings routed to the terminal (surface note, Phase 2c).
# ---------------------------------------------------------------------------


class WarningNode(FunctionNode):
    """Stand-in for SpacecraftReadNode: exposes
    ``last_warnings`` after ``evaluate`` (the scheduler duck-types
    it -- see ``_pva.controllers.worker.EvaluationScheduler._apply``)."""

    def __init__(self, title: str | None = None) -> None:
        self.last_warnings: tuple[str, ...] = ()
        super().__init__(title)

    def declare_ports(self):
        return (Port("x", (Kind("primitive"), Kind("dataset"))),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.last_warnings = ("clamped t0 to the data window's start",)
        return inputs["x"]


class TestFetchWarnings:
    def test_evaluated_fetch_node_warnings_routed_to_terminal(self, rig: Rig) -> None:
        src, warn = ArraySource(), WarningNode()
        rig.add(src, warn)
        rig.model.connect(src.id, warn.id, "x")
        rig.scheduler.evaluate_now(warn.id)
        warnings = [r for r in rig.terminal.records() if r.severity == "warning"]
        assert any("clamped t0" in r.message and r.node_id == warn.id for r in warnings)


class NoteNode(FunctionNode):
    """Stand-in for a directory-set reader: reports the file it "read"
    through ``last_time_step`` (read duck-typed by the
    scheduler)."""

    def __init__(self, title: str | None = None) -> None:
        from _pva.base.timeaxis import TimeStepNote

        self.sequence = 2045
        self.last_time_step = None
        self._note_type = TimeStepNote
        super().__init__(title)

    def declare_ports(self):
        return (Port("x", (Kind("primitive"), Kind("dataset"))),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        note = self._note_type(
            files=(f"br{self.sequence:06d}.h5",),
            sequence=self.sequence,
            iso="2024-03-29T14:00:00",
        )
        self.last_time_step = note
        return inputs["x"]


class FilesNode(FunctionNode):
    """Stand-in for a file-reading node: reports its files through the
    duck-typed ``used_files`` (read by the scheduler)."""

    def __init__(self, title: str | None = None, *, fail: bool = False) -> None:
        self._fail_files = fail
        super().__init__(title)

    def declare_ports(self):
        return (Port("x", (Kind("primitive"), Kind("dataset"))),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs["x"]

    def used_files(self):
        if self._fail_files:
            raise RuntimeError("boom")
        return [("file", "/data/br000001.h5")]


class TestFilesInUse:
    def test_files_ride_the_pass_result_into_the_metrics_snapshot(
        self, rig: Rig
    ) -> None:
        src, node = ArraySource(), FilesNode()
        rig.add(src, node)
        rig.model.connect(src.id, node.id, "x")
        rig.scheduler.evaluate_now(node.id)
        result, _ = rig.results[-1]
        assert result.files[node.id] == (("file", "/data/br000001.h5"),)
        assert src.id not in result.files  # no used_files hook
        rig.metrics.set_selection(node.id)
        assert rig.metrics.snapshot()["selected_files"] == (
            ("file", "/data/br000001.h5"),
        )

    def test_a_raising_hook_logs_an_error_and_is_omitted(self, rig: Rig) -> None:
        src, node = ArraySource(), FilesNode(fail=True)
        rig.add(src, node)
        rig.model.connect(src.id, node.id, "x")
        rig.scheduler.evaluate_now(node.id)
        result, _ = rig.results[-1]
        assert node.id not in result.files
        assert node.id in result.summaries  # the summary is unaffected
        assert any("files in use failed" in r.message for r in rig.errors())


class TestTimeStepFeedback:
    def test_collect_appends_time_step_to_caption(self, rig: Rig) -> None:
        src, node = ArraySource(), NoteNode()
        rig.add(src, node)
        rig.model.connect(src.id, node.id, "x")
        rig.scheduler.evaluate_now(node.id)
        result, _ = rig.results[-1]
        summary = result.summaries[node.id]
        assert summary.caption.endswith(" \u00b7 #2045")


# ---------------------------------------------------------------------------
# 5.1 — pass-result summaries (evaluation-time payload descriptions)
# ---------------------------------------------------------------------------


class TestPassSummaries:
    def test_evaluated_uncached_intermediate_and_nondata_root(self, rig: Rig) -> None:
        # The user's exact bug shape: an evaluated, uncached, non-root
        # intermediate node (a cheap single-consumer Slice feeding one
        # Plot) must still get a real payload description; the Plot's
        # non-data RenderSpec-like payload summarizes to None.
        src, tap, plot = plot_chain(rig)
        tap.cache_policy = "never"
        rig.scheduler.request_pass()
        result, _ = rig.results[-1]
        assert not tap.has_cache
        assert isinstance(result.summaries[tap.id], PayloadSummary)
        assert result.summaries[tap.id].kind == "array"
        assert plot.id in result.summaries
        assert result.summaries[plot.id] is None

    def test_cache_hit_pass_omits_ids_from_summaries(self, rig: Rig) -> None:
        # A node whose fan-out triggers auto caching drops out of
        # ``evaluated`` (and therefore ``summaries``) on the pass after
        # it caches -- a cache hit never calls the payload observer.
        src = ArraySource()
        tap1, tap2 = TapNode(), TapNode()
        plot1, plot2 = StubPlot(), StubPlot()
        plotter = XYZPlotterNode()
        rig.add(src, tap1, tap2, plot1, plot2, plotter)
        rig.model.connect(src.id, tap1.id, "x")
        rig.model.connect(src.id, tap2.id, "x")
        rig.model.connect(tap1.id, plot1.id, "in")
        rig.model.connect(tap2.id, plot2.id, "in")
        rig.model.connect(plot1.id, plotter.id, "scene")
        rig.model.connect(plot2.id, plotter.id, "scene")
        rig.scheduler.request_pass()
        first, _ = rig.results[-1]
        assert src.id in first.summaries
        assert src.has_cache  # fan-out 2 triggers auto caching

        rig.scheduler.request_pass()
        second, _ = rig.results[-1]
        assert src.id not in second.evaluated
        assert src.id not in second.summaries


# ---------------------------------------------------------------------------
# 5.1 — materializer flow (end-to-end: Tracer generator + fake subprocess)
# ---------------------------------------------------------------------------


def tracer_rig(rig: Rig, tmp_path: Path) -> TracerNode:
    tracer = TracerNode()
    rig.add(tracer)
    for name in ("br", "bt", "bp"):
        path = tmp_path / f"{name}002001.h5"
        write_mas_file(path)
        reader = MASFileNode()
        reader.params.set("path", str(path))
        rig.model.add_node(reader)
        rig.model.connect(reader.id, tracer.id, name)
    return tracer


class TestMaterializerFlow:
    def test_trace_runs_on_demand(self, rig: Rig, tmp_path: Path, fake_tracer) -> None:
        tracer = tracer_rig(rig, tmp_path)
        trace = TraceDomainNode()
        rig.model.add_node(trace)
        rig.model.connect(tracer.id, trace.id, "tracer")
        trace.params.set("n", 4)
        rig.scheduler.evaluate_now(trace.id)
        result, roots = rig.results[-1]
        assert roots == (trace.id,)
        payload = result.root_payloads[trace.id]
        assert isinstance(payload, FieldLines)
        assert payload.n_lines == 4
        assert rig.badge(trace.id) == "clean"
        assert not trace.dirty

    def test_mapfl_edit_dirties_and_reruns_the_trace(
        self, rig: Rig, tmp_path: Path, fake_tracer
    ) -> None:
        tracer = tracer_rig(rig, tmp_path)
        trace = TraceDomainNode()
        rig.model.add_node(trace)
        rig.model.connect(tracer.id, trace.id, "tracer")
        trace.params.set("n", 4)
        rig.scheduler.evaluate_now(trace.id)
        tracer.params.set("cubic_", True)  # a mapfl edit dirties downstream
        assert trace.dirty
        rig.scheduler.evaluate_now(trace.id)
        (inst,) = fake_tracer.instances
        assert inst.calls[-1][3]["cubic_"] is True
        assert len(fake_tracer.instances) == 1  # no subprocess restart

    def test_failed_trace_marks_error(
        self, rig: Rig, tmp_path: Path, fake_tracer
    ) -> None:
        tracer = tracer_rig(rig, tmp_path)
        trace = TraceDomainNode()
        rig.model.add_node(trace)
        rig.model.connect(tracer.id, trace.id, "tracer")
        trace.params.set("n", 4)
        rig.scheduler.evaluate_now(trace.id)  # builds the engine
        fake_tracer.instances[-1].fail_next = True
        rig.graph.mark_dirty(trace.id)
        rig.scheduler.evaluate_now(trace.id)
        assert rig.badge(trace.id) == "error"
        assert any("fortran says no" in r.message for r in rig.errors())


# ---------------------------------------------------------------------------
# 5.1 — export flow
# ---------------------------------------------------------------------------


class TestExportFlow:
    def test_export_pulls_and_writes_csv(self, rig: Rig, tmp_path: Path) -> None:
        src, exporter = ArraySource(), CsvExporterNode()
        rig.add(src, exporter)
        rig.model.connect(src.id, exporter.id, "x")
        target = tmp_path / "out.csv"
        exporter.params.set("destination", "browse")
        exporter.params.set("directory", str(tmp_path))
        exporter.params.set("filename", "out")
        completed: list[tuple[int, tuple[str, ...]]] = []
        rig.scheduler.on_export_completed = lambda nid, paths: completed.append(
            (nid, paths)
        )
        written = rig.scheduler.run_export(exporter.id)
        assert written == str(target)
        assert completed == [(exporter.id, (str(target),))]
        with target.open() as handle:
            rows = list(csv.reader(handle))
        assert rows[0] == ["values"]
        assert [float(r[0]) for r in rows[1:]] == [1.0, 2.0, 3.0]
        assert src.count == 1  # the one-shot root pulled the input
        infos = [r for r in rig.terminal.records() if r.severity == "info"]
        assert any(str(target) in r.message for r in infos)

    def test_export_failure_logged(self, rig: Rig) -> None:
        exporter = CsvExporterNode()
        rig.add(exporter)
        # browse with a blank directory -> EvaluationError from perform_export
        exporter.params.set("destination", "browse")
        completed: list[object] = []
        rig.scheduler.on_export_completed = lambda nid, paths: completed.append(nid)
        assert rig.scheduler.run_export(exporter.id) is None
        assert "directory is blank" in rig.errors()[0].message
        assert completed == []

    def test_export_aborts_on_unavailable_input(self, rig: Rig) -> None:
        src, tap, exporter = ArraySource(), TapNode(), CsvExporterNode()
        rig.add(src, tap, exporter)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.connect(tap.id, exporter.id, "x")
        tap.fail = True
        exporter.params.set("destination", "browse")
        exporter.params.set("directory", "/tmp")
        exporter.params.set("filename", "never")
        assert rig.scheduler.run_export(exporter.id) is None
        assert any("export aborted" in r.message for r in rig.errors())


class TestAutoExport:
    def _setup(self, rig: Rig, tmp_path: Path, *, tap: bool = False):
        src, exporter = ArraySource(), CsvExporterNode()
        nodes = [src, exporter]
        middle = None
        if tap:
            middle = TapNode()
            nodes.append(middle)
        rig.add(*nodes)
        if middle is not None:
            rig.model.connect(src.id, middle.id, "x")
            rig.model.connect(middle.id, exporter.id, "x")
        else:
            rig.model.connect(src.id, exporter.id, "x")
        exporter.params.set("destination", "browse")
        exporter.params.set("directory", str(tmp_path))
        exporter.params.set("filename", "out")
        exporter.params.set("auto", True)
        completed: list[tuple[int, tuple[str, ...]]] = []
        rig.scheduler.on_export_completed = lambda nid, paths: completed.append(
            (nid, paths)
        )
        return src, exporter, middle, completed

    def test_first_pass_writes_and_logs(self, rig: Rig, tmp_path: Path) -> None:
        src, exporter, _, completed = self._setup(rig, tmp_path)
        rig.scheduler.request_pass()
        target = tmp_path / "out.csv"
        assert target.exists()
        assert completed == [(exporter.id, (str(target),))]
        infos = [r for r in rig.terminal.records() if r.severity == "info"]
        assert any(str(target) in r.message for r in infos)
        assert src.count == 1

    def test_unwritable_folder_logs_an_error_and_the_pass_completes(
        self, rig: Rig, tmp_path: Path
    ) -> None:
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        _, exporter, _, completed = self._setup(rig, tmp_path)
        exporter.params.set("directory", str(blocker / "deeper"))
        rig.scheduler.request_pass()
        assert completed == []
        errors = [r for r in rig.terminal.records() if r.severity == "error"]
        assert any(r.message.startswith("export: ") for r in errors)

    def test_unwritable_folder_through_run_export(
        self, rig: Rig, tmp_path: Path
    ) -> None:
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        _, exporter, _, completed = self._setup(rig, tmp_path)
        exporter.params.set("auto", False)
        exporter.params.set("directory", str(blocker / "deeper"))
        assert rig.scheduler.run_export(exporter.id) is None
        assert completed == []
        errors = [r for r in rig.terminal.records() if r.severity == "error"]
        assert any(r.message.startswith("export: ") for r in errors)

    def test_clean_pass_writes_nothing(self, rig: Rig, tmp_path: Path) -> None:
        _, _, _, completed = self._setup(rig, tmp_path)
        rig.scheduler.request_pass()
        target = tmp_path / "out.csv"
        stamp = target.stat().st_mtime_ns
        content = target.read_bytes()
        rig.scheduler.request_pass()
        assert len(completed) == 1
        assert target.stat().st_mtime_ns == stamp
        assert target.read_bytes() == content

    def test_run_with_nothing_dirty_writes_nothing(
        self, rig: Rig, tmp_path: Path
    ) -> None:
        _, _, _, completed = self._setup(rig, tmp_path)
        rig.scheduler.request_pass()
        rig.scheduler.request_pass()
        rig.scheduler.request_pass()
        assert len(completed) == 1

    def test_upstream_dirty_rewrites(self, rig: Rig, tmp_path: Path) -> None:
        src, _, _, completed = self._setup(rig, tmp_path)
        rig.scheduler.request_pass()
        rig.model.base.mark_dirty(src.id)
        rig.scheduler.request_pass()
        assert len(completed) == 2

    def test_own_edit_rewrites_under_the_new_name(
        self, rig: Rig, tmp_path: Path
    ) -> None:
        _, exporter, _, completed = self._setup(rig, tmp_path)
        rig.scheduler.request_pass()
        exporter.params.set("filename", "renamed")
        rig.scheduler.request_pass()
        assert (tmp_path / "renamed.csv").exists()
        assert len(completed) == 2

    def test_manual_press_writes_once_with_auto_on(
        self, rig: Rig, tmp_path: Path
    ) -> None:
        _, exporter, _, completed = self._setup(rig, tmp_path)
        assert exporter.dirty
        rig.scheduler.run_export(exporter.id)
        assert len(completed) == 1

    def test_failed_input_logs_and_skips(self, rig: Rig, tmp_path: Path) -> None:
        _, exporter, tap, completed = self._setup(rig, tmp_path, tap=True)
        tap.fail = True
        rig.scheduler.request_pass()
        assert not (tmp_path / "out.csv").exists()
        assert completed == []
        assert not any("auto export" in r.message for r in rig.errors())

    def test_auto_off_is_the_old_behavior(self, rig: Rig, tmp_path: Path) -> None:
        _, exporter, _, completed = self._setup(rig, tmp_path)
        exporter.params.set("auto", False)
        rig.scheduler.request_pass()
        assert not (tmp_path / "out.csv").exists()
        assert completed == []
        assert rig.scheduler.run_export(exporter.id) == str(tmp_path / "out.csv")
        assert len(completed) == 1

    def test_protected_source_is_refused(
        self, rig: Rig, synthetic_mas_br: Path
    ) -> None:
        reader, read = MASFileNode(), ReadNode()
        reader.params.set("path", str(synthetic_mas_br))
        exporter = HdfExporterNode()
        exporter.params.set("destination", "browse")
        exporter.params.set("directory", str(synthetic_mas_br.parent))
        exporter.params.set("filename", synthetic_mas_br.stem)
        exporter.params.set("separate_files", False)
        exporter.params.set("auto", True)
        rig.add(reader, read, exporter)
        rig.model.connect(reader.id, read.id, "reader")
        rig.model.connect(read.id, exporter.id, "x")
        before = synthetic_mas_br.read_bytes()
        completed: list[object] = []
        rig.scheduler.on_export_completed = lambda nid, paths: completed.append(nid)

        rig.scheduler.request_pass()

        messages = [r.message for r in rig.errors()]
        assert any(
            "refusing to overwrite" in m and reader.title in m for m in messages
        )
        assert completed == []
        assert synthetic_mas_br.read_bytes() == before


class _BrGridSource(PrimitiveNode):
    """``[] -> dataset(grid)``: a small ``br`` grid, unrelated to any file."""

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return make_grid(3, 4, 5, names=["br"])


class TestExportInvalidatesReaders:
    def _hdf_exporter(self, folder: Path, filename: str) -> HdfExporterNode:
        exporter = HdfExporterNode()
        exporter.params.set("destination", "browse")
        exporter.params.set("directory", str(folder))
        exporter.params.set("filename", filename)
        exporter.params.set("separate_files", False)
        return exporter

    def test_export_over_an_open_reader_marks_it_dirty(
        self, rig: Rig, synthetic_mas_br: Path
    ) -> None:
        reader, read = MASFileNode(), ReadNode()
        reader.params.set("path", str(synthetic_mas_br))
        src, exporter = _BrGridSource(), self._hdf_exporter(
            synthetic_mas_br.parent, synthetic_mas_br.stem
        )
        rig.add(reader, read, src, exporter)
        rig.model.connect(reader.id, read.id, "reader")
        rig.model.connect(src.id, exporter.id, "x")
        rig.scheduler.evaluate_now(read.id)
        old = rig.results[-1][0].root_payloads[read.id]
        assert not reader.dirty and not read.dirty
        assert reader.used_files()  # the engine is built, the handle open

        written = rig.scheduler.run_export(exporter.id)

        assert written == str(synthetic_mas_br)
        assert reader.dirty and reader.identity_dirty
        assert read.dirty
        infos = [r.message for r in rig.terminal.records() if r.severity == "info"]
        assert any("will re-read" in m and reader.title in m for m in infos)

        rig.scheduler.evaluate_now(read.id)
        new = rig.results[-1][0].root_payloads[read.id]
        assert not read.dirty
        np.testing.assert_allclose(
            new.values["br"].value, make_grid(3, 4, 5, names=["br"]).values["br"].value
        )
        assert new.values["br"].value.shape != old.values["br"].value.shape

    def test_self_overwrite_is_refused(
        self, rig: Rig, synthetic_mas_br: Path
    ) -> None:
        reader, read = MASFileNode(), ReadNode()
        reader.params.set("path", str(synthetic_mas_br))
        exporter = self._hdf_exporter(synthetic_mas_br.parent, synthetic_mas_br.stem)
        rig.add(reader, read, exporter)
        rig.model.connect(reader.id, read.id, "reader")
        rig.model.connect(read.id, exporter.id, "x")
        before = synthetic_mas_br.read_bytes()

        assert rig.scheduler.run_export(exporter.id) is None

        messages = [r.message for r in rig.errors()]
        assert any(
            "refusing to overwrite" in m and reader.title in m for m in messages
        )
        assert synthetic_mas_br.read_bytes() == before
        assert not list(synthetic_mas_br.parent.glob(".*.partial"))
        assert not reader.dirty


# ---------------------------------------------------------------------------
# 5.1 — the thin QObject wrapper
# ---------------------------------------------------------------------------


class TestEvaluationWorker:
    def test_signals_republish_scheduler_hooks(self, rig: Rig) -> None:
        _, _, plot = plot_chain(rig)
        worker = rig.worker  # constructed once by Rig -- see below
        commits: list[tuple[int, object]] = []
        passes: list[object] = []
        states: list[tuple[int, str]] = []
        worker.commitReady.connect(lambda rid, payload: commits.append((rid, payload)))
        worker.passCompleted.connect(
            lambda result, roots: passes.append((result, roots))
        )
        worker.nodeStateChanged.connect(
            lambda nid, action: states.append((nid, action))
        )
        worker.requestPass()
        assert [rid for rid, _ in commits] == [plot.id]
        assert len(passes) == 1
        assert states  # runtime marks / refreshes reported
        assert rig.commits  # the pre-existing hook still fired (chained)

    def test_no_action_surface_remains(self, rig: Rig) -> None:
        # The ACTION press machinery is gone from the worker seam.
        worker = rig.worker
        assert not hasattr(worker, "runAction")
        assert not hasattr(worker, "resultSpawned")
        assert not hasattr(rig.scheduler, "run_action")

    def test_second_worker_over_same_scheduler_asserts(self, rig: Rig) -> None:
        """Hook chaining is not idempotent, so a scheduler admits at
        most one worker."""
        with pytest.raises(AssertionError):
            EvaluationWorker(rig.scheduler)


# ---------------------------------------------------------------------------
# 5.2 — editing
# ---------------------------------------------------------------------------


@pytest.fixture()
def editing(rig: Rig) -> GraphEditingController:
    controller = GraphEditingController(rig.model, rig.terminal, rig.metrics)
    controller.attach()
    return controller


class TestEditingAddNode:
    def test_add_registered_type_with_cascade(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        first = editing.add_node("Number")
        second = editing.add_node("Number")
        assert isinstance(rig.graph.node(first), NumberNode)
        assert rig.graph.node(first).position != rig.graph.node(second).position

    def test_unknown_type_rejected(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.add_node("NoSuchNode") is None
        assert "unknown node type" in rig.errors()[0].message

    def test_snapshot_type_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.add_node("Snapshot") is None
        assert "Deep Copy" in rig.errors()[0].message

    def test_explicit_position_honored(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        node_id = editing.add_node("Number", position=(5.0, 7.0))
        assert rig.graph.node(node_id).position == (5.0, 7.0)

    def test_add_selects_the_fresh_node(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # The pane shows the new node's parameters immediately —
        # essential for port-less nodes (a primitive) whose card gives
        # no other reason to click it.
        node_id = editing.add_node("Number")
        assert rig.model.selection == (node_id,)
        assert editing.current_params is not None
        assert [r.name for r in editing.current_params.rows()] == [
            "value",
            "unit",
        ]

    def test_add_node_applies_injected_default_port_sides(self, rig: Rig) -> None:
        """``app.build_core`` injects ``APP["new_node_
        input_side"]``/``["new_node_output_side"]`` as constructor
        params (``editing.py`` never imports ``views.style`` directly,
        mirroring the ``cascade_step``/``holder_offset`` precedent) —
        a fresh Add-menu node picks them up."""
        controller = GraphEditingController(
            rig.model,
            rig.terminal,
            rig.metrics,
            new_node_input_side="top",
            new_node_output_side="bottom",
        )
        controller.attach()
        node_id = controller.add_node("Number")
        node = rig.graph.node(node_id)
        assert node.input_side == "top"
        assert node.output_side == "bottom"

    def test_add_node_invalid_default_port_sides_warns_and_falls_back(
        self, rig: Rig
    ) -> None:
        """An invalid injected default (a corrupted stylesheet
        override) falls back to the node's own constructor defaults
        (``"left"``/``"right"``) with a ``warnings.warn`` instead of
        failing the add."""
        controller = GraphEditingController(
            rig.model,
            rig.terminal,
            rig.metrics,
            new_node_input_side="diagonal",
            new_node_output_side="right",
        )
        controller.attach()
        with pytest.warns(UserWarning, match="invalid"):
            node_id = controller.add_node("Number")
        node = rig.graph.node(node_id)
        assert node.input_side == "left"
        assert node.output_side == "right"

    # -- Camera pane seed ----------------------------------------------------

    def test_add_camera_applies_seed(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        seed = {
            "position": (5.0, 0.5, 1.0),
            "p_angle": 12.5,
            "focus_mode": "los",
            "focal": (3.0, 0.1, 0.2),
            "los_view": (-1.0, 1.0, -1.0, 1.0),
            "fov_rmin": 4.0,
        }
        editing.camera_seed = lambda: dict(seed)
        camera_id = editing.add_node("Camera")
        node = rig.graph.node(camera_id)
        for name, value in seed.items():
            assert node.params[name].value == value

        # add_node("Plot") is unaffected -- camera_seed only applies to
        # a freshly constructed CameraNode.
        plot_id = editing.add_node("Plot")
        assert rig.graph.node(plot_id).params["form"].value is None

    def test_add_camera_without_seed_keeps_defaults(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.camera_seed is None
        camera_id = editing.add_node("Camera")
        node = rig.graph.node(camera_id)
        assert node.params["position"].value is None
        assert node.params["focus_mode"].value == "explicit"

    def test_add_camera_seed_failure_keeps_defaults(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        def _failing_seed() -> dict[str, object]:
            raise ValueError("no live plotter")

        editing.camera_seed = _failing_seed
        with pytest.warns(UserWarning, match="camera_seed"):
            camera_id = editing.add_node("Camera")
        node = rig.graph.node(camera_id)
        assert node.params["position"].value is None
        assert node.params["focus_mode"].value == "explicit"

    def test_template_and_load_do_not_seed(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # A template drop never calls add_node._add -- camera_seed must
        # not touch it, even when installed.
        editing.camera_seed = lambda: {"position": (9.0, 9.0, 9.0)}
        tmpl = Template(
            name="Camera Template",
            nodes=(
                TemplateNode(
                    type="Camera",
                    title="Camera",
                    position=(0.0, 0.0),
                    params={"position": (1.0, 2.0, 3.0)},
                ),
            ),
            edges=(),
        )
        root_id = editing.add_template(tmpl)
        (camera_id,) = [
            nid
            for nid in rig.graph.all_members(root_id)
            if isinstance(rig.graph.node(nid), CameraNode)
        ]
        assert rig.graph.node(camera_id).params["position"].value == (1.0, 2.0, 3.0)

    # -- display-unit seeding (base/units.py's seed_units) -------------------

    def test_add_node_seeds_windows_from_the_units_setting(
        self, rig: Rig, editing: GraphEditingController, settings
    ) -> None:
        settings.set("units.angle", "rad")
        settings.set("units.length", "km")
        node_id = editing.add_node("Read")
        node = rig.graph.node(node_id)
        assert node.params["t"].unit == "rad"
        assert node.params["p"].unit == "rad"
        assert node.params["r"].unit == "km"

    def test_add_node_defaults_leave_windows_unseeded(
        self, rig: Rig, editing: GraphEditingController, settings
    ) -> None:
        node_id = editing.add_node("Read")
        node = rig.graph.node(node_id)
        assert node.params["t"].unit == "deg"
        assert node.params["p"].unit == "deg"
        assert node.params["r"].unit == "R_sun"

    def test_add_node_seeding_converts_a_non_blank_default_value(
        self, rig: Rig, editing: GraphEditingController, settings
    ) -> None:
        """Spherical Wedge's ``dt``/``dp`` default to 5 degrees -- under
        ``units.angle="rad"`` the seeded unit switch must carry the
        value along (~0.08727 rad), not just relabel 5.0 as radians."""
        settings.set("units.angle", "rad")
        node_id = editing.add_node("Spherical Wedge")
        node = rig.graph.node(node_id)
        assert node.params["dt"].unit == "rad"
        assert node.params["dt"].value == pytest.approx(0.08727, rel=1e-3)
        assert node.params["dp"].unit == "rad"
        assert node.params["dp"].value == pytest.approx(0.08727, rel=1e-3)


_MAS_TEMPLATE = Template(
    name="Tracer Reader",
    nodes=(
        TemplateNode(type="MAS File", title="Br", position=(0.0, 0.0)),
        TemplateNode(type="MAS File", title="Bt", position=(0.0, 100.0)),
        TemplateNode(type="MAS File", title="Bp", position=(0.0, 200.0)),
        TemplateNode(type="Tracer", title="Tracer", position=(212.0, 100.0)),
    ),
    edges=(
        TemplateEdge(src=0, dst=3, port="br"),
        TemplateEdge(src=1, dst=3, port="bt"),
        TemplateEdge(src=2, dst=3, port="bp"),
    ),
)

_COMPONENT_TEMPLATE = Template(
    name="Component Apply",
    nodes=(
        TemplateNode(
            type="Array",
            title="Values",
            position=(0.0, 0.0),
            params={"values": "1, 2, 3"},
        ),
        TemplateNode(
            type="Apply",
            title="Apply",
            position=(212.0, 0.0),
            params={"condition": "isfinite", "function": "arccos"},
        ),
    ),
    edges=(TemplateEdge(src=0, dst=1, port="x", component="scale_theta"),),
)

_NO_COMPONENT_TEMPLATE = Template(
    name="No Component Apply",
    nodes=(
        TemplateNode(
            type="Array",
            title="Values",
            position=(0.0, 0.0),
            params={"values": "1, 2, 3"},
        ),
        TemplateNode(
            type="Apply",
            title="Apply",
            position=(212.0, 0.0),
            params={"condition": "isfinite", "function": "arccos"},
        ),
    ),
    edges=(TemplateEdge(src=0, dst=1, port="x"),),
)

_EVENT_TEMPLATE = Template(
    name="Pick Loop",
    nodes=(
        TemplateNode(type="XYZ Plotter", title="Plotter", position=(0.0, 0.0)),
        TemplateNode(type="Accumulator", title="Accumulator", position=(212.0, 0.0)),
    ),
    edges=(TemplateEdge(src=0, dst=1, port="x", src_port="pick_point"),),
)

# Nested groups: Outer(index 0) is the child-owning top-level
# group, Inner(index 1) nests under it, and node index 2 stays free --
# not covered by either recorded group.
_NESTED_TEMPLATE = Template(
    name="Nested",
    nodes=(
        TemplateNode(type="Number", title="A", position=(0.0, 0.0)),
        TemplateNode(type="Number", title="B", position=(10.0, 0.0)),
        TemplateNode(type="Number", title="C", position=(20.0, 0.0)),
    ),
    edges=(),
    groups=(
        TemplateGroup(name="Outer", members=(0,), collapsed=False, parent=None),
        TemplateGroup(name="Inner", members=(1,), collapsed=False, parent=0),
    ),
)

# A single top-level recorded group (Outer, recorded collapsed) whose
# transitive members (via its Inner child) cover every template node --
# it should become the drop's root: renamed and forced expanded.
_FULL_COVER_TEMPLATE = Template(
    name="Full Cover",
    nodes=(
        TemplateNode(type="Number", title="A", position=(0.0, 0.0)),
        TemplateNode(type="Number", title="B", position=(10.0, 0.0)),
    ),
    edges=(),
    groups=(
        TemplateGroup(name="Outer", members=(0,), collapsed=True, parent=None),
        TemplateGroup(name="Inner", members=(1,), collapsed=False, parent=0),
    ),
)


class TestAddConnected:
    """``GraphEditingController.add_connected`` -- the acceptor menu
    pick and Connect Menu shortcut's shared add-and-wire (SCHEMA §
    "Canvas right-click menu")."""

    def test_add_connected_creates_and_wires(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        grid = GridScalarNode()
        rig.add(grid)
        new_id = editing.add_connected(grid.id, "Extract", "x")
        assert new_id is not None
        (edge,) = rig.graph.consumers(grid.id)
        assert edge.dst == new_id and edge.port == "x"
        assert NODE_REGISTRY.get("Extract").cls is type(rig.graph.node(new_id))
        assert rig.model.selection == (new_id,)

    def test_add_connected_component_sets_choice(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        grid = GridScalarNode()
        rig.add(grid)
        new_id = editing.add_connected(grid.id, "Extract", "x", component="br")
        assert new_id is not None
        (edge,) = rig.graph.consumers(grid.id)
        assert edge.component == "br"
        assert rig.graph.node(new_id).params["component"].value == "br"

    def test_add_connected_placement_cascades_per_consumer(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        grid = GridScalarNode()
        rig.add(grid)
        grid.position = (100.0, 200.0)
        first = editing.add_connected(grid.id, "Extract", "x")
        second = editing.add_connected(grid.id, "Extract", "x")
        assert rig.graph.node(first).position == pytest.approx((100.0 + 240.0, 200.0))
        assert rig.graph.node(second).position == pytest.approx(
            (100.0 + 240.0, 200.0 + editing._cascade_step)
        )

    def test_add_connected_injected_offset(self, rig: Rig) -> None:
        controller = GraphEditingController(
            rig.model, rig.terminal, rig.metrics, connected_offset=99.0
        )
        controller.attach()
        grid = GridScalarNode()
        rig.add(grid)
        grid.position = (0.0, 0.0)
        new_id = controller.add_connected(grid.id, "Extract", "x")
        assert rig.graph.node(new_id).position == pytest.approx((99.0, 0.0))

    def test_add_connected_refusal_removes_node_and_leaves_no_history(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        from _pva.controllers.history import HistoryController

        session = SessionController(rig.model, rig.terminal)
        history = HistoryController(rig.model, session, rig.terminal)
        editing.history = history

        source = ArraySource()
        rig.add(source)
        before_ids = {n.id for n in rig.graph.nodes()}
        # A primitive(array) source has no accepting port on Extract
        # (dataset-only) -- a kind-mismatch refusal at connect time.
        new_id = editing.add_connected(source.id, "Extract", "x")
        assert new_id is None
        assert {n.id for n in rig.graph.nodes()} == before_ids
        assert rig.errors()
        assert not history.can_undo

    def test_add_connected_refuses_holder_and_snapshot(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        grid = GridScalarNode()
        rig.add(grid)
        assert editing.add_connected(grid.id, "Pick Point", "x") is None
        assert editing.add_connected(grid.id, "Snapshot", "x") is None
        assert len(rig.errors()) == 2

    def test_add_connected_unknown_source(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.add_connected(999, "Extract", "x") is None
        assert rig.errors()

    def test_add_connected_routes_identity_for_generator_port(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        reader = MASFileNode()
        rig.add(reader)
        tracer_id = editing.add_connected(reader.id, "Tracer", "br")
        assert tracer_id is not None
        assert rig.graph.node(tracer_id).identity_dirty is True


class TestEditingTemplates:
    def test_add_template_adds_wires_groups_and_selects(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gid = editing.add_template(_MAS_TEMPLATE)
        assert gid is not None
        group = rig.graph.group(gid)
        assert group.name == "Tracer Reader"
        assert group.collapsed is False
        reader_ids = [
            nid for nid in group.members if isinstance(rig.graph.node(nid), MASFileNode)
        ]
        tracer_id = next(
            nid for nid in group.members if isinstance(rig.graph.node(nid), TracerNode)
        )
        assert sorted(reader_ids) == sorted(
            e.src for e in rig.graph.producers(tracer_id)
        )
        assert {e.port for e in rig.graph.producers(tracer_id)} == {"br", "bt", "bp"}
        assert set(rig.model.selection) == group.members

    def test_add_template_routes_identity(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # A Reader is now a root generator (no incoming edge at all) --
        # dropping one never routes identity for it. The Tracer's
        # br/bt/bp reader ports are the one remaining generator-port
        # case, and still route.
        gid = editing.add_template(_MAS_TEMPLATE)
        assert gid is not None
        group = rig.graph.group(gid)
        reader_ids = [
            nid for nid in group.members if isinstance(rig.graph.node(nid), MASFileNode)
        ]
        tracer_id = next(
            nid for nid in group.members if isinstance(rig.graph.node(nid), TracerNode)
        )
        assert rig.graph.node(tracer_id).identity_dirty is True
        assert all(not rig.graph.node(nid).identity_dirty for nid in reader_ids)

    def test_add_template_applies_edge_component(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A template edge's ``component`` reaches the destination
        ``Port.component`` via the same path ``connect_with_component``
        uses."""
        gid = editing.add_template(_COMPONENT_TEMPLATE)
        assert gid is not None
        group = rig.graph.group(gid)
        apply_id = next(
            nid for nid in group.members if isinstance(rig.graph.node(nid), ApplyNode)
        )
        assert rig.graph.node(apply_id).inputs["x"].component == "scale_theta"

    def test_add_template_without_component_leaves_it_none(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gid = editing.add_template(_NO_COMPONENT_TEMPLATE)
        assert gid is not None
        group = rig.graph.group(gid)
        apply_id = next(
            nid for nid in group.members if isinstance(rig.graph.node(nid), ApplyNode)
        )
        assert rig.graph.node(apply_id).inputs["x"].component is None

    def test_add_template_unknown_type_adds_nothing(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        node_count = len(rig.graph)
        bad = Template(
            name="Bad",
            nodes=(TemplateNode(type="NoSuchType", title="X", position=(0.0, 0.0)),),
            edges=(),
        )
        assert editing.add_template(bad) is None
        assert len(rig.graph) == node_count
        assert rig.errors()

    def test_add_template_five_tuple_event_edge(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gid = editing.add_template(_EVENT_TEMPLATE)
        assert gid is not None
        group = rig.graph.group(gid)
        (edge,) = [
            e
            for nid in group.members
            for e in rig.graph.consumers(nid)
            if e.src_port is not None
        ]
        assert edge.src_port == "pick_point"
        assert edge.port == "x"

    def test_save_selection_as_template_under_pva_home(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(NumberNode())
        rig.model.select_many([sid])
        path = editing.save_selection_as_template("My Recipe")
        assert path is not None
        assert path.parent == pva_home() / "groups"
        assert path.name == "my-recipe.pyvt"
        assert path.exists()

    def test_save_selection_as_template_refuses_empty_name(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(NumberNode())
        rig.model.select_many([sid])
        assert editing.save_selection_as_template("   ") is None
        assert rig.errors()

    def test_save_selection_as_template_refuses_empty_selection(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.save_selection_as_template("Name") is None
        assert rig.errors()

    def test_add_template_consumes_one_cascade_step(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        editing.add_node("Array")
        assert editing._add_count == 1
        assert editing.add_template(_MAS_TEMPLATE) is not None
        assert editing._add_count == 2

    def test_add_template_rebuilds_nested_groups(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        root = editing.add_template(_NESTED_TEMPLATE)
        assert root is not None
        graph = rig.graph
        by_title = {n.title: n.id for n in graph.nodes()}
        assert graph.group(root).name == "Nested"
        (outer_id,) = graph.children_of(root)
        assert graph.group(outer_id).name == "Outer"
        assert graph.group(outer_id).members == frozenset({by_title["A"]})
        (inner_id,) = graph.children_of(outer_id)
        assert graph.group(inner_id).name == "Inner"
        assert graph.group(inner_id).members == frozenset({by_title["B"]})
        # node C (template index 2) was covered by no recorded group --
        # it is a direct member of the drop's root.
        assert graph.group(root).members == frozenset({by_title["C"]})
        assert set(rig.model.selection) == set(by_title.values())

    def test_add_template_single_top_level_group_becomes_root(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        root = editing.add_template(_FULL_COVER_TEMPLATE)
        assert root is not None
        graph = rig.graph
        assert len(graph.groups()) == 2
        assert graph.group(root).name == "Full Cover"
        # forced expanded despite the recorded group's own collapsed=True.
        assert graph.group(root).collapsed is False
        (inner_id,) = graph.children_of(root)
        assert graph.group(inner_id).name == "Inner"

    def test_add_inter_domain_tracer_wraps_two_collapsed_children(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Dropping the shipped ``Tracing / Inter-Domain Trace`` stock
        template: two top-level recorded groups (neither alone covers
        every node) plus two free nodes -- a fresh root wraps both
        recorded groups as collapsed children and the free nodes as
        direct members."""
        tmpl = load_template(stock_groups().flat()["Tracing / Inter-Domain Trace"])
        root = editing.add_template(tmpl)
        assert root is not None
        graph = rig.graph
        assert graph.group(root).name == "Inter-Domain Trace"
        assert graph.group(root).collapsed is False
        children = graph.children_of(root)
        assert len(children) == 2
        child_names = {graph.group(cid).name for cid in children}
        assert child_names == {"Coronal Tracer", "Heliospheric Tracer"}
        for cid in children:
            assert graph.group(cid).collapsed is True
        free_titles = {graph.node(nid).title for nid in graph.group(root).members}
        assert free_titles == {"Trace Multi Domain", "Plot"}


class TestValidateConnect:
    def test_legal_drop(self, rig: Rig, editing: GraphEditingController) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        assert editing.validate_connect(src.id, tap.id, "x") == (True, "")

    def test_array_onto_number_only_port_is_legal(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), NumberOnlyNode()
        rig.add(src, tap)
        assert editing.validate_connect(src.id, tap.id, "x") == (True, "")

    def test_kind_mismatch(self, rig: Rig, editing: GraphEditingController) -> None:
        fsrc, tap = FileSource(), TapNode()
        rig.add(fsrc, tap)
        ok, reason = editing.validate_connect(fsrc.id, tap.id, "x")
        assert not ok and "kind mismatch" in reason

    def test_file_rule(self, rig: Rig, editing: GraphEditingController) -> None:
        fsrc, camera = FileSource(), CameraNode()
        rig.add(fsrc, camera)
        rig.model.base.expose_port(camera.id, "pos")  # catalog-eligible
        ok, reason = editing.validate_connect(fsrc.id, camera.id, "pos")
        assert not ok and "kind mismatch" in reason  # pos accepts array only

    def test_occupied_port(self, rig: Rig, editing: GraphEditingController) -> None:
        a, b, tap = ArraySource(), ArraySource(), TapNode()
        rig.add(a, b, tap)
        rig.model.connect(a.id, tap.id, "x")
        ok, reason = editing.validate_connect(b.id, tap.id, "x")
        assert not ok and "occupied" in reason

    def test_cycle(self, rig: Rig, editing: GraphEditingController) -> None:
        a, b = TapNode(), TapNode()
        src = ArraySource()
        rig.add(src, a, b)
        rig.model.connect(src.id, a.id, "x")
        # b -> ... no edge yet; connect a -> b then probe b -> a
        rig.model.disconnect(a.id, "x")
        rig.model.connect(a.id, b.id, "x")
        ok, reason = editing.validate_connect(b.id, a.id, "x")
        assert not ok and "cycle" in reason

    def test_validation_never_mutates(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.graph.evaluate([])  # no-op; nodes stay dirty from construction
        edges_before = rig.graph.data_edges()
        dirtied: list[int] = []
        rig.model.nodeDirtied.connect(dirtied.append)
        editing.validate_connect(src.id, tap.id, "x")
        assert rig.graph.data_edges() == edges_before
        assert dirtied == []

    def test_missing_node(self, rig: Rig, editing: GraphEditingController) -> None:
        ok, reason = editing.validate_connect(999, 998, "x")
        assert not ok and "no node with id" in reason

    def test_event_edge_legal(self, rig: Rig, editing: GraphEditingController) -> None:
        plotter, tap = XYZPlotterNode(), TapNode()
        rig.add(plotter, tap)
        ok, reason = editing.validate_connect(
            plotter.id, tap.id, "x", src_port="pick_point"
        )
        assert ok and reason == ""

    def test_event_edge_unknown_event_name(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, tap = XYZPlotterNode(), TapNode()
        rig.add(plotter, tap)
        ok, reason = editing.validate_connect(plotter.id, tap.id, "x", src_port="nope")
        assert not ok and "event" in reason

    def test_event_edge_can_close_a_visual_loop(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, plot = XYZPlotterNode(), StubPlot()
        rig.add(plotter, plot)
        rig.model.connect(plot.id, plotter.id, "scene")
        ok, reason = editing.validate_connect(
            plotter.id, plot.id, "in", src_port="pick_point"
        )
        assert ok and reason == ""

    def test_multi_port_skips_occupancy(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, plot1, plot2 = XYZPlotterNode(), StubPlot(), StubPlot()
        rig.add(plotter, plot1, plot2)
        rig.model.connect(plot1.id, plotter.id, "scene")
        ok, reason = editing.validate_connect(plot2.id, plotter.id, "scene")
        assert ok and reason == ""

    def test_validate_connect_plotter_dot_to_holder_ok(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A drag from the Plotter's plain ``events`` dot
        (``src_port`` unset) onto a holder's ``event`` port resolves
        via ``resolve_event_edge`` and validates."""
        plotter, holder = XYZPlotterNode(), PickPointHolder()
        rig.add(plotter, holder)
        ok, reason = editing.validate_connect(plotter.id, holder.id, "event")
        assert ok and reason == ""

    def test_validate_connect_plotter_dot_to_accumulator_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, acc = XYZPlotterNode(), AccumulatorNode()
        rig.add(plotter, acc)
        ok, reason = editing.validate_connect(plotter.id, acc.id, "x")
        assert not ok
        assert "Pick Point" in reason and "Pick Mesh" in reason
        assert "Track Camera" in reason

    def test_render_currency_only_into_a_plotter(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # A port declaring Kind("render") passes Rule 1 (kind match) on
        # any non-Plotter destination but is still rejected by Rule 2.
        class RenderSink(FunctionNode):
            __slots__ = ()

            def declare_ports(self):
                return (Port("in", (Kind("render"),)),)

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        plot, sink = StubPlot(), RenderSink()
        rig.add(plot, sink)
        ok, reason = editing.validate_connect(plot.id, sink.id, "in")
        assert not ok and "render" in reason


class TestEditingConnect:
    def test_rejection_routed_to_terminal(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b, tap = ArraySource(), ArraySource(), TapNode()
        rig.add(a, b, tap)
        rig.model.connect(a.id, tap.id, "x")
        assert editing.request_connect(b.id, tap.id, "x") is None
        assert "occupied" in rig.errors()[0].message

    def test_successful_connect_and_disconnect(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        edge = editing.request_connect(src.id, tap.id, "x")
        assert edge is not None and edge.src == src.id
        removed = editing.request_disconnect(tap.id, "x")
        assert removed == edge

    def test_identity_port_rewire_routes_identity_dirty(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gsrc, gen = StubGenerator(), IdentityGen()
        rig.add(gsrc, gen)
        editing.request_connect(gsrc.id, gen.id, "src")
        assert gen.identity_dirty is True
        assert gen.engine is not None  # first build
        assert gen.builds == 1
        editing.request_disconnect(gen.id, "src")
        assert gen.identity_dirty is True
        _ = gen.engine  # next access disposes + rebuilds
        assert gen.builds == 2

    def test_param_level_identity_edit(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gen = IdentityGen()
        rig.add(gen)
        assert editing.identity_edit(gen.id) is True
        assert gen.identity_dirty is True

    def test_identity_edit_on_non_generator_logged(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (src,) = rig.add(ArraySource())
        assert editing.identity_edit(src) is False
        assert rig.errors()

    def test_request_connect_plotter_dot_wires_event_and_activates_holder(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A drag-connect from the Plotter's plain ``events``
        dot onto a holder resolves to the holder's own event name,
        activates the holder immediately (matching the retired "+"
        flow), and re-arms the live viewport."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        (holder_id,) = rig.add(PickPointHolder())
        rig.graph.main_plotter_id = plotter_id
        vc = ViewportController(rig.model, rig.terminal)
        viewport = RecordingViewport()
        vc.viewport = viewport
        rig.model.nodeDirtied.connect(vc.on_node_dirtied)
        rig.model.edgeAdded.connect(vc.on_edge_added)

        edge = editing.request_connect(plotter_id, holder_id, "event")
        assert edge is not None
        holder = rig.graph.node(holder_id)
        assert edge.src_port == holder.event_name == "pick_point"
        assert holder.params["active"].value is True
        assert viewport.pick_mode[0] == "point"


class TestEditingDeletion:
    def test_plain_node_confirm_free(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (src,) = rig.add(ArraySource())
        rig.model.select(src)
        assert editing.delete_selection() == [src]
        assert src not in rig.graph

    def test_generator_delete_removes_only_itself(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gen = StubGenerator()
        rig.add(gen)
        rig.model.select(gen.id)
        assert editing.delete_selection() == [gen.id]
        assert gen.id not in rig.graph

    def test_nothing_selected(self, editing: GraphEditingController) -> None:
        assert editing.delete_selection() is None

    def test_multi_delete_removes_every_selected_node(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        rig.model.select_many([a.id, b.id])
        removed = editing.delete_selection()
        assert removed is not None and set(removed) == {a.id, b.id}
        assert a.id not in rig.graph and b.id not in rig.graph


class TestEditingNotes:
    """SCHEMA, "Notes": add/delete plus the clone-onto-mapping helper
    shared by shallow/deep copy, Group Copy, and template drop."""

    def test_add_note_free_node_and_group_hosted(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        gid = rig.model.add_group("G", [sid])
        note_id = editing.add_note(("node", sid), 16.0, 0.0)
        assert note_id is not None
        note = rig.graph.note(note_id)
        assert note.host == ("node", sid)

        free_id = editing.add_note(None, 5.0, 6.0)
        assert free_id is not None
        free = rig.graph.note(free_id)
        assert free.host is None
        assert free.position == (5.0, 6.0)

        group_note_id = editing.add_note(("group", gid), 0.0, 0.0)
        assert group_note_id is not None
        assert rig.graph.note(group_note_id).host == ("group", gid)

        assert editing.add_note(("node", 999_999), 0.0, 0.0) is None
        assert len(rig.errors()) == 1

        # A second note on an already-hosted node is refused too.
        assert editing.add_note(("node", sid), 0.0, 0.0) is None
        assert len(rig.errors()) == 2

    def test_delete_notes_skips_already_removed_ids_without_logging(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        note_id = editing.add_note(("node", sid), 0.0, 0.0)
        assert note_id is not None
        removed = editing.delete_notes([note_id, 999_999])
        assert removed == [note_id]
        assert not rig.graph.has_note(note_id)
        assert rig.errors() == []

    def test_shallow_copy_clones_attached_notes_with_same_offset(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        note_id = editing.add_note(("node", sid), 12.0, 0.0)
        assert note_id is not None
        copy_id = editing.duplicate_shallow(sid)
        assert copy_id is not None
        clone_note = rig.graph.note_of(("node", copy_id))
        assert clone_note is not None
        assert clone_note.title == rig.graph.note(note_id).title

    def test_shallow_copy_replays_exposed_ports_and_rewires_them(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """SCHEMA § parameter ports: a shallow copy must
        expose the same catalog ports as the original *before*
        ``_wire_clone_inputs`` runs, or connecting into an unexposed
        catalog port on the clone would fail."""
        array, camera = ManualArrayNode(), CameraNode()
        array.params.set("values", "1,2,3")
        rig.add(array, camera)
        rig.model.base.expose_port(camera.id, "pos")
        rig.model.connect(array.id, camera.id, "pos")

        copy_id = editing.duplicate_shallow(camera.id)

        assert copy_id is not None
        clone = rig.graph.node(copy_id)
        assert clone.exposed_ports == ("pos",)
        (edge,) = [e for e in rig.graph.producers(copy_id) if e.port == "pos"]
        assert edge.src == array.id

    def test_shallow_selection_copy_maps_notes_onto_clones(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        editing.add_note(("node", src.id), 1.0, 0.0)
        editing.add_note(("node", tap.id), 2.0, 0.0)
        rig.model.select_many([src.id, tap.id])
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        src_copy_id, tap_copy_id = new_ids
        assert rig.graph.note_of(("node", src_copy_id)) is not None
        assert rig.graph.note_of(("node", tap_copy_id)) is not None

    def test_deep_copy_clones_attached_notes_onto_snapshot(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        src = rig.graph.node(sid)
        src.cache_policy = "always"
        rig.graph.evaluate([sid])
        editing.add_note(("node", sid), 3.0, 4.0)
        snap_id = editing.duplicate_deep(sid)
        assert snap_id is not None
        assert rig.graph.note_of(("node", snap_id)) is not None

    def test_deep_selection_does_not_double_clone_notes(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        src = rig.graph.node(sid)
        src.cache_policy = "always"
        rig.graph.evaluate([sid])
        editing.add_note(("node", sid), 1.0, 1.0)
        rig.model.select_many([sid])
        new_ids = editing.duplicate_deep_selection()
        assert new_ids is not None and len(new_ids) == 1
        assert rig.graph.note_of(("node", new_ids[0])) is not None

    def test_group_copy_clones_group_note_onto_recreated_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        gid = rig.model.add_group("G", [sid])
        note_id = editing.add_note(("group", gid), 0.0, 0.0)
        assert note_id is not None
        rig.model.select(sid)
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 1
        new_group = rig.graph.group_of(new_ids[0])
        assert new_group is not None and new_group.id != gid
        clone_note = rig.graph.note_of(("group", new_group.id))
        assert clone_note is not None
        assert clone_note.title == rig.graph.note(note_id).title

    def test_add_template_rebuilds_notes_onto_new_ids(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        tmpl = Template(
            name="Noted",
            nodes=(TemplateNode(type="Number", title="Number", position=(0.0, 0.0)),),
            edges=(),
            notes=(
                TemplateNote(title="N", body="hi", host=("node", 0), collapsed=False),
            ),
        )
        gid = editing.add_template(tmpl)
        assert gid is not None
        group = rig.graph.group(gid)
        (file_id,) = group.members
        note = rig.graph.note_of(("node", file_id))
        assert note is not None
        assert note.title == "N"

    def test_add_template_restores_group_hosted_note_onto_new_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        tmpl = Template(
            name="Grouped",
            nodes=(TemplateNode(type="Number", title="Number", position=(0.0, 0.0)),),
            edges=(),
            groups=(
                TemplateGroup(name="G", members=(0,), collapsed=False, parent=None),
            ),
            notes=(
                TemplateNote(
                    title="G note", body="", host=("group", 0), collapsed=False
                ),
            ),
        )
        gid = editing.add_template(tmpl)
        assert gid is not None
        note = rig.graph.note_of(("group", gid))
        assert note is not None
        assert note.title == "G note"

    def test_delete_selection_cascades_attached_notes(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        note_id = editing.add_note(("node", sid), 0.0, 0.0)
        assert note_id is not None
        rig.model.select(sid)
        editing.delete_selection()
        assert not rig.graph.has_note(note_id)

    def test_ungroup_deletes_group_note_keeps_member_notes(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        gid = rig.model.add_group("G", [sid])
        group_note_id = editing.add_note(("group", gid), 0.0, 0.0)
        member_note_id = editing.add_note(("node", sid), 0.0, 0.0)
        assert group_note_id is not None and member_note_id is not None
        rig.model.select(sid)
        assert editing.ungroup_selection() is not None
        assert not rig.graph.has_note(group_note_id)
        assert rig.graph.has_note(member_note_id)


class TestEditingCopy:
    def test_shallow_copy_clones_params_and_rewires_sources(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        src.params.set("p", 2.5)
        copy_id = editing.duplicate_shallow(tap.id)
        assert copy_id is not None and copy_id != tap.id
        copy = rig.graph.node(copy_id)
        assert type(copy) is TapNode
        assert copy.title == f"{tap.title} copy"
        assert copy.position != tap.position
        # Incoming edges rewired to the same upstream sources.
        assert [(e.src, e.port) for e in rig.graph.producers(copy_id)] == [
            (src.id, "x")
        ]
        # The copy is live: it evaluates against the shared source.
        result = rig.graph.evaluate([copy_id])
        assert not result.failed
        np.testing.assert_array_equal(
            result.root_payloads[copy_id].quantity.value, [2.5, 5.0, 7.5]
        )

    def test_shallow_copy_carries_edge_component(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A shallow copy's re-created incoming edge must also close
        the component selection on the clone's port -- the same gap
        as ``_add_batch`` existed in ``_wire_clone_inputs``
        too, since a bare ``graph_model.connect`` only stores
        ``DataEdge.component``, not ``Port.component``."""
        grid, apply_node = GridScalarNode(), ApplyNode()
        rig.add(grid, apply_node)
        apply_node.params.set("condition", "isfinite")
        apply_node.params.set("function", "arccos")
        edge = editing.connect_with_component(
            grid.id, apply_node.id, "x", "scale_theta"
        )
        assert edge is not None
        assert rig.graph.node(apply_node.id).inputs["x"].component == "scale_theta"

        copy_id = editing.duplicate_shallow(apply_node.id)
        assert copy_id is not None
        assert rig.graph.node(copy_id).inputs["x"].component == "scale_theta"

    def test_connect_with_component_sets_fileset_quantity_drag(
        self, rig: Rig, editing: GraphEditingController, tmp_path
    ) -> None:
        """A directory-set quantity dot's drag falls through the same
        undeclared-``target``/``component`` path a Binary Function
        uses: Read declares neither, so ``_apply_component_selection``
        sets ``Port.component`` directly on the ``reader`` port --
        Rule 3's generator-port occupancy (§ Rules) means the edge
        itself still takes only one connection regardless of quantity."""
        reader, read = MASFileNode(), ReadNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        rig.add(reader, read)
        edge = editing.connect_with_component(reader.id, read.id, "reader", "bt")
        assert edge is not None
        assert rig.graph.node(read.id).inputs["reader"].component == "bt"

    def test_component_drag_onto_vector_field_port_sets_component(
        self, rig: Rig, editing: GraphEditingController, tmp_path
    ) -> None:
        """The same quantity-dot drag onto one of Vector Field's three
        plain ports (``r``/``t``/``p``) sets that one port's own
        ``Port.component`` -- unlike Read's single ``reader`` port,
        each of the three ports is independent, so only the addressed
        one is set."""
        reader, vf = MASFileNode(), VectorFieldNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        rig.add(reader, vf)
        edge = editing.connect_with_component(reader.id, vf.id, "r", "br")
        assert edge is not None
        assert rig.graph.node(vf.id).inputs["r"].component == "br"
        assert rig.graph.node(vf.id).inputs["t"].component is None

    def test_connect_with_component_leaves_multi_port_component_none(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """The Plotter's ``scene``: a component drag onto a ``multi``
        port (neither MULTICHOICE ``target`` nor CHOICE ``component``) must
        not fall through to the ``Port.component`` single-selection
        assignment -- the per-edge selection is
        ``DataEdge.component``/``Port.components`` instead."""
        s, sink = ValueNode(), MultiFn()
        rig.add(s, sink)
        edge = editing.connect_with_component(s.id, sink.id, "xs", "br")
        assert edge is not None
        port = rig.graph.node(sink.id).inputs["xs"]
        assert port.component is None
        assert port.components == ("br",)

    def test_shallow_copy_keeps_changed_passthrough(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        tracer = TracerNode()
        rig.add(tracer)
        tracer.params.set("cubic_", True)  # a sparse mapfl override
        copy_id = editing.duplicate_shallow(tracer.id)
        copy = rig.graph.node(copy_id)
        assert copy.params.forwarded() == {"cubic_": True}
        assert copy.params.forwarded() == tracer.params.forwarded()

    def test_deep_copy_of_cached_node_snapshots_the_payload(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        src = rig.graph.node(sid)
        src.cache_policy = "always"
        rig.graph.evaluate([sid])
        assert src.has_cache and not src.dirty
        snap_id = editing.duplicate_deep(sid)
        assert snap_id is not None
        snap = rig.graph.node(snap_id)
        assert isinstance(snap, SnapshotNode)
        assert snap.title == f"{src.title} snapshot"
        assert snap.payload is src.cached_payload
        assert rig.graph.producers(snap_id) == []  # disconnected
        assert snap.cache_policy == "always"
        assert rig.badge(snap_id) == "clean"

    def test_deep_copy_of_dirty_node_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        node_count = len(rig.graph)
        assert editing.duplicate_deep(sid) is None  # fresh nodes are dirty
        assert len(rig.graph) == node_count
        assert any("Evaluate" in r.message for r in rig.errors())
        assert not any("Evaluate now" in r.message for r in rig.errors())

    def test_deep_copy_of_clean_uncached_node_re_pulls(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        src = rig.graph.node(sid)
        rig.graph.evaluate([sid])  # auto policy, fan-out 0: not retained
        assert not src.dirty and not src.has_cache
        count_before = src.count
        snap_id = editing.duplicate_deep(sid)
        assert snap_id is not None
        assert src.count == count_before + 1  # re-pulled for the capture
        snap = rig.graph.node(snap_id)
        np.testing.assert_array_equal(snap.payload.quantity.value, [1.0, 2.0, 3.0])

    def test_deep_copy_of_engine_payload_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        gen = StubGenerator()
        rig.add(gen)
        gen.cache_policy = "always"
        rig.graph.evaluate([gen.id])
        assert gen.has_cache and not gen.dirty
        assert editing.duplicate_deep(gen.id) is None
        assert any("dataset or primitive" in r.message for r in rig.errors())

    def test_deep_copy_of_a_snapshot_shares_the_payload(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        snap = SnapshotNode(Array(np.arange(3.0)))
        rig.model.add_node(snap)
        second_id = editing.duplicate_deep(snap.id)
        assert second_id is not None
        assert rig.graph.node(second_id).payload is snap.payload

    # -- group copy (subgraph clone) ----------------------------------

    def test_group_shallow_copy_both_selected_rewires_internal_edge(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.select_many([src.id, tap.id])
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        src_copy_id, tap_copy_id = new_ids
        assert [(e.src, e.port) for e in rig.graph.producers(tap_copy_id)] == [
            (src_copy_id, "x")
        ]
        # The original subgraph is untouched.
        assert [(e.src, e.port) for e in rig.graph.producers(tap.id)] == [(src.id, "x")]

    def test_group_shallow_copy_partial_selection_keeps_external_source(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.select_many([tap.id])  # src not selected
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 1
        tap_copy_id = new_ids[0]
        assert [(e.src, e.port) for e in rig.graph.producers(tap_copy_id)] == [
            (src.id, "x")
        ]  # external source: the original, not a copy

    def test_group_shallow_copy_single_node_matches_duplicate_shallow(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.select_many([tap.id])
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None
        copy = rig.graph.node(new_ids[0])
        assert type(copy) is TapNode
        assert copy.title == f"{tap.title} copy"
        assert copy.position != tap.position
        assert [(e.src, e.port) for e in rig.graph.producers(new_ids[0])] == [
            (src.id, "x")
        ]

    def test_group_shallow_copy_includes_a_snapshot_sharing_payload(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src = ArraySource()
        rig.add(src)
        snap = SnapshotNode(Array(np.arange(3.0)))
        rig.model.add_node(snap)
        rig.model.select_many([src.id, snap.id])
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        snap_copy = rig.graph.node(new_ids[1])
        assert isinstance(snap_copy, SnapshotNode)
        assert snap_copy.payload is snap.payload

    def test_duplicate_shallow_selection_carries_event_edge(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Group Copy of a Plotter + Pick Point must carry the
        event edge's ``src_port`` onto the clone, not fail against the
        cloned Plotter (no ordinary data output)."""
        plotter, holder = XYZPlotterNode(), PickPointHolder()
        rig.add(plotter, holder)
        rig.model.connect(plotter.id, holder.id, "event", src_port="pick_point")
        rig.model.select_many([plotter.id, holder.id])
        count_before = len(rig.graph)
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        assert len(rig.graph) == count_before + 2  # no orphan nodes left behind
        plotter_copy_id, holder_copy_id = new_ids
        (edge,) = rig.graph.producers(holder_copy_id)
        assert edge.src == plotter_copy_id
        assert edge.src_port == "pick_point"

    def test_duplicate_shallow_holder_alone_rewires_from_same_plotter(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, holder = XYZPlotterNode(), PickPointHolder()
        rig.add(plotter, holder)
        rig.model.connect(plotter.id, holder.id, "event", src_port="pick_point")
        copy_id = editing.duplicate_shallow(holder.id)
        assert copy_id is not None
        (edge,) = rig.graph.producers(copy_id)
        assert edge.src == plotter.id  # external source: the original Plotter
        assert edge.src_port == "pick_point"

    def test_group_shallow_copy_nothing_selected(
        self, editing: GraphEditingController
    ) -> None:
        assert editing.duplicate_shallow_selection() is None

    # -- group deep copy (skip ineligible with a terminal note) -------

    def test_group_deep_copy_mixed_selection(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        cached, dirty, plot = ArraySource(), ArraySource(), StubPlot()
        rig.add(cached, dirty, plot)
        cached.cache_policy = "always"
        rig.graph.evaluate([cached.id])
        assert cached.has_cache and not cached.dirty
        assert dirty.dirty  # never evaluated -> refused individually
        rig.model.select_many([cached.id, dirty.id, plot.id])

        new_ids = editing.duplicate_deep_selection()
        assert new_ids is not None and len(new_ids) == 1  # only 'cached'
        snap = rig.graph.node(new_ids[0])
        assert isinstance(snap, SnapshotNode)
        assert snap.payload is cached.cached_payload

        infos = [r for r in rig.terminal.records() if r.severity == "info"]
        assert any(
            "not snapshotable" in r.message and r.node_id == plot.id for r in infos
        )
        errors = rig.errors()
        assert any("Evaluate" in r.message for r in errors)
        assert not any("Evaluate now" in r.message for r in errors)

    def test_group_deep_copy_nothing_selected(
        self, editing: GraphEditingController
    ) -> None:
        assert editing.duplicate_deep_selection() is None

    def test_duplicate_deep_selection_payloads_pairs_ids_with_summaries(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Moved out of ``PvaMainWindow._on_graph_action`` for the app.py
        line budget -- a fresh Snapshot is clean and cached, so its
        payload summary is available immediately."""
        cached = ArraySource()
        rig.add(cached)
        cached.cache_policy = "always"
        rig.graph.evaluate([cached.id])
        rig.model.select_many([cached.id])
        pairs = editing.duplicate_deep_selection_payloads()
        assert len(pairs) == 1
        nid, summary = pairs[0]
        assert rig.graph.node(nid).payload is cached.cached_payload
        assert summary is not None and summary.kind == "array"


class TestCanDeepCopy:
    def test_dataset_and_primitive_producers_and_snapshot_are_eligible(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        arr, num, ds = ArraySource(), ValueNode(), DatasetSource()
        rig.add(arr, num, ds)
        snap = SnapshotNode(Array(np.arange(3.0)))
        rig.model.add_node(snap)
        assert editing.can_deep_copy(arr.id) is True
        assert editing.can_deep_copy(num.id) is True
        assert editing.can_deep_copy(ds.id) is True
        assert editing.can_deep_copy(snap.id) is True

    def test_generators_and_leaves_are_ineligible(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # can_deep_copy has no primitive(file) exclusion -- no node
        # emits that kind (a Reader holds its own path directly), so
        # the engine-handle/leaf exclusions are the only ones left.
        gen, plot, camera, exporter = (
            StubGenerator(),
            StubPlot(),
            CameraNode(),
            CsvExporterNode(),
        )
        rig.add(gen, plot, camera, exporter)
        assert editing.can_deep_copy(gen.id) is False
        assert editing.can_deep_copy(plot.id) is False
        assert editing.can_deep_copy(camera.id) is False
        assert editing.can_deep_copy(exporter.id) is False

    def test_spacecraft_read_eligible_spacecraft_generator_is_not(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # SpacecraftReadNode outputs dataset(stack) (eligible);
        # SpacecraftNode -- the root generator -- outputs
        # generator(spacecraft) (not).
        read, sc = SpacecraftReadNode(), SpacecraftNode()
        rig.add(read, sc)
        assert editing.can_deep_copy(read.id) is True
        assert editing.can_deep_copy(sc.id) is False


# ---------------------------------------------------------------------------
# Groups (SCHEMA, "Groups")
# ---------------------------------------------------------------------------


class TestEditingGroups:
    def test_whole_groups_delegates_to_base(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """``GraphEditingController.whole_groups`` delegates to base
        ``groups.whole_groups`` -- their results agree on a nested
        rig."""
        from _pva.base.groups import whole_groups as base_whole_groups

        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        inner = rig.model.add_group("Inner", [b.id])
        outer = rig.model.add_group("Outer", [a.id], children=[inner])
        ids = [a.id, b.id, c.id]
        assert editing.whole_groups(ids) == base_whole_groups(rig.graph, ids)
        assert editing.whole_groups(ids) == {inner, outer}

    def test_group_selection_creates_default_named_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        rig.model.select_many([a.id, b.id])
        gid = editing.group_selection()
        assert gid is not None
        group = rig.graph.group(gid)
        assert group.name == "Group"
        assert group.members == frozenset({a.id, b.id})
        assert rig.model.selection == (a.id, b.id)

    def test_group_selection_custom_name(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        rig.model.select_many([sid])
        gid = editing.group_selection("My Group")
        assert rig.graph.group(gid).name == "My Group"

    def test_group_nothing_selected_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.group_selection() is None
        assert rig.errors()

    def test_group_partial_selection_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Selecting *some* of an existing group's members plus a node
        outside it straddles the group's boundary -- refused."""
        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        rig.model.add_group("G", [a.id, b.id])
        rig.model.select_many([a.id, c.id])
        assert editing.group_selection() is None
        assert any("ungroup first" in r.message for r in rig.errors())

    def test_group_whole_group_plus_free_node_nests(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Selecting a *whole* existing group plus a free node is a
        valid nest: the existing group becomes a child of the new one
        (SCHEMA, "Groups")."""
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        inner = rig.model.add_group("G", [a.id])
        rig.model.select_many([a.id, b.id])
        outer = editing.group_selection("Outer")
        assert outer is not None
        assert rig.graph.group(inner).parent == outer
        assert rig.graph.group(outer).members == frozenset({b.id})
        assert rig.graph.all_members(outer) == frozenset({a.id, b.id})

    def test_group_subset_inside_a_group_makes_a_child(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Selecting a proper subset of one existing group's direct
        members (and nothing outside it) nests a new child group right
        there."""
        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        outer = rig.model.add_group("P", [a.id, b.id, c.id])
        rig.model.select_many([a.id, b.id])
        inner = editing.group_selection("Inner")
        assert inner is not None
        assert rig.graph.group(inner).parent == outer
        assert rig.graph.group(inner).members == frozenset({a.id, b.id})
        assert rig.graph.group(outer).members == frozenset({c.id})

    def test_ungroup_dissolves_every_outermost_touched_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Two unrelated (non-nested) top-level groups touched by
        disjoint parts of the selection are each outermost-touched
        (neither has a touched ancestor) -- both dissolve in one
        Ungroup (Ungroup is exactly one level, touched groups nested
        inside another touched one are left alone)."""
        a, b, c, d = ArraySource(), ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c, d)
        g1 = rig.model.add_group("G1", [a.id, b.id])
        g2 = rig.model.add_group("G2", [c.id])
        rig.model.select_many([a.id, c.id, d.id])
        gone = editing.ungroup_selection()
        assert gone == sorted([g1, g2])
        assert not rig.graph.has_group(g1) and not rig.graph.has_group(g2)
        assert set(rig.model.selection) == {a.id, b.id, c.id}

    def test_ungroup_selecting_a_whole_collapsed_parent_dissolves_only_it(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Selecting every node transitively inside a collapsed P (which
        nests child group C) touches both P and C, but only the
        outermost touched group -- P -- dissolves; C survives, now
        top-level."""
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        inner = rig.model.add_group("C", [a.id])
        outer = rig.model.add_group("P", [b.id], children=[inner])
        rig.model.select_many([a.id, b.id])  # every node transitively in P
        gone = editing.ungroup_selection()
        assert gone == [outer]
        assert not rig.graph.has_group(outer)
        assert rig.graph.has_group(inner)
        assert rig.graph.group(inner).parent is None
        assert set(rig.model.selection) == {a.id, b.id}

    def test_ungroup_dissolves_innermost_and_selects_transitive_members(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A selection landing inside a nested child touches only that
        child (its outer parent is never touched, since no node
        directly owned by the parent was selected) -- it alone
        dissolves (the outer one survives, its own members joined by
        the dissolved child's), and the dissolved group's *transitive*
        members end up selected."""
        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        outer = rig.model.add_group("P", [a.id, b.id, c.id])
        inner = rig.model.add_group("C", [a.id, b.id])
        rig.model.select_many([a.id])
        gone = editing.ungroup_selection()
        assert gone == [inner]
        assert not rig.graph.has_group(inner)
        assert rig.graph.has_group(outer)
        assert rig.graph.group(outer).members == frozenset({a.id, b.id, c.id})
        assert set(rig.model.selection) == {a.id, b.id}

    def test_ungroup_nothing_grouped_refused(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        rig.model.select_many([sid])
        assert editing.ungroup_selection() is None
        assert rig.errors()

    def test_collapse_and_rename_never_dirty(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        rig.graph.node(sid).mark_clean()
        gid = rig.model.add_group("G", [sid])
        dirtied: list[int] = []
        rig.model.nodeDirtied.connect(dirtied.append)
        editing.set_group_collapsed(gid, True)
        editing.rename_group(gid, "Renamed")
        assert rig.graph.group(gid).collapsed is True
        assert rig.graph.group(gid).name == "Renamed"
        assert rig.graph.node(sid).dirty is False
        assert dirtied == []

    def test_move_group_shifts_transitive_members_by_delta(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A nested child's own members move right along with the
        outer group's direct members (``Graph.all_members`` is
        transitive); a node outside the group is untouched."""
        a, b, other = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, other)
        rig.model.node_model(a.id).set_position(0.0, 0.0)
        rig.model.node_model(b.id).set_position(10.0, 10.0)
        rig.model.node_model(other.id).set_position(99.0, 99.0)
        inner = rig.model.add_group("Inner", [b.id])
        outer = rig.model.add_group("Outer", [a.id], children=[inner])

        assert editing.move_group(outer, 5.0, -3.0) is True
        assert rig.model.node_model(a.id).position == (5.0, -3.0)
        assert rig.model.node_model(b.id).position == (15.0, 7.0)
        assert rig.model.node_model(other.id).position == (99.0, 99.0)

    def test_move_group_unknown_returns_false_and_logs(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.move_group(999_999, 1.0, 1.0) is False
        assert rig.errors()

    def test_move_group_zero_delta_is_silent_success(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        rig.model.node_model(sid).set_position(3.0, 4.0)
        gid = rig.model.add_group("G", [sid])
        moved: list[tuple[float, float]] = []
        rig.model.node_model(sid).positionChanged.connect(
            lambda x, y: moved.append((x, y))
        )
        assert editing.move_group(gid, 0.0, 0.0) is True
        assert moved == []
        assert rig.model.node_model(sid).position == (3.0, 4.0)

    def _nudge_rig(self, rig: Rig, editing: GraphEditingController, count: int = 3):
        from _pva.base.nodes.primitives import NumberNode
        from _pva.controllers.history import HistoryController

        nodes = [NumberNode() for _ in range(count)]
        rig.add(*nodes)
        for i, node in enumerate(nodes):
            rig.model.node_model(node.id).set_position(10.0 * i, 20.0 * i)
        session = SessionController(rig.model, rig.terminal)
        history = HistoryController(rig.model, session, rig.terminal)
        editing.history = history
        return nodes, history

    def test_place_port_input_changes_side_with_an_undo_entry(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        _nodes, history = self._nudge_rig(rig, editing, 0)
        (apply_id,) = rig.add(ApplyNode())
        model = rig.model.node_model(apply_id)
        before = model.effective_input_side("x")
        side = "top" if before != "top" else "bottom"
        assert editing.place_port(apply_id, "input", "x", side) is True
        assert model.effective_input_side("x") == side
        assert model.effective_input_side("operand") == before
        history.undo()
        assert model.effective_input_side("x") == before

    def test_place_port_output_keeps_overrides(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        self._nudge_rig(rig, editing, 0)
        (apply_id,) = rig.add(ApplyNode())
        model = rig.model.node_model(apply_id)
        editing.place_port(apply_id, "input", "x", "top")
        assert editing.place_port(apply_id, "output", "out", "bottom") is True
        assert model.output_side == "bottom"
        assert model.port_sides == {"x": "top"}

    def test_place_port_bad_role_is_guarded(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (apply_id,) = rig.add(ApplyNode())
        assert editing.place_port(apply_id, "component", "x", "top") is False
        assert rig.errors()

    def test_move_selection_shifts_selected_only(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, b, other), _history = self._nudge_rig(rig, editing)
        rig.model.select_many([a.id, b.id])
        assert editing.move_selection(1.0, -2.0) is True
        assert rig.model.node_model(a.id).position == (1.0, -2.0)
        assert rig.model.node_model(b.id).position == (11.0, 18.0)
        assert rig.model.node_model(other.id).position == (20.0, 40.0)

    def test_move_selection_empty_records_nothing(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, _b, _c), history = self._nudge_rig(rig, editing)
        rig.model.select_many([])
        assert editing.move_selection(1.0, 0.0) is True
        assert rig.model.node_model(a.id).position == (0.0, 0.0)
        assert not history.can_undo

    def test_move_selection_zero_delta_records_nothing(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, _b, _c), history = self._nudge_rig(rig, editing)
        rig.model.select_many([a.id])
        assert editing.move_selection(0.0, 0.0) is True
        assert rig.model.node_model(a.id).position == (0.0, 0.0)
        assert not history.can_undo

    def test_move_selection_whole_group_moves_every_member(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, b, other), _history = self._nudge_rig(rig, editing)
        inner = rig.model.add_group("Inner", [b.id])
        rig.model.add_group("Outer", [a.id], children=[inner])
        rig.model.select_many([a.id, b.id])
        assert editing.move_selection(5.0, 5.0) is True
        assert rig.model.node_model(a.id).position == (5.0, 5.0)
        assert rig.model.node_model(b.id).position == (15.0, 25.0)
        assert rig.model.node_model(other.id).position == (20.0, 40.0)

    def test_move_selection_never_dirties(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, _b, _c), _history = self._nudge_rig(rig, editing)
        rig.graph.node(a.id).mark_clean()
        rig.model.select_many([a.id])
        dirtied: list[int] = []
        rig.model.nodeDirtied.connect(dirtied.append)
        assert editing.move_selection(1.0, 1.0) is True
        assert dirtied == []
        assert rig.graph.node(a.id).dirty is False

    def test_move_selection_burst_coalesces_into_one_entry(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, b, _c), history = self._nudge_rig(rig, editing)
        rig.model.select_many([a.id])
        for _ in range(3):
            assert editing.move_selection(1.0, 0.0) is True
        assert rig.model.node_model(a.id).position == (3.0, 0.0)
        assert history.undo_label == "Move"
        history.undo()
        assert not history.can_undo  # exactly one entry
        assert rig.model.node_model(a.id).position == (0.0, 0.0)

    def test_move_selection_new_selection_or_interleaved_edit_starts_new_entry(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a, b, _c), history = self._nudge_rig(rig, editing)
        rig.model.select_many([a.id])
        editing.move_selection(1.0, 0.0)
        rig.model.select_many([b.id])
        editing.move_selection(1.0, 0.0)
        history.undo()
        assert history.can_undo  # the first selection's entry remains
        history.undo()
        assert not history.can_undo

        history.clear()
        rig.model.select_many([a.id])
        editing.move_selection(1.0, 0.0)
        editing._record("Other")  # an unrelated recorded edit
        editing.move_selection(1.0, 0.0)
        labels = []
        while history.can_undo:
            labels.append(history.undo_label)
            history.undo()
        assert labels.count("Move") == 2

    def test_set_group_port_sides_valid_illegal_unknown(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        gid = rig.model.add_group("G", [sid])
        assert editing.set_group_port_sides(gid, "top", "bottom") is True
        assert rig.graph.group(gid).input_side == "top"
        assert rig.graph.group(gid).output_side == "bottom"

        assert editing.set_group_port_sides(gid, "diagonal", "right") is False
        assert rig.errors()
        assert rig.graph.group(gid).input_side == "top"

        rig.terminal.records()  # drain, so the next assertion is fresh
        assert editing.set_group_port_sides(999_999, "left", "right") is False
        assert rig.errors()

    def test_group_copy_and_template_carry_group_sides(
        self, rig: Rig, editing: GraphEditingController, tmp_path: Path
    ) -> None:
        # A registered node type (unlike the local ``ArraySource`` test
        # helper) -- template_from_graph refuses an unregistered type.
        a = NumberNode()
        rig.add(a)
        rig.model.add_group("G", [a.id], input_side="top", output_side="bottom")
        rig.model.select_many([a.id])

        copied_ids = editing.duplicate_shallow_selection()
        assert copied_ids is not None
        copied_group = rig.graph.group_of(copied_ids[0])
        assert copied_group is not None
        assert copied_group.input_side == "top"
        assert copied_group.output_side == "bottom"

        rig.model.select_many([a.id])
        tmpl = template_from_graph(rig.graph, [a.id], "T")
        assert tmpl.groups[0].input_side == "top"
        assert tmpl.groups[0].output_side == "bottom"
        root = editing.add_template(tmpl, anchor=(500.0, 500.0))
        assert root is not None
        # The single top-level recorded group covers every dropped
        # node, so it becomes the drop's root (renamed) -- its own
        # sides still carry through from the template.
        assert rig.graph.group(root).input_side == "top"
        assert rig.graph.group(root).output_side == "bottom"

    def test_deleting_every_member_deletes_the_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        gid = rig.model.add_group("G", [sid])
        rig.model.select_many([sid])
        editing.delete_selection()
        assert not rig.graph.has_group(gid)

    def test_shallow_copy_of_whole_group_clones_the_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        group = rig.graph.group(
            rig.model.add_group("Pair", [src.id, tap.id], collapsed=True)
        )
        rig.model.select_many([src.id, tap.id])
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        (new_group,) = [g for g in rig.graph.groups() if g.id != group.id]
        assert new_group.name == "Pair copy"
        assert new_group.collapsed is True
        assert new_group.members == frozenset(new_ids)

    def test_shallow_copy_partial_selection_makes_no_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.add_group("Pair", [src.id, tap.id])
        rig.model.select_many([tap.id])  # only part of the group
        editing.duplicate_shallow_selection()
        assert len(rig.graph.groups()) == 1  # only the original

    def test_deep_copy_groups_snapshots(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        a.cache_policy = "always"
        b.cache_policy = "always"
        rig.graph.evaluate([a.id, b.id])
        group = rig.graph.group(
            rig.model.add_group("Pair", [a.id, b.id], collapsed=True)
        )
        rig.model.select_many([a.id, b.id])
        new_ids = editing.duplicate_deep_selection()
        assert new_ids is not None and len(new_ids) == 2
        (new_group,) = [g for g in rig.graph.groups() if g.id != group.id]
        assert new_group.name == "Pair snapshot"
        assert new_group.collapsed is False
        assert new_group.members == frozenset(new_ids)

    def test_shallow_copy_of_nested_tree_recreates_it_deepest_first(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        inner = rig.model.add_group("Inner", [a.id])
        outer = rig.graph.group(rig.model.add_group("Outer", [b.id], children=[inner]))
        rig.model.select_many([a.id, b.id])
        new_ids = editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        new_groups = {g.id: g for g in rig.graph.groups() if g.id != outer.id}
        (new_inner_id,) = [g.id for g in new_groups.values() if g.name == "Inner copy"]
        (new_outer_id,) = [g.id for g in new_groups.values() if g.name == "Outer copy"]
        assert rig.graph.group(new_inner_id).parent == new_outer_id
        assert rig.graph.all_members(new_outer_id) == frozenset(new_ids)

    def test_deep_copy_of_nested_tree_partial_failure_skips_ancestors(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A snapshot-ineligible member anywhere in a nested subtree
        (a Plot has no data output) means neither its own group nor
        any ancestor is recreated."""
        a = ArraySource()
        plot = CsvExporterNode()  # not deep-copy eligible (output_kind None)
        rig.add(a, plot)
        a.cache_policy = "always"
        rig.graph.evaluate([a.id])
        inner = rig.model.add_group("Inner", [plot.id])
        rig.model.add_group("Outer", [a.id], children=[inner])
        rig.model.select_many([a.id, plot.id])
        editing.duplicate_deep_selection()
        names = {g.name for g in rig.graph.groups()}
        assert "Inner snapshot" not in names
        assert "Outer snapshot" not in names


class TestOptimizeLayout:
    """ "Optimize Layout" (Canvas tab).

    ``sizes``/``group_sizes``/``origin_provider`` stand in for the
    window's Qt-derived callables (``views/graph_actions.py``); no
    ``origin_provider`` mapping is needed unless a test actually builds
    a group, so most cases pass ``lambda gid: None`` for it.
    """

    @staticmethod
    def _sizes(*_ids: int, w: float = 100.0, h: float = 40.0):
        return lambda _node_id: (w, h)

    def test_whole_canvas_arranges_top_level_entities_left_to_right(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, tap = ArraySource(), TapNode()
        rig.add(a, tap)
        rig.model.connect(a.id, tap.id, "x")
        rig.model.node_model(a.id).set_position(500.0, 500.0)
        rig.model.node_model(tap.id).set_position(500.0, 500.0)

        ok = editing.optimize_layout(
            None,
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _gid: None,
        )
        assert ok is True

        ax, ay = rig.model.node_model(a.id).position
        tx, ty = rig.model.node_model(tap.id).position
        assert ax == 500.0  # min corner of the current positions
        assert ax < tx
        assert ay == ty

    def test_whole_canvas_ignores_event_edges(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, tap = XYZPlotterNode(), TapNode()
        rig.add(plotter, tap)
        rig.model.connect(plotter.id, tap.id, "x", src_port="pick_point")

        editing.optimize_layout(
            None,
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _gid: None,
        )
        px, _py = rig.model.node_model(plotter.id).position
        tx, _ty = rig.model.node_model(tap.id).position
        # An event edge carries no rank ordering: both stay rank-0
        # sources, sharing one column (stacked, not side by side).
        assert px == tx

    def test_group_direct_members_layout_is_idempotent_and_preserves_the_min_corner(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # Group mode anchors at the min corner over the direct
        # members' own current positions --
        # the same rule the whole-canvas mode uses -- never at the
        # group's own derived frame corner (that frame refits outward
        # from its members as they move, so anchoring on it would
        # drift a little further on every consecutive run instead of
        # settling to a fixed point).
        a, tap = ArraySource(), TapNode()
        rig.add(a, tap)
        rig.model.connect(a.id, tap.id, "x")
        rig.model.add_group("G", [a.id, tap.id])
        rig.model.node_model(a.id).set_position(500.0, 500.0)
        rig.model.node_model(tap.id).set_position(700.0, 900.0)
        rig.model.select_many([a.id, tap.id])  # a whole-group selection

        def _positions() -> tuple[tuple[float, float], tuple[float, float]]:
            return (
                rig.model.node_model(a.id).position,
                rig.model.node_model(tap.id).position,
            )

        def _min_corner() -> tuple[float, float]:
            (ax, ay), (tx, ty) = _positions()
            return (min(ax, tx), min(ay, ty))

        before_corner = _min_corner()

        ok = editing.optimize_layout(
            (a.id, tap.id),
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _group_id: None,
        )
        assert ok is True
        after_first = _positions()
        assert _min_corner() == before_corner  # the layout is a fixed point

        ok = editing.optimize_layout(
            (a.id, tap.id),
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _group_id: None,
        )
        assert ok is True
        assert _positions() == after_first  # idempotent: a second run changes nothing

    def test_partial_group_selection_moves_the_whole_subgroup_rigidly(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        x, y, z = ArraySource(), TapNode(), ArraySource()
        rig.add(x, y, z)
        rig.model.connect(x.id, y.id, "x")
        inner = rig.model.add_group("Inner", [x.id, y.id])
        rig.model.node_model(x.id).set_position(0.0, 0.0)
        rig.model.node_model(y.id).set_position(10.0, 0.0)
        rig.model.node_model(z.id).set_position(1000.0, 1000.0)
        gap = (
            rig.model.node_model(y.id).position[0]
            - rig.model.node_model(x.id).position[0]
        )

        # z is not part of Inner -- {x, y, z} is a partial selection at
        # the top level (Inner is fully covered, z is loose), not a
        # whole-group selection, so Inner collapses to one rigid unit
        # and z is its own unit alongside it.
        ok = editing.optimize_layout(
            (x.id, y.id, z.id),
            sizes=self._sizes(),
            group_sizes=lambda _gid: (100.0, 100.0),
            # A stand-in for the group's live scene-derived corner
            # (real code: GraphScene.group_frame_origin) -- only its
            # role as "Inner's current position" matters here, not its
            # value, since a rigid shift preserves internal gaps
            # regardless of the delta applied.
            origin_provider=(
                lambda group_id: (900.0, 900.0) if group_id == inner else None
            ),
        )
        assert ok is True
        # Inner's own internal arrangement (x before y) is untouched --
        # only rigidly shifted, so the gap between them survives.
        new_x = rig.model.node_model(x.id).position[0]
        new_y = rig.model.node_model(y.id).position[0]
        assert new_y - new_x == gap

    def test_two_or_fewer_units_is_a_noop(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (a_id,) = rig.add(ArraySource())
        before = rig.model.node_model(a_id).position
        ok = editing.optimize_layout(
            None,
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _gid: None,
        )
        assert ok is True
        assert rig.model.node_model(a_id).position == before

    def test_does_not_dirty(self, rig: Rig, editing: GraphEditingController) -> None:
        a, tap = ArraySource(), TapNode()
        rig.add(a, tap)
        rig.model.connect(a.id, tap.id, "x")
        rig.graph.node(a.id).mark_clean()
        rig.graph.node(tap.id).mark_clean()
        dirtied: list[int] = []
        rig.model.nodeDirtied.connect(dirtied.append)

        editing.optimize_layout(
            None,
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _gid: None,
        )
        assert dirtied == []
        assert rig.graph.node(a.id).dirty is False
        assert rig.graph.node(tap.id).dirty is False

    def test_records_one_history_entry_and_undo_restores_positions(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # A real, registered node type (unlike the local ArraySource/
        # TapNode test doubles): HistoryController.record snapshots
        # the whole session document, which needs every node
        # reloadable through NODE_REGISTRY (Rule 7) -- an unregistered
        # type fails the snapshot (logged), not the mutation, which
        # would otherwise make positions move with no entry to show
        # for it.
        from _pva.base.nodes.primitives import NumberNode
        from _pva.controllers.history import HistoryController

        a, b = NumberNode(), NumberNode()
        rig.add(a, b)
        rig.model.node_model(a.id).set_position(500.0, 500.0)
        rig.model.node_model(b.id).set_position(500.0, 500.0)
        before = {
            a.id: rig.model.node_model(a.id).position,
            b.id: rig.model.node_model(b.id).position,
        }

        session = SessionController(rig.model, rig.terminal)
        history = HistoryController(rig.model, session, rig.terminal)
        editing.history = history

        editing.optimize_layout(
            None,
            sizes=self._sizes(),
            group_sizes=lambda _gid: (0.0, 0.0),
            origin_provider=lambda _gid: None,
        )
        assert not rig.errors()
        assert rig.model.node_model(a.id).position != before[a.id] or (
            rig.model.node_model(b.id).position != before[b.id]
        )
        assert history.can_undo
        assert history.undo_label == "Optimize Layout"

        history.undo()
        assert not history.can_undo  # exactly one entry existed
        assert rig.model.node_model(a.id).position == before[a.id]
        assert rig.model.node_model(b.id).position == before[b.id]


class TestEditingDisplayAndSelection:
    def test_selection_routes_metrics_and_params(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src = ArraySource()
        rig.add(src)
        seen: list[object] = []
        editing.on_current_params = seen.append
        rig.model.select(src.id)
        assert rig.metrics.snapshot()["selected_id"] == src.id
        assert isinstance(editing.current_params, ParameterSetModel)
        assert editing.current_params.base is src.params
        assert seen == [editing.current_params]
        rig.model.deselect()
        assert editing.current_params is None
        assert rig.metrics.snapshot()["selected_id"] is None
        assert seen[-1] is None

    def test_param_edit_through_current_params_dirties(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src = ArraySource()
        rig.add(src)
        rig.graph.node(src.id).mark_clean()
        rig.model.select(src.id)
        editing.current_params.set_value("p", 2.5)
        assert rig.graph.node(src.id).dirty is True  # node wiring preserved


class TestPlotRelevanceWiring:
    """C3, SCHEMA § Plot relevance: ``GraphEditingController`` refreshes
    the current parameter pane's visible-row set on an edge/removal
    topology change touching the *selected* node."""

    def test_edge_added_on_selected_plot_emits_structure_changed(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, plot = DatasetSource(), PlotNode()
        rig.add(src, plot)
        rig.model.select(plot.id)
        seen: list[bool] = []
        editing.current_params.structureChanged.connect(lambda: seen.append(True))
        editing.request_connect(src.id, plot.id, "in")
        assert seen == [True]

    def test_edge_removed_on_selected_plot_emits_structure_changed(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, plot = DatasetSource(), PlotNode()
        rig.add(src, plot)
        rig.model.connect(src.id, plot.id, "in")
        rig.model.select(plot.id)
        seen: list[bool] = []
        editing.current_params.structureChanged.connect(lambda: seen.append(True))
        editing.request_disconnect(plot.id, "in")
        assert seen == [True]

    def test_edge_change_elsewhere_does_not_touch_current_params(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, plot, other_src, other_sink = (
            DatasetSource(),
            PlotNode(),
            ArraySource(),
            TapNode(),
        )
        rig.add(src, plot, other_src, other_sink)
        rig.model.select(plot.id)
        seen: list[bool] = []
        editing.current_params.structureChanged.connect(lambda: seen.append(True))
        editing.request_connect(other_src.id, other_sink.id, "x")
        assert seen == []

    def test_producer_removal_on_selected_plot_emits_structure_changed(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        src, plot = DatasetSource(), PlotNode()
        rig.add(src, plot)
        rig.model.connect(src.id, plot.id, "in")
        rig.model.select(plot.id)
        seen: list[bool] = []
        editing.current_params.structureChanged.connect(lambda: seen.append(True))
        editing.confirm_delete(src.id)
        assert seen == [True]


class TestOnPassCompleted:
    """SCHEMA § parameter ports:
    ``GraphEditingController.on_pass_completed`` refreshes the
    selected node's parameter pane, and only when that node was
    actually touched this pass."""

    def test_refreshes_selected_wired_node_after_evaluation(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        num, value = NumberNode(), FloatParamNode()
        rig.add(num, value)
        rig.model.base.expose_port(value.id, "p")  # catalog-eligible
        rig.model.connect(num.id, value.id, "p")
        value.params["p"].set_wired(5.0)  # simulate a completed pass's wiring
        rig.model.select(value.id)
        seen: list[str] = []
        editing.current_params.parameterChanged.connect(seen.append)

        editing.on_pass_completed(PassResult(evaluated=[value.id]), (value.id,))

        assert "p" in seen

    def test_refreshes_on_failure_too(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        num, value = NumberNode(), FloatParamNode()
        rig.add(num, value)
        rig.model.base.expose_port(value.id, "p")  # catalog-eligible
        rig.model.connect(num.id, value.id, "p")
        value.params["p"].set_wired(5.0)  # simulate a completed pass's wiring
        rig.model.select(value.id)
        seen: list[str] = []
        editing.current_params.parameterChanged.connect(seen.append)

        editing.on_pass_completed(PassResult(failed={value.id: "boom"}), (value.id,))

        assert "p" in seen

    def test_untouched_selected_node_not_refreshed(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        num, value, other = NumberNode(), FloatParamNode(), FloatParamNode()
        rig.add(num, value, other)
        rig.model.base.expose_port(value.id, "p")  # catalog-eligible
        rig.model.connect(num.id, value.id, "p")
        value.params["p"].set_wired(5.0)  # simulate a completed pass's wiring
        rig.model.select(value.id)
        seen: list[str] = []
        editing.current_params.parameterChanged.connect(seen.append)

        # A pass over an unrelated node must not touch the selected
        # node's pane, even though "p" is wired.
        editing.on_pass_completed(PassResult(evaluated=[other.id]), (other.id,))

        assert seen == []

    def test_noop_with_nothing_selected(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        num, value = NumberNode(), FloatParamNode()
        rig.add(num, value)
        rig.model.base.expose_port(value.id, "p")  # catalog-eligible
        rig.model.connect(num.id, value.id, "p")
        assert editing.current_params is None

        editing.on_pass_completed(
            PassResult(evaluated=[value.id]), (value.id,)
        )  # no raise

    def test_pass_clears_the_pending_note(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A note showing while domains are stale on first selection
        disappears once the node is actually evaluated -- the pane's
        model is not rebuilt, only re-rendered over the same instance
        (SCHEMA, "Interface refresh")."""
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.select(tap.id)
        assert editing.describe_selection((tap.id,)).note == (
            "Ranges and choices narrow after upstream evaluates."
        )
        model_before = editing.current_params
        seen: list[object] = []
        editing.on_current_params = seen.append

        result = rig.graph.evaluate([tap.id])
        editing.on_pass_completed(result, (tap.id,))

        assert tap.id in result.evaluated
        assert seen == [model_before]  # re-rendered over the unchanged model
        assert editing.current_params is model_before  # not rebuilt
        assert editing.describe_selection((tap.id,)).note is None

    def test_already_evaluated_node_with_no_note_is_not_rerendered(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A pass this frequent (one per edit) must not rebuild the
        whole form just because the selected node ran again -- only a
        note text change does that (scroll position, focus, and an
        in-progress drag on a spin box or slider all survive an
        unrelated, routine pass)."""
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.graph.evaluate([tap.id])  # first evaluation -- no note from here on
        rig.model.select(tap.id)
        assert editing.describe_selection((tap.id,)).note is None
        seen: list[object] = []
        editing.on_current_params = seen.append

        rig.graph.mark_dirty(tap.id)  # a routine edit triggers another pass
        result = rig.graph.evaluate([tap.id])
        editing.on_pass_completed(result, (tap.id,))

        assert tap.id in result.evaluated
        assert seen == []  # note unchanged (still None) -- no re-render

    def test_new_time_step_does_not_rerender_pane(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A pass landing on a different file leaves the form alone --
        the resolved file reaches the Terminal and the node card, never
        a rebuild of the editors (a stepped time field keeps focus)."""
        src, node = ArraySource(), NoteNode()
        rig.add(src, node)
        rig.model.connect(src.id, node.id, "x")
        rig.graph.evaluate([node.id])
        rig.model.select(node.id)
        model_before = editing.current_params
        seen: list[object] = []
        editing.on_current_params = seen.append

        node.sequence = 2046
        rig.graph.mark_dirty(node.id)
        result = rig.graph.evaluate([node.id])
        editing.on_pass_completed(result, (node.id,))
        assert seen == []
        assert editing.current_params is model_before


class TestStaleComponentEdges:
    """SCHEMA § "Node representation": ``GraphEditingController.
    on_pass_completed`` disconnects a component edge the moment its
    source's fresh pass summary stops offering that component --
    unrecorded in history (the edit that made the component disappear
    is what a later undo restores, edges included)."""

    def test_missing_component_pruned_offered_one_survives(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        grid, sink = GridScalarNode(), MultiDatasetFn()
        rig.add(grid, sink)
        stale = editing.connect_with_component(grid.id, sink.id, "a", "scale_theta")
        kept = editing.connect_with_component(grid.id, sink.id, "a", "values")
        assert stale is not None and kept is not None
        sink.mark_clean()  # isolate the assertion: dirty must come from the prune
        removed_signal: list[DataEdge] = []
        rig.model.edgeRemoved.connect(removed_signal.append)

        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(
                ComponentSummary(
                    name="values", role="value", shape=(4, 3, 2), dtype="float64", unit="G"
                ),
                ComponentSummary(
                    name="scale_r", role="scale", shape=(4,), dtype="float64", unit="R_sun"
                ),
            ),
        )
        editing.on_pass_completed(
            PassResult(evaluated=[grid.id], summaries={grid.id: summary}),
            (grid.id,),
        )

        consumers = rig.graph.consumers(grid.id)
        assert stale not in consumers
        assert kept in consumers
        assert removed_signal == [stale]
        assert sink.dirty is True

    def test_none_summary_prunes_every_component_edge_keeps_plain_ones(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        grid, sink, plain = GridScalarNode(), MultiDatasetFn(), TapNode()
        rig.add(grid, sink, plain)
        component_edge = editing.connect_with_component(grid.id, sink.id, "a", "values")
        plain_edge = rig.model.connect(grid.id, plain.id, "x")
        assert component_edge is not None

        editing.on_pass_completed(
            PassResult(evaluated=[grid.id], summaries={grid.id: None}),
            (grid.id,),
        )

        consumers = rig.graph.consumers(grid.id)
        assert component_edge not in consumers
        assert plain_edge in consumers

    def test_event_edges_and_unknown_annotations_untouched(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        plotter, tap = XYZPlotterNode(), TapNode()
        grid, sink = GridScalarNode(), MultiDatasetFn()
        other_grid, other_sink = GridScalarNode(), MultiDatasetFn()
        rig.add(plotter, tap, grid, sink, other_grid, other_sink)
        event_edge = rig.model.connect(plotter.id, tap.id, "x", src_port="pick_point")
        unknown_edge = editing.connect_with_component(grid.id, sink.id, "a", "values")
        absent_edge = editing.connect_with_component(
            other_grid.id, other_sink.id, "a", "values"
        )

        # ``plotter`` reports no components at all (``None``) and
        # ``grid`` an arbitrary annotation (no component information)
        # -- neither summary carries a component named "values" or
        # anything else, yet nothing is pruned off either one.
        # ``other_grid`` is absent from ``summaries`` entirely.
        editing.on_pass_completed(
            PassResult(
                evaluated=[plotter.id, grid.id],
                summaries={plotter.id: None, grid.id: object()},
            ),
            (plotter.id, grid.id),
        )

        assert event_edge in rig.graph.consumers(plotter.id)
        assert unknown_edge in rig.graph.consumers(grid.id)
        assert absent_edge in rig.graph.consumers(other_grid.id)

    def test_end_to_end_through_the_scheduler(
        self, rig: Rig, editing: GraphEditingController, synthetic_mas_dir: Path
    ) -> None:
        for seq in (1, 2, 3):
            shutil.copy(
                synthetic_mas_dir / f"br{seq:06d}.h5",
                synthetic_mas_dir / f"bt{seq:06d}.h5",
            )
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(synthetic_mas_dir))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        read, plot, plotter = ReadNode(), StubPlot(), XYZPlotterNode()
        rig.add(reader, read, plot, plotter)
        edge = editing.connect_with_component(reader.id, read.id, "reader", "bt")
        assert edge is not None
        rig.model.connect(read.id, plot.id, "in")
        rig.model.connect(plot.id, plotter.id, "scene")

        def _on_pass_completed(result: PassResult, roots: tuple[int, ...]) -> None:
            rig.results.append((result, roots))
            editing.on_pass_completed(result, roots)

        rig.scheduler.on_pass_completed = _on_pass_completed

        rig.scheduler.request_pass()
        first, _ = rig.results[-1]
        assert read.id not in first.failed
        assert isinstance(first.summaries[reader.id], PayloadSummary)
        assert {c.name for c in first.summaries[reader.id].components} == {"br", "bt"}
        assert edge in rig.graph.consumers(reader.id)

        reader.params.set("quantities", [{"name": "br"}])
        rig.scheduler.request_pass()
        second, _ = rig.results[-1]

        assert edge not in rig.graph.consumers(reader.id)
        assert read.id in second.failed or rig.graph.node(read.id).dirty

    def test_upstream_summary_prunes_stale_value_name(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        source, sink = GridScalarNode(), MultiDatasetFn()
        rig.add(source, sink)
        edge = editing.connect_with_component(source.id, sink.id, "a", "total")
        assert edge is not None

        summary = PayloadSummary(
            kind="vector_field",
            caption="vector field · vector",
            components=(
                ComponentSummary(name="br", role="value", shape=(), dtype="float64", unit=""),
                ComponentSummary(name="bt", role="value", shape=(), dtype="float64", unit=""),
            ),
        )
        editing.on_pass_completed(
            PassResult(evaluated=[source.id], summaries={source.id: summary}),
            (source.id,),
        )

        assert edge not in rig.graph.consumers(source.id)

    def test_source_switch_none_summary_prunes_quantity_edge(
        self, rig: Rig, editing: GraphEditingController, tmp_path: Path
    ) -> None:
        reader, read = MASFileNode(), ReadNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}])
        rig.add(reader, read)
        edge = editing.connect_with_component(reader.id, read.id, "reader", "br")
        assert edge is not None

        editing.on_pass_completed(
            PassResult(evaluated=[reader.id], summaries={reader.id: None}),
            (reader.id,),
        )

        assert edge not in rig.graph.consumers(reader.id)

    def test_summarize_failure_leaves_node_absent_from_summaries_edge_survives(
        self, rig: Rig, editing: GraphEditingController, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A payload description that raises must not read as "no
        components offered": the worker's ``_collect``
        (``_pva/controllers/worker.py``) leaves a summarizing failure
        out of ``PassResult.summaries`` entirely rather than mapping it
        to ``None`` -- a node absent from ``summaries`` is information
        the pruner already treats as "leave this node's wiring alone"
        (a failure must never strip wiring)."""
        src, tap, plot = plot_chain(rig)
        sink = MultiFn()
        rig.add(sink)
        edge = editing.connect_with_component(src.id, sink.id, "xs", "values")
        assert edge is not None

        original = worker_mod.summarize_payload

        def _raise_for_arrays(payload: object) -> object:
            if isinstance(payload, Array):
                raise RuntimeError("boom")
            return original(payload)

        monkeypatch.setattr(worker_mod, "summarize_payload", _raise_for_arrays)

        rig.scheduler.request_pass()
        result, roots = rig.results[-1]
        assert src.id in result.evaluated  # the pass otherwise completed
        assert src.id not in result.summaries

        editing.on_pass_completed(result, roots)

        assert edge in rig.graph.consumers(src.id)


class TestDescribeSelection:
    """``GraphEditingController.describe_selection`` -- the parameter
    pane's rendering decision, moved out of ``PvaMainWindow.
    _on_current_params`` for the app.py line budget."""

    def test_empty_selection(self, rig: Rig, editing: GraphEditingController) -> None:
        display = editing.describe_selection(())
        assert display.kind == "empty"

    def test_stale_id_reads_empty(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        display = editing.describe_selection((99999,))
        assert display.kind == "empty"

    def test_multi_selection_summarizes_count_and_any_deep(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), CsvExporterNode()
        rig.add(a, b)
        display = editing.describe_selection((a.id, b.id))
        assert display.kind == "multi"
        assert display.count == 2
        assert display.any_deep is True  # ArraySource is deep-copy eligible

    def test_single_selection_describes_the_node(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        display = editing.describe_selection((sid,))
        assert display.kind == "single"
        assert display.node_id == sid
        assert display.title == rig.graph.node(sid).title
        assert display.note is None
        assert display.deep_copy_enabled is True

    def test_single_selection_notes_pending_domains_and_builds_model(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Stale domains awaiting a first upstream evaluation get a
        note, not a placeholder that withholds the form -- the model
        still builds and connects (SCHEMA, "Interface refresh")."""
        src, tap = ArraySource(), TapNode()
        rig.add(src, tap)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.select(tap.id)
        display = editing.describe_selection((tap.id,))
        assert display.kind == "single"
        assert display.note == "Ranges and choices narrow after upstream evaluates."
        assert editing.current_params is not None

    def test_main_plotter_candidate_false_for_a_non_plotter(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        display = editing.describe_selection((sid,))
        assert display.main_plotter_candidate is False

    def test_main_plotter_candidate_true_for_a_non_main_plotter(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(RTPPlotterNode())
        display = editing.describe_selection((extra_id,))
        assert display.kind == "single"
        assert display.main_plotter_candidate is True

    def test_main_plotter_candidate_false_for_the_current_main(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        display = editing.describe_selection((main_id,))
        assert display.kind == "single"
        assert display.main_plotter_candidate is False

    def test_main_plotter_candidate_false_for_two_plotters(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(RTPPlotterNode())
        display = editing.describe_selection((main_id, extra_id))
        assert display.kind == "multi"
        assert display.main_plotter_candidate is False

    def test_single_snapshot_selection_carries_a_note(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        snap = SnapshotNode(Array(np.arange(3.0)))
        rig.model.add_node(snap)
        display = editing.describe_selection((snap.id,))
        assert display.kind == "single"
        assert display.note is not None and "Snapshot" in display.note

    def test_collapsed_group_selection_is_group_kind(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        gid = rig.model.add_group("G", [a.id, b.id], collapsed=True)
        display = editing.describe_selection((a.id, b.id))
        assert display.kind == "group"
        assert display.group_id == gid
        assert display.group_collapsed is True
        assert display.any_grouped is True
        assert display.title == "G"
        assert display.any_deep is True

    def test_expanded_multi_member_group_selection_is_group_kind(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        # len > 1 alone qualifies, even expanded (the small-decisions
        # rule: "group collapsed or len > 1").
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        gid = rig.model.add_group("G", [a.id, b.id], collapsed=False)
        display = editing.describe_selection((a.id, b.id))
        assert display.kind == "group"
        assert display.group_id == gid
        assert display.group_collapsed is False

    def test_expanded_singleton_group_shows_the_node_form(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        rig.model.add_group("G", [sid], collapsed=False)
        display = editing.describe_selection((sid,))
        assert display.kind == "single"
        assert display.any_grouped is True

    def test_collapsed_singleton_group_is_group_kind(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (sid,) = rig.add(ArraySource())
        gid = rig.model.add_group("G", [sid], collapsed=True)
        display = editing.describe_selection((sid,))
        assert display.kind == "group"
        assert display.group_id == gid
        assert display.title == "G"

    def test_partial_group_selection_is_multi_with_any_grouped(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        rig.model.add_group("G", [a.id, b.id])
        display = editing.describe_selection((a.id, c.id))
        assert display.kind == "multi"
        assert display.any_grouped is True

    def test_ungrouped_multi_selection_any_grouped_false(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        display = editing.describe_selection((a.id, b.id))
        assert display.kind == "multi"
        assert display.any_grouped is False

    def test_selection_matching_the_outer_group_prefers_it(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A selection that exactly spans a whole nested tree -- an
        "Outer" with no direct members of its own, wrapping "Inner"
        only, so both have the same transitive member set -- shows the
        **outermost** group, not the inner one."""
        a, b = ArraySource(), ArraySource()
        rig.add(a, b)
        inner = rig.model.add_group("Inner", [a.id, b.id])
        outer = rig.model.add_group("Outer", [], children=[inner])
        display = editing.describe_selection((a.id, b.id))
        assert display.kind == "group"
        assert display.group_id == outer
        assert display.title == "Outer"

    def test_selection_matching_only_the_inner_group(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """A selection matching the inner group but not the (bigger)
        outer one shows the inner group."""
        a, b, c = ArraySource(), ArraySource(), ArraySource()
        rig.add(a, b, c)
        inner = rig.model.add_group("Inner", [a.id, b.id])
        rig.model.add_group("Outer", [c.id], children=[inner])
        display = editing.describe_selection((a.id, b.id))
        assert display.kind == "group"
        assert display.group_id == inner
        assert display.title == "Inner"


class TestSetMainPlotter:
    """``GraphEditingController.set_main_plotter``: the Actions-menu
    route to the frame-switch machinery (``PlotViewport.set_frame``)
    otherwise reachable only by hand-editing a session's ``plotter:``
    key."""

    def test_sets_the_id_and_emits_once(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(RTPPlotterNode())
        emitted: list[int] = []
        rig.model.mainPlotterChanged.connect(emitted.append)

        assert editing.set_main_plotter(extra_id) is True
        assert rig.graph.main_plotter_id == extra_id
        assert emitted == [extra_id]

    def test_refuses_a_non_plotter(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (other_id,) = rig.add(ArraySource())
        assert editing.set_main_plotter(other_id) is False
        assert rig.graph.main_plotter_id == main_id
        assert rig.errors()  # guard-logged, not raised

    def test_refuses_the_current_main(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        assert editing.set_main_plotter(main_id) is False
        assert rig.errors()

    def test_refuses_an_unknown_id(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        assert editing.set_main_plotter(999_999) is False
        assert rig.errors()

    def test_a_second_plotter_is_unaffected(
        self, rig: Rig, editing: GraphEditingController
    ) -> None:
        """Promoting one extra Plotter never touches an uninvolved
        third one."""
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(RTPPlotterNode())
        (third_id,) = rig.add(XYZPlotterNode())
        assert editing.set_main_plotter(extra_id) is True
        assert rig.graph.main_plotter_id == extra_id
        assert third_id in rig.graph  # untouched, still present


class TestOnMainPlotterChangedHandler:
    """``views/menubar.py::on_main_plotter_changed`` -- the window-
    level ``GraphModel.mainPlotterChanged`` handler, kept out of
    ``app.py`` for its line budget. Drives it directly against a
    minimal fake window exposing exactly
    the surface it touches: ``core`` (the real ``ViewportController``),
    ``viewport_manager`` (a ``sync()`` recorder), ``viewport`` (the
    fixed main), and ``_apply_main_plotter_settings`` (the real one-
    liner ``PvaMainWindow`` carries, mirrored here since the point of
    this test is exercising the settings re-apply, not stubbing it
    away)."""

    class _StubViewportManager:
        def __init__(self) -> None:
            self.sync_calls = 0

        def sync(self) -> None:
            self.sync_calls += 1

    class _StubCameraTab:
        def __init__(self) -> None:
            self.refresh_calls = 0

        def refresh_binding(self) -> None:
            self.refresh_calls += 1

    class _StubPaneDocks:
        def __init__(self) -> None:
            self.camera_tab = TestOnMainPlotterChangedHandler._StubCameraTab()

    class _FakeWindow:
        def __init__(self, core: SimpleNamespace, viewport: RecordingViewport) -> None:
            self.core = core
            self.viewport_manager = (
                TestOnMainPlotterChangedHandler._StubViewportManager()
            )
            self.viewport = viewport
            self.pane_docks = TestOnMainPlotterChangedHandler._StubPaneDocks()

        def _apply_main_plotter_settings(self) -> None:
            graph = self.core.graph_model.base
            main_id = graph.main_plotter_id
            if main_id is not None and main_id in graph:
                self.core.viewport_ctrl.apply_plotter_settings(
                    graph.node(main_id), self.viewport
                )

    def _make(self, rig: Rig, main_id: int):
        vc = ViewportController(rig.model, rig.terminal)
        viewport = RecordingViewport()
        vc.viewport = viewport
        core = SimpleNamespace(viewport_ctrl=vc, graph_model=rig.model)
        window = self._FakeWindow(core, viewport)
        # Prime the settings-seen cache exactly like the app's own
        # construction/dirty-walk path would, before the swap.
        vc.apply_plotter_settings(rig.graph.node(main_id), viewport)
        return window, vc, viewport

    def test_set_frame_called_once_when_frames_differ(self, rig: Rig) -> None:
        from _pva.views.menubar import on_main_plotter_changed

        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(RTPPlotterNode())
        window, _vc, viewport = self._make(rig, main_id)
        rig.model.set_main_plotter_id(extra_id)

        on_main_plotter_changed(window, extra_id)

        assert viewport.set_frame_calls == ["spherical"]
        assert window.viewport_manager.sync_calls == 1
        # The Camera-tab rebind happens explicitly, from
        # this handler, after sync()/the settings re-apply above --
        # never left to the tab's own (earlier-connected) self-
        # subscription alone.
        assert window.pane_docks.camera_tab.refresh_calls == 1

    def test_set_frame_not_called_when_frames_equal(self, rig: Rig) -> None:
        from _pva.views.menubar import on_main_plotter_changed

        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(XYZPlotterNode())
        window, _vc, viewport = self._make(rig, main_id)
        rig.model.set_main_plotter_id(extra_id)

        on_main_plotter_changed(window, extra_id)

        assert viewport.set_frame_calls == []
        assert window.viewport_manager.sync_calls == 1
        assert window.pane_docks.camera_tab.refresh_calls == 1


# ---------------------------------------------------------------------------
# 5.2 — uinput
# ---------------------------------------------------------------------------


class TestUInput:
    def test_armed_pick_writes_vector_param_and_disarms(self, rig: Rig) -> None:
        # C2: Camera's position is now a VECTOR parameter -- a pick
        # writes the plain (r, t, p) tuple, not a comma string.
        camera = CameraNode()
        rig.add(camera)
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        assert controller.arm(camera.id, "position") is True
        assert controller.armed == (camera.id, "position")
        viewport.callback((1.0, 2.0, 3.0))
        assert camera.params["position"].value == (1.0, 2.0, 3.0)
        assert controller.armed is None
        assert viewport.disarms == 1

    def test_armed_pick_writes_comma_string_on_str_param(self, rig: Rig) -> None:
        # ManualArrayNode.values stays STR: a pick still writes
        # the canonical "r,t,p" comma form there.
        array = ManualArrayNode()
        rig.add(array)
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        controller.arm(array.id, "values")
        viewport.callback((1.0, 2.0, 3.0))
        assert array.params["values"].value == "1.0,2.0,3.0"

    def test_invalid_write_logged_and_disarmed(self, rig: Rig) -> None:
        target = ValueNode()  # FLOAT parameter cannot take a triple
        rig.add(target)
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        controller.arm(target.id, "p")
        viewport.callback((1.0, 2.0, 3.0))
        assert rig.errors()
        assert controller.armed is None

    def test_cancel_prevents_write(self, rig: Rig) -> None:
        camera = CameraNode()
        rig.add(camera)
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        controller.arm(camera.id, "position")
        controller.cancel()
        viewport.callback((1.0, 2.0, 3.0))  # a stale pick lands nowhere
        assert camera.params["position"].value is None

    def test_arm_unknown_parameter_logged(self, rig: Rig) -> None:
        (src,) = rig.add(ArraySource())
        controller = UInputController(rig.model, rig.terminal, PickViewport())
        assert controller.arm(src, "nope") is False
        assert "no parameter" in rig.errors()[0].message

    def test_arm_passes_default_one_shot_pick_options(
        self, rig: Rig, monkeypatch
    ) -> None:
        # picking.picker / picking.tolerance defaults ("point" / 0.025) --
        # isolated from the process-wide singleton via monkeypatch, not
        # the real get_settings().
        monkeypatch.setattr(uinput_mod, "get_settings", Settings)
        camera = CameraNode()
        rig.add(camera)
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        controller.arm(camera.id, "position")
        assert viewport.options == {"picker": "point", "tolerance": 0.025}

    def test_arm_passes_one_shot_pick_options_from_settings(
        self, rig: Rig, monkeypatch
    ) -> None:
        settings = Settings()
        settings.set("picking.picker", "cell")
        settings.set("picking.tolerance", 0.1)
        monkeypatch.setattr(uinput_mod, "get_settings", lambda: settings)
        camera = CameraNode()
        rig.add(camera)
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        controller.arm(camera.id, "position")
        assert viewport.options == {"picker": "cell", "tolerance": 0.1}

    def test_picked_point_feeds_launch_points(self, rig: Rig) -> None:
        """The full pick loop: an rtp pick lands in an Array node's
        pickable ``values`` parameter, and the evaluated Array is one
        valid launch point for the trace nodes' ``lps`` port."""
        array = ManualArrayNode()
        rig.add(array)
        assert array.params["values"].pickable is True
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        controller.arm(array.id, "values")
        viewport.callback((2.5, 1.2, 0.4))
        lps = launch_points_from(array.evaluate({}))
        assert lps.shape == (3, 1)
        np.testing.assert_allclose(lps[:, 0], [2.5, 1.2, 0.4])

    # -- arm_callback / arm_plotter_pick (the Camera tab's ⌖ buttons) --

    def test_arm_callback_delivers_rtp_and_disarms(self, rig: Rig) -> None:
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        received: list[tuple[float, float, float]] = []

        assert controller.arm_callback(received.append, viewport) is True
        assert controller.armed is None

        viewport.callback((1.0, 2.0, 3.0))

        assert received == [(1.0, 2.0, 3.0)]
        assert controller.armed is None
        assert viewport.disarms == 1

    def test_last_arm_wins_across_modes(self, rig: Rig) -> None:
        camera = CameraNode()
        rig.add(camera)
        main = PickViewport()
        other = PickViewport()
        controller = UInputController(rig.model, rig.terminal, main)
        received: list[tuple[float, float, float]] = []

        assert controller.arm(camera.id, "position") is True
        assert controller.arm_callback(received.append, other) is True
        assert controller.armed is None
        assert main.disarms == 1  # the superseded parameter target released it

        other.callback((1.0, 2.0, 3.0))
        assert received == [(1.0, 2.0, 3.0)]
        assert camera.params["position"].value != (1.0, 2.0, 3.0)

        assert controller.arm_callback(received.append, other) is True
        assert controller.arm(camera.id, "position") is True
        assert controller.armed == (camera.id, "position")
        assert other.disarms == 2  # the superseded callback target released it
        main.callback((4.0, 5.0, 6.0))
        assert camera.params["position"].value == (4.0, 5.0, 6.0)
        assert received == [(1.0, 2.0, 3.0)]

    def test_arm_callback_raising_callback_is_logged_not_raised(self, rig: Rig) -> None:
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)

        def _raise(_rtp: tuple[float, float, float]) -> None:
            raise ValueError("boom")

        controller.arm_callback(_raise, viewport)
        viewport.callback((1.0, 2.0, 3.0))

        (record,) = rig.errors()
        assert "uinput pick" in record.message
        assert "boom" in record.message

        # Disarmed afterward -- a second pick does nothing (no second
        # error record, no exception).
        viewport.callback((4.0, 5.0, 6.0))
        assert len(rig.errors()) == 1

    def test_cancel_clears_pending_callback(self, rig: Rig) -> None:
        viewport = PickViewport()
        controller = UInputController(rig.model, rig.terminal, viewport)
        received: list[tuple[float, float, float]] = []

        controller.arm_callback(received.append, viewport)
        controller.cancel()
        viewport.callback((1.0, 2.0, 3.0))  # a stale pick lands nowhere

        assert received == []

    def test_arm_plotter_pick_refuses_unresolved_viewport(self, rig: Rig) -> None:
        controller = UInputController(rig.model, rig.terminal)
        controller.resolve_viewport = lambda _node_id: None
        received: list[tuple[float, float, float]] = []

        assert controller.arm_plotter_pick(7, received.append) is False

        (record,) = rig.errors()
        assert "7" in record.message
        assert controller.armed is None

    def test_arm_plotter_pick_converts_xyz_via_pick_adapter(self, rig: Rig) -> None:
        class _FakePlotViewport:
            def __init__(self) -> None:
                self.frame = "cartesian"
                self.armed = None
                self.disarms = 0

            def arm_pick(self, callback, options=None) -> None:
                self.armed = callback

            def disarm_pick(self) -> None:
                self.disarms += 1

        fake_viewport = _FakePlotViewport()
        controller = UInputController(rig.model, rig.terminal)
        controller.resolve_viewport = lambda node_id: (
            fake_viewport if node_id == 3 else None
        )
        received: list[tuple[float, float, float]] = []

        assert controller.arm_plotter_pick(3, received.append) is True
        assert fake_viewport.armed is not None

        fake_viewport.armed((0.0, 0.0, 1.0))  # +z pole -> r=1, theta=0, phi=0

        (rtp,) = received
        assert rtp[0] == pytest.approx(1.0)
        assert rtp[1] == pytest.approx(0.0, abs=1e-9)
        assert fake_viewport.disarms == 1


class TestPickAdapterFrame:
    """``PickAdapter`` (``controllers/uinput.py``) converts a Cartesian pick to (r, t, p)
    only when the target viewport's ``frame`` is ``"cartesian"`` --
    on ``"spherical"``, the viewport's own payload is already the raw
    triple, passed straight through, "no transform anywhere"."""

    class _FrameViewport:
        def __init__(self, frame: str) -> None:
            self.frame = frame
            self.armed = None

        def arm_pick(self, callback, options=None) -> None:
            self.armed = callback

    def test_spherical_viewport_passes_the_triple_through_raw(self) -> None:
        from _pva.controllers.uinput import PickAdapter

        viewport = self._FrameViewport("spherical")
        adapter = PickAdapter(viewport)
        received: list[tuple[float, float, float]] = []
        adapter.arm_pick(received.append)
        viewport.armed((1.5, 0.75, 2.5))
        assert received == [(1.5, 0.75, 2.5)]

    def test_cartesian_viewport_still_converts_to_rtp(self) -> None:
        from _pva.controllers.uinput import PickAdapter

        viewport = self._FrameViewport("cartesian")
        adapter = PickAdapter(viewport)
        received: list[tuple[float, float, float]] = []
        adapter.arm_pick(received.append)
        viewport.armed((0.0, 0.0, 1.0))  # +z pole -> r=1, theta=0, phi=0
        (rtp,) = received
        assert rtp[0] == pytest.approx(1.0)
        assert rtp[1] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# ViewportController (moved out of app.py's PvaCore)
# ---------------------------------------------------------------------------


class TestViewportControllerConformance:
    def test_recorder_viewport_satisfies_viewport_like(self) -> None:
        assert isinstance(RecordingViewport(), ViewportLike)

    def test_bare_object_does_not_satisfy_viewport_like(self) -> None:
        assert not isinstance(object(), ViewportLike)

    def test_fake_without_set_pick_chords_is_not_viewport_like(self) -> None:
        """``set_pick_chords`` replaced ``set_pick_mode`` on
        the ``ViewportLike`` protocol -- a fake implementing every
        other method still fails the check."""

        class _Fake:
            def execute_spec(self, spec): ...
            def apply_camera(self, spec): ...
            def remove_actor(self, node_id): ...
            def set_pending(self, node_id, pending): ...
            def drop_node(self, node_id): ...
            def clear_scene(self): ...
            def enable_camera_events(self, callback): ...
            def disable_camera_events(self): ...
            def set_background(self, color): ...
            def set_show_axes(self, show): ...
            def set_show_sun(self, show): ...
            def set_grid_lines(self, spec): ...

        assert not isinstance(_Fake(), ViewportLike)

    def test_fake_without_set_depth_peeling_is_not_viewport_like(self) -> None:
        """``set_depth_peeling`` joined the ``ViewportLike``
        protocol -- a fake implementing every other method still fails
        the check."""

        class _Fake:
            def execute_spec(self, spec): ...
            def apply_camera(self, spec): ...
            def remove_actor(self, node_id): ...
            def set_pending(self, node_id, pending): ...
            def drop_node(self, node_id): ...
            def clear_scene(self): ...
            def set_pick_chords(self, chords): ...
            def enable_camera_events(self, callback): ...
            def disable_camera_events(self): ...
            def set_background(self, color): ...
            def set_show_axes(self, show): ...
            def set_show_sun(self, show): ...
            def set_grid_lines(self, spec): ...
            def set_mode_hint(self, text): ...
            def set_letterbox(self, aspect): ...

            @property
            def frame(self):
                return "cartesian"

            def set_frame(self, frame): ...

        assert not isinstance(_Fake(), ViewportLike)


class TestViewportControllerModeHint:
    """``set_mode_hint`` / ``owns_widget`` (SCHEMA, "Macros")."""

    def test_set_mode_hint_fans_out_to_main_and_docked(self, rig: Rig) -> None:
        vc = ViewportController(rig.model, rig.terminal)
        main = RecordingViewport()
        dock = RecordingViewport()
        vc.viewport = main
        vc.viewports[1] = dock
        vc.set_mode_hint("Macro mode")
        assert main.mode_hints == ["Macro mode"]
        assert dock.mode_hints == ["Macro mode"]
        vc.set_mode_hint(None)
        assert main.mode_hints == ["Macro mode", None]
        assert dock.mode_hints == ["Macro mode", None]

    def test_a_later_registered_viewport_gets_the_remembered_hint(
        self, rig: Rig
    ) -> None:
        """Mirrors ``docks.py``'s ``ViewportManager._add``: a freshly
        registered dock's first ``apply_plotter_settings`` call always
        applies (no prior settings-seen entry), which is exactly when
        it needs the currently-remembered hint."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        vc = ViewportController(rig.model, rig.terminal)
        vc.set_mode_hint("Macro mode")
        late = RecordingViewport()
        vc.apply_plotter_settings(node, late)
        assert late.mode_hints == ["Macro mode"]

    def test_owns_widget_true_for_main_and_docked(self, rig: Rig) -> None:
        vc = ViewportController(rig.model, rig.terminal)
        main = RecordingViewport()
        dock = RecordingViewport()
        vc.viewport = main
        vc.viewports[1] = dock
        assert vc.owns_widget(main)
        assert vc.owns_widget(dock)
        assert not vc.owns_widget(object())

    def test_plotter_for_widget_maps_main_and_docked(self, rig: Rig) -> None:
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        vc = ViewportController(rig.model, rig.terminal)
        main = RecordingViewport()
        dock = RecordingViewport()
        vc.viewport = main
        vc.viewports[7] = dock
        assert vc.plotter_for_widget(main) == main_id
        assert vc.plotter_for_widget(dock) == 7
        assert vc.plotter_for_widget(object()) is None

    def test_owns_widget_false_when_nothing_registered(self, rig: Rig) -> None:
        vc = ViewportController(rig.model, rig.terminal)
        assert not vc.owns_widget(object())

    def test_owns_widget_walks_the_qobject_parent_chain(self, rig: Rig) -> None:
        """Regression: the app-level filter hands
        ``owns_widget`` every QObject -- a QAction or QWindow made
        ``QWidget.isAncestorOf`` raise TypeError. The walk is by
        ``parent()`` identity, so a non-widget descendant counts and a
        foreign QObject is simply False."""
        from PySide6.QtCore import QObject
        from PySide6.QtGui import QAction

        vc = ViewportController(rig.model, rig.terminal)
        main = QObject()
        vc.viewport = main  # type: ignore[assignment]
        child = QObject(main)
        grandchild = QObject(child)
        assert vc.owns_widget(child)
        assert vc.owns_widget(grandchild)
        assert not vc.owns_widget(QAction())
        assert not vc.owns_widget(QObject())


class TestViewportControllerEvents:
    def test_emit_plotter_event_requests_exactly_one_pass(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        calls: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: calls.append("pass")
        )
        vc.auto_evaluate = True  # fires one catch-up pass on its own
        calls.clear()
        vc.emit_plotter_event(plotter_id, "pick_point", object())
        assert calls == ["pass"]

    def test_apply_plotter_settings_noops_on_an_unchanged_walk(self) -> None:
        """A dirty walk that merely reaches an already-applied Plotter
        (an upstream edit through its ``scene`` wiring, not a Plotter
        parameter edit) must not re-apply."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_mode is not None
        viewport.pick_mode = None  # detect a second (unwanted) call
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert viewport.pick_mode is None
        node.params.set("background", "#000000")  # a real settings change
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_mode is not None  # re-applied this time

    def test_apply_plotter_settings_reapplies_on_a_grid_edit(self) -> None:
        """The grid-lines spec is part of the idempotence key: editing
        a ``grid_*`` row of an XYZ Plotter with ``show_grid`` on
        re-applies it; a repeat with no change does not."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        node.params.set("show_grid", True)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert len(viewport.grid_lines) == 1
        assert viewport.grid_lines[0] == node.grid_lines_spec()
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert len(viewport.grid_lines) == 1
        node.params.set("grid_r", (1.0, 8.0))
        vc.apply_plotter_settings(node, viewport)
        assert len(viewport.grid_lines) == 2
        assert viewport.grid_lines[1].r[:2] == (1.0, 8.0)

    def test_apply_plotter_settings_reapplies_on_an_arming_change(self) -> None:
        """The derived-tuple sibling of the test above: an arming
        change (a holder's ``active`` flip, not a Plotter param) must
        also break the idempotence cache."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_mode[0] == "none"
        holder.params.set("active", True)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_mode[0] == "point"

    def test_apply_plotter_settings_reapplies_on_a_pick_option_edit(self) -> None:
        """The pick-options sibling of the arming-change test above:
        editing an active Pick Point's own option (``tolerance``),
        with the pick *mode* itself unchanged, must still re-invoke
        ``set_pick_mode`` -- otherwise an option edit would never reach
        the live viewport."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_options["tolerance"] == 0.025
        viewport.pick_mode = None  # detect a second (unwanted) call
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert viewport.pick_mode is None
        holder.params.set("tolerance", 0.5)  # an option edit, mode unchanged
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_mode is not None  # re-applied
        assert viewport.pick_options["tolerance"] == 0.5

    def test_apply_plotter_settings_reapplies_on_a_pick_through_edit(self) -> None:
        """The ``pick_through`` sibling of the pick-option idempotence
        test above."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_options["pick_through"] is False
        viewport.pick_mode = None  # detect a second (unwanted) call
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert viewport.pick_mode is None
        holder.params.set("pick_through", True)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_mode is not None  # re-applied
        assert viewport.pick_options["pick_through"] is True

    def test_forwarded_chords_equal_plotter_chords(self) -> None:
        """The whole table handed to ``set_pick_chords`` mirrors
        ``plotter_chords(...)`` exactly -- one ``(mode, options)`` pair
        per chord, no separate derivation."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        table = plotter_chords(rig.graph, plotter_id)
        assert set(viewport.pick_chords) == set(table)
        for chord, arming in table.items():
            mode, _callback, options, _target = viewport.pick_chords[chord]
            assert mode == arming.mode
            assert options == dict(arming.options)

    def test_chord_edit_reapplies_settings(self) -> None:
        """The sibling of the arming/pick-option idempotence
        tests above: editing an active holder's ``chord`` (mode/options
        otherwise unchanged) must break the cache too."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert set(viewport.pick_chords) == {"none"}
        viewport.pick_chords = {}  # detect a second (unwanted) call
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert viewport.pick_chords == {}
        holder.params.set("chord", "4")
        vc.apply_plotter_settings(node, viewport)
        assert set(viewport.pick_chords) == {"4"}

    def test_target_edit_reapplies_settings(self) -> None:
        """Because ``_PlotterSettings.chords`` embeds
        ``ChordArming`` (which carries ``target``), editing an
        active holder's ``target`` -- mode/options/chord otherwise
        unchanged -- re-arms automatically, with no separate
        idempotence-key field needed."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_chords["none"][3] is None
        viewport.pick_chords = {}  # detect a second (unwanted) call
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert viewport.pick_chords == {}
        holder.params["target"].narrow_choices(["any", "Plot (#5)"])
        holder.params.set("target", "Plot (#5)")
        vc.apply_plotter_settings(node, viewport)
        assert viewport.pick_chords["none"][3] == 5

    def test_two_chords_two_entries(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        point, mesh = PickPointHolder(), PickMeshHolder()
        rig.add(point, mesh)
        rig.model.connect(plotter_id, point.id, "event", src_port="pick_point")
        rig.model.connect(plotter_id, mesh.id, "event", src_port="pick_mesh")
        point.params.set("active", True)
        mesh.params.set("chord", "2")
        mesh.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert set(viewport.pick_chords) == {"none", "2"}
        assert viewport.pick_chords["none"][0] == "point"
        assert viewport.pick_chords["2"][0] == "mesh"

    def test_pick_callback_routes_only_to_its_chords_holders(self, rig: Rig) -> None:
        """A chord's own fired callback reaches only that chord's
        holders, and requests exactly one pass."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        a, b = PickPointHolder(), PickPointHolder()
        rig.add(a, b)
        rig.model.connect(plotter_id, a.id, "event", src_port="pick_point")
        rig.model.connect(plotter_id, b.id, "event", src_port="pick_point")
        a.params.set("active", True)  # chord "none"
        b.params.set("chord", "2")
        b.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        calls: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: calls.append("pass")
        )
        vc.auto_evaluate = True  # fires one catch-up pass on its own
        calls.clear()
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["2"]
        callback((1.0, 2.0, 3.0))
        assert b.dirty
        assert not a.dirty
        assert calls == ["pass"]

    def test_pick_callback_logs_the_position_for_holders_with_log_on(
        self, rig: Rig
    ) -> None:
        """A Pick Point holder's ``log`` param writes each
        firing's position (r / theta / phi in R_sun and degrees, plus
        the raw Cartesian triple on an XYZ Plotter) to the terminal,
        titled with the holder; a holder with ``log`` off is silent."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        quiet, loud = PickPointHolder(), PickPointHolder("Logger")
        rig.add(quiet, loud)
        for holder in (quiet, loud):
            rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
            holder.params.set("active", True)
        loud.params.set("log", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        before = len(rig.terminal.records())
        callback((0.0, 0.0, 2.0))
        records = rig.terminal.records()[before:]
        assert [r.node_id for r in records] == [loud.id]
        (record,) = records
        assert record.severity == "info"
        assert record.title == "Logger"
        assert "r = 2.0000 R_sun" in record.message
        assert "theta = 0.000 deg" in record.message
        assert "x, y, z = 0.0000, 0.0000, 2.0000" in record.message

    def test_pick_callback_logs_nothing_while_log_is_off(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter_id, holder_id, "event", src_port="pick_point")
        rig.graph.node(holder_id).params.set("active", True)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(rig.graph.node(plotter_id), viewport)
        before = len(rig.terminal.records())
        viewport.pick_chords["none"][1]((1.0, 0.0, 0.0))
        assert len(rig.terminal.records()) == before

    def test_pick_point_firing_carries_a_hit_value_array(self, rig: Rig) -> None:
        """A ``PickHits`` payload's ``hit`` array survives the
        conversion to the emitted ``dataset(stack)`` event payload."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter_id, holder_id, "event", src_port="pick_point")
        rig.graph.node(holder_id).params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        hits = PickHits([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1])
        callback(hits)
        result = rig.graph.evaluate([holder_id])
        stack = result.root_payloads[holder_id]
        np.testing.assert_array_equal(stack.values["hit"].value, [0, 1])

    def test_pick_point_bare_triple_still_fires_a_single_hit(self, rig: Rig) -> None:
        """A bare Cartesian triple (the pre-pick-through shape a
        headless caller might still hand the callback) coerces to one
        hit, index 0."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter_id, holder_id, "event", src_port="pick_point")
        rig.graph.node(holder_id).params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        callback((1.0, 0.0, 0.0))
        result = rig.graph.evaluate([holder_id])
        stack = result.root_payloads[holder_id]
        np.testing.assert_array_equal(stack.values["hit"].value, [0])

    @pytest.mark.parametrize("plotter_cls", [XYZPlotterNode, RTPPlotterNode])
    def test_pick_mesh_firing_carries_the_source_dataset_itself(
        self, rig: Rig, plotter_cls: type
    ) -> None:
        (plotter_id,) = rig.add(plotter_cls())
        (holder_id,) = rig.add(PickMeshHolder())
        rig.model.connect(plotter_id, holder_id, "event", src_port="pick_mesh")
        rig.graph.node(holder_id).params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        source = StackDataset(
            u.Quantity([1.0, 2.0], u.R_sun),
            u.Quantity([0.5, 0.6], u.rad),
            u.Quantity([0.1, 0.2], u.rad),
        )
        callback(MeshPick(7, source))
        result = rig.graph.evaluate([holder_id])
        assert result.root_payloads[holder_id] is source

    def test_pick_mesh_ignores_a_non_mesh_pick_payload_with_a_warning(
        self, rig: Rig
    ) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        (holder_id,) = rig.add(PickMeshHolder())
        rig.model.connect(plotter_id, holder_id, "event", src_port="pick_mesh")
        rig.graph.node(holder_id).params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        before = len(rig.terminal.records())
        callback(np.zeros((3, 3)))
        records = rig.terminal.records()[before:]
        (record,) = records
        assert record.severity == "warning"
        assert "ndarray" in record.message
        assert not rig.graph.node(holder_id).has_cache

    def test_log_pick_reports_the_nearest_hit_and_the_extra_count(
        self, rig: Rig
    ) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        (holder_id,) = rig.add(PickPointHolder("Logger"))
        rig.model.connect(plotter_id, holder_id, "event", src_port="pick_point")
        holder = rig.graph.node(holder_id)
        holder.params.set("active", True)
        holder.params.set("log", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal, request_pass=lambda: None)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        before = len(rig.terminal.records())
        hits = PickHits([[0.0, 0.0, 2.0], [0.0, 0.0, 3.0]], [0, 1])
        callback(hits)
        records = rig.terminal.records()[before:]
        (record,) = records
        assert "r = 2.0000 R_sun" in record.message
        assert "(+1 more hits along the ray)" in record.message

    def test_pick_callback_reaches_a_directly_wired_accumulator_on_any_chord(
        self, rig: Rig
    ) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder, acc = PickPointHolder(), AccumulatorNode()
        rig.add(holder, acc)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        rig.model.connect(plotter_id, acc.id, "x", src_port="pick_point")
        holder.params.set("chord", "3")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        _mode, callback, _options, _target = viewport.pick_chords["3"]
        callback((1.0, 0.0, 0.0))
        assert holder.dirty
        assert acc.dirty  # a non-holder consumer has no chord: any firing reaches it

    def test_accumulator_wired_after_apply_still_receives(self, rig: Rig) -> None:
        """``event_targets`` is computed at fire time, not baked into
        the callback at ``apply_plotter_settings`` time -- a consumer
        wired afterward still receives the next firing."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        (acc_id,) = rig.add(AccumulatorNode())
        rig.model.connect(plotter_id, acc_id, "x", src_port="pick_point")
        _mode, callback, _options, _target = viewport.pick_chords["none"]
        callback((1.0, 0.0, 0.0))
        assert rig.graph.node(acc_id).dirty

    def test_emit_plotter_event_targets_forwarded(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        a, b = PickPointHolder(), PickPointHolder()
        rig.add(a, b)
        rig.model.connect(plotter_id, a.id, "event", src_port="pick_point")
        rig.model.connect(plotter_id, b.id, "event", src_port="pick_point")
        vc = ViewportController(rig.model, rig.terminal)
        vc.emit_plotter_event(
            plotter_id, "pick_point", object(), targets=frozenset({a.id})
        )
        assert a.dirty
        assert not b.dirty

    def test_emit_plotter_event_without_targets_dirties_all(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        a, b = PickPointHolder(), PickPointHolder()
        rig.add(a, b)
        rig.model.connect(plotter_id, a.id, "event", src_port="pick_point")
        rig.model.connect(plotter_id, b.id, "event", src_port="pick_point")
        vc = ViewportController(rig.model, rig.terminal)
        vc.emit_plotter_event(plotter_id, "pick_point", object())  # targets=None
        assert a.dirty
        assert b.dirty


class TestAutoExecutionSwitch:
    """The Auto execution switch (SCHEMA "Auto execution"): off by
    default, every implicit trigger held while it is off, unchanged
    behavior while it is on."""

    def test_set_auto_evaluate_fires_hook_only_on_change(self, rig: Rig) -> None:
        changes: list[bool] = []
        passes: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: passes.append("pass")
        )
        vc.on_auto_evaluate_changed = changes.append
        assert vc.auto_evaluate is False
        vc.set_auto_evaluate(False)  # no-op: already off
        assert changes == []
        assert passes == []
        vc.set_auto_evaluate(True)
        assert changes == [True]
        assert passes == ["pass"]  # a catch-up pass on turning on
        vc.set_auto_evaluate(True)  # no-op: already on
        assert changes == [True]
        assert passes == ["pass"]
        vc.auto_evaluate = False  # the property setter routes through it too
        assert changes == [True, False]
        assert passes == ["pass"]  # turning off requests no pass

    def _wired_plot(self, rig: Rig) -> tuple[int, int, object]:
        (plotter_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        (plot_id,) = rig.add(StubPlot())
        rig.model.connect(plot_id, plotter_id, "scene")
        return plotter_id, plot_id, rig.graph.node(plot_id)

    def test_dirty_plot_held_and_pending_when_auto_off(self, rig: Rig) -> None:
        _plotter_id, plot_id, plot = self._wired_plot(rig)
        plot.mark_dirty()
        viewport = RecordingViewport()
        passes: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: passes.append("pass")
        )
        vc.viewport = viewport
        vc.on_node_dirtied(plot_id)
        assert passes == []
        assert (plot_id, True) in viewport.pending

    def test_dirty_plot_requests_a_pass_and_marks_nothing_when_auto_on(
        self, rig: Rig
    ) -> None:
        _plotter_id, plot_id, plot = self._wired_plot(rig)
        plot.mark_dirty()
        viewport = RecordingViewport()
        passes: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: passes.append("pass")
        )
        vc.viewport = viewport
        vc.auto_evaluate = True
        passes.clear()  # discard the turning-on catch-up pass
        vc.on_node_dirtied(plot_id)
        assert passes == ["pass"]
        assert viewport.pending == []

    def test_render_only_edit_held_when_auto_off(self, rig: Rig) -> None:
        _plotter_id, plot_id, plot = self._wired_plot(rig)
        plot.store_cache({"spec": 1})
        plot.mark_clean()
        viewport = RecordingViewport()
        now_calls: list[int] = []
        passes: list[str] = []
        vc = ViewportController(
            rig.model,
            rig.terminal,
            request_pass=lambda: passes.append("pass"),
            evaluate_now=now_calls.append,
        )
        vc.viewport = viewport
        vc.on_node_dirtied(plot_id)
        assert now_calls == []
        assert passes == []
        assert plot.dirty
        assert not plot.has_cache
        assert (plot_id, True) in viewport.pending

    def test_render_only_edit_unchanged_when_auto_on(self, rig: Rig) -> None:
        _plotter_id, plot_id, plot = self._wired_plot(rig)
        plot.store_cache({"spec": 1})
        plot.mark_clean()
        viewport = RecordingViewport()
        now_calls: list[int] = []
        vc = ViewportController(
            rig.model, rig.terminal, evaluate_now=now_calls.append
        )
        vc.viewport = viewport
        vc.auto_evaluate = True
        vc.on_node_dirtied(plot_id)
        assert now_calls == [plot_id]
        assert not plot.has_cache
        assert viewport.pending == []

    def _scene_rig(self, rig: Rig):
        """A dataset -> Plot chain, an unwired Plotter, and a controller
        whose pass request runs the scheduler and routes its commits."""
        (plotter_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        (src_id,) = rig.add(ArraySource())
        plot = SpecPlot()
        (plot_id,) = rig.add(plot)
        rig.model.connect(src_id, plot_id, "in")
        viewport = RecordingViewport()
        passes: list[str] = []
        vc_holder: list[ViewportController] = []

        def run_pass() -> None:
            passes.append("pass")
            rig.scheduler.request_pass()
            for root_id, payload in rig.commits:
                vc_holder[0].on_commit(root_id, payload)
            rig.commits.clear()

        vc = ViewportController(
            rig.model, rig.terminal, request_pass=run_pass
        )
        vc_holder.append(vc)
        vc.viewport = viewport
        rig.model.edgeAdded.connect(vc.on_edge_added)
        return plotter_id, plot, vc, viewport, passes

    def test_wiring_a_dirty_plot_into_a_plotter_renders_when_auto_on(
        self, rig: Rig
    ) -> None:
        plotter_id, plot, vc, viewport, passes = self._scene_rig(rig)
        vc.auto_evaluate = True
        passes.clear()
        rig.model.connect(plot.id, plotter_id, "scene")
        assert passes == ["pass"]
        assert [spec.node_id for spec in viewport.executed] == [plot.id]

    def test_wiring_a_dirty_plot_into_a_plotter_is_held_when_auto_off(
        self, rig: Rig
    ) -> None:
        plotter_id, plot, _vc, viewport, passes = self._scene_rig(rig)
        rig.model.connect(plot.id, plotter_id, "scene")
        assert passes == []
        assert viewport.executed == []
        assert (plot.id, True) in viewport.pending

    def test_wiring_a_clean_cached_plot_into_a_second_plotter_commits_it(
        self, rig: Rig
    ) -> None:
        plotter_id, plot, vc, viewport, _passes = self._scene_rig(rig)
        (second_id,) = rig.add(XYZPlotterNode())
        second_vp = RecordingViewport()
        vc.viewports[second_id] = second_vp
        rig.model.connect(plot.id, plotter_id, "scene")
        vc.auto_evaluate = True
        assert [s.node_id for s in viewport.executed] == [plot.id]
        plot.store_cache({"spec": 1})
        plot.mark_clean()
        viewport.executed.clear()
        evaluated: list[int] = []

        def evaluate_now(node_id: int) -> None:
            evaluated.append(node_id)
            rig.scheduler.request_pass()
            for root_id, payload in rig.commits:
                vc.on_commit(root_id, payload)
            rig.commits.clear()

        vc.evaluate_now = evaluate_now
        rig.model.connect(plot.id, second_id, "scene")
        assert evaluated == [plot.id]
        assert [s.node_id for s in second_vp.executed] == [plot.id]

    def test_rerender_all_held_when_auto_off(self, rig: Rig) -> None:
        _plotter_id, plot_id, plot = self._wired_plot(rig)
        plot.store_cache({"spec": 1})
        plot.mark_clean()
        viewport = RecordingViewport()
        many_calls: list[tuple[int, ...]] = []
        vc = ViewportController(
            rig.model,
            rig.terminal,
            evaluate_many=lambda ids: many_calls.append(tuple(ids)),
        )
        vc.viewport = viewport
        vc.rerender_all()
        assert many_calls == []
        assert plot.dirty
        assert not plot.has_cache
        assert (plot_id, True) in viewport.pending

    def test_rerender_all_unchanged_when_auto_on(self, rig: Rig) -> None:
        _plotter_id, plot_id, plot = self._wired_plot(rig)
        plot.store_cache({"spec": 1})
        plot.mark_clean()
        viewport = RecordingViewport()
        many_calls: list[tuple[int, ...]] = []
        vc = ViewportController(
            rig.model,
            rig.terminal,
            evaluate_many=lambda ids: many_calls.append(tuple(ids)),
        )
        vc.viewport = viewport
        vc.auto_evaluate = True
        vc.rerender_all()
        assert many_calls == [(plot_id,)]
        assert not plot.has_cache
        assert viewport.pending == []

    def test_emit_plotter_event_and_request_auto_pass_held_when_auto_off(
        self, rig: Rig
    ) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        passes: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: passes.append("pass")
        )
        vc.emit_plotter_event(plotter_id, "pick_point", object())
        vc.request_auto_pass()
        assert passes == []

    def test_emit_plotter_event_and_request_auto_pass_request_when_auto_on(
        self, rig: Rig
    ) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        passes: list[str] = []
        vc = ViewportController(
            rig.model, rig.terminal, request_pass=lambda: passes.append("pass")
        )
        vc.auto_evaluate = True
        passes.clear()  # discard the turning-on catch-up pass
        vc.emit_plotter_event(plotter_id, "pick_point", object())
        vc.request_auto_pass()
        assert passes == ["pass", "pass"]


class TestViewportControllerDepthPeeling:
    """``apply_plotter_settings`` applies the depth-peeling
    trio through the idempotence tuple, exactly like background/
    show_axes."""

    def test_applies_defaults_once(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.depth_peeling == [(False, 4, 0.0)]

    def test_no_second_call_on_an_unchanged_walk(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        vc.apply_plotter_settings(node, viewport)  # same settings: no-op
        assert viewport.depth_peeling == [(False, 4, 0.0)]

    def test_reapplies_on_enable(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        node.params.set("depth_peeling", True)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.depth_peeling == [(False, 4, 0.0), (True, 4, 0.0)]

    def test_reapplies_on_a_peels_edit(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        node.params.set("depth_peeling", True)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        node.params.set("peels", 8)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.depth_peeling[-1] == (True, 8, 0.0)

    def test_reapplies_on_disable(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        node.params.set("depth_peeling", True)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        node.params.set("depth_peeling", False)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.depth_peeling[-1] == (False, 4, 0.0)

    def test_applies_on_a_docked_viewport_too(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        dock = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.viewports[plotter_id] = dock
        vc.rearm_plotter(plotter_id)
        assert dock.depth_peeling == [(False, 4, 0.0)]
        node.params.set("depth_peeling", True)
        node.params.set("occlusion_ratio", 0.1)
        vc.rearm_plotter(plotter_id)
        assert dock.depth_peeling[-1] == (True, 4, 0.1)

    def test_rtp_plotter_also_depth_peels(self) -> None:
        rig = Rig()
        (plotter_id,) = rig.add(RTPPlotterNode())
        node = rig.graph.node(plotter_id)
        node.params.set("depth_peeling", True)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.depth_peeling == [(True, 4, 0.0)]


class TestViewportControllerRerenderAll:
    """``rerender_all`` (the Settings > Plotter Save hook,
    ``views/style_refresh.py``'s ``refresh_plotter_theme``): clears
    every Plot's cached spec and re-derives them all in one
    ``evaluate_many`` pass."""

    def test_rerender_all_clears_plot_caches_and_evaluates_once(self, rig: Rig) -> None:
        src1, plot1 = DatasetSource(), PlotNode()
        src2, plot2 = DatasetSource(), PlotNode()
        rig.add(src1, plot1, src2, plot2)
        rig.model.connect(src1.id, plot1.id, "in")
        rig.model.connect(src2.id, plot2.id, "in")
        plot1.store_cache("spec1")
        plot2.store_cache("spec2")
        calls: list[tuple[int, ...]] = []
        vc = ViewportController(
            rig.model, rig.terminal, evaluate_many=lambda ids: calls.append(tuple(ids))
        )
        vc.auto_evaluate = True

        vc.rerender_all()

        assert not plot1.has_cache
        assert not plot2.has_cache
        assert len(calls) == 1
        assert set(calls[0]) == {plot1.id, plot2.id}

    def test_no_plot_nodes_makes_no_call(self, rig: Rig) -> None:
        calls: list[tuple[int, ...]] = []
        vc = ViewportController(
            rig.model, rig.terminal, evaluate_many=lambda ids: calls.append(tuple(ids))
        )
        vc.rerender_all()
        assert calls == []

    def test_no_evaluate_many_does_not_raise(self, rig: Rig) -> None:
        src, plot = DatasetSource(), PlotNode()
        rig.add(src, plot)
        rig.model.connect(src.id, plot.id, "in")
        vc = ViewportController(rig.model, rig.terminal)
        vc.rerender_all()  # no raise, evaluate_many is None


class TestViewportControllerFrame:
    """``apply_plotter_settings`` switches a viewport's frame to match its Plotter node
    (a main-viewport Plotter-type swap), and the per-chord/camera pick
    callbacks it builds deliver a raw ``(r, t, p)`` triple -- not
    ``xyz_to_rtp``-converted -- for an RTP Plotter."""

    def test_frame_switch_calls_set_frame_once(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(RTPPlotterNode())
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        assert viewport.frame == "cartesian"
        vc = ViewportController(rig.model, rig.terminal)

        vc.apply_plotter_settings(node, viewport)
        assert viewport.set_frame_calls == ["spherical"]
        assert viewport.frame == "spherical"

        # A second, settings-unchanged call must not re-invoke set_frame.
        vc.apply_plotter_settings(node, viewport)
        assert viewport.set_frame_calls == ["spherical"]

    def test_matching_frame_never_calls_set_frame(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()  # already "cartesian"
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        assert viewport.set_frame_calls == []

    def test_rtp_pick_callback_delivers_the_raw_triple(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(RTPPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        (acc_id,) = rig.add(AccumulatorNode())
        rig.model.connect(plotter_id, acc_id, "x", src_port="pick_point")

        _mode, callback, _options, _target = viewport.pick_chords["none"]
        callback((1.5, 0.75, 2.5))  # the viewport's raw (r, t, p) payload

        result = rig.graph.evaluate([acc_id])
        stack = result.root_payloads[acc_id]
        assert stack.r.value[0] == pytest.approx(1.5)
        assert stack.t.value[0] == pytest.approx(0.75)
        assert stack.p.value[0] == pytest.approx(2.5)

    def test_xyz_pick_callback_still_converts_cartesian_to_rtp(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        holder = PickPointHolder()
        rig.add(holder)
        rig.model.connect(plotter_id, holder.id, "event", src_port="pick_point")
        holder.params.set("active", True)
        node = rig.graph.node(plotter_id)
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.apply_plotter_settings(node, viewport)
        (acc_id,) = rig.add(AccumulatorNode())
        rig.model.connect(plotter_id, acc_id, "x", src_port="pick_point")

        _mode, callback, _options, _target = viewport.pick_chords["none"]
        callback((0.0, 0.0, 1.0))  # +z pole -> r=1, theta=0, phi=0

        result = rig.graph.evaluate([acc_id])
        stack = result.root_payloads[acc_id]
        assert stack.r.value[0] == pytest.approx(1.0)
        assert stack.t.value[0] == pytest.approx(0.0, abs=1e-9)


class TestSceneFanOut:
    """A Plot/Camera fans out to every Plotter its ``scene`` wiring
    reaches (SCHEMA § Plotter): :func:`scene_plotters` resolves the
    ids, :meth:`ViewportController.viewports_for_root` pairs each with
    its live viewport, and ``on_commit``/``on_node_state`` loop over
    that list instead of picking the first Plotter found."""

    @staticmethod
    def _fanout(rig: Rig, n_extra: int = 1):
        """``src -> tap -> plot -> main Plotter`` plus ``n_extra``
        extra Plotters, every one wired to ``plot`` via ``scene``;
        returns ``(plot, main_id, extra_ids)``."""
        src, tap, plot, main = ArraySource(), TapNode(), StubPlot(), XYZPlotterNode()
        rig.add(src, tap, plot, main)
        rig.graph.main_plotter_id = main.id
        rig.model.connect(src.id, tap.id, "x")
        rig.model.connect(tap.id, plot.id, "in")
        rig.model.connect(plot.id, main.id, "scene")
        extra_ids = tuple(rig.add(*(XYZPlotterNode() for _ in range(n_extra))))
        for extra_id in extra_ids:
            rig.model.connect(plot.id, extra_id, "scene")
        return plot, main.id, extra_ids

    def test_scene_plotters_lists_every_wired_plotter_ascending(self, rig: Rig) -> None:
        plot, main_id, extra_ids = self._fanout(rig, n_extra=2)
        assert scene_plotters(rig.graph, plot.id) == tuple(
            sorted((main_id, *extra_ids))
        )

    def test_scene_plotters_empty_for_an_unwired_plot(self, rig: Rig) -> None:
        (plot,) = rig.add(StubPlot())
        assert scene_plotters(rig.graph, plot) == ()

    def test_scene_plotters_ignores_an_event_edge(self, rig: Rig) -> None:
        """A malformed edge with ``src_port`` set into a ``scene``
        port -- never produced by the real ``connect`` (Rule 1 refuses
        an unknown event on a Plot) -- must not count as scene wiring;
        constructed directly here to exercise the guard."""
        from _pva.base.graph import DataEdge

        plot, main_id, _extra_ids = self._fanout(rig, n_extra=0)
        (decoy_id,) = rig.add(XYZPlotterNode())
        fake = DataEdge(plot.id, decoy_id, "scene", None, "pick_point")
        rig.graph._out.setdefault(plot.id, []).append(fake)
        assert scene_plotters(rig.graph, plot.id) == (main_id,)

    def test_viewports_for_root_skips_plotters_without_a_live_viewport(
        self, rig: Rig
    ) -> None:
        plot, main_id, extra_ids = self._fanout(rig, n_extra=2)
        registered_id, _unregistered_id = extra_ids
        vc = ViewportController(rig.model, rig.terminal)
        main_vp = RecordingViewport()
        registered_vp = RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[registered_id] = registered_vp
        pairs = vc.viewports_for_root(plot.id)
        assert dict(pairs) == {main_id: main_vp, registered_id: registered_vp}

    def test_commit_render_spec_reaches_every_wired_viewport(self, rig: Rig) -> None:
        plot, _main_id, extra_ids = self._fanout(rig, n_extra=1)
        (extra_id,) = extra_ids
        vc = ViewportController(rig.model, rig.terminal)
        main_vp, extra_vp = RecordingViewport(), RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[extra_id] = extra_vp
        spec = RenderSpec(node_id=plot.id, call="add_2d_slice", data=None)

        vc.on_commit(plot.id, spec)

        assert main_vp.executed == [spec]
        assert extra_vp.executed == [spec]

    def test_commit_none_removes_from_every_wired_viewport(self, rig: Rig) -> None:
        plot, _main_id, extra_ids = self._fanout(rig, n_extra=1)
        (extra_id,) = extra_ids
        vc = ViewportController(rig.model, rig.terminal)
        main_vp, extra_vp = RecordingViewport(), RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[extra_id] = extra_vp

        vc.on_commit(plot.id, None)

        assert main_vp.removed == [plot.id]
        assert extra_vp.removed == [plot.id]

    def test_commit_camera_spec_applies_to_every_wired_viewport(self, rig: Rig) -> None:
        main, extra, camera = XYZPlotterNode(), XYZPlotterNode(), CameraNode()
        rig.add(main, extra, camera)
        rig.graph.main_plotter_id = main.id
        rig.model.connect(camera.id, main.id, "scene")
        rig.model.connect(camera.id, extra.id, "scene")
        vc = ViewportController(rig.model, rig.terminal)
        main_vp, extra_vp = RecordingViewport(), RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[extra.id] = extra_vp
        spec = CameraSpec(
            node_id=camera.id,
            position=(10.0, 0.0, 0.0),
            focal=None,
            active=True,
            focus_mode="explicit",
            los_view=None,
            fov_rmin=None,
            p_angle=None,
        )

        vc.on_commit(camera.id, spec)

        assert main_vp.cameras == [spec]
        assert extra_vp.cameras == [spec]

    def test_commit_failure_on_one_viewport_still_commits_the_other(
        self, rig: Rig
    ) -> None:
        plot, _main_id, extra_ids = self._fanout(rig, n_extra=1)
        (extra_id,) = extra_ids

        class _RaisingViewport(RecordingViewport):
            def execute_spec(self, spec: RenderSpec) -> None:
                raise RuntimeError("boom")

        vc = ViewportController(rig.model, rig.terminal)
        main_vp = _RaisingViewport()
        extra_vp = RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[extra_id] = extra_vp
        spec = RenderSpec(node_id=plot.id, call="add_2d_slice", data=None)

        vc.on_commit(plot.id, spec)

        assert extra_vp.executed == [spec]  # the other viewport still commits
        errors = [r for r in rig.terminal.records() if r.severity == "error"]
        assert len(errors) == 1

    def test_pending_state_reaches_every_wired_viewport(self, rig: Rig) -> None:
        plot, _main_id, extra_ids = self._fanout(rig, n_extra=1)
        (extra_id,) = extra_ids
        vc = ViewportController(rig.model, rig.terminal)
        main_vp, extra_vp = RecordingViewport(), RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[extra_id] = extra_vp

        vc.on_node_state(plot.id, "pending")

        assert main_vp.pending == [(plot.id, True)]
        assert extra_vp.pending == [(plot.id, True)]

    def test_unwiring_one_plotter_removes_only_there(self, rig: Rig) -> None:
        plot, _main_id, extra_ids = self._fanout(rig, n_extra=1)
        (extra_id,) = extra_ids
        vc = ViewportController(rig.model, rig.terminal)
        main_vp, extra_vp = RecordingViewport(), RecordingViewport()
        vc.viewport = main_vp
        vc.viewports[extra_id] = extra_vp

        edge = rig.model.disconnect(extra_id, "scene", src=plot.id)
        vc.on_edge_removed(edge)

        assert extra_vp.dropped == [plot.id]
        assert main_vp.dropped == []


class TestOnCommitLetterboxSmoke:
    """``on_commit`` still just forwards a committed ``CameraSpec`` to
    ``viewport.apply_camera(spec)`` for each wired Plotter -- so, with
    a single Plotter, this is a single smoke assertion that the fake's
    own ``apply_camera`` (mirroring ``_PickArming.apply_camera``'s
    letterbox arming) reaches ``set_letterbox`` with the LOS view's
    aspect.  ``TestSceneFanOut`` covers the multi-Plotter loop
    itself."""

    def test_los_camera_commit_reaches_the_letterbox_recorder(self, rig: Rig) -> None:
        from _pva.base.observer import los_aspect

        (plotter_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        (camera_id,) = rig.add(CameraNode())
        rig.model.connect(camera_id, plotter_id, "scene")
        viewport = RecordingViewport()
        vc = ViewportController(rig.model, rig.terminal)
        vc.viewport = viewport
        los = (-4.0, 4.0, -3.0, 3.0)
        spec = CameraSpec(
            node_id=camera_id,
            position=(10.0, 0.0, 0.0),
            focal=None,
            active=True,
            focus_mode="los",
            los_view=los,
            fov_rmin=None,
            p_angle=None,
        )
        vc.on_commit(camera_id, spec)
        assert viewport.cameras == [spec]
        assert viewport.letterbox == [los_aspect(los)]


class TestNotifyIgnoredCameraFocus:
    """A Camera node's LOS/FOV focus mode / p-angle are silently
    ignored by ``_PickArming.apply_camera``
    on a ``"spherical"`` viewport (no transform anywhere) -- previously
    invisible from the UI (an ungated ``focus_mode`` CHOICE).
    ``on_commit`` now surfaces that as one dedup'd Terminal notice per
    Plotter, reset once a later commit returns to a plain explicit,
    zero-p_angle pose."""

    @staticmethod
    def _spec(camera_id: int, **overrides) -> CameraSpec:
        fields: dict[str, object] = {
            "node_id": camera_id,
            "position": (10.0, 0.0, 0.0),
            "focal": None,
            "active": True,
            "focus_mode": "explicit",
            "los_view": None,
            "fov_rmin": None,
            "p_angle": None,
        }
        fields.update(overrides)
        return CameraSpec(**fields)

    def _rtp_rig(
        self, rig: Rig
    ) -> tuple[int, int, ViewportController, RecordingViewport]:
        (plotter_id,) = rig.add(RTPPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        (camera_id,) = rig.add(CameraNode())
        rig.model.connect(camera_id, plotter_id, "scene")
        viewport = RecordingViewport()
        viewport.frame = "spherical"
        vc = ViewportController(rig.model, rig.terminal)
        vc.viewport = viewport
        return plotter_id, camera_id, vc, viewport

    @staticmethod
    def _info_records(rig: Rig) -> list:
        return [r for r in rig.terminal.records() if r.severity == "info"]

    def test_los_focus_on_spherical_viewport_logs_one_notice(self, rig: Rig) -> None:
        _plotter_id, camera_id, vc, _viewport = self._rtp_rig(rig)
        vc.on_commit(
            camera_id,
            self._spec(camera_id, focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0)),
        )
        records = self._info_records(rig)
        assert len(records) == 1
        assert "RTP" in records[0].message

    def test_repeated_ignored_commits_do_not_spam(self, rig: Rig) -> None:
        """A camera drag re-commits the same ignored spec every frame
        -- must not append one Terminal record per frame."""
        _plotter_id, camera_id, vc, _viewport = self._rtp_rig(rig)
        for _ in range(3):
            vc.on_commit(
                camera_id,
                self._spec(
                    camera_id, focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0)
                ),
            )
        assert len(self._info_records(rig)) == 1

    def test_returning_to_explicit_resets_the_dedupe(self, rig: Rig) -> None:
        _plotter_id, camera_id, vc, _viewport = self._rtp_rig(rig)
        vc.on_commit(
            camera_id,
            self._spec(camera_id, focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0)),
        )
        vc.on_commit(camera_id, self._spec(camera_id, focus_mode="explicit"))
        vc.on_commit(
            camera_id,
            self._spec(camera_id, focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0)),
        )
        assert len(self._info_records(rig)) == 2

    def test_nonzero_p_angle_alone_triggers_the_notice(self, rig: Rig) -> None:
        _plotter_id, camera_id, vc, _viewport = self._rtp_rig(rig)
        vc.on_commit(
            camera_id, self._spec(camera_id, focus_mode="explicit", p_angle=15.0)
        )
        assert len(self._info_records(rig)) == 1

    def test_explicit_zero_or_none_p_angle_never_notifies(self, rig: Rig) -> None:
        _plotter_id, camera_id, vc, _viewport = self._rtp_rig(rig)
        vc.on_commit(
            camera_id, self._spec(camera_id, focus_mode="explicit", p_angle=0.0)
        )
        vc.on_commit(
            camera_id, self._spec(camera_id, focus_mode="explicit", p_angle=None)
        )
        assert self._info_records(rig) == []

    def test_cartesian_viewport_never_notifies(self, rig: Rig) -> None:
        (plotter_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        (camera_id,) = rig.add(CameraNode())
        rig.model.connect(camera_id, plotter_id, "scene")
        viewport = RecordingViewport()  # already "cartesian"
        vc = ViewportController(rig.model, rig.terminal)
        vc.viewport = viewport
        vc.on_commit(
            camera_id,
            self._spec(camera_id, focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0)),
        )
        assert self._info_records(rig) == []

    def test_inactive_spec_never_notifies(self, rig: Rig) -> None:
        _plotter_id, camera_id, vc, _viewport = self._rtp_rig(rig)
        vc.on_commit(
            camera_id,
            self._spec(
                camera_id,
                active=False,
                focus_mode="los",
                los_view=(-1.0, 1.0, -1.0, 1.0),
            ),
        )
        assert self._info_records(rig) == []

    def test_ignored_camera_focus_notice_is_per_plotter(self, rig: Rig) -> None:
        """The same Camera commit reaches two wired Plotters -- a
        spherical main and a cartesian extra: only the spherical one
        gets the notice, named by its own title; the cartesian one
        never does, and a repeat commit does not spam either."""
        (main_id,) = rig.add(RTPPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(XYZPlotterNode())
        (camera_id,) = rig.add(CameraNode())
        rig.model.connect(camera_id, main_id, "scene")
        rig.model.connect(camera_id, extra_id, "scene")
        main_vp = RecordingViewport()
        main_vp.frame = "spherical"
        extra_vp = RecordingViewport()  # already "cartesian"
        vc = ViewportController(rig.model, rig.terminal)
        vc.viewport = main_vp
        vc.viewports[extra_id] = extra_vp
        spec = self._spec(camera_id, focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0))

        vc.on_commit(camera_id, spec)
        records = self._info_records(rig)
        assert len(records) == 1
        assert rig.graph.node(main_id).title in records[0].message

        vc.on_commit(camera_id, spec)  # repeat: no spam
        assert len(self._info_records(rig)) == 1


# ---------------------------------------------------------------------------
# GraphEditingController.add_event_holder / pick exclusivity
# ---------------------------------------------------------------------------


class TestAddEventHolder:
    def _plotter(self, rig: Rig) -> tuple[PlotterNode, GraphEditingController]:
        (plotter_id,) = rig.add(XYZPlotterNode())
        editing = GraphEditingController(
            rig.model, rig.terminal, rig.metrics, cascade_step=32.0
        )
        editing.attach()
        return rig.graph.node(plotter_id), editing

    def test_adds_positions_wires_activates_and_selects(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        plotter.position = (10.0, 20.0)
        holder_id = editing.add_event_holder(plotter.id, "Pick Point")
        assert holder_id is not None
        holder = rig.graph.node(holder_id)
        assert isinstance(holder, PickPointHolder)
        assert holder.position == pytest.approx((10.0 + 128.0, 20.0))
        (edge,) = [e for e in rig.graph.consumers(plotter.id) if e.src_port is not None]
        assert edge.dst == holder_id and edge.src_port == "pick_point"
        assert holder.params["active"].value is True
        assert rig.model.selection == (holder_id,)

    def test_second_holder_stacks_below_the_first(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        first = editing.add_event_holder(plotter.id, "Pick Point")
        second = editing.add_event_holder(plotter.id, "Pick Mesh")
        assert rig.graph.node(second).position[1] > rig.graph.node(first).position[1]

    def test_unknown_type_name_errors_and_returns_none(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        assert editing.add_event_holder(plotter.id, "Bogus") is None
        assert rig.errors()

    def test_non_holder_type_name_errors_and_returns_none(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        assert editing.add_event_holder(plotter.id, "Camera") is None
        assert rig.errors()

    def test_non_plotter_node_id_errors_and_returns_none(self, rig: Rig) -> None:
        _plotter, editing = self._plotter(rig)
        (camera_id,) = rig.add(CameraNode())
        assert editing.add_event_holder(camera_id, "Pick Point") is None
        assert rig.errors()

    def test_unknown_plotter_id_errors_and_returns_none(self, rig: Rig) -> None:
        _plotter, editing = self._plotter(rig)
        assert editing.add_event_holder(999, "Pick Point") is None
        assert rig.errors()


class TestAddCameraNode:
    def _plotter(self, rig: Rig):
        from _pva.controllers.history import HistoryController

        (plotter_id,) = rig.add(XYZPlotterNode())
        editing = GraphEditingController(
            rig.model, rig.terminal, rig.metrics, cascade_step=32.0
        )
        editing.attach()
        session = SessionController(rig.model, rig.terminal)
        editing.history = HistoryController(rig.model, session, rig.terminal)
        return rig.graph.node(plotter_id), editing

    def test_adds_left_of_plotter_wires_activates_selects(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        plotter.position = (300.0, 20.0)
        node_id = editing.add_camera_node(plotter.id)
        assert node_id is not None
        node = rig.graph.node(node_id)
        assert isinstance(node, CameraNode)
        assert node.position == pytest.approx((300.0 - 128.0, 20.0))
        (edge,) = rig.graph.producers(plotter.id)
        assert (edge.src, edge.dst, edge.port) == (node_id, plotter.id, "scene")
        assert node.params["active"].value is True
        assert rig.model.selection == (node_id,)
        assert editing.history.undo_label == "Add Camera Node"

    def test_deactivates_other_active_cameras_on_that_plotter(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        first = editing.add_camera_node(plotter.id)
        assert rig.graph.node(first).params["active"].value is True
        second = editing.add_camera_node(plotter.id)
        assert rig.graph.node(first).params["active"].value is False
        assert rig.graph.node(second).params["active"].value is True

    def test_second_call_cascades_down(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        first = editing.add_camera_node(plotter.id)
        second = editing.add_camera_node(plotter.id)
        x1, y1 = rig.graph.node(first).position
        x2, y2 = rig.graph.node(second).position
        assert x2 == pytest.approx(x1)
        assert y2 == pytest.approx(y1 + 32.0)

    def test_non_plotter_id_returns_none_and_leaves_graph(self, rig: Rig) -> None:
        _plotter, editing = self._plotter(rig)
        (other_id,) = rig.add(CameraNode())
        before = sorted(n.id for n in rig.graph.nodes())
        assert editing.add_camera_node(other_id) is None
        assert sorted(n.id for n in rig.graph.nodes()) == before
        assert rig.errors()

    def test_seeded_from_camera_seed(self, rig: Rig) -> None:
        plotter, editing = self._plotter(rig)
        editing.camera_seed = lambda: {"position": (4.0, 5.0, 6.0)}
        node_id = editing.add_camera_node(plotter.id)
        assert rig.graph.node(node_id).params["position"].value == (4.0, 5.0, 6.0)


class TestPickExclusivity:
    def _wired(self, rig: Rig):
        (plotter_id,) = rig.add(XYZPlotterNode())
        editing = GraphEditingController(rig.model, rig.terminal, rig.metrics)
        editing.attach()
        return rig.graph.node(plotter_id), editing

    def test_point_then_mesh_deactivates_point(self, rig: Rig) -> None:
        plotter, editing = self._wired(rig)
        point_id = editing.add_event_holder(plotter.id, "Pick Point")
        mesh_id = editing.add_event_holder(plotter.id, "Pick Mesh")
        assert rig.graph.node(point_id).params["active"].value is False
        assert rig.graph.node(mesh_id).params["active"].value is True

    def test_two_point_holders_both_stay_active(self, rig: Rig) -> None:
        plotter, editing = self._wired(rig)
        first = editing.add_event_holder(plotter.id, "Pick Point")
        second = editing.add_event_holder(plotter.id, "Pick Point")
        assert rig.graph.node(first).params["active"].value is True
        assert rig.graph.node(second).params["active"].value is True

    def test_track_camera_never_deactivates_a_pick_holder(self, rig: Rig) -> None:
        plotter, editing = self._wired(rig)
        point_id = editing.add_event_holder(plotter.id, "Pick Point")
        editing.add_event_holder(plotter.id, "Track Camera")
        assert rig.graph.node(point_id).params["active"].value is True

    def test_reactivating_via_the_parameter_pane_path_still_excludes(
        self, rig: Rig
    ) -> None:
        """Exclusivity fires from any ``active`` edit, not just the
        "+" flow's own -- e.g. the parameter pane's checkbox."""
        plotter, editing = self._wired(rig)
        point_id = editing.add_event_holder(plotter.id, "Pick Point")
        mesh_id = editing.add_event_holder(plotter.id, "Pick Mesh")
        assert rig.graph.node(point_id).params["active"].value is False
        rig.graph.node(point_id).params.set("active", True)
        assert rig.graph.node(mesh_id).params["active"].value is False

    def test_exclusivity_fires_even_when_the_conflicting_holder_is_dirty(
        self, rig: Rig
    ) -> None:
        """Regression: a holder with nothing wired
        downstream is never a demand root, so once it fires it stays
        dirty forever -- exclusivity must not gate on the *other*
        holder's dirty flag either, or a point holder that already
        fired once would never be deactivated by a newly-activated
        mesh holder.  Also checks the live viewport actually re-arms
        to "mesh" as a result (not just the `active` flag flip)."""
        plotter, editing = self._wired(rig)
        vc = ViewportController(rig.model, rig.terminal)
        viewport = RecordingViewport()
        vc.viewport = viewport
        rig.graph.main_plotter_id = plotter.id
        rig.model.nodeDirtied.connect(vc.on_node_dirtied)

        point_id = editing.add_event_holder(plotter.id, "Pick Point")
        point = rig.graph.node(point_id)
        plotter.emit_event("pick_point", object())  # fires -> stays dirty
        assert point.dirty

        mesh_id = editing.add_event_holder(plotter.id, "Pick Mesh")
        assert point.params["active"].value is False
        assert rig.graph.node(mesh_id).params["active"].value is True
        assert viewport.pick_mode[0] == "mesh"

    def test_other_kind_on_a_different_chord_both_stay_active(self, rig: Rig) -> None:
        """Exclusivity is per Plotter *and* chord -- holders
        on different chords never conflict, even opposite-kind ones."""
        plotter, editing = self._wired(rig)
        point_id = editing.add_event_holder(plotter.id, "Pick Point")
        mesh_id = editing.add_event_holder(plotter.id, "Pick Mesh")
        # mesh (added second, chord "none") deactivated point on add.
        point = rig.graph.node(point_id)
        point.params.set("chord", "5")
        point.params.set("active", True)
        assert point.params["active"].value is True
        assert rig.graph.node(mesh_id).params["active"].value is True

    def test_moving_onto_an_occupied_chord_deactivates_the_other_kind(
        self, rig: Rig
    ) -> None:
        """A ``chord`` edit of an already-active holder is a report
        too: moving it onto an occupied chord re-checks and
        deactivates the other kind there immediately."""
        plotter, editing = self._wired(rig)
        point_id = editing.add_event_holder(plotter.id, "Pick Point")
        mesh_id = editing.add_event_holder(plotter.id, "Pick Mesh")
        point = rig.graph.node(point_id)
        mesh = rig.graph.node(mesh_id)
        point.params.set("chord", "5")
        point.params.set("active", True)  # both active now, different chords
        assert point.params["active"].value is True
        assert mesh.params["active"].value is True
        point.params.set("chord", "none")  # moves onto mesh's own chord
        assert point.params["active"].value is True
        assert mesh.params["active"].value is False


class TestViewportArmingEvents:
    """``ViewportController`` wired to a ``RecordingViewport``:
    pick-mode transitions on an ``active`` flip, ``edgeAdded``,
    ``edgeRemoved``, and holder removal; camera events only with an
    active Track Camera holder."""

    def _wired(self, rig: Rig):
        (plotter_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        vc = ViewportController(rig.model, rig.terminal)
        viewport = RecordingViewport()
        vc.viewport = viewport
        rig.model.nodeDirtied.connect(vc.on_node_dirtied)
        rig.model.edgeAdded.connect(vc.on_edge_added)
        rig.model.edgeRemoved.connect(vc.on_edge_removed)
        rig.model.nodeRemoved.connect(vc.on_node_removed)
        return rig.graph.node(plotter_id), vc, viewport

    def test_active_flip_transitions_pick_mode(self, rig: Rig) -> None:
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        assert viewport.pick_mode[0] == "none"
        rig.graph.node(holder_id).params.set("active", True)
        assert viewport.pick_mode[0] == "point"
        rig.graph.node(holder_id).params.set("active", False)
        assert viewport.pick_mode[0] == "none"

    def test_active_edit_disarms_even_after_a_firing_leaves_it_dirty(
        self, rig: Rig
    ) -> None:
        """Regression: a holder with nothing wired
        downstream is never a demand root, so after it fires it stays
        dirty forever -- the re-arm-on-dirtied branch must not gate on
        the holder's own dirty flag, or a later ``active`` edit (e.g.
        unchecking Active on a picked-but-unwired holder) would never
        reach the viewport."""
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        holder = rig.graph.node(holder_id)
        holder.params.set("active", True)
        assert viewport.pick_mode[0] == "point"
        plotter.emit_event("pick_point", object())  # fires; nothing pulls it
        assert holder.dirty
        holder.params.set("active", False)
        assert viewport.pick_mode[0] == "none"

    def test_edge_added_rearms(self, rig: Rig) -> None:
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickMeshHolder())
        rig.graph.node(holder_id).params.set("active", True)
        assert viewport.pick_mode is None  # not wired to any Plotter yet
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_mesh")
        assert viewport.pick_mode[0] == "mesh"

    def test_edge_removed_rearms(self, rig: Rig) -> None:
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        rig.graph.node(holder_id).params.set("active", True)
        assert viewport.pick_mode[0] == "point"
        rig.model.disconnect(holder_id, "event", src=plotter.id)
        assert viewport.pick_mode[0] == "none"

    def test_scene_edge_added_refreshes_holder_target_choices(self, rig: Rig) -> None:
        """A Plot wired into the Plotter's ``scene`` port
        widens every wired holder's ``target`` choices -- even though
        a ``scene`` edge is not itself an arming edge (never reaches
        ``rearm_plotter`` through ``on_edge_added``'s event-edge
        branch)."""
        from _pva.base.arming import format_pick_target

        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        holder = rig.graph.node(holder_id)
        assert holder.params["target"].choices == ["any"]
        src, tap, plot = ArraySource(), TapNode(), StubPlot()
        rig.add(src, tap, plot)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.connect(tap.id, plot.id, "in")
        rig.model.connect(plot.id, plotter.id, "scene")
        assert holder.params["target"].choices == ["any", format_pick_target(plot)]

    def test_scene_edge_removed_refreshes_holder_target_choices(self, rig: Rig) -> None:
        from _pva.base.arming import format_pick_target

        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        holder = rig.graph.node(holder_id)
        src, tap, plot = ArraySource(), TapNode(), StubPlot()
        rig.add(src, tap, plot)
        rig.model.connect(src.id, tap.id, "x")
        rig.model.connect(tap.id, plot.id, "in")
        rig.model.connect(plot.id, plotter.id, "scene")
        holder.params.set("target", format_pick_target(plot))
        rig.model.disconnect(plotter.id, "scene", src=plot.id)
        assert holder.params["target"].choices == ["any"]
        assert holder.params["target"].value == "any"

    def test_holder_removal_rearms(self, rig: Rig) -> None:
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        rig.graph.node(holder_id).params.set("active", True)
        assert viewport.pick_mode[0] == "point"
        rig.model.remove_node(holder_id)
        assert viewport.pick_mode[0] == "none"

    def test_chord_edit_rearms_live_viewport(self, rig: Rig) -> None:
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(PickPointHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="pick_point")
        holder = rig.graph.node(holder_id)
        holder.params.set("active", True)
        assert set(viewport.pick_chords) == {"none"}
        holder.params.set("chord", "6")
        assert set(viewport.pick_chords) == {"6"}

    def test_camera_events_only_with_an_active_track_camera(self, rig: Rig) -> None:
        plotter, vc, viewport = self._wired(rig)
        (holder_id,) = rig.add(TrackCameraHolder())
        rig.model.connect(plotter.id, holder_id, "event", src_port="camera")
        assert viewport.camera_events is None
        rig.graph.node(holder_id).params.set("active", True)
        assert viewport.camera_events is not None
        rig.graph.node(holder_id).params.set("active", False)
        assert viewport.camera_events is None


# ---------------------------------------------------------------------------
# 5.3 — session
# ---------------------------------------------------------------------------


class TestSession:
    def test_registry_populated_by_import(self) -> None:
        import _pva.controllers.session  # noqa: F401 -- the side effect

        for type_name in ("Read", "MAS File", "Tracer", "Plot", "Camera"):
            assert type_name in NODE_REGISTRY

    def _build_rig(
        self,
    ) -> tuple[Rig, GraphEditingController, SessionController, int, int]:
        rig = Rig()
        array = ManualArrayNode()
        array.params.set("values", "1, 2, 3")
        camera = CameraNode()
        plotter = XYZPlotterNode()
        rig.add(array, camera, plotter)
        rig.model.base.expose_port(camera.id, "pos")  # catalog-eligible
        rig.model.connect(array.id, camera.id, "pos")
        rig.model.connect(camera.id, plotter.id, "scene")
        camera.params.set("active", True)
        rig.graph.main_plotter_id = plotter.id
        editing = GraphEditingController(rig.model, rig.terminal, rig.metrics)
        editing.attach()
        session = SessionController(
            rig.model,
            rig.terminal,
            scheduler=rig.scheduler,
            dependents=(editing,),
        )
        return rig, editing, session, array.id, camera.id

    def test_save_load_round_trip_re_evaluates(self, tmp_path: Path) -> None:
        rig, editing, session, array_id, camera_id = self._build_rig()
        written = session.save(tmp_path / "scene")
        assert written is not None and written.suffix == ".pyv"

        old_model = session.graph_model
        loaded = session.load(written)
        assert loaded is not None
        fresh, camera = loaded
        # Fresh GraphModel constructed (the reported rebind approach).
        assert fresh is not old_model
        assert session.graph_model is fresh
        assert fresh.subscribed
        assert not old_model.subscribed
        # Ids preserved (array, camera, plotter); dependents + scheduler
        # rebound.
        loaded_ids = {node.id for node in fresh.base.nodes()}
        assert loaded_ids.issuperset({array_id, camera_id})
        assert len(loaded_ids) == 3
        assert editing.graph_model is fresh
        assert rig.scheduler.graph is fresh.base
        # Rule 7: the load requested a full pass — the active camera's
        # connected port re-evaluated and committed.
        committed = dict(rig.commits)
        assert camera_id in committed
        spec = committed[camera_id]
        assert isinstance(spec, CameraSpec)
        assert spec.position == (1.0, 2.0, 3.0)
        # Session state restored.
        assert camera == camera_id

    def test_load_failure_replaces_nothing(self, tmp_path: Path) -> None:
        rig, editing, session, *_ = self._build_rig()
        before = session.graph_model
        assert session.load(tmp_path / "missing.pyv") is None
        assert session.graph_model is before
        assert rig.errors()

    def test_active_camera_id(self) -> None:
        rig, _, session, _, cam = self._build_rig()
        assert session.active_camera_id() == cam
        rig.graph.node(cam).params.set("active", False)
        assert session.active_camera_id() is None

    @staticmethod
    def _viewport(plotter_id: int) -> object:
        from _pva.base.session import ViewportCamera

        pose = {
            "position": [1.0, 2.0, 3.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 30.0,
            "parallel": False,
        }
        return ViewportCamera(plotter_id, pose, "fov", True, 1.5)

    def test_collect_viewports_lands_in_saved_file(self, tmp_path: Path) -> None:
        import yaml

        rig, _, session, *_ = self._build_rig()
        pid = rig.graph.main_plotter_id
        vc = self._viewport(pid)
        session.collect_viewports = lambda: [vc]
        written = session.save(tmp_path / "scene")
        doc = yaml.safe_load(written.read_text(encoding="utf-8"))
        assert [e["plotter"] for e in doc["viewports"]] == [pid]
        assert doc["viewports"][0]["view"] == "fov"
        assert doc["viewports"][0]["letterbox"] == 1.5
        # An as-copy save includes them too.
        copy = session.save(tmp_path / "copy", as_copy=True)
        copy_doc = yaml.safe_load(copy.read_text(encoding="utf-8"))
        assert len(copy_doc["viewports"]) == 1

    def test_restore_viewports_after_graph_replaced_and_not_on_new(
        self, tmp_path: Path
    ) -> None:
        rig, _, session, *_ = self._build_rig()
        vc = self._viewport(rig.graph.main_plotter_id)
        session.collect_viewports = lambda: [vc]
        written = session.save(tmp_path / "scene")
        assert not session.is_modified()

        order: list[object] = []
        session.on_graph_replaced = lambda model: order.append("replaced")
        session.restore_viewports = lambda entries: order.append(tuple(entries))
        assert session.load(written) is not None
        assert order == ["replaced", (vc,)]
        assert not session.is_modified()

        order.clear()
        session.new_session()
        assert order == ["replaced"]

    def test_restore_viewports_not_called_without_entries(
        self, tmp_path: Path
    ) -> None:
        _rig, _, session, *_ = self._build_rig()
        written = session.save(tmp_path / "scene")
        calls: list[object] = []
        session.restore_viewports = calls.append
        assert session.load(written) is not None
        assert calls == []


# ---------------------------------------------------------------------------
# SessionController: current_path, new_session, unsaved-changes tracking
# (File menu / Settings window plan)
# ---------------------------------------------------------------------------


class TestSessionCurrentPathAndModified:
    def _build_rig(
        self,
    ) -> tuple[Rig, GraphEditingController, SessionController]:
        rig = Rig()
        array = ManualArrayNode()
        array.params.set("values", "1, 2, 3")
        plotter = XYZPlotterNode()
        rig.add(array, plotter)
        rig.graph.main_plotter_id = plotter.id
        editing = GraphEditingController(rig.model, rig.terminal, rig.metrics)
        editing.attach()
        session = SessionController(
            rig.model, rig.terminal, scheduler=rig.scheduler, dependents=(editing,)
        )
        return rig, editing, session

    def test_save_sets_current_path(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        assert session.current_path == written

    def test_load_sets_current_path(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        session.current_path = None
        loaded = session.load(written)
        assert loaded is not None
        assert session.current_path == written

    def test_failed_load_leaves_current_path(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        assert session.load(tmp_path / "missing.pyv") is None
        assert session.current_path == written

    def test_new_session_rebinds_dependents_and_yields_one_main_plotter(
        self,
    ) -> None:
        rig, editing, session = self._build_rig()
        replaced: list[object] = []
        session.on_graph_replaced = replaced.append
        old_model = session.graph_model
        fresh = session.new_session()
        assert fresh is not old_model
        assert session.graph_model is fresh
        assert editing.graph_model is fresh
        assert rig.scheduler.graph is fresh.base
        assert replaced == [fresh]
        pid = fresh.base.main_plotter_id
        assert pid is not None and pid in fresh.base
        assert len([n for n in fresh.base.nodes() if isinstance(n, PlotterNode)]) == 1

    def test_new_session_clears_current_path(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        session.save(tmp_path / "scene")
        assert session.current_path is not None
        session.new_session()
        assert session.current_path is None

    def test_new_session_requests_no_pass(self) -> None:
        _rig, _editing, session = self._build_rig()
        pass_calls: list[str] = []
        session.pass_trigger = lambda: pass_calls.append("pass")
        session.new_session()
        assert pass_calls == []

    def test_load_still_requests_a_pass(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        pass_calls: list[str] = []
        session.pass_trigger = lambda: pass_calls.append("pass")
        session.load(written)
        assert pass_calls == ["pass"]

    def test_is_modified_false_after_save_load_new(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        assert session.is_modified() is False
        session.load(written)
        assert session.is_modified() is False
        session.new_session()
        assert session.is_modified() is False

    def test_is_modified_true_after_an_edit_false_again_after_save(
        self, tmp_path: Path
    ) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        assert session.is_modified() is False
        for node in session.graph_model.base.nodes():
            if isinstance(node, ManualArrayNode):
                node.params.set("values", "9, 9, 9")
                break
        assert session.is_modified() is True
        session.save(written)
        assert session.is_modified() is False

    def test_is_modified_tracks_active_camera_changes(self, tmp_path: Path) -> None:
        """``session_fingerprint`` reads ``graph.active_camera_id``, but
        only ``save()`` used to write it -- ``is_modified()``/
        ``mark_saved()`` must sync it themselves too, or activating a
        different Camera after a save would be invisible."""
        rig, _editing, session = self._build_rig()
        graph = rig.graph
        cam_a, cam_b = CameraNode(), CameraNode()
        rig.model.add_node(cam_a)
        rig.model.add_node(cam_b)
        cam_a.params.set("active", True)

        written = session.save(tmp_path / "scene")
        assert written is not None
        assert graph.active_camera_id == cam_a.id
        assert session.is_modified() is False

        cam_a.params.set("active", False)
        cam_b.params.set("active", True)
        assert session.is_modified() is True

        session.save(written)
        assert graph.active_camera_id == cam_b.id
        assert session.is_modified() is False

    def test_load_untitled_clears_path_and_marks_modified(self, tmp_path: Path) -> None:
        rig, editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        old_model = session.graph_model
        pass_calls: list[str] = []
        session.pass_trigger = lambda: pass_calls.append("pass")

        loaded = session.load(written, untitled=True)
        assert loaded is not None
        fresh, _camera = loaded
        # Graph replaced the same way as an ordinary load.
        assert fresh is not old_model
        assert session.graph_model is fresh
        assert editing.graph_model is fresh
        assert rig.scheduler.graph is fresh.base
        assert pass_calls == ["pass"]
        # ...but current_path stays cleared and the graph reports
        # modified, exactly like a brand-new session.
        assert session.current_path is None
        assert session.is_modified() is True

        new_path = session.save(tmp_path / "from_template")
        assert new_path is not None
        assert session.is_modified() is False

    def test_mark_unsaved_then_mark_saved(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        session.save(tmp_path / "scene")
        assert session.is_modified() is False

        session.mark_unsaved()
        assert session.is_modified() is True

        session.mark_saved()
        assert session.is_modified() is False

    def test_save_as_copy_writes_but_leaves_current_path_untouched(
        self, tmp_path: Path
    ) -> None:
        """File ▸ Save as Template…: ``as_copy=True``
        writes the file but leaves the live session's own
        ``current_path`` -- as if the save never happened."""
        _rig, _editing, session = self._build_rig()
        original = session.save(tmp_path / "scene")
        assert session.current_path == original

        template_path = tmp_path / "templates" / "My Template.pyv"
        template_path.parent.mkdir(parents=True)
        written = session.save(template_path, as_copy=True)

        assert written == template_path
        assert template_path.is_file()
        assert session.current_path == original

    def test_save_as_copy_leaves_is_modified_untouched(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        session.save(tmp_path / "scene")
        assert session.is_modified() is False
        for node in session.graph_model.base.nodes():
            if isinstance(node, ManualArrayNode):
                node.params.set("values", "9, 9, 9")
                break
        assert session.is_modified() is True

        session.save(tmp_path / "template.pyv", as_copy=True)

        assert session.is_modified() is True  # unaffected by the template save

    def test_save_as_copy_logs_template_saved(self, tmp_path: Path) -> None:
        rig, _editing, session = self._build_rig()
        session.save(tmp_path / "template.pyv", as_copy=True)
        assert any("template saved" in r.message for r in rig.terminal.records())

    def test_failed_untitled_load_leaves_state(self, tmp_path: Path) -> None:
        _rig, _editing, session = self._build_rig()
        written = session.save(tmp_path / "scene")
        before_model = session.graph_model
        assert session.load(tmp_path / "missing.pyv", untitled=True) is None
        assert session.graph_model is before_model
        assert session.current_path == written
        assert session.is_modified() is False


class TestSceneMeasurement:
    """``scene_entries`` / ``scene_total_bytes`` over fake actors, and the
    commit hook the Metrics model is bound to."""

    class _Dataset:
        def __init__(self, n_points, n_cells, arrays, kib) -> None:
            self.n_points = n_points
            self.n_cells = n_cells
            self.array_names = arrays
            self.actual_memory_size = kib

    @classmethod
    def _actor(cls, dataset):
        return SimpleNamespace(mapper=SimpleNamespace(dataset=dataset))

    def _wired(self, rig: Rig):
        (plotter_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = plotter_id
        (plot_id,) = rig.add(StubPlot())
        rig.model.connect(plot_id, plotter_id, "scene")
        vc = ViewportController(rig.model, rig.terminal)
        viewport = RecordingViewport()
        vc.viewport = viewport
        return plotter_id, plot_id, vc, viewport

    def test_scene_entries_describe_the_actor_dataset(self, rig: Rig) -> None:
        plotter_id, plot_id, vc, viewport = self._wired(rig)
        assert vc.scene_entries(plot_id) == ()
        viewport.actors[plot_id] = self._actor(self._Dataset(10, 4, ("a", "b"), 2))
        (entry,) = vc.scene_entries(plot_id)
        assert entry.plotter_id == plotter_id
        assert (entry.n_points, entry.n_cells) == (10, 4)
        assert entry.arrays == ("a", "b")
        assert entry.nbytes == 2048

    def test_scene_entries_tolerate_actors_without_a_mapper_dataset(
        self, rig: Rig
    ) -> None:
        _plotter_id, plot_id, vc, viewport = self._wired(rig)
        viewport.actors[plot_id] = object()
        assert vc.scene_entries(plot_id) == ()

    def test_scene_total_bytes_sums_every_viewport_once(self, rig: Rig) -> None:
        _plotter_id, plot_id, vc, viewport = self._wired(rig)
        shared = self._Dataset(1, 1, (), 1)
        viewport.actors[plot_id] = self._actor(shared)
        viewport.actors[99] = self._actor(self._Dataset(1, 1, (), 3))
        other = RecordingViewport()
        other.actors[plot_id] = self._actor(shared)
        vc.viewports[777] = other
        assert vc.scene_total_bytes() == 4 * 1024

    def test_commit_fires_the_committed_hook(self, rig: Rig) -> None:
        _plotter_id, plot_id, vc, _viewport = self._wired(rig)
        fired: list[str] = []
        vc.on_committed = lambda: fired.append("c")
        vc.on_commit(plot_id, RenderSpec(node_id=plot_id, call="add_2d_slice", data=None))
        assert fired == ["c"]
        vc.on_commit(plot_id, "not a spec")  # nothing visual: no hook
        assert fired == ["c"]

    def test_bind_metrics_refreshes_on_commit_and_dirtying(self, rig: Rig) -> None:
        from _pva.controllers.metrics_wiring import bind_metrics

        _plotter_id, plot_id, vc, viewport = self._wired(rig)
        bind_metrics(rig.metrics, rig.model, vc)
        emitted: list[str] = []
        rig.metrics.metricsChanged.connect(lambda: emitted.append("m"))
        viewport.actors[plot_id] = self._actor(self._Dataset(2, 1, ("v",), 1))
        vc.on_commit(plot_id, RenderSpec(node_id=plot_id, call="add_2d_slice", data=None))
        assert emitted == ["m"]
        rig.metrics.set_selection(plot_id)
        emitted.clear()
        snap = rig.metrics.snapshot()
        assert snap["scene_memory"] == 1024
        assert snap["scene_entries"][0].n_points == 2
        rig.graph.node(plot_id).mark_dirty()
        rig.model.nodeDirtied.emit(plot_id)
        assert emitted == ["m"]


class TestSessionLoadImportsOpacityFunctions:
    @staticmethod
    def _saved_with_function(tmp_path: Path):
        from _pva.base.opacity_functions import (
            OpacityFunction,
            OpacityFunctions,
            clear_overlay,
            set_library,
        )

        fn = OpacityFunction("ramp", ((0.0, 0.0), (1.0, 1.0)), "linear")
        set_library(OpacityFunctions([fn], autosave=False))
        rig, _editing, session = TestSessionCurrentPathAndModified()._build_rig()
        plot = PlotNode()
        plot.params.set("opacity", "@ramp")
        rig.add(plot)
        written = session.save(tmp_path / "scene")
        # A fresh library that lacks the function, as on another machine.
        set_library(OpacityFunctions([], autosave=False))
        clear_overlay()
        return rig, session, written, fn

    def test_missing_embedded_function_joins_the_library_and_is_logged(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.opacity_functions import library

        rig, session, written, fn = self._saved_with_function(tmp_path)
        assert session.load(written) is not None
        assert library().get("ramp") == fn
        infos = [
            r.message for r in rig.terminal.records() if r.severity == "info"
        ]
        assert [m for m in infos if "imported opacity functions: ramp" in m]

    def test_existing_library_function_is_kept_and_not_logged(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.opacity_functions import (
            OpacityFunction,
            OpacityFunctions,
            library,
            set_library,
        )

        rig, session, written, _fn = self._saved_with_function(tmp_path)
        mine = OpacityFunction("ramp", ((0.0, 1.0), (1.0, 0.0)), "step")
        set_library(OpacityFunctions([mine], autosave=False))
        assert session.load(written) is not None
        assert library().get("ramp") == mine
        assert not [
            r for r in rig.terminal.records() if "imported opacity" in r.message
        ]


class TestSessionLoadImportsColormaps:
    @staticmethod
    def _saved_with_map(tmp_path: Path):
        from _pva.base.custom_colormaps import (
            CustomColormap,
            CustomColormaps,
            clear_overlay,
            set_library,
        )

        cmap = CustomColormap("ember", ((0.0, "#000000"), (1.0, "#ffcc00")), "linear")
        set_library(CustomColormaps([cmap], autosave=False))
        rig, _editing, session = TestSessionCurrentPathAndModified()._build_rig()
        plot = PlotNode()
        plot.params.set("cmap", "@ember")
        rig.add(plot)
        written = session.save(tmp_path / "scene")
        set_library(CustomColormaps([], autosave=False))
        clear_overlay()
        return rig, session, written, cmap

    def test_missing_embedded_map_joins_the_library_and_is_logged(
        self, tmp_path: Path
    ) -> None:
        from _pva.base import custom_colormaps

        rig, session, written, cmap = self._saved_with_map(tmp_path)
        assert session.load(written) is not None
        assert custom_colormaps.library().get("ember") == cmap
        infos = [r.message for r in rig.terminal.records() if r.severity == "info"]
        assert [m for m in infos if "imported colormaps: ember" in m]

    def test_existing_library_map_is_kept_and_not_logged(self, tmp_path: Path) -> None:
        from _pva.base import custom_colormaps

        rig, session, written, _cmap = self._saved_with_map(tmp_path)
        mine = custom_colormaps.CustomColormap(
            "ember", ((0.0, "#ffffff"), (1.0, "#000000")), "step"
        )
        custom_colormaps.set_library(
            custom_colormaps.CustomColormaps([mine], autosave=False)
        )
        assert session.load(written) is not None
        assert custom_colormaps.library().get("ember") == mine
        assert not [r for r in rig.terminal.records() if "imported colormaps" in r.message]
