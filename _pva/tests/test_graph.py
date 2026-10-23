"""Tests for base/graph.py."""

from __future__ import annotations

import numpy as np
import pytest

from _pva.base.engines.abc import Engine
from astropy import units as u

from _pva.base import Array, EngineError, StackDataset, Number, TopologyError, ValidationError
from _pva.base import DataEdge, Graph, PassResult
from _pva.base.nodes.abc import (
    EventPort,
    FunctionNode,
    GeneratorNode,
    Kind,
    LeafNode,
    MaterializerNode,
    NodeState,
    Port,
    PrimitiveNode,
)
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base import get_settings
from _pva.base.nodes.primitives import NumberNode

from .helpers import make_grid, make_stack


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class CountingEngine(Engine):
    """Counting engine: records build/dispose/call activity."""

    __slots__ = ("build_calls", "dispose_calls", "calls")

    subtype = "tracer"

    def __init__(self) -> None:
        super().__init__()
        self.build_calls = 0
        self.dispose_calls = 0
        self.calls: list[tuple[str, dict]] = []

    def build(self) -> None:
        if self._built:
            return
        self.build_calls += 1
        self._built = True

    def dispose(self) -> None:
        if self._built:
            self.dispose_calls += 1
        self._built = False

    def call(self, routine_name: str, **kwargs) -> object:
        self.calls.append((routine_name, kwargs))
        return kwargs


class NumberSource(PrimitiveNode):
    """A number source with one editable param and an eval counter."""

    __slots__ = ("count",)

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("p", ParamKind.FLOAT, 1.0)])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        return self.params["p"].value


class Unary(FunctionNode):
    """One primitive/dataset port; counts evaluations and refreshes."""

    __slots__ = ("count", "refreshes", "disposed")

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        self.refreshes = 0
        self.disposed = 0
        super().__init__(title)

    def declare_ports(self):
        return (Port("x", (Kind("primitive"), Kind("dataset"))),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("factor", ParamKind.FLOAT, 1.0)])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        return inputs["x"] + 1

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        self.refreshes += 1

    def dispose(self) -> None:
        self.disposed += 1


class Binary(FunctionNode):
    __slots__ = ("count",)

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def declare_ports(self):
        return (
            Port("a", (Kind("primitive"), Kind("dataset")), resolves_component=True),
            Port(
                "b",
                (Kind("primitive"), Kind("dataset")),
                optional=True,
                resolves_component=True,
            ),
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        return (inputs.get("a"), inputs.get("b"))


class GeneratorPortFn(FunctionNode):
    """Ill-behaved function declaring a generator-accepting port; Rule 2
    must reject the edge even though Rule 1 matches."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("g", (Kind("generator"),)),)

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class Leaf(LeafNode):
    __slots__ = ("count",)

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def declare_ports(self):
        return (Port("in", (Kind("primitive"), Kind("dataset"))),)

    def evaluate(self, inputs: dict[str, object]) -> None:
        self.count += 1
        return None


class MultiSink(FunctionNode):
    """A port with unlimited fan-in (``multi=True``)."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("xs", (Kind("primitive"),), multi=True),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("xs")


class EventFn(FunctionNode):
    """One primitive/dataset input port, plus a declared event."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("primitive"), Kind("dataset"))),)

    def declare_events(self):
        return (EventPort("fired", Kind("primitive", "number")),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("x")


class Gen(GeneratorNode):
    __slots__ = ("created", "count")

    def __init__(self, title: str | None = None) -> None:
        self.created: list[CountingEngine] = []
        self.count = 0
        super().__init__(title)

    def declare_ports(self):
        return (
            Port("file", (Kind("primitive", "file"),), optional=True),
            Port("src", (Kind("generator"),), optional=True),
        )

    def build_engine(self) -> CountingEngine:
        engine = CountingEngine()
        self.created.append(engine)
        return engine

    def output_kind(self) -> Kind:
        return Kind("generator", "tracer")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        return self.engine


class PolymorphicOut(FunctionNode):
    """Overrides ``output_kinds()`` to offer two candidate kinds
    -- stands in for Log (dataset in, dataset-or-primitive(array) out)
    wiring into a Ravel-style port that only accepts primitive(array).
    ``output_kind()`` stays the single, broadest kind (dataset)."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("primitive"),)),)

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (Kind("dataset"), Kind("primitive", "array"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class ArrayOnlySink(FunctionNode):
    """A port that accepts only primitive(array) -- Rule 1 rejects a
    plain ``dataset`` source unless one of its ``output_kinds()``
    candidates matches."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("in", (Kind("primitive", "array"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class SetDerivedOnRefresh(FunctionNode):
    """``refresh_domains`` writes through ``set_derived`` -- regression
    probe (see ``TestInterfaceRefresh``)."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("primitive"),)),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("p", ParamKind.FLOAT)])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs["x"]

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        self.params["p"].set_derived(inputs["x"])


class MultiRefresh(FunctionNode):
    """A ``multi`` port node recording exactly what ``refresh_domains``
    receives (proves the list-of-payloads contract)."""

    __slots__ = ("seen",)

    def __init__(self, title: str | None = None) -> None:
        self.seen: object = None
        super().__init__(title)

    def declare_ports(self):
        return (Port("xs", (Kind("primitive"),), multi=True),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("xs")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        self.seen = inputs.get("xs")


class Mat(MaterializerNode):
    """A trace-style materializer: one generator port, one ``n`` param."""

    __slots__ = ("count",)

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def declare_ports(self):
        return (Port("gen", (Kind("generator"),)),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("n", ParamKind.INT, 3)])

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        engine = self.require_engine(inputs, "gen")
        return engine.call("trace_fwd", **self.params.forwarded())


class Failing(FunctionNode):
    __slots__ = ("count",)

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def declare_ports(self):
        return (Port("x", (Kind("primitive"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        raise RuntimeError("boom")


class Shadowed(FunctionNode):
    __slots__ = ()

    def declare_ports(self):
        return (Port("lps", (Kind("primitive"),), optional=True, shadows=("n",)),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("n", ParamKind.INT, 100)])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("lps", self.params["n"].value)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def low_threshold():
    """Drop the auto-cache timing threshold so every timing trips it.

    0.0 is ``cache.threshold``'s spec minimum (base/settings.py's
    ``SETTING_SPECS``) -- a negative override is no longer legal
    (``Settings.set`` enforces the bound); the auto policy's comparison
    is strict (``timing > threshold``, base/cache.py), and any real
    ``time.perf_counter()``-measured evaluation is effectively always
    positive, so the boundary value still trips it in practice.
    """
    settings = get_settings()
    original = settings.get("cache.threshold")
    settings.set("cache.threshold", 0.0)
    yield settings
    settings.set("cache.threshold", original)


def _chain(graph: Graph):
    """source -> unary -> leaf."""
    s, u, leaf = NumberSource(), Unary(), Leaf()
    for node in (s, u, leaf):
        graph.add_node(node)
    graph.connect(s.id, u.id, "x")
    graph.connect(u.id, leaf.id, "in")
    return s, u, leaf


def _diamond(graph: Graph):
    """source -> (u1, u2) -> binary -> leaf."""
    s, u1, u2, bn, leaf = NumberSource(), Unary(), Unary(), Binary(), Leaf()
    for node in (s, u1, u2, bn, leaf):
        graph.add_node(node)
    graph.connect(s.id, u1.id, "x")
    graph.connect(s.id, u2.id, "x")
    graph.connect(u1.id, bn.id, "a")
    graph.connect(u2.id, bn.id, "b")
    graph.connect(bn.id, leaf.id, "in")
    return s, u1, u2, bn, leaf


def _materializer(graph: Graph, gen: Gen) -> Mat:
    node = Mat()
    graph.add_node(node)
    graph.connect(gen.id, node.id, "gen")
    return node


# ---------------------------------------------------------------------------
# Node bookkeeping
# ---------------------------------------------------------------------------


class TestBookkeeping:
    def test_add_and_lookup(self):
        graph = Graph()
        node = NumberSource()
        assert graph.add_node(node) == node.id
        assert graph.node(node.id) is node
        assert node.id in graph
        assert len(graph) == 1
        assert graph.nodes() == (node,)

    def test_duplicate_add_rejected(self):
        graph = Graph()
        node = NumberSource()
        graph.add_node(node)
        with pytest.raises(ValidationError):
            graph.add_node(node)

    def test_unknown_lookup_rejected(self):
        with pytest.raises(ValidationError):
            Graph().node(999_999)

    def test_add_subscribes_change_hook(self):
        graph = Graph()
        node = NumberSource()
        graph.add_node(node)
        assert node.on_changed is not None


# ---------------------------------------------------------------------------
# Rule 1 — kind matching
# ---------------------------------------------------------------------------


class TestRule1:
    def test_kind_mismatch_rejected(self):
        graph = Graph()
        s, gen = NumberSource(), Gen()
        graph.add_node(s)
        graph.add_node(gen)
        with pytest.raises(TopologyError):
            graph.connect(s.id, gen.id, "file")  # number into a file port
        assert graph.data_edges() == ()

    def test_unknown_port_rejected(self):
        graph = Graph()
        s, u = NumberSource(), Unary()
        graph.add_node(s)
        graph.add_node(u)
        with pytest.raises(TopologyError):
            graph.connect(s.id, u.id, "nope")

    def test_no_output_source_rejected(self):
        graph = Graph()
        leaf, u = Leaf(), Unary()
        graph.add_node(leaf)
        graph.add_node(u)
        with pytest.raises(TopologyError):
            graph.connect(leaf.id, u.id, "x")

    def test_matching_kind_accepted(self):
        graph = Graph()
        s, u = NumberSource(), Unary()
        graph.add_node(s)
        graph.add_node(u)
        edge = graph.connect(s.id, u.id, "x")
        assert edge == DataEdge(s.id, u.id, "x", None)
        assert graph.data_edges() == (edge,)


# ---------------------------------------------------------------------------
# Rule 2 — currency restrictions
# ---------------------------------------------------------------------------


class TestRule2:
    # The former
    # ``primitive(file)`` currency restriction ("consumable only by a
    # Generator") no longer exists -- a Reader now holds its own path
    # directly and no node emits a bare file payload at all, so
    # ``kind_of(FileRef)`` itself raises (test_nodes_abc.py's
    # TestKindOf). The
    # remaining Rule 2 currencies (``generator``, ``render``) keep
    # their own restrictions, covered below.

    def test_generator_into_function_rejected(self):
        graph = Graph()
        gen, fn = Gen(), GeneratorPortFn()
        graph.add_node(gen)
        graph.add_node(fn)
        with pytest.raises(TopologyError):
            graph.connect(gen.id, fn.id, "g")

    def test_generator_into_materializer_accepted(self):
        graph = Graph()
        gen = Gen()
        graph.add_node(gen)
        mat = _materializer(graph, gen)
        assert graph.data_edges() == (DataEdge(gen.id, mat.id, "gen", None),)

    def test_render_only_consumable_by_a_plotter(self):
        from _pva.base.nodes.plotter import PlotterNode

        class RenderSource(PrimitiveNode):
            __slots__ = ()

            def output_kind(self) -> Kind:
                return Kind("render", "actor")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        class RenderSink(FunctionNode):
            __slots__ = ()

            def declare_ports(self):
                return (Port("in", (Kind("render"),)),)

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        graph = Graph()
        src, sink, plotter = RenderSource(), RenderSink(), PlotterNode()
        for node in (src, sink, plotter):
            graph.add_node(node)
        with pytest.raises(TopologyError, match="Plotter"):
            graph.connect(src.id, sink.id, "in")
        graph.connect(src.id, plotter.id, "scene")  # a Plotter accepts it

    def test_generator_into_generator_accepted(self):
        graph = Graph()
        g1, g2 = Gen(), Gen()
        graph.add_node(g1)
        graph.add_node(g2)
        graph.connect(g1.id, g2.id, "src")
        assert len(graph.data_edges()) == 1


# ---------------------------------------------------------------------------
# Rule 3 — topology
# ---------------------------------------------------------------------------


class TestRule3:
    def test_self_loop_rejected(self):
        graph = Graph()
        u = Unary()
        graph.add_node(u)
        with pytest.raises(TopologyError):
            graph.connect(u.id, u.id, "x")

    def test_cycle_rejected(self):
        graph = Graph()
        s, bn, u = NumberSource(), Binary(), Unary()
        for node in (s, bn, u):
            graph.add_node(node)
        graph.connect(s.id, bn.id, "a")
        graph.connect(bn.id, u.id, "x")
        with pytest.raises(TopologyError):
            graph.connect(u.id, bn.id, "b")  # closes bn -> u -> bn

    def test_occupied_port_rejected(self):
        graph = Graph()
        s1, s2, u = NumberSource(), NumberSource(), Unary()
        for node in (s1, s2, u):
            graph.add_node(node)
        graph.connect(s1.id, u.id, "x")
        with pytest.raises(TopologyError):
            graph.connect(s2.id, u.id, "x")

    def test_component_edges_keyed_per_component(self):
        graph = Graph()
        s, bn = NumberSource(), Binary()
        graph.add_node(s)
        graph.add_node(bn)
        graph.connect(s.id, bn.id, "a", component="values")
        graph.connect(s.id, bn.id, "a", component="scale_r")
        with pytest.raises(TopologyError):
            graph.connect(s.id, bn.id, "a", component="values")
        assert len(graph.data_edges()) == 2

    def test_fan_out_unlimited(self):
        graph = Graph()
        s, u1, u2, leaf = NumberSource(), Unary(), Unary(), Leaf()
        for node in (s, u1, u2, leaf):
            graph.add_node(node)
        graph.connect(s.id, u1.id, "x")
        graph.connect(s.id, u2.id, "x")
        graph.connect(s.id, leaf.id, "in")
        assert len(graph.consumers(s.id)) == 3

    def test_generator_only_port_ignores_component(self):
        # A non-multi port whose accepted
        # kinds are *all* generator currency takes one handle
        # regardless of quantity -- occupancy ignores `component`.
        graph = Graph()
        a, b, consumer = Gen(), Gen(), Gen()
        for node in (a, b, consumer):
            graph.add_node(node)
        graph.connect(a.id, consumer.id, "src")
        with pytest.raises(TopologyError, match="regardless of quantity"):
            graph.connect(b.id, consumer.id, "src", component="bt")
        with pytest.raises(TopologyError, match="regardless of quantity"):
            graph.connect(b.id, consumer.id, "src")  # no component either

    def test_multi_port_skips_occupancy(self):
        graph = Graph()
        s1, s2, sink = NumberSource(), NumberSource(), MultiSink()
        for node in (s1, s2, sink):
            graph.add_node(node)
        graph.connect(s1.id, sink.id, "xs")
        graph.connect(s2.id, sink.id, "xs")  # a multi port: no occupancy error
        assert len(graph.producers(sink.id)) == 2

    def test_event_edge_closing_a_visual_loop_accepted(self):
        # a -> b (data), b.fired -> a.x (event): a visual loop that a
        # data edge could never close (Rule 3) but an event edge may --
        # it is a source, not a computation.
        graph = Graph()
        a, b = Unary(), EventFn()
        graph.add_node(a)
        graph.add_node(b)
        graph.connect(a.id, b.id, "x")
        edge = graph.connect(b.id, a.id, "x", src_port="fired")
        assert edge.src_port == "fired"
        assert edge in graph.data_edges()

    def test_the_same_loop_as_a_data_edge_is_still_rejected(self):
        graph = Graph()
        a, b = Unary(), EventFn()
        graph.add_node(a)
        graph.add_node(b)
        graph.connect(a.id, b.id, "x")
        graph.connect(b.id, a.id, "x", src_port="fired")
        graph.disconnect(a.id, "x")  # drop the event edge
        with pytest.raises(TopologyError):
            graph.connect(b.id, a.id, "x")  # the same edge as data: rejected

    def test_unknown_event_name_rejected(self):
        graph = Graph()
        a, b = Unary(), EventFn()
        graph.add_node(a)
        graph.add_node(b)
        with pytest.raises(TopologyError):
            graph.connect(b.id, a.id, "x", src_port="nope")


# ---------------------------------------------------------------------------
# Dirty walk
# ---------------------------------------------------------------------------


class TestDirtyWalk:
    def test_param_edit_dirties_transitively(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        s.cache_policy = "always"
        graph.evaluate([leaf.id])
        assert not s.dirty and not u.dirty and not leaf.dirty
        assert s.has_cache
        events: list[int] = []
        graph.on_dirtied = events.append
        s.params.set("p", 2.0)
        assert s.dirty and u.dirty and leaf.dirty
        assert set(events) == {s.id, u.id, leaf.id}
        assert not s.has_cache  # dirtying drops the cache
        for node in (s, u, leaf):
            assert graph.domains_stale(node.id)

    def test_edit_downstream_leaves_upstream_clean(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.evaluate([leaf.id])
        u.params.set("factor", 3.0)
        assert not s.dirty
        assert u.dirty and leaf.dirty

    def test_connect_dirties_destination_and_descendants(self):
        graph = Graph()
        s, bn, leaf = NumberSource(), Binary(), Leaf()
        for node in (s, bn, leaf):
            graph.add_node(node)
        graph.connect(s.id, bn.id, "a")
        graph.connect(bn.id, leaf.id, "in")
        graph.evaluate([leaf.id])
        assert not bn.dirty and not leaf.dirty
        s2 = NumberSource()
        graph.add_node(s2)
        graph.connect(s2.id, bn.id, "b")
        assert bn.dirty and leaf.dirty
        assert not s.dirty

    def test_disconnect_dirties_destination_and_descendants(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.evaluate([leaf.id])
        graph.disconnect(u.id, "x")
        assert u.dirty and leaf.dirty
        assert graph.data_edges() == (DataEdge(u.id, leaf.id, "in", None),)

    def test_disconnect_unknown_edge_rejected(self):
        graph = Graph()
        u = Unary()
        graph.add_node(u)
        with pytest.raises(TopologyError):
            graph.disconnect(u.id, "x")

    def test_mark_dirty_unknown_id_rejected(self):
        with pytest.raises(ValidationError):
            Graph().mark_dirty(999_999)

    def test_stale_domains_flags(self):
        graph = Graph()
        s = NumberSource()
        graph.add_node(s)
        assert not graph.domains_stale(s.id)
        graph.mark_dirty(s.id)
        assert graph.domains_stale(s.id)
        # No producers: try_refresh_domains clears the flag trivially
        # (`clear_domains_stale` was removed -- unused outside this
        # path).
        assert graph.try_refresh_domains(s.id) is True
        assert not graph.domains_stale(s.id)


class TestComponentEdges:
    def test_component_edge_never_narrows_the_walk(self):
        graph = Graph()
        s, bn, leaf = NumberSource(), Binary(), Leaf()
        for node in (s, bn, leaf):
            graph.add_node(node)
        graph.connect(s.id, bn.id, "a", component="scale_r")
        graph.connect(bn.id, leaf.id, "in")
        graph.evaluate([leaf.id])
        graph.mark_dirty(s.id)
        assert bn.dirty and leaf.dirty  # node-level dirtiness

    def test_component_edge_delivers_whole_payload(self):
        graph = Graph()
        s, bn = NumberSource(), Binary()
        graph.add_node(s)
        graph.add_node(bn)
        graph.connect(s.id, bn.id, "a", component="values")
        outcome = graph.evaluate([bn.id])
        # Component selection is the consuming node's concern; the pass
        # hands the whole upstream payload to the port.
        assert outcome.root_payloads[bn.id] == (1.0, None)


# ---------------------------------------------------------------------------
# Port.components (per-edge components on a multi port, e.g. the
# Plotter's `scene`)
# ---------------------------------------------------------------------------


class TestMultiPortComponents:
    def test_tracks_connect_order(self):
        graph = Graph()
        s1, s2, s3, sink = NumberSource(), NumberSource(), NumberSource(), MultiSink()
        for node in (s1, s2, s3, sink):
            graph.add_node(node)
        graph.connect(s1.id, sink.id, "xs", component="br")
        graph.connect(s2.id, sink.id, "xs", component="bt")
        graph.connect(s3.id, sink.id, "xs", component="bp")
        assert sink.inputs["xs"].components == ("br", "bt", "bp")

    def test_tracks_disconnect_and_reconnect(self):
        graph = Graph()
        s1, s2, s3, sink = NumberSource(), NumberSource(), NumberSource(), MultiSink()
        for node in (s1, s2, s3, sink):
            graph.add_node(node)
        graph.connect(s1.id, sink.id, "xs", component="br")
        graph.connect(s2.id, sink.id, "xs", component="bt")
        graph.connect(s3.id, sink.id, "xs", component="bp")

        graph.disconnect(sink.id, "xs", "bt")
        assert sink.inputs["xs"].components == ("br", "bp")

        graph.connect(s2.id, sink.id, "xs", component="bt")
        # a fresh connect appends at the end, matching edge order.
        assert sink.inputs["xs"].components == ("br", "bp", "bt")

    def test_tracks_remove_node(self):
        graph = Graph()
        s1, s2, sink = NumberSource(), NumberSource(), MultiSink()
        for node in (s1, s2, sink):
            graph.add_node(node)
        graph.connect(s1.id, sink.id, "xs", component="a")
        graph.connect(s2.id, sink.id, "xs", component="b")
        graph.remove_node(s1.id)
        assert sink.inputs["xs"].components == ("b",)

    def test_three_component_edges_from_one_source_accepted(self):
        """Three quantity dots of one generator handle into one multi
        port -- the Plotter 'scene' shape, exercised here with a
        plain multi port and one source (unrelated kind currency)."""
        graph = Graph()
        s, sink = NumberSource(), MultiSink()
        graph.add_node(s)
        graph.add_node(sink)
        graph.connect(s.id, sink.id, "xs", component="br")
        graph.connect(s.id, sink.id, "xs", component="bt")
        graph.connect(s.id, sink.id, "xs", component="bp")
        assert sink.inputs["xs"].components == ("br", "bt", "bp")

    def test_gather_inputs_order_matches_components_order(self):
        graph = Graph()
        s1, s2, s3, sink = NumberSource(), NumberSource(), NumberSource(), MultiSink()
        s1.params.set("p", 10.0)
        s2.params.set("p", 20.0)
        s3.params.set("p", 30.0)
        for node in (s1, s2, s3, sink):
            graph.add_node(node)
        graph.connect(s1.id, sink.id, "xs", component="a")
        graph.connect(s2.id, sink.id, "xs", component="b")
        graph.connect(s3.id, sink.id, "xs", component="c")
        assert sink.inputs["xs"].components == ("a", "b", "c")
        outcome = graph.evaluate([sink.id])
        assert outcome.root_payloads[sink.id] == [10.0, 20.0, 30.0]

    def test_non_multi_port_component_untouched(self):
        """A non-multi port's ordinary Port.component is left alone by
        the Graph -- Port.components only tracks multi ports."""
        graph = Graph()
        s, bn = NumberSource(), Binary()
        graph.add_node(s)
        graph.add_node(bn)
        graph.connect(s.id, bn.id, "a", component="values")
        assert bn.inputs["a"].components == ()


# ---------------------------------------------------------------------------
# Interface refresh
# ---------------------------------------------------------------------------


class TestInterfaceRefresh:
    def test_refresh_called_once_before_evaluation(self):
        graph = Graph()
        s, u, leaf = _chain(graph)  # connect marked u stale
        assert graph.domains_stale(u.id)
        graph.evaluate([leaf.id])
        assert u.refreshes == 1
        assert not graph.domains_stale(u.id)
        graph.evaluate([leaf.id])  # u recomputes (uncached) but is fresh
        assert u.count == 2
        assert u.refreshes == 1

    def test_set_derived_during_refresh_domains_does_not_dirty_descendants(self):
        # refresh_domains writing through set_derived must never route
        # through the change hook mid-pass.  A sibling consumer of
        # the refreshing node -- clean,
        # cached, and *not demanded* this pass -- must survive
        # untouched, and on_dirtied must not fire for it.
        graph = Graph()
        s, u, k1, k2 = NumberSource(), SetDerivedOnRefresh(), Leaf(), Leaf()
        for node in (s, u, k1, k2):
            graph.add_node(node)
        k2.cache_policy = "always"
        graph.connect(s.id, u.id, "x")
        graph.connect(u.id, k1.id, "in")
        graph.connect(u.id, k2.id, "in")
        graph.evaluate([k1.id, k2.id])
        assert not k2.dirty and k2.has_cache

        # Make u stale again without cascading a dirty walk onto k2
        # (unlike graph.mark_dirty, which would dirty k2 by design and
        # so couldn't isolate this regression).
        u.mark_dirty()
        graph._stale_domains.add(u.id)

        events: list[int] = []
        graph.on_dirtied = events.append
        graph.evaluate([k1.id])  # k2 not demanded this pass
        assert not k2.dirty and k2.has_cache
        assert k2.id not in events


# ---------------------------------------------------------------------------
# Identity dirty
# ---------------------------------------------------------------------------


class MatWithRefresh(Mat):
    """A materializer recording ``refresh_domains`` calls -- proves a
    generator's live engine handle (not a materialized payload) is
    what ``try_refresh_domains`` offers it."""

    __slots__ = ("refreshes",)

    def __init__(self, title: str | None = None) -> None:
        self.refreshes = 0
        super().__init__(title)

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        self.refreshes += 1
        assert isinstance(inputs.get("gen"), CountingEngine)


class UnadoptedGen(GeneratorNode):
    """A generator whose engine can never be built (e.g. a MAS File
    with its file port left unwired) -- ``.engine`` access must raise,
    not silently succeed."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("file", (Kind("primitive", "file"),), optional=True),)

    def build_engine(self) -> CountingEngine:
        raise EngineError("no file adopted")

    def output_kind(self) -> Kind:
        return Kind("generator", "tracer")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self.engine


class TestTryRefreshDomains:
    def test_cached_upstream_refreshes_and_clears(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        s.cache_policy = "always"
        graph.evaluate([s.id])  # s is now clean and cached; u untouched
        assert graph.domains_stale(u.id)
        assert graph.try_refresh_domains(u.id) is True
        assert not graph.domains_stale(u.id)
        assert u.refreshes == 1
        assert u.count == 0  # never actually evaluated

    def test_uncached_upstream_stays_stale(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        assert graph.try_refresh_domains(u.id) is False
        assert graph.domains_stale(u.id)
        assert u.refreshes == 0

    def test_generator_unbuilt_engine_is_not_available(self):
        # try_refresh_domains never builds an engine --
        # "selection is never a demand" -- only an already-built, live
        # handle counts as available.
        graph = Graph()
        gen = Gen()
        graph.add_node(gen)
        mat = MatWithRefresh()
        graph.add_node(mat)
        graph.connect(gen.id, mat.id, "gen")
        assert graph.domains_stale(mat.id)
        assert graph.try_refresh_domains(mat.id) is False
        assert graph.domains_stale(mat.id)
        assert mat.refreshes == 0
        assert gen.created == []  # never built

    def test_generator_already_built_engine_counts_as_available(self):
        graph = Graph()
        gen = Gen()
        graph.add_node(gen)
        mat = MatWithRefresh()
        graph.add_node(mat)
        graph.connect(gen.id, mat.id, "gen")
        _ = gen.engine  # built through the ordinary (evaluate-time) path
        assert graph.try_refresh_domains(mat.id) is True
        assert not graph.domains_stale(mat.id)
        assert mat.refreshes == 1
        assert len(gen.created) == 1  # not rebuilt
        assert gen.count == 0  # the generator was never "evaluated"

    def test_no_producers_is_trivially_refreshed(self):
        graph = Graph()
        s = NumberSource()
        graph.add_node(s)
        graph.mark_dirty(s.id)  # a source has no producers to await
        assert graph.domains_stale(s.id)
        assert graph.try_refresh_domains(s.id) is True
        assert not graph.domains_stale(s.id)

    def test_unknown_id_raises(self):
        with pytest.raises(ValidationError):
            Graph().try_refresh_domains(999_999)

    def test_generator_build_failure_stays_stale_and_does_not_raise(self):
        # Qt-slot safety: an unadopted generator (e.g. a MAS File with
        # its file port unwired) raises EngineError building its
        # engine; try_refresh_domains must swallow it, not propagate
        # out of a selection-changed slot.
        graph = Graph()
        gen = UnadoptedGen()
        graph.add_node(gen)
        mat = MatWithRefresh()
        graph.add_node(mat)
        graph.connect(gen.id, mat.id, "gen")
        assert graph.domains_stale(mat.id)
        assert graph.try_refresh_domains(mat.id) is False
        assert graph.domains_stale(mat.id)
        assert mat.refreshes == 0


class FilesGen(Gen):
    """A generator reporting the files it reads."""

    files: tuple[str, ...] = ()

    def used_files(self):
        return tuple(("File", f) for f in self.files)


class FilesSource(NumberSource):
    """A non-generator node reporting the files it reads."""

    files: tuple[str, ...] = ()

    def used_files(self):
        return tuple(("File", f) for f in self.files)


class RaisingFilesSource(NumberSource):
    def used_files(self):
        raise RuntimeError("no files")


class TestFilesChanged:
    def test_generator_gets_identity_dirty_and_consumer_dirty(self, tmp_path):
        graph = Graph()
        gen = FilesGen()
        gen.files = (str(tmp_path / "a.h5"),)
        graph.add_node(gen)
        mat = _materializer(graph, gen)
        graph.evaluate([mat.id])
        events: list[int] = []
        graph.on_dirtied = events.append
        assert graph.files_changed([tmp_path / "a.h5"]) == (gen.id,)
        assert gen.identity_dirty and gen.dirty and mat.dirty
        assert set(events) == {gen.id, mat.id}

    def test_non_generator_is_marked_dirty_without_identity(self, tmp_path):
        graph = Graph()
        src = FilesSource()
        src.files = (str(tmp_path / "a.h5"),)
        graph.add_node(src)
        graph.evaluate([src.id])
        assert not src.dirty
        assert graph.files_changed([str(tmp_path / "a.h5")]) == (src.id,)
        assert src.dirty
        assert not hasattr(src, "identity_dirty")

    def test_nodes_without_used_files_and_unknown_paths(self, tmp_path):
        graph = Graph()
        plain = NumberSource()
        failing = RaisingFilesSource()
        graph.add_node(plain)
        graph.add_node(failing)
        graph.evaluate([plain.id, failing.id])
        assert graph.files_changed([tmp_path / "a.h5"]) == ()
        assert not plain.dirty and not failing.dirty

    def test_symlinked_directory_still_matches(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        graph = Graph()
        src = FilesSource()
        src.files = (str(real / "a.h5"),)
        graph.add_node(src)
        graph.evaluate([src.id])
        assert graph.files_changed([link / "a.h5"]) == (src.id,)


class TestFilesReadUpstream:
    def test_maps_ancestors_only(self, tmp_path):
        import os

        graph = Graph()
        upstream = FilesSource("Up")
        upstream.files = (str(tmp_path / "a.h5"),)
        other = FilesSource("Other")
        other.files = (str(tmp_path / "b.h5"),)
        mid = Unary("Mid")
        sink = Leaf()
        for node in (upstream, other, mid, sink):
            graph.add_node(node)
        graph.connect(upstream.id, mid.id, "x")
        graph.connect(mid.id, sink.id, "in")
        mapping = graph.files_read_upstream(sink.id)
        assert mapping == {os.path.realpath(tmp_path / "a.h5"): "Up"}
        assert graph.files_read_upstream(upstream.id) == {}


class TestIdentityDirty:
    def test_non_generator_rejected(self):
        graph = Graph()
        s = NumberSource()
        graph.add_node(s)
        with pytest.raises(ValidationError):
            graph.identity_dirty(s.id)

    def test_reaches_materializers_and_rebuilds_engine(self):
        graph = Graph()
        gen = Gen()
        graph.add_node(gen)
        mat = _materializer(graph, gen)
        mat.cache_policy = "always"
        outcome = graph.evaluate([mat.id])
        assert outcome.root_payloads[mat.id] == {"n": 3}
        assert len(gen.created) == 1
        assert mat.has_cache and not mat.dirty

        graph.identity_dirty(gen.id)
        assert gen.dirty and mat.dirty
        assert not mat.has_cache

        outcome = graph.evaluate([mat.id])
        assert len(gen.created) == 2  # engine rebuilt
        assert gen.created[0].dispose_calls == 1
        assert gen.created[1].calls == [("trace_fwd", {"n": 3})]
        assert outcome.root_payloads[mat.id] == {"n": 3}


# ---------------------------------------------------------------------------
# Evaluation pass
# ---------------------------------------------------------------------------


class TestEvaluation:
    def test_memoized_diamond_evaluates_shared_ancestor_once(self):
        graph = Graph()
        s, u1, u2, bn, leaf = _diamond(graph)
        outcome = graph.evaluate([leaf.id])
        assert s.count == 1
        assert outcome.evaluated == [s.id, u1.id, u2.id, bn.id, leaf.id]
        assert bn.count == 1 and leaf.count == 1
        assert leaf.id in outcome.root_payloads

    def test_clean_cached_node_not_reevaluated(self):
        graph = Graph()
        s, u1, u2, bn, leaf = _diamond(graph)
        graph.evaluate([leaf.id])
        assert s.has_cache  # auto policy, fan-out 2
        outcome = graph.evaluate([leaf.id])
        assert s.count == 1  # cache hit
        assert u1.count == 2  # uncached, recomputed
        assert s.id not in outcome.evaluated

    def test_never_policy_recomputes_each_pass_once_per_pass(self):
        graph = Graph()
        s, u1, u2, bn, leaf = _diamond(graph)
        s.cache_policy = "never"
        graph.evaluate([leaf.id])
        assert s.count == 1  # memoized within the pass despite fan-out 2
        assert not s.has_cache
        graph.evaluate([leaf.id])
        assert s.count == 2

    def test_auto_policy_no_trigger_no_cache(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.evaluate([leaf.id])
        assert not s.has_cache  # fan-out 1, fast
        assert not u.has_cache

    def test_auto_policy_caches_on_slow_timing(self, low_threshold):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.evaluate([leaf.id])
        assert s.has_cache and u.has_cache
        graph.evaluate([leaf.id])
        assert s.count == 1 and u.count == 1

    def test_timings_recorded(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        assert graph.last_timing(s.id) is None
        outcome = graph.evaluate([leaf.id])
        for node in (s, u, leaf):
            assert graph.last_timing(node.id) is not None
            assert outcome.timings[node.id] >= 0.0

    def test_clean_cached_root_reports_payload(self):
        graph = Graph()
        s = NumberSource()
        s.cache_policy = "always"
        graph.add_node(s)
        graph.evaluate([s.id])
        outcome = graph.evaluate([s.id])
        assert outcome.evaluated == []
        assert outcome.root_payloads == {s.id: 1.0}

    def test_evaluate_now_on_chain_without_leaf(self):
        graph = Graph()
        s, u = NumberSource(), Unary()
        graph.add_node(s)
        graph.add_node(u)
        graph.connect(s.id, u.id, "x")
        outcome = graph.evaluate([u.id])
        assert outcome.root_payloads[u.id] == 2.0
        assert not u.dirty

    def test_unknown_root_rejected(self):
        with pytest.raises(ValidationError):
            Graph().evaluate([999_999])

    def test_optional_unconnected_port_absent_from_inputs(self):
        graph = Graph()
        s, bn = NumberSource(), Binary()
        graph.add_node(s)
        graph.add_node(bn)
        graph.connect(s.id, bn.id, "a")
        outcome = graph.evaluate([bn.id])
        assert outcome.root_payloads[bn.id] == (1.0, None)  # b absent


# ---------------------------------------------------------------------------
# Failure semantics
# ---------------------------------------------------------------------------


class TestCacheStopsUpstreamPull:
    """A clean cached node ends the upstream walk (SCHEMA, "Caching
    policy": chain cost is bounded by the closest cache upstream)."""

    def test_cached_middle_node_shields_its_ancestors(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        u.cache_policy = "always"
        graph.evaluate([leaf.id])
        assert (s.count, u.count) == (1, 1)
        # The leaf is uncached (auto, single consumer, instant) and so
        # recomputes; the walk must stop at the cached unary.
        graph.evaluate([leaf.id])
        assert (s.count, u.count) == (1, 1)

    def test_downstream_edit_does_not_retrigger_upstream(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        u.cache_policy = "always"
        graph.evaluate([leaf.id])
        leaf.mark_dirty()
        graph.evaluate([leaf.id])
        assert (s.count, u.count) == (1, 1)
        assert not leaf.dirty

    def test_upstream_edit_still_reaches_through_the_cache(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        u.cache_policy = "always"
        graph.evaluate([leaf.id])
        s.params.set("p", 2.0)  # dirties s, u, leaf
        graph.evaluate([leaf.id])
        assert (s.count, u.count) == (2, 2)


def _forked(graph: Graph):
    """s -> fail -> mid -> leaf1 ; s -> u -> leaf2."""
    s, fail, mid, leaf1 = NumberSource(), Failing(), Unary(), Leaf()
    u, leaf2 = Unary(), Leaf()
    for node in (s, fail, mid, leaf1, u, leaf2):
        graph.add_node(node)
    graph.connect(s.id, fail.id, "x")
    graph.connect(fail.id, mid.id, "x")
    graph.connect(mid.id, leaf1.id, "in")
    graph.connect(s.id, u.id, "x")
    graph.connect(u.id, leaf2.id, "in")
    return s, fail, mid, leaf1, u, leaf2


class TestFailure:
    def test_failure_skips_dependents_independent_branch_completes(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        outcome = graph.evaluate([leaf1.id, leaf2.id])
        assert outcome.failed == {fail.id: "boom"}
        assert outcome.skipped == [mid.id, leaf1.id]
        assert leaf1.id not in outcome.root_payloads
        assert leaf2.id in outcome.root_payloads
        assert leaf2.count == 1
        assert mid.count == 0 and leaf1.count == 0

    def test_failed_node_keeps_dirty_and_error(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        graph.evaluate([leaf1.id])
        assert fail.dirty
        assert fail.error == "boom"
        assert fail.state is NodeState.ERROR

    def test_failed_node_retried_next_pass(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        graph.evaluate([leaf1.id])
        assert fail.count == 1
        outcome = graph.evaluate([leaf1.id])
        assert fail.count == 2  # retried naturally
        assert fail.id in outcome.failed

    def test_failure_demanded_twice_fails_once(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        extra = Leaf()
        graph.add_node(extra)
        graph.connect(mid.id, extra.id, "in")
        outcome = graph.evaluate([leaf1.id, extra.id])
        assert fail.count == 1
        assert outcome.skipped == [mid.id, leaf1.id, extra.id]


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    def test_cancel_between_nodes_preserves_completed_work(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        s.cache_policy = "always"
        checks = iter([False, True])

        def cancel() -> bool:
            return next(checks, True)

        outcome = graph.evaluate([leaf.id], cancel=cancel)
        assert outcome.canceled
        assert outcome.evaluated == [s.id]
        assert not s.dirty and s.has_cache  # completed node kept
        assert u.dirty and leaf.dirty  # never started
        assert outcome.failed == {} and outcome.skipped == []
        assert outcome.root_payloads == {}

        # A fresh pass reuses the completed node (supersede semantics).
        outcome = graph.evaluate([leaf.id])
        assert not outcome.canceled
        assert s.count == 1
        assert u.count == 1 and leaf.count == 1

    def test_cancel_stops_remaining_roots(self):
        graph = Graph()
        s1, u1, leaf1 = _chain(graph)
        s2, u2, leaf2 = _chain(graph)
        outcome = graph.evaluate([leaf1.id, leaf2.id], cancel=lambda: True)
        assert outcome.canceled
        assert outcome.evaluated == []
        assert s2.count == 0 and leaf2.count == 0

    def test_no_cancel_callable_runs_to_completion(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        outcome = graph.evaluate([leaf.id])
        assert not outcome.canceled
        assert outcome.evaluated == [s.id, u.id, leaf.id]


# ---------------------------------------------------------------------------
# Removal cascade (Rule 6)
# ---------------------------------------------------------------------------


class TestRemoval:
    def test_remove_drops_edges_dirties_descendants_disposes(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        mid = Unary()
        graph.add_node(mid)
        graph.disconnect(leaf.id, "in")
        graph.connect(u.id, mid.id, "x")
        graph.connect(mid.id, leaf.id, "in")
        graph.evaluate([leaf.id])
        graph.remove_node(u.id)
        assert u.id not in graph
        assert all(u.id not in (edge.src, edge.dst) for edge in graph.data_edges())
        assert mid.dirty and leaf.dirty  # former descendants
        assert not s.dirty
        assert u.disposed == 1

    def test_removed_node_edits_no_longer_dirty_the_graph(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.evaluate([leaf.id])
        graph.remove_node(s.id)
        assert s.on_changed is None
        s.params.set("p", 5.0)  # must not raise or touch the graph
        assert leaf.dirty  # dirtied by the removal itself, nothing more

    def test_remove_unknown_id_rejected(self):
        with pytest.raises(ValidationError):
            Graph().remove_node(999_999)

    def test_generator_removal_keeps_materializers(self):
        # No cascade: removing a generator removes only itself; the
        # downstream materializers stay in the graph (dirty, unwired).
        graph = Graph()
        gen = Gen()
        graph.add_node(gen)
        m1 = _materializer(graph, gen)
        m2 = _materializer(graph, gen)
        bn, leaf = Binary(), Leaf()
        graph.add_node(bn)
        graph.add_node(leaf)
        graph.connect(m1.id, bn.id, "a")
        graph.connect(bn.id, leaf.id, "in")
        outcome = graph.evaluate([leaf.id])
        assert outcome.failed == {}
        engine = gen.created[-1]

        graph.remove_node(gen.id)
        assert gen.id not in graph
        assert m1.id in graph and m2.id in graph
        assert all(gen.id not in (edge.src, edge.dst) for edge in graph.data_edges())
        assert m1.dirty and m2.dirty and bn.dirty and leaf.dirty
        assert engine.dispose_calls == 1  # generator disposed its engine


# ---------------------------------------------------------------------------
# Port shadowing
# ---------------------------------------------------------------------------


class TestPortShadowing:
    def test_connect_disables_and_disconnect_reenables(self):
        graph = Graph()
        s, node = NumberSource(), Shadowed()
        graph.add_node(s)
        graph.add_node(node)
        graph.expose_port(node.id, "lps")  # catalog-eligible, opt-in
        assert node.params["n"].enabled
        graph.connect(s.id, node.id, "lps")
        assert not node.params["n"].enabled
        graph.disconnect(node.id, "lps")
        assert node.params["n"].enabled

    def test_remove_source_node_reenables(self):
        # Deleting the producer node (not just the edge) must release
        # the shadowing too -- otherwise n stays grayed out and
        # unforwarded for good (Trace Forward's n/r after removing the
        # launch-points source).
        graph = Graph()
        s, node = NumberSource(), Shadowed()
        graph.add_node(s)
        graph.add_node(node)
        graph.expose_port(node.id, "lps")
        graph.connect(s.id, node.id, "lps")
        assert not node.params["n"].enabled
        graph.remove_node(s.id)
        assert node.params["n"].enabled
        assert "n" in node.params.forwarded()

    def test_plain_ports_do_not_shadow(self):
        graph = Graph()
        s, u = NumberSource(), Unary()
        graph.add_node(s)
        graph.add_node(u)
        graph.connect(s.id, u.id, "x")  # no shadows attribute: no-op
        assert u.params["factor"].enabled


class _Relevant(FunctionNode):
    """Required ``a``, quiet ``q`` (relevant while ``mode == 'on'``),
    and a second quiet ``r`` kept after it."""

    __slots__ = ()

    def declare_ports(self):
        number = (Kind("primitive", "number"),)
        return (
            Port("a", number),
            Port("q", number, optional=True),
            Port("r", number, optional=True),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [Parameter("mode", ParamKind.CHOICE, "off", choices=["off", "on"])]
        )

    def visible_ports(self):
        return ("q",) if self.params["mode"].value == "on" else None

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs["a"]


class TestVisibleInputs:
    @staticmethod
    def _graph():
        graph = Graph()
        src, node = NumberSource(), _Relevant()
        graph.add_node(src)
        graph.add_node(node)
        return graph, src, node

    def test_quiet_ports_are_hidden_by_default(self):
        graph, _, node = self._graph()
        assert graph.visible_inputs(node.id) == ("a",)
        # presentation only: the port is still a real input
        assert list(node.inputs) == ["a", "q", "r"]

    def test_connected_quiet_port_is_shown(self):
        graph, src, node = self._graph()
        graph.connect(src.id, node.id, "r")
        assert graph.visible_inputs(node.id) == ("a", "r")
        graph.disconnect(node.id, "r")
        assert graph.visible_inputs(node.id) == ("a",)

    def test_relevant_quiet_port_is_shown(self):
        graph, _, node = self._graph()
        node.params.set("mode", "on")
        assert graph.visible_inputs(node.id) == ("a", "q")
        node.params.set("mode", "off")
        assert graph.visible_inputs(node.id) == ("a",)

    def test_connected_stays_visible_whatever_relevance_says(self):
        graph, src, node = self._graph()
        graph.connect(src.id, node.id, "q")
        assert node.visible_ports() is None
        assert graph.visible_inputs(node.id) == ("a", "q")

    def test_pinned_quiet_port_is_shown(self):
        graph, _, node = self._graph()
        assert graph.expose_port(node.id, "r") is True
        assert graph.visible_inputs(node.id) == ("a", "r")
        assert graph.unexpose_port(node.id, "r") is True
        assert graph.visible_inputs(node.id) == ("a",)

    def test_unpinning_a_connected_quiet_port_requires_disconnecting(self):
        graph, src, node = self._graph()
        graph.expose_port(node.id, "r")
        graph.connect(src.id, node.id, "r")
        with pytest.raises(TopologyError):
            graph.unexpose_port(node.id, "r")

    def test_order_follows_inputs(self):
        graph, src, node = self._graph()
        graph.connect(src.id, node.id, "r")
        node.params.set("mode", "on")
        assert graph.visible_inputs(node.id) == ("a", "q", "r")


# ---------------------------------------------------------------------------
# Parameter ports end to end (SCHEMA § parameter ports)
# ---------------------------------------------------------------------------


class TestParamPortsEndToEnd:
    def test_connect_into_unexposed_catalog_port_refused(self):
        graph = Graph()
        num, unary = NumberNode(), Unary()
        graph.add_node(num)
        graph.add_node(unary)
        with pytest.raises(TopologyError, match="is not added on node") as info:
            graph.connect(num.id, unary.id, "factor")
        assert "⊕" in str(info.value)
        # check_connect (the pure validator) agrees.
        with pytest.raises(TopologyError, match="is not added on node"):
            graph.check_connect(num.id, unary.id, "factor")

    def test_unexpose_refused_while_connected_then_succeeds_after_disconnect(self):
        graph = Graph()
        num, unary = NumberNode(), Unary()
        graph.add_node(num)
        graph.add_node(unary)
        graph.expose_port(unary.id, "factor")
        graph.connect(num.id, unary.id, "factor")

        with pytest.raises(TopologyError, match="still connected"):
            graph.unexpose_port(unary.id, "factor")
        assert "factor" in unary.inputs  # refused: still exposed

        graph.disconnect(unary.id, "factor")
        assert graph.unexpose_port(unary.id, "factor") is True
        assert "factor" not in unary.inputs

    def test_number_drives_float_port_end_to_end(self):
        graph = Graph()
        num, x_src, unary = NumberNode(), NumberSource(), Unary()
        graph.add_node(num)
        graph.add_node(x_src)
        graph.add_node(unary)
        graph.expose_port(unary.id, "factor")
        graph.connect(x_src.id, unary.id, "x")
        num.params.set("value", 4.0)
        graph.connect(num.id, unary.id, "factor")
        assert not unary.params["factor"].enabled  # shadowed while connected

        result = graph.evaluate([unary.id])

        assert unary.id not in result.failed
        assert unary.params["factor"].is_wired
        assert unary.params["factor"].value == 4.0

    def test_disconnect_reenables_and_clears(self):
        graph = Graph()
        num, unary = NumberNode(), Unary()
        graph.add_node(num)
        graph.add_node(unary)
        graph.expose_port(unary.id, "factor")
        graph.connect(num.id, unary.id, "factor")
        graph.evaluate([num.id, unary.id])
        assert unary.params["factor"].is_wired

        graph.disconnect(unary.id, "factor")

        assert unary.params["factor"].enabled
        assert not unary.params["factor"].is_wired

    def test_conversion_failure_fails_node_and_skips_dependents(self):
        graph = Graph()
        num, unary, leaf = NumberNode(), Unary(), Leaf()
        graph.add_node(num)
        graph.add_node(unary)
        graph.add_node(leaf)
        graph.expose_port(unary.id, "factor")
        graph.connect(num.id, unary.id, "factor")
        graph.connect(unary.id, leaf.id, "in")
        num.params.set("value", 2.0)
        num.params["value"].set_unit("m")  # factor has no unit: dimensioned rejected

        result = graph.evaluate([leaf.id])

        assert unary.id in result.failed
        assert "port 'factor'" in result.failed[unary.id]
        assert leaf.id in result.skipped
        assert unary.state is NodeState.ERROR

    def test_blocked_upstream_keeps_stale_wired(self):
        graph = Graph()
        num, unary = NumberNode(), Unary()
        graph.add_node(num)
        graph.add_node(unary)
        graph.expose_port(unary.id, "factor")
        num.params.set("value", 7.0)
        graph.connect(num.id, unary.id, "factor")
        graph.evaluate([unary.id])
        assert unary.params["factor"].value == 7.0

        # Blank the producer (without ever disconnecting "factor") so
        # it fails on the next pass -- the stale wired value must
        # survive a pass where the upstream is unavailable and unary
        # itself is never reached.
        num.params.set("value", None)

        result = graph.evaluate([unary.id])

        assert num.id in result.failed
        assert unary.id not in result.evaluated
        assert unary.id in result.skipped
        assert unary.params["factor"].is_wired
        assert unary.params["factor"].value == 7.0

    def test_producer_removal_clears_wired(self):
        graph = Graph()
        num, unary = NumberNode(), Unary()
        graph.add_node(num)
        graph.add_node(unary)
        graph.expose_port(unary.id, "factor")
        num.params.set("value", 3.0)
        graph.connect(num.id, unary.id, "factor")
        graph.evaluate([unary.id])
        assert unary.params["factor"].is_wired

        graph.remove_node(num.id)

        assert not unary.params["factor"].is_wired
        assert unary.params["factor"].enabled

    def test_try_refresh_domains_sees_wired(self):
        graph = Graph()
        num, unary = NumberNode(), Unary()
        graph.add_node(num)
        graph.add_node(unary)
        graph.expose_port(unary.id, "factor")
        num.cache_policy = "always"  # force has_cache True after evaluate
        num.params.set("value", 5.0)
        graph.connect(num.id, unary.id, "factor")
        graph.evaluate([num.id])  # cache the producer's payload only

        assert graph.try_refresh_domains(unary.id) is True
        assert unary.params["factor"].is_wired
        assert unary.params["factor"].value == 5.0


# ---------------------------------------------------------------------------
# PassResult shape
# ---------------------------------------------------------------------------


class TestPassResult:
    def test_defaults(self):
        result = PassResult()
        assert result.evaluated == []
        assert result.failed == {}
        assert result.skipped == []
        assert result.awaiting == []
        assert result.timings == {}
        assert result.root_payloads == {}
        assert result.canceled is False
        assert result.summaries == {}


# ---------------------------------------------------------------------------
# on_payload observation hook
# ---------------------------------------------------------------------------


class TestOnPayload:
    def test_fires_once_per_evaluated_node_with_the_exact_payload(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        seen: list[tuple[int, object]] = []
        outcome = graph.evaluate(
            [leaf.id], on_payload=lambda nid, payload: seen.append((nid, payload))
        )
        assert [nid for nid, _ in seen] == [s.id, u.id, leaf.id]
        seen_by_id = dict(seen)
        # Identity, not equality: the exact object handed to on_payload.
        assert seen_by_id[leaf.id] is outcome.root_payloads[leaf.id]

    def test_not_fired_for_a_clean_cached_node(self):
        graph = Graph()
        s, u1, u2, bn, leaf = _diamond(graph)
        s.cache_policy = "always"
        graph.evaluate([leaf.id])  # s cached
        seen: list[int] = []
        graph.evaluate([leaf.id], on_payload=lambda nid, payload: seen.append(nid))
        assert s.id not in seen
        assert u1.id in seen and u2.id in seen  # uncached, recomputed

    def test_memoized_diamond_ancestor_fires_once(self):
        graph = Graph()
        s, u1, u2, bn, leaf = _diamond(graph)
        seen: list[int] = []
        graph.evaluate([leaf.id], on_payload=lambda nid, payload: seen.append(nid))
        assert seen.count(s.id) == 1

    def test_not_fired_for_a_failed_node(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        seen: list[int] = []
        graph.evaluate(
            [leaf1.id, leaf2.id], on_payload=lambda nid, payload: seen.append(nid)
        )
        assert fail.id not in seen
        assert mid.id not in seen  # skipped, never evaluated
        assert s.id in seen and u.id in seen and leaf2.id in seen

    def test_omitting_the_kwarg_changes_nothing(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        outcome = graph.evaluate([leaf.id])
        assert outcome.evaluated == [s.id, u.id, leaf.id]
        assert outcome.summaries == {}


# ---------------------------------------------------------------------------
# on_node_start hook
# ---------------------------------------------------------------------------


class TestOnNodeStart:
    def test_fires_in_evaluation_order_before_each_payload(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        events: list[tuple[str, int]] = []
        graph.evaluate(
            [leaf.id],
            on_payload=lambda nid, payload: events.append(("payload", nid)),
            on_node_start=lambda nid: events.append(("start", nid)),
        )
        assert events == [
            ("start", s.id),
            ("payload", s.id),
            ("start", u.id),
            ("payload", u.id),
            ("start", leaf.id),
            ("payload", leaf.id),
        ]

    def test_not_fired_for_a_clean_cached_node(self):
        graph = Graph()
        s, u1, u2, bn, leaf = _diamond(graph)
        s.cache_policy = "always"
        graph.evaluate([leaf.id])  # s cached
        started: list[int] = []
        graph.evaluate([leaf.id], on_node_start=started.append)
        assert s.id not in started
        assert u1.id in started and u2.id in started

    def test_not_fired_for_a_node_skipped_by_a_failed_upstream(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        started: list[int] = []
        graph.evaluate([leaf1.id, leaf2.id], on_node_start=started.append)
        assert fail.id in started  # it began computing, then failed
        assert mid.id not in started
        assert leaf1.id not in started

    def test_exception_propagates_out_of_evaluate(self):
        graph = Graph()
        _s, _u, leaf = _chain(graph)

        def boom(nid: int) -> None:
            raise RuntimeError("hook failed")

        with pytest.raises(RuntimeError, match="hook failed"):
            graph.evaluate([leaf.id], on_node_start=boom)


# ---------------------------------------------------------------------------
# Event edges in evaluation: event_payload reads, unfired = skip,
# emit_event's targeted dirty walk, multi-port fan-in as a list
# ---------------------------------------------------------------------------


class TestEventEvaluation:
    def test_unfired_event_input_skips_the_consumer_no_error(self):
        graph = Graph()
        a, b = Unary(), EventFn()
        graph.add_node(a)
        graph.add_node(b)
        # b's own 'fired' event feeds a's 'x' port (never fired yet).
        graph.connect(b.id, a.id, "x", src_port="fired")
        result = graph.evaluate([a.id])
        assert a.id not in result.root_payloads
        assert a.id not in result.failed
        # "awaiting event", not a failure: distinct from
        # `skipped`, which is a demanded descendant of an actual failure.
        assert a.id not in result.skipped
        assert a.id in result.awaiting
        assert a.state != NodeState.ERROR

    def test_cached_consumer_of_unfired_event_serves_its_cache(self):
        """A clean cached consumer is answered from its cache before its
        event input is consulted -- an event that has not fired (or
        has been cleared) never blocks a cached node."""
        graph = Graph()
        a, b = Unary(), EventFn()
        graph.add_node(a)
        graph.add_node(b)
        graph.connect(b.id, a.id, "x", src_port="fired")
        a.cache_policy = "always"
        b.emit_event("fired", 41.0)
        graph.evaluate([a.id])
        assert a.count == 1
        b._event_payloads.clear()  # the event is now "never fired"
        graph._event_deliveries.clear()  # the per-edge delivery too
        result = graph.evaluate([a.id])
        assert result.root_payloads[a.id] == 42.0
        assert a.count == 1

    def test_fired_event_feeds_the_consumer(self):
        graph = Graph()
        a, b = Unary(), EventFn()
        graph.add_node(a)
        graph.add_node(b)
        graph.connect(b.id, a.id, "x", src_port="fired")
        b.emit_event("fired", 41.0)
        result = graph.evaluate([a.id])
        assert result.root_payloads[a.id] == 42.0  # Unary.evaluate: x + 1

    def test_emit_event_dirties_only_that_events_consumers(self):
        graph = Graph()
        a, other, s, b = Unary(), Unary(), NumberSource(), EventFn()
        for node in (a, other, s, b):
            graph.add_node(node)
        graph.connect(b.id, a.id, "x", src_port="fired")
        graph.connect(s.id, other.id, "x")  # a real, unrelated producer
        b.emit_event("fired", 1.0)  # a needs one real payload to go clean
        graph.evaluate([a.id, other.id])
        assert not a.dirty and not other.dirty
        b.emit_event("fired", 2.0)
        assert a.dirty
        assert not other.dirty  # unrelated node, untouched

    def test_emit_event_does_not_dirty_the_firing_node_itself(self):
        graph = Graph()
        src, sink = EventFn(), MultiSink()
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "xs", src_port="fired")
        graph.evaluate([src.id])  # src's own 'x' port is unwired; evaluates fine
        assert not src.dirty
        src.emit_event("fired", 1.0)
        assert not src.dirty  # emitting never dirties the firer itself
        assert sink.dirty  # but does dirty its event's consumer

    def test_connecting_an_event_edge_does_not_dirty_the_consumer(self):
        # Connect-time dirtying only applies to data edges; an event
        # edge's consumer waits for the first firing (SCHEMA § Plotter).
        graph = Graph()
        s, src, sink = NumberSource(), EventFn(), MultiSink()
        for node in (s, src, sink):
            graph.add_node(node)
        graph.connect(s.id, sink.id, "xs")
        graph.evaluate([sink.id])
        assert not sink.dirty
        graph.connect(src.id, sink.id, "xs", src_port="fired")
        assert not sink.dirty

    def test_multi_port_fan_in_collects_a_list_in_edge_order(self):
        graph = Graph()
        s1, s2, s3, sink = NumberSource(), NumberSource(), NumberSource(), MultiSink()
        s1.params.set("p", 1.0)
        s2.params.set("p", 2.0)
        s3.params.set("p", 3.0)
        for node in (s1, s2, s3, sink):
            graph.add_node(node)
        graph.connect(s1.id, sink.id, "xs")
        graph.connect(s2.id, sink.id, "xs")
        graph.connect(s3.id, sink.id, "xs")
        result = graph.evaluate([sink.id])
        assert result.root_payloads[sink.id] == [1.0, 2.0, 3.0]

    # -- per-edge targeted delivery ------------------------------

    def test_emit_event_with_targets_dirties_only_targets(self):
        graph = Graph()
        b, a1, a2 = EventFn(), Unary(), Unary()
        for node in (b, a1, a2):
            graph.add_node(node)
        graph.connect(b.id, a1.id, "x", src_port="fired")
        graph.connect(b.id, a2.id, "x", src_port="fired")
        b.emit_event("fired", 1.0)  # both need one real payload to go clean
        graph.evaluate([a1.id, a2.id])
        assert not a1.dirty and not a2.dirty
        b.emit_event("fired", 2.0, targets=frozenset({a1.id}))
        assert a1.dirty
        assert not a2.dirty

    def test_targets_none_delivers_to_every_consumer(self):
        graph = Graph()
        b, a1, a2 = EventFn(), Unary(), Unary()
        for node in (b, a1, a2):
            graph.add_node(node)
        graph.connect(b.id, a1.id, "x", src_port="fired")
        graph.connect(b.id, a2.id, "x", src_port="fired")
        b.emit_event("fired", 5.0)  # targets=None, the default
        result = graph.evaluate([a1.id, a2.id])
        assert result.root_payloads[a1.id] == 6.0
        assert result.root_payloads[a2.id] == 6.0

    def test_targeted_delivery_is_per_edge(self):
        """Two consumers of the same event, each targeted separately,
        each keep their own delivered payload -- not the producer's
        single latest-per-name value."""
        graph = Graph()
        b, a1, a2 = EventFn(), Unary(), Unary()
        for node in (b, a1, a2):
            graph.add_node(node)
        graph.connect(b.id, a1.id, "x", src_port="fired")
        graph.connect(b.id, a2.id, "x", src_port="fired")
        b.emit_event("fired", 1.0, targets=frozenset({a1.id}))
        b.emit_event("fired", 2.0, targets=frozenset({a2.id}))
        result = graph.evaluate([a1.id, a2.id])
        assert result.root_payloads[a1.id] == 2.0  # 1.0 + 1
        assert result.root_payloads[a2.id] == 3.0  # 2.0 + 1
        assert b.event_payload("fired") == 2.0  # informational latest-per-name

    def test_untargeted_consumer_keeps_its_own_last_delivery(self):
        graph = Graph()
        b, a1, a2 = EventFn(), Unary(), Unary()
        for node in (b, a1, a2):
            graph.add_node(node)
        graph.connect(b.id, a1.id, "x", src_port="fired")
        graph.connect(b.id, a2.id, "x", src_port="fired")
        b.emit_event("fired", 1.0)  # delivers to both
        graph.evaluate([a1.id, a2.id])
        assert not a1.dirty and not a2.dirty
        b.emit_event("fired", 99.0, targets=frozenset({a1.id}))  # a2 excluded
        assert a1.dirty
        assert not a2.dirty
        result = graph.evaluate([a1.id, a2.id])
        assert result.root_payloads[a1.id] == 100.0  # recomputed from 99.0
        assert result.root_payloads[a2.id] == 2.0  # a2's own last delivery, untouched

    def test_never_delivered_consumer_awaits(self):
        graph = Graph()
        b, a1, a2 = EventFn(), Unary(), Unary()
        for node in (b, a1, a2):
            graph.add_node(node)
        graph.connect(b.id, a1.id, "x", src_port="fired")
        graph.connect(b.id, a2.id, "x", src_port="fired")
        b.emit_event("fired", 1.0, targets=frozenset({a1.id}))  # a2 never targeted
        result = graph.evaluate([a1.id, a2.id])
        assert a1.id in result.root_payloads
        assert a2.id not in result.root_payloads
        assert a2.id in result.awaiting

    def test_disconnect_drops_the_delivery(self):
        graph = Graph()
        b, a = EventFn(), Unary()
        graph.add_node(b)
        graph.add_node(a)
        graph.connect(b.id, a.id, "x", src_port="fired")
        b.emit_event("fired", 1.0)
        graph.evaluate([a.id])
        assert not a.dirty
        graph.disconnect(a.id, "x")
        graph.connect(b.id, a.id, "x", src_port="fired")  # a fresh edge
        result = graph.evaluate([a.id])
        assert a.id not in result.root_payloads
        assert a.id in result.awaiting  # the old delivery did not survive

    def test_remove_node_drops_deliveries(self):
        graph = Graph()
        b, a = EventFn(), Unary()
        graph.add_node(b)
        graph.add_node(a)
        graph.connect(b.id, a.id, "x", src_port="fired")
        b.emit_event("fired", 1.0)
        graph.evaluate([a.id])
        assert graph._event_deliveries  # sanity: something recorded
        graph.remove_node(a.id)
        assert not graph._event_deliveries


# ---------------------------------------------------------------------------
# Defensive cycle guard in resolve()
# ---------------------------------------------------------------------------


class Cyclic(FunctionNode):
    """A node whose ``declare_ports``/output are legitimate but whose
    ``producers`` are monkeypatched (below) to point back at itself --
    simulating a data-edge cycle that somehow slipped past Rule 3, so
    the defensive in-progress guard in ``resolve`` has something to
    catch."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("primitive"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("x")


class TestRecursionGuard:
    def test_self_referential_producers_raise_topology_error(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        graph = Graph()
        node = Cyclic()
        graph.add_node(node)
        # Bypass Rule 3 entirely: force producers(node.id) to report an
        # edge from the node to itself, as a real cycle-detection bug
        # (not achievable through the public connect() API) would.
        # Patched on the class (not the slotted instance) -- Graph has
        # no instance __dict__ to shadow a method on.
        original = Graph.producers
        fake_edge = DataEdge(node.id, node.id, "x")

        def fake_producers(self: Graph, nid: int) -> list[DataEdge]:
            if nid == node.id:
                return [fake_edge]
            return original(self, nid)

        monkeypatch.setattr(Graph, "producers", fake_producers)
        with pytest.raises(TopologyError):
            graph.evaluate([node.id])


# ---------------------------------------------------------------------------
# polymorphic output_kinds() (Rule 1)
# ---------------------------------------------------------------------------


class TestOutputKinds:
    def test_default_wraps_output_kind(self):
        node = Unary()
        assert node.output_kinds() == (node.output_kind(),)

    def test_leaf_default_is_empty(self):
        node = Leaf()
        assert node.output_kind() is None
        assert node.output_kinds() == ()

    def test_rule1_accepts_any_candidate_kind(self):
        # Stands in for Log -> Ravel: a port accepting only
        # primitive(array) still wires from a node whose *broadest*
        # output_kind() is dataset, as long as primitive(array) is
        # among its output_kinds() candidates.
        graph = Graph()
        src, sink = PolymorphicOut(), ArrayOnlySink()
        graph.add_node(src)
        graph.add_node(sink)
        edge = graph.connect(src.id, sink.id, "in")
        assert edge.src == src.id and edge.dst == sink.id

    def test_rule1_still_rejects_when_no_candidate_matches(self):
        graph = Graph()
        src, sink = Gen(), ArrayOnlySink()  # a generator adapts to nothing
        graph.add_node(src)
        graph.add_node(sink)
        with pytest.raises(TopologyError):
            graph.connect(src.id, sink.id, "in")


# ---------------------------------------------------------------------------
# Nothing dirties during a pass
# ---------------------------------------------------------------------------


class TestNoDirtyingDuringPass:
    def test_on_dirtied_never_fires_during_evaluate(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        events: list[int] = []
        graph.on_dirtied = events.append
        graph.evaluate([leaf.id])
        assert events == []


# ---------------------------------------------------------------------------
# A multi port gets a list on try_refresh_domains too
# ---------------------------------------------------------------------------


class TestTryRefreshDomainsMultiPort:
    def test_multi_port_delivers_a_list(self):
        graph = Graph()
        s1, s2, sink = NumberSource(), NumberSource(), MultiRefresh()
        for node in (s1, s2, sink):
            graph.add_node(node)
        s1.cache_policy = "always"
        s2.cache_policy = "always"
        graph.evaluate([s1.id, s2.id])  # cache both producers
        graph.connect(s1.id, sink.id, "xs")
        graph.connect(s2.id, sink.id, "xs")
        assert graph.try_refresh_domains(sink.id) is True
        assert sink.seen == [1.0, 1.0]


# ---------------------------------------------------------------------------
# fan_out excludes event edges; re-checked on disconnect
# ---------------------------------------------------------------------------


class TestFanOut:
    def test_fan_out_excludes_event_edges(self):
        graph = Graph()
        b, a1, a2 = EventFn(), Unary(), Unary()
        for node in (b, a1, a2):
            graph.add_node(node)
        graph.connect(b.id, a1.id, "x")  # one real data consumer
        graph.connect(b.id, a2.id, "x", src_port="fired")  # an event edge
        assert len(graph.consumers(b.id)) == 2  # both edges counted here
        assert graph.fan_out(b.id) == 1  # the event edge does not count

    def test_disconnect_clears_cache_when_fan_out_drops_below_trigger(self):
        graph = Graph()
        s, u1, u2 = NumberSource(), Unary(), Unary()
        for node in (s, u1, u2):
            graph.add_node(node)
        graph.connect(s.id, u1.id, "x")
        graph.connect(s.id, u2.id, "x")
        graph.evaluate([u1.id, u2.id])
        assert s.has_cache  # auto policy, fan-out 2
        graph.disconnect(u2.id, "x")
        # Re-checked immediately, not only at the next pass.
        assert not s.has_cache

    def test_remove_node_also_rechecks_fan_out(self):
        graph = Graph()
        s, u1, u2 = NumberSource(), Unary(), Unary()
        for node in (s, u1, u2):
            graph.add_node(node)
        graph.connect(s.id, u1.id, "x")
        graph.connect(s.id, u2.id, "x")
        graph.evaluate([u1.id, u2.id])
        assert s.has_cache
        graph.remove_node(u2.id)
        assert not s.has_cache


# ---------------------------------------------------------------------------
# recheck_cache -- public (renamed from _recheck_cache_fan_out): callable
# directly, not only from disconnect/remove_node (a policy reverted to
# auto re-checks the triggers immediately, SCHEMA "Caching policy").
# ---------------------------------------------------------------------------


class TestRecheckCachePublic:
    def test_clears_cached_auto_node_when_trigger_no_longer_holds(self, low_threshold):
        graph = Graph()
        s, u1 = NumberSource(), Unary()
        graph.add_node(s)
        graph.add_node(u1)
        graph.connect(s.id, u1.id, "x")
        graph.evaluate([u1.id])  # low_threshold trips the cost trigger
        assert s.has_cache
        low_threshold.set("cache.threshold", 1.0)  # fan-out 1, timing well under
        graph.recheck_cache(s.id)
        assert not s.has_cache

    def test_leaves_an_always_node_alone(self):
        graph = Graph()
        s = NumberSource()
        graph.add_node(s)
        s.cache_policy = "always"
        graph.evaluate([s.id])
        assert s.has_cache
        graph.recheck_cache(s.id)
        assert s.has_cache

    def test_noop_on_an_uncached_node(self):
        graph = Graph()
        s = NumberSource()
        graph.add_node(s)
        graph.recheck_cache(s.id)  # no error
        assert not s.has_cache


# ---------------------------------------------------------------------------
# check_connect: a pure Rules 1-3 validator
# ---------------------------------------------------------------------------


class TestCheckConnect:
    def test_raises_the_same_as_connect(self):
        graph = Graph()
        s, gen = NumberSource(), Gen()
        graph.add_node(s)
        graph.add_node(gen)
        with pytest.raises(TopologyError):
            graph.check_connect(s.id, gen.id, "file")

    def test_does_not_mutate_on_failure(self):
        graph = Graph()
        s, gen = NumberSource(), Gen()
        graph.add_node(s)
        graph.add_node(gen)
        with pytest.raises(TopologyError):
            graph.check_connect(s.id, gen.id, "file")
        assert graph.data_edges() == ()
        assert graph.fan_out(s.id) == 0

    def test_does_not_mutate_on_success(self):
        graph = Graph()
        s, u = NumberSource(), Unary()
        graph.add_node(s)
        graph.add_node(u)
        graph.check_connect(s.id, u.id, "x")  # no raise
        assert graph.data_edges() == ()  # nothing created
        assert u.dirty is True  # a fresh, never-evaluated node -- untouched


# ---------------------------------------------------------------------------
# mark_error implies dirty, exercised through a real pass
# ---------------------------------------------------------------------------


class TestMarkErrorDirty:
    def test_clean_uncached_failure_ends_dirty(self):
        graph = Graph()
        s, fail, mid, leaf1, u, leaf2 = _forked(graph)
        fail.mark_clean()  # a clean-but-uncached node
        assert not fail.dirty and not fail.has_cache
        graph.evaluate([leaf1.id])
        assert fail.dirty  # error implies dirty
        assert fail.error == "boom"


# ---------------------------------------------------------------------------
# Polymorphic output_kinds on real Function nodes
#
# Before the fix, every Unary/Binary/Reducer/Calculus/Conditionals node
# reported a bare Kind("dataset") output_kind() and Rule 1 rejected any
# edge into an array-only downstream port: Arange -> Log -> Ravel,
# Arange -> Sqrt -> Filter, and a Reducer -> Concatenate were all
# impossible to wire, even though every one of them is legal once the
# upstream payload is a bare primitive(array).
# ---------------------------------------------------------------------------


class TestFunctionOutputKindsRealNodes:
    def test_log_ravel_array_chain(self):
        from _pva.base.nodes.functions.augmenters import RavelNode
        from _pva.base.nodes.functions.unary_functions import LogNode
        from _pva.base.nodes.primitives import ArangeNode

        graph = Graph()
        src = ArangeNode()
        src.params.set("start", 1.0)
        src.params.set("stop", 6.0)
        log = LogNode()
        ravel = RavelNode()
        for node in (src, log, ravel):
            graph.add_node(node)
        graph.connect(src.id, log.id, "x")  # no raise: Rule 1 now accepts
        graph.connect(log.id, ravel.id, "a")  # no raise
        seen = {}
        result = graph.evaluate([ravel.id], on_payload=seen.__setitem__)
        assert not result.failed
        out = seen[ravel.id]
        np.testing.assert_allclose(out.quantity.value, np.log(np.arange(1.0, 6.0)))

    def test_sqrt_filter_array_chain(self):
        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.base.nodes.functions.unary_functions import SqrtNode
        from _pva.base.nodes.primitives import ArangeNode

        graph = Graph()
        src = ArangeNode()
        src.params.set("start", 1.0)
        src.params.set("stop", 6.0)
        sqrt = SqrtNode()
        flt = FilterNode()
        flt.params.set("condition", "greater")
        flt.params.set("threshold", 1.5)
        for node in (src, sqrt, flt):
            graph.add_node(node)
        graph.connect(src.id, sqrt.id, "x")
        graph.connect(sqrt.id, flt.id, "x")
        seen = {}
        result = graph.evaluate([flt.id], on_payload=seen.__setitem__)
        assert not result.failed
        out = seen[flt.id]
        expected = np.sqrt(np.arange(1.0, 6.0))
        np.testing.assert_allclose(out.quantity.value, expected[expected > 1.5])

    def test_sum_axis_concatenate_array_chain(self):
        from _pva.base.nodes.functions.augmenters import ConcatenateNode
        from _pva.base.nodes.functions.reducers import SumNode
        from _pva.base.nodes.primitives import EyeNode

        graph = Graph()
        src = EyeNode()
        src.params.set("n", 3)
        total = SumNode()
        total.params.set("axis", "0")  # not 'all' -- stays an Array
        cat = ConcatenateNode()
        for node in (src, total, cat):
            graph.add_node(node)
        graph.connect(src.id, total.id, "x")
        graph.connect(total.id, cat.id, "a")
        graph.connect(total.id, cat.id, "b")
        seen = {}
        result = graph.evaluate([cat.id], on_payload=seen.__setitem__)
        assert not result.failed
        out = seen[cat.id]
        np.testing.assert_allclose(out.quantity.value, [1.0] * 6)

    def test_set_scale_output_connects_to_grid_and_stack_ports(self):
        """Set Scale's ``x`` port and ``output_kinds()`` are generic
        (it replaces a grid scale or a stack point coordinate), so its
        output connects both to a strictly dataset(grid) port and to a
        dataset(stack) port."""
        from _pva.base.nodes.functions.conditionals import FilterPointsNode
        from _pva.base.nodes.functions.dataset_edit import SetScaleNode, SetTimeNode

        graph = Graph()
        scale = SetScaleNode()
        grid_only = FilterPointsNode()
        stack_only = SetTimeNode()
        for node in (scale, grid_only, stack_only):
            graph.add_node(node)
        graph.connect(scale.id, grid_only.id, "x")  # no raise
        graph.connect(scale.id, stack_only.id, "x")  # no raise

    def test_apply_output_connects_to_set_scale(self):
        """Set Scale's generic ``x`` port accepts Apply's generic
        dataset() output, like Set Values does."""
        from _pva.base.nodes.functions.conditionals import ApplyNode
        from _pva.base.nodes.functions.dataset_edit import SetScaleNode

        graph = Graph()
        apply_node = ApplyNode()
        scale = SetScaleNode()
        graph.add_node(apply_node)
        graph.add_node(scale)
        graph.connect(apply_node.id, scale.id, "x")  # no raise


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


class TestGroups:
    def test_sequential_ids_and_stored_members(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        g1 = graph.add_group("A", [s.id, u.id])
        g2 = graph.add_group("B", [leaf.id])
        assert g1.id == 0
        assert g2.id == 1
        assert g1.members == frozenset({s.id, u.id})
        assert g1.name == "A"
        assert g1.collapsed is False

    def test_overlapping_members_rejected(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.add_group("A", [s.id, u.id])
        with pytest.raises(TopologyError):
            graph.add_group("B", [u.id, leaf.id])

    def test_empty_members_rejected(self):
        graph = Graph()
        _chain(graph)
        with pytest.raises(TopologyError):
            graph.add_group("A", [])

    def test_unknown_member_rejected(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        with pytest.raises(TopologyError):
            graph.add_group("A", [s.id, 999_999])

    def test_explicit_id_advances_counter(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.add_group("A", [s.id], group_id=5)
        g2 = graph.add_group("B", [u.id])
        assert g2.id == 6

    def test_explicit_id_already_in_use_rejected(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.add_group("A", [s.id], group_id=5)
        with pytest.raises(TopologyError):
            graph.add_group("B", [u.id], group_id=5)

    def test_remove_node_drops_member_and_dirties_untouched(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        group = graph.add_group("A", [s.id, u.id])
        graph.remove_node(s.id)
        assert graph.group(group.id).members == frozenset({u.id})

    def test_remove_node_deletes_emptied_group(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        group = graph.add_group("A", [s.id])
        graph.remove_node(s.id)
        assert not graph.has_group(group.id)

    def test_group_of_and_remove_group(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        group = graph.add_group("A", [s.id, u.id])
        assert graph.group_of(s.id) is group
        assert graph.group_of(leaf.id) is None
        removed = graph.remove_group(group.id)
        assert removed is group
        assert not graph.has_group(group.id)
        assert graph.group_of(s.id) is None
        # Members stay ordinary nodes -- topology unaffected.
        assert s.id in graph and u.id in graph

    def test_remove_group_unknown_id_rejected(self):
        with pytest.raises(ValidationError):
            Graph().remove_group(999_999)

    def test_group_unknown_id_rejected(self):
        with pytest.raises(ValidationError):
            Graph().group(999_999)

    def test_groups_snapshot(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        g1 = graph.add_group("A", [s.id])
        g2 = graph.add_group("B", [u.id])
        assert graph.groups() == (g1, g2)

    def test_evaluation_and_dirty_walk_unaffected_by_groups(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        graph.add_group("A", [s.id, u.id])
        result = graph.evaluate([leaf.id])
        assert not result.failed
        assert not s.dirty and not u.dirty and not leaf.dirty
        s.params.set("p", 9.0)
        assert leaf.dirty and u.dirty  # ordinary dirty walk, group-blind

    # -- Nesting -------------------------------------------------------------

    def test_implied_parent_from_member_owner(self):
        """A member already owned by an existing group implies that
        group as the parent when no explicit ``parent`` is given."""
        graph = Graph()
        s, u, leaf = _chain(graph)
        outer = graph.add_group("P", [s.id, u.id])
        inner = graph.add_group("C", [s.id])
        assert inner.parent == outer.id
        assert graph.group(outer.id).members == frozenset({u.id})

    def test_children_absorbed_as_siblings(self):
        """Grouping a whole existing top-level group alongside a free
        node nests the existing group as a child, the free node as a
        direct member -- both at the top level."""
        graph = Graph()
        s, u, leaf = _chain(graph)
        inner = graph.add_group("C", [s.id])
        outer = graph.add_group("P", [u.id], children=[inner.id])
        assert graph.group(inner.id).parent == outer.id
        assert outer.members == frozenset({u.id})
        assert outer.parent is None

    def test_children_only_group(self):
        """A group may have children and no direct members of its
        own."""
        graph = Graph()
        s, u, leaf = _chain(graph)
        inner = graph.add_group("C", [s.id])
        outer = graph.add_group("P", [], children=[inner.id])
        assert outer.members == frozenset()
        assert graph.group(inner.id).parent == outer.id

    def test_partial_overlap_rejected(self):
        """A member vote and a child vote disagreeing (the child's
        current parent differs from the member's current owner) is a
        straddling selection."""
        graph = Graph()
        s, u, leaf = _chain(graph)
        a = graph.add_group("A", [s.id])
        graph.add_group("B", [u.id])  # unrelated top-level group
        inner_of_b = graph.add_group("Cb", [u.id])  # nests under B
        with pytest.raises(TopologyError):
            # 's' votes for A; 'Cb' votes for its own parent (B, not A).
            graph.add_group("X", [s.id], children=[inner_of_b.id])
        assert a.id in {g.id for g in graph.groups()}  # untouched

    def test_explicit_parent_mismatch_rejected(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        a = graph.add_group("A", [s.id])
        b = graph.add_group("B", [u.id])
        with pytest.raises(TopologyError):
            graph.add_group("C", [s.id], parent=b.id)
        assert graph.group(a.id).members == frozenset({s.id})

    def test_unknown_parent_rejected(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        with pytest.raises(TopologyError):
            graph.add_group("A", [s.id], parent=999_999)

    def test_empty_members_and_children_rejected(self):
        graph = Graph()
        _chain(graph)
        with pytest.raises(TopologyError):
            graph.add_group("A", [], children=())

    def test_remove_group_dissolves_one_level(self):
        """Ungrouping the middle of a three-level chain: its direct
        members return to its parent, its children re-parent to its
        parent -- the grandparent and grandchild both close over it."""
        graph = Graph()
        s, u, leaf = _chain(graph)
        grandparent = graph.add_group("GP", [leaf.id, s.id, u.id])
        middle = graph.add_group("M", [s.id, u.id])  # nests under GP
        child = graph.add_group("Ch", [u.id])  # nests under M
        assert middle.parent == grandparent.id
        assert child.parent == middle.id
        graph.remove_group(middle.id)
        assert not graph.has_group(middle.id)
        assert graph.group(child.id).parent == grandparent.id
        assert graph.group(grandparent.id).members == frozenset({leaf.id, s.id})

    def test_remove_node_cascades_empty_childless_groups(self):
        """A lone member's removal cascades upward through every
        ancestor left with neither members nor children."""
        graph = Graph()
        s, u, leaf = _chain(graph)
        outer = graph.add_group("P", [s.id])
        inner = graph.add_group("C", [s.id])
        graph.remove_node(s.id)
        assert not graph.has_group(inner.id)
        assert not graph.has_group(outer.id)

    def test_remove_node_cascade_stops_at_a_surviving_ancestor(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        outer = graph.add_group("P", [s.id, u.id])
        inner = graph.add_group("C", [s.id])
        graph.remove_node(s.id)
        assert not graph.has_group(inner.id)
        assert graph.has_group(outer.id)
        assert graph.group(outer.id).members == frozenset({u.id})

    def test_visible_owner_four_cases(self):
        """C collapsed inside expanded P: owner is C (innermost, only
        collapsed one).  C expanded inside collapsed P: owner is P
        (only collapsed one, outer).  Both collapsed: owner is P
        (outermost wins).  Neither collapsed: no owner."""
        graph = Graph()
        s, u, leaf, extra = (
            NumberSource(),
            Unary(),
            Leaf(),
            NumberSource(),
        )
        for node in (s, u, leaf, extra):
            graph.add_node(node)
        graph.connect(s.id, u.id, "x")
        graph.connect(u.id, leaf.id, "in")

        c = graph.add_group("C", [s.id], collapsed=False)
        p = graph.add_group("P", [extra.id], children=[c.id])

        # Case 1: C collapsed, P expanded -> owner(s) == C.
        graph.group(c.id).collapsed = True
        graph.group(p.id).collapsed = False
        assert graph.visible_owner(s.id) == c.id

        # Case 2: C expanded, P collapsed -> owner(s) == P.
        graph.group(c.id).collapsed = False
        graph.group(p.id).collapsed = True
        assert graph.visible_owner(s.id) == p.id

        # Case 3: both collapsed -> outermost (P) wins.
        graph.group(c.id).collapsed = True
        graph.group(p.id).collapsed = True
        assert graph.visible_owner(s.id) == p.id

        # Case 4: neither collapsed -> no owner.
        graph.group(c.id).collapsed = False
        graph.group(p.id).collapsed = False
        assert graph.visible_owner(s.id) is None
        assert graph.visible_owner(leaf.id) is None  # ungrouped entirely

    def test_top_group_of(self):
        graph = Graph()
        s, u, leaf = _chain(graph)
        inner = graph.add_group("C", [s.id])
        outer = graph.add_group("P", [u.id], children=[inner.id])
        assert graph.top_group_of(s.id) == outer.id
        assert graph.top_group_of(u.id) == outer.id
        assert graph.top_group_of(leaf.id) is None


# ---------------------------------------------------------------------------
# C3 -- Node.on_input_kinds connect/disconnect/remove_node notification
# ---------------------------------------------------------------------------


class KindRecorder(FunctionNode):
    """Records every ``on_input_kinds`` call: ``(port, kinds)``."""

    __slots__ = ("kind_calls",)

    def __init__(self, title: str | None = None) -> None:
        self.kind_calls: list[tuple[str, tuple[Kind, ...] | None]] = []
        super().__init__(title)

    def declare_ports(self):
        return (
            Port("x", (Kind("primitive"), Kind("dataset"), Kind("render"))),
            Port("xs", (Kind("primitive"),), multi=True),
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        self.kind_calls.append((port, kinds))


class TestOnInputKinds:
    def test_single_producer_delivers_its_kind_on_connect(self):
        graph = Graph()
        src, rec = NumberSource(), KindRecorder()
        graph.add_node(src)
        graph.add_node(rec)
        graph.connect(src.id, rec.id, "x")
        assert rec.kind_calls[-1] == ("x", (Kind("primitive", "number"),))

    def test_polymorphic_producer_delivers_every_candidate_kind(self):
        graph = Graph()
        src, rec = PolymorphicOut(), KindRecorder()
        graph.add_node(src)
        graph.add_node(rec)
        # PolymorphicOut needs its own upstream primitive input.
        upstream = NumberSource()
        graph.add_node(upstream)
        graph.connect(upstream.id, src.id, "x")
        graph.connect(src.id, rec.id, "x")
        assert rec.kind_calls[-1] == (
            "x",
            (Kind("dataset"), Kind("primitive", "array")),
        )

    def test_event_edge_delivers_the_event_kind(self):
        graph = Graph()
        b, rec = EventFn(), KindRecorder()
        graph.add_node(b)
        graph.add_node(rec)
        graph.connect(b.id, rec.id, "x", src_port="fired")
        assert rec.kind_calls[-1] == ("x", (Kind("primitive", "number"),))

    def test_disconnect_reports_none(self):
        graph = Graph()
        src, rec = NumberSource(), KindRecorder()
        graph.add_node(src)
        graph.add_node(rec)
        graph.connect(src.id, rec.id, "x")
        graph.disconnect(rec.id, "x")
        assert rec.kind_calls[-1] == ("x", None)

    def test_producer_removal_reports_none(self):
        graph = Graph()
        src, rec = NumberSource(), KindRecorder()
        graph.add_node(src)
        graph.add_node(rec)
        graph.connect(src.id, rec.id, "x")
        graph.remove_node(src.id)
        assert rec.kind_calls[-1] == ("x", None)

    def test_multi_port_keeps_remaining_kinds_after_one_disconnects(self):
        graph = Graph()
        s1, s2, rec = NumberSource(), NumberSource(), KindRecorder()
        for node in (s1, s2, rec):
            graph.add_node(node)
        graph.connect(s1.id, rec.id, "xs")
        graph.connect(s2.id, rec.id, "xs")
        assert rec.kind_calls[-1] == ("xs", (Kind("primitive", "number"),))
        graph.disconnect(rec.id, "xs", src=s1.id)
        assert rec.kind_calls[-1] == ("xs", (Kind("primitive", "number"),))
        graph.disconnect(rec.id, "xs", src=s2.id)
        assert rec.kind_calls[-1] == ("xs", None)

    def test_other_port_not_notified(self):
        graph = Graph()
        src, rec = NumberSource(), KindRecorder()
        graph.add_node(src)
        graph.add_node(rec)
        graph.connect(src.id, rec.id, "x")
        assert all(port == "x" for port, _kinds in rec.kind_calls)

    def test_default_hook_is_a_no_op(self):
        # Node.on_input_kinds default: no-op, never raises.
        node = Unary()
        node.on_input_kinds("x", (Kind("primitive", "number"),))


# ---------------------------------------------------------------------------
# Port adaptation and generic component edges
# ---------------------------------------------------------------------------


class PayloadSource(FunctionNode):
    """Emits a fixed payload of a declared output kind."""

    __slots__ = ("payload", "kind")

    def __init__(self, payload: object, kind: Kind) -> None:
        self.payload = payload
        self.kind = kind
        super().__init__()

    def output_kind(self) -> Kind:
        return self.kind

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self.payload


class Recorder(FunctionNode):
    """One port of a chosen accepted-kind tuple; returns its input."""

    __slots__ = ("accepted", "refreshed", "resolves")

    def __init__(self, accepted, resolves: bool = False) -> None:
        self.accepted = accepted
        self.resolves = resolves
        self.refreshed: list[object] = []
        super().__init__()

    def declare_ports(self):
        return (Port("in", self.accepted, resolves_component=self.resolves),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        self.refreshed.append(inputs.get("in"))

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs["in"]


ARRAY_KIND = Kind("primitive", "array")
NUMBER_KIND = Kind("primitive", "number")
DATASET_KIND = Kind("dataset")
GENERIC_KINDS = (ARRAY_KIND, DATASET_KIND)


def _grid_source() -> PayloadSource:
    return PayloadSource(make_grid(), Kind("dataset", "grid"))


def _stack_source(nvals: int = 1) -> PayloadSource:
    return PayloadSource(make_stack(nvals=nvals), Kind("dataset", "stack"))


def _array_source(n: int = 1) -> PayloadSource:
    return PayloadSource(Array(u.Quantity(np.arange(float(n)))), ARRAY_KIND)


class TestRule1Adaptation:
    def test_number_into_array_port(self):
        graph = Graph()
        s, sink = NumberSource(), Recorder((ARRAY_KIND,))
        graph.add_node(s)
        graph.add_node(sink)
        graph.check_connect(s.id, sink.id, "in")

    def test_array_into_number_port(self):
        graph = Graph()
        src, sink = _array_source(), Recorder((NUMBER_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        graph.check_connect(src.id, sink.id, "in")

    def test_stack_into_array_port(self):
        graph = Graph()
        src, sink = _stack_source(), Recorder((ARRAY_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        graph.check_connect(src.id, sink.id, "in")

    def test_time_into_array_port_refused(self):
        graph = Graph()
        src = PayloadSource(None, Kind("primitive", "time"))
        sink = Recorder((ARRAY_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        with pytest.raises(TopologyError, match="kind mismatch"):
            graph.check_connect(src.id, sink.id, "in")

    def test_generator_into_dataset_port_refused(self):
        graph = Graph()
        gen, sink = Gen(), Recorder((DATASET_KIND,))
        graph.add_node(gen)
        graph.add_node(sink)
        with pytest.raises(TopologyError, match="kind mismatch"):
            graph.check_connect(gen.id, sink.id, "in")


class TestGenericComponentEdges:
    def test_grid_values_extracted(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder(GENERIC_KINDS)
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="values")
        out = graph.evaluate([sink.id]).root_payloads[sink.id]
        assert isinstance(out, Array)
        np.testing.assert_array_equal(
            out.quantity.value, src.payload.component("values").value
        )

    def test_stack_value_extracted(self):
        graph = Graph()
        src, sink = _stack_source(nvals=2), Recorder(GENERIC_KINDS)
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="v1")
        out = graph.evaluate([sink.id]).root_payloads[sink.id]
        np.testing.assert_array_equal(out.quantity.value, src.payload.values["v1"].value)

    def test_stack_points_extracted(self):
        graph = Graph()
        rtp = StackDataset(
            np.linspace(1.0, 2.0, 5) * u.R_sun,
            np.linspace(0.1, 1.0, 5) * u.rad,
            np.linspace(0.0, 2.0, 5) * u.rad,
        )
        src = PayloadSource(rtp, Kind("dataset", "stack"))
        sink = Recorder(GENERIC_KINDS)
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="points")
        out = graph.evaluate([sink.id]).root_payloads[sink.id]
        assert isinstance(out, Array)
        assert out.shape == (3, 5)
        assert out.quantity.unit == u.dimensionless_unscaled

    def test_component_edge_into_array_only_port_connects(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder((ARRAY_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="scale_r")

    def test_component_edge_into_dataset_only_port_refused(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder((DATASET_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        with pytest.raises(TopologyError, match="kind mismatch"):
            graph.check_connect(src.id, sink.id, "in", component="values")

    def test_resolving_port_gets_whole_payload(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder((DATASET_KIND,), resolves=True)
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="values")
        out = graph.evaluate([sink.id]).root_payloads[sink.id]
        assert out is src.payload

    def test_unknown_component_fails_node_not_pass(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder(GENERIC_KINDS)
        other = NumberSource()
        for node in (src, sink, other):
            graph.add_node(node)
        graph.connect(src.id, sink.id, "in", component="nope")
        result = graph.evaluate([sink.id, other.id])
        assert "nope" in result.failed[sink.id]
        assert other.id in result.root_payloads


class TestComponentOccupancy:
    def test_second_component_edge_into_generic_port_refused(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder(GENERIC_KINDS)
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="values")
        with pytest.raises(TopologyError, match="occupied"):
            graph.connect(src.id, sink.id, "in", component="scale_r")

    def test_per_component_edges_allowed_on_resolving_port(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder((DATASET_KIND,), resolves=True)
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in", component="values")
        graph.connect(src.id, sink.id, "in", component="scale_r")


class TestWholeDatasetAdaptation:
    def test_scalar_grid_into_array_port_yields_values(self):
        graph = Graph()
        src, sink = _grid_source(), Recorder((ARRAY_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in")
        out = graph.evaluate([sink.id]).root_payloads[sink.id]
        np.testing.assert_array_equal(
            out.quantity.value, src.payload.component("values").value
        )

    def test_single_element_array_into_number_port_yields_number(self):
        graph = Graph()
        src, sink = _array_source(1), Recorder((NUMBER_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in")
        out = graph.evaluate([sink.id]).root_payloads[sink.id]
        assert isinstance(out, Number)

    def test_ambiguous_stack_fails_consumer_only(self):
        graph = Graph()
        src, sink = _stack_source(nvals=2), Recorder((ARRAY_KIND,))
        other = NumberSource()
        for node in (src, sink, other):
            graph.add_node(node)
        graph.connect(src.id, sink.id, "in")
        result = graph.evaluate([sink.id, other.id])
        assert "port 'in'" in result.failed[sink.id]
        assert other.id in result.root_payloads

    def test_try_refresh_domains_receives_adapted_inputs(self):
        graph = Graph()
        src, sink = _array_source(1), Recorder((NUMBER_KIND,))
        graph.add_node(src)
        graph.add_node(sink)
        graph.connect(src.id, sink.id, "in")
        src.cache_policy = "always"
        graph.evaluate([src.id])
        assert graph.try_refresh_domains(sink.id) is True
        assert isinstance(sink.refreshed[-1], Number)


class TestFilterArrayPortComponentEdge:
    def test_scale_component_into_filter_x_delivers_scale_array(self):
        from _pva.base.nodes.functions import FilterNode

        graph = Graph()
        src, flt = _grid_source(), FilterNode()
        graph.add_node(src)
        graph.add_node(flt)
        graph.connect(src.id, flt.id, "x", component="scale_r")
        seen, blocked = graph._gather_inputs(flt.id, lambda nid: (True, src.payload))
        assert blocked is None
        assert seen["x"].shape == (4, 1, 1)
        np.testing.assert_array_equal(
            seen["x"].quantity.value, src.payload.component("scale_r").value
        )


class TestEdgeRoutes:
    @staticmethod
    def _graph_with_edge():
        from _pva.base.nodes.leaves import CameraNode
        from _pva.base.nodes.primitives import ManualArrayNode

        graph = Graph()
        array = ManualArrayNode()
        array.params.set("values", "1,2,3")
        camera = CameraNode()
        graph.add_node(array)
        graph.add_node(camera)
        graph.expose_port(camera.id, "pos")
        edge = graph.connect(array.id, camera.id, "pos")
        return graph, array, camera, edge

    def test_set_and_get(self):
        graph, _a, _c, edge = self._graph_with_edge()
        assert graph.edge_route(edge) is None
        graph.set_edge_route(edge, [(1, 2), (3.5, 4.5)])
        assert graph.edge_route(edge) == ((1.0, 2.0), (3.5, 4.5))
        graph.set_edge_route(edge, None)
        assert graph.edge_route(edge) is None
        graph.set_edge_route(edge, [(1.0, 2.0)])
        graph.set_edge_route(edge, [])
        assert graph.edge_route(edge) is None

    def test_validation(self):
        graph, array, camera, edge = self._graph_with_edge()
        with pytest.raises(ValidationError):
            graph.set_edge_route(DataEdge(array.id, camera.id, "nope"), [(0, 0)])
        with pytest.raises(ValidationError):
            graph.set_edge_route(edge, [(1.0, 2.0, 3.0)])
        with pytest.raises(ValidationError):
            graph.set_edge_route(edge, [1.0])
        with pytest.raises(ValidationError):
            graph.set_edge_route(edge, [(float("nan"), 0.0)])
        with pytest.raises(ValidationError):
            graph.set_edge_route(edge, [(0.0, float("inf"))])
        with pytest.raises(ValidationError):
            graph.set_edge_route(edge, [("a", 0.0)])
        assert graph.edge_route(edge) is None

    def test_cleared_on_disconnect(self):
        graph, array, camera, edge = self._graph_with_edge()
        graph.set_edge_route(edge, [(1.0, 2.0)])
        graph.disconnect(camera.id, "pos")
        assert graph.edge_route(edge) is None
        again = graph.connect(array.id, camera.id, "pos")
        assert graph.edge_route(again) is None

    def test_cleared_on_remove_node(self):
        graph, array, camera, edge = self._graph_with_edge()
        graph.set_edge_route(edge, [(1.0, 2.0)])
        graph.remove_node(array.id)
        assert graph.edge_route(edge) is None
