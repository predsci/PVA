"""Tests for the models layer (steps 3.1 + 3.2).

Headless by construction: the modules import real PySide6 (verifying the
Qt imports work in this environment), and models are plain QObject
subclasses that construct fine without a QApplication — but every
assertion runs against the ``_emit`` seam replaced by a recording fake,
so no real Qt signal machinery is exercised and no widgets or event
loops are involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from _pva.base import TopologyError, ValidationError
from _pva.base import DataEdge, Graph
from _pva.base.nodes.abc import (
    FunctionNode,
    Kind,
    LeafNode,
    MaterializerNode,
    Port,
    PrimitiveNode,
)
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.nodes.leaves import PlotNode
from _pva.base.nodes.plotter import PlotterNode
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base import Array
from _pva.models import terminal as terminal_module
from _pva.models import (
    BaseModel,
    GraphModel,
    GroupModel,
    LogRecord,
    MetricsModel,
    NodeModel,
    NoteModel,
    ParameterSetModel,
    TerminalModel,
)
from _pva.models.payload import PayloadSummary, payload_summary
from _pva.tests.helpers import StubGenerator


# ---------------------------------------------------------------------------
# The fake-emitter seam
# ---------------------------------------------------------------------------


class Recorder:
    """Replaces a model's ``_emit`` seam; records (name, *args) tuples."""

    def __init__(self, model: BaseModel) -> None:
        self.events: list[tuple] = []
        model._emit = self  # instance attribute shadows the method

    def __call__(self, name: str, *args: object) -> None:
        self.events.append((name, *args))

    def named(self, name: str) -> list[tuple]:
        return [event for event in self.events if event[0] == name]

    def clear(self) -> None:
        self.events.clear()


# ---------------------------------------------------------------------------
# Stub nodes (patterned on tests/test_graph.py)
# ---------------------------------------------------------------------------


class ArraySourceNode(PrimitiveNode):
    """``[] -> primitive(array)``: n-element float array (8 bytes each)."""

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("n", ParamKind.INT, 4, minimum=1),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return Array(np.arange(float(self.params["n"].value)))


class DoubleNode(FunctionNode):
    """``[array] -> array``: doubles its input."""

    def declare_ports(self):
        return (Port("x", (Kind("primitive", "array"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return Array(inputs["x"].quantity * 2)


class FailingNode(FunctionNode):
    """``[array] -> array``: always raises."""

    def declare_ports(self):
        return (Port("x", (Kind("primitive", "array"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        raise ValueError("boom")


class RangeSourceNode(PrimitiveNode):
    """``[] -> primitive(array)``: a RANGE parameter, for lock/derived
    model tests."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("window", ParamKind.RANGE, (0.0, 1.0)),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return Array(np.arange(2.0))


class OpaqueSourceNode(PrimitiveNode):
    """Caches a non-payload object (no ``nbytes``) — the memory guard."""

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return object()


class NarrowingNode(PrimitiveNode):
    """A change to ``a`` narrows ``b``'s choices from its own
    ``_on_param_change`` hook -- exercises row re-emission for a
    sibling row the edited row's own node code touched, not the
    model."""

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("a", ParamKind.CHOICE, "x", choices=("x", "y")),
                Parameter("b", ParamKind.CHOICE, "1", choices=("1", "2", "3")),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return Array(np.arange(1.0))

    def _on_param_change(self, param: Parameter) -> None:
        if param.name == "a":
            choices = ("1", "2") if param.value == "x" else ("3",)
            self.params["b"].narrow_choices(choices)
        super()._on_param_change(param)


class SinkNode(LeafNode):
    """A no-output demand root accepting any primitive."""

    def declare_ports(self):
        return (Port("in", (Kind("primitive"),)),)

    def evaluate(self, inputs: dict[str, object]) -> None:
        return None


class StubMaterializer(MaterializerNode):
    """``[generator(tracer)] -> primitive(array)`` (Rule 2 fodder)."""

    def declare_ports(self):
        return (Port("gen", (Kind("generator", "tracer"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        self.require_engine(inputs, "gen")
        return Array(np.arange(2.0))


def chain(*nodes):
    """Build a Graph + GraphModel wiring nodes linearly on first ports."""
    graph = Graph()
    model = GraphModel(graph)
    ids = [model.add_node(node) for node in nodes]
    for src, dst in zip(nodes, nodes[1:]):
        port = next(iter(dst.inputs))
        model.connect(src.id, dst.id, port)
    return graph, model, ids


# ---------------------------------------------------------------------------
# BaseModel: seam + lifecycle
# ---------------------------------------------------------------------------


class TestBaseModel:
    def test_emit_routes_through_seam(self) -> None:
        model = TerminalModel(max_records=3)
        rec = Recorder(model)
        model.append(LogRecord("info", None, "app", "hello"))
        assert rec.events[0][0] == "recordAppended"

    def test_base_property(self) -> None:
        graph = Graph()
        assert GraphModel(graph).base is graph
        assert TerminalModel().base is None

    def test_subscribe_teardown_idempotent(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        model.subscribe()
        model.subscribe()
        assert model.subscribed
        model.teardown()
        model.teardown()
        assert not model.subscribed
        assert graph.on_dirtied is None

    def test_chain_preserves_existing_hook(self) -> None:
        graph = Graph()
        prior: list[int] = []
        graph.on_dirtied = prior.append
        model = GraphModel(graph)
        rec = Recorder(model)
        nid = model.add_node(ArraySourceNode())
        model.subscribe()
        graph.mark_dirty(nid)
        # The pre-existing hook fired first; the model relayed too.
        assert prior == [nid]
        assert ("nodeDirtied", nid) in rec.events

    def test_teardown_restores_original_hook(self) -> None:
        graph = Graph()
        prior: list[int] = []
        graph.on_dirtied = prior.append
        model = GraphModel(graph)
        rec = Recorder(model)
        nid = model.add_node(ArraySourceNode())
        model.subscribe()
        model.teardown()
        assert graph.on_dirtied == prior.append  # restored verbatim
        rec.clear()
        graph.mark_dirty(nid)
        assert prior == [nid]  # the original still fires
        assert rec.named("nodeDirtied") == []  # the model no longer does


# ---------------------------------------------------------------------------
# GraphModel
# ---------------------------------------------------------------------------


class TestGraphModelPassThroughs:
    def test_add_node_emits_after_base_mutation(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        seen: list[tuple] = []
        node = ArraySourceNode()
        model._emit = lambda name, *args: seen.append((name, args, args[0] in graph))
        nid = model.add_node(node)
        assert seen == [("nodeAdded", (nid,), True)]  # already in base
        assert model.node_model(nid).base is node

    def test_prepopulated_graph_gets_node_models(self) -> None:
        graph = Graph()
        node = ArraySourceNode()
        graph.add_node(node)
        model = GraphModel(graph)
        assert model.node_model(node.id).base is node

    def test_node_model_unknown_id_raises(self) -> None:
        model = GraphModel(Graph())
        with pytest.raises(KeyError):
            model.node_model(999_999)

    def test_remove_node_emits_and_drops_registry(self) -> None:
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        rec = Recorder(model)
        removed = model.remove_node(sid)
        assert removed == [sid]
        assert rec.named("nodeRemoved") == [("nodeRemoved", sid)]
        with pytest.raises(KeyError):
            model.node_model(sid)
        assert sid not in graph

    def test_remove_generator_dirties_downstream_materializer(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        gen = StubGenerator()
        gid = model.add_node(gen)
        mat = StubMaterializer()
        mid = model.add_node(mat)
        model.connect(gid, mid, "gen")
        graph.evaluate([mid])
        rec = Recorder(model)
        removed = model.remove_node(gid)
        assert removed == [gid]  # no cascade: only the generator goes
        assert rec.named("nodeRemoved") == [("nodeRemoved", gid)]
        assert mid in graph and mat.dirty  # former descendant dirtied
        with pytest.raises(KeyError):
            model.node_model(gid)

    def test_snapshot_node_registers_a_model(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        snap = SnapshotNode(Array(np.arange(3.0)))
        sid = model.add_node(snap)
        assert model.node_model(sid).base is snap
        assert model.node_model(sid).badge == "clean"  # captured payload

    def test_remove_selected_node_deselects_first(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        model.select(sid)
        rec = Recorder(model)
        model.remove_node(sid)
        assert rec.events[0] == ("selectionChanged", ())
        assert model.selection == ()

    def test_remove_node_prunes_only_removed_ids(self) -> None:
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        model.select_many([sid, did])
        rec = Recorder(model)
        model.remove_node(sid)
        assert rec.named("selectionChanged") == [("selectionChanged", (did,))]
        assert model.selection == (did,)

    def test_connect_disconnect_emit_edges(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        src = ArraySourceNode()
        dst = DoubleNode()
        model.add_node(src)
        model.add_node(dst)
        rec = Recorder(model)
        edge = model.connect(src.id, dst.id, "x")
        assert isinstance(edge, DataEdge)
        assert rec.named("edgeAdded") == [("edgeAdded", edge)]
        assert graph.data_edges() == (edge,)
        rec.clear()
        removed = model.disconnect(dst.id, "x")
        assert rec.named("edgeRemoved") == [("edgeRemoved", removed)]
        assert graph.data_edges() == ()

    def test_failed_base_mutation_emits_nothing(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        leaf = SinkNode()
        other = SinkNode()
        model.add_node(leaf)
        model.add_node(other)
        rec = Recorder(model)
        with pytest.raises(TopologyError):
            model.connect(leaf.id, other.id, "in")  # a leaf has no output
        assert rec.events == []
        with pytest.raises(ValidationError):
            model.remove_node(999_999)
        assert rec.events == []


class TestGraphModelPortExposure:
    """``GraphModel.set_port_exposed`` (SCHEMA § parameter ports, Stage
    h): base mutation plus a ``portsChanged`` notification on the
    node's own ``NodeModel``, emitted once per actual change."""

    @staticmethod
    def _drive_target():
        class _DriveTargetNode(FunctionNode):
            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("n", ParamKind.FLOAT, 1.0)])

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> None:
                return None

        return _DriveTargetNode()

    def test_exposing_emits_portschanged_once(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        nid = model.add_node(self._drive_target())
        node_model = model.node_model(nid)
        rec = Recorder(node_model)

        assert model.set_port_exposed(nid, "n", True) is True

        assert rec.named("portsChanged") == [("portsChanged",)]
        assert "n" in graph.node(nid).inputs

    def test_no_op_toggle_emits_nothing(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        nid = model.add_node(self._drive_target())
        node_model = model.node_model(nid)
        rec = Recorder(node_model)

        assert model.set_port_exposed(nid, "n", False) is False  # already unexposed

        assert rec.named("portsChanged") == []

    def test_unexposing_emits_once_too(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        nid = model.add_node(self._drive_target())
        model.set_port_exposed(nid, "n", True)
        node_model = model.node_model(nid)
        rec = Recorder(node_model)

        assert model.set_port_exposed(nid, "n", False) is True

        assert rec.named("portsChanged") == [("portsChanged",)]
        assert "n" not in graph.node(nid).inputs


class TestGraphModelGroups:
    def test_add_group_emits_after_base_mutation(self) -> None:
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        rec = Recorder(model)
        gid = model.add_group("G", [sid, did])
        assert rec.named("groupAdded") == [("groupAdded", gid)]
        assert model.group_model(gid).base is graph.group(gid)
        assert graph.has_group(gid)

    def test_remove_group_emits_after_base_mutation(self) -> None:
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        gid = model.add_group("G", [sid, did])
        rec = Recorder(model)
        model.remove_group(gid)
        assert rec.named("groupRemoved") == [("groupRemoved", gid)]
        assert not graph.has_group(gid)
        with pytest.raises(KeyError):
            model.group_model(gid)

    def test_group_model_unknown_id_raises(self) -> None:
        model = GraphModel(Graph())
        with pytest.raises(KeyError):
            model.group_model(999_999)

    def test_prepopulated_graph_gets_group_models(self) -> None:
        graph = Graph()
        node = ArraySourceNode()
        graph.add_node(node)
        graph.add_group("G", [node.id])
        model = GraphModel(graph)
        assert model.group_model(graph.group_of(node.id).id).base.name == "G"

    def test_failed_add_group_emits_nothing(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        rec = Recorder(model)
        with pytest.raises(TopologyError):
            model.add_group("G", [])
        assert rec.events == []

    def test_remove_node_emits_members_changed_before_node_removed(self) -> None:
        # membersChanged fires on the GroupModel, not the GraphModel --
        # patch both _emit seams into one combined, order-preserving log.
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        third = SinkNode()
        tid = model.add_node(third)
        model.connect(did, tid, "in")
        gid = model.add_group("G", [sid, did, tid])
        gmodel = model.group_model(gid)
        names: list[str] = []
        model._emit = lambda name, *args: names.append(name)
        gmodel._emit = lambda name, *args: names.append(name)
        model.remove_node(sid)
        assert names.index("membersChanged") < names.index("nodeRemoved")
        assert gmodel.members == tuple(sorted((did, tid)))

    def test_remove_node_emits_group_removed_before_node_removed_when_emptied(
        self,
    ) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        gid = model.add_group("G", [sid])
        rec = Recorder(model)
        model.remove_node(sid)
        names = [event[0] for event in rec.events]
        assert names.index("groupRemoved") < names.index("nodeRemoved")
        with pytest.raises(KeyError):
            model.group_model(gid)

    def test_add_group_notifies_parent_members(self) -> None:
        """A -> child moves down from P: P.members shrinks, so its
        GroupModel gets ``membersChanged``."""
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        pid = model.add_group("P", [sid, did])
        pmodel = model.group_model(pid)
        rec = Recorder(model)
        prec_names: list[str] = []
        pmodel._emit = lambda name, *args: prec_names.append(name)
        cid = model.add_group("C", [sid])
        assert rec.named("groupAdded") == [("groupAdded", cid)]
        assert "membersChanged" in prec_names
        assert graph.group(cid).parent == pid
        assert pmodel.members == (did,)

    def test_remove_group_notifies_former_parent_members(self) -> None:
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        pid = model.add_group("P", [sid, did])
        cid = model.add_group("C", [sid])
        pmodel = model.group_model(pid)
        names: list[str] = []
        pmodel._emit = lambda name, *args: names.append(name)
        model.remove_group(cid)
        assert "membersChanged" in names
        assert pmodel.members == tuple(sorted((sid, did)))

    def test_remove_node_cascade_emits_group_removed_per_level(self) -> None:
        """A lone member's removal cascades through an empty, childless
        ancestor chain -- ``groupRemoved`` fires once per dissolved
        level, innermost first, all before ``nodeRemoved``."""
        graph, model, (sid,) = chain(ArraySourceNode())
        pid = model.add_group("P", [sid])
        cid = model.add_group("C", [sid])
        rec = Recorder(model)
        model.remove_node(sid)
        removed_ids = [args[0] for name, *args in rec.events if name == "groupRemoved"]
        assert removed_ids == [cid, pid]
        names = [event[0] for event in rec.events]
        assert names.index("groupRemoved") < names.index("nodeRemoved")
        with pytest.raises(KeyError):
            model.group_model(cid)
        with pytest.raises(KeyError):
            model.group_model(pid)

    def test_remove_node_cascade_stops_at_a_surviving_ancestor(self) -> None:
        """The innermost group empties and cascades away, but its
        parent still has another member -- ``membersChanged`` fires on
        that surviving parent, and it is not removed."""
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        pid = model.add_group("P", [sid, did])
        cid = model.add_group("C", [sid])
        pmodel = model.group_model(pid)
        rec = Recorder(model)
        names: list[str] = []
        pmodel._emit = lambda name, *args: names.append(name)
        model.remove_node(sid)
        assert rec.named("groupRemoved") == [("groupRemoved", cid)]
        assert "membersChanged" in names
        assert pmodel.members == (did,)
        assert graph.has_group(pid)

    def test_add_group_sides_reach_base(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        gid = model.add_group("G", [sid], input_side="top", output_side="bottom")
        assert model.group_model(gid).input_side == "top"
        assert model.group_model(gid).output_side == "bottom"
        assert graph.group(gid).input_side == "top"
        assert graph.group(gid).output_side == "bottom"


class TestGroupModel:
    def test_name_setter_delegates_and_emits(self) -> None:
        graph = Graph()
        node = ArraySourceNode()
        graph.add_node(node)
        group = graph.add_group("Group", [node.id])
        model = GroupModel(group)
        rec = Recorder(model)
        model.name = "Renamed"
        assert group.name == "Renamed"
        assert rec.named("nameChanged") == [("nameChanged", "Renamed")]
        rec.clear()
        model.name = "Renamed"
        assert rec.events == []

    def test_collapsed_setter_delegates_and_emits(self) -> None:
        graph = Graph()
        node = ArraySourceNode()
        graph.add_node(node)
        group = graph.add_group("Group", [node.id])
        model = GroupModel(group)
        rec = Recorder(model)
        model.collapsed = True
        assert group.collapsed is True
        assert rec.named("collapsedChanged") == [("collapsedChanged", True)]
        rec.clear()
        model.collapsed = True
        assert rec.events == []

    def test_members_sorted_and_notify(self) -> None:
        graph = Graph()
        n1, n2 = ArraySourceNode(), ArraySourceNode()
        graph.add_node(n1)
        graph.add_node(n2)
        group = graph.add_group("Group", [n2.id, n1.id])
        model = GroupModel(group)
        assert model.members == tuple(sorted((n1.id, n2.id)))
        rec = Recorder(model)
        group.members = frozenset({n1.id})
        model.notify_members()
        assert rec.named("membersChanged") == [("membersChanged", (n1.id,))]

    def test_parent_id(self) -> None:
        graph = Graph()
        node = ArraySourceNode()
        graph.add_node(node)
        top = graph.add_group("Top", [node.id])
        model = GroupModel(top)
        assert model.parent_id is None
        nested = graph.add_group("Nested", [node.id])
        assert GroupModel(nested).parent_id == top.id

    def test_set_port_sides_emits_once_and_validates(self) -> None:
        graph = Graph()
        node = ArraySourceNode()
        graph.add_node(node)
        group = graph.add_group("Group", [node.id])
        model = GroupModel(group)
        assert model.input_side == "left"
        assert model.output_side == "right"

        rec = Recorder(model)
        model.set_port_sides("top", "bottom")
        assert group.input_side == "top"
        assert group.output_side == "bottom"
        assert rec.named("portSidesChanged") == [("portSidesChanged", "top", "bottom")]

        rec.clear()
        model.set_port_sides("top", "bottom")
        assert rec.events == []

        rec.clear()
        with pytest.raises(ValueError):
            model.set_port_sides("diagonal", "right")
        assert rec.events == []
        assert group.input_side == "top"
        assert group.output_side == "bottom"


class TestGraphModelNotes:
    def test_add_note_emits_after_base_mutation(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        rec = Recorder(model)
        note_id = model.add_note("N", "body", (1.0, 2.0), host=("node", sid))
        assert rec.named("noteAdded") == [("noteAdded", note_id)]
        assert model.note_model(note_id).base is graph.note(note_id)
        assert graph.has_note(note_id)

    def test_remove_note_emits_and_drops_model(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        note_id = model.add_note("N")
        rec = Recorder(model)
        model.remove_note(note_id)
        assert rec.named("noteRemoved") == [("noteRemoved", note_id)]
        assert not graph.has_note(note_id)
        with pytest.raises(KeyError):
            model.note_model(note_id)

    def test_remove_node_emits_note_removed_before_group_removed_before_node_removed(
        self,
    ) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        gid = model.add_group("G", [sid])
        note_id = model.add_note("N", host=("node", sid))
        rec = Recorder(model)
        model.remove_node(sid)
        names = [event[0] for event in rec.events]
        assert (
            names.index("noteRemoved")
            < names.index("groupRemoved")
            < names.index("nodeRemoved")
        )
        assert not graph.has_group(gid)
        with pytest.raises(KeyError):
            model.note_model(note_id)

    def test_remove_node_cascading_group_emits_note_removed_for_group_note(
        self,
    ) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        gid = model.add_group("G", [sid])
        group_note_id = model.add_note("G note", host=("group", gid))
        rec = Recorder(model)
        model.remove_node(sid)  # empties the group -> cascades away
        names = [event[0] for event in rec.events]
        assert names.index("noteRemoved") < names.index("groupRemoved")
        assert rec.named("noteRemoved") == [("noteRemoved", group_note_id)]
        with pytest.raises(KeyError):
            model.note_model(group_note_id)

    def test_prepopulated_graph_gets_note_models(self) -> None:
        graph = Graph()
        graph.add_note("N", "body")
        model = GraphModel(graph)
        note = graph.notes()[0]
        assert model.note_model(note.id).base is note

    def test_failed_add_note_emits_nothing(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        rec = Recorder(model)
        with pytest.raises(ValidationError):
            model.add_note("N", host=("node", 999_999))
        assert rec.events == []

    def test_remove_group_emits_note_removed_before_group_removed(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        gid = model.add_group("G", [sid])
        group_note_id = model.add_note("G note", host=("group", gid))
        member_note_id = model.add_note("N note", host=("node", sid))
        rec = Recorder(model)
        model.remove_group(gid)
        names = [event[0] for event in rec.events]
        assert names.index("noteRemoved") < names.index("groupRemoved")
        assert rec.named("noteRemoved") == [("noteRemoved", group_note_id)]
        assert graph.has_note(member_note_id)  # member note untouched


class TestGraphModelMacros:
    def test_add_macro_emits_after_base_mutation(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        rec = Recorder(model)
        macro_id = model.add_macro(sid, "n", "increment", "Shift+Up", amount=1)
        assert rec.named("macroAdded") == [("macroAdded", macro_id)]
        assert graph.macro(macro_id).node_id == sid

    def test_update_macro_emits_macro_changed(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        macro_id = model.add_macro(sid, "n", "increment", "Shift+Up", amount=1)
        rec = Recorder(model)
        model.update_macro(macro_id, keys="Shift+Down", action="decrement")
        assert rec.named("macroChanged") == [("macroChanged", macro_id)]
        assert graph.macro(macro_id).action == "decrement"

    def test_remove_macro_emits_macro_removed(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        macro_id = model.add_macro(sid, "n", "increment", "Shift+Up", amount=1)
        rec = Recorder(model)
        model.remove_macro(macro_id)
        assert rec.named("macroRemoved") == [("macroRemoved", macro_id)]
        with pytest.raises(ValidationError):
            graph.macro(macro_id)

    def test_remove_node_emits_macro_removed_for_cascaded_macros(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        macro_id = model.add_macro(sid, "n", "increment", "Shift+Up", amount=1)
        rec = Recorder(model)
        model.remove_node(sid)
        names = [event[0] for event in rec.events]
        assert names.index("macroRemoved") < names.index("nodeRemoved")
        assert rec.named("macroRemoved") == [("macroRemoved", macro_id)]
        assert graph.macros() == ()

    def test_failed_add_macro_emits_nothing(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        rec = Recorder(model)
        with pytest.raises(ValidationError):
            model.add_macro(sid, "does_not_exist", "increment", "Shift+Up", amount=1)
        assert rec.events == []


class TestNoteModel:
    def test_title_setter_emits_only_on_change(self) -> None:
        graph = Graph()
        note = graph.add_note("Title")
        model = NoteModel(note)
        rec = Recorder(model)
        model.title = "Renamed"
        assert note.title == "Renamed"
        assert rec.named("titleChanged") == [("titleChanged", "Renamed")]
        rec.clear()
        model.title = "Renamed"
        assert rec.events == []

    def test_body_setter_emits_only_on_change(self) -> None:
        graph = Graph()
        note = graph.add_note("Title", "body")
        model = NoteModel(note)
        rec = Recorder(model)
        model.body = "new body"
        assert note.body == "new body"
        assert rec.named("bodyChanged") == [("bodyChanged", "new body")]
        rec.clear()
        model.body = "new body"
        assert rec.events == []

    def test_collapsed_setter_emits(self) -> None:
        graph = Graph()
        note = graph.add_note("Title")
        model = NoteModel(note)
        rec = Recorder(model)
        model.collapsed = True
        assert note.collapsed is True
        assert rec.named("collapsedChanged") == [("collapsedChanged", True)]
        rec.clear()
        model.collapsed = True
        assert rec.events == []

    def test_set_position_emits_and_no_op_on_equal(self) -> None:
        graph = Graph()
        note = graph.add_note("Title", position=(1.0, 2.0))
        model = NoteModel(note)
        rec = Recorder(model)
        model.set_position(3.0, 4.0)
        assert note.position == (3.0, 4.0)
        assert rec.named("positionChanged") == [("positionChanged", 3.0, 4.0)]
        rec.clear()
        model.set_position(3.0, 4.0)
        assert rec.events == []

    def test_host_is_read_only_and_no_attached_signal(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        note_id = model.add_note("N", host=("node", sid))
        note_model = model.note_model(note_id)
        assert note_model.host == ("node", sid)
        assert not hasattr(note_model, "attachedChanged")
        assert not hasattr(note_model, "notify_attachment")
        with pytest.raises(AttributeError):
            note_model.host = ("node", sid)


class TestGraphModelDirtyRelay:
    def test_param_edit_relays_node_dirtied_downstream(self) -> None:
        graph, model, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        model.subscribe()
        rec = Recorder(model)
        graph.node(sid).params.set("n", 6)
        dirtied = {event[1] for event in rec.named("nodeDirtied")}
        assert dirtied == {sid, did}

    def test_render_only_edit_relays_without_dirtying(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        model.subscribe()
        plot = PlotNode()
        model.add_node(plot)
        plot.mark_clean()
        rec = Recorder(model)
        plot.params.set("show", False)  # dirties_on_edit = False
        assert rec.named("nodeDirtied") == [("nodeDirtied", plot.id)]
        assert not plot.dirty  # redraw channel only: still clean
        assert model.node_model(plot.id).badge == "clean"

    def test_relay_refreshes_node_model_badge(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        model.subscribe()
        node_model = model.node_model(sid)
        graph.node(sid).mark_clean()
        node_model.refresh_state()
        rec = Recorder(node_model)
        graph.mark_dirty(sid)
        assert rec.named("stateChanged") == [("stateChanged", "dirty")]


class TestGraphModelCacheRefresh:
    """``disconnect`` / ``remove_node`` refresh a consumer-losing
    source's NodeModel so the cache dot tracks base's own
    ``Graph.recheck_cache`` (models/graph.py steps 3.3 -- cache toggle
    plan)."""

    @staticmethod
    def _fanned_source(model: GraphModel):
        src = ArraySourceNode()
        d1, d2 = DoubleNode(), DoubleNode()
        sid = model.add_node(src)
        d1id = model.add_node(d1)
        d2id = model.add_node(d2)
        model.connect(sid, d1id, "x")
        model.connect(sid, d2id, "x")
        return src, sid, d1id, d2id

    def test_disconnect_second_consumer_emits_cache_changed_false(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        src, sid, d1id, d2id = self._fanned_source(model)
        graph.evaluate([d1id, d2id])
        assert src.has_cache  # auto policy, fan-out 2
        src_model = model.node_model(sid)
        src_model.refresh_state()  # sync the cache-presence tracking to True
        rec = Recorder(src_model)
        model.disconnect(d2id, "x")
        assert not src.has_cache
        assert rec.named("cacheChanged") == [("cacheChanged", False)]

    def test_remove_node_consumer_emits_cache_changed_false_on_source(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        src, sid, d1id, d2id = self._fanned_source(model)
        graph.evaluate([d1id, d2id])
        assert src.has_cache
        src_model = model.node_model(sid)
        src_model.refresh_state()
        rec = Recorder(src_model)
        model.remove_node(d2id)
        assert not src.has_cache
        assert rec.named("cacheChanged") == [("cacheChanged", False)]


class TestGraphModelSelection:
    def test_select_emits_and_stores(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        rec = Recorder(model)
        model.select(sid)
        assert model.selection == (sid,)
        assert rec.named("selectionChanged") == [("selectionChanged", (sid,))]

    def test_reselect_same_id_is_silent(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        model.select(sid)
        rec = Recorder(model)
        model.select(sid)
        assert rec.events == []

    def test_select_unknown_raises_and_keeps_state(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        model.select(sid)
        rec = Recorder(model)
        with pytest.raises(ValidationError):
            model.select(999_999)
        assert model.selection == (sid,)
        assert rec.events == []

    def test_deselect(self) -> None:
        graph, model, (sid,) = chain(ArraySourceNode())
        model.select(sid)
        rec = Recorder(model)
        model.deselect()
        assert model.selection == ()
        assert rec.named("selectionChanged") == [("selectionChanged", ())]
        rec.clear()
        model.deselect()  # idempotent, silent
        assert rec.events == []


class TestGraphModelSelectMany:
    def test_order_preserved_and_deduped(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        a = model.add_node(ArraySourceNode())
        b = model.add_node(ArraySourceNode())
        c = model.add_node(ArraySourceNode())
        rec = Recorder(model)
        model.select_many([c, a, c, b])
        assert model.selection == (c, a, b)
        assert rec.named("selectionChanged") == [("selectionChanged", (c, a, b))]

    def test_unchanged_selection_is_silent(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        a = model.add_node(ArraySourceNode())
        b = model.add_node(ArraySourceNode())
        model.select_many([a, b])
        rec = Recorder(model)
        model.select_many([a, b])
        assert rec.events == []

    def test_unknown_id_raises_and_keeps_state(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        a = model.add_node(ArraySourceNode())
        b = model.add_node(ArraySourceNode())
        model.select_many([a])
        rec = Recorder(model)
        with pytest.raises(ValidationError):
            model.select_many([a, b, 999_999])
        assert model.selection == (a,)
        assert rec.events == []

    def test_empty_selection_deselects(self) -> None:
        graph, model, (a,) = chain(ArraySourceNode())
        model.select(a)
        rec = Recorder(model)
        model.select_many([])
        assert model.selection == ()
        assert rec.named("selectionChanged") == [("selectionChanged", ())]


# ---------------------------------------------------------------------------
# NodeModel
# ---------------------------------------------------------------------------


class TestNodeModel:
    def test_title_setter_delegates_and_emits(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        model.title = "My Source"
        assert node.title == "My Source"
        assert rec.named("titleChanged") == [("titleChanged", "My Source")]
        rec.clear()
        model.title = "My Source"  # unchanged: silent
        assert rec.events == []

    def test_position_setter_delegates_and_emits(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        model.set_position(10, -3.5)
        assert node.position == (10.0, -3.5)
        assert model.position == (10.0, -3.5)
        assert rec.named("positionChanged") == [("positionChanged", 10.0, -3.5)]
        rec.clear()
        model.set_position(10.0, -3.5)
        assert rec.events == []

    def test_badge_precedence_evaluating_over_error_over_dirty(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        assert model.badge == "dirty"  # a new node has never evaluated
        node.mark_error("bad")
        model.refresh_state()
        assert model.badge == "error"
        model.set_runtime_state("evaluating")
        assert model.badge == "evaluating"  # runtime overrides error
        model.clear_runtime_state()
        assert model.badge == "error"
        node.mark_dirty()  # clears the error
        model.refresh_state()
        assert model.badge == "dirty"
        node.mark_clean()
        model.refresh_state()
        assert model.badge == "clean"

    def test_pending_runtime_state(self) -> None:
        node = ArraySourceNode()
        node.mark_clean()
        model = NodeModel(node)
        model.set_runtime_state("pending")
        assert model.badge == "pending"
        assert model.runtime_state == "pending"
        model.clear_runtime_state()
        assert model.badge == "clean"

    def test_unknown_runtime_state_raises(self) -> None:
        model = NodeModel(ArraySourceNode())
        with pytest.raises(ValueError):
            model.set_runtime_state("busy")

    def test_state_changed_emitted_only_on_change(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        model.refresh_state()  # still dirty: silent
        assert rec.events == []
        model.set_runtime_state("evaluating")
        node.mark_clean()
        model.clear_runtime_state()
        assert rec.named("stateChanged") == [
            ("stateChanged", "evaluating"),
            ("stateChanged", "clean"),
        ]

    def test_node_id(self) -> None:
        node = ArraySourceNode()
        assert NodeModel(node).node_id == node.id


class TestNodeModelVisiblePorts:
    def test_standalone_model_shows_every_input(self) -> None:
        node = PlotNode()
        model = NodeModel(node)
        assert model.visible_inputs() == tuple(node.inputs)

    def test_graph_backed_model_hides_quiet_ports(self) -> None:
        graph = Graph()
        node = PlotNode()
        graph.add_node(node)
        model = NodeModel(node, graph=graph)
        assert model.visible_inputs() == ("in",)

    def test_refresh_ports_emits_only_on_change(self) -> None:
        graph = Graph()
        node = PlotNode()
        graph.add_node(node)
        model = NodeModel(node, graph=graph)
        fired: list[int] = []
        model.portsChanged.connect(lambda: fired.append(1))
        model.refresh_ports()
        assert fired == []
        node.params.set("color_by", "rgba")
        model.refresh_ports()
        model.refresh_ports()
        assert fired == [1]
        node.params.set("color_by", "values")
        model.refresh_ports()
        assert fired == [1, 1]


class TestNodeModelPortSides:
    """Per-node port sides (SCHEMA, "Node representation")."""

    def test_defaults(self) -> None:
        model = NodeModel(ArraySourceNode())
        assert model.input_side == "left"
        assert model.output_side == "right"
        assert model.supports_port_sides is True

    def test_set_port_sides_delegates_and_emits_once(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        model.set_port_sides("top", "bottom")
        assert node.input_side == "top"
        assert node.output_side == "bottom"
        assert model.input_side == "top"
        assert model.output_side == "bottom"
        assert rec.named("portSidesChanged") == [("portSidesChanged", "top", "bottom")]

    def test_no_emit_on_same_values(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        model.set_port_sides("top", "bottom")
        rec = Recorder(model)
        model.set_port_sides("top", "bottom")
        assert rec.events == []

    def test_invalid_side_raises_and_leaves_state_untouched(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        with pytest.raises(ValueError):
            model.set_port_sides("diagonal", "right")
        assert model.input_side == "left"
        assert model.output_side == "right"
        assert rec.events == []

    def test_set_port_side_overrides_one_input_and_emits(self) -> None:
        node = DoubleNode()
        model = NodeModel(node)
        rec = Recorder(model)
        model.set_port_side("x", "top")
        assert model.effective_input_side("x") == "top"
        assert model.input_side == "left"
        assert model.port_sides == {"x": "top"}
        assert node.port_sides == {"x": "top"}
        assert rec.named("portSidesChanged") == [("portSidesChanged", "left", "right")]

    def test_set_port_side_same_effective_side_does_not_emit(self) -> None:
        model = NodeModel(DoubleNode())
        rec = Recorder(model)
        model.set_port_side("x", "left")
        assert rec.events == []
        assert model.port_sides == {}

    def test_set_port_side_validates(self) -> None:
        model = NodeModel(DoubleNode())
        rec = Recorder(model)
        with pytest.raises(ValueError):
            model.set_port_side("x", "diagonal")
        with pytest.raises(ValueError):
            model.set_port_side("nope", "top")
        assert model.port_sides == {}
        assert rec.events == []

    def test_set_port_sides_clears_overrides(self) -> None:
        model = NodeModel(DoubleNode())
        model.set_port_side("x", "top")
        rec = Recorder(model)
        model.set_port_sides("left", "right")  # same role defaults
        assert model.port_sides == {}
        assert model.effective_input_side("x") == "left"
        assert rec.named("portSidesChanged") == [("portSidesChanged", "left", "right")]

    def test_plotter_does_not_support_port_sides(self) -> None:
        assert PlotterNode.supports_port_sides is False
        model = NodeModel(PlotterNode())
        assert model.supports_port_sides is False


class TestNodeModelCache:
    def test_force_cache_false_by_default(self) -> None:
        model = NodeModel(ArraySourceNode())
        assert model.force_cache is False
        assert model.cache_pinned is False

    def test_force_cache_setter_toggles_policy_and_emits(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        model.force_cache = True
        assert node.cache_policy == "always"
        assert rec.named("forceCacheChanged") == [("forceCacheChanged", True)]
        rec.clear()
        model.force_cache = True  # unchanged: silent
        assert rec.events == []
        model.force_cache = False
        assert node.cache_policy == "auto"
        assert rec.named("forceCacheChanged") == [("forceCacheChanged", False)]

    def test_pinned_node_setter_raises_and_reads_true(self) -> None:
        node = SnapshotNode(Array(np.arange(3.0)))
        model = NodeModel(node)
        assert model.cache_pinned is True
        assert model.force_cache is True
        with pytest.raises(ValidationError):
            model.force_cache = False

    def test_has_cache_mirrors_base(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        assert model.has_cache is False
        node.store_cache(Array(np.arange(2.0)))
        assert model.has_cache is True

    def test_refresh_state_emits_cache_changed_on_transition(self) -> None:
        node = ArraySourceNode()
        model = NodeModel(node)
        rec = Recorder(model)
        node.store_cache(Array(np.arange(2.0)))
        model.refresh_state()
        assert rec.named("cacheChanged") == [("cacheChanged", True)]
        rec.clear()
        model.refresh_state()  # unchanged: silent
        assert rec.events == []
        node.clear_cache()
        model.refresh_state()
        assert rec.named("cacheChanged") == [("cacheChanged", False)]


# ---------------------------------------------------------------------------
# ParameterSetModel
# ---------------------------------------------------------------------------


def make_params() -> ParameterSet:
    params = ParameterSet(
        (
            Parameter("count", ParamKind.INT, 3, minimum=1, maximum=10, step=1),
            Parameter(
                "radius",
                ParamKind.FLOAT,
                1.5,
                unit_choices=("R_sun", "km"),
            ),
            Parameter("mode", ParamKind.CHOICE, "fast", choices=("fast", "slow")),
        )
    )
    params.seed_passthrough({"cubic": False, "ds_min": 0.001})
    return params


class TestParameterSetModel:
    def test_rows_reflect_both_layers(self) -> None:
        model = ParameterSetModel(make_params())
        rows = model.rows()
        assert [row.name for row in rows] == [
            "count",
            "radius",
            "mode",
            "cubic",
            "ds_min",
        ]
        count, radius, mode, cubic, ds_min = rows
        assert (count.kind, count.value) == ("INT", 3)
        assert (count.minimum, count.maximum, count.step) == (1, 10, 1)
        assert count.is_declared and not count.changed
        assert radius.unit == "R_sun"
        assert radius.unit_choices == ("R_sun", "km")
        assert mode.choices == ("fast", "slow")
        assert all(row.enabled for row in rows)
        assert not any(row.pickable for row in rows)  # default off
        assert not cubic.is_declared and not cubic.changed
        assert (ds_min.kind, ds_min.value) == ("FLOAT", 0.001)

    def test_passthrough_changed_flag_after_model_edit(self) -> None:
        model = ParameterSetModel(make_params())
        model.set_value("cubic", True)
        row = model.row("cubic")
        assert row.changed and row.value is True
        assert model.base.forwarded()["cubic"] is True  # sparse override

    def test_pickable_rides_to_row(self) -> None:
        params = ParameterSet((Parameter("values", ParamKind.STR, "", pickable=True),))
        model = ParameterSetModel(params)
        assert model.row("values").pickable is True

    def test_disabled_row_reflects_port_shadowing(self) -> None:
        params = make_params()
        params.disable(("count",))
        model = ParameterSetModel(params)
        assert model.row("count").enabled is False

    def test_set_value_validation_error_propagates(self) -> None:
        model = ParameterSetModel(make_params())
        model.subscribe()
        rec = Recorder(model)
        with pytest.raises(ValidationError):
            model.set_value("count", 99)  # > maximum
        assert model.base["count"].value == 3  # untouched
        assert rec.events == []

    def test_on_before_edit_and_on_edit_failed_hooks(self) -> None:
        """``on_before_edit`` fires
        before every edit method's base call; a rejected edit
        (``ValidationError``) additionally fires ``on_edit_failed``
        (the editing controller wires ``HistoryController.
        discard_last`` there) -- a successful edit never does."""
        model = ParameterSetModel(make_params())
        before: list[str] = []
        failed: list[str] = []
        model.on_before_edit = before.append
        model.on_edit_failed = lambda: failed.append("failed")

        model.set_value("count", 5)  # legal
        assert before == ["count"]
        assert failed == []

        with pytest.raises(ValidationError):
            model.set_value("count", 99)  # > maximum
        assert before == ["count", "count"]
        assert failed == ["failed"]

    def test_on_edit_failed_fires_for_unit_lock_symmetric_and_reset(self) -> None:
        """Every editing method (not just ``set_value``) fires
        ``on_edit_failed`` on a rejected edit."""
        params = ParameterSet((Parameter("window", ParamKind.RANGE, (0.0, 10.0)),))
        model = ParameterSetModel(params)
        failed: list[str] = []
        model.on_edit_failed = lambda: failed.append("failed")

        with pytest.raises(ValidationError):
            model.set_unit("window", "not-a-real-unit")
        assert failed == ["failed"]

    def test_set_unit_delegates_and_emits(self) -> None:
        model = ParameterSetModel(make_params())
        model.subscribe()
        rec = Recorder(model)
        model.set_unit("radius", "km")
        assert model.base["radius"].unit == "km"
        assert rec.named("parameterChanged") == [("parameterChanged", "radius")]

    def test_on_change_chaining_preserves_node_dirtying(self) -> None:
        """A model-driven edit still dirties the graph (chained hook)."""
        graph, gmodel, (sid, did) = chain(ArraySourceNode(), DoubleNode())
        src = graph.node(sid)
        src.mark_clean()
        graph.node(did).mark_clean()
        pmodel = ParameterSetModel(src.params)
        pmodel.subscribe()
        rec = Recorder(pmodel)
        pmodel.set_value("n", 8)
        assert src.dirty  # the node's original wiring still ran (first)
        assert graph.node(did).dirty  # ... and walked downstream
        assert rec.named("parameterChanged") == [("parameterChanged", "n")]

    def test_teardown_restores_node_hook(self) -> None:
        """After teardown the original on_changed pathway still fires."""
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        src = graph.node(sid)
        pmodel = ParameterSetModel(src.params)
        pmodel.subscribe()
        pmodel.teardown()
        src.mark_clean()
        rec = Recorder(pmodel)
        src.params.set("n", 5)
        assert src.dirty  # original single-slot hook restored, still live
        assert rec.events == []  # the model is detached

    def test_row_unknown_name_raises(self) -> None:
        model = ParameterSetModel(make_params())
        with pytest.raises(KeyError):
            model.row("nope")

    def test_edit_re_emits_rows_narrowed_by_the_node_hook(self) -> None:
        """The node's own ``_on_param_change`` hook runs before the
        model's (module docstring, "Hook chaining"), so a sibling row
        it narrows is already updated by the time the model re-scans --
        both the edited row and the narrowed one re-announce."""
        node = NarrowingNode()
        model = ParameterSetModel(node.params)
        model.subscribe()
        rec = Recorder(model)

        model.set_value("a", "y")

        assert set(rec.named("parameterChanged")) == {
            ("parameterChanged", "a"),
            ("parameterChanged", "b"),
        }
        assert model.row("b").choices == ("3",)


class TestParameterSetModelWired:
    """``ParamRow.wired`` / :meth:`ParameterSetModel.refresh_wired`
    (SCHEMA § parameter ports)."""

    def test_row_wired_false_by_default(self) -> None:
        model = ParameterSetModel(make_params())
        assert model.row("count").wired is False

    def test_row_wired_true_and_shows_wired_value(self) -> None:
        params = make_params()
        params["count"].set_wired(7)
        model = ParameterSetModel(params)
        row = model.row("count")
        assert row.wired is True
        assert row.value == 7

    def test_is_auto_false_while_wired(self) -> None:
        params = make_params()
        params["count"].set_derived(9)  # would be "auto" while blank
        params["count"].set(None)
        model = ParameterSetModel(params)
        assert model.row("count").is_auto is True  # blank, derived set

        params["count"].set_wired(4)
        assert model.row("count").is_auto is False
        assert model.row("count").wired is True

    def test_refresh_wired_emits_parameter_changed_per_wired_param(self) -> None:
        params = make_params()
        params["count"].set_wired(2)
        params["radius"].set_wired(3.5)
        model = ParameterSetModel(params)
        model.subscribe()
        rec = Recorder(model)

        model.refresh_wired()

        assert set(rec.named("parameterChanged")) == {
            ("parameterChanged", "count"),
            ("parameterChanged", "radius"),
        }

    def test_refresh_wired_calls_refresh_structure(self) -> None:
        params = make_params()
        params["count"].set_wired(2)
        model = ParameterSetModel(params)
        model.subscribe()
        # Disable "count" behind refresh_wired's back (simulating a
        # port connect) so refresh_structure's enabled-set comparison
        # has something to notice.
        params["count"].enabled = False
        rec = Recorder(model)

        model.refresh_wired()

        assert ("structureChanged",) in rec.events

    def test_refresh_wired_noop_with_no_wired_params(self) -> None:
        model = ParameterSetModel(make_params())
        model.subscribe()
        rec = Recorder(model)
        model.refresh_wired()  # must not raise
        assert rec.named("parameterChanged") == []

    def test_refresh_wired_still_emits_wired_rows(self) -> None:
        """A wired row re-announces on every call even when its
        descriptor has not changed since the previous one -- the pass
        may have re-supplied the identical wired value."""
        params = make_params()
        params["count"].set_wired(2)
        model = ParameterSetModel(params)
        model.subscribe()
        model.refresh_wired()
        rec = Recorder(model)

        model.refresh_wired()  # nothing changed underneath

        assert rec.named("parameterChanged") == [("parameterChanged", "count")]


class TestParameterSetModelLockAndDerived:
    def make(self) -> ParameterSet:
        return ParameterSet((Parameter("window", ParamKind.RANGE, (0.0, 10.0)),))

    def test_row_carries_lock_derived_is_auto(self) -> None:
        params = self.make()
        model = ParameterSetModel(params)
        row = model.row("window")
        assert row.lock is False
        assert row.derived is None
        assert row.is_auto is False
        params["window"].set(None)
        params["window"].set_derived((1.0, 5.0))
        row = model.row("window")
        assert row.derived == (1.0, 5.0)
        assert row.is_auto is True

    def test_quantities_row_copies_derived(self) -> None:
        fields = (Parameter("unit", ParamKind.STR, ""),)
        params = ParameterSet(
            (Parameter("q", ParamKind.QUANTITIES, (), fields=fields),)
        )
        params["q"].set_derived([{"name": "br", "unit": "MAS_b"}])
        row = ParameterSetModel(params).row("q")
        assert row.derived == ({"name": "br", "unit": "MAS_b"},)
        assert row.derived[0] is not params["q"].derived[0]

    def test_choice_row_is_auto_with_none_value_and_derived(self) -> None:
        params = ParameterSet(
            (Parameter("c", ParamKind.CHOICE, None, choices=["a", "b"]),)
        )
        model = ParameterSetModel(params)
        assert model.row("c").is_auto is False
        params["c"].set_derived("a")
        row = model.row("c")
        assert row.is_auto is True
        assert row.derived == "a"
        assert row.value is None

    def test_row_carries_choice_labels(self) -> None:
        params = ParameterSet(
            (
                Parameter(
                    "mode",
                    ParamKind.CHOICE,
                    "a",
                    choices=["a", "b"],
                    choice_labels={"a": "Alpha"},
                ),
                Parameter("plain", ParamKind.CHOICE, "a", choices=["a", "b"]),
            )
        )
        model = ParameterSetModel(params)
        assert model.row("mode").choice_labels == (("a", "Alpha"),)
        assert model.row("plain").choice_labels is None

    def test_set_lock_chains_node_hook(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        node = RangeSourceNode()
        model.add_node(node)
        node.mark_clean()
        pmodel = ParameterSetModel(node.params)
        pmodel.subscribe()
        rec = Recorder(pmodel)
        pmodel.set_lock("window", True)
        assert node.params["window"].lock is True
        assert node.dirty  # the node's own on_changed wiring still ran
        assert rec.named("parameterChanged") == [("parameterChanged", "window")]

    def test_row_carries_symmetric(self) -> None:
        params = self.make()
        model = ParameterSetModel(params)
        assert model.row("window").symmetric is False
        params["window"].set_symmetric(True)
        assert model.row("window").symmetric is True

    def test_set_symmetric_chains_node_hook(self) -> None:
        graph = Graph()
        model = GraphModel(graph)
        node = RangeSourceNode()
        model.add_node(node)
        node.mark_clean()
        pmodel = ParameterSetModel(node.params)
        pmodel.subscribe()
        rec = Recorder(pmodel)
        pmodel.set_symmetric("window", True)
        assert node.params["window"].symmetric is True
        assert node.dirty  # the node's own on_changed wiring still ran
        assert rec.named("parameterChanged") == [("parameterChanged", "window")]

    def test_reset_auto_commits_none(self) -> None:
        params = self.make()
        params["window"].set((2.0, 3.0))
        params["window"].set_derived((0.0, 10.0))
        model = ParameterSetModel(params)
        model.reset_auto("window")
        row = model.row("window")
        assert row.value is None
        assert row.is_auto is True


class TestParameterSetModelRelevance:
    """The relevance mechanism: a ``visible_params`` hook filters
    declared rows and drives ``structureChanged``."""

    def test_no_hook_shows_every_declared_row(self) -> None:
        model = ParameterSetModel(make_params())
        assert [row.name for row in model.rows()] == [
            "count",
            "radius",
            "mode",
            "cubic",
            "ds_min",
        ]

    def test_hook_returning_none_shows_everything(self) -> None:
        model = ParameterSetModel(make_params(), lambda: None)
        assert [row.name for row in model.rows()] == [
            "count",
            "radius",
            "mode",
            "cubic",
            "ds_min",
        ]

    def test_hook_filters_declared_rows_only(self) -> None:
        # Passthrough ("advanced") rows are never filtered.
        model = ParameterSetModel(make_params(), lambda: ("count",))
        assert [row.name for row in model.rows()] == [
            "count",
            "cubic",
            "ds_min",
        ]

    def test_structure_changed_fires_when_visible_set_differs(self) -> None:
        state = {"visible": ("count",)}
        model = ParameterSetModel(make_params(), lambda: state["visible"])
        model.subscribe()
        rec = Recorder(model)
        state["visible"] = ("count", "mode")
        model.set_value("count", 5)
        assert rec.named("parameterChanged") == [("parameterChanged", "count")]
        assert rec.named("structureChanged") == [("structureChanged",)]

    def test_structure_changed_silent_when_visible_set_unchanged(self) -> None:
        model = ParameterSetModel(make_params(), lambda: ("count", "mode"))
        model.subscribe()
        rec = Recorder(model)
        model.set_value("count", 5)
        assert rec.named("structureChanged") == []


class TestParameterSetModelRefreshStructure:
    """``refresh_structure()`` (C3, SCHEMA § Plot relevance): the model
    recomputes its own visible-name set on demand, for a controller
    reacting to a connect/disconnect on the selected node -- not only
    on a parameter edit."""

    def test_emits_when_visible_set_changed_since_last_render(self) -> None:
        state = {"visible": ("count",)}
        model = ParameterSetModel(make_params(), lambda: state["visible"])
        model.subscribe()
        rec = Recorder(model)
        state["visible"] = ("count", "mode")
        model.refresh_structure()
        assert rec.named("structureChanged") == [("structureChanged",)]

    def test_silent_when_visible_set_unchanged(self) -> None:
        model = ParameterSetModel(make_params(), lambda: ("count", "mode"))
        model.subscribe()
        rec = Recorder(model)
        model.refresh_structure()
        assert rec.named("structureChanged") == []

    def test_updates_the_cached_baseline(self) -> None:
        # A refresh_structure() call updates _last_visible, so a later
        # parameter edit that keeps the (now current) set does not
        # re-fire.
        state = {"visible": ("count",)}
        model = ParameterSetModel(make_params(), lambda: state["visible"])
        model.subscribe()
        state["visible"] = ("count", "mode")
        model.refresh_structure()
        rec = Recorder(model)
        model.set_value("count", 5)
        assert rec.named("structureChanged") == []

    def test_emits_when_port_groups_changed(self) -> None:
        """SCHEMA § parameter ports: a ⊕/⊖ exposure toggle on
        the selected node changes the ``exposed`` flag on the affected
        ``PortGroup`` -- ``refresh_structure`` must catch that too, not
        just the visible/enabled sets."""
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.base.params import Parameter, ParameterSet, ParamKind

        class _Shadowed(FunctionNode):
            def declare_ports(self):
                return (
                    Port(
                        "lps",
                        (Kind("primitive", "array"),),
                        optional=True,
                        shadows=("n", "r"),
                    ),
                )

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    [Parameter("n", ParamKind.INT, 1), Parameter("r", ParamKind.FLOAT, 1.0)]
                )

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> None:
                return None

        node = _Shadowed()
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        model.subscribe()
        rec = Recorder(model)

        node.expose_port("lps")
        model.refresh_structure()
        assert rec.named("structureChanged") == [("structureChanged",)]

        model.refresh_structure()  # no further change -- silent
        assert len(rec.named("structureChanged")) == 1

    def test_emits_when_enabled_set_changed(self) -> None:
        # Port shadowing flips Parameter.enabled with no edit of its
        # own; the pane must rebuild so the grayed rows come back
        # (Trace Forward's n/r after deleting the lps edge).
        params = make_params()
        model = ParameterSetModel(params, lambda: ("count", "mode"))
        model.subscribe()
        rec = Recorder(model)
        params.disable(("count",))
        model.refresh_structure()
        assert rec.named("structureChanged") == [("structureChanged",)]
        assert not model.row("count").enabled
        params.enable(("count",))
        model.refresh_structure()
        assert len(rec.named("structureChanged")) == 2
        assert model.row("count").enabled
        model.refresh_structure()
        assert len(rec.named("structureChanged")) == 2

    def test_refresh_structure_emits_rows_whose_bounds_or_derived_changed(
        self,
    ) -> None:
        """A selection-time or pass-time domain refresh that moves
        bounds/derived behind the model's back, with no visible-set
        change of its own, still needs its editors refilled (SCHEMA,
        "Interface refresh")."""
        params = make_params()
        model = ParameterSetModel(params)
        model.subscribe()
        rec = Recorder(model)
        params["count"].set_bounds(1, 20)  # quiet -- no change-hook fired
        model.refresh_structure()
        assert rec.named("parameterChanged") == [("parameterChanged", "count")]

    def test_unchanged_rows_are_not_re_emitted(self) -> None:
        model = ParameterSetModel(make_params())
        model.subscribe()
        rec = Recorder(model)
        model.refresh_structure()  # nothing changed anywhere
        assert rec.named("parameterChanged") == []


class TestParamRowVector:
    """New ``ParamRow`` fields for C2 (``length``/``component_labels``/
    ``component_units``)."""

    def test_vector_row_carries_length_labels_units_and_tuple_value(self) -> None:
        params = ParameterSet(
            (
                Parameter(
                    "center",
                    ParamKind.VECTOR,
                    (1.0, 2.0, 3.0),
                    length=3,
                    component_labels=("r", "θ", "φ"),
                    component_units=("R_sun", "rad", "rad"),
                ),
            )
        )
        row = ParameterSetModel(params).row("center")
        assert row.kind == "VECTOR"
        assert row.value == (1.0, 2.0, 3.0)
        assert isinstance(row.value, tuple)
        assert row.length == 3
        assert row.component_labels == ("r", "θ", "φ")
        assert row.component_units == ("R_sun", "rad", "rad")

    def test_non_vector_row_has_no_length_or_labels(self) -> None:
        row = ParameterSetModel(make_params()).row("count")
        assert row.length is None
        assert row.component_labels is None
        assert row.component_units is None


class TestParamRowFramed:
    @staticmethod
    def _model():
        from _pva.base.nodes.shapes import SphereNode

        node = SphereNode()
        graph = Graph()
        graph.add_node(node)
        return node, ParameterSetModel(node.params)

    def test_param_row_carries_frame_fields(self) -> None:
        _node, model = self._model()
        row = model.row("center")
        assert (row.framed, row.frame, row.display_units) == (True, "rtp", None)
        model.base["center"].set_frame("xyz")
        model.base["center"].set_display_units(("km", None, None))
        row = model.row("center")
        assert (row.frame, row.display_units) == ("xyz", ("km", None, None))
        other = model.row("radius")
        assert (other.framed, other.frame, other.display_units) == (
            False,
            "rtp",
            None,
        )

    def test_model_set_frame_records_before_edit_and_emits_parameter_changed(
        self,
    ) -> None:
        node, model = self._model()
        node.mark_clean()
        model.subscribe()
        rec = Recorder(model)
        before: list[str] = []
        model.on_before_edit = before.append

        model.set_frame("center", "xyz")

        assert before == ["center"]
        assert rec.events.count(("parameterChanged", "center")) == 1
        assert model.row("center").frame == "xyz"
        assert node.dirty is False

    def test_model_set_display_units_failure_calls_on_edit_failed_and_raises(
        self,
    ) -> None:
        _node, model = self._model()
        failed: list[str] = []
        model.on_edit_failed = lambda: failed.append("failed")
        with pytest.raises(ValidationError):
            model.set_display_units("center", ("deg", None, None))
        assert failed == ["failed"]
        assert model.row("center").display_units is None
        with pytest.raises(ValidationError):
            model.set_frame("center", "polar")
        assert failed == ["failed", "failed"]


# ---------------------------------------------------------------------------
# TerminalModel
# ---------------------------------------------------------------------------


class TestTerminalModel:
    def test_append_stores_and_emits(self) -> None:
        model = TerminalModel()
        rec = Recorder(model)
        record = LogRecord("error", 3, "Reader", "file not found")
        model.append(record)
        assert model.records() == (record,)
        assert rec.events == [("recordAppended", record)]
        assert len(model) == 1

    def test_record_defaults_and_validation(self) -> None:
        record = LogRecord("info", None, "app", "hello")
        assert record.timestamp > 0
        with pytest.raises(ValueError):
            LogRecord("verbose", None, "app", "nope")

    def test_warning_is_a_valid_severity(self) -> None:
        record = LogRecord("warning", 4, "Tracer", "still computing")
        assert record.severity == "warning"
        assert terminal_module.SEVERITIES == ("error", "warning", "info")

    def test_ring_drops_oldest(self) -> None:
        model = TerminalModel(max_records=3)
        Recorder(model)
        for i in range(5):
            model.append(LogRecord("info", None, "app", f"m{i}"))
        assert [r.message for r in model.records()] == ["m2", "m3", "m4"]
        assert model.max_records == 3

    def test_clear(self) -> None:
        model = TerminalModel()
        rec = Recorder(model)
        model.append(LogRecord("info", None, "app", "x"))
        model.clear()
        assert model.records() == ()
        assert rec.events[-1] == ("cleared",)

    def test_append_rejects_non_record(self) -> None:
        model = TerminalModel()
        with pytest.raises(TypeError):
            model.append("not a record")  # type: ignore[arg-type]

    def test_bad_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            TerminalModel(max_records=0)


# ---------------------------------------------------------------------------
# MetricsModel
# ---------------------------------------------------------------------------


class TestMetricsModel:
    def test_pass_ingestion_over_real_graph(self) -> None:
        graph, gmodel, (sid, did, lid) = chain(
            ArraySourceNode(), DoubleNode(), SinkNode()
        )
        result = graph.evaluate([lid])
        metrics = MetricsModel(graph)
        rec = Recorder(metrics)
        metrics.update_from_pass(result)
        assert rec.events == [("metricsChanged",)]
        snap = metrics.snapshot()
        assert set(snap["timings"]) == {sid, did, lid}
        assert snap["last_pass_duration"] == pytest.approx(sum(result.timings.values()))
        assert (snap["failed"], snap["skipped"]) == (0, 0)

    def test_pass_ingestion_counts_failures(self) -> None:
        graph, gmodel, (sid, fid, lid) = chain(
            ArraySourceNode(), FailingNode(), SinkNode()
        )
        result = graph.evaluate([lid])
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.update_from_pass(result)
        snap = metrics.snapshot()
        assert snap["failed"] == 1
        assert snap["skipped"] == 1  # the demanded sink was skipped

    def test_memory_sums_cached_payload_nbytes(self) -> None:
        graph, gmodel, (sid, did, lid) = chain(
            ArraySourceNode(), DoubleNode(), SinkNode()
        )
        src = graph.node(sid)
        src.cache_policy = "always"
        opaque = OpaqueSourceNode()
        opaque.cache_policy = "always"
        oid = gmodel.add_node(opaque)
        graph.evaluate([lid, oid])
        assert src.has_cache and opaque.has_cache
        metrics = MetricsModel(graph)
        rec = Recorder(metrics)
        metrics.update_memory()
        assert rec.events == [("metricsChanged",)]
        snap = metrics.snapshot()
        # 4 float64 elements = 32 bytes; the opaque payload is guarded.
        assert snap["memory_per_node"][sid] == 32
        assert oid not in snap["memory_per_node"]
        assert snap["memory_total"] == sum(snap["memory_per_node"].values())

    def test_update_memory_explicit_graph_argument(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        graph.node(sid).cache_policy = "always"
        graph.evaluate([sid])
        metrics = MetricsModel(Graph())  # wrapping an unrelated graph
        Recorder(metrics)
        metrics.update_memory(graph)
        assert metrics.snapshot()["memory_per_node"] == {sid: 32}

    def test_ingest_pass_emits_once(self) -> None:
        """Timings, memory, and cache hits together in
        a single ``metricsChanged`` emission, instead of the ``2 + k``
        separate feed calls would cost."""
        graph, gmodel, (sid, did, lid) = chain(
            ArraySourceNode(), DoubleNode(), SinkNode()
        )
        src = graph.node(sid)
        src.cache_policy = "always"
        result = graph.evaluate([lid])
        assert src.has_cache
        metrics = MetricsModel(graph)
        rec = Recorder(metrics)
        metrics.ingest_pass(result, graph, cache_hit_ids=(sid,))
        assert rec.events == [("metricsChanged",)]
        snap = metrics.snapshot()
        assert set(snap["timings"]) == {sid, did, lid}
        assert snap["memory_per_node"] == {sid: 32}
        assert snap["cache_hits"] == {sid: 1}

    def test_cache_hit_counters(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        rec = Recorder(metrics)
        metrics.record_cache_hit(sid)
        metrics.record_cache_hit(sid)
        metrics.record_cache_hit(999)
        assert metrics.cache_hits == {sid: 2, 999: 1}
        assert metrics.snapshot()["cache_hits"] == {sid: 2, 999: 1}
        assert rec.named("metricsChanged")

    def test_snapshot_shape_and_selection(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        snap = metrics.snapshot()
        assert set(snap) == {
            "node_count",
            "selected_id",
            "selected_type",
            "memory_total",
            "memory_per_node",
            "last_pass_duration",
            "timings",
            "failed",
            "skipped",
            "cache_hits",
        }
        assert snap["node_count"] == 1
        assert snap["selected_id"] is None
        assert snap["last_pass_duration"] is None
        metrics.set_selection(sid)
        snap = metrics.snapshot()
        assert snap["selected_id"] == sid
        assert snap["selected_type"] == "ArraySourceNode"

    def test_selection_wire_format_and_removed_node(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.set_selection(sid)
        gmodel.remove_node(sid)
        snap = metrics.snapshot()
        assert snap["selected_id"] is None  # a removed selection reads none
        assert snap["selected_type"] is None

    def test_set_selection_none_clears(self) -> None:
        """The legacy ``-1`` sentinel is gone --
        ``None`` is the only "nothing selected" value."""
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.set_selection(sid)
        assert metrics.snapshot()["selected_id"] == sid
        metrics.set_selection(None)
        assert metrics.snapshot()["selected_id"] is None

    def test_selected_payload_present_for_a_cached_selected_node(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        graph.node(sid).cache_policy = "always"
        graph.evaluate([sid])
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.set_selection(sid)
        snap = metrics.snapshot()
        assert isinstance(snap["selected_payload"], PayloadSummary)
        assert snap["selected_payload"].kind == "array"

    def test_selected_payload_dirty_sentinel_for_an_uncached_node(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.set_selection(sid)  # never evaluated -- no cache
        snap = metrics.snapshot()
        assert snap["selected_payload"] == "dirty"

    def _last_pass_metrics(self):
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        graph.node(sid).cache_policy = "always"
        result = graph.evaluate([sid])
        summary = payload_summary(graph.node(sid).cached_payload)
        result.summaries[sid] = summary
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.ingest_pass(result, graph)
        metrics.set_selection(sid)
        return graph, gmodel, metrics, sid, summary

    def test_source_tags_cached_then_last_pass_then_none(self) -> None:
        graph, gmodel, metrics, sid, summary = self._last_pass_metrics()
        snap = metrics.snapshot()
        assert snap["selected_payload_source"] == "cached"
        graph.node(sid).clear_cache()
        snap = metrics.snapshot()
        assert snap["selected_payload"] is summary
        assert snap["selected_payload_source"] == "last pass"

    def test_never_evaluated_node_reads_dirty_with_no_source(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.set_selection(sid)
        snap = metrics.snapshot()
        assert snap["selected_payload"] == "dirty"
        assert snap["selected_payload_source"] is None

    def test_last_summaries_pruned_with_removed_nodes(self) -> None:
        graph, gmodel, metrics, sid, _summary = self._last_pass_metrics()
        gmodel.remove_node(sid)
        metrics.refresh()
        assert metrics._last_summaries == {}

    def test_files_ingested_pruned_and_only_for_a_single_selection(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        result = graph.evaluate([sid])
        result.files[sid] = (("file", "/data/a.h5"),)
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.ingest_pass(result, graph)
        assert "selected_files" not in metrics.snapshot()  # nothing selected
        metrics.set_selection(sid)
        assert metrics.snapshot()["selected_files"] == (("file", "/data/a.h5"),)
        metrics.set_selection(None)
        assert "selected_files" not in metrics.snapshot()
        gmodel.remove_node(sid)
        metrics.refresh()
        assert metrics._last_files == {}

    def test_selected_files_empty_without_a_report(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        metrics.set_selection(sid)
        assert metrics.snapshot()["selected_files"] == ()

    def test_refresh_emits_and_remeasures_memory(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        graph.node(sid).cache_policy = "always"
        graph.evaluate([sid])
        metrics = MetricsModel(graph)
        rec = Recorder(metrics)
        assert metrics.snapshot()["memory_total"] == 0
        metrics.refresh()
        assert rec.events == [("metricsChanged",)]
        assert metrics.snapshot()["memory_per_node"] == {sid: 32}
        graph.node(sid).clear_cache()
        metrics.refresh()
        assert metrics.snapshot()["memory_total"] == 0

    def test_scene_probes_feed_the_snapshot(self) -> None:
        from _pva.models.metrics import SceneEntry

        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        assert "scene_memory" not in metrics.snapshot()
        entry = SceneEntry(3, 10, 4, ("v",), 512)
        asked: list[int] = []
        metrics.scene_probe = lambda nid: (asked.append(nid), (entry,))[1]
        metrics.scene_bytes_probe = lambda: 2048
        metrics.set_selection(sid)
        snap = metrics.snapshot()
        assert snap["scene_memory"] == 2048
        assert snap["scene_entries"] == (entry,)
        assert asked == [sid]

    def test_faulty_scene_probe_reads_empty(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)

        def boom(*_a):
            raise RuntimeError("gone")

        metrics.scene_probe = boom
        metrics.scene_bytes_probe = boom
        metrics.set_selection(sid)
        snap = metrics.snapshot()
        assert snap["scene_memory"] == 0
        assert snap["scene_entries"] == ()

    def test_selected_payload_absent_without_a_single_selection(self) -> None:
        graph, gmodel, (sid,) = chain(ArraySourceNode())
        metrics = MetricsModel(graph)
        Recorder(metrics)
        snap = metrics.snapshot()
        assert "selected_payload" not in snap  # no selection at all


class TestParamRowEditor:
    def test_row_mirrors_the_editor_field(self) -> None:
        ps = ParameterSet(
            (
                Parameter("op", ParamKind.NUMCHOICE, 0.5, editor="opacity_function"),
                Parameter("n", ParamKind.INT, 1),
            )
        )
        model = ParameterSetModel(ps)
        assert model.row("op").editor == "opacity_function"
        assert model.row("n").editor is None
