"""Tests for _pva/controllers/history.py: app-wide Undo/Redo.

Headless by construction, mirroring ``tests/test_controllers.py``'s own
``Rig`` (~line 228): a plain ``Graph`` + ``GraphModel`` + controllers,
no worker thread, no dispatch -- every controller call runs
synchronously.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from _pva.base import Graph, PassResult
from _pva.base.errors import ValidationError
from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base.nodes.holders import PickPointHolder
from _pva.base.nodes.leaves import CameraNode
from _pva.base.nodes.materializers import ReadNode
from _pva.base.nodes.plotter import RTPPlotterNode, XYZPlotterNode
from _pva.base.nodes.primitives import ManualArrayNode, NumberNode
from _pva.base.nodes.readers import MASFileNode
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.params import Parameter, ParamKind
from _pva.base.primitives import Array
from _pva.base.session import session_document
from _pva.base.settings import Settings
from _pva.models import ComponentSummary, PayloadSummary
from _pva.controllers.editing import GraphEditingController
from _pva.controllers.history import HistoryController, diff_kind
from _pva.controllers.macros import MacroController
from _pva.controllers.session import SessionController
from _pva.controllers.uinput import UInputController
from _pva.models.graph import GraphModel
from _pva.models.terminal import TerminalModel
from _pva.tests.helpers import point_stack
import _pva.controllers.history as history_mod


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class Rig:
    """One graph + models + controllers, wired like ``build_core`` --
    mirrors ``tests/test_controllers.py``'s ``Rig``, scoped to what
    history needs: no scheduler/worker/dispatch (headless, synchronous
    controller calls only)."""

    def __init__(self, *, undo_depth: int = 100) -> None:
        self.graph = Graph()
        self.model = GraphModel(self.graph)
        self.model.subscribe()
        self.terminal = TerminalModel()
        self.editing = GraphEditingController(self.model, self.terminal)
        self.editing.attach()
        self.uinput = UInputController(self.model, self.terminal)
        self.session = SessionController(
            self.model, self.terminal, dependents=(self.editing, self.uinput)
        )
        self.macros = MacroController(
            self.model,
            request_action=self.editing.request_action,
            terminal_model=self.terminal,
        )
        #: Mutable -- change directly to test depth-limit behavior
        #: without touching the real Settings singleton.
        self.undo_depth = undo_depth
        self.history = HistoryController(
            self.model, self.session, self.terminal, depth=lambda: self.undo_depth
        )
        self.editing.history = self.history
        self.macros.history = self.history
        self.uinput.history = self.history
        self.session.history = self.history
        self.session.dependents = (*self.session.dependents, self.history)

    def add(self, *nodes):
        return [self.model.add_node(node) for node in nodes]

    @property
    def current_model(self) -> GraphModel:
        """The live ``GraphModel`` -- re-read after every call, since a
        structural undo/redo replaces it (``rig.model`` itself stays a
        stale reference to the torn-down one)."""
        return self.session.graph_model


# ---------------------------------------------------------------------------
# diff_kind (pure)
# ---------------------------------------------------------------------------


class TestDiffKind:
    @staticmethod
    def _base_doc() -> dict:
        graph = Graph()
        number = NumberNode()
        graph.add_node(number)
        camera = CameraNode()
        graph.add_node(camera)
        array = ManualArrayNode()
        array.params.set("values", "1,2,3")
        graph.add_node(array)
        graph.expose_port(camera.id, "pos")  # catalog-eligible, opt-in
        graph.connect(array.id, camera.id, "pos")
        graph.add_group("G", [number.id])
        graph.add_note("N", "body", (0.0, 0.0))
        graph.add_macro(number.id, "value", "increment", "Shift+Up", amount=0.1)
        return session_document(graph, None)

    def test_identical_docs_are_inplace(self) -> None:
        doc = self._base_doc()
        assert diff_kind(doc, copy.deepcopy(doc)) == "inplace"

    def test_position_title_ports_params_diff_is_inplace(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        entry = other["nodes"][0]
        entry["position"] = [99.0, 99.0]
        entry["title"] = "renamed"
        entry["params"] = {**entry["params"], "value": {"value": 42.0, "unit": None}}
        assert diff_kind(doc, other) == "inplace"

    def test_port_sides_diff_is_inplace(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["nodes"][0]["port_sides"] = {"x": "top"}
        assert diff_kind(doc, other) == "inplace"

    def test_group_name_and_collapsed_diff_is_inplace(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["groups"][0]["name"] = "renamed"
        other["groups"][0]["collapsed"] = not other["groups"][0]["collapsed"]
        assert diff_kind(doc, other) == "inplace"

    def test_note_title_body_position_collapsed_diff_is_inplace(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["notes"][0]["title"] = "renamed"
        other["notes"][0]["body"] = "new body"
        other["notes"][0]["position"] = [1.0, 2.0]
        other["notes"][0]["collapsed"] = True
        assert diff_kind(doc, other) == "inplace"

    def test_added_node_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        extra = copy.deepcopy(other["nodes"][0])
        extra["id"] = 999
        other["nodes"].append(extra)
        assert diff_kind(doc, other) == "structural"

    def test_edge_diff_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["edges"] = []
        assert diff_kind(doc, other) == "structural"

    def test_route_only_diff_is_inplace(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["edges"][0]["route"] = [[1.0, 2.0], [3.0, 4.0]]
        assert diff_kind(doc, other) == "inplace"
        other["edges"][0]["route"] = [[1.0, 2.0]]
        assert diff_kind(doc, other) == "inplace"

    def test_edge_identity_diff_with_route_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["edges"][0]["route"] = [[1.0, 2.0]]
        other["edges"][0]["port"] = "other"
        assert diff_kind(doc, other) == "structural"

    def test_group_member_diff_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["groups"][0]["members"] = []
        assert diff_kind(doc, other) == "structural"

    def test_note_host_diff_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        del other["notes"][0]["position"]
        other["notes"][0]["node"] = doc["nodes"][0]["id"]
        assert diff_kind(doc, other) == "structural"

    def test_macro_diff_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["macros"][0]["amount"] = 0.2
        assert diff_kind(doc, other) == "structural"

    def test_plotter_diff_is_structural(self) -> None:
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        other["plotter"] = other["nodes"][0]["id"]
        assert diff_kind(doc, other) == "structural"

    def test_exposed_diff_is_structural(self) -> None:
        # SCHEMA § parameter ports: `exposed` is deliberately
        # not in `_NODE_INPLACE_FIELDS` -- a catalog-port change
        # reshapes `Node.inputs` exactly like any other topology edit.
        doc = self._base_doc()
        other = copy.deepcopy(doc)
        (camera_entry,) = (e for e in other["nodes"] if "exposed" in e)
        camera_entry["exposed"] = []
        assert diff_kind(doc, other) == "structural"


# ---------------------------------------------------------------------------
# Recording + structural undo/redo
# ---------------------------------------------------------------------------


class TestAddNode:
    def test_add_undo_removes_redo_readds_same_id(self) -> None:
        rig = Rig()
        node_id = rig.editing.add_node("Number")
        assert node_id in rig.current_model.base
        assert rig.history.can_undo
        assert rig.history.undo_label == "Add Node"

        rig.history.undo()
        assert node_id not in rig.current_model.base
        assert rig.history.can_redo

        rig.history.redo()
        assert node_id in rig.current_model.base


class TestConnectDisconnect:
    def test_connect_undo_redo(self) -> None:
        rig = Rig()
        array_id, camera_id = rig.add(ManualArrayNode(), CameraNode())
        rig.model.base.node(array_id).params.set("values", "1,2,3")
        rig.model.base.expose_port(camera_id, "pos")  # catalog-eligible

        rig.editing.request_connect(array_id, camera_id, "pos")
        assert len(rig.current_model.base.data_edges()) == 1

        rig.history.undo()
        assert len(rig.current_model.base.data_edges()) == 0

        rig.history.redo()
        assert len(rig.current_model.base.data_edges()) == 1

    def test_disconnect_undo_redo(self) -> None:
        rig = Rig()
        array_id, camera_id = rig.add(ManualArrayNode(), CameraNode())
        rig.model.base.node(array_id).params.set("values", "1,2,3")
        rig.model.base.expose_port(camera_id, "pos")  # catalog-eligible
        rig.editing.request_connect(array_id, camera_id, "pos")

        rig.editing.request_disconnect(camera_id, "pos", src=array_id)
        assert len(rig.current_model.base.data_edges()) == 0

        rig.history.undo()
        assert len(rig.current_model.base.data_edges()) == 1

        rig.history.redo()
        assert len(rig.current_model.base.data_edges()) == 0

    def test_connect_undo_leaves_stored_value_and_clears_wired(self) -> None:
        """SCHEMA § parameter ports: undoing a connect onto
        an auto drive port is a structural edge undo like any other --
        it never touches ``_value``, and disconnecting (its mechanism)
        clears any wired value the drive port had picked up.

        A connect/disconnect diff is structural (the edge list
        changed), so undo replaces the whole graph -- re-fetch the
        node from ``rig.current_model`` afterward, exactly like
        ``Rig.current_model``'s own docstring warns."""
        rig = Rig()
        number_id, camera_id = rig.add(NumberNode(), CameraNode())
        camera = rig.model.base.node(camera_id)
        camera.params["p_angle"].set(3.0)  # the stored value before connecting
        rig.model.base.expose_port(camera_id, "p_angle")  # catalog-eligible

        rig.editing.request_connect(number_id, camera_id, "p_angle")
        assert not camera.params["p_angle"].enabled
        camera.params["p_angle"].set_wired(9.0)  # simulate a completed pass

        rig.history.undo()

        restored = rig.current_model.base.node(camera_id)
        assert restored.params["p_angle"].enabled
        assert not restored.params["p_angle"].is_wired
        assert restored.params["p_angle"].value == 3.0  # the stored _value survives


class TestStaleComponentEdgeHistory:
    """``GraphEditingController.on_pass_completed`` prunes a stale
    component edge without recording a history entry of its own -- the
    edit that made the component disappear is the one entry, and
    undoing it restores the edge together with the value."""

    def test_pruned_edge_leaves_no_history_entry_undo_restores_both(
        self, synthetic_mas_dir: Path
    ) -> None:
        rig = Rig()
        reader, read = MASFileNode(), ReadNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(synthetic_mas_dir))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        reader_id, read_id = rig.add(reader, read)
        rig.editing.connect_with_component(reader_id, read_id, "reader", "bt")
        rig.model.select(reader_id)
        before = len(rig.history._undo)

        rig.editing.current_params.set_value("quantities", [{"name": "br"}])
        assert len(rig.history._undo) == before + 1

        summary = PayloadSummary(
            kind="fileset",
            caption="files · 3 steps · 1 quantities",
            components=(
                ComponentSummary(
                    name="br", role="file", shape=(3,), dtype="path", unit=""
                ),
            ),
        )
        rig.editing.on_pass_completed(
            PassResult(evaluated=[reader_id], summaries={reader_id: summary}),
            (reader_id,),
        )

        assert not any(
            e.dst == read_id for e in rig.current_model.base.consumers(reader_id)
        )
        assert len(rig.history._undo) == before + 1  # still exactly one entry

        rig.history.undo()

        restored_reader = rig.current_model.base.node(reader_id)
        assert [
            q["name"] for q in restored_reader.params["quantities"].value
        ] == ["br", "bt"]
        assert any(
            e.dst == read_id and e.component == "bt"
            for e in rig.current_model.base.consumers(reader_id)
        )


class TestPortSideHistory:
    """Port-side edits through the editing controller undo in place."""

    def test_per_port_side_undo_redo(self) -> None:
        from _pva.base.nodes.functions.conditionals import ApplyNode

        rig = Rig()
        (node_id,) = rig.add(ApplyNode())
        before = len(rig.history._undo)

        assert rig.editing.set_port_side(node_id, "operand", "top") is True
        assert len(rig.history._undo) == before + 1
        node = lambda: rig.current_model.base.node(node_id)  # noqa: E731
        assert node().effective_input_side("operand") == "top"

        rig.history.undo()
        assert node().effective_input_side("operand") == "left"
        assert node().port_sides == {}

        rig.history.redo()
        assert node().effective_input_side("operand") == "top"

    def test_bulk_change_is_one_undoable_entry_and_clears_overrides(self) -> None:
        from _pva.base.nodes.functions.conditionals import ApplyNode

        rig = Rig()
        (node_id,) = rig.add(ApplyNode())
        rig.editing.set_port_side(node_id, "operand", "top")
        before = len(rig.history._undo)

        assert rig.editing.set_node_port_sides([node_id], "bottom", None) is True
        assert len(rig.history._undo) == before + 1
        node = lambda: rig.current_model.base.node(node_id)  # noqa: E731
        assert node().input_side == "bottom"
        assert node().port_sides == {}

        rig.history.undo()
        assert node().input_side == "left"
        assert node().port_sides == {"operand": "top"}

    def test_rejected_edit_leaves_no_history_entry(self) -> None:
        from _pva.base.nodes.functions.conditionals import ApplyNode

        rig = Rig()
        (node_id,) = rig.add(ApplyNode())
        before = len(rig.history._undo)
        assert rig.editing.set_port_side(node_id, "nope", "top") is False
        assert rig.editing.set_port_side(node_id, "operand", "diagonal") is False
        assert len(rig.history._undo) == before


class TestPortExposureHistory:
    """``GraphEditingController.set_port_exposed`` / ``toggle_port_
    exposed`` undo/redo (SCHEMA § parameter ports)."""

    def test_add_port_one_entry_undo_removes_redo_readds(self) -> None:
        rig = Rig()
        (camera_id,) = rig.add(CameraNode())
        before = len(rig.history._undo)

        assert rig.editing.set_port_exposed(camera_id, "pos", True) is True
        assert len(rig.history._undo) == before + 1
        assert "pos" in rig.current_model.base.node(camera_id).exposed_ports

        rig.history.undo()
        assert "pos" not in rig.current_model.base.node(camera_id).exposed_ports

        rig.history.redo()
        assert "pos" in rig.current_model.base.node(camera_id).exposed_ports

    def test_remove_port_with_edge_is_one_entry_undo_restores_both(self) -> None:
        rig = Rig()
        array_id, camera_id = rig.add(ManualArrayNode(), CameraNode())
        rig.model.base.node(array_id).params.set("values", "1,2,3")
        rig.editing.set_port_exposed(camera_id, "pos", True)
        rig.editing.request_connect(array_id, camera_id, "pos")
        before = len(rig.history._undo)

        assert rig.editing.set_port_exposed(camera_id, "pos", False) is True
        assert len(rig.history._undo) == before + 1  # one entry, not two
        camera = rig.current_model.base.node(camera_id)
        assert "pos" not in camera.inputs
        assert len(rig.current_model.base.data_edges()) == 0

        rig.history.undo()
        camera = rig.current_model.base.node(camera_id)
        assert "pos" in camera.exposed_ports
        assert len(rig.current_model.base.data_edges()) == 1

    def test_unknown_node_or_port_returns_false_no_stray_entry(self) -> None:
        rig = Rig()
        (camera_id,) = rig.add(CameraNode())
        before = len(rig.history._undo)
        assert rig.editing.set_port_exposed(999_999, "pos", True) is False
        assert rig.editing.set_port_exposed(camera_id, "nope", True) is False
        assert len(rig.history._undo) == before

    def test_toggle_flips(self) -> None:
        rig = Rig()
        (camera_id,) = rig.add(CameraNode())
        assert rig.editing.toggle_port_exposed(camera_id, "pos") is True
        assert "pos" in rig.current_model.base.node(camera_id).exposed_ports
        assert rig.editing.toggle_port_exposed(camera_id, "pos") is True
        assert "pos" not in rig.current_model.base.node(camera_id).exposed_ports


class TestDeleteCascade:
    def test_delete_restores_group_note_and_macro(self) -> None:
        rig = Rig()
        number_id, camera_id = rig.add(NumberNode(), CameraNode())
        rig.model.add_group("G", [number_id, camera_id])
        note_id = rig.model.add_note("N", "body", host=("node", number_id))
        macro_id = rig.model.add_macro(
            number_id, "value", "increment", "Shift+Up", amount=0.1
        )

        removed = rig.editing.confirm_delete(number_id)
        assert removed is not None and number_id in removed
        assert not rig.current_model.base.has_note(note_id)

        rig.history.undo()
        graph = rig.current_model.base
        assert number_id in graph
        assert graph.has_note(note_id)
        assert any(macro.id == macro_id for macro in graph.macros())
        assert graph.group_of(number_id) is not None


class TestParamEdit:
    def test_param_set_undo_restores_value_and_dirties(self) -> None:
        rig = Rig()
        (number_id,) = rig.add(NumberNode())
        node = rig.model.base.node(number_id)
        rig.model.select(number_id)
        model = rig.editing.current_params
        assert model is not None

        model.set_value("value", 5.0)
        assert node.params["value"].value == 5.0
        node.mark_clean()

        rig.history.undo()
        # param-only diff -> restored in place: no graph replacement.
        assert rig.session.graph_model is rig.model
        assert node.params["value"].value == 0.0
        assert node.dirty is True

    def test_coalesced_spin_storm_is_one_entry(self) -> None:
        rig = Rig()
        (number_id,) = rig.add(NumberNode())
        node = rig.model.base.node(number_id)
        rig.model.select(number_id)
        model = rig.editing.current_params

        model.set_value("value", 1.0)
        model.set_value("value", 2.0)
        model.set_value("value", 3.0)

        rig.history.undo()
        assert node.params["value"].value == 0.0
        assert not rig.history.can_undo  # exactly one entry existed

    def test_editing_a_different_node_starts_a_new_entry(self) -> None:
        rig = Rig()
        a_id, b_id = rig.add(NumberNode(), NumberNode())
        a_node = rig.model.base.node(a_id)
        b_node = rig.model.base.node(b_id)

        rig.model.select(a_id)
        rig.editing.current_params.set_value("value", 1.0)
        rig.model.select(b_id)
        rig.editing.current_params.set_value("value", 2.0)

        assert rig.history.can_undo
        rig.history.undo()  # undoes b's edit (a different key than a's)
        assert b_node.params["value"].value == 0.0
        assert a_node.params["value"].value == 1.0

        rig.history.undo()  # undoes a's edit -- a separate entry
        assert a_node.params["value"].value == 0.0
        assert not rig.history.can_undo

    def test_rejected_pane_edit_leaves_no_stray_entry(self) -> None:
        """``ParameterSetModel.on_edit_failed``
        (wired to ``history.discard_last``) fires when a pane edit is
        rejected -- a validation failure must not leave a spurious
        "Undo Set value" entry restoring an already-current value."""
        rig = Rig()
        (number_id,) = rig.add(NumberNode())
        rig.model.select(number_id)
        model = rig.editing.current_params
        assert not rig.history.can_undo

        with pytest.raises(ValidationError):
            model.set_unit("value", "not-a-real-unit")
        assert not rig.history.can_undo  # nothing was actually recorded

    def test_undo_of_frame_change_restores_rtp_in_place(self) -> None:
        from _pva.base.nodes.shapes import SphereNode

        rig = Rig()
        (sphere_id,) = rig.add(SphereNode())
        graph_before = rig.current_model.base
        node = graph_before.node(sphere_id)
        rig.model.select(sphere_id)
        model = rig.editing.current_params

        model.set_frame("center", "xyz")
        assert node.params["center"].frame == "xyz"
        assert rig.history.can_undo

        rig.history.undo()

        assert rig.current_model.base is graph_before
        assert graph_before.node(sphere_id).params["center"].frame == "rtp"

    def test_retry_after_a_rejected_edit_of_the_same_param_still_records(self) -> None:
        """``discard_last`` must also clear the open
        coalesce's "already captured" flag -- otherwise a rejected edit
        (e.g. a pane CHOICE/unit combo, which carries no ``editEnded``
        to close the coalesce) leaves the key open with nothing on the
        stack, and the *next*, successful edit of the same parameter is
        silently swallowed as "already recorded" (reproduced with
        Plotter ``background``: a rejected ``set_unit`` -- COLOR carries
        no unit -- then a valid ``set_value``)."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.model.base.node(plotter_id)
        rig.model.select(plotter_id)
        model = rig.editing.current_params

        with pytest.raises(ValidationError):
            model.set_unit("background", "km")  # rejected: COLOR has no unit
        assert not rig.history.can_undo

        model.set_value("background", "black")  # same param, this one is valid
        assert node.params["background"].value == "#000000"  # COLOR normalizes
        assert rig.history.can_undo  # must actually have been recorded

        rig.history.undo()
        assert node.params["background"].is_blank

    def test_undo_restores_a_blank_default_param_to_blank(self) -> None:
        """``PlotterNode.background`` (COLOR, default
        ``""``) is blank at construction, so it is *absent* from
        ``ParameterSet.freeze()`` -- the pre-edit snapshot's ``params``
        dict carries no ``"background"`` key at all.  Undo must still
        blank it back (not leave the edited value untouched)."""
        rig = Rig()
        (plotter_id,) = rig.add(XYZPlotterNode())
        node = rig.model.base.node(plotter_id)
        assert node.params["background"].value == ""  # blank, default blank
        rig.model.select(plotter_id)
        model = rig.editing.current_params

        model.set_value("background", "black")
        assert node.params["background"].value == "#000000"

        rig.history.undo()
        assert rig.session.graph_model is rig.model  # still in place
        assert node.params["background"].is_blank

    def test_undo_of_a_passthrough_blank_falls_back_to_structural(self) -> None:
        """A passthrough entry absent from the target (never touched,
        or blank-and-default-blank) must never be blanked via
        ``restore_params`` -- that would wrongly mark it user-changed.
        ``_restore_inplace`` detects this and the caller falls back to
        a structural (whole-graph) restore instead, which is always
        correct (if less cheap)."""
        node = NumberNode()
        node.params.add_passthrough(Parameter("extra", ParamKind.FLOAT))
        rig = Rig()
        (node_id,) = rig.add(node)
        rig.model.select(node_id)
        model = rig.editing.current_params

        # "extra" starts blank+unchanged (omitted from freeze); set it,
        # then undo -- diff_kind sees an added passthrough key on the
        # live side missing from the target, which _restore_inplace
        # must refuse to blank away; the caller falls back structural.
        model.set_value("extra", 3.0)
        old_model = rig.session.graph_model
        rig.history.undo()
        # Structural: the graph_model was replaced (a fresh graph,
        # freshly reconstructed from the pre-edit document) rather than
        # blanking "extra" in place -- which would have wrongly marked
        # it user-changed on the still-live node.
        assert rig.session.graph_model is not old_model
        assert node_id in rig.current_model.base


class TestDrag:
    def test_drag_is_one_entry_and_restores_the_pre_drag_position(self) -> None:
        """``begin_drag`` captures immediately, before
        any position write, so undo restores exactly where the drag
        started -- not wherever the first reported move happened to
        land."""
        rig = Rig()
        (node_id,) = rig.add(NumberNode())
        node_model = rig.model.node_model(node_id)
        node_model.set_position(0.0, 0.0)

        rig.editing.begin_drag([node_id])
        node_model.set_position(1.0, 1.0)
        rig.editing.record_drag_move()
        node_model.set_position(2.0, 2.0)
        rig.editing.record_drag_move()  # same open coalesce: no-op
        node_model.set_position(3.0, 3.0)
        rig.editing.end_drag()

        assert rig.history.can_undo
        rig.history.undo()
        assert not rig.history.can_undo  # the whole drag was one entry
        assert rig.session.graph_model is rig.model  # in-place: no replacement
        assert node_model.position == (0.0, 0.0)  # the true pre-drag position

    def test_a_press_with_no_move_records_nothing(self) -> None:
        """A plain click (begin_drag/end_drag, no ``record_drag_move``
        in between) discards the snapshot it eagerly captured."""
        rig = Rig()
        (node_id,) = rig.add(NumberNode())
        rig.model.node_model(node_id).set_position(5.0, 5.0)

        rig.editing.begin_drag([node_id])
        rig.editing.end_drag()

        assert not rig.history.can_undo

    def test_group_band_drag_is_one_entry_and_restores_every_member(self) -> None:
        """A collapsed-card / group-band drag shifts every member in
        sequence (``_drag_group``'s own per-member writes) -- capturing
        at ``begin_drag`` (before the first member is touched) means
        undo restores *every* member's own start position, including
        the first one written."""
        rig = Rig()
        a_id, b_id, c_id = rig.add(NumberNode(), NumberNode(), NumberNode())
        models = {nid: rig.model.node_model(nid) for nid in (a_id, b_id, c_id)}
        for i, model in enumerate(models.values()):
            model.set_position(float(i * 10), float(i * 10))
        starts = {nid: model.position for nid, model in models.items()}

        rig.editing.begin_drag([a_id, b_id, c_id])
        for model in models.values():
            x, y = model.position
            model.set_position(x + 5.0, y + 5.0)
        rig.editing.record_drag_move()
        rig.editing.end_drag()

        assert rig.history.can_undo
        rig.history.undo()
        assert not rig.history.can_undo
        for node_id, model in models.items():
            assert model.position == starts[node_id]


class TestSelectionBatches:
    """A selection-level gesture
    (delete, group deep copy) is ONE history entry, not one per node."""

    def test_delete_selection_one_undo_restores_all_three(self) -> None:
        rig = Rig()
        a_id, b_id, c_id = rig.add(NumberNode(), NumberNode(), NumberNode())
        rig.model.select_many([a_id, b_id, c_id])

        removed = rig.editing.delete_selection()
        assert sorted(removed) == sorted([a_id, b_id, c_id])
        graph = rig.current_model.base
        assert a_id not in graph and b_id not in graph and c_id not in graph

        assert rig.history.can_undo
        assert rig.history.undo_label == "Delete 3 Nodes"
        rig.history.undo()
        graph = rig.current_model.base
        assert a_id in graph and b_id in graph and c_id in graph
        assert not rig.history.can_undo  # exactly one entry existed

    def test_delete_selection_of_one_labels_singular(self) -> None:
        rig = Rig()
        (a_id,) = rig.add(NumberNode())
        rig.model.select(a_id)
        rig.editing.delete_selection()
        assert rig.history.undo_label == "Delete 1 Node"

    def test_deep_copy_selection_one_undo_restores_all_snapshots(self) -> None:
        rig = Rig()
        payload_a = Array([1.0, 2.0])
        payload_b = Array([3.0, 4.0])
        a_id, b_id = rig.add(SnapshotNode(payload_a), SnapshotNode(payload_b))
        rig.model.select_many([a_id, b_id])

        new_ids = rig.editing.duplicate_deep_selection()
        assert new_ids is not None and len(new_ids) == 2
        assert rig.history.can_undo
        assert rig.history.undo_label == "Deep Copy 2 Nodes"

        rig.history.undo()
        graph = rig.current_model.base
        for new_id in new_ids:
            assert new_id not in graph
        assert not rig.history.can_undo  # exactly one entry existed

    def test_shallow_copy_selection_is_already_a_single_entry(self) -> None:
        """``duplicate_shallow_selection`` already runs its whole clone
        under one guard/record; confirmed here so a future regression
        is caught."""
        rig = Rig()
        a_id, b_id = rig.add(NumberNode(), NumberNode())
        rig.model.select_many([a_id, b_id])

        new_ids = rig.editing.duplicate_shallow_selection()
        assert new_ids is not None and len(new_ids) == 2
        assert rig.history.can_undo

        rig.history.undo()
        graph = rig.current_model.base
        for new_id in new_ids:
            assert new_id not in graph
        assert not rig.history.can_undo  # exactly one entry existed


class TestStructuralRestore:
    def test_undo_replaces_model_rebinds_dependents_and_reselects(self) -> None:
        rig = Rig()
        (a_id,) = rig.add(NumberNode())
        rig.model.select(a_id)
        old_model = rig.session.graph_model

        new_id = rig.editing.add_node("Number")
        assert rig.session.graph_model is old_model  # forward edits never swap

        rig.history.undo()
        fresh = rig.session.graph_model
        assert fresh is not old_model
        assert new_id not in fresh.base
        assert a_id in fresh.base
        assert fresh.selection == (a_id,)
        assert rig.editing.graph_model is fresh
        assert rig.history.graph_model is fresh


class TestSetMainPlotterUndoRedo:
    """The top-level ``plotter:``
    key change is structural (``diff_kind`` already compares
    ``old_doc.get("plotter")`` vs. ``new_doc.get("plotter")``) -- one
    undo restores the previous main id via a full graph rebuild, redo
    re-applies the swap."""

    def test_set_main_then_undo_then_redo(self) -> None:
        rig = Rig()
        (main_id,) = rig.add(XYZPlotterNode())
        rig.graph.main_plotter_id = main_id
        (extra_id,) = rig.add(RTPPlotterNode())

        assert rig.editing.set_main_plotter(extra_id) is True
        assert rig.current_model.base.main_plotter_id == extra_id

        rig.history.undo()
        assert rig.current_model.base.main_plotter_id == main_id

        rig.history.redo()
        assert rig.current_model.base.main_plotter_id == extra_id


class TestStateSurvivesStructuralUndo:
    def test_snapshot_accumulator_and_holder_state_survive_by_reference(self) -> None:
        rig = Rig()
        payload = Array([1.0, 2.0, 3.0])
        snap = SnapshotNode(payload, title="snap")
        acc = AccumulatorNode()
        acc.evaluate({"x": point_stack(1.0)})
        acc.evaluate({"x": point_stack(2.0)})
        entries = acc.entries
        holder = PickPointHolder()
        holder_payload = point_stack(3.0)
        holder.store_cache(holder_payload)
        holder.mark_clean()
        snap_id, acc_id, holder_id, extra_id = rig.add(snap, acc, holder, NumberNode())

        rig.editing.confirm_delete(extra_id)  # any structural mutation to record
        rig.history.undo()

        graph = rig.current_model.base
        restored_snap = graph.node(snap_id)
        restored_acc = graph.node(acc_id)
        restored_holder = graph.node(holder_id)
        assert restored_snap.payload is payload
        assert restored_acc.entries == entries
        assert restored_holder.cached_payload is holder_payload


class TestButtonActionStateRestoreInPlace:
    """A BUTTON action
    that only changes a node's ``_state`` (no id/edge/param change)
    diffs as ``"inplace"`` -- ``_restore_inplace`` must actually apply
    the state, not silently leave it stale (measured bug: two pushes,
    undo, entries unchanged)."""

    def test_push_undo_restores_entries_in_place_then_redo_reapplies(self) -> None:
        rig = Rig()
        (acc_id,) = rig.add(AccumulatorNode())
        node = rig.model.base.node(acc_id)
        node.evaluate({"x": point_stack(1.0)})  # auto_push default True
        node.params.set("auto_push", False)
        node.evaluate({"x": point_stack(2.0)})  # cached only, not appended
        assert len(node.entries) == 1
        old_model = rig.session.graph_model

        assert rig.editing.request_action(acc_id, "push") is True
        assert len(node.entries) == 2

        rig.history.undo()
        assert rig.session.graph_model is old_model  # in place: no swap
        assert len(node.entries) == 1
        assert float(node.entries[0].r.value[0]) == 1.0

        rig.history.redo()
        assert len(node.entries) == 2
        assert float(node.entries[-1].r.value[0]) == 2.0  # the pushed _last_input

    def test_pop_undo_restores_the_dropped_entry(self) -> None:
        rig = Rig()
        (acc_id,) = rig.add(AccumulatorNode())
        node = rig.model.base.node(acc_id)
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        assert len(node.entries) == 2

        assert rig.editing.request_action(acc_id, "pop") is True
        assert len(node.entries) == 1

        rig.history.undo()
        assert len(node.entries) == 2
        assert float(node.entries[-1].r.value[0]) == 2.0

    def test_clear_undo_restores_entries_then_redo_reclears(self) -> None:
        rig = Rig()
        (acc_id,) = rig.add(AccumulatorNode())
        node = rig.model.base.node(acc_id)
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        assert len(node.entries) == 2
        old_model = rig.session.graph_model

        assert rig.editing.request_action(acc_id, "clear") is True
        assert node.entries == ()

        rig.history.undo()
        assert rig.session.graph_model is old_model
        assert len(node.entries) == 2

        rig.history.redo()
        assert node.entries == ()

    def test_holder_last_payload_change_undo_restores_in_place(self) -> None:
        """A holder's cached firing has no BUTTON of its own (it is
        written by a live pick, not a Parameters-pane action), so this
        exercises ``_restore_inplace``'s state-restore path directly
        against a manually recorded snapshot -- the same underlying
        machinery a wired-up pick-history hook would drive."""
        rig = Rig()
        holder = PickPointHolder()
        first = point_stack(1.0)
        holder.store_cache(first)
        holder.mark_clean()
        (holder_id,) = rig.add(holder)
        node = rig.model.base.node(holder_id)
        old_model = rig.session.graph_model

        rig.history.record("Pick")
        second = point_stack(2.0)
        node.store_cache(second)
        node.mark_clean()
        assert node.cached_payload is second

        rig.history.undo()
        assert rig.session.graph_model is old_model
        assert node.cached_payload is first

        rig.history.redo()
        assert node.cached_payload is second


class TestStateRestoreClassifier:
    """Direct coverage of :func:`history._can_restore_state` and its
    ``_NeedsStructuralRestore`` fallback for a node type with no
    in-place state-restore path (``SnapshotNode`` -- its payload is
    fixed at construction, so this branch is not reachable through any
    real mutation of a live node; the id would already differ,
    forcing a structural restore for that reason alone)."""

    def test_accumulator_and_holder_support_in_place_state_restore(self) -> None:
        assert history_mod._can_restore_state(AccumulatorNode())  # noqa: SLF001
        assert history_mod._can_restore_state(PickPointHolder())  # noqa: SLF001

    def test_snapshot_has_no_in_place_state_restore(self) -> None:
        assert not history_mod._can_restore_state(  # noqa: SLF001
            SnapshotNode(Array([1.0]))
        )

    def test_snapshot_state_mismatch_forces_a_structural_fallback(self) -> None:
        rig = Rig()
        (snap_id,) = rig.add(SnapshotNode(Array([1.0]), title="snap"))
        node_model = rig.model.node_model(snap_id)
        before_position = node_model.position
        doc = session_document(rig.graph, None)
        target = history_mod.Snapshot(doc, {snap_id: Array([2.0])}, (), "Fake")
        with pytest.raises(history_mod._NeedsStructuralRestore):
            history_mod._restore_inplace(rig.model, target)
        # The raise comes from the dry-run pass, before anything is
        # touched -- confirm nothing leaked through: same model object
        # (no swap), and the node's own cosmetic field untouched.
        assert rig.model is rig.session.graph_model
        assert node_model.position == before_position


class TestDepthLimit:
    def test_oldest_entry_dropped_beyond_the_limit(self) -> None:
        rig = Rig(undo_depth=2)
        rig.editing.add_node("Number")
        rig.editing.add_node("Number")
        rig.editing.add_node("Number")

        rig.history.undo()
        assert rig.history.can_undo
        rig.history.undo()
        assert not rig.history.can_undo  # only 2 entries kept

    def test_lowering_the_depth_trims_on_the_next_record(self) -> None:
        """The limit is read live on every
        ``record`` -- lowering it mid-session (no restart) trims the
        stack starting with the very next recorded entry, not only
        entries pushed after the change."""
        rig = Rig(undo_depth=100)
        rig.editing.add_node("Number")
        rig.editing.add_node("Number")
        rig.editing.add_node("Number")
        assert len(rig.history._undo) == 3  # noqa: SLF001 -- white-box

        rig.undo_depth = 1
        rig.editing.add_node("Number")  # the next record re-reads depth
        assert len(rig.history._undo) == 1  # noqa: SLF001

    def test_default_depth_reads_get_settings_live(self, monkeypatch) -> None:
        """The production default (no injected ``depth=``) reads
        ``get_settings().get("editing.undo_depth")`` -- live, via the
        module-local ``get_settings`` reference (monkeypatched here,
        never the real process-wide singleton)."""
        settings = Settings()
        settings.set("editing.undo_depth", 2)
        monkeypatch.setattr(history_mod, "get_settings", lambda: settings)

        graph = Graph()
        model = GraphModel(graph)
        model.subscribe()
        editing = GraphEditingController(model)
        editing.attach()
        session = SessionController(model, dependents=(editing,))
        history = HistoryController(model, session)  # default: live Settings
        editing.history = history
        session.dependents = (*session.dependents, history)

        editing.add_node("Number")
        editing.add_node("Number")
        editing.add_node("Number")
        assert len(history._undo) == 2  # noqa: SLF001 -- trimmed to the live setting

        settings.set("editing.undo_depth", 1)
        editing.add_node("Number")
        assert len(history._undo) == 1  # noqa: SLF001 -- re-read, trimmed again


class TestRedoClearing:
    def test_redo_cleared_on_a_new_edit(self) -> None:
        rig = Rig()
        rig.editing.add_node("Number")
        rig.history.undo()
        assert rig.history.can_redo

        rig.editing.add_node("Number")
        assert not rig.history.can_redo


class TestClearOnSessionReplace:
    def test_clears_on_new_session(self) -> None:
        rig = Rig()
        rig.editing.add_node("Number")
        assert rig.history.can_undo
        rig.session.new_session()
        assert not rig.history.can_undo
        assert not rig.history.can_redo

    def test_clears_on_load(self, tmp_path: Path) -> None:
        rig = Rig()
        rig.editing.add_node("Number")
        written = rig.session.save(tmp_path / "scene")
        assert written is not None
        rig.editing.add_node("Number")
        assert rig.history.can_undo

        rig.session.load(written)
        assert not rig.history.can_undo
        assert not rig.history.can_redo

    def test_replace_graph_for_history_does_not_clear(self) -> None:
        """The one caller of ``replace_graph_for_history`` is history's
        own structural undo/redo -- it must never wipe the very stacks
        it is in the middle of using."""
        rig = Rig()
        (a_id,) = rig.add(NumberNode())
        rig.editing.add_node("Number")
        rig.history.undo()
        assert rig.history.can_redo  # not cleared by the structural swap


class TestEdgeRoutes:
    """Cut Connections and angled-route edits through history."""

    @staticmethod
    def _wired(count: int = 1):
        rig = Rig()
        (array_id,) = rig.add(ManualArrayNode())
        rig.model.base.node(array_id).params.set("values", "1,2,3")
        cameras = rig.add(*(CameraNode() for _ in range(count)))
        for camera_id in cameras:
            rig.model.base.expose_port(camera_id, "pos")
            rig.editing.request_connect(array_id, camera_id, "pos")
        rig.history.clear()
        return rig, array_id, cameras

    def test_route_undo_is_inplace_and_restores_previous_route(self) -> None:
        rig, array_id, (camera_id,) = self._wired()
        (edge,) = rig.model.base.data_edges()
        rig.editing.set_edge_route(edge, [(10.0, 20.0)])
        assert rig.model.edge_route(edge) == ((10.0, 20.0),)
        rig.history.end_coalesce()
        rig.editing.set_edge_route(edge, [(30.0, 40.0), (50.0, 60.0)])
        rig.history.end_coalesce()

        seen = []
        rig.model.edgeRouteChanged.connect(seen.append)
        rig.history.undo()
        assert rig.session.graph_model is rig.model  # no structural rebuild
        assert rig.model.edge_route(edge) == ((10.0, 20.0),)
        assert seen == [edge]
        rig.history.undo()
        assert rig.model.edge_route(edge) is None
        rig.history.redo()
        assert rig.model.edge_route(edge) == ((10.0, 20.0),)

    def test_reset_route_clears_and_undoes(self) -> None:
        rig, array_id, (camera_id,) = self._wired()
        (edge,) = rig.model.base.data_edges()
        rig.editing.set_edge_route(edge, [(1.0, 2.0)])
        rig.history.end_coalesce()
        rig.editing.reset_edge_route(edge)
        assert rig.model.edge_route(edge) is None
        rig.history.undo()
        assert rig.model.edge_route(edge) == ((1.0, 2.0),)

    def test_cut_three_edges_is_one_undo_entry(self) -> None:
        rig, array_id, cameras = self._wired(3)
        keys = [
            (e.src, e.dst, e.port, e.component, e.src_port)
            for e in rig.model.base.data_edges()
        ]
        assert len(keys) == 3
        assert rig.editing.cut_edges(keys) == 3
        assert rig.current_model.base.data_edges() == ()
        rig.history.undo()
        assert len(rig.current_model.base.data_edges()) == 3
        assert not rig.history.can_undo
        rig.history.redo()
        assert rig.current_model.base.data_edges() == ()

    def test_cut_nothing_leaves_no_entry(self) -> None:
        rig, array_id, cameras = self._wired()
        assert rig.editing.cut_edges([(99, 98, "x", None, None)]) == 0
        assert rig.editing.cut_edges([]) == 0
        assert not rig.history.can_undo

    def test_route_drag_coalesces_into_one_entry(self) -> None:
        rig, array_id, (camera_id,) = self._wired()
        (edge,) = rig.model.base.data_edges()
        rig.editing.begin_route_drag(edge)
        rig.model.set_edge_route(edge, [(1.0, 1.0)])
        rig.editing.record_route_drag_move()
        rig.model.set_edge_route(edge, [(2.0, 2.0)])
        rig.model.set_edge_route(edge, [(3.0, 3.0)])
        rig.editing.end_route_drag()
        rig.history.undo()
        assert rig.model.edge_route(edge) is None
        assert not rig.history.can_undo

    def test_unchanged_route_drag_leaves_no_entry(self) -> None:
        rig, array_id, (camera_id,) = self._wired()
        (edge,) = rig.model.base.data_edges()
        rig.editing.begin_route_drag(edge)
        rig.editing.end_route_drag()
        assert not rig.history.can_undo

    def test_route_drag_back_to_start_leaves_no_entry(self) -> None:
        rig, array_id, (camera_id,) = self._wired()
        (edge,) = rig.model.base.data_edges()
        rig.editing.begin_route_drag(edge)
        rig.model.set_edge_route(edge, [(1.0, 1.0)])
        rig.editing.record_route_drag_move()
        rig.model.set_edge_route(edge, None)
        rig.editing.end_route_drag()
        assert not rig.history.can_undo

    def test_optimize_layout_clears_every_route(self) -> None:
        rig, array_id, cameras = self._wired(2)
        for edge in rig.model.base.data_edges():
            rig.model.set_edge_route(edge, [(5.0, 5.0)])
        rig.editing.optimize_layout(
            None,
            sizes=lambda _i: (100.0, 50.0),
            group_sizes=lambda _i: (100.0, 50.0),
            origin_provider=lambda _g: (0.0, 0.0),
        )
        assert all(
            rig.model.edge_route(e) is None for e in rig.model.base.data_edges()
        )
