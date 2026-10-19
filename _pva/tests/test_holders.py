"""Tests for base/nodes/holders.py and base/arming.py (SCHEMA §
Plotter): the Pick Point/Pick Mesh/Track Camera event holders and the
pure arming/exclusivity helpers they're read through.  Headless base
tests -- no Qt, no controllers.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from _pva.base import Graph, NODE_REGISTRY
from _pva.base.arming import (
    ChordArming,
    conflicting_holders,
    event_targets,
    holder_plotters,
    plotter_camera,
    plotter_chords,
)
from _pva.base.errors import EvaluationError, ValidationError
from _pva.base.nodes.abc import Kind, NodeState
from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base.nodes.holders import (
    CHORD_CHOICES,
    HOLDER_TYPES,
    MESH_PICKER_CHOICES,
    PICKER_CHOICES,
    EventHolderNode,
    PickMeshHolder,
    PickPointHolder,
    TrackCameraHolder,
)
from _pva.base.nodes.plotter import PlotterNode, XYZPlotterNode
from _pva.base.session import load_session, save_session
from _pva.tests.helpers import point_stack


class TestRegistration:
    def test_registered_under_the_plotter_family_addable(self):
        for name, cls in (
            ("Pick Point", PickPointHolder),
            ("Pick Mesh", PickMeshHolder),
            ("Track Camera", TrackCameraHolder),
        ):
            spec = NODE_REGISTRY.get(name)
            assert spec.cls is cls
            assert spec.family == "plotter"
            # Addable from Nodes > Plotter > Events (no longer
            # hidden like Snapshot).
            assert spec.menu_path == ("Plotter", "Events")

    def test_holder_types_in_menu_order(self):
        assert HOLDER_TYPES == ("Pick Point", "Pick Mesh", "Track Camera")

    def test_holder_menu_paths(self):
        for cls in (PickPointHolder, PickMeshHolder, TrackCameraHolder):
            spec = NODE_REGISTRY.get(cls.type_name)
            assert spec.menu_path == ("Plotter", "Events")

    def test_template_state_discard(self):
        # A holder's captured last firing never blocks Save Group: the
        # template records a fresh holder (SCHEMA § Saved groups).
        for cls in (PickPointHolder, PickMeshHolder, TrackCameraHolder):
            assert cls.template_state == "discard"

    def test_event_name_and_pick_kind(self):
        assert PickPointHolder.event_name == "pick_point"
        assert PickPointHolder.pick_kind == "point"
        assert PickMeshHolder.event_name == "pick_mesh"
        assert PickMeshHolder.pick_kind == "mesh"
        assert TrackCameraHolder.event_name == "camera"
        assert TrackCameraHolder.pick_kind is None


class TestShape:
    def test_event_port_kind(self):
        node = PickPointHolder()
        # "event" is the only *explicit* (non-drive) port -- independent
        # of whether tolerance/point_size stay opted out of their own
        # auto drive ports (SCHEMA § parameter ports).
        assert {n for n, p in node.inputs.items() if p.drives is None} == {"event"}
        port = node.inputs["event"]
        assert port.accepted == (Kind("dataset", "stack"),)
        assert port.doc  # the registry-wide non-empty-doc test needs this

    def test_output_kind(self):
        assert PickPointHolder().output_kind() == Kind("dataset", "stack")
        assert TrackCameraHolder().output_kind() == Kind("dataset", "stack")

    def test_track_camera_event_port_accepts_a_stack(self):
        assert TrackCameraHolder().inputs["event"].accepted == (
            Kind("dataset", "stack"),
        )

    def test_pick_mesh_event_port_accepts_the_generic_dataset(self):
        port = PickMeshHolder().inputs["event"]
        assert port.accepted == (Kind("dataset"),)
        assert port.doc

    def test_pick_mesh_output_kind_is_the_generic_dataset(self):
        node = PickMeshHolder()
        assert node.output_kind() == Kind("dataset")
        assert node.output_kinds() == (
            Kind("dataset"),
            Kind("dataset", "stack"),
            Kind("dataset", "grid"),
            Kind("dataset", "surface"),
            Kind("dataset", "mesh"),
        )

    def test_pick_point_output_kinds_stay_the_single_stack(self):
        assert PickPointHolder().output_kinds() == (Kind("dataset", "stack"),)

    def test_active_default_and_label(self):
        node = PickMeshHolder()
        assert node.params["active"].value is False
        assert node.params["active"].label == "Active"

    def test_dirties_on_edit_is_false(self):
        assert EventHolderNode.dirties_on_edit is False

    def test_cache_policy_pinned_always(self):
        node = TrackCameraHolder()
        assert node.cache_policy == "always"
        try:
            node.cache_policy = "auto"
        except ValidationError:
            pass
        else:
            raise AssertionError("expected ValidationError")


class TestPickOptionParams:
    """Pick options: the picker type + pertinent
    ``enable_point_picking``/``enable_mesh_picking`` arguments exposed
    as node parameters on the pick holders."""

    def test_pick_point_declares_active_then_pick_options_in_order(self):
        node = PickPointHolder()
        assert [p.name for p in node.params.declared] == [
            "active",
            "chord",
            "target",
            "picker",
            "pick_through",
            "tolerance",
            "show_point",
            "point_size",
            "color",
            "pickable_window",
            "log",
        ]

    def test_pick_point_defaults_labels_and_choices(self):
        node = PickPointHolder()
        params = node.params
        assert params["picker"].value == "point"
        assert params["picker"].choices == list(PICKER_CHOICES)
        assert params["picker"].label == "Picker"
        assert params["pick_through"].value is False
        assert params["pick_through"].label == "Pick through"
        assert params["tolerance"].value == 0.025
        assert params["tolerance"].label == "Tolerance"
        assert params["show_point"].value is True
        assert params["show_point"].label == "Show marker"
        assert params["point_size"].value == 10
        assert params["point_size"].label == "Marker size"
        assert params["color"].value is None
        assert params["color"].label == "Marker color"
        assert params["pickable_window"].value is False
        assert params["pickable_window"].label == "Pick empty space"
        assert params["log"].value is False
        assert params["log"].label == "Log to terminal"

    def test_pick_mesh_declares_active_picker_show_color(self):
        node = PickMeshHolder()
        assert [p.name for p in node.params.declared] == [
            "active",
            "chord",
            "target",
            "picker",
            "pick_through",
            "show",
            "color",
        ]

    def test_pick_mesh_defaults_labels_and_choices(self):
        node = PickMeshHolder()
        params = node.params
        assert params["picker"].value == "cell"
        assert params["picker"].choices == list(MESH_PICKER_CHOICES)
        assert params["picker"].label == "Picker"
        assert params["pick_through"].value is False
        assert params["pick_through"].label == "Pick through"
        assert params["show"].value is False
        assert params["show"].label == "Highlight picked mesh"
        assert params["color"].value is None
        assert params["color"].label == "Highlight color"

    def test_track_camera_still_only_active(self):
        node = TrackCameraHolder()
        assert [p.name for p in node.params.declared] == ["active"]


class TestPickOptionsMethod:
    def test_pick_point_defaults(self):
        node = PickPointHolder()
        assert node.pick_options() == {
            "picker": "point",
            "pick_through": False,
            "tolerance": 0.025,
            "show_point": True,
            "point_size": 10,
            "pickable_window": False,
        }

    def test_pick_point_log_is_never_a_pick_option(self):
        """``log`` is read by the app boundary (the viewport
        controller's pick callback), never forwarded to pyvista."""
        node = PickPointHolder()
        node.params.set("log", True)
        assert "log" not in node.pick_options()

    def test_pick_point_color_included_when_set(self):
        node = PickPointHolder()
        node.params.set("color", "#ff0000")
        assert node.pick_options()["color"] == "#ff0000"

    def test_pick_point_blanked_picker_is_omitted(self):
        node = PickPointHolder()
        node.params.set("picker", None)
        assert "picker" not in node.pick_options()

    def test_pick_mesh_defaults(self):
        node = PickMeshHolder()
        assert node.pick_options() == {
            "picker": "cell",
            "pick_through": False,
            "show": False,
        }

    def test_pick_mesh_color_included_when_set(self):
        node = PickMeshHolder()
        node.params.set("color", "#00ff00")
        assert node.pick_options()["color"] == "#00ff00"

    def test_base_holder_returns_empty(self):
        assert TrackCameraHolder().pick_options() == {}

    def test_pick_through_is_forwarded_as_an_option_on_both_holders(self):
        point = PickPointHolder()
        point.params.set("pick_through", True)
        assert point.pick_options()["pick_through"] is True

        mesh = PickMeshHolder()
        mesh.params.set("pick_through", True)
        assert mesh.pick_options()["pick_through"] is True


class TestPickOptionsVisibility:
    def test_pick_point_hardware_hides_tolerance(self):
        node = PickPointHolder()
        node.params.set("picker", "hardware")
        assert "tolerance" not in node.visible_params()

    def test_pick_point_hardware_hides_pick_through_too(self):
        node = PickPointHolder()
        node.params.set("picker", "hardware")
        assert "pick_through" not in node.visible_params()

    def test_pick_point_show_point_off_hides_size_and_color(self):
        node = PickPointHolder()
        node.params.set("show_point", False)
        visible = node.visible_params()
        assert "point_size" not in visible
        assert "color" not in visible

    def test_pick_point_all_visible_returns_none_or_full_set(self):
        node = PickPointHolder()
        visible = node.visible_params()
        declared = tuple(p.name for p in node.params.declared)
        assert visible is None or visible == declared

    def test_pick_mesh_show_off_hides_color(self):
        node = PickMeshHolder()
        assert "color" not in node.visible_params()

    def test_pick_mesh_hardware_hides_pick_through(self):
        node = PickMeshHolder()
        node.params.set("picker", "hardware")
        assert "pick_through" not in node.visible_params()

    def test_pick_mesh_show_on_returns_none_or_full_set(self):
        node = PickMeshHolder()
        node.params.set("show", True)
        visible = node.visible_params()
        declared = tuple(p.name for p in node.params.declared)
        assert visible is None or visible == declared


class TestEvaluate:
    def test_passthrough(self):
        node = PickPointHolder()
        payload = point_stack(1.0)
        assert node.evaluate({"event": payload}) is payload

    def test_unwired_raises(self):
        node = PickPointHolder()
        try:
            node.evaluate({})
        except EvaluationError as exc:
            assert "not wired to a Plotter event" in str(exc)
        else:
            raise AssertionError("expected EvaluationError")


class TestEventPortCandidates:
    def test_default_candidates_are_the_single_kind(self):
        from _pva.base.nodes.abc import EventPort

        event = EventPort("x", Kind("dataset", "stack"))
        assert event.kinds is None
        assert event.candidates() == (Kind("dataset", "stack"),)

    def test_explicit_kinds_are_the_candidates(self):
        from _pva.base.nodes.abc import EventPort

        kinds = (Kind("dataset"), Kind("dataset", "grid"))
        assert EventPort("x", Kind("dataset"), kinds=kinds).candidates() == kinds


class TestPickMeshWiring:
    """Pick Mesh's polymorphic output (Rule 1 via ``output_kinds``)
    still reaches the stack-only ports older sessions wired it to."""

    def _connects(self, node, port):
        graph = Graph()
        holder = PickMeshHolder()
        graph.add_node(holder)
        graph.add_node(node)
        if port not in node.inputs:
            graph.expose_port(node.id, port)
        graph.connect(holder.id, node.id, port)
        return graph

    def test_connects_to_accumulator_x(self):
        self._connects(AccumulatorNode(), "x")

    def test_connects_to_trace_lps(self):
        from _pva.base.nodes.materializers import TraceForwardNode

        self._connects(TraceForwardNode(), "lps")

    def test_connects_to_plot_in(self):
        from _pva.base.nodes.leaves import PlotNode

        self._connects(PlotNode(), "in")


class TestPickMeshPayloads:
    def _mesh(self):
        from _pva.base.mesh import to_mesh

        return to_mesh(point_stack(1.5, 0.2, 0.3))

    def test_evaluate_passes_a_mesh_dataset_through(self):
        payload = self._mesh()
        assert PickMeshHolder().evaluate({"event": payload}) is payload

    def test_mesh_dataset_payload_round_trips_through_the_session(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.mesh import MeshDataset

        graph = Graph()
        holder = PickMeshHolder()
        graph.add_node(holder)
        holder.store_cache(self._mesh())
        holder.mark_clean()
        target = save_session(graph, tmp_path / "case")
        assert list((tmp_path / "case.data").glob("*.vtk"))
        copy = load_session(target).node(holder.id)
        assert copy.has_cache
        assert isinstance(copy.cached_payload, MeshDataset)
        assert not copy.dirty

    def test_older_stack_payload_round_trips_through_the_session(
        self, tmp_path: Path
    ) -> None:
        graph = Graph()
        holder = PickMeshHolder()
        graph.add_node(holder)
        holder.store_cache(point_stack(4.0))
        holder.mark_clean()
        target = save_session(graph, tmp_path / "case")
        copy = load_session(target).node(holder.id)
        assert copy.has_cache
        assert copy.cached_payload.r.value[0] == 4.0


class TestGraphEvaluation:
    def _wired(self):
        graph = Graph()
        plotter, holder = XYZPlotterNode(), PickPointHolder()
        graph.add_node(plotter)
        graph.add_node(holder)
        graph.connect(plotter.id, holder.id, "event", src_port="pick_point")
        return graph, plotter, holder

    def test_unfired_is_awaiting_no_failure(self):
        graph, _plotter, holder = self._wired()
        result = graph.evaluate([holder.id])
        assert holder.id not in result.root_payloads
        assert holder.id not in result.failed
        assert holder.id in result.awaiting
        assert holder.state != NodeState.ERROR

    def test_fired_downstream_sees_the_payload(self):
        graph, plotter, holder = self._wired()
        payload = point_stack(2.0)
        plotter.emit_event("pick_point", payload)
        result = graph.evaluate([holder.id])
        assert result.root_payloads[holder.id] is payload
        assert not holder.dirty

    def test_pinned_cache_after_firing(self):
        graph, plotter, holder = self._wired()
        plotter.emit_event("pick_point", point_stack(1.0))
        graph.evaluate([holder.id])
        assert holder.has_cache


class TestActiveEditDirtying:
    """``dirties_on_edit = False`` yet ``on_dirtied`` still fires on an
    ``active`` edit (the arming-refresh channel); a real firing dirties
    the node in the ordinary way."""

    def test_active_edit_fires_on_dirtied_without_dirtying(self):
        graph = Graph()
        node = PickPointHolder()
        graph.add_node(node)
        assert not node.dirty  # a fresh holder starts CLEAN, not dirty
        seen: list[int] = []
        graph.on_dirtied = seen.append
        node.params.set("active", True)
        assert seen == [node.id]
        assert not node.dirty

    def test_a_firing_dirties_the_holder(self):
        graph, plotter, holder = TestGraphEvaluation()._wired()
        plotter.emit_event("pick_point", point_stack(1.0))
        graph.evaluate([holder.id])
        assert not holder.dirty
        plotter.emit_event("pick_point", point_stack(2.0))
        assert holder.dirty


class TestPersistentStateSessionRoundTrip:
    def test_round_trip_restores_clean_and_cached(self, tmp_path: Path) -> None:
        graph, plotter, holder = TestGraphEvaluation()._wired()
        plotter.emit_event("pick_point", point_stack(5.0))
        graph.evaluate([holder.id])
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(holder.id)
        assert not copy.dirty
        assert copy.has_cache
        assert copy.cached_payload.r.value[0] == 5.0

    def test_pick_options_round_trip(self, tmp_path: Path) -> None:
        graph = Graph()
        holder = PickPointHolder()
        graph.add_node(holder)
        holder.params.set("picker", "cell")
        holder.params.set("show_point", False)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(holder.id)
        assert copy.params["picker"].value == "cell"
        assert copy.params["show_point"].value is False


class TestChordParam:
    """Pick Point/Pick Mesh's ``chord`` CHOICE: an arming setting
    exactly like ``active`` -- non-dirtying, session round-tripping,
    and reading blank/absent as ``"none"``."""

    def test_chord_choices_default_and_label(self):
        for cls in (PickPointHolder, PickMeshHolder):
            node = cls()
            assert node.params["chord"].value == "none"
            assert node.params["chord"].choices == list(CHORD_CHOICES)
            assert node.params["chord"].label == "Chord key"

    def test_track_camera_has_no_chord_and_reads_none(self):
        node = TrackCameraHolder()
        assert "chord" not in node.params
        assert node.chord == "none"

    def test_chord_property_reads_param(self):
        node = PickPointHolder()
        node.params.set("chord", "3")
        assert node.chord == "3"

    def test_blank_chord_reads_none(self):
        node = PickMeshHolder()
        node.params.set("chord", None)
        assert node.chord == "none"

    def test_chord_edit_never_dirties(self):
        graph = Graph()
        node = PickPointHolder()
        graph.add_node(node)
        assert not node.dirty
        seen: list[int] = []
        graph.on_dirtied = seen.append
        node.params.set("chord", "5")
        assert seen == [node.id]
        assert not node.dirty

    def test_chord_round_trips_through_session(self, tmp_path: Path) -> None:
        graph = Graph()
        node = PickPointHolder()
        graph.add_node(node)
        node.params.set("chord", "7")
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(node.id)
        assert copy.params["chord"].value == "7"
        assert copy.chord == "7"

    def test_pre_feature_session_without_chord_loads_as_none(
        self, tmp_path: Path
    ) -> None:
        graph = Graph()
        node = PickPointHolder()
        graph.add_node(node)
        node.params.set("chord", "4")
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        entry["params"].pop("chord", None)
        target.write_text(
            yaml.safe_dump(
                doc, sort_keys=False, default_flow_style=False, allow_unicode=True
            ),
            encoding="utf-8",
        )
        loaded = load_session(target)
        copy = loaded.node(node.id)
        assert copy.chord == "none"


class TestTargetParam:
    """Pick Point/Pick Mesh's ``target`` CHOICE: present, defaults to
    ``"any"``, and excluded from ``pick_options()`` --
    filtering happens in the viewport's own pick callback, never as a
    pyvista ``enable_*_picking`` kwarg."""

    def test_default_and_label(self):
        for cls in (PickPointHolder, PickMeshHolder):
            node = cls()
            assert node.params["target"].value == "any"
            assert node.params["target"].choices == ["any"]
            assert node.params["target"].label == "Pick on"

    def test_track_camera_has_no_target(self):
        assert "target" not in TrackCameraHolder().params

    def test_not_in_pick_options(self):
        for cls in (PickPointHolder, PickMeshHolder):
            node = cls()
            node.params["target"].narrow_choices(["any", "Plot (#7)"])
            node.params.set("target", "Plot (#7)")
            assert "target" not in node.pick_options()

    def test_target_edit_never_dirties(self):
        graph = Graph()
        node = PickPointHolder()
        graph.add_node(node)
        node.params["target"].narrow_choices(["any", "Plot (#3)"])
        seen: list[int] = []
        graph.on_dirtied = seen.append
        node.params.set("target", "Plot (#3)")
        assert seen == [node.id]
        assert not node.dirty

    def test_round_trips_through_session(self, tmp_path: Path) -> None:
        graph = Graph()
        node = PickPointHolder()
        graph.add_node(node)
        node.params["target"].narrow_choices(["any", "Plot (#3)"])
        node.params.set("target", "Plot (#3)")
        target_path = save_session(graph, tmp_path / "case")
        loaded = load_session(target_path)
        copy = loaded.node(node.id)
        assert copy.params["target"].value == "Plot (#3)"


class TestPickTargetHelpers:
    """``base/arming.py``'s :func:`format_pick_target`/
    :func:`parse_pick_target`: the ``target`` CHOICE's
    display-string <-> Plot-node-id conversion."""

    def test_format_pick_target(self):
        from _pva.base.arming import format_pick_target
        from _pva.base.nodes.leaves import PlotNode

        node = PlotNode()
        node.title = "My Plot"
        assert format_pick_target(node) == f"My Plot (#{node.id})"

    def test_parse_pick_target_any_and_blank(self):
        from _pva.base.arming import parse_pick_target

        assert parse_pick_target("any") is None
        assert parse_pick_target(None) is None
        assert parse_pick_target("") is None

    def test_parse_pick_target_round_trips_format(self):
        from _pva.base.arming import format_pick_target, parse_pick_target
        from _pva.base.nodes.leaves import PlotNode

        node = PlotNode()
        assert parse_pick_target(format_pick_target(node)) == node.id

    def test_parse_pick_target_unparseable_is_none(self):
        from _pva.base.arming import parse_pick_target

        assert parse_pick_target("garbage") is None


class TestRefreshPickTargets:
    """``base/arming.py``'s :func:`refresh_pick_targets`:
    controller-side, quiet domain refresh from a holder's Plotter(s)'
    ``scene`` wiring."""

    def _graph(self):
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plotter, holder = XYZPlotterNode(), PickPointHolder()
        plot = PlotNode()
        graph.add_node(plotter)
        graph.add_node(holder)
        graph.add_node(plot)
        graph.connect(plotter.id, holder.id, "event", src_port="pick_point")
        graph.connect(plot.id, plotter.id, "scene")
        return graph, plotter, holder, plot

    def test_narrows_to_any_plus_wired_plots(self):
        from _pva.base.arming import format_pick_target, refresh_pick_targets

        graph, _plotter, holder, plot = self._graph()
        refresh_pick_targets(graph, holder.id)
        assert holder.params["target"].choices == ["any", format_pick_target(plot)]

    def test_unwired_holder_narrows_to_any_only(self):
        from _pva.base.arming import refresh_pick_targets

        graph = Graph()
        holder = PickPointHolder()
        graph.add_node(holder)
        refresh_pick_targets(graph, holder.id)
        assert holder.params["target"].choices == ["any"]

    def test_quiet_reset_when_the_current_value_vanishes(self):
        from _pva.base.arming import format_pick_target, refresh_pick_targets

        graph, plotter, holder, plot = self._graph()
        refresh_pick_targets(graph, holder.id)
        holder.params.set("target", format_pick_target(plot))
        graph.disconnect(plotter.id, "scene", src=plot.id)
        seen: list[int] = []
        graph.on_dirtied = seen.append
        refresh_pick_targets(graph, holder.id)
        assert holder.params["target"].value == "any"
        assert holder.params["target"].choices == ["any"]
        assert seen == []  # quiet: no dirty, no undo-recordable notify

    def test_never_dirties_the_holder(self):
        from _pva.base.arming import refresh_pick_targets

        graph, _plotter, holder, _plot = self._graph()
        seen: list[int] = []
        graph.on_dirtied = seen.append
        refresh_pick_targets(graph, holder.id)
        assert not holder.dirty
        assert seen == []

    def test_camera_node_never_counted(self):
        from _pva.base.arming import refresh_pick_targets
        from _pva.base.nodes.leaves import CameraNode

        graph, plotter, holder, _plot = self._graph()
        camera = CameraNode()
        graph.add_node(camera)
        graph.connect(camera.id, plotter.id, "scene")
        refresh_pick_targets(graph, holder.id)
        # A Camera also wires through the Plotter's "scene" port, but
        # only Plot nodes are valid pick targets.
        assert len(holder.params["target"].choices) == 2

    def test_unknown_holder_id_is_a_no_op(self):
        from _pva.base.arming import refresh_pick_targets

        graph = Graph()
        refresh_pick_targets(graph, 999)  # must not raise

    def test_track_camera_is_a_no_op(self):
        from _pva.base.arming import refresh_pick_targets

        graph = Graph()
        camera = TrackCameraHolder()
        graph.add_node(camera)
        refresh_pick_targets(graph, camera.id)  # must not raise


class TestHolderPlotters:
    def test_holder_plotters(self):
        graph = Graph()
        plotter, point = PlotterNode(), PickPointHolder()
        graph.add_node(plotter)
        graph.add_node(point)
        graph.connect(plotter.id, point.id, "event", src_port="pick_point")
        assert holder_plotters(graph, point.id) == (plotter.id,)

    def test_holder_plotters_unwired_is_empty(self):
        graph = Graph()
        holder = PickPointHolder()
        graph.add_node(holder)
        assert holder_plotters(graph, holder.id) == ()


class TestPlotterChords:
    def _graph(self):
        graph = Graph()
        plotter = PlotterNode()
        point, mesh, camera = PickPointHolder(), PickMeshHolder(), TrackCameraHolder()
        for node in (plotter, point, mesh, camera):
            graph.add_node(node)
        graph.connect(plotter.id, point.id, "event", src_port="pick_point")
        graph.connect(plotter.id, mesh.id, "event", src_port="pick_mesh")
        graph.connect(plotter.id, camera.id, "event", src_port="camera")
        return graph, plotter, point, mesh, camera

    def test_nothing_active_is_empty(self):
        graph, plotter, *_ = self._graph()
        assert plotter_chords(graph, plotter.id) == {}

    def test_unknown_plotter_id_is_empty(self):
        graph, *_ = self._graph()
        assert plotter_chords(graph, 999) == {}

    def test_active_point_holder_arms_none_chord(self):
        graph, plotter, point, _mesh, _camera = self._graph()
        point.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert table == {
            "none": ChordArming(
                mode="point",
                options=tuple(sorted(point.pick_options().items())),
                holders=(point.id,),
            )
        }

    def test_active_mesh_holder_arms_mesh(self):
        graph, plotter, _point, mesh, _camera = self._graph()
        mesh.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert table["none"].mode == "mesh"
        assert table["none"].holders == (mesh.id,)
        assert table["none"].options == tuple(sorted(mesh.pick_options().items()))

    def test_both_kinds_same_chord_resolve_to_point_holders_only(self):
        graph, plotter, point, mesh, _camera = self._graph()
        point.params.set("active", True)
        mesh.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert set(table) == {"none"}
        assert table["none"].mode == "point"
        assert table["none"].holders == (point.id,)

    def test_different_chords_are_independent(self):
        graph, plotter, point, mesh, _camera = self._graph()
        point.params.set("active", True)
        mesh.params.set("active", True)
        mesh.params.set("chord", "2")
        table = plotter_chords(graph, plotter.id)
        assert set(table) == {"none", "2"}
        assert table["none"].mode == "point"
        assert table["none"].holders == (point.id,)
        assert table["2"].mode == "mesh"
        assert table["2"].holders == (mesh.id,)

    def test_two_points_same_chord_lowest_id_options_all_ids(self):
        graph, plotter, point, _mesh, _camera = self._graph()
        point2 = PickPointHolder()
        graph.add_node(point2)
        graph.connect(plotter.id, point2.id, "event", src_port="pick_point")
        point2.params.set("point_size", 99)
        point.params.set("active", True)
        point2.params.set("active", True)
        assert point.id < point2.id
        table = plotter_chords(graph, plotter.id)
        entry = table["none"]
        assert entry.mode == "point"
        assert entry.holders == (point.id, point2.id)
        assert entry.options == tuple(sorted(point.pick_options().items()))

    def test_inactive_and_track_camera_are_ignored(self):
        graph, plotter, point, mesh, camera = self._graph()
        camera.params.set("active", True)  # never contributes to plotter_chords
        table = plotter_chords(graph, plotter.id)
        assert table == {}

    def test_blank_chord_groups_under_none(self):
        graph, plotter, point, _mesh, _camera = self._graph()
        point.params.set("chord", None)  # a pre-chord-restored blank value
        point.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert set(table) == {"none"}
        assert table["none"].holders == (point.id,)

    def test_table_items_are_hashable(self):
        graph, plotter, point, mesh, _camera = self._graph()
        point.params.set("active", True)
        mesh.params.set("active", True)
        mesh.params.set("chord", "2")
        table = plotter_chords(graph, plotter.id)
        hash(tuple(sorted(table.items())))  # must not raise

    def test_chord_options_include_pick_through(self):
        graph, plotter, point, _mesh, _camera = self._graph()
        point.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert ("pick_through", False) in table["none"].options
        point.params.set("pick_through", True)
        flipped = plotter_chords(graph, plotter.id)
        assert ("pick_through", True) in flipped["none"].options
        assert flipped["none"].options != table["none"].options


class TestPlotterChordsTarget:
    """``plotter_chords`` fills each ``ChordArming.target``
    from the winning (options-contributing) holder's own parsed
    ``target`` param."""

    def _graph(self):
        graph = Graph()
        plotter = PlotterNode()
        point, mesh = PickPointHolder(), PickMeshHolder()
        graph.add_node(plotter)
        graph.add_node(point)
        graph.add_node(mesh)
        graph.connect(plotter.id, point.id, "event", src_port="pick_point")
        graph.connect(plotter.id, mesh.id, "event", src_port="pick_mesh")
        return graph, plotter, point, mesh

    def test_default_target_is_none(self):
        graph, plotter, point, _mesh = self._graph()
        point.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert table["none"].target is None

    def test_point_target_is_parsed_from_the_winning_holder(self):
        graph, plotter, point, _mesh = self._graph()
        point.params["target"].narrow_choices(["any", "Plot (#5)"])
        point.params.set("target", "Plot (#5)")
        point.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert table["none"].target == 5

    def test_mesh_target_is_parsed_from_the_winning_holder(self):
        graph, plotter, _point, mesh = self._graph()
        mesh.params["target"].narrow_choices(["any", "Plot (#9)"])
        mesh.params.set("target", "Plot (#9)")
        mesh.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert table["none"].target == 9

    def test_track_camera_never_contributes_a_target(self):
        # TrackCameraHolder has no ``target`` param at all -- plotter_camera
        # covers it separately, but plotter_chords must not choke on it.
        graph, plotter, point, _mesh = self._graph()
        camera = TrackCameraHolder()
        graph.add_node(camera)
        graph.connect(plotter.id, camera.id, "event", src_port="camera")
        camera.params.set("active", True)
        point.params.set("active", True)
        table = plotter_chords(graph, plotter.id)
        assert table["none"].target is None


class TestPlotterCamera:
    def _graph(self):
        graph = Graph()
        plotter = PlotterNode()
        point, camera = PickPointHolder(), TrackCameraHolder()
        for node in (plotter, point, camera):
            graph.add_node(node)
        graph.connect(plotter.id, point.id, "event", src_port="pick_point")
        graph.connect(plotter.id, camera.id, "event", src_port="camera")
        return graph, plotter, point, camera

    def test_false_without_an_active_track_camera(self):
        graph, plotter, point, _camera = self._graph()
        point.params.set("active", True)
        assert plotter_camera(graph, plotter.id) is False

    def test_true_with_an_active_track_camera(self):
        graph, plotter, _point, camera = self._graph()
        camera.params.set("active", True)
        assert plotter_camera(graph, plotter.id) is True

    def test_unknown_plotter_id_is_false(self):
        graph, *_ = self._graph()
        assert plotter_camera(graph, 999) is False


class TestEventTargets:
    def test_holders_plus_non_holder_consumers(self):
        graph = Graph()
        plotter, holder, acc = PlotterNode(), PickPointHolder(), AccumulatorNode()
        for node in (plotter, holder, acc):
            graph.add_node(node)
        graph.connect(plotter.id, holder.id, "event", src_port="pick_point")
        graph.connect(plotter.id, acc.id, "x", src_port="pick_point")
        targets = event_targets(graph, plotter.id, "pick_point", (holder.id,))
        assert targets == frozenset({holder.id, acc.id})

    def test_excludes_holders_not_given_and_other_events(self):
        graph = Graph()
        plotter = PlotterNode()
        point, other_point, mesh = (
            PickPointHolder(),
            PickPointHolder(),
            PickMeshHolder(),
        )
        for node in (plotter, point, other_point, mesh):
            graph.add_node(node)
        graph.connect(plotter.id, point.id, "event", src_port="pick_point")
        graph.connect(plotter.id, other_point.id, "event", src_port="pick_point")
        graph.connect(plotter.id, mesh.id, "event", src_port="pick_mesh")
        # Only `point.id` is a fired chord's own holder -- `other_point`
        # (a different chord's holder on the same event) and `mesh` (a
        # different event) must not appear.
        targets = event_targets(graph, plotter.id, "pick_point", (point.id,))
        assert targets == frozenset({point.id})


class TestConflictingHolders:
    def _graph(self):
        graph = Graph()
        plotter = PlotterNode()
        point, mesh, camera = PickPointHolder(), PickMeshHolder(), TrackCameraHolder()
        for node in (plotter, point, mesh, camera):
            graph.add_node(node)
        graph.connect(plotter.id, point.id, "event", src_port="pick_point")
        graph.connect(plotter.id, mesh.id, "event", src_port="pick_mesh")
        graph.connect(plotter.id, camera.id, "event", src_port="camera")
        return graph, plotter, point, mesh, camera

    def test_active_mesh_conflicts_with_new_active_point(self):
        graph, _plotter, point, mesh, _camera = self._graph()
        mesh.params.set("active", True)
        point.params.set("active", True)
        assert conflicting_holders(graph, point.id) == (mesh.id,)

    def test_same_kind_never_conflicts(self):
        graph, plotter, point, _mesh, _camera = self._graph()
        point2 = PickPointHolder()
        graph.add_node(point2)
        graph.connect(plotter.id, point2.id, "event", src_port="pick_point")
        point.params.set("active", True)
        point2.params.set("active", True)
        assert conflicting_holders(graph, point.id) == ()

    def test_track_camera_never_conflicts(self):
        graph, _plotter, point, mesh, camera = self._graph()
        point.params.set("active", True)
        mesh.params.set("active", True)
        camera.params.set("active", True)
        assert conflicting_holders(graph, camera.id) == ()

    def test_inactive_other_kind_is_not_a_conflict(self):
        graph, _plotter, point, _mesh, _camera = self._graph()
        point.params.set("active", True)
        assert conflicting_holders(graph, point.id) == ()

    def test_other_kind_on_a_different_chord_never_conflicts(self):
        graph, _plotter, point, mesh, _camera = self._graph()
        mesh.params.set("active", True)
        mesh.params.set("chord", "2")
        point.params.set("active", True)  # stays on the "none" chord
        assert conflicting_holders(graph, point.id) == ()

    def test_other_kind_on_the_same_digit_chord_conflicts(self):
        graph, _plotter, point, mesh, _camera = self._graph()
        point.params.set("chord", "4")
        mesh.params.set("chord", "4")
        mesh.params.set("active", True)
        point.params.set("active", True)
        assert conflicting_holders(graph, point.id) == (mesh.id,)

    def test_blank_chord_conflicts_with_none_chord(self):
        graph, _plotter, point, mesh, _camera = self._graph()
        mesh.params.set("chord", None)  # blank reads as "none", same as point's default
        mesh.params.set("active", True)
        point.params.set("active", True)
        assert conflicting_holders(graph, point.id) == (mesh.id,)
