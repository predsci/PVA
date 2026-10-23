"""Tests for base/nodes/plotter.py (SCHEMA § Plotter).

``PlotterNode`` is the unregistered shared base of two registered
leaves, :class:`XYZPlotterNode` ("XYZ Plotter", ``frame =
"cartesian"``) and :class:`RTPPlotterNode` ("RTP Plotter", ``frame =
"spherical"``). Shape tests that do not touch ``frame``/registration
exercise the base directly (every ``isinstance(node, PlotterNode)``
check in the app keeps matching either one); registration/frame/
params-diff tests use the concrete leaves.
"""

from __future__ import annotations

import pytest

from _pva.base import Graph, NODE_REGISTRY
from _pva.base.nodes.abc import Kind, LeafNode, NodeState
from _pva.base.nodes.plotter import PlotterNode, RTPPlotterNode, XYZPlotterNode


class TestRegistration:
    def test_both_leaves_registered_under_the_plotter_family(self):
        for name, cls in (("XYZ Plotter", XYZPlotterNode), ("RTP Plotter", RTPPlotterNode)):
            spec = NODE_REGISTRY.get(name)
            assert spec.cls is cls
            assert spec.family == "plotter"

    def test_base_is_not_registered(self):
        # PlotterNode itself is the unregistered shared base -- never
        # addable from the Nodes menu.
        assert "Plotter" not in NODE_REGISTRY
        assert "PlotterNode" not in NODE_REGISTRY

    def test_both_leaves_share_one_nested_plotter_submenu(self):
        # menu_path=("Plotter", "Plotter") on both leaves -- two names
        # sharing one path become sibling actions in their own submenu
        # (menu_tree's rule, mirroring the two Reader kinds) rather than
        # flattening to a single action; Plot/Camera (also registered
        # under the top-level "Plotter" path) and an "Events" submenu
        # (the holder family) are unaffected siblings.
        from _pva.views.menus import menu_tree

        tree = menu_tree(NODE_REGISTRY)
        plotter_menu = tree["submenus"]["Plotter"]
        assert set(plotter_menu["actions"]) == {"Plot", "Camera"}
        assert set(plotter_menu["submenus"]) == {"Events", "Plotter"}
        nested = plotter_menu["submenus"]["Plotter"]
        assert set(nested["actions"]) == {"XYZ Plotter", "RTP Plotter"}
        assert nested["submenus"] == {}

    def test_is_a_leaf_node(self):
        # No output; never a demand root (worker.demand_roots does not
        # check for it at all).
        assert isinstance(PlotterNode(), LeafNode)
        assert PlotterNode().output_kind() is None

    def test_holders_addable_under_plotter_events_submenu(self):
        # Pick Point/Pick Mesh/Track Camera are addable from
        # Nodes > Plotter > Events and the quick-add palette (no
        # longer hidden like Snapshot).
        from _pva.views.menus import addable_specs, menu_tree

        tree = menu_tree(NODE_REGISTRY)
        addable_names = {name for name, _spec in addable_specs(NODE_REGISTRY)}
        events_actions = tree["submenus"]["Plotter"]["submenus"]["Events"]["actions"]
        for holder_name in ("Pick Point", "Pick Mesh", "Track Camera"):
            assert holder_name in addable_names
            assert holder_name in events_actions


class TestFrame:
    """``frame`` is a ``ClassVar`` with no default on the shared base
    -- reading it off a bare ``PlotterNode`` raises rather than
    silently defaulting."""

    def test_xyz_frame_is_cartesian(self):
        assert XYZPlotterNode.frame == "cartesian"
        assert XYZPlotterNode().frame == "cartesian"

    def test_rtp_frame_is_spherical(self):
        assert RTPPlotterNode.frame == "spherical"
        assert RTPPlotterNode().frame == "spherical"

    def test_base_has_no_frame_default(self):
        with pytest.raises(AttributeError):
            PlotterNode.frame  # noqa: B018 -- the access itself is the assertion

    def test_both_are_plotter_node_instances(self):
        assert isinstance(XYZPlotterNode(), PlotterNode)
        assert isinstance(RTPPlotterNode(), PlotterNode)


class TestParams:
    """RTP drops ``show_sun`` outright (meaningless on a raw viewport,
    module docstring); XYZ keeps the historical three.  Both leaves
    share the depth-peeling trio (``_common_params``)."""

    def test_xyz_params(self):
        node = XYZPlotterNode()
        names = [p.name for p in node.params.declared]
        assert names == [
            "background",
            "show_axes",
            "show_sun",
            "show_grid",
            "grid_r",
            "grid_r_lines",
            "grid_t",
            "grid_t_lines",
            "grid_p",
            "grid_p_lines",
            "grid_color",
            "grid_line_width",
            "depth_peeling",
            "peels",
            "occlusion_ratio",
        ]
        assert node.params["background"].value == ""
        assert node.params["show_axes"].value is False
        assert node.params["show_sun"].value is False
        assert node.params["depth_peeling"].value is False
        assert node.params["peels"].value == 4
        assert node.params["occlusion_ratio"].value == 0.0

    def test_rtp_has_no_show_sun(self):
        node = RTPPlotterNode()
        names = [p.name for p in node.params.declared]
        assert names == [
            "background",
            "show_axes",
            "depth_peeling",
            "peels",
            "occlusion_ratio",
        ]
        assert "show_sun" not in node.params
        assert "show_grid" not in node.params


_GRID_ROWS = {
    "grid_r",
    "grid_r_lines",
    "grid_t",
    "grid_t_lines",
    "grid_p",
    "grid_p_lines",
    "grid_color",
    "grid_line_width",
}


class TestGridLines:
    """``show_grid`` and its ``grid_*`` rows (XYZ Plotter only), hidden
    while off."""

    def test_rows_hidden_while_off_and_shown_when_on(self):
        node = XYZPlotterNode()
        rows = node.visible_params()
        assert rows is not None
        assert "show_grid" in rows
        assert not _GRID_ROWS & set(rows)
        node.params.set("show_grid", True)
        rows = node.visible_params()
        assert rows is None or _GRID_ROWS <= set(rows)

    def test_depth_peeling_hiding_still_holds_in_both_states(self):
        node = XYZPlotterNode()
        for show_grid in (False, True):
            node.params.set("show_grid", show_grid)
            rows = node.visible_params()
            assert rows is not None
            assert "depth_peeling" in rows
            assert "peels" not in rows
            assert "occlusion_ratio" not in rows
            assert ("grid_r" in rows) is show_grid
        node.params.set("depth_peeling", True)
        rows = node.visible_params()
        assert rows is None or {"peels", "occlusion_ratio", "grid_r"} <= set(rows)
        node.params.set("show_grid", False)
        rows = node.visible_params()
        assert {"peels", "occlusion_ratio"} <= set(rows)
        assert "grid_r" not in rows

    def test_spec_is_none_when_off_and_for_rtp(self):
        node = XYZPlotterNode()
        assert node.grid_lines_spec() is None
        assert RTPPlotterNode().grid_lines_spec() is None

    def test_spec_when_on(self):
        import math

        node = XYZPlotterNode()
        node.params.set("show_grid", True)
        spec = node.grid_lines_spec()
        assert spec is not None
        assert spec.r == (1.0, 5.0, 5, 2)
        assert spec.t[0] == 0.0 and math.isclose(spec.t[1], math.pi)
        assert spec.t[2:] == (7, 60)
        assert spec.p[0] == 0.0 and math.isclose(spec.p[1], 2 * math.pi)
        assert spec.p[2:] == (13, 120)
        assert spec.color is None
        assert spec.line_width == 1.0

    def test_color_and_line_width_carry_into_the_spec(self):
        node = XYZPlotterNode()
        node.params.set("show_grid", True)
        node.params.set("grid_color", "#ff0000")
        node.params.set("grid_line_width", 0.0)
        spec = node.grid_lines_spec()
        assert spec.color == "#ff0000"
        assert spec.line_width is None


class TestDepthPeeling:
    """``depth_peeling``/``peels``/``occlusion_ratio`` on both Plotter
    leaves, hidden while off."""

    @pytest.mark.parametrize("cls", [XYZPlotterNode, RTPPlotterNode])
    def test_defaults(self, cls):
        node = cls()
        assert node.params["depth_peeling"].value is False
        assert node.params["peels"].value == 4
        assert node.params["occlusion_ratio"].value == 0.0

    @pytest.mark.parametrize("cls", [XYZPlotterNode, RTPPlotterNode])
    def test_hidden_while_off(self, cls):
        node = cls()
        rows = node.visible_params()
        assert rows is not None
        assert "depth_peeling" in rows
        assert "peels" not in rows
        assert "occlusion_ratio" not in rows

    @pytest.mark.parametrize("cls", [XYZPlotterNode, RTPPlotterNode])
    def test_shown_while_on(self, cls):
        node = cls()
        node.params.set("depth_peeling", True)
        rows = node.visible_params()
        assert rows is None or {"peels", "occlusion_ratio"} <= set(rows)

    def test_still_only_scene_port(self):
        node = XYZPlotterNode()
        node.params.set("depth_peeling", True)
        assert set(node.inputs) == {"scene"}


class TestShape:
    def test_scene_port_accepts_render_and_is_multi(self):
        node = PlotterNode()
        assert set(node.inputs) == {"scene"}
        port = node.inputs["scene"]
        assert port.multi is True
        assert port.accepts(Kind("render", "actor"))
        assert port.accepts(Kind("render", "camera"))
        assert not port.accepts(Kind("dataset", "stack"))

    def test_declares_the_three_events(self):
        node = PlotterNode()
        assert set(node.events) == {"pick_point", "pick_mesh", "camera"}
        assert node.events["pick_point"].kind == Kind("dataset", "stack")
        assert node.events["camera"].kind == Kind("dataset", "stack")
        assert node.events["pick_mesh"].kind == Kind("dataset")

    def test_pick_mesh_event_lists_the_five_candidate_kinds(self):
        event = PlotterNode().events["pick_mesh"]
        assert event.candidates() == (
            Kind("dataset"),
            Kind("dataset", "stack"),
            Kind("dataset", "grid"),
            Kind("dataset", "surface"),
            Kind("dataset", "mesh"),
        )

    def test_port_kinds_of_a_plot_wired_from_pick_mesh_are_the_candidates(self):
        from _pva.base import Graph
        from _pva.base.nodes.holders import MESH_EVENT_KINDS
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plotter, plot = PlotterNode(), PlotNode()
        graph.add_node(plotter)
        graph.add_node(plot)
        graph.connect(plotter.id, plot.id, "in", src_port="pick_mesh")
        assert graph._port_kinds(plot.id, "in") == MESH_EVENT_KINDS

    def test_pick_mesh_event_still_connects_into_a_stack_only_port(self):
        from _pva.base import Graph
        from _pva.base.nodes.accumulator import AccumulatorNode

        graph = Graph()
        plotter, acc = PlotterNode(), AccumulatorNode()
        graph.add_node(plotter)
        graph.add_node(acc)
        graph.connect(plotter.id, acc.id, "x", src_port="pick_mesh")

    def test_pick_mode_and_camera_events_params_retired(self):
        node = PlotterNode()
        assert "pick_mode" not in node.params
        assert "camera_events" not in node.params


class TestRenderOnlyContract:
    def test_dirties_on_edit_is_false(self):
        assert PlotterNode.dirties_on_edit is False

    def test_starts_clean(self):
        node = PlotterNode()
        assert node.state == NodeState.CLEAN
        assert not node.dirty

    def test_mark_dirty_is_a_noop(self):
        node = PlotterNode()
        node.mark_dirty()
        assert not node.dirty
        assert node.state == NodeState.CLEAN

    def test_graph_mark_dirty_still_fires_on_dirtied(self):
        # PlotterNode.mark_dirty() itself is a no-op, but Graph.mark_dirty
        # must still observe the node (on_dirtied fires) so a connect or
        # param edit still reaches the app layer / triggers a pass.
        graph = Graph()
        node = PlotterNode()
        graph.add_node(node)
        seen: list[int] = []
        graph.on_dirtied = seen.append
        graph.mark_dirty(node.id)
        assert seen == [node.id]
        assert not node.dirty  # the node itself stays clean regardless

    def test_scene_connect_requests_a_pass_through_the_edge_hook(self):
        # The Plotter's own dirty notification routes to no pass; the
        # viewport controller's edge hook is what drives the wired Plot.
        from _pva.controllers.viewport import ViewportController
        from _pva.models import GraphModel, TerminalModel
        from _pva.tests.helpers import RecordingViewport, StubPlot

        graph = Graph()
        model = GraphModel(graph)
        model.subscribe()
        plotter_id = model.add_node(XYZPlotterNode())
        plot_id = model.add_node(StubPlot())
        passes: list[str] = []
        vc = ViewportController(
            model, TerminalModel(), request_pass=lambda: passes.append("pass")
        )
        vc.viewport = RecordingViewport()
        vc.auto_evaluate = True
        passes.clear()
        model.nodeDirtied.connect(vc.on_node_dirtied)
        model.edgeAdded.connect(vc.on_edge_added)
        graph.main_plotter_id = plotter_id
        model.connect(plot_id, plotter_id, "scene")
        assert passes == ["pass"]

    def test_param_edit_fires_on_dirtied_without_dirtying(self):
        graph = Graph()
        node = PlotterNode()
        graph.add_node(node)
        seen: list[int] = []
        graph.on_dirtied = seen.append
        node.params.set("show_axes", True)
        assert seen == [node.id]
        assert not node.dirty

    def test_evaluate_returns_none(self):
        assert PlotterNode().evaluate({}) is None


class TestEnsureMainPlotter:
    """``SessionController.ensure_main_plotter`` creates an
    :class:`XYZPlotterNode` -- the historical, Cartesian
    behavior for a fresh session's main viewport."""

    def test_creates_an_xyz_plotter(self):
        from _pva.controllers.session import SessionController
        from _pva.models.graph import GraphModel
        from _pva.models.terminal import TerminalModel

        model = GraphModel(Graph())
        session = SessionController(model, TerminalModel())
        pid = session.ensure_main_plotter()
        node = model.base.node(pid)
        assert isinstance(node, XYZPlotterNode)
        assert node.frame == "cartesian"

    def test_a_second_call_is_idempotent(self):
        from _pva.controllers.session import SessionController
        from _pva.models.graph import GraphModel
        from _pva.models.terminal import TerminalModel

        model = GraphModel(Graph())
        session = SessionController(model, TerminalModel())
        first = session.ensure_main_plotter()
        second = session.ensure_main_plotter()
        assert first == second
        assert len(list(model.base.nodes())) == 1
