"""Tests for _pva/views/canvas/*.py: the pure group-geometry helpers
(``grouping.py``), the edge-by-node index, group item detach(), the
feedback state machine, module-import/construction smoke, and
NodeItem/PlotterItem pure helpers (payload dimming, tooltip text,
resolved-icon caching, the nested payload box, and PlotterItem
geometry).
"""

from __future__ import annotations


import pytest

from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base.nodes.abc import Kind, PrimitiveNode, Port
from _pva.base import NODE_REGISTRY
from _pva.base.groups import BoundaryPorts, Group
from _pva.models.payload import ComponentSummary, PayloadSummary
from _pva.views import style
from _pva.views.canvas.feedback import FeedbackStateMachine
from _pva.views.canvas.grouping import (
    CardLayout,
    card_layout,
    card_origin,
    card_selected,
    collapsed_owner_map,
    context_selection,
    edge_hidden,
    expand_selection,
    group_frame,
    hidden_group_ids,
)


class TestCollapsedOwnerMap:
    def test_only_collapsed_groups_contribute(self):
        groups = [
            Group(id=1, name="A", members=frozenset({1, 2}), collapsed=True),
            Group(id=2, name="B", members=frozenset({3}), collapsed=False),
        ]
        assert collapsed_owner_map(groups) == {1: 1, 2: 1}

    def test_no_groups_is_empty(self):
        assert collapsed_owner_map([]) == {}

    def test_outermost_collapsed_wins(self):
        """Both P and its child C are collapsed -- the outermost (P)
        owns C's own members too (SCHEMA, "Groups")."""
        groups = [
            Group(id=1, name="P", members=frozenset({10}), collapsed=True, parent=None),
            Group(id=2, name="C", members=frozenset({20}), collapsed=True, parent=1),
        ]
        assert collapsed_owner_map(groups) == {10: 1, 20: 1}

    def test_expanded_chain_absent(self):
        """Neither P nor C is collapsed -- neither's members appear."""
        groups = [
            Group(
                id=1, name="P", members=frozenset({10}), collapsed=False, parent=None
            ),
            Group(id=2, name="C", members=frozenset({20}), collapsed=False, parent=1),
        ]
        assert collapsed_owner_map(groups) == {}

    def test_collapsed_child_under_expanded_parent(self):
        """P expanded, C (its child) collapsed -- C's own members are
        owned by C, not P; P's own direct members are absent (P is not
        collapsed)."""
        groups = [
            Group(
                id=1, name="P", members=frozenset({10}), collapsed=False, parent=None
            ),
            Group(id=2, name="C", members=frozenset({20}), collapsed=True, parent=1),
        ]
        assert collapsed_owner_map(groups) == {20: 2}


class TestHiddenGroupIds:
    def test_no_hidden_ancestor_is_visible(self):
        groups = [
            Group(
                id=1, name="P", members=frozenset({10}), collapsed=False, parent=None
            ),
        ]
        assert hidden_group_ids(groups) == set()

    def test_child_of_a_collapsed_group_is_hidden(self):
        groups = [
            Group(id=1, name="P", members=frozenset({10}), collapsed=True, parent=None),
            Group(id=2, name="C", members=frozenset({20}), collapsed=False, parent=1),
        ]
        assert hidden_group_ids(groups) == {2}

    def test_a_collapsed_group_itself_is_not_hidden(self):
        """A collapsed group still draws its own card -- only its
        *descendants* are hidden."""
        groups = [
            Group(id=1, name="P", members=frozenset({10}), collapsed=True, parent=None),
            Group(id=2, name="C", members=frozenset({20}), collapsed=False, parent=1),
        ]
        assert 1 not in hidden_group_ids(groups)


class TestEdgeHidden:
    def test_both_in_same_collapsed_group_hidden(self):
        owner = {1: 10, 2: 10}
        assert edge_hidden(1, 2, owner) is True

    def test_different_groups_not_hidden(self):
        owner = {1: 10, 2: 20}
        assert edge_hidden(1, 2, owner) is False

    def test_one_side_ungrouped_not_hidden(self):
        owner = {1: 10}
        assert edge_hidden(1, 2, owner) is False

    def test_neither_grouped_not_hidden(self):
        assert edge_hidden(1, 2, {}) is False


class TestCardOrigin:
    def test_min_of_positions(self):
        assert card_origin([(5.0, 2.0), (1.0, 9.0), (3.0, 0.5)]) == (1.0, 0.5)

    def test_single_position(self):
        assert card_origin([(4.0, 4.0)]) == (4.0, 4.0)

    def test_empty_is_origin(self):
        assert card_origin([]) == (0.0, 0.0)


class TestGroupFrame:
    def test_single_rect(self):
        x, y, w, h = group_frame([(0.0, 0.0, 100.0, 50.0)], pad=10.0, title_h=20.0)
        assert x == -10.0
        assert y == -30.0
        assert w == 120.0
        assert h == 90.0

    def test_union_of_multiple_rects(self):
        rects = [(0.0, 0.0, 50.0, 50.0), (100.0, 100.0, 50.0, 50.0)]
        x, y, w, h = group_frame(rects, pad=0.0, title_h=0.0)
        assert (x, y, w, h) == (0.0, 0.0, 150.0, 150.0)

    def test_empty_is_zero_rect(self):
        assert group_frame([], pad=10.0, title_h=20.0) == (0.0, 0.0, 0.0, 0.0)


class TestExpandSelection:
    def test_plain_ids_pass_through(self):
        assert expand_selection([1, 2], {}) == {1, 2}

    def test_card_id_expands_to_members(self):
        card_groups = {100: frozenset({1, 2, 3})}
        assert expand_selection([100], card_groups) == {1, 2, 3}

    def test_mixed_ids(self):
        card_groups = {100: frozenset({1, 2})}
        assert expand_selection([100, 5], card_groups) == {1, 2, 5}

    def test_empty(self):
        assert expand_selection([], {}) == set()


class TestCardSelected:
    def test_any_member_selected(self):
        assert card_selected([1, 2, 3], [3, 9]) is True

    def test_no_member_selected(self):
        assert card_selected([1, 2, 3], [9]) is False

    def test_empty_members(self):
        assert card_selected([], [1]) is False


class TestContextSelection:
    """Right-click selection rule (scene ``contextMenuEvent``): a hit
    already inside the selection keeps the whole selection, so Group
    over a multi-selection stays reachable from the context menu."""

    def test_hit_inside_multi_selection_keeps_it(self):
        assert context_selection((2,), (1, 2, 3)) is None

    def test_hit_equal_to_selection_keeps_it(self):
        assert context_selection((1, 2), (2, 1)) is None

    def test_card_members_inside_selection_keep_it(self):
        assert context_selection((4, 5), (3, 4, 5)) is None

    def test_hit_outside_selection_replaces_it(self):
        assert context_selection((7,), (1, 2)) == (7,)

    def test_partially_selected_card_replaces_with_members(self):
        assert context_selection((4, 5), (4,)) == (4, 5)

    def test_empty_selection_selects_hit(self):
        assert context_selection((7,), ()) == (7,)

    def test_empty_hit_is_a_no_op(self):
        assert context_selection((), (1,)) is None


class TestCardLayout:
    def test_single_input_single_output_centered(self):
        boundary = BoundaryPorts(inputs=((1, "x"),), outputs=((2, None),))
        layout = card_layout(boundary, style.METRICS)
        assert isinstance(layout, CardLayout)
        title_h = style.METRICS["title_h"]
        body_h = max(style.METRICS["body_min_h"], style.METRICS["port_slot"])
        assert layout.height == title_h + body_h
        assert layout.input_pos == ((0.0, title_h + body_h / 2),)
        assert layout.output_pos == ((layout.width, title_h + body_h / 2),)

    def test_multiple_ports_stacked_by_slot(self):
        boundary = BoundaryPorts(inputs=((1, "a"), (1, "b"), (2, "c")), outputs=())
        layout = card_layout(boundary, style.METRICS)
        assert len(layout.input_pos) == 3
        assert layout.output_pos == ()
        slot = style.METRICS["port_slot"]
        title_h = style.METRICS["title_h"]
        assert all(x == 0.0 for x, _y in layout.input_pos)
        assert layout.input_pos[1][1] - layout.input_pos[0][1] == pytest.approx(slot)
        assert layout.input_pos[0][1] == pytest.approx(title_h + slot / 2)

    def test_no_ports_still_has_a_body(self):
        boundary = BoundaryPorts(inputs=(), outputs=())
        layout = card_layout(boundary, style.METRICS)
        assert layout.input_pos == ()
        assert layout.output_pos == ()
        assert layout.height == style.METRICS["title_h"] + style.METRICS["body_min_h"]

    def test_width_from_metrics(self):
        boundary = BoundaryPorts(inputs=(), outputs=())
        layout = card_layout(boundary, style.METRICS)
        assert layout.width == style.METRICS["group_card_width"]

    def test_top_and_bottom_sides_place_dots_on_edges_centred(self):
        boundary = BoundaryPorts(inputs=((1, "a"), (1, "b")), outputs=((2, None),))
        layout = card_layout(
            boundary, style.METRICS, input_side="top", output_side="bottom"
        )
        assert all(y == 0.0 for _x, y in layout.input_pos)
        assert layout.output_pos[0][1] == layout.height
        xs = [x for x, _y in layout.input_pos]
        assert xs[0] + xs[1] == pytest.approx(layout.width)
        assert layout.output_pos[0][0] == pytest.approx(layout.width / 2)

    def test_shared_side_stacks_inputs_first(self):
        boundary = BoundaryPorts(inputs=((1, "a"),), outputs=((2, None),))
        layout = card_layout(
            boundary, style.METRICS, input_side="left", output_side="left"
        )
        assert layout.input_pos[0][0] == 0.0
        assert layout.output_pos[0][0] == 0.0
        assert layout.input_pos[0][1] < layout.output_pos[0][1]

    def test_body_height_counts_only_left_right_rows(self):
        boundary = BoundaryPorts(
            inputs=tuple((1, f"p{i}") for i in range(5)), outputs=()
        )
        layout = card_layout(boundary, style.METRICS, input_side="top")
        assert layout.height == style.METRICS["title_h"] + style.METRICS["body_min_h"]

    def test_illegal_side_raises(self):
        boundary = BoundaryPorts(inputs=(), outputs=())
        with pytest.raises(ValueError):
            card_layout(boundary, style.METRICS, input_side="diagonal")
        with pytest.raises(ValueError):
            card_layout(boundary, style.METRICS, output_side="diagonal")


# -----------------------------------------------------------------------------
# scene: _edges_by_node index and group item detach()
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestEdgesByNodeIndex:
    @staticmethod
    def _build_chain():
        """A Source node connected to a Sink node's ``x`` port, wired up
        in a fresh :class:`GraphScene`."""
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _Source(PrimitiveNode):
            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        class _Sink(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind | None:
                return None

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        src_id = gmodel.add_node(_Source())
        dst_id = gmodel.add_node(_Sink())
        gmodel.connect(src_id, dst_id, "x")
        scene = GraphScene(gmodel)
        return scene, gmodel, src_id, dst_id

    def test_populated_on_add(self, qapp) -> None:
        scene, _gmodel, src_id, dst_id = self._build_chain()
        (edge_item,) = scene._edge_items.values()
        assert scene._edges_by_node[src_id] == {edge_item}
        assert scene._edges_by_node[dst_id] == {edge_item}

    def test_cleared_on_remove(self, qapp) -> None:
        scene, gmodel, src_id, dst_id = self._build_chain()
        gmodel.disconnect(dst_id, "x")
        assert not scene._edges_by_node.get(src_id)
        assert not scene._edges_by_node.get(dst_id)

    def test_survives_grouping(self, qapp) -> None:
        scene, gmodel, src_id, dst_id = self._build_chain()
        (edge_item,) = scene._edge_items.values()
        gmodel.add_group("G", [src_id], collapsed=True)  # triggers _rebuild_group
        assert scene._edges_by_node[src_id] == {edge_item}
        assert scene._edges_by_node[dst_id] == {edge_item}
        # The moved card's index lookup includes its (singleton)
        # member set without raising.
        scene._on_group_card_moved(
            scene._group_cards[gmodel.base.group_of(src_id).id].group_id
        )

    def test_node_removal_with_no_groups_is_a_no_op(self, qapp) -> None:
        scene, gmodel, src_id, dst_id = self._build_chain()
        assert not scene._group_cards and not scene._group_boxes
        gmodel.remove_node(dst_id)
        assert not scene._group_cards and not scene._group_boxes


@pytest.mark.gui
class TestEdgeStyle:
    """``GraphScene.edge_style`` / ``set_edge_style`` (SCHEMA, Links) -- the
    Canvas tab's Links combo drives this live; a session never stores it
    (``APP["edge_style"]`` is only the startup default)."""

    @staticmethod
    def _build_chain():
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _Source(PrimitiveNode):
            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        class _Sink(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind | None:
                return None

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        src_id = gmodel.add_node(_Source())
        dst_id = gmodel.add_node(_Sink())
        gmodel.connect(src_id, dst_id, "x")
        return GraphScene(gmodel)

    def test_defaults_to_the_app_setting(self, qapp, restore_style) -> None:
        # The shipped default is whatever ``APP["edge_style"]`` says --
        # read it rather than pinning a literal (the "Links-combo test
        # reads APP default" pattern, ``test_canvas_tab.py``).
        assert self._build_chain().edge_style == style.APP["edge_style"]

    def test_set_edge_style_rebuilds_every_edge_path(self, qapp, restore_style) -> None:
        scene = self._build_chain()
        (edge_item,) = scene._edge_items.values()
        before = edge_item.path()
        # Switch to a style different from the current one, or the
        # rebuild would be a no-op and the path-changed assertion below
        # would pass vacuously.
        other = next(
            s for s in ("curved", "angled", "straight") if s != scene.edge_style
        )
        scene.set_edge_style(other)
        assert edge_item.path() != before
        assert scene.edge_style == other

    def test_set_edge_style_emits_edge_style_changed(self, qapp, restore_style) -> None:
        scene = self._build_chain()
        seen: list[str] = []
        scene.edgeStyleChanged.connect(seen.append)
        scene.set_edge_style("straight")
        assert seen == ["straight"]

    def test_unknown_style_raises(self, qapp, restore_style) -> None:
        scene = self._build_chain()
        with pytest.raises(ValueError):
            scene.set_edge_style("bogus")

    def test_bad_app_edge_style_warns_and_falls_back_to_curved(
        self, qapp, restore_style
    ) -> None:
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        style.APP["edge_style"] = "bogus"
        with pytest.warns(UserWarning, match="bogus"):
            scene = GraphScene(GraphModel(Graph()))
        assert scene.edge_style == "curved"


@pytest.mark.gui
class TestGroupItemDetach:
    def test_detach_lets_the_old_card_be_collected(self, qapp) -> None:
        """Without detach(), a re-collapsed group's previous
        GroupCardItem would stay reachable from the member model's
        signal lists (a leak); _rebuild_group detaches it first, so
        the old item's only reference drops with the local variable
        and it is collected."""
        import gc

        import weakref

        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        class _Leaf(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        node_id = gmodel.add_node(_Leaf())
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [node_id], collapsed=True)
        card = scene.group_card(gid)
        assert card is not None
        ref = weakref.ref(card)
        del card

        gmodel.group_model(gid).collapsed = False  # expand: rebuild drops the card
        gc.collect()
        assert ref() is None


# -----------------------------------------------------------------------------
# feedback: the state machine, driven manually (no timers)
# -----------------------------------------------------------------------------


class TestFeedbackStateMachine:
    def test_begin_tick_complete(self):
        sm = FeedbackStateMachine()
        assert sm.tick(2.0) is None  # idle: no animation
        sm.begin(7)
        assert sm.active == 7
        assert sm.tick(2.0) == 2.0
        assert sm.tick(2.0) == 4.0
        assert sm.complete(7) is True  # flash
        assert sm.active is None
        assert sm.tick(2.0) is None

    def test_complete_of_inactive_node_is_ignored(self):
        sm = FeedbackStateMachine()
        sm.begin(7)
        assert sm.complete(8) is False
        assert sm.active == 7

    def test_fail_persists_until_dirtied(self):
        sm = FeedbackStateMachine()
        sm.begin(7)
        sm.fail(7)
        assert sm.active is None
        assert sm.is_error(7)
        assert sm.dirtied(7) is True  # re-dirty clears the red border
        assert not sm.is_error(7)
        assert sm.dirtied(7) is False  # idempotent

    def test_retry_begin_clears_error(self):
        sm = FeedbackStateMachine()
        sm.fail(7)
        sm.begin(7)  # next retry
        assert not sm.is_error(7)
        assert sm.active == 7

    def test_offset_resets_per_begin(self):
        sm = FeedbackStateMachine()
        sm.begin(1)
        sm.tick(5.0)
        sm.begin(2)
        assert sm.offset == 0.0


# -----------------------------------------------------------------------------
# Imports and QApplication-gated construction
# -----------------------------------------------------------------------------


class TestImports:
    def test_all_view_modules_import(self):
        from _pva.views import editors, menus, pane_docks, panes
        from _pva.views import viewport
        from _pva.views import (
            edge_item,
            node_item,
        )
        from _pva.views.canvas import feedback, group_item, plotter_item
        from _pva.views.canvas import scene

        assert hasattr(scene, "GraphScene") and hasattr(scene, "GraphView")
        assert hasattr(node_item, "NodeItem")
        assert hasattr(node_item, "PortDot")
        # PlotterItem / group items live in their own modules, split
        # out of node_item.py -- not re-exported (nothing outside
        # views/tests imports them from node_item).
        assert not hasattr(node_item, "PlotterItem")
        assert not hasattr(node_item, "GroupCardItem")
        assert hasattr(plotter_item, "PlotterItem")
        assert hasattr(group_item, "GroupCardItem")
        assert hasattr(group_item, "GroupBoxItem")
        assert hasattr(edge_item, "EdgeItem")
        assert not hasattr(edge_item, "ControlEdgeItem")
        assert hasattr(edge_item, "GhostEdge")
        assert hasattr(edge_item, "EdgeAnchor")
        assert hasattr(feedback, "EvaluationFeedback")
        assert hasattr(panes, "ParameterPane")
        assert hasattr(panes, "TerminalPane")
        assert hasattr(panes, "MetricsPane")
        assert hasattr(panes, "PaneHeader")
        assert hasattr(pane_docks, "PaneDocks")
        assert hasattr(editors, "EDITOR_BUILDERS")
        assert hasattr(editors, "make_editor")
        assert hasattr(viewport, "PlotViewport")
        assert hasattr(viewport, "QtPlot3d")
        assert hasattr(menus, "build_add_menu")
        assert hasattr(menus, "GroupsMenu")
        assert hasattr(menus, "FileMenu")
        assert hasattr(menus, "recent_entries")
        assert not hasattr(menus, "AnimationTransport")
        assert not hasattr(menus, "RECIPES")
        assert not hasattr(menus, "build_recipe_menu")

    @pytest.mark.gui
    def test_widget_construction_needs_qapplication(self, qapp):
        """Construct the widget layer only under a real (offscreen)
        QApplication -- see the ``qapp`` fixture (conftest.py)."""

        from PySide6.QtCore import Qt

        from _pva.base import Graph
        from _pva.base import Settings
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.feedback import EvaluationFeedback
        from _pva.views.canvas.scene import GraphScene, GraphView
        from _pva.views import (
            FileMenu,
            GroupsMenu,
            QuickAddPalette,
            SettingsDialog,
            build_add_menu,
        )
        from _pva.views import (
            MetricsPane,
            ParameterPane,
            TerminalPane,
        )

        model = GraphModel(Graph())
        scene = GraphScene(model)
        GraphView(scene)
        EvaluationFeedback(scene)
        ParameterPane()
        TerminalPane()
        MetricsPane()
        add_menu = build_add_menu(NODE_REGISTRY, lambda name: None)
        assert add_menu.title() == "Nodes"
        groups_menu = GroupsMenu()
        assert groups_menu.title() == "Groups"
        file_menu = FileMenu()
        assert file_menu.title() == "File"
        SettingsDialog(Settings())

        # The palette fills its list on construction, so this also
        # covers the ranking -> QListWidgetItem path.
        quick_add = QuickAddPalette(NODE_REGISTRY)
        assert quick_add.list.count()
        quick_add.filter.setText("gridvec")
        assert quick_add.list.count() == 1
        assert quick_add.list.item(0).data(Qt.ItemDataRole.UserRole) == ("GridVector")


# -----------------------------------------------------------------------------
# NodeItem: pure helpers and the nested payload box
# -----------------------------------------------------------------------------


class TestPayloadDim:
    """Headless: the stale-payload dimming rule (pure function)."""

    def test_clean_is_full_opacity(self):
        from _pva.views.canvas.node_item import payload_dim

        assert payload_dim("clean") == 1.0

    def test_non_clean_badges_dim_to_pending_opacity(self, restore_style):
        from _pva.views.canvas.node_item import payload_dim

        style.METRICS["pending_opacity"] = 0.4
        for badge in ("dirty", "evaluating", "pending", "error", "bogus"):
            assert payload_dim(badge) == pytest.approx(0.4)


class TestTooltipText:
    """Node/Plotter/group card tooltips are ``"<type> · id <n>"``
    (SCHEMA, Node representation) -- the plain string helper tests
    headless without a ``QGraphicsItem``; ``NodeItem`` / ``PlotterItem``
    / ``GroupCardItem`` / ``GroupBoxItem`` all call it from ``__init__``
    via ``setToolTip``."""

    def test_format(self):
        from _pva.views.canvas.node_item import tooltip_text

        assert tooltip_text("Slice", 7) == "Slice · id 7"

    def test_distinct_ids_distinct_text(self):
        from _pva.views.canvas.node_item import tooltip_text

        assert tooltip_text("Plot", 1) != tooltip_text("Plot", 2)


@pytest.mark.gui
class TestResolvedIconCache:
    """The type icon is resolved once per item (``self._icon`` at
    construction), not once per repaint."""

    def test_resolved_icon_is_cached_on_the_item(self, qapp, monkeypatch) -> None:
        """``type_icon`` (a registry lookup + a fresh qtawesome build)
        is called once at construction and never again across N
        simulated repaints, for a type whose icon resolves (a real
        registered type, under this test's live QApplication)."""
        import _pva.views.canvas.node_item as node_item_mod
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        node_cls = NODE_REGISTRY.get("Number").cls
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(node_cls())
        item = NodeItem(gmodel.node_model(nid))  # resolves _icon once here
        assert not item._icon.isNull()  # sanity: qtawesome did resolve

        calls = {"n": 0}

        def counting_type_icon(type_name, color=None):
            calls["n"] += 1
            return node_item_mod.QIcon()

        monkeypatch.setattr(node_item_mod, "type_icon", counting_type_icon)
        for _ in range(10):  # simulate N repaints
            assert item._resolved_icon("Number") is item._icon
        assert calls["n"] == 0

    def test_null_icon_is_re_resolved_lazily(self, qapp, monkeypatch) -> None:
        """A headless-null icon (constructed before qtawesome/a
        QApplication was ready) does not stick permanently -- a null
        cached icon triggers a fresh :func:`~_pva.views.style.type_icon`
        lookup on the next paint; a non-null cached icon does not."""
        from PySide6.QtGui import QIcon

        import _pva.views.canvas.node_item as node_item_mod
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _Stub(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        item = NodeItem(gmodel.node_model(nid))

        calls = {"n": 0}

        def counting_type_icon(type_name, color=None):
            calls["n"] += 1
            return QIcon()

        monkeypatch.setattr(node_item_mod, "type_icon", counting_type_icon)
        item._icon = QIcon()  # simulate a stuck-null construction-time icon
        item._resolved_icon("_Stub")
        item._resolved_icon("_Stub")
        assert calls["n"] == 2  # still null after each call -- re-tried both times

        # A genuinely non-null cached icon is not re-resolved.
        from PySide6.QtGui import QPixmap

        pixmap = QPixmap(1, 1)
        pixmap.fill()
        item._icon = QIcon(pixmap)
        assert not item._icon.isNull()
        monkeypatch.setattr(
            node_item_mod, "type_icon", lambda *_a: pytest.fail("should not resolve")
        )
        assert item._resolved_icon("_Stub") is item._icon


@pytest.mark.gui
class TestNodeItemPayload:
    @staticmethod
    def _make_node_item():
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_StubSource())
        return NodeItem(gmodel.node_model(nid))

    def test_grid_summary_creates_boxes_and_grows_expanded_height(self, qapp) -> None:

        item = self._make_node_item()
        collapsed_height = item._height()
        assert item.payload is None

        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            variant="scalar",
            free_axes=("r", "theta", "phi"),
            nbytes=128,
            components=(
                ComponentSummary("values", "value", (4, 3, 2), "float64", "G"),
                ComponentSummary("scale_r", "scale", (4,), "float64", ""),
                ComponentSummary("scale_theta", "scale", (3,), "float64", ""),
                ComponentSummary("scale_phi", "scale", (2,), "float64", ""),
            ),
        )
        item.set_payload(summary)
        assert item.payload is summary
        assert item.expanded is False  # nesting stays behind the toggle
        # The toggle strip is always reserved -- a payload's arrival
        # never resizes a collapsed card, only the box/gap wait for
        # expansion.
        collapsed_with_payload = item._height()
        assert collapsed_with_payload == pytest.approx(collapsed_height)

        item.set_expanded(True)
        assert item.expanded is True
        assert set(item._boxes) == {
            "values",
            "scale_r",
            "scale_theta",
            "scale_phi",
        }
        # component_ports() is not public API; the mini ports are reached
        # via the boxes directly.
        assert len({box.port for box in item._boxes.values()}) == 4
        box = item._boxes["scale_r"]
        assert item.component_anchor("scale_r") == box.anchor()
        assert item.component_anchor(None) == item.output_anchor()

        expected_box_h = (
            style.METRICS["payload_header_h"]
            + 4 * (style.METRICS["component_h"] + style.METRICS["component_gap"])
            + 2 * style.METRICS["payload_inset"]
        )
        expected_growth = 2 * style.METRICS["payload_gap"] + expected_box_h
        assert item._height() == pytest.approx(collapsed_with_payload + expected_growth)

        # Collapsing re-anchors component edges to the node body.
        item.set_expanded(False)
        assert item.component_anchor("scale_r") == item.output_anchor()
        assert item._boxes == {}
        assert item._height() == pytest.approx(collapsed_with_payload)

    def test_primitive_summary_is_expandable_with_no_mini_ports(self, qapp) -> None:

        item = self._make_node_item()
        summary = PayloadSummary(
            kind="array",
            caption="array",
            shape=(6,),
            dtype="float64",
            unit="G",
            nbytes=48,
        )
        item.set_payload(summary)
        assert item.payload is summary

        item.set_expanded(True)
        assert item.expanded is True
        assert item._boxes == {}

        expected = (
            style.METRICS["payload_header_h"] + 2 * style.METRICS["payload_inset"]
        )
        assert item._payload_area_h() == pytest.approx(
            2 * style.METRICS["payload_gap"] + expected
        )

    def test_stale_payload_boxes_dim_on_state_change(self, qapp) -> None:
        """A non-clean node's nested component boxes dim to
        pending_opacity and restore to full opacity on clean."""
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        # Keep the GraphModel referenced: it owns the NodeModel whose
        # stateChanged signal this test drives (the shared helper lets
        # it fall out of scope, which is fine for geometry-only tests).
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_StubSource())
        item = NodeItem(gmodel.node_model(nid))
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(ComponentSummary("values", "value", (2,), "float64", ""),),
        )
        item.set_payload(summary)
        item.set_expanded(True)
        box = item._boxes["values"]
        # The stub node has never evaluated -> badge is not clean.
        assert item.model.badge != "clean"
        assert box.opacity() == pytest.approx(style.METRICS["pending_opacity"])

        item.model.base.mark_clean()
        item.model.refresh_state()
        assert box.opacity() == pytest.approx(1.0)

        item.model.base.mark_dirty()
        item.model.refresh_state()
        assert box.opacity() == pytest.approx(style.METRICS["pending_opacity"])


class _FakeMouseEvent:
    """A minimal duck-typed stand-in for ``QGraphicsSceneMouseEvent``
    (``.pos()`` / ``.accept()`` / ``.button()`` -- all
    :meth:`NodeItem.mousePressEvent` /
    :meth:`~_pva.views.canvas.node_item.ComponentBoxItem.
    mousePressEvent` read on the paths that never reach the real Qt
    base class). ``button`` defaults to the left button -- the only
    button every plain click test needs."""

    def __init__(self, pos, button=None):
        from PySide6.QtCore import Qt as _Qt

        self._pos = pos
        self._button = button if button is not None else _Qt.MouseButton.LeftButton
        self.accepted = False

    def pos(self):
        return self._pos

    def button(self):
        return self._button

    def accept(self) -> None:
        self.accepted = True

    def ignore(self) -> None:
        self.accepted = False


@pytest.mark.gui
class TestToggleChevron:
    """The payload chevron sits in a toggle strip below the port
    body, above the payload box."""

    @staticmethod
    def _make_expandable_item():
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_StubSource())
        item = NodeItem(gmodel.node_model(nid))
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(
                ComponentSummary("a", "value", (2,), "float64", ""),
                ComponentSummary("b", "value", (3,), "float64", ""),
            ),
        )
        item.set_payload(summary)
        return item

    def test_toggle_strip_spans_the_full_card_width(self, qapp) -> None:
        item = self._make_expandable_item()
        strip = item._toggle_rect()
        assert strip.left() == pytest.approx(0.0)
        assert strip.width() == pytest.approx(style.METRICS["node_width"])
        assert strip.height() == pytest.approx(style.METRICS["toggle_h"])
        assert strip.top() == pytest.approx(style.METRICS["title_h"] + item._body_h())

    def test_chevron_centred_in_the_toggle_strip(self, qapp) -> None:
        item = self._make_expandable_item()
        strip = item._toggle_rect()
        chevron = item._chevron_rect()
        assert chevron.center().x() == pytest.approx(strip.center().x())
        assert chevron.center().y() == pytest.approx(strip.center().y())
        assert chevron.width() == pytest.approx(style.METRICS["chevron_size"])

    def test_toggle_strip_press_toggles_expansion(self, qapp) -> None:
        item = self._make_expandable_item()
        assert item.expanded is False
        event = _FakeMouseEvent(item._toggle_rect().center())
        item.mousePressEvent(event)
        assert event.accepted is True
        assert item.expanded is True
        event2 = _FakeMouseEvent(item._toggle_rect().center())
        item.mousePressEvent(event2)
        assert item.expanded is False

    def test_component_positions_step_by_component_offset(self, qapp) -> None:
        from _pva.views.canvas.card_layout import component_offset

        item = self._make_expandable_item()
        item.set_expanded(True)
        box_rect = item._payload_box_rect()
        origin_y = box_rect.top() + style.METRICS["payload_inset"]
        x = box_rect.left() + style.METRICS["payload_inset"]
        for i, name in enumerate(("a", "b")):
            box = item._boxes[name]
            assert box.pos().x() == pytest.approx(x)
            assert box.pos().y() == pytest.approx(
                origin_y + component_offset(i, style.METRICS)
            )


@pytest.mark.gui
class TestComponentSelectionAndTableIcon:
    """Row/header selection and the table icon (SCHEMA § Node
    representation -- the table icon pop-out)."""

    @staticmethod
    def _make_scene_and_item(summary):
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_StubSource())
        scene = GraphScene(gmodel)
        item = scene.node_item(nid)
        item.set_payload(summary)
        item.set_expanded(True)
        return scene, item

    def test_component_click_selects_shows_icon_second_click_deselects(
        self, qapp
    ) -> None:
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(
                ComponentSummary("a", "value", (2,), "float64", ""),
                ComponentSummary("b", "value", (3,), "float64", ""),
            ),
        )
        _scene, item = self._make_scene_and_item(summary)
        box = item._boxes["a"]
        assert item._table_icon.isVisible() is False

        box.mousePressEvent(_FakeMouseEvent(box.boundingRect().topLeft()))
        assert item.selected_component == "a"
        assert box.selected is True
        assert item.isSelected() is True
        assert item._table_icon.isVisible() is True
        size = style.METRICS["table_icon_size"]
        assert item._table_icon.pos().x() == pytest.approx(box.pos().x() - size / 2)
        assert item._table_icon.pos().y() == pytest.approx(box.pos().y() - size / 2)

        box.mousePressEvent(_FakeMouseEvent(box.boundingRect().topLeft()))
        assert item.selected_component is None
        assert box.selected is False
        assert item._table_icon.isVisible() is False

    def test_table_icon_click_emits_and_scene_relays(self, qapp) -> None:
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(ComponentSummary("a", "value", (2,), "float64", ""),),
        )
        scene, item = self._make_scene_and_item(summary)
        box = item._boxes["a"]
        box.mousePressEvent(_FakeMouseEvent(box.boundingRect().topLeft()))
        assert item.selected_component == "a"

        received = []
        scene.tableRequested.connect(lambda nid, name: received.append((nid, name)))
        item._table_icon.mousePressEvent(
            _FakeMouseEvent(item._table_icon.boundingRect().topLeft())
        )
        assert received == [(item.node_id, "a")]

    def test_set_payload_dropping_the_selected_name_clears_selection(
        self, qapp
    ) -> None:
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(ComponentSummary("a", "value", (2,), "float64", ""),),
        )
        _scene, item = self._make_scene_and_item(summary)
        box = item._boxes["a"]
        box.mousePressEvent(_FakeMouseEvent(box.boundingRect().topLeft()))
        assert item.selected_component == "a"

        other = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(ComponentSummary("b", "value", (2,), "float64", ""),),
        )
        item.set_payload(other)
        item.set_expanded(True)
        assert item.selected_component is None
        assert item._table_icon.isVisible() is False

    def test_set_payload_none_clears_selection(self, qapp) -> None:
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(ComponentSummary("a", "value", (2,), "float64", ""),),
        )
        _scene, item = self._make_scene_and_item(summary)
        box = item._boxes["a"]
        box.mousePressEvent(_FakeMouseEvent(box.boundingRect().topLeft()))
        assert item.selected_component == "a"

        item.set_payload(None)
        assert item.selected_component is None
        assert item._table_icon.isVisible() is False

    def test_primitive_header_click_selects_blank_and_shows_icon(self, qapp) -> None:
        summary = PayloadSummary(
            kind="array", caption="array", shape=(4,), dtype="float64", unit="G"
        )
        _scene, item = self._make_scene_and_item(summary)
        header = item._payload_header_rect()
        event = _FakeMouseEvent(header.center())
        item.mousePressEvent(event)
        assert event.accepted is True
        assert item.selected_component == ""
        assert item._table_icon.isVisible() is True
        anchor = header.topLeft()
        size = style.METRICS["table_icon_size"]
        assert item._table_icon.pos().x() == pytest.approx(anchor.x() - size / 2)
        assert item._table_icon.pos().y() == pytest.approx(anchor.y() - size / 2)


class TestFilesetPayloadCurrency:
    """A fileset generator handle's summary renders one component dot per
    quantity, accented as a generator (not a dataset) --
    ``_PAYLOAD_CURRENCY``/``_component_caption``."""

    def test_fileset_currency_is_generator(self):
        from _pva.views.canvas.node_item import _PAYLOAD_CURRENCY

        assert _PAYLOAD_CURRENCY["fileset"] == "generator"

    def test_time_currency_is_primitive(self):
        from _pva.views.canvas.node_item import _PAYLOAD_CURRENCY

        assert _PAYLOAD_CURRENCY["time"] == "primitive"

    def test_component_caption_prefers_the_summarys_own_caption(self):
        from _pva.views.canvas.node_item import _component_caption

        comp = ComponentSummary(
            "br", "file", (3,), "path", "", caption="br{seq:06d}.h5"
        )
        assert _component_caption(comp) == "br{seq:06d}.h5"

    def test_component_caption_falls_back_to_shape_and_unit(self):
        from _pva.views.canvas.node_item import _component_caption

        comp = ComponentSummary("values", "value", (2,), "float64", "G")
        assert _component_caption(comp) == "(2,) · G"

    @pytest.mark.gui
    def test_one_component_box_per_quantity(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _StubGenerator(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("generator", "reader")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_StubGenerator())
        item = NodeItem(gmodel.node_model(nid))
        summary = PayloadSummary(
            kind="fileset",
            caption="files · 3 steps · 2 quantities",
            components=(
                ComponentSummary(
                    "br", "file", (3,), "path", "", caption="br{seq:06d}.h5"
                ),
                ComponentSummary(
                    "bt", "file", (3,), "path", "", caption="bt{seq:06d}.h5"
                ),
            ),
        )
        item.set_payload(summary)
        item.set_expanded(True)
        assert set(item._boxes) == {"br", "bt"}


class TestSpacecraftPayloadCurrency:
    """The merged Spacecraft generator: one ``ephemeris`` dot plus one per
    selected quantity, accented as a generator (not a dataset) -- same
    rendering path as a fileset handle."""

    def test_spacecraft_currency_is_generator(self):
        from _pva.views.canvas.node_item import _PAYLOAD_CURRENCY

        assert _PAYLOAD_CURRENCY["spacecraft"] == "generator"

    @pytest.mark.gui
    def test_one_component_box_per_quantity_plus_ephemeris(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _StubGenerator(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("generator", "spacecraft")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_StubGenerator())
        item = NodeItem(gmodel.node_model(nid))
        summary = PayloadSummary(
            kind="spacecraft",
            caption="psp · all · 1 quantities",
            components=(
                ComponentSummary(
                    "ephemeris",
                    "series",
                    (),
                    "float64",
                    "R_sun, rad, rad",
                    caption="r, t, p + time",
                ),
                ComponentSummary("br", "series", (), "float64", "G", caption="br"),
            ),
        )
        item.set_payload(summary)
        item.set_expanded(True)
        assert set(item._boxes) == {"ephemeris", "br"}


# -----------------------------------------------------------------------------
# Parameter ports: opt-in catalog ports, always-visible once exposed
# (SCHEMA § parameter ports)
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestCatalogPortRebuild:
    @staticmethod
    def _make_item(gmodel=None):
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _DriveTargetNode(FunctionNode):
            """No explicit ports at all -- "n" (a plain FLOAT) is
            catalog-eligible, unexposed by default."""

            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("n", ParamKind.FLOAT, 1.0)])

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gm = gmodel if gmodel is not None else GraphModel(Graph())
        nid = gm.add_node(_DriveTargetNode())
        return gm, nid, NodeItem(gm.node_model(nid))

    def test_unexposed_port_absent(self, qapp) -> None:
        gm, nid, item = self._make_item()
        assert "n" not in item.in_ports
        # Zero inputs -- the output (on "right" by default) is the
        # sole occupant, so the busiest side count is 1, not 0.
        assert item._busiest_side_count() == 1

    def test_exposing_adds_a_present_visible_optional_dot(self, qapp) -> None:
        gm, nid, item = self._make_item()

        assert gm.set_port_exposed(nid, "n", True) is True

        assert "n" in item.in_ports
        dot = item.in_ports["n"]
        assert dot.isVisible() is True
        assert dot.optional is True  # hollow ring

    def test_exposing_enough_ports_grows_the_body_height(self, qapp) -> None:
        # A single exposed input, on the empty "left" side, does not
        # by itself outgrow the lone "right"-side output (max(1, 1) ==
        # 1) -- exposing a second catalog port does (max(2, 1) == 2),
        # which is what actually resizes the card (SCHEMA § parameter
        # ports).
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _TwoParamNode(FunctionNode):
            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    [
                        Parameter("n", ParamKind.FLOAT, 1.0),
                        Parameter("m", ParamKind.FLOAT, 1.0),
                    ]
                )

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gm = GraphModel(Graph())
        nid = gm.add_node(_TwoParamNode())
        item = NodeItem(gm.node_model(nid))
        height_before = item._height()

        gm.set_port_exposed(nid, "n", True)
        gm.set_port_exposed(nid, "m", True)

        assert item._height() > height_before

    def test_unexposing_removes_the_dot(self, qapp) -> None:
        gm, nid, item = self._make_item()
        gm.set_port_exposed(nid, "n", True)

        assert gm.set_port_exposed(nid, "n", False) is True

        assert "n" not in item.in_ports

    def test_rebuild_emits_expanded_changed_exactly_once(self, qapp) -> None:
        gm, nid, item = self._make_item()
        seen: list[tuple[int, bool]] = []
        item.expandedChanged.connect(lambda i, exp: seen.append((i, exp)))

        gm.set_port_exposed(nid, "n", True)
        assert seen == [(item.node_id, False)]

        seen.clear()
        gm.set_port_exposed(nid, "n", False)
        assert seen == [(item.node_id, False)]

    def test_no_op_toggle_rebuilds_nothing(self, qapp) -> None:
        gm, nid, item = self._make_item()
        seen: list[tuple[int, bool]] = []
        item.expandedChanged.connect(lambda i, exp: seen.append((i, exp)))
        assert gm.set_port_exposed(nid, "n", False) is False  # already unexposed
        assert seen == []

    def test_expandable_is_false_without_a_payload_even_once_exposed(
        self, qapp
    ) -> None:
        gm, nid, item = self._make_item()
        assert item.payload is None
        assert item.expandable is False  # payload boxes only

        gm.set_port_exposed(nid, "n", True)
        assert item.expandable is False  # exposing a port is not a payload

        item.set_expanded(True)  # no-op: set_expanded gates on expandable
        assert item.expanded is False

    def test_input_anchor_present_and_absent(self, qapp) -> None:
        from PySide6.QtCore import QPointF

        from _pva.views.canvas.card_layout import port_positions
        from _pva.views.style import METRICS as _M

        gm, nid, item = self._make_item()
        assert "n" not in item.in_ports
        positions, _out = port_positions(
            1,
            item.model.input_side,
            item.model.output_side,
            item._body_h(),
            item._height(),
            _M,
        )
        expected = item.mapToScene(QPointF(*positions[0]))
        assert item.input_anchor("n") == expected  # absent: body midpoint fallback

        gm.set_port_exposed(nid, "n", True)
        assert item.input_anchor("n") == item.in_ports["n"].anchor()


@pytest.mark.gui
class TestCacheToggle:
    @staticmethod
    def _make_item(node=None):
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("primitive", "array")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(node if node is not None else _StubSource())
        return NodeItem(gmodel.node_model(nid))

    def test_toggle_and_mark_rects_lie_in_the_title_band_right_of_the_badge(
        self, qapp
    ) -> None:
        item = self._make_item()
        badge = item._badge_rect()
        toggle = item._cache_toggle_rect()
        mark = item._cache_mark_rect()
        for rect in (toggle, mark):
            assert rect.top() >= 0.0
            assert rect.bottom() <= style.METRICS["title_h"]
        assert mark.left() >= badge.right()
        assert mark.right() <= toggle.left()

    def test_press_inside_toggle_rect_emits_and_accepts(self, qapp) -> None:
        item = self._make_item()
        received: list[tuple[int, bool]] = []
        item.cacheToggled.connect(lambda nid, on: received.append((nid, on)))
        event = _FakeMouseEvent(item._cache_toggle_rect().center())
        item.mousePressEvent(event)
        assert event.accepted is True
        assert received == [(item.node_id, True)]

    def test_press_on_pinned_node_accepts_but_emits_nothing(self, qapp) -> None:
        import numpy as np

        from _pva.base import Array
        from _pva.base.nodes.snapshot import SnapshotNode

        item = self._make_item(SnapshotNode(Array(np.arange(3.0))))
        assert item.model.cache_pinned is True
        received: list[tuple[int, bool]] = []
        item.cacheToggled.connect(lambda nid, on: received.append((nid, on)))
        event = _FakeMouseEvent(item._cache_toggle_rect().center())
        item.mousePressEvent(event)
        assert event.accepted is True
        assert received == []

    def test_toggle_strip_press_still_toggles_expansion(self, qapp) -> None:
        """The cache-toggle branch sits ahead of the toggle-strip
        branch in ``mousePressEvent`` -- existing toggle-strip/selection
        behavior (``TestToggleChevron``) is unaffected."""
        item = TestToggleChevron._make_expandable_item()
        assert item.expanded is False
        event = _FakeMouseEvent(item._toggle_rect().center())
        item.mousePressEvent(event)
        assert event.accepted is True
        assert item.expanded is True


# -----------------------------------------------------------------------------
# PlotterItem (SCHEMA § Plotter): circular card geometry
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestPlotterItem:
    @staticmethod
    def _make_item():
        from _pva.base import Graph
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.plotter_item import PlotterItem

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(XYZPlotterNode())
        return PlotterItem(gmodel.node_model(nid))

    def test_is_a_node_item_subclass(self, qapp) -> None:
        from _pva.views.canvas.node_item import NodeItem
        from _pva.views.canvas.plotter_item import PlotterItem

        assert issubclass(PlotterItem, NodeItem)

    def test_bounding_rect_is_square_by_the_plotter_diameter(self, qapp) -> None:
        """The halo is the larger of ``bound_halo`` and the painted
        card shadow's margin (``style.shadow_margin()``) -- the shadow
        dominates under the shipped defaults."""
        item = self._make_item()
        d = style.METRICS["plotter_diameter"]
        halo = max(style.METRICS["bound_halo"], style.shadow_margin())
        rect = item.boundingRect()
        assert rect.width() == pytest.approx(d + 2 * halo)
        assert rect.height() == pytest.approx(d + 2 * halo)

    def test_scene_port_sits_at_nine_oclock(self, qapp) -> None:
        item = self._make_item()
        d = style.METRICS["plotter_diameter"]
        dot = item.in_ports["scene"]
        assert dot.pos().x() == pytest.approx(0.0)
        assert dot.pos().y() == pytest.approx(d / 2)

    def test_no_event_dots(self, qapp) -> None:
        # A single plain `events` output dot serves every event kind, not
        # three separate event dots.
        item = self._make_item()
        assert not hasattr(item, "_event_dots")

    def test_plotter_item_has_events_output_dot_and_no_plus(self, qapp) -> None:
        """A plain ``events`` output dot (role ``'output'``) sits at 3
        o'clock; there is no separate "+" dot."""
        item = self._make_item()
        d = style.METRICS["plotter_diameter"]
        assert not hasattr(item, "plus_dot")
        assert item.out_port is not None
        assert item.out_port.role == "output"
        assert item.out_port.name == "events"
        assert item.out_port.pos().x() == pytest.approx(d)
        assert item.out_port.pos().y() == pytest.approx(d / 2)

    def test_event_anchor_same_dot_for_every_name(self, qapp) -> None:
        item = self._make_item()
        anchor = item.out_port.anchor()
        for name in ("pick_point", "pick_mesh", "camera", "unknown"):
            assert item.event_anchor(name) == anchor

    def test_no_expand_affordance(self, qapp) -> None:
        item = self._make_item()
        assert item.payload is None  # never expandable: no nested payload box

    def test_no_cache_toggle(self, qapp) -> None:
        """A Plotter's cache is viewport-managed -- neither the radio
        nor the cache dot applies."""
        item = self._make_item()
        assert item._cache_toggle_rect().isEmpty()

    def test_holder_type_renders_as_a_plain_node_item_not_plotter_item(
        self, qapp
    ) -> None:
        """``_ITEM_FACTORY`` keys by type name, so a Pick Point holder
        (family ``'plotter'``, same as the Plotter leaves) renders as an
        ordinary rectangular ``NodeItem``."""
        from _pva.base import Graph
        from _pva.base.nodes.holders import PickPointHolder
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem
        from _pva.views.canvas.plotter_item import PlotterItem
        from _pva.views.canvas.scene import _ITEM_FACTORY

        # Both registered Plotter leaves render as the circular
        # PlotterItem.
        assert _ITEM_FACTORY.get("XYZ Plotter") is PlotterItem
        assert _ITEM_FACTORY.get("RTP Plotter") is PlotterItem
        assert _ITEM_FACTORY.get("Pick Point") is None
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PickPointHolder())
        item_cls = _ITEM_FACTORY.get(
            type(gmodel.node_model(nid).base).type_name, NodeItem
        )
        assert item_cls is NodeItem
        item = item_cls(gmodel.node_model(nid))
        assert not isinstance(item, PlotterItem)

    def test_drag_from_plotter_dot_to_holder_emits_connect_with_none_src_port(
        self, qapp
    ) -> None:
        """A press on the events dot starts an ordinary ghost (role
        ``'output'``, not ``'events'``); the dropped connect request
        carries ``src_port=None`` -- resolution happens at connect time
        (``resolve_event_edge``), not in the view."""
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        from _pva.base import Graph
        from _pva.base.nodes.holders import PickPointHolder
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        plotter_id = gmodel.add_node(XYZPlotterNode())
        holder_id = gmodel.add_node(PickPointHolder())
        scene = GraphScene(gmodel)
        out_port = scene.node_item(plotter_id).out_port

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(out_port.scenePos())
        press.setButton(Qt.MouseButton.LeftButton)
        press.setButtons(Qt.MouseButton.LeftButton)
        scene.mousePressEvent(press)
        assert scene._ghost is not None  # an ordinary ghost, not a menu

        holder_dot = scene.node_item(holder_id).in_ports["event"]
        seen: list[tuple[int, int, str, object, object]] = []
        scene.connectRequested.connect(lambda *args: seen.append(args))
        release = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMouseRelease)
        release.setScenePos(holder_dot.scenePos())
        release.setButton(Qt.MouseButton.LeftButton)
        release.setButtons(Qt.MouseButton.LeftButton)
        scene.mouseReleaseEvent(release)

        assert seen == [(plotter_id, holder_id, "event", None, None)]

    def test_plotter_context_menu_lists_add_holder_actions(self, qapp) -> None:
        """Right-clicking a lone-selected Plotter builds an Actions menu
        (via ``build_actions_menu``) with the three "Add <type>" entries
        prepended."""
        from _pva.base.nodes.holders import HOLDER_TYPES
        from _pva.views.menus import build_actions_menu, action_enablement

        enablement = action_enablement(1, False)
        menu = build_actions_menu(
            enablement,
            lambda key: None,
            None,
            holder_types=HOLDER_TYPES,
            on_holder=lambda name: None,
        )
        labels = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert labels[:3] == [f"Add {name}" for name in HOLDER_TYPES]


@pytest.mark.gui
class TestNodeItemDragSignals:
    """``NodeItem``'s own ``dragStarted`` / ``dragEnded`` pair drives the
    scene's move-coalescing hook (a plain click never begins a drag
    *entry* -- only a following ``moved`` would -- but the item-level
    signals fire regardless, exactly the contract the scene's
    ``_begin_drag``/``_end_drag`` rely on)."""

    def test_press_and_release_emit_drag_started_and_ended(self, qapp) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        node_id = gmodel.add_node(_StubSource())
        scene = GraphScene(gmodel)
        item = scene.node_item(node_id)
        center = item.sceneBoundingRect().center()

        started: list[int] = []
        ended: list[object] = []
        item.dragStarted.connect(started.append)
        item.dragEnded.connect(lambda: ended.append(None))

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(center)
        press.setButton(Qt.MouseButton.LeftButton)
        press.setButtons(Qt.MouseButton.LeftButton)
        scene.mousePressEvent(press)
        assert started == [node_id]
        assert ended == []

        release = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMouseRelease)
        release.setScenePos(center)
        release.setButton(Qt.MouseButton.LeftButton)
        release.setButtons(Qt.MouseButton.LeftButton)
        scene.mouseReleaseEvent(release)
        assert len(ended) == 1

    def test_scene_coalesces_press_move_release_into_one_drag(self, qapp) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        node_id = gmodel.add_node(_StubSource())
        scene = GraphScene(gmodel)
        item = scene.node_item(node_id)
        center = item.sceneBoundingRect().center()

        drag_started: list[tuple[int, ...]] = []
        drag_moved: list[object] = []
        drag_ended: list[object] = []
        scene.dragStarted.connect(drag_started.append)
        scene.dragMoved.connect(lambda: drag_moved.append(None))
        scene.dragEnded.connect(lambda: drag_ended.append(None))

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(center)
        press.setButton(Qt.MouseButton.LeftButton)
        press.setButtons(Qt.MouseButton.LeftButton)
        scene.mousePressEvent(press)
        assert drag_started == [(node_id,)]

        # Two position changes within the same drag: only one dragMoved.
        item.model.set_position(*[c + 1.0 for c in item.model.position])
        item.model.set_position(*[c + 1.0 for c in item.model.position])
        assert len(drag_moved) == 1

        release = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMouseRelease)
        release.setScenePos(center)
        release.setButton(Qt.MouseButton.LeftButton)
        release.setButtons(Qt.MouseButton.LeftButton)
        scene.mouseReleaseEvent(release)
        assert len(drag_ended) == 1


@pytest.mark.gui
class TestGroupCardDragSignals:
    """A collapsed ``GroupCardItem`` drag records too -- its own
    ``dragStarted``/``dragEnded`` route through the same scene-level
    move-coalescing path as ``NodeItem``."""

    @staticmethod
    def _build():
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        a_id = gmodel.add_node(_StubSource())
        b_id = gmodel.add_node(_StubSource())
        scene = GraphScene(gmodel)
        group_id = gmodel.add_group("G", [a_id, b_id], collapsed=True)
        return scene, gmodel, group_id, a_id, b_id

    def test_card_press_and_release_emit_drag_started_and_ended(self, qapp) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        scene, _gmodel, group_id, *_members = self._build()
        card = scene.group_card(group_id)
        assert card is not None
        center = card.sceneBoundingRect().center()

        started: list[int] = []
        ended: list[object] = []
        card.dragStarted.connect(started.append)
        card.dragEnded.connect(lambda: ended.append(None))

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(center)
        press.setButton(Qt.MouseButton.LeftButton)
        press.setButtons(Qt.MouseButton.LeftButton)
        scene.mousePressEvent(press)
        assert started == [group_id]

        release = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMouseRelease)
        release.setScenePos(center)
        release.setButton(Qt.MouseButton.LeftButton)
        release.setButtons(Qt.MouseButton.LeftButton)
        scene.mouseReleaseEvent(release)
        assert len(ended) == 1

    def test_card_drag_is_one_entry_and_restores_every_member(self, qapp) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        scene, gmodel, group_id, a_id, b_id = self._build()
        card = scene.group_card(group_id)
        assert card is not None
        center = card.sceneBoundingRect().center()
        starts = {nid: gmodel.node_model(nid).position for nid in (a_id, b_id)}

        drag_started: list[tuple[int, ...]] = []
        drag_moved: list[object] = []
        drag_ended: list[object] = []
        scene.dragStarted.connect(drag_started.append)
        scene.dragMoved.connect(lambda: drag_moved.append(None))
        scene.dragEnded.connect(lambda: drag_ended.append(None))

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(center)
        press.setButton(Qt.MouseButton.LeftButton)
        press.setButtons(Qt.MouseButton.LeftButton)
        scene.mousePressEvent(press)
        assert drag_started == [tuple(sorted((a_id, b_id)))]

        # Simulate the drag itself: shift the card, which shifts every
        # member (GroupCardItem.itemChange) -- only one dragMoved, even
        # though several members' positions change one after another.
        card.setPos(card.pos().x() + 20.0, card.pos().y() + 20.0)
        assert len(drag_moved) == 1

        release = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMouseRelease)
        release.setScenePos(center)
        release.setButton(Qt.MouseButton.LeftButton)
        release.setButtons(Qt.MouseButton.LeftButton)
        scene.mouseReleaseEvent(release)
        assert len(drag_ended) == 1

        # The members actually moved (sanity: the card drag really did
        # shift them) -- the undo-restores-them-all path itself is
        # covered headlessly in tests/test_history.py.
        for nid, start in starts.items():
            assert gmodel.node_model(nid).position != start


# -----------------------------------------------------------------------------
# GroupCardItem (SCHEMA, "Groups"): proxy dots, display_item, card drag
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestGroupCardItem:
    @staticmethod
    def _build():
        """A -> B -> C, with A/B grouped and collapsed; C stays outside.

        A's input is unconnected (a boundary input); B's output feeds
        C, external to the group (a boundary output).
        """
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _A(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        class _B(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        class _C(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind | None:
                return None

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        a_id = gmodel.add_node(_A())
        b_id = gmodel.add_node(_B())
        c_id = gmodel.add_node(_C())
        gmodel.connect(a_id, b_id, "x")
        gmodel.connect(b_id, c_id, "x")
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [a_id, b_id], collapsed=True)
        return scene, gmodel, gid, a_id, b_id, c_id

    def test_proxy_dots_carry_member_ids(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        card = scene.group_card(gid)
        assert card is not None
        (in_key,) = card.in_dots
        assert in_key == (a_id, "x")
        assert card.in_dots[in_key].node_id == a_id
        (out_key,) = card.out_dots
        assert out_key == (b_id, None)
        assert card.out_dots[out_key].node_id == b_id

    def test_display_item_returns_proxy_for_hidden_members(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        proxy_a = scene.display_item(a_id)
        proxy_b = scene.display_item(b_id)
        assert proxy_a is not None and proxy_a.node_id == a_id
        assert proxy_b is not None and proxy_b.node_id == b_id
        # C stays an ordinary, visible NodeItem.
        assert scene.display_item(c_id) is scene.node_item(c_id)

    def test_card_drag_shifts_members(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        card = scene.group_card(gid)
        a_before = gmodel.node_model(a_id).position
        b_before = gmodel.node_model(b_id).position
        card.setPos(card.x() + 40.0, card.y() + 25.0)
        a_after = gmodel.node_model(a_id).position
        b_after = gmodel.node_model(b_id).position
        assert a_after == (a_before[0] + 40.0, a_before[1] + 25.0)
        assert b_after == (b_before[0] + 40.0, b_before[1] + 25.0)

    def test_input_dots_includes_card_dots(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        card = scene.group_card(gid)
        dots = scene._input_dots()
        assert card.in_dots[(a_id, "x")] in dots
        # The hidden members' own (now invisible) NodeItem dots are not
        # double-counted.
        assert scene.node_item(a_id).in_ports["x"] not in dots

    def test_expanding_removes_the_card(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        assert scene.group_card(gid) is not None
        gmodel.group_model(gid).collapsed = False
        assert scene.group_card(gid) is None
        assert scene.group_box(gid) is not None
        assert scene.node_item(a_id).isVisible()
        assert scene.node_item(b_id).isVisible()

    def test_group_card_single_events_dot_for_plotter_member(self, qapp) -> None:
        """A collapsed group card draws exactly one ``events`` dot per
        Plotter member, even when two of its events (here
        ``pick_point`` and ``pick_mesh``) each have a consumer outside
        the group -- both keys resolve to the same dot / anchor."""
        from _pva.base import Graph
        from _pva.base.nodes.holders import PickMeshHolder, PickPointHolder
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        plotter_id = gmodel.add_node(XYZPlotterNode())
        point_id = gmodel.add_node(PickPointHolder())
        mesh_id = gmodel.add_node(PickMeshHolder())
        gmodel.connect(plotter_id, point_id, "event", src_port="pick_point")
        gmodel.connect(plotter_id, mesh_id, "event", src_port="pick_mesh")
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [plotter_id], collapsed=True)

        card = scene.group_card(gid)
        assert card is not None
        assert set(card.out_dots) == {
            (plotter_id, "pick_point"),
            (plotter_id, "pick_mesh"),
        }
        point_dot = card.out_dots[(plotter_id, "pick_point")]
        mesh_dot = card.out_dots[(plotter_id, "pick_mesh")]
        assert point_dot is mesh_dot  # one dot, not one per event name

        proxy = scene.display_item(plotter_id)
        assert proxy is not None
        assert proxy.event_anchor("pick_point") == proxy.event_anchor("pick_mesh")

    def test_sides_change_rebuilds_card_dots_and_reanchors_edges(self, qapp) -> None:
        """A group's own ``portSidesChanged`` rebuilds every card/box
        (``GraphScene._wire_group_model``) -- the fresh card's dots move
        to the new sides, and edges through it re-anchor."""
        scene, gmodel, gid, a_id, b_id, c_id = self._build()

        gmodel.group_model(gid).set_port_sides("top", "bottom")

        card = scene.group_card(gid)
        assert card is not None
        assert card.input_side == "top"
        assert card.output_side == "bottom"
        in_dot = card.in_dots[(a_id, "x")]
        out_dot = card.out_dots[(b_id, None)]
        assert in_dot.pos().y() == 0.0
        assert out_dot.pos().y() == card._layout.height

        proxy_a = scene.display_item(a_id)
        assert proxy_a is not None
        normal = proxy_a.input_normal("x")
        assert (normal.x(), normal.y()) == (0.0, -1.0)

        # The external b -> c edge re-anchors at the card's new output dot.
        (edge,) = [e for e in scene._edges_by_node[b_id] if e.edge.dst == c_id]
        expected = out_dot.anchor()
        start = edge.path().pointAtPercent(0.0)
        assert start.x() == pytest.approx(expected.x(), abs=1.0)
        assert start.y() == pytest.approx(expected.y(), abs=1.0)

    def test_group_frame_origin_card_then_box_then_none(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        card = scene.group_card(gid)
        assert card is not None
        assert scene.group_frame_origin(gid) == (card.x(), card.y())

        gmodel.group_model(gid).collapsed = False
        box = scene.group_box(gid)
        assert box is not None
        assert scene.group_frame_origin(gid) == (box.x(), box.y())

        assert scene.group_frame_origin(999_999) is None

    def test_group_frame_moved_emissions(self, qapp) -> None:
        scene, gmodel, gid, a_id, b_id, c_id = self._build()
        received: list[int] = []
        scene.groupFrameMoved.connect(received.append)

        card = scene.group_card(gid)
        assert card is not None
        card.setPos(card.x() + 10.0, card.y() + 5.0)
        assert gid in received

        received.clear()
        gmodel.group_model(gid).collapsed = False  # expand -> rebuild burst
        assert gid in received

        outer_gid = gmodel.add_group("Outer", [c_id], children=[gid])
        gmodel.group_model(outer_gid).collapsed = False
        received.clear()
        node_model = gmodel.node_model(a_id)
        x, y = node_model.position
        node_model.set_position(x + 20.0, y + 20.0)
        assert gid in received
        assert outer_gid in received


# -----------------------------------------------------------------------------
# Port tooltips (painted port labels are gone -- SCHEMA, "Node
# representation")
# -----------------------------------------------------------------------------


class TestPortTooltipsPure:
    """``port_tooltip`` is a plain function -- tests headless."""

    def test_identifier_and_doc(self):
        from _pva.views.canvas.node_item import port_tooltip

        assert port_tooltip("x", "The array to filter") == ("x — The array to filter")

    def test_blank_doc_is_identifier_alone(self):
        from _pva.views.canvas.node_item import port_tooltip

        assert port_tooltip("x", "") == "x"


@pytest.mark.gui
class TestPortTooltips:
    def test_node_input_dot_tooltip(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem, port_tooltip

        class _WithPort(FunctionNode):
            def declare_ports(self):
                return (Port("x", (Kind("dataset"),), doc="The dataset to slice"),)

            def output_kind(self) -> Kind | None:
                return None

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_WithPort())
        item = NodeItem(gmodel.node_model(nid))
        assert item.in_ports["x"].toolTip() == port_tooltip("x", "The dataset to slice")

    def test_node_output_dot_tooltip(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem, port_tooltip

        class _Source(FunctionNode):
            def declare_ports(self):
                return ()

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Source())
        item = NodeItem(gmodel.node_model(nid))
        assert item.out_port.toolTip() == port_tooltip(
            "out", "The node's whole output payload"
        )

    def test_plotter_events_dot_tooltip(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import port_tooltip
        from _pva.views.canvas.plotter_item import PlotterItem, _EVENTS_DOC

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(XYZPlotterNode())
        item = PlotterItem(gmodel.node_model(nid))
        assert item.out_port.toolTip() == port_tooltip("events", _EVENTS_DOC)

    def test_holder_event_dot_tooltip_non_empty(self, qapp) -> None:
        """The registry-wide port-doc test needs the holder's own
        ``event`` port doc to be non-empty too."""
        from _pva.base import Graph
        from _pva.base.nodes.holders import PickPointHolder
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import NodeItem

        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PickPointHolder())
        item = NodeItem(gmodel.node_model(nid))
        assert item.in_ports["event"].toolTip()

    def test_group_proxy_dot_tooltip(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.base.groups import port_label
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.node_item import port_tooltip
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _A(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,), doc="A boundary input"),)

            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        a_id = gmodel.add_node(_A())
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [a_id], collapsed=True)
        card = scene.group_card(gid)
        assert card is not None
        dot = card.in_dots[(a_id, "x")]
        expected = port_tooltip(
            port_label(gmodel.node_model(a_id).title, "x"), "A boundary input"
        )
        assert dot.toolTip() == expected
        # The output dot's identifier is the dot's own name ("out"), not
        # the boundary-outputs port key (None for the whole-payload
        # output).
        out_dot = card.out_dots[(a_id, None)]
        out_expected = port_tooltip(
            port_label(gmodel.node_model(a_id).title, "out"),
            "The node's whole output payload",
        )
        assert out_dot.toolTip() == out_expected


# -----------------------------------------------------------------------------
# Regression: collapse/expand/ungroup must not wipe the model selection
# (Qt deselects hidden/removed items and emits selectionChanged
# synchronously during _rebuild_group/_on_group_removed's teardown;
# _sel_guard must be held across it and the selection reapplied to the
# freshly built items before release).
#
# These items touch no pyvista/vtk import, so constructing them under an
# offscreen QApplication does not hit the dual-Qt segfault the gated
# `qapp` fixture guards against; the shared, ungated `offscreen_qapp`
# fixture (conftest.py) lets the regression actually run here instead of
# being skipped.
# -----------------------------------------------------------------------------


class TestGroupRebuildPreservesSelection:
    @staticmethod
    def _build_pair(collapsed: bool):
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _A(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        a_id = gmodel.add_node(_A())
        b_id = gmodel.add_node(_A())
        gmodel.connect(a_id, b_id, "x")
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [a_id, b_id], collapsed=collapsed)
        return gmodel, scene, gid, a_id, b_id

    def test_collapse_preserves_selection_and_selects_the_card(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene, gid, a_id, b_id = self._build_pair(collapsed=False)
        gmodel.select_many([a_id, b_id])
        gmodel.group_model(gid).collapsed = True  # triggers _rebuild_group
        assert gmodel.selection == (a_id, b_id)
        card = scene.group_card(gid)
        assert card is not None
        assert card.isSelected()

    def test_expand_preserves_selection_and_selects_the_members(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene, gid, a_id, b_id = self._build_pair(collapsed=True)
        gmodel.select_many([a_id, b_id])
        gmodel.group_model(gid).collapsed = False  # triggers _rebuild_group
        assert gmodel.selection == (a_id, b_id)
        assert scene.node_item(a_id).isSelected()
        assert scene.node_item(b_id).isSelected()

    def test_ungroup_preserves_selection(self, offscreen_qapp) -> None:
        gmodel, scene, gid, a_id, b_id = self._build_pair(collapsed=True)
        gmodel.select_many([a_id, b_id])
        gmodel.remove_group(gid)  # triggers _on_group_removed
        assert gmodel.selection == (a_id, b_id)


# -----------------------------------------------------------------------------
# Nested groups on the live scene (offscreen, throwaway node classes --
# same rationale as TestGroupRebuildPreservesSelection above)
# -----------------------------------------------------------------------------


class TestNestedGroupsScene:
    @staticmethod
    def _build(*, outer_collapsed: bool, inner_collapsed: bool):
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _A(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        a_id = gmodel.add_node(_A())  # inner group's own member
        b_id = gmodel.add_node(_A())  # outer group's own direct member
        gmodel.connect(a_id, b_id, "x")
        scene = GraphScene(gmodel)
        inner = gmodel.add_group("C", [a_id], collapsed=inner_collapsed)
        outer = gmodel.add_group(
            "P", [b_id], children=[inner], collapsed=outer_collapsed
        )
        return gmodel, scene, outer, inner, a_id, b_id

    def test_collapsed_child_card_inside_expanded_parent_box(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene, outer, inner, a_id, b_id = self._build(
            outer_collapsed=False, inner_collapsed=True
        )
        inner_card = scene.group_card(inner)
        outer_box = scene.group_box(outer)
        assert inner_card is not None
        assert outer_box is not None
        assert scene.group_card(outer) is None
        assert scene.group_box(inner) is None
        assert scene.node_item(b_id).isVisible()  # outer's own direct member

    def test_collapsed_parent_hides_everything_inside(self, offscreen_qapp) -> None:
        gmodel, scene, outer, inner, a_id, b_id = self._build(
            outer_collapsed=True, inner_collapsed=False
        )
        assert scene.group_card(outer) is not None
        assert scene.group_box(outer) is None
        # The nested child draws no item at all -- absorbed wholesale.
        assert scene.group_card(inner) is None
        assert scene.group_box(inner) is None
        assert not scene.node_item(a_id).isVisible()
        assert not scene.node_item(b_id).isVisible()

    def test_node_move_refits_ancestor_boxes(self, offscreen_qapp) -> None:
        gmodel, scene, outer, inner, a_id, b_id = self._build(
            outer_collapsed=False, inner_collapsed=False
        )
        outer_box = scene.group_box(outer)
        before = (
            outer_box.sceneBoundingRect().width(),
            outer_box.sceneBoundingRect().height(),
        )
        gmodel.node_model(a_id).set_position(4000.0, 4000.0)
        after = (
            outer_box.sceneBoundingRect().width(),
            outer_box.sceneBoundingRect().height(),
        )
        assert after != before

    def test_selection_preserved_across_rebuild(self, offscreen_qapp) -> None:
        gmodel, scene, outer, inner, a_id, b_id = self._build(
            outer_collapsed=False, inner_collapsed=True
        )
        gmodel.select_many([a_id, b_id])
        gmodel.group_model(inner).collapsed = False  # triggers a full rebuild
        assert gmodel.selection == (a_id, b_id)
        assert scene.node_item(a_id).isSelected()
        assert scene.node_item(b_id).isSelected()

    def test_context_ids_transitive_via_card_members(self, offscreen_qapp) -> None:
        """A right-click on the *outer* card (collapsed) reports every
        transitive member, including the nested child's own."""
        gmodel, scene, outer, inner, a_id, b_id = self._build(
            outer_collapsed=True, inner_collapsed=True
        )
        card = scene.group_card(outer)
        assert card is not None
        assert scene._context_ids(card) == tuple(sorted((a_id, b_id)))

    def test_context_ids_transitive_via_box_members(self, offscreen_qapp) -> None:
        """A right-click on an *expanded* box's title band also reports
        the whole transitive subtree, not just its direct members --
        consistent with the collapsed-card case above and with a
        left-click's _select_group."""
        gmodel, scene, outer, inner, a_id, b_id = self._build(
            outer_collapsed=False, inner_collapsed=True
        )
        box = scene.group_box(outer)
        assert box is not None
        assert scene._context_ids(box) == tuple(sorted((a_id, b_id)))


# -----------------------------------------------------------------------------
# Parameter ports: scene-level connect/disconnect/remove sync (SCHEMA §
# parameter ports)
# -----------------------------------------------------------------------------


class TestParamPortSceneSync:
    @staticmethod
    def _drive_target_cls():
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind

        class _DriveTargetNode(FunctionNode):
            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("n", ParamKind.FLOAT, 1.0)])

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        return _DriveTargetNode

    @staticmethod
    def _number_source_cls():
        from _pva.base.nodes.abc import Kind, PrimitiveNode

        class _NumberSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        return _NumberSource

    def _setup(self, *, exposed: bool = True):
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        src_id = gmodel.add_node(self._number_source_cls()())
        dst_id = gmodel.add_node(self._drive_target_cls()())
        if exposed:
            gmodel.set_port_exposed(dst_id, "n", True)
        scene = GraphScene(gmodel)
        return gmodel, scene, src_id, dst_id

    def test_connect_never_changes_dot_presence(self, offscreen_qapp) -> None:
        # SCHEMA § parameter ports: once exposed, the dot is real and
        # always-visible -- connecting/disconnecting does not show/hide
        # it (only expose/unexpose does that).
        gmodel, scene, src_id, dst_id = self._setup()
        dst_item = scene.node_item(dst_id)
        assert dst_item.in_ports["n"].isVisible() is True

        gmodel.connect(src_id, dst_id, "n")

        assert dst_item.in_ports["n"].isVisible() is True

    def test_disconnect_never_changes_dot_presence(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._setup()
        gmodel.connect(src_id, dst_id, "n")
        dst_item = scene.node_item(dst_id)
        assert dst_item.in_ports["n"].isVisible() is True

        gmodel.disconnect(dst_id, "n")

        assert dst_item.in_ports["n"].isVisible() is True

    def test_removing_the_producer_never_changes_dot_presence(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene, src_id, dst_id = self._setup()
        gmodel.connect(src_id, dst_id, "n")
        dst_item = scene.node_item(dst_id)
        assert dst_item.in_ports["n"].isVisible() is True

        gmodel.remove_node(src_id)

        assert dst_item.in_ports["n"].isVisible() is True

    def test_node_add_reflects_unexposed_by_default(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._setup(exposed=False)
        dst_item = scene.node_item(dst_id)
        assert "n" not in dst_item.in_ports

    def test_exposing_after_scene_construction_rebuilds_the_item(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene, src_id, dst_id = self._setup(exposed=False)
        dst_item = scene.node_item(dst_id)
        assert "n" not in dst_item.in_ports

        gmodel.set_port_exposed(dst_id, "n", True)

        assert "n" in dst_item.in_ports
        assert dst_item.in_ports["n"].isVisible() is True

    def test_drag_highlight_finds_an_exposed_dot(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._setup()
        dst_item = scene.node_item(dst_id)
        assert dst_item.in_ports["n"] in scene._input_dots()

    def test_exposing_a_grouped_node_adds_a_boundary_dot(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._setup(exposed=False)
        gid = gmodel.add_group("G", [dst_id], collapsed=True)
        card = scene.group_card(gid)
        assert card is not None
        assert (dst_id, "n") not in card.in_dots

        gmodel.set_port_exposed(dst_id, "n", True)

        card = scene.group_card(gid)
        assert card is not None
        assert (dst_id, "n") in card.in_dots


# -----------------------------------------------------------------------------
# Canvas stacking order (SCHEMA, "Groups" -- Stacking order): GraphScene's
# live integration of views/canvas/stacking.py -- z-values on real node/group/
# edge/note items, restack(), and the unified _target_at/_edge_at hit-testing.
# -----------------------------------------------------------------------------


class TestStackingOrder:
    @staticmethod
    def _plain_scene(n: int):
        """A fresh scene with ``n`` portless primitive nodes (added in
        order); returns ``(gmodel, scene, [ids])``."""
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        ids = [gmodel.add_node(_NoteHostNode()) for _ in range(n)]
        scene = GraphScene(gmodel)
        return gmodel, scene, ids

    @staticmethod
    def _connected_pair():
        """A ``_NoteHostNode`` source wired into a portful sink;
        returns ``(gmodel, scene, src_id, dst_id)``."""
        from _pva.base import Graph
        from _pva.base.nodes.abc import FunctionNode, Kind, Port
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        kind = Kind("primitive", "number")

        class _Sink(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind | None:
                return None

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        src_id = gmodel.add_node(_NoteHostNode())
        dst_id = gmodel.add_node(_Sink())
        gmodel.connect(src_id, dst_id, "x")
        scene = GraphScene(gmodel)
        return gmodel, scene, src_id, dst_id

    def test_box_z_below_all_members_and_nested_box(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(1)
        (a_id,) = ids
        b_id = gmodel.add_node(_NoteHostNode())
        inner = gmodel.add_group("C", [a_id], collapsed=False)
        outer = gmodel.add_group("P", [b_id], children=[inner], collapsed=False)
        outer_box = scene.group_box(outer)
        inner_box = scene.group_box(inner)
        assert outer_box is not None and inner_box is not None
        assert outer_box.zValue() < inner_box.zValue()
        assert outer_box.zValue() < scene.node_item(b_id).zValue()
        assert inner_box.zValue() < scene.node_item(a_id).zValue()

    def test_new_node_lands_on_top(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(2)
        a_id, b_id = ids
        new_id = gmodel.add_node(_NoteHostNode())
        assert scene.node_item(a_id).zValue() < scene.node_item(b_id).zValue()
        assert scene.node_item(b_id).zValue() < scene.node_item(new_id).zValue()

    def test_fresh_scene_resets_to_id_order(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(4)
        zs = [scene.node_item(i).zValue() for i in ids]
        assert zs == sorted(zs)

    def test_group_unit_moves_together(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(2)
        a_id, b_id = ids
        gid = gmodel.add_group("G", [a_id, b_id], collapsed=True)
        c_id = gmodel.add_node(_NoteHostNode())  # arrives after -- lands on top
        card = scene.group_card(gid)
        assert card is not None
        assert card.zValue() < scene.node_item(c_id).zValue()
        gmodel.select_many([a_id, b_id])
        assert scene.restack("send_to_front") is True
        assert card.zValue() > scene.node_item(c_id).zValue()

    def test_member_reorders_within_group_only(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(3)
        a_id, b_id, c_id = ids
        gid = gmodel.add_group("G", [a_id, b_id], collapsed=False)
        box = scene.group_box(gid)
        before_box_z = box.zValue()
        before_c_z = scene.node_item(c_id).zValue()
        gmodel.select(a_id)
        assert scene.restack("send_to_front") is True
        assert box.zValue() == before_box_z
        assert scene.node_item(c_id).zValue() == before_c_z
        assert scene.node_item(a_id).zValue() > scene.node_item(b_id).zValue()

    def test_collapsed_card_is_a_peer(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(1)
        (a_id,) = ids
        gid = gmodel.add_group("G", [a_id], collapsed=True)
        card = scene.group_card(gid)
        b_id = gmodel.add_node(_NoteHostNode())  # added after the group
        assert card is not None
        # b arrives after the group -- an ordinary peer landing on top
        # of it in the same (top-level) container, not nested inside.
        assert scene.node_item(b_id).zValue() > card.zValue()

    def test_edge_z_is_constant_below_band(self, offscreen_qapp) -> None:
        from _pva.views.style import Z_EDGE, Z_NODE

        gmodel, scene, src_id, dst_id = self._connected_pair()
        (edge_item,) = scene._edge_items.values()
        assert edge_item.zValue() == Z_EDGE
        assert Z_EDGE < Z_NODE
        src_z = scene.node_item(src_id).zValue()
        dst_z = scene.node_item(dst_id).zValue()
        assert edge_item.zValue() < min(src_z, dst_z)

    def test_edge_z_stays_constant_after_group_change(self, offscreen_qapp) -> None:
        from _pva.views.style import Z_EDGE

        gmodel, scene, src_id, dst_id = self._connected_pair()
        (edge_item,) = scene._edge_items.values()
        assert edge_item.zValue() == Z_EDGE
        gmodel.add_group("G", [dst_id], collapsed=True)  # triggers a rebuild
        assert edge_item.zValue() == Z_EDGE

    def test_group_box_fill_is_translucent_card_opaque(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtWidgets import QStyleOptionGraphicsItem

        # drawRoundedRect is called several times per item's paint()
        # (each painted shadow layer, the body fill, the expand/
        # collapse control) -- record every brush color/alpha and
        # single out the body-fill call by its own fill color.
        captured: list[tuple[str, float]] = []
        original = QPainter.drawRoundedRect

        def spy(self, *args, **kwargs):
            color = self.brush().color()
            captured.append((color.name(), color.alphaF()))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(QPainter, "drawRoundedRect", spy)

        def _fill_alpha(fill_key: str) -> float:
            from PySide6.QtGui import QColor

            target = QColor(style.CANVAS_COLORS[fill_key]).name()
            (alpha,) = (a for name, a in captured if name == target)
            return alpha

        gmodel, scene, ids = self._plain_scene(1)
        (node_id,) = ids
        gid = gmodel.add_group("G", [node_id], collapsed=False)
        box = scene.group_box(gid)
        assert box is not None
        image = QImage(400, 200, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        try:
            box.paint(painter, QStyleOptionGraphicsItem())
        finally:
            painter.end()
        box_alpha = _fill_alpha("group_fill")
        captured.clear()

        gmodel.group_model(gid).collapsed = True  # triggers a full rebuild
        card = scene.group_card(gid)
        assert card is not None
        image2 = QImage(400, 200, QImage.Format.Format_ARGB32)
        painter2 = QPainter(image2)
        try:
            card.paint(painter2, QStyleOptionGraphicsItem())
        finally:
            painter2.end()
        card_alpha = _fill_alpha("card_fill")

        # QColor.setAlphaF quantizes to 16 bits internally, so allow a
        # touch of round-trip slack.
        assert box_alpha == pytest.approx(style.METRICS["group_fill_opacity"], abs=1e-3)
        assert card_alpha == pytest.approx(1.0, abs=1e-3)

    def test_attached_note_rides_with_node_and_free_note_above_all(
        self, offscreen_qapp
    ) -> None:
        from _pva.views.style import Z_NOTE

        gmodel, scene, ids = self._plain_scene(1)
        (node_id,) = ids
        hosted_id = gmodel.add_note("A", host=("node", node_id))
        free_id = gmodel.add_note("F")
        hosted_item = scene.note_item(hosted_id)
        free_item = scene.note_item(free_id)
        node_item = scene.node_item(node_id)
        assert node_item.zValue() < hosted_item.zValue()
        assert free_item.zValue() == Z_NOTE

    def test_group_then_ungroup_keeps_ranks(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(3)
        a_id, b_id, c_id = ids
        gid = gmodel.add_group("G", [a_id, b_id], collapsed=True)
        gmodel.remove_group(gid)
        za = scene.node_item(a_id).zValue()
        zb = scene.node_item(b_id).zValue()
        zc = scene.node_item(c_id).zValue()
        assert za < zb  # old relative order preserved
        assert zc < za  # the freed pair lands on top, together

    def test_restack_noop_returns_false_and_leaves_z(self, offscreen_qapp) -> None:
        gmodel, scene, ids = self._plain_scene(2)
        a_id, _b_id = ids
        gmodel.select(a_id)  # already the bottommost entry
        before = scene.node_item(a_id).zValue()
        assert scene.restack("send_to_back") is False
        assert scene.node_item(a_id).zValue() == before

    def test_target_at_prefers_higher_node_over_lower_attached_note(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene, ids = self._plain_scene(2)
        a_id, b_id = ids
        gmodel.node_model(a_id).set_position(0.0, 0.0)
        note_id = gmodel.add_note("N", host=("node", a_id))
        icon_pos = scene.note_item(note_id).scenePos()
        b_rect = scene.node_item(b_id).boundingRect()
        # b (added after a, higher z by arrival order) covers a's icon
        # centerc point -- geometrically centerc on it, regardless of
        # the exact icon-offset/card-size constants.
        gmodel.node_model(b_id).set_position(
            icon_pos.x() - b_rect.width() / 2.0, icon_pos.y() - b_rect.height() / 2.0
        )
        target = scene._target_at(icon_pos)
        assert target is scene.node_item(b_id)  # b outranks a's own note

        gmodel.select(a_id)
        assert scene.restack("send_to_front") is True
        target = scene._target_at(icon_pos)
        assert target is scene.note_item(note_id)  # a's note now outranks b

    def test_edge_at_reaches_through_box_body(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._connected_pair()
        gmodel.node_model(src_id).set_position(0.0, 0.0)
        gmodel.node_model(dst_id).set_position(400.0, 0.0)
        scene.set_edge_style("straight")
        (edge_item,) = scene._edge_items.values()
        mid = edge_item.path().pointAtPercent(0.5)
        assert scene._edge_at(mid) is edge_item  # reachable before grouping

        # Two members straddling `mid` with a gap between their own
        # cards: the box's frame is their union (plus padding), so it
        # spans `mid` even though neither member's own opaque card
        # does.
        left_id = gmodel.add_node(_NoteHostNode())
        right_id = gmodel.add_node(_NoteHostNode())
        gmodel.node_model(left_id).set_position(mid.x() - 390.0, mid.y() - 40.0)
        gmodel.node_model(right_id).set_position(mid.x() + 210.0, mid.y() - 40.0)
        # A brand-new group is a stacking "arrival": it lands on top of
        # the pre-existing src/dst entries, so its box already outranks
        # the edge between them without any explicit restack.
        gid = gmodel.add_group("G", [left_id, right_id], collapsed=False)
        box = scene.group_box(gid)
        assert box.sceneBoundingRect().contains(mid)
        assert not scene.node_item(left_id).sceneBoundingRect().contains(mid)
        assert not scene.node_item(right_id).sceneBoundingRect().contains(mid)
        assert box.zValue() > edge_item.zValue()
        # The box's body is translucent -- a right-click there still
        # reaches the edge drawn through it, even though the box
        # outranks it in stacking order.
        assert scene._edge_at(mid) is edge_item

    def test_edge_at_inside_nested_group_box(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._connected_pair()
        gmodel.node_model(src_id).set_position(0.0, 0.0)
        gmodel.node_model(dst_id).set_position(400.0, 0.0)
        scene.set_edge_style("straight")
        (edge_item,) = scene._edge_items.values()
        mid = edge_item.path().pointAtPercent(0.5)

        left_id = gmodel.add_node(_NoteHostNode())
        right_id = gmodel.add_node(_NoteHostNode())
        gmodel.node_model(left_id).set_position(mid.x() - 390.0, mid.y() - 40.0)
        gmodel.node_model(right_id).set_position(mid.x() + 210.0, mid.y() - 40.0)
        inner = gmodel.add_group("C", [left_id, right_id], collapsed=False)
        outer_member = gmodel.add_node(_NoteHostNode())
        gmodel.node_model(outer_member).set_position(mid.x() - 390.0, mid.y() + 200.0)
        outer = gmodel.add_group("P", [outer_member], children=[inner], collapsed=False)
        inner_box = scene.group_box(inner)
        outer_box = scene.group_box(outer)
        assert inner_box.sceneBoundingRect().contains(mid)
        assert outer_box.sceneBoundingRect().contains(mid)  # wraps the inner box too
        assert not scene.node_item(left_id).sceneBoundingRect().contains(mid)
        assert not scene.node_item(right_id).sceneBoundingRect().contains(mid)
        assert not scene.node_item(outer_member).sceneBoundingRect().contains(mid)

        # Both nested boxes sit above the edge; neither blocks the
        # right-click from reaching it.
        assert scene._edge_at(mid) is edge_item

    def test_edge_at_still_blocked_by_node_card(self, offscreen_qapp) -> None:
        gmodel, scene, src_id, dst_id = self._connected_pair()
        gmodel.node_model(src_id).set_position(0.0, 0.0)
        gmodel.node_model(dst_id).set_position(400.0, 0.0)
        scene.set_edge_style("straight")
        (edge_item,) = scene._edge_items.values()
        mid = edge_item.path().pointAtPercent(0.5)

        third_id = gmodel.add_node(_NoteHostNode())
        gmodel.node_model(third_id).set_position(mid.x() - 5.0, mid.y() - 5.0)
        card = scene.node_item(third_id)
        assert card.sceneBoundingRect().contains(mid)
        assert card.zValue() > edge_item.zValue()
        # An opaque node card still hides the edge beneath it.
        assert scene._edge_at(mid) is None

    def test_view_shortcut_emits_graph_action(self, offscreen_qapp) -> None:
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene, GraphView

        scene1 = GraphScene(GraphModel(Graph()))
        view = GraphView(scene1)
        assert view._view_shortcuts  # sanity: at least one bound
        shortcut = view._view_shortcuts[0]

        seen1: list[None] = []
        scene1.graphActionRequested.connect(lambda *_a: seen1.append(None))
        shortcut.activated.emit()
        assert len(seen1) == 1

        scene2 = GraphScene(GraphModel(Graph()))
        view.setScene(scene2)
        seen2: list[None] = []
        scene2.graphActionRequested.connect(lambda *_a: seen2.append(None))
        shortcut.activated.emit()
        assert len(seen2) == 1
        assert len(seen1) == 1  # the old scene received nothing further

    def test_view_shortcuts_cover_copy_deep_copy_select_all_and_reset(
        self, offscreen_qapp
    ) -> None:
        """``install_view_shortcuts`` (the install_order_shortcuts
        generalization) also installs copy / deep_copy / select_all /
        view.reset, each firing against the *current* scene at fire
        time -- copy/deep_copy the same graphActionRequested path as
        the stacking-order block."""
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views import keymap
        from _pva.views.canvas.scene import GraphScene, GraphView

        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_NoteHostNode())
        b = gmodel.add_node(_NoteHostNode())
        scene = GraphScene(gmodel)
        view = GraphView(scene)

        def _shortcut_for(command: str):
            texts = {s.toString() for s in keymap.key_sequences(command)}
            return next(s for s in view._view_shortcuts if s.key().toString() in texts)

        actions: list[str] = []
        scene.graphActionRequested.connect(actions.append)
        _shortcut_for("graph.copy").activated.emit()
        _shortcut_for("graph.deep_copy").activated.emit()
        assert actions == ["copy", "deep_copy"]

        assert gmodel.selection == ()
        _shortcut_for("graph.select_all").activated.emit()
        assert set(gmodel.selection) == {a, b}

        view.scale(2.0, 2.0)
        assert view.transform().m11() != 1.0
        _shortcut_for("view.reset").activated.emit()
        assert view.transform().m11() == 1.0

    def test_view_shortcuts_no_longer_cover_zoom_and_fit(self, offscreen_qapp) -> None:
        """zoom_in/zoom_out/fit_selection/fit_all are QActions on the
        View menu -- a QShortcut on the same sequence would be
        ambiguous alongside it, so install_view_shortcuts does not
        install any of the four; view.reset (no menu entry) still is."""
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views import keymap
        from _pva.views.canvas.scene import GraphScene, GraphView

        scene = GraphScene(GraphModel(Graph()))
        view = GraphView(scene)
        bound_texts = {s.key().toString() for s in view._view_shortcuts}
        for command in (
            "view.zoom_in",
            "view.zoom_out",
            "view.fit_selection",
            "view.fit_all",
        ):
            for sequence in keymap.key_sequences(command):
                assert sequence.toString() not in bound_texts

        reset_texts = {s.toString() for s in keymap.key_sequences("view.reset")}
        assert reset_texts & bound_texts

    def test_select_all_selects_every_node(self, offscreen_qapp) -> None:
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        ids = [gmodel.add_node(_NoteHostNode()) for _ in range(3)]
        scene = GraphScene(gmodel)
        scene.select_all()
        assert set(gmodel.selection) == set(ids)

    def test_scene_pos_under_cursor_none_off_canvas(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QCursor
        from _pva.views.canvas.scene import GraphScene, GraphView

        scene = GraphScene(GraphModel(Graph()))
        view = GraphView(scene)
        monkeypatch.setattr(
            QCursor, "pos", staticmethod(lambda: QPoint(-10_000, -10_000))
        )
        assert view.scene_pos_under_cursor() is None

    def test_scene_pos_under_cursor_ignores_active_popup_widget(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        """Qt hides a menu *before* ``QAction.triggered`` fires, so
        ``activePopupWidget()`` cannot detect a menu click here -- this
        method does not check it, and must resolve normally (not
        ``None``) even with one active."""
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QApplication, QMenu

        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene, GraphView

        scene = GraphScene(GraphModel(Graph()))
        view = GraphView(scene)
        view.resize(200, 200)
        center = view.viewport().rect().center()
        monkeypatch.setattr(
            QCursor,
            "pos",
            staticmethod(lambda: view.viewport().mapToGlobal(center)),
        )
        menu = QMenu(view)
        menu.show()
        try:
            assert QApplication.activePopupWidget() is not None
            assert view.scene_pos_under_cursor() is not None
        finally:
            menu.close()


# -----------------------------------------------------------------------------
# The empty-canvas right-click menu (offscreen, fake registry -- avoids
# NODE_REGISTRY's real, pyvista-pulling concrete node modules entirely)
# -----------------------------------------------------------------------------


def _fake_node_registry():
    from _pva.base.nodes.abc import Kind, PrimitiveNode
    from _pva.base.registries import NodeSpec
    from _pva.utils.registry import Registry

    class _Fake(PrimitiveNode):
        def output_kind(self) -> Kind:
            return Kind("primitive", "number")

        def evaluate(self, inputs: dict[str, object]) -> object:
            return None

    registry = Registry("fake")
    registry.register(
        "Fake",
        NodeSpec(
            cls=_Fake, family="primitives", icon="mdi.circle", menu_path=("Fake",)
        ),
    )
    return registry


class TestCanvasMenu:
    @staticmethod
    def _make_scene(templates_provider=None):
        from _pva.base import Graph
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        return GraphScene(gmodel, templates_provider=templates_provider)

    def test_add_emits_add_requested_with_position(self, offscreen_qapp) -> None:
        scene = self._make_scene()
        seen = []
        scene.addRequested.connect(lambda t, x, y: seen.append((t, x, y)))
        scene._on_canvas_add("Number", 12.0, 34.0)
        assert seen == [("Number", 12.0, 34.0)]

    def test_template_emits_with_position(self, offscreen_qapp, tmp_path) -> None:
        from _pva.base.templates import Template, TemplateNode, save_template

        tmpl = Template(
            name="T",
            nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
            edges=(),
        )
        save_template(tmpl, tmp_path)
        path = next(tmp_path.glob("*.pyvt"))
        scene = self._make_scene()
        seen = []
        scene.templateRequested.connect(lambda t, x, y: seen.append((t.name, x, y)))
        scene._on_canvas_template(path, 5.0, 6.0)
        assert seen == [("T", 5.0, 6.0)]

    def test_malformed_template_reports_and_emits_nothing(
        self, offscreen_qapp, tmp_path
    ) -> None:
        bad = tmp_path / "bad.pyvt"
        bad.write_text("version: 99\nname: X\nnodes: []\n", encoding="utf-8")
        scene = self._make_scene()
        errors = []
        scene.on_error = errors.append
        seen = []
        scene.templateRequested.connect(lambda *a: seen.append(a))
        scene._on_canvas_template(bad, 1.0, 2.0)
        assert seen == []
        assert len(errors) == 1 and "got 99" in errors[0]

    def test_provider_error_output_yields_none_placeholders(
        self, offscreen_qapp
    ) -> None:
        """``groups_snapshot``'s own error path yields two empty
        ``TemplateTree``s (test_menus.py); a canvas menu built from that
        shows "(none)" under both Stock and Saved, using a fake registry
        so the Nodes tree needs no real, pyvista-pulling node modules."""
        from PySide6.QtWidgets import QMenu

        from _pva.base.templates import TemplateTree
        from _pva.views.menus import build_canvas_menu

        registry = _fake_node_registry()
        menu = build_canvas_menu(
            registry, lambda t: None, lambda p: None, TemplateTree(), TemplateTree()
        )
        submenus = menu.findChildren(QMenu)
        titles = {m.title(): m for m in submenus}
        assert {"Stock", "Saved"} <= set(titles)
        for title in ("Stock", "Saved"):
            actions = titles[title].actions()
            assert len(actions) == 1
            assert actions[0].text() == "(none)"
            assert not actions[0].isEnabled()
        # The Nodes tree itself still reflects the fake registry.
        top_level = [a.text() for a in menu.actions() if a.menu() is None]
        assert "Fake" in top_level


# -----------------------------------------------------------------------------
# Sticky notes (SCHEMA, "Notes"): NoteItem + the node/canvas/note menus
# -----------------------------------------------------------------------------


class _NoteHostNode(PrimitiveNode):
    """A minimal addable node for note-attachment tests -- notes never
    touch ports, so any portless node will do."""

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _note_scene():
    """A fresh ``(GraphModel, GraphScene)`` pair over an empty graph."""
    from _pva.base import Graph
    from _pva.models.graph import GraphModel
    from _pva.views.canvas.scene import GraphScene

    gmodel = GraphModel(Graph())
    return gmodel, GraphScene(gmodel)


class TestNoteItem:
    """Free notes only (SCHEMA, "Notes") -- their own absolute,
    draggable position; :class:`TestHostNoteItem` covers hosted
    notes."""

    def test_free_note_drag_writes_absolute_position(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        note_id = gmodel.add_note("N", "", (5.0, 5.0))
        item = scene.note_item(note_id)
        item.setPos(40.0, 41.0)
        assert gmodel.note_model(note_id).position == (40.0, 41.0)

    def test_collapse_changes_height(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        note_id = gmodel.add_note("N", "hello")
        item = scene.note_item(note_id)
        expanded_h = item.boundingRect().height()
        gmodel.note_model(note_id).collapsed = True
        assert item.boundingRect().height() < expanded_h

    def test_body_growth_changes_height(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        note_id = gmodel.add_note("N", "short")
        item = scene.note_item(note_id)
        short_h = item.boundingRect().height()
        gmodel.note_model(note_id).body = "\n".join(f"line {i}" for i in range(20))
        assert item.boundingRect().height() > short_h

    def test_note_selection_does_not_disturb_model_selection(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gmodel.select(node_id)
        note_id = gmodel.add_note("N")
        item = scene.note_item(note_id)
        item.setSelected(True)
        scene._on_qt_selection()
        assert gmodel.selection == (node_id,)

    def test_selected_note_ids_reports_qt_selected_notes(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        n1 = gmodel.add_note("A")
        n2 = gmodel.add_note("B")
        scene.note_item(n1).setSelected(True)
        assert scene.selected_note_ids() == (n1,)
        scene.note_item(n2).setSelected(True)
        assert set(scene.selected_note_ids()) == {n1, n2}


class TestHostNoteItem:
    """Hosted notes (SCHEMA, "Notes"): a node's or group's own corner
    icon + post-it, via :class:`~_pva.views.canvas.host_note_item.
    HostNoteItem`."""

    def test_sits_at_node_top_right_corner(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gmodel.node_model(node_id).set_position(50.0, 60.0)
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        assert item is not None
        corner = scene.node_item(node_id).note_corner_scene()
        off = style.METRICS["sticky_icon_offset"]
        assert (item.x(), item.y()) == pytest.approx(
            (corner.x() + off, corner.y() - off)
        )

    def test_follows_node_move(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gmodel.node_model(node_id).set_position(50.0, 60.0)
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        before = (item.x(), item.y())
        gmodel.node_model(node_id).set_position(100.0, 60.0)
        after = (item.x(), item.y())
        assert after != before
        assert after == pytest.approx((before[0] + 50.0, before[1]))

    def test_is_not_movable_and_never_writes_position(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QGraphicsItem

        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        assert not (item.flags() & QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        item.setPos(999.0, 999.0)  # a stray programmatic move
        assert gmodel.note_model(note_id).position == (0.0, 0.0)  # never written

    def test_plotter_note_sits_on_circle_45_degree_point(self, offscreen_qapp) -> None:
        from PySide6.QtCore import QPointF

        from _pva.base.nodes.plotter import XYZPlotterNode

        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(XYZPlotterNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        d = style.METRICS["plotter_diameter"]
        r = d / 2.0
        half_root2 = 0.5**0.5
        expected = scene.node_item(node_id).mapToScene(
            QPointF(r + r * half_root2, r - r * half_root2)
        )
        off = style.METRICS["sticky_icon_offset"]
        assert (item.x(), item.y()) == pytest.approx(
            (expected.x() + off, expected.y() - off)
        )

    def test_group_note_anchors_to_box_and_follows_member_move(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gid = gmodel.add_group("G", [node_id], collapsed=False)
        note_id = gmodel.add_note("N", host=("group", gid))
        item = scene.note_item(note_id)
        box = scene.group_box(gid)
        assert box is not None
        before = (item.x(), item.y())
        gmodel.node_model(node_id).set_position(400.0, 400.0)
        after = (item.x(), item.y())
        assert after != before
        corner = box.note_corner_scene()
        off = style.METRICS["sticky_icon_offset"]
        assert after == pytest.approx((corner.x() + off, corner.y() - off))

    def test_group_note_moves_to_card_on_collapse_and_back_keeping_item_identity(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gid = gmodel.add_group("G", [node_id], collapsed=False)
        note_id = gmodel.add_note("N", host=("group", gid))
        item_before = scene.note_item(note_id)
        box = scene.group_box(gid)
        box_corner = box.note_corner_scene()

        off = style.METRICS["sticky_icon_offset"]
        box_expected = (box_corner.x() + off, box_corner.y() - off)

        gmodel.group_model(gid).collapsed = True  # triggers a full rebuild
        item_after = scene.note_item(note_id)
        assert item_after is item_before  # same HostNoteItem survives the rebuild
        card = scene.group_card(gid)
        assert card is not None
        card_corner = card.note_corner_scene()
        assert (item_after.x(), item_after.y()) != pytest.approx(box_expected)
        assert (item_after.x(), item_after.y()) == pytest.approx(
            (card_corner.x() + off, card_corner.y() - off)
        )

        gmodel.group_model(gid).collapsed = False
        assert scene.note_item(note_id) is item_before

    def test_group_note_hidden_when_group_inside_collapsed_ancestor(
        self, offscreen_qapp
    ) -> None:
        from _pva.base.nodes.abc import FunctionNode, Kind, Port

        kind = Kind("primitive", "number")

        class _A(FunctionNode):
            def declare_ports(self):
                return (Port("x", (kind,)),)

            def output_kind(self) -> Kind:
                return kind

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel, scene = _note_scene()
        a_id = gmodel.add_node(_A())
        b_id = gmodel.add_node(_A())
        gmodel.connect(a_id, b_id, "x")
        inner = gmodel.add_group("C", [a_id], collapsed=False)
        note_id = gmodel.add_note("N", host=("group", inner))
        assert scene.note_item(note_id).isVisible()
        gmodel.add_group("P", [b_id], children=[inner], collapsed=True)
        assert not scene.note_item(note_id).isVisible()

    def test_hidden_inside_collapsed_group(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        assert item.isVisible()
        gmodel.add_group("G", [node_id], collapsed=True)
        assert not item.isVisible()

    def test_collapsed_shape_is_icon_only_expanded_shape_includes_popup(
        self, offscreen_qapp
    ) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", "hello", host=("node", node_id))
        item = scene.note_item(note_id)
        gmodel.note_model(note_id).collapsed = True
        collapsed_rect = item.shape().boundingRect()
        gmodel.note_model(note_id).collapsed = False
        expanded_rect = item.shape().boundingRect()
        assert expanded_rect.width() > collapsed_rect.width()
        assert expanded_rect.height() > collapsed_rect.height()

    def test_icon_press_toggles_collapsed(self, offscreen_qapp) -> None:
        from PySide6.QtCore import QPointF

        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        assert gmodel.note_model(note_id).collapsed is False
        event = _FakeMouseEvent(QPointF(0.0, 0.0))
        item.mousePressEvent(event)
        assert event.accepted is True
        assert gmodel.note_model(note_id).collapsed is True
        event2 = _FakeMouseEvent(QPointF(0.0, 0.0))
        item.mousePressEvent(event2)
        assert gmodel.note_model(note_id).collapsed is False

    def test_note_removed_when_node_removed(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        assert scene.note_item(note_id) is not None
        gmodel.remove_node(node_id)
        assert scene.note_item(note_id) is None

    def test_z_note_above_node_below_ghost(self, offscreen_qapp) -> None:
        from _pva.views.style import Z_GHOST

        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.note_item(note_id)
        node_item = scene.node_item(node_id)
        # (SCHEMA, "Notes" -- hosted notes): a hosted note rides just
        # above its host entry's own (derived) z, not at the fixed
        # Z_NOTE -- see TestStackingOrder for the exact rule; a free
        # note (test_attached_note_rides_with_node_and_
        # free_note_above_all) still lands there.
        assert node_item.zValue() < item.zValue() < Z_GHOST

    def test_group_note_z_rides_group_entry(self, offscreen_qapp) -> None:
        from _pva.views.canvas.stacking import NOTE_LIFT

        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gid = gmodel.add_group("G", [node_id], collapsed=False)
        note_id = gmodel.add_note("N", host=("group", gid))
        item = scene.note_item(note_id)
        box = scene.group_box(gid)
        assert item.zValue() == pytest.approx(
            box.zValue() + NOTE_LIFT * scene._stack_z.unit
        )


class TestNoteMenus:
    def test_canvas_menu_add_note_emits_free_request(self, offscreen_qapp) -> None:
        from _pva.base.templates import TemplateTree
        from _pva.views.menus import build_canvas_menu

        gmodel, scene = _note_scene()
        seen: list[tuple] = []
        scene.noteAddRequested.connect(lambda *args: seen.append(args))
        menu = build_canvas_menu(
            NODE_REGISTRY,
            lambda t: None,
            lambda p: None,
            TemplateTree(),
            TemplateTree(),
            on_note=lambda: scene.noteAddRequested.emit(None, 12.0, 34.0),
        )
        note_action = next(a for a in menu.actions() if a.text() == "Add Note")
        note_action.trigger()
        assert seen == [(None, 12.0, 34.0)]

    def test_host_option_emits_add_when_no_note(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        item = scene.node_item(node_id)
        seen: list[tuple] = []
        scene.noteAddRequested.connect(lambda *args: seen.append(args))
        on_note, note_present = scene._host_note_option(item)
        assert note_present is False
        on_note()
        assert seen == [(("node", node_id), 0.0, 0.0)]

    def test_host_option_emits_delete_when_note_present(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        note_id = gmodel.add_note("N", host=("node", node_id))
        item = scene.node_item(node_id)
        seen: list[tuple] = []
        scene.noteDeleteRequested.connect(seen.append)
        on_note, note_present = scene._host_note_option(item)
        assert note_present is True
        on_note()
        assert seen == [(note_id,)]

    def test_group_card_and_box_targets_get_note_option(self, offscreen_qapp) -> None:
        gmodel, scene = _note_scene()
        node_id = gmodel.add_node(_NoteHostNode())
        gid = gmodel.add_group("G", [node_id], collapsed=False)
        box = scene.group_box(gid)
        assert box is not None
        seen: list[tuple] = []
        scene.noteAddRequested.connect(lambda *args: seen.append(args))
        on_note, note_present = scene._host_note_option(box)
        assert note_present is False
        on_note()
        assert seen == [(("group", gid), 0.0, 0.0)]

        note_id = gmodel.add_note("N", host=("group", gid))
        gmodel.group_model(gid).collapsed = True  # rebuild -> card now renders
        card = scene.group_card(gid)
        assert card is not None
        on_note2, note_present2 = scene._host_note_option(card)
        assert note_present2 is True
        seen2: list[tuple] = []
        scene.noteDeleteRequested.connect(seen2.append)
        on_note2()
        assert seen2 == [(note_id,)]

    def test_note_menu_delete_emits_tuple(self, offscreen_qapp) -> None:
        from functools import partial

        from _pva.views.menus import build_note_menu

        gmodel, scene = _note_scene()
        note_id = gmodel.add_note("N")
        seen: list[tuple] = []
        scene.noteDeleteRequested.connect(seen.append)
        menu = build_note_menu(
            partial(scene.noteDeleteRequested.emit, (note_id,)),
        )
        delete_action = next(a for a in menu.actions() if a.text() == "Delete Note")
        delete_action.trigger()
        assert seen == [(note_id,)]


@pytest.mark.gui
class TestBodyEditorKeyHandling:
    """Risk (plan): Backspace/Delete while the body editor has focus
    relies on ``QGraphicsTextItem`` accepting ``ShortcutOverride`` (same
    as the existing title editor) -- a real, shown ``GraphView`` so
    keyboard focus routing is exercised for real."""

    def test_backspace_in_body_editor_does_not_trigger_delete(self, qapp) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeySequence, QShortcut
        from PySide6.QtTest import QTest

        from _pva.views.canvas.note_item import _BodyEditor
        from _pva.views.canvas.scene import GraphView

        gmodel, scene = _note_scene()
        note_id = gmodel.add_note("N", "abc")
        item = scene.note_item(note_id)

        view = GraphView(scene)
        view.show()
        QTest.qWaitForWindowExposed(view)

        deleted: list[None] = []
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Backspace), view)
        shortcut.activated.connect(lambda: deleted.append(None))

        editor = _BodyEditor(item, item.model.body)
        item._body_editor = editor
        editor.setTextWidth(item._body_rect().width())
        editor.setPos(item._body_rect().topLeft())
        editor.setFocus()
        QTest.qWait(10)

        QTest.keyClick(view.viewport(), Qt.Key.Key_Backspace)
        QTest.qWait(10)

        try:
            assert deleted == []
        finally:
            view.close()


@pytest.mark.gui
class TestOutputKindRecolour:
    """``NodeItem.refresh_output_kind`` repaints the out-dot only on an
    actual kind change, and never touches geometry -- unlike
    ``_on_port_sides`` (a layout change), a recolor must not emit
    ``moved`` (R10: "assign + update only on change"; a kind-neutral
    edit must not drag edge re-pathing/note re-anchoring/group re-fit
    behind every dirty walk)."""

    @staticmethod
    def _build():
        from _pva.base import Graph
        from _pva.base.nodes.materializers import ReadNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        # Without subscribe(), Graph.on_dirtied is never chained to
        # GraphModel._on_dirtied, so nodeDirtied would never fire and
        # every assertion below would be vacuously true.
        gmodel.subscribe()
        node = ReadNode()
        node_id = gmodel.add_node(node)
        scene = GraphScene(gmodel)
        item = scene.node_item(node_id)
        # Return (and the caller must keep) gmodel/scene too: the scene
        # owns the item's C++ backing, so letting it fall out of scope
        # and get garbage-collected leaves `item` a dangling reference
        # ("Signal source has been deleted" on the next signal touch).
        return gmodel, scene, node, item

    def test_scales_false_recolors_out_dot_to_primitive(self, qapp) -> None:
        gmodel, scene, node, item = self._build()
        assert item.out_port.kind == Kind("dataset", "grid")  # method=all, scales=True
        node.params["scales"].set(False)
        assert item.out_port.kind == Kind("primitive", "array")

    def test_method_points_recolors_out_dot_to_stack(self, qapp) -> None:
        gmodel, scene, node, item = self._build()
        node.params["method"].set("points")
        assert item.out_port.kind == Kind("dataset", "stack")

    def test_kind_neutral_remesh_edit_triggers_no_recolour_or_move(
        self, qapp, monkeypatch
    ) -> None:
        gmodel, scene, node, item = self._build()
        before = item.out_port.kind
        update_calls: list[None] = []
        moved_calls: list[int] = []
        monkeypatch.setattr(
            item.out_port, "update", lambda *a, **k: update_calls.append(None)
        )
        item.moved.connect(moved_calls.append)

        node.params["remesh"].set(True)

        assert item.out_port.kind == before
        assert update_calls == []
        assert moved_calls == []

    def test_plotter_item_refresh_output_kind_is_a_no_op(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.plotter_item import PlotterItem

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        node_id = gmodel.add_node(XYZPlotterNode())
        item = PlotterItem(gmodel.node_model(node_id))
        before = item.out_port.kind
        update_calls: list[None] = []
        moved_calls: list[int] = []
        item.out_port.update = lambda *a, **k: update_calls.append(None)  # type: ignore[method-assign]
        item.moved.connect(moved_calls.append)

        item.refresh_output_kind()

        assert item.out_port.kind == before
        assert update_calls == []
        assert moved_calls == []


@pytest.mark.gui
class TestPortSidesEmitsMoved:
    """A port-side change is a layout change (``_rebuild_boxes``/
    ``_layout_ports`` move the dots and can resize the card) -- it must
    still emit ``moved`` so ``GraphScene._on_node_item_moved`` re-paths
    edges, re-anchors hosted notes, and re-fits group frames, exactly as
    a drag does. Guards against the ``moved`` emission migrating into
    ``refresh_output_kind`` instead."""

    def test_on_port_sides_emits_moved(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        class _StubSource(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("dataset", "grid")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        node_id = gmodel.add_node(_StubSource())
        scene = GraphScene(gmodel)
        item = scene.node_item(node_id)

        moved_calls: list[int] = []
        item.moved.connect(moved_calls.append)
        item._on_port_sides("top", "bottom")

        assert moved_calls == [node_id]


# ---------------------------------------------------------------------------
# Acceptor menu on output/component dots (SCHEMA, "Canvas right-click menu")
# ---------------------------------------------------------------------------


class TestAcceptorMenuScene:
    @staticmethod
    def _scene_with_grid_source():
        from _pva.base import Graph
        from _pva.base.nodes.constructors import GridScalarNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        node_id = gmodel.add_node(GridScalarNode())
        scene = GraphScene(gmodel)
        return gmodel, scene, node_id

    def test_right_press_on_output_dot_does_not_start_ghost(self, qapp) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        _gmodel, scene, node_id = self._scene_with_grid_source()
        item = scene.node_item(node_id)
        center = item.out_port.sceneBoundingRect().center()

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(center)
        press.setButton(Qt.MouseButton.RightButton)
        press.setButtons(Qt.MouseButton.RightButton)
        scene.mousePressEvent(press)
        assert scene._ghost is None

    def test_left_press_on_output_dot_still_starts_ghost(self, qapp) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QGraphicsSceneMouseEvent

        _gmodel, scene, node_id = self._scene_with_grid_source()
        item = scene.node_item(node_id)
        center = item.out_port.sceneBoundingRect().center()

        press = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        press.setScenePos(center)
        press.setButton(Qt.MouseButton.LeftButton)
        press.setButtons(Qt.MouseButton.LeftButton)
        scene.mousePressEvent(press)
        assert scene._ghost is not None

    def test_acceptor_menu_pick_emits_acceptor_requested(
        self, qapp, monkeypatch
    ) -> None:
        """``_acceptor_menu_for`` on an output dot forwards ``component
        =None``; on a component dot, the dot's own name -- exercised
        directly (rather than through real hit-testing) since a
        component dot only exists on a card after a real evaluation
        populated its value boxes."""
        import _pva.views.canvas.scene as scene_module
        from _pva.base.nodes.abc import Kind
        from _pva.views.canvas.node_item import PortDot

        _gmodel, scene, node_id = self._scene_with_grid_source()

        class _StubMenu:
            def __init__(self, on_pick):
                self._on_pick = on_pick

            def exec(self, *_args, **_kwargs):
                self._on_pick("Extract", "x")

        def _stub_build_acceptor_menu(matches, registry, on_pick, parent=None, **_kw):
            return _StubMenu(on_pick)

        monkeypatch.setattr(
            scene_module, "build_acceptor_menu", _stub_build_acceptor_menu
        )

        emitted: list[tuple] = []
        scene.acceptorRequested.connect(lambda *args: emitted.append(args))

        out_port = scene.node_item(node_id).out_port
        menu = scene._acceptor_menu_for(out_port)
        assert menu is not None
        menu.exec()
        assert emitted == [(node_id, "Extract", "x", None)]

        emitted.clear()
        component_dot = PortDot(
            scene.node_item(node_id),
            node_id,
            "component",
            "values",
            Kind("primitive", "array"),
        )
        menu = scene._acceptor_menu_for(component_dot)
        assert menu is not None
        menu.exec()
        assert emitted == [(node_id, "Extract", "x", "values")]

    def test_plotter_events_dot_falls_through_to_holder_menu(
        self, qapp, monkeypatch
    ) -> None:
        """The Plotter's own ``events`` dot has no output kind
        (``PlotterNode.output_kind()`` is ``None`` -- a Leaf), so
        ``_acceptor_menu_for`` finds zero matches and returns ``None``
        regardless of ``_event_name`` (which is itself ``None`` for
        this dot too, since the merged visual dot is not literally
        named after any one of the three real event names) -- the
        context menu falls through to ``_target_at``'s ordinary Plotter
        branch, which still offers the holder entries.

        A real ``QMenu.exec()`` cannot be monkeypatched away here --
        shiboken resolves it through the C++ vtable for a plain
        (non-subclassed) instance, so a Python-level class-attribute
        override is silently ignored and the call blocks in a real
        modal loop.  Stubbing ``build_actions_menu`` itself (the scene
        module's own binding) avoids ever constructing a real QMenu."""
        import _pva.views.canvas.scene as scene_module
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QGraphicsSceneContextMenuEvent

        from _pva.base import Graph
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        plotter_id = gmodel.add_node(XYZPlotterNode())
        scene = GraphScene(gmodel)
        item = scene.node_item(plotter_id)
        center = item.out_port.sceneBoundingRect().center()

        calls: list[tuple] = []

        class _StubMenu:
            def exec(self, *_a, **_k):
                return None

        def _stub_build_actions_menu(*args, **kwargs):
            calls.append((args, kwargs))
            return _StubMenu()

        monkeypatch.setattr(
            scene_module, "build_actions_menu", _stub_build_actions_menu
        )

        event = QGraphicsSceneContextMenuEvent(QEvent.Type.GraphicsSceneContextMenu)
        event.setScenePos(center)
        event.setScreenPos(center.toPoint())
        scene.contextMenuEvent(event)

        assert calls
        _args, kwargs = calls[-1]
        assert kwargs.get("holder_types")
        from _pva.base.nodes.holders import HOLDER_TYPES

        assert tuple(kwargs["holder_types"]) == HOLDER_TYPES

    def test_open_for_selection_no_op_unless_exactly_one_node(self, qapp) -> None:
        from _pva.base.nodes.constructors import GridScalarNode
        from _pva.views.canvas.scene import GraphView

        gmodel, scene, node_id = self._scene_with_grid_source()
        view = GraphView(scene)
        gmodel.select_many(())
        assert scene.open_acceptor_menu_for_selection(view) is False

        second = gmodel.add_node(GridScalarNode())
        gmodel.select_many((node_id, second))
        assert scene.open_acceptor_menu_for_selection(view) is False

    def test_open_for_selection_plotter_uses_holder_menu(
        self, qapp, monkeypatch
    ) -> None:
        """See ``test_plotter_events_dot_falls_through_to_holder_menu``
        for why this stubs ``build_holder_menu`` itself rather than
        ``QMenu.exec`` (shiboken ignores the latter for a plain
        instance)."""
        import _pva.views.canvas.scene as scene_module
        from _pva.base import Graph
        from _pva.base.nodes.holders import HOLDER_TYPES
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.models.graph import GraphModel
        from _pva.views.canvas.scene import GraphScene, GraphView

        gmodel = GraphModel(Graph())
        gmodel.subscribe()
        plotter_id = gmodel.add_node(XYZPlotterNode())
        scene = GraphScene(gmodel)
        view = GraphView(scene)
        gmodel.select(plotter_id)

        calls: list[tuple] = []

        class _StubMenu:
            def exec(self, *_a, **_k):
                return None

        def _stub_build_holder_menu(holder_types, on_holder, parent=None):
            calls.append((tuple(holder_types), on_holder))
            return _StubMenu()

        monkeypatch.setattr(
            scene_module, "build_holder_menu", _stub_build_holder_menu
        )

        assert scene.open_acceptor_menu_for_selection(view) is True
        holder_types, on_holder = calls[-1]
        assert holder_types == HOLDER_TYPES

        emitted: list[tuple] = []
        scene.holderRequested.connect(lambda *args: emitted.append(args))
        on_holder("Pick Point")
        assert emitted == [(plotter_id, "Pick Point")]

    def test_open_for_selection_collapsed_member_is_no_op(self, qapp) -> None:
        from _pva.views.canvas.scene import GraphView

        gmodel, scene, node_id = self._scene_with_grid_source()
        view = GraphView(scene)
        gmodel.add_group("G", [node_id], collapsed=True)
        gmodel.select(node_id)
        assert scene.open_acceptor_menu_for_selection(view) is False
