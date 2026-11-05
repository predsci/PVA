"""Tests for ``views/canvas_tab.py``'s :class:`CanvasTab`: the Canvas tab
carrying the selected node's position/port-side controls, canvas-wide
zoom, and the Actions dropdown (moved here from the Parameters pane
header).

Deliberately avoids importing ``_pva.base.nodes.{constructors,
functions, generators, materializers, primitives, snapshot}`` and
``_pva.app`` / ``_pva.controllers.*`` -- a stub ``PrimitiveNode`` and a
plain ``QGraphicsScene`` (not ``GraphScene``) keep this module safe
under the ungated ``offscreen_qapp`` fixture, mirroring
``test_canvas_background.py`` / ``test_canvas_navigation.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest
from PySide6.QtWidgets import QGraphicsScene

from _pva.base import Graph
from _pva.base.nodes.abc import FunctionNode, Kind, Port, PrimitiveNode
from _pva.models.graph import GraphModel
from _pva.views.canvas.scene import GraphScene, GraphView
from _pva.views.canvas_tab import CanvasTab
from _pva.views.menus import ACTION_SPECS, action_enablement
from _pva.views.spinboxes import CompactSpinBox
from _pva.views.style import compact_field_width


class _Stub(PrimitiveNode):
    """An ordinary primitive: no ports, one output -- supports port
    sides normally (the default)."""

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class _NoSidesStub(_Stub):
    """A node that opts out of per-node port-side placement (mirrors
    ``PlotterNode``'s fixed circular card)."""

    supports_port_sides: ClassVar[bool] = False


def _tab(gmodel: GraphModel) -> tuple[CanvasTab, GraphView]:
    view = GraphView(QGraphicsScene())
    bar = CanvasTab(gmodel, view)
    return bar, view


class _FakeHistory:
    """A duck-typed stand-in for ``HistoryController`` -- records every
    ``record(label, key=...)`` call instead of touching a real snapshot
    stack."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def record(self, label: str, *, key: object = None) -> None:
        self.calls.append((label, key))


class _RecordingEditing:
    """A duck-typed stand-in for ``GraphEditingController`` carrying
    only the two methods group mode calls -- records every
    call instead of touching the graph, so a test can assert the tab
    routed the edit through here rather than writing a member
    ``NodeModel`` directly.  Deliberately not ``_pva.controllers.
    editing.GraphEditingController`` itself (module docstring: this
    file stays import-free of ``_pva.controllers``).  ``history``
    is a :class:`_FakeHistory`, for the single-node X/Y
    branch's own recording (:meth:`~_pva.views.canvas_tab.CanvasTab.
    _record_position_edit`)."""

    def __init__(self) -> None:
        self.moved: list[tuple[int, float, float]] = []
        self.sides: list[tuple[int, str, str]] = []
        self.node_sides: list[tuple[tuple[int, ...], str | None, str | None]] = []
        self.port_sides: list[tuple[int, str, str]] = []
        self.placed: list[tuple[int, str, str, str]] = []
        self.history = _FakeHistory()

    def set_node_port_sides(
        self, node_ids, input_side, output_side, *, keep_overrides=False
    ) -> bool:
        self.node_sides.append((tuple(node_ids), input_side, output_side))
        return True

    def set_port_side(self, node_id: int, name: str, side: str) -> bool:
        self.port_sides.append((node_id, name, side))
        return True

    def place_port(self, node_id: int, role: str, name: str, side: str) -> bool:
        self.placed.append((node_id, role, name, side))
        return True

    def move_group(self, group_id: int, dx: float, dy: float) -> bool:
        self.moved.append((group_id, dx, dy))
        return True

    def set_group_port_sides(
        self, group_id: int, input_side: str, output_side: str
    ) -> bool:
        self.sides.append((group_id, input_side, output_side))
        return True


class _TwoInputs(FunctionNode):
    """Two input ports and an output."""

    def declare_ports(self):
        return (
            Port("x", (Kind("primitive"),)),
            Port("y", (Kind("primitive"),)),
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _group_tab(
    gmodel: GraphModel, editing: object | None = None
) -> tuple[CanvasTab, GraphView, GraphScene]:
    """Like :func:`_tab`, but over a real ``GraphScene`` (needed for
    ``group_frame_origin``) and an optional injected ``editing``."""
    scene = GraphScene(gmodel)
    view = GraphView(scene)
    tab = CanvasTab(gmodel, view, editing=editing)
    return tab, view, scene


class TestEmptySelection:
    def test_every_node_control_is_disabled(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        bar, _view = _tab(gmodel)
        assert bar.x_spin.isEnabled() is False
        assert bar.y_spin.isEnabled() is False
        assert bar.input_combo.isEnabled() is False
        assert bar.output_combo.isEnabled() is False


class TestSonificationIndicator:
    def test_hidden_by_default_and_shown_on_request(self, offscreen_qapp, restore_style):
        bar, _view = _tab(GraphModel(Graph()))
        assert bar.sonification_button.isVisibleTo(bar) is False
        bar.set_sonification_indicator(True)
        assert bar.sonification_button.isVisibleTo(bar) is True
        bar.set_sonification_indicator(False)
        assert bar.sonification_button.isVisibleTo(bar) is False

    def test_click_requests_the_toggle(self, offscreen_qapp, restore_style):
        bar, _view = _tab(GraphModel(Graph()))
        seen: list[bool] = []
        bar.sonificationToggleRequested.connect(lambda: seen.append(True))
        bar.set_sonification_indicator(True)
        bar.sonification_button.click()
        assert seen == [True]


class TestSingleSelection:
    def test_shows_position_and_edits_live(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.node_model(nid).set_position(12.0, 34.0)
        gmodel.select(nid)
        bar, _view = _tab(gmodel)

        assert bar.x_spin.isEnabled() is True
        assert bar.y_spin.isEnabled() is True
        assert bar.x_spin.value() == 12.0
        assert bar.y_spin.value() == 34.0

    def test_editing_x_calls_set_position(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.node_model(nid).set_position(12.0, 34.0)
        gmodel.select(nid)
        bar, _view = _tab(gmodel)

        bar.x_spin.setValue(99.0)
        assert gmodel.node_model(nid).position == (99.0, 34.0)

    def test_model_set_position_updates_the_spin(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.select(nid)
        bar, _view = _tab(gmodel)

        gmodel.node_model(nid).set_position(5.0, 6.0)
        assert bar.x_spin.value() == 5.0
        assert bar.y_spin.value() == 6.0

    def test_reselection_rewires_which_node_the_bar_follows(
        self, offscreen_qapp, restore_style
    ):
        """The bar is built with nothing selected (so the post-
        construction ``selectionChanged`` wiring is the only way values
        can arrive), then selection moves A -> B: the X spin re-targets
        B, and a later move of A (no longer selected) leaves it
        untouched.  The spin value alone cannot tell a leaked A
        connection apart from a clean one (``_refresh`` re-reads the
        selection either way), so the refresh counter is what proves
        A's ``positionChanged`` was disconnected on reselection."""

        class _CountingBar(CanvasTab):
            # Overridden at class level so every signal the bar connects
            # to ``self._refresh`` (including the per-node ones) lands
            # here -- re-pointing the attribute after the fact would not
            # redirect a connection Qt already holds.
            refreshes = 0

            def _refresh(self) -> None:
                type(self).refreshes += 1
                super()._refresh()

        gmodel = GraphModel(Graph())
        view = GraphView(QGraphicsScene())
        bar = _CountingBar(gmodel, view)

        a = gmodel.add_node(_Stub())
        b = gmodel.add_node(_Stub())
        gmodel.node_model(a).set_position(1.0, 2.0)
        gmodel.node_model(b).set_position(3.0, 4.0)

        gmodel.select(a)
        assert bar.x_spin.value() == 1.0

        gmodel.select(b)
        assert bar.x_spin.value() == 3.0

        before = _CountingBar.refreshes
        gmodel.node_model(a).set_position(99.0, 99.0)
        assert bar.x_spin.value() == 3.0
        assert _CountingBar.refreshes == before

    def test_combos_show_the_node_own_sides(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.node_model(nid).set_port_sides("top", "bottom")
        gmodel.select(nid)
        bar, _view = _tab(gmodel)

        assert bar.input_combo.isEnabled() is True
        assert bar.output_combo.isEnabled() is True
        assert bar.input_combo.currentData() == "top"
        assert bar.output_combo.currentData() == "bottom"


class TestSingleNodePositionRecordingKey:
    """The single-node X/Y branch must coalesce under a
    ``"position"``-tagged key, not ``"param"`` -- a real parameter
    could legitimately be named ``x``/``y``, and a namespace collision
    with a pane edit would wrongly merge two unrelated edits into one
    undo entry."""

    def test_x_and_y_edits_use_a_position_key(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.node_model(nid).set_position(0.0, 0.0)
        gmodel.select(nid)
        editing = _RecordingEditing()
        bar, _view, _scene = _group_tab(gmodel, editing)

        bar.x_spin.setValue(5.0)
        bar.y_spin.setValue(7.0)

        calls = editing.history.calls
        assert calls == [
            ("Move", ("position", nid, "x")),
            ("Move", ("position", nid, "y")),
        ]
        assert all(key[0] == "position" for _label, key in calls)
        assert not any(key[0] == "param" for _label, key in calls)


class TestMultiSelection:
    def test_xy_disabled_combos_enabled(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Stub())
        b = gmodel.add_node(_Stub())
        gmodel.select_many([a, b])
        bar, _view = _tab(gmodel)

        assert bar.x_spin.isEnabled() is False
        assert bar.y_spin.isEnabled() is False
        assert bar.input_combo.isEnabled() is True
        assert bar.output_combo.isEnabled() is True

    def test_blank_when_sides_disagree_shows_when_they_agree(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Stub())
        b = gmodel.add_node(_Stub())
        gmodel.node_model(a).set_port_sides("left", "right")
        gmodel.node_model(b).set_port_sides("top", "right")
        gmodel.select_many([a, b])
        bar, _view = _tab(gmodel)

        assert bar.input_combo.currentIndex() == -1  # left vs. top: disagree
        assert bar.output_combo.currentData() == "right"  # both agree

    def test_choosing_top_sets_input_side_on_both(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Stub())
        b = gmodel.add_node(_Stub())
        gmodel.select_many([a, b])
        bar, _view = _tab(gmodel)

        bar.input_combo.setCurrentIndex(bar.input_combo.findData("top"))

        assert gmodel.node_model(a).input_side == "top"
        assert gmodel.node_model(b).input_side == "top"
        # each node keeps its own other side (both defaulted "right").
        assert gmodel.node_model(a).output_side == "right"
        assert gmodel.node_model(b).output_side == "right"


class TestSupportsPortSidesGate:
    def test_a_node_without_support_disables_the_combos(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_NoSidesStub())
        gmodel.select(nid)
        bar, _view = _tab(gmodel)

        assert bar.input_combo.isEnabled() is False
        assert bar.output_combo.isEnabled() is False

    def test_one_unsupported_node_in_a_multi_selection_disables_both(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Stub())
        b = gmodel.add_node(_NoSidesStub())
        gmodel.select_many([a, b])
        bar, _view = _tab(gmodel)

        assert bar.input_combo.isEnabled() is False
        assert bar.output_combo.isEnabled() is False


class TestSideCombosListFourSides:
    def test_both_combos_list_all_four_sides_in_order(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        bar, _view = _tab(gmodel)
        sides = ["left", "top", "right", "bottom"]
        assert [
            bar.input_combo.itemData(i) for i in range(bar.input_combo.count())
        ] == sides
        assert [
            bar.output_combo.itemData(i) for i in range(bar.output_combo.count())
        ] == sides

    def test_choosing_right_inputs_when_output_is_already_right(
        self, offscreen_qapp, restore_style
    ):
        """Inputs and output may share a side -- choosing "Right" for
        Inputs on a node whose output is already Right sets both sides
        to "right" (inputs-first ordering is then
        the card geometry's job, covered by ``test_card_layout.py`` /
        ``test_canvas_background.py``)."""
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.select(nid)
        bar, _view = _tab(gmodel)

        bar.input_combo.setCurrentIndex(bar.input_combo.findData("right"))

        model = gmodel.node_model(nid)
        assert model.input_side == "right"
        assert model.output_side == "right"


class TestZoomControls:
    def test_zoom_spin_follows_view_set_zoom_percent(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        bar, view = _tab(gmodel)
        view.set_zoom_percent(250.0)
        assert bar.zoom_spin.value() == 250

    def test_editing_the_spin_zooms_the_view(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        bar, view = _tab(gmodel)
        bar.zoom_spin.setValue(150)
        assert view.transform().m11() == 1.5

    def test_buttons_are_icon_only_with_tooltips(self, offscreen_qapp, restore_style):
        from PySide6.QtCore import Qt

        bar, _view = _tab(GraphModel(Graph()))
        for button in (
            bar.reset_button,
            bar.fit_button,
            bar.fit_selection_button,
            bar.run_button,
            bar.reload_button,
            bar.settings_button,
        ):
            assert (
                button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
            )
            assert not button.icon().isNull()
            assert button.toolTip()

    def test_reload_and_settings_buttons_emit(self, offscreen_qapp, restore_style):
        bar, _view = _tab(GraphModel(Graph()))
        seen: list[str] = []
        bar.reloadRequested.connect(lambda: seen.append("reload"))
        bar.settingsRequested.connect(lambda: seen.append("settings"))
        assert not bar.reload_button.isEnabled()
        bar.set_reload_enabled(True)
        assert bar.reload_button.isEnabled()
        bar.reload_button.click()
        bar.settings_button.click()
        assert seen == ["reload", "settings"]

    def test_reset_button_resets_the_view(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        bar, view = _tab(gmodel)
        view.scale(3.0, 3.0)
        bar.reset_button.click()
        assert view.transform().m11() == 1.0

    @staticmethod
    def _tab_with_a_populated_scene(gmodel: GraphModel) -> tuple[CanvasTab, GraphView]:
        """A ``_tab``-alike carrying one real item -- ``QGraphicsView``
        does not take ownership of a scene passed to its constructor
        (a bare ``GraphView(QGraphicsScene())`` -- ``_tab``'s own
        shape -- lets the scene get garbage-collected the moment this
        function returns, silently turning ``view.scene()`` back to
        ``None``); ``view._scene_ref`` keeps it alive, mirroring
        ``test_canvas_navigation.py``'s ``_view()`` helper."""
        scene = QGraphicsScene()
        view = GraphView(scene)
        view._scene_ref = scene
        return CanvasTab(gmodel, view), view

    def test_fit_button_calls_fit_all(self, offscreen_qapp, restore_style):
        # An empty scene can't tell fit_all apart from reset_view -- both fall
        # back to the same identity transform -- so a real item is
        # needed to pin down fit_all's own scale (mirrors
        # test_canvas_navigation.py's TestFitAll).
        from PySide6.QtWidgets import QGraphicsRectItem

        gmodel = GraphModel(Graph())
        bar, view = self._tab_with_a_populated_scene(gmodel)
        view.resize(200, 200)
        view.scene().addItem(QGraphicsRectItem(0, 0, 20, 20))
        view.scale(3.0, 3.0)

        bar.fit_button.click()
        assert view.transform().m11() != 1.0

    def test_reset_button_still_resets_to_identity_with_items_present(
        self, offscreen_qapp, restore_style
    ):
        # The same populated scene as above: confirms Reset view and
        # Fit all are genuinely different operations, not that one
        # secretly falls back to the other.
        from PySide6.QtWidgets import QGraphicsRectItem

        gmodel = GraphModel(Graph())
        bar, view = self._tab_with_a_populated_scene(gmodel)
        view.resize(200, 200)
        view.scene().addItem(QGraphicsRectItem(0, 0, 20, 20))
        view.scale(3.0, 3.0)

        bar.reset_button.click()
        assert view.transform().m11() == 1.0

    def test_fit_selection_button_calls_fit_selection(
        self, offscreen_qapp, restore_style
    ):
        # A populated scene with
        # two widely separated items, one selected -- confirms the
        # button drives fit_selection (centers on the selected item),
        # not fit_all (which would center on both).
        #
        # An *explicit* scene rect, like test_canvas_navigation.py's
        # own ``_view()`` helper (not ``_tab_with_a_populated_scene``'s
        # implicit, items-derived one): a ``QGraphicsScene`` with no
        # explicit rect grows to bound every item ever added, and
        # ``QGraphicsView.centerOn`` inside ``fitInView`` computes the
        # scrollbar range it clamps against from the *pre-scale*
        # geometry -- against that huge implicit rect the clamp fires
        # long before the intended (small) target offset, and the view
        # centers somewhere else entirely.  A high
        # ``fit_selection_max_pct`` also keeps the natural fit under
        # the cap, so the post-fit re-clamp's own extra ``scale()``
        # call (which re-centers about the headless, cursor-position-
        # dependent ``AnchorUnderMouse`` anchor) never fires either.
        import math

        from PySide6.QtWidgets import QGraphicsRectItem, QGraphicsScene

        from _pva.views import style

        style.APP["fit_selection_max_pct"] = 100_000
        gmodel = GraphModel(Graph())
        scene = QGraphicsScene(-4000, -4000, 8000, 8000)
        view = GraphView(scene)
        view._scene_ref = scene
        bar = CanvasTab(gmodel, view)
        view.resize(200, 200)
        near = QGraphicsRectItem(0, 0, 20, 20)
        near.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        scene.addItem(near)
        far = QGraphicsRectItem(0, 0, 20, 20)
        far.setPos(2000, 2000)
        far.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        scene.addItem(far)
        near.setSelected(True)

        bar.fit_selection_button.click()

        expected_center = near.sceneBoundingRect().center()
        actual_center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(actual_center.x(), expected_center.x(), abs_tol=1.0)
        assert math.isclose(actual_center.y(), expected_center.y(), abs_tol=1.0)

    def test_run_button_and_auto_switch_present(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        bar, _view = _tab(gmodel)
        assert bar.run_button.text() == "Run"
        assert bar.auto_switch.text() == ""

    def test_run_button_emits_graph_action(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        bar, _view = _tab(gmodel)
        seen: list[str] = []
        bar.graphActionRequested.connect(seen.append)
        bar.run_button.click()
        assert seen == ["run"]

    def test_auto_switch_toggle_emits_and_set_auto_execute_does_not(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        bar, _view = _tab(gmodel)
        assert bar.auto_switch.isChecked() is False  # unchecked by default
        seen: list[bool] = []
        bar.autoExecuteToggled.connect(seen.append)
        bar.auto_switch.setChecked(True)
        assert seen == [True]
        bar.set_auto_execute(False)  # no re-emission
        assert seen == [True]
        assert bar.auto_switch.isChecked() is False


class TestActionsDropdown:
    """The Actions dropdown moved here from the Parameters
    pane header -- ``set_actions_enablement`` rebuilds the menu from an
    :func:`action_enablement` result, and a triggered action emits
    ``graphActionRequested``."""

    def test_set_actions_enablement_matches_action_specs(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        enablement = action_enablement(1, True, any_grouped=True)
        tab.set_actions_enablement(enablement)
        menu = tab.actions_button.menu()
        actions = {action.text(): action for action in menu.actions()}
        for key, label in ACTION_SPECS:
            assert actions[label].isEnabled() == enablement[key]

    def test_triggering_an_action_emits_graph_action_requested(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        tab.set_actions_enablement(action_enablement(1, True))
        seen: list[str] = []
        tab.graphActionRequested.connect(seen.append)
        menu = tab.actions_button.menu()
        evaluate_action = next(a for a in menu.actions() if a.text() == "Evaluate")
        evaluate_action.trigger()
        assert seen == ["evaluate"]

    _WHOLE_CANVAS_ACTIONS = (
        "Optimize Layout",
        "Run Graph",
        "Select Stale",
        "Select Cached",
        "Select Evaluating",
        "Select Errors",
    )

    def test_starts_fully_disabled_except_optimize_layout(
        self, offscreen_qapp, restore_style
    ):
        # "Optimize Layout", "Run Graph" and the select-by-state block
        # apply to the whole canvas too, so they alone start enabled.
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        menu = tab.actions_button.menu()
        assert all(
            action.isEnabled() == (action.text() in self._WHOLE_CANVAS_ACTIONS)
            for action in menu.actions()
            if not action.isSeparator()
        )

    def test_triggering_send_to_front_emits_key(self, offscreen_qapp, restore_style):
        """SCHEMA, "Groups" -- Stacking order: the Canvas tab's Actions
        dropdown carries the same ORDER_SPECS block as the node context
        menu -- a trigger emits the action key, not a live shortcut."""
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        tab.set_actions_enablement(action_enablement(1, True))
        seen: list[str] = []
        tab.graphActionRequested.connect(seen.append)
        menu = tab.actions_button.menu()
        action = next(a for a in menu.actions() if a.text() == "Send to Front")
        assert action.shortcut().isEmpty()
        action.trigger()
        assert seen == ["send_to_front"]


class TestSetGraphModel:
    """Rebinding onto a fresh ``GraphModel`` after a
    session load -- the predecessor ``CanvasBar`` was never rebound (a
    latent bug ``PaneDocks.rebind`` fixes via this method)."""

    def test_old_model_selection_no_longer_touches_the_spins(
        self, offscreen_qapp, restore_style
    ):
        class _CountingTab(CanvasTab):
            refreshes = 0

            def _refresh(self) -> None:
                type(self).refreshes += 1
                super()._refresh()

        old_model = GraphModel(Graph())
        view = GraphView(QGraphicsScene())
        tab = _CountingTab(old_model, view)

        new_model = GraphModel(Graph())
        tab.set_graph_model(new_model)

        old_node = old_model.add_node(_Stub())
        old_model.node_model(old_node).set_position(1.0, 2.0)
        before = _CountingTab.refreshes
        old_model.select(old_node)
        assert _CountingTab.refreshes == before  # old model's selection is inert

        new_node = new_model.add_node(_Stub())
        new_model.node_model(new_node).set_position(9.0, 9.0)
        new_model.select(new_node)
        assert tab.x_spin.value() == 9.0
        assert tab.y_spin.value() == 9.0

    def test_rebind_re_derives_controls_from_the_new_selection(
        self, offscreen_qapp, restore_style
    ):
        old_model = GraphModel(Graph())
        view = GraphView(QGraphicsScene())
        tab = CanvasTab(old_model, view)

        new_model = GraphModel(Graph())
        nid = new_model.add_node(_Stub())
        new_model.node_model(nid).set_position(5.0, 7.0)
        new_model.select(nid)

        tab.set_graph_model(new_model)
        assert tab.x_spin.value() == 5.0
        assert tab.y_spin.value() == 7.0


class TestRowPacking:
    """Multi-field rows pack their items left -- a trailing
    stretch instead of Qt spreading spare width between them (the
    button row, Position, Ports); single-editor cards (Zoom, Links)
    stretch their editor across the line instead."""

    @pytest.mark.parametrize("key", ["position", "ports"])
    def test_row_ends_in_a_stretch(self, offscreen_qapp, restore_style, key):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        row = tab.cards[key].line
        assert row is not None
        assert row.itemAt(row.count() - 1).spacerItem() is not None

    def test_button_row_stretch_precedes_the_right_end_buttons(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        row = tab.buttons_row
        assert row.itemAt(row.count() - 4).spacerItem() is not None
        assert row.itemAt(row.count() - 3).widget() is tab.sonification_button
        assert row.itemAt(row.count() - 2).widget() is tab.reload_button
        assert row.itemAt(row.count() - 1).widget() is tab.settings_button

    def test_button_row_order(self, offscreen_qapp, restore_style):
        tab, _view = _tab(GraphModel(Graph()))
        row = tab.buttons_row
        order = [row.itemAt(i).widget() for i in range(5)]
        assert order == [
            tab.actions_button,
            tab.reset_button,
            tab.fit_button,
            tab.fit_selection_button,
            tab.run_button,
        ]

    def test_toolbar_buttons_are_flat(self, offscreen_qapp, restore_style):
        from PySide6.QtCore import Qt

        from _pva.views.style import METRICS

        tab, _view = _tab(GraphModel(Graph()))
        icon_buttons = (
            tab.reset_button,
            tab.fit_button,
            tab.fit_selection_button,
            tab.run_button,
            tab.reload_button,
            tab.settings_button,
        )
        for button in (tab.actions_button, *icon_buttons):
            assert button.autoRaise()
            assert button.focusPolicy() == Qt.FocusPolicy.NoFocus
        size = int(METRICS["icon_size"])
        for button in icon_buttons:
            assert button.iconSize().width() == size
            assert button.iconSize().height() == size

    @pytest.mark.parametrize(
        ("key", "attr"), [("zoom", "zoom_spin"), ("links", "links_combo")]
    )
    def test_single_editor_stretches_across_the_line(
        self, offscreen_qapp, restore_style, key, attr
    ):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        line = tab.cards[key].line
        assert line.count() == 1
        assert line.itemAt(0).widget() is getattr(tab, attr)
        assert line.stretch(0) == 1


class TestRowCards:
    """Every row below the button row is a boxed ``ParamCard`` (the
    Parameter pane's row style) with a muted title, stacked in order
    after the button row."""

    def test_cards_follow_the_button_row_in_order(self, offscreen_qapp, restore_style):
        from _pva.views.cards import ParamCard

        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        assert tuple(tab.cards) == (
            "position",
            "ports",
            "port",
            "zoom",
            "links",
            "grid",
            "auto",
        )
        stack = tab.cards["position"].parentWidget().layout()
        assert stack.itemAt(0).layout() is tab.buttons_row
        stacked = [stack.itemAt(i).widget() for i in range(1, stack.count())]
        stacked = [w for w in stacked if isinstance(w, ParamCard)]
        assert stacked == list(tab.cards.values())
        for card in tab.cards.values():
            assert card.property("role") == "param_card"

    @pytest.mark.parametrize(
        ("key", "title"),
        [
            ("position", "Position"),
            ("ports", "Ports"),
            ("zoom", "Zoom"),
            ("links", "Links"),
            ("grid", "Grid"),
            ("auto", "Auto Evaluate"),
        ],
    )
    def test_card_title(self, offscreen_qapp, restore_style, key, title):
        from PySide6.QtWidgets import QLabel

        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        label = tab.cards[key].body.itemAt(0).widget()
        assert isinstance(label, QLabel)
        assert label.text() == title
        assert label.property("role") == "param_card_title"


class TestZoomSpinCompact:
    def test_zoom_spin_is_a_compact_spin_box(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        assert isinstance(tab.zoom_spin, CompactSpinBox)
        assert tab.zoom_spin.sizeHint().width() == compact_field_width(
            tab.zoom_spin.fontMetrics()
        )


class TestLinksCombo:
    """The Links combo (Curved / Angled / Straight, SCHEMA
    "Links") drives ``GraphScene.set_edge_style`` live; disabled under a
    plain ``QGraphicsScene`` (every other test in this module)."""

    def test_lists_three_styles_in_order(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        assert [
            tab.links_combo.itemData(i) for i in range(tab.links_combo.count())
        ] == ["curved", "angled", "straight"]

    def test_disabled_with_a_plain_scene(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab, _view = _tab(gmodel)
        assert tab.links_combo.isEnabled() is False

    def test_enabled_and_synced_with_a_graph_scene(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        scene = GraphScene(gmodel)
        view = GraphView(scene)
        tab = CanvasTab(gmodel, view)
        assert tab.links_combo.isEnabled() is True
        # The shipped default is whatever ``APP["edge_style"]`` says --
        # read it rather than pinning a literal, then sync to a
        # *different* style so the assertion cannot pass vacuously.
        from _pva.views.style import APP

        shipped = APP["edge_style"]
        assert tab.links_combo.currentData() == shipped
        other = next(s for s in ("curved", "angled", "straight") if s != shipped)
        scene.set_edge_style(other)
        assert tab.links_combo.currentData() == other

    def test_combo_changes_the_scene_style(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        scene = GraphScene(gmodel)
        view = GraphView(scene)
        tab = CanvasTab(gmodel, view)
        tab.links_combo.setCurrentIndex(tab.links_combo.findData("straight"))
        assert scene.edge_style == "straight"

    def test_session_load_rebinds_the_combo_onto_the_fresh_scene(
        self, offscreen_qapp, restore_style
    ):
        """A session load builds a *new*
        ``GraphScene`` and calls ``view.setScene(...)`` before
        ``set_graph_model`` reaches the tab -- the combo must stop
        driving the discarded scene and start driving the fresh one,
        carrying its own current choice forward (a load is not a fresh
        start)."""
        gmodel = GraphModel(Graph())
        scene = GraphScene(gmodel)
        view = GraphView(scene)
        tab = CanvasTab(gmodel, view)
        tab.links_combo.setCurrentIndex(tab.links_combo.findData("straight"))
        assert scene.edge_style == "straight"

        fresh_model = GraphModel(Graph())
        fresh_scene = GraphScene(fresh_model)
        view.setScene(fresh_scene)
        tab.set_graph_model(fresh_model)

        assert fresh_scene.edge_style == "straight"
        assert tab.links_combo.currentData() == "straight"

        # The old scene no longer drives (or is driven by) the combo.
        scene.set_edge_style("angled")
        assert tab.links_combo.currentData() == "straight"
        tab.links_combo.setCurrentIndex(tab.links_combo.findData("curved"))
        assert fresh_scene.edge_style == "curved"
        assert scene.edge_style == "angled"  # the old scene never saw this change


class TestNoCanvasBarModule:
    def test_canvas_tab_module_has_no_stack_with_bar(self):
        from _pva.views import canvas_tab

        assert not hasattr(canvas_tab, "stack_with_bar")

    def test_canvas_bar_module_no_longer_imports(self):
        with pytest.raises(ImportError):
            import _pva.views.canvas_bar  # noqa: F401


class TestGroupSelection:
    """A whole-group selection drives the group as a unit
    (module docstring's "Group mode") -- X/Y is the group's own visible
    frame corner and the side combos are the group's own boundary-port
    sides, both routed through an injected ``editing`` stand-in
    (:class:`_RecordingEditing`), never a member ``NodeModel``."""

    def test_group_mode_shows_corner_and_sides(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gid = gmodel.add_group(
            "G", [nid], collapsed=True, input_side="top", output_side="bottom"
        )
        gmodel.select_many([nid])
        editing = _RecordingEditing()
        tab, _view, scene = _group_tab(gmodel, editing)
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))

        card = scene.group_card(gid)
        assert tab.x_spin.isEnabled() is True
        assert tab.y_spin.isEnabled() is True
        assert tab.x_spin.value() == card.x()
        assert tab.y_spin.value() == card.y()
        assert tab.input_combo.isEnabled() is True
        assert tab.output_combo.isEnabled() is True
        assert tab.input_combo.currentData() == "top"
        assert tab.output_combo.currentData() == "bottom"

    def test_editing_xy_calls_move_group_with_delta_only(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.node_model(nid).set_position(10.0, 20.0)
        gid = gmodel.add_group("G", [nid], collapsed=True)
        gmodel.select_many([nid])
        editing = _RecordingEditing()
        tab, _view, scene = _group_tab(gmodel, editing)
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))

        corner_x, corner_y = scene.group_frame_origin(gid)
        tab.x_spin.setValue(corner_x + 30.0)
        assert editing.moved[-1] == (gid, 30.0, 0.0)
        # The stub never actually moves anything -- proves the tab
        # itself never touches the member NodeModel directly.
        assert gmodel.node_model(nid).position == (10.0, 20.0)

        tab.y_spin.setValue(corner_y - 5.0)
        assert editing.moved[-1] == (gid, 0.0, -5.0)

    def test_choosing_side_calls_set_group_port_sides_not_members(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gid = gmodel.add_group("G", [nid], collapsed=True)
        gmodel.select_many([nid])
        editing = _RecordingEditing()
        tab, _view, scene = _group_tab(gmodel, editing)
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))

        tab.input_combo.setCurrentIndex(tab.input_combo.findData("top"))
        assert editing.sides[-1] == (gid, "top", "right")
        # The member node's own sides are untouched -- group mode never
        # writes a member NodeModel directly.
        assert gmodel.node_model(nid).input_side == "left"
        assert gmodel.node_model(nid).output_side == "right"

        tab.output_combo.setCurrentIndex(tab.output_combo.findData("bottom"))
        assert editing.sides[-1] == (gid, "left", "bottom")

    def test_live_refresh_on_card_drag_and_member_move(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gmodel.node_model(nid).set_position(0.0, 0.0)
        gid = gmodel.add_group("G", [nid], collapsed=True)
        gmodel.select_many([nid])
        editing = _RecordingEditing()
        tab, _view, scene = _group_tab(gmodel, editing)
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))

        card = scene.group_card(gid)
        card.setPos(card.x() + 15.0, card.y() + 7.0)
        assert tab.x_spin.value() == card.x()
        assert tab.y_spin.value() == card.y()

        gmodel.node_model(nid).set_position(50.0, 60.0)
        origin = scene.group_frame_origin(gid)
        assert tab.x_spin.value() == origin[0]
        assert tab.y_spin.value() == origin[1]

    def test_partial_selection_and_stale_display_fall_back_to_node_mode(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Stub())
        b = gmodel.add_node(_Stub())
        gid = gmodel.add_group("G", [a, b], collapsed=True)
        editing = _RecordingEditing()
        tab, _view, scene = _group_tab(gmodel, editing)

        # A partial/multi selection's own display never claims "group"
        # kind in the first place (describe_selection's own job) -- a
        # "multi" display here must not be treated as group mode.
        gmodel.select_many([a, b])
        tab.set_selection_display(SimpleNamespace(kind="multi", group_id=None))
        assert tab._group_id() is None
        assert tab.x_spin.isEnabled() is False  # multi: xy disabled, as ever

        # A genuine group display goes stale the instant the live
        # selection changes underneath it (the firing-order guard --
        # the controller's own selection slot runs before this tab's).
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))
        assert tab._group_id() == gid
        gmodel.select_many([a])
        assert tab._group_id() is None
        assert tab.x_spin.isEnabled() is True  # falls back to node mode
        assert tab.x_spin.value() == gmodel.node_model(a).position[0]

    def test_set_graph_model_clears_group_mode(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gid = gmodel.add_group("G", [nid], collapsed=True)
        gmodel.select_many([nid])
        editing = _RecordingEditing()
        tab, _view, scene = _group_tab(gmodel, editing)
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))
        assert tab._group_id() == gid

        fresh_model = GraphModel(Graph())
        tab.set_graph_model(fresh_model)
        assert tab._group_id() is None
        assert tab._display is None

    def test_plain_scene_disables_xy_but_combos_work(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Stub())
        gid = gmodel.add_group(
            "G", [nid], collapsed=True, input_side="top", output_side="bottom"
        )
        gmodel.select_many([nid])
        editing = _RecordingEditing()
        view = GraphView(QGraphicsScene())
        tab = CanvasTab(gmodel, view, editing=editing)
        tab.set_selection_display(SimpleNamespace(kind="group", group_id=gid))

        assert tab._group_id() == gid  # group mode is still active…
        assert tab.x_spin.isEnabled() is False  # …but no frame origin exists
        assert tab.y_spin.isEnabled() is False
        assert tab.input_combo.isEnabled() is True
        assert tab.output_combo.isEnabled() is True
        assert tab.input_combo.currentData() == "top"
        assert tab.output_combo.currentData() == "bottom"

        tab.input_combo.setCurrentIndex(tab.input_combo.findData("left"))
        assert editing.sides[-1] == (gid, "left", "bottom")


class TestAutoEvaluateRow:
    def test_switch_is_not_in_the_button_row(self, offscreen_qapp, restore_style):
        tab, _view = _tab(GraphModel(Graph()))
        row = tab.buttons_row
        order = [row.itemAt(i).widget() for i in range(row.count())]
        assert tab.auto_switch not in order
        assert order.index(tab.run_button) < order.index(tab.reload_button)

    def test_switch_is_the_last_card_in_the_stack(self, offscreen_qapp, restore_style):
        from PySide6.QtWidgets import QLabel, QScrollArea

        from _pva.views.cards import ParamCard

        tab, _view = _tab(GraphModel(Graph()))
        card = tab.cards["auto"]
        assert isinstance(card, ParamCard)
        label = card.body.itemAt(0).widget()
        assert isinstance(label, QLabel)
        assert label.text() == "Auto Evaluate"
        assert card.line.itemAt(0).widget() is tab.auto_switch
        assert tuple(tab.cards)[-1] == "auto"
        scroll = tab.findChild(QScrollArea)
        assert scroll.widget().isAncestorOf(card)
        layout = tab.layout()
        assert layout.count() == 1 and layout.itemAt(0).widget() is scroll

    def test_switch_has_no_text_and_keeps_its_tooltip(
        self, offscreen_qapp, restore_style
    ):
        tab, _view = _tab(GraphModel(Graph()))
        assert tab.auto_switch.text() == ""
        assert "Auto Execution" in tab.auto_switch.toolTip()


class TestPortCard:
    @staticmethod
    def _rig(editing=None):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_TwoInputs())
        gmodel.select(nid)
        tab, _view, scene = _group_tab(gmodel, editing)
        return gmodel, nid, tab, scene

    def test_hidden_until_a_port_is_selected(self, offscreen_qapp, restore_style):
        _gmodel, _nid, tab, _scene = self._rig()
        assert tab.cards["port"].isHidden()

    def test_appears_and_shows_the_effective_side(self, offscreen_qapp, restore_style):
        gmodel, nid, tab, scene = self._rig()
        gmodel.node_model(nid).set_port_side("y", "top")
        scene.portSelectionChanged.emit((nid, "input", "y"))
        assert not tab.cards["port"].isHidden()
        assert tab.port_combo.currentData() == "top"
        assert "input y" in tab.port_label.text()
        scene.portSelectionChanged.emit((nid, "input", "x"))
        assert tab.port_combo.currentData() == "left"
        scene.portSelectionChanged.emit((nid, "output", "out"))
        assert tab.port_combo.currentData() == "right"
        assert tab.port_label.text().endswith("output")
        scene.portSelectionChanged.emit(None)
        assert tab.cards["port"].isHidden()

    def test_hidden_when_the_node_is_not_the_selection(
        self, offscreen_qapp, restore_style
    ):
        gmodel, nid, tab, scene = self._rig()
        other = gmodel.add_node(_TwoInputs())
        gmodel.select(other)
        scene.portSelectionChanged.emit((nid, "input", "x"))
        assert tab.cards["port"].isHidden()

    def test_input_choice_calls_the_editing_stub(self, offscreen_qapp, restore_style):
        editing = _RecordingEditing()
        _gmodel, nid, tab, scene = self._rig(editing)
        scene.portSelectionChanged.emit((nid, "input", "y"))
        tab.port_combo.setCurrentIndex(tab.port_combo.findData("bottom"))
        assert editing.placed == [(nid, "input", "y", "bottom")]
        assert editing.port_sides == []
        assert editing.node_sides == []

    def test_output_choice_edits_the_output_side(self, offscreen_qapp, restore_style):
        editing = _RecordingEditing()
        _gmodel, nid, tab, scene = self._rig(editing)
        scene.portSelectionChanged.emit((nid, "output", "out"))
        tab.port_combo.setCurrentIndex(tab.port_combo.findData("top"))
        assert editing.placed == [(nid, "output", "out", "top")]
        assert editing.node_sides == []
        assert editing.port_sides == []

    def test_ports_dropdowns_call_set_node_port_sides(
        self, offscreen_qapp, restore_style
    ):
        editing = _RecordingEditing()
        _gmodel, nid, tab, _scene = self._rig(editing)
        tab.input_combo.setCurrentIndex(tab.input_combo.findData("top"))
        tab.output_combo.setCurrentIndex(tab.output_combo.findData("bottom"))
        assert editing.node_sides == [((nid,), "top", None), ((nid,), None, "bottom")]

    def test_card_follows_a_side_change_made_elsewhere(
        self, offscreen_qapp, restore_style
    ):
        gmodel, nid, tab, scene = self._rig()
        scene.portSelectionChanged.emit((nid, "input", "x"))
        gmodel.node_model(nid).set_port_side("x", "right")
        assert tab.port_combo.currentData() == "right"


class TestGridCard:
    @staticmethod
    def _saved_text() -> str | None:
        from _pva.views.style import stylesheet_path

        path = stylesheet_path()
        return path.read_text() if path.exists() else None

    def test_switches_start_from_the_style_tokens(self, offscreen_qapp, restore_style):
        from _pva.views.style import APP

        APP["show_grid"] = True
        APP["snap_nodes"] = True
        APP["snap_links"] = False
        tab, _view = _tab(GraphModel(Graph()))
        assert tab.grid_switch.isChecked()
        assert tab.snap_nodes_switch.isChecked()
        assert not tab.snap_links_switch.isChecked()
        assert tab.snap_nodes_switch.isEnabled()

    def test_show_grid_persists_and_gates_the_snap_switches(
        self, offscreen_qapp, restore_style
    ):
        from _pva.views.style import APP

        APP["show_grid"] = True
        tab, _view = _tab(GraphModel(Graph()))
        tab.grid_switch.setChecked(False)
        assert APP["show_grid"] is False
        assert "show_grid = false" in self._saved_text()
        assert not tab.snap_nodes_switch.isEnabled()
        assert not tab.snap_links_switch.isEnabled()
        tab.grid_switch.setChecked(True)
        assert APP["show_grid"] is True
        assert tab.snap_nodes_switch.isEnabled()
        assert tab.snap_links_switch.isEnabled()

    def test_snap_nodes_toggle_sets_the_token(self, offscreen_qapp, restore_style):
        from _pva.views.style import APP

        APP["snap_nodes"] = False
        tab, _view = _tab(GraphModel(Graph()))
        tab.snap_nodes_switch.setChecked(True)
        assert APP["snap_nodes"] is True
        assert "snap_nodes = true" in self._saved_text()

    def test_toggle_repaints_the_view(self, offscreen_qapp, restore_style):
        tab, view = _tab(GraphModel(Graph()))
        calls: list[int] = []
        viewport = view.viewport()
        original = viewport.update
        viewport.update = lambda *a: (calls.append(1), original(*a))[1]
        tab.snap_links_switch.setChecked(not tab.snap_links_switch.isChecked())
        assert calls

    def test_refresh_style_resyncs_without_writing(self, offscreen_qapp, restore_style):
        from _pva.views.style import APP

        tab, _view = _tab(GraphModel(Graph()))
        before = self._saved_text()
        APP["show_grid"] = False
        APP["snap_links"] = True
        tab.refresh_style()
        assert not tab.grid_switch.isChecked()
        assert tab.snap_links_switch.isChecked()
        assert not tab.snap_nodes_switch.isEnabled()
        assert self._saved_text() == before
