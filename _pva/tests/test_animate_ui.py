"""Tests for views/animate_ui.py: AnimateEditor (SCHEMA, "Animations").

Offscreen: every viewport is a plain fake exposing only
``plotter.window_size``, never a real ``PlotViewport``/``QtPlot3d`` --
this module (like ``controllers/animate.py``) imports pyvista
transitively through ``base/plot3d.py``, but no test here ever
constructs a real VTK plotter, so the dual-Qt segfault
``conftest.py``'s ``offscreen_qapp`` docstring warns about for
``controllers/*`` never materializes -- only *importing* pyvista is
harmless; constructing a real render window is the actual risk.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt

from _pva.base.animation import Driver
from _pva.base.graph import Graph
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.base.nodes.shapes import SphereNode
from _pva.base.settings import Settings, _SettingsSingleton
from _pva.controllers.animate import AnimateController
from _pva.models.graph import GraphModel
from _pva.models.terminal import TerminalModel
from _pva.views.animate_ui import (
    AnimateEditor,
    DriverCard,
    DriverCardList,
    render_eta_text,
)


@pytest.fixture(autouse=True)
def _settings_singleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _SettingsSingleton, "instance", Settings(path=tmp_path / "s.yaml")
    )


class FakePlotter:
    def __init__(self, window_size: tuple[int, int] = (640, 480)) -> None:
        self.window_size = window_size


class FakeViewport:
    def __init__(self, window_size: tuple[int, int] = (640, 480)) -> None:
        self.plotter = FakePlotter(window_size)


class FakeDispatch:
    def request_pass(self) -> None:
        pass

    def evaluate_many(self, ids) -> None:
        pass


def _editor_over(
    graph: Graph,
    window_size: tuple[int, int] = (640, 480),
    *,
    clock=None,
    camera_views=None,
):
    """Build a model/controller/editor triple over an already-populated
    ``graph`` -- the shared tail of :func:`_build`."""
    model = GraphModel(graph)
    model.subscribe()
    terminal = TerminalModel()
    viewport = FakeViewport(window_size)
    controller = AnimateController(
        model,
        dispatch=FakeDispatch(),
        viewport_for_plotter=lambda pid: viewport,
        terminal_model=terminal,
        spawn=lambda: None,
    )
    editor_kwargs = {} if clock is None else {"clock": clock}
    if camera_views is not None:
        editor_kwargs["camera_views"] = camera_views
    editor = AnimateEditor(
        model,
        controller,
        main_plotter_id=lambda: graph.main_plotter_id,
        viewport_for_plotter=lambda pid: viewport,
        **editor_kwargs,
    )
    return model, controller, editor


def _build(window_size: tuple[int, int] = (640, 480), *, clock=None, camera_views=None):
    graph = Graph()
    sid = graph.add_node(SphereNode())
    ptid = graph.add_node(XYZPlotterNode())
    graph.main_plotter_id = ptid
    model, controller, editor = _editor_over(
        graph, window_size, clock=clock, camera_views=camera_views
    )
    return graph, model, controller, editor, sid, ptid


def _add_animation(graph: Graph, sid: int, name: str = "orbit") -> int:
    driver = Driver(
        node_id=sid,
        param="radius",
        component=None,
        mode="range",
        start=1.0,
        stop=2.0,
        steps=3,
        values=(),
    )
    anim = graph.add_animation(name, None, [driver])
    return anim.id


class TestAnimationList:
    def test_lists_the_graphs_animations(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        _add_animation(graph, sid, "orbit")
        editor._rebuild_list()
        names = [editor._list.item(i).text() for i in range(editor._list.count())]
        assert names == ["orbit"]


class TestWindowKind:
    def test_window_is_not_a_tool_window(self, offscreen_qapp):
        _graph, _model, _controller, editor, _sid, _ptid = _build()
        kind = editor.windowFlags() & Qt.WindowType.WindowType_Mask
        assert kind == Qt.WindowType.Window


class TestNewAnimation:
    def test_seeds_size_from_the_injected_viewport(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build(window_size=(800, 450))
        editor._on_new_animation()
        assert editor._editing_id is not None
        anim = graph.animation(editor._editing_id)
        assert (anim.width, anim.height) == (800, 450)

    def test_odd_viewport_size_is_rounded_down_to_even(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build(window_size=(1023, 767))
        editor._on_new_animation()
        assert editor._editing_id is not None
        assert not editor._error.isVisible()
        anim = graph.animation(editor._editing_id)
        assert (anim.width, anim.height) == (1022, 766)

    def test_adds_a_named_animation_to_the_graph(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        before = len(graph.animations())
        editor._on_new_animation()
        assert len(graph.animations()) == before + 1

    def test_new_animation_has_zero_drivers_and_lands_on_general(
        self, offscreen_qapp
    ):
        from _pva.views.animate_ui import _TAB_GENERAL

        graph, model, controller, editor, sid, ptid = _build()

        editor._on_new_animation()

        assert editor._editing_id is not None
        anim = graph.animation(editor._editing_id)
        assert len(anim.drivers) == 0
        assert editor._frames_label.text() == "0 frames"
        assert editor._render_button.isEnabled() is False
        assert editor._apply_frame_button.isEnabled() is False
        assert editor._tabs.currentIndex() == _TAB_GENERAL


class TestDriverBuilder:
    def test_adding_a_driver_commits_to_the_graph_model(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        assert len(graph.animation(anim_id).drivers) == 1

        idx = editor._driver_node_combo.findData(sid)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("radius")
        editor._driver_param_combo.setCurrentIndex(pidx)
        editor._float_start.setValue(1.0)
        editor._float_stop.setValue(3.0)
        editor._float_steps.setValue(5)

        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        assert len(anim.drivers) == 2
        assert anim.drivers[1].param == "radius"
        assert anim.drivers[1].start == 1.0
        assert anim.drivers[1].stop == 3.0
        assert anim.drivers[1].steps == 5


class TestNewDriverButton:
    def test_disabled_with_no_animation_selected(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        assert editor._new_driver_button.isEnabled() is False

    def test_enabled_once_an_animation_is_loaded(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        assert editor._new_driver_button.isEnabled() is True

    def test_clicking_switches_to_drivers_and_resets_the_builder(
        self, offscreen_qapp
    ):
        from _pva.views.animate_ui import _TAB_DRIVERS, _TAB_GENERAL

        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._driver_list.select(0)  # editing driver 0
        editor._tabs.setCurrentIndex(_TAB_GENERAL)

        editor._new_driver_button.click()

        assert editor._tabs.currentIndex() == _TAB_DRIVERS
        assert editor._driver_submit_button.text() == "Add driver"
        assert editor._driver_hint.text() == "New driver"
        assert editor._driver_editing_index is None


class TestCombineFrameCountCaption:
    def test_changing_combine_updates_the_caption(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        assert editor._frames_label.text() == "3 frames"

        # A second driver of equal length makes "zipped" meaningful.
        second = Driver(
            node_id=sid,
            param="theta_resolution",
            component=None,
            mode="list",
            start=None,
            stop=None,
            steps=None,
            values=(10, 20, 30),
        )
        anim = graph.animation(anim_id)
        model.update_animation(anim_id, drivers=[*anim.drivers, second])
        editor._load_animation(anim_id)
        assert editor._frames_label.text() == "9 frames"  # nested: 3 x 3

        idx = editor._combine_combo.findData("zipped")
        editor._combine_combo.setCurrentIndex(idx)
        assert editor._frames_label.text() == "3 frames"  # zipped: common length
        assert graph.animation(anim_id).combine == "zipped"


class TestInlineValidationError:
    def test_a_duplicate_name_shows_in_the_error_label_without_committing(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        _add_animation(graph, sid, "orbit")
        second_id = _add_animation(graph, sid, "flyby")
        editor._load_animation(second_id)

        editor._name_edit.setText("orbit")
        editor._name_edit.editingFinished.emit()

        assert editor._error.isHidden() is False
        assert graph.animation(second_id).name == "flyby"  # unchanged


class TestRebind:
    def test_rebind_repoints_the_graph_model_and_clears_selection(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        assert editor._editing_id == anim_id

        fresh_graph = Graph()
        fresh_model = GraphModel(fresh_graph)
        fresh_model.subscribe()
        editor.rebind(fresh_model)

        assert editor._graph_model is fresh_model
        assert editor._editing_id is None
        assert editor._list.count() == 0


class TestTitleWatching:
    def test_rename_updates_driver_node_combo_and_driver_cards(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        model.node_model(sid).title = "Renamed Sphere"

        idx = editor._driver_node_combo.findData(sid)
        assert editor._driver_node_combo.itemText(idx) == "Renamed Sphere"
        assert editor._driver_list.count() == 1
        assert "Renamed Sphere" in editor._driver_list.card(0).title_text()

    def test_rename_updates_the_plotter_combo(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()

        model.node_model(ptid).title = "Renamed Plotter"

        idx = editor._plotter_combo.findData(ptid)
        assert editor._plotter_combo.itemText(idx) == "Renamed Plotter"

    def test_unwire_disconnects_title_watches(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        assert sid in editor._title_watched

        editor._unwire_model_signals()

        assert editor._title_watched == set()
        # A rename after unwiring must not reach the (now-disconnected)
        # editor -- exercised by not raising and leaving the combo stale.
        model.node_model(sid).title = "Should Not Propagate"
        idx = editor._driver_node_combo.findData(sid)
        assert editor._driver_node_combo.itemText(idx) != "Should Not Propagate"


class TestDriverCardList:
    def test_card_shows_the_parameter_label_not_its_internal_name(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        assert isinstance(editor._driver_list, DriverCardList)
        assert editor._driver_list.count() == 1
        card = editor._driver_list.card(0)
        assert isinstance(card, DriverCard)
        assert "Radius" in card.title_text()  # the label
        assert "radius" not in card.title_text()  # never the internal name

    def test_selecting_a_card_loads_it_into_the_builder(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        editor._driver_list.select(0)

        assert editor._driver_editing_index == 0
        assert editor._driver_submit_button.text() == "Update driver"
        assert editor._float_start.value() == pytest.approx(1.0)
        assert editor._float_stop.value() == pytest.approx(2.0)

    def test_adding_a_driver_refreshes_the_card_list(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        assert editor._driver_list.count() == 1

        idx = editor._driver_node_combo.findData(sid)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("theta_resolution")
        editor._driver_param_combo.setCurrentIndex(pidx)
        editor._int_start.setValue(10)
        editor._int_stop.setValue(20)
        editor._int_stride.setValue(5)

        editor._on_driver_submit()

        assert editor._driver_list.count() == 2

    def test_removing_a_driver_refreshes_the_card_list(self, offscreen_qapp):
        # validate_animation refuses zero drivers, so this needs a
        # second driver first -- removing an animation's only driver is
        # covered separately below.
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        second = Driver(
            node_id=sid,
            param="theta_resolution",
            component=None,
            mode="list",
            start=None,
            stop=None,
            steps=None,
            values=(10, 20, 30),
        )
        anim = graph.animation(anim_id)
        model.update_animation(anim_id, drivers=[*anim.drivers, second])
        editor._load_animation(anim_id)
        assert editor._driver_list.count() == 2

        editor._driver_list.select(0)
        editor._on_driver_remove()

        assert editor._driver_list.count() == 1
        assert len(graph.animation(anim_id).drivers) == 1

    def test_selecting_a_card_switches_to_the_drivers_tab(self, offscreen_qapp):
        from _pva.views.animate_ui import _TAB_DRIVERS, _TAB_GENERAL

        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._tabs.setCurrentIndex(_TAB_GENERAL)

        editor._driver_list.select(0)

        assert editor._tabs.currentIndex() == _TAB_DRIVERS

    def test_removing_the_only_driver_is_accepted_and_disables_render(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._driver_list.select(0)

        editor._on_driver_remove()

        assert graph.animation(anim_id).drivers == ()
        assert editor._driver_list.count() == 0
        assert editor._render_button.isEnabled() is False
        assert editor._apply_frame_button.isEnabled() is False


class TestListOnlyKindForcesListMode:
    def test_bool_kind_forces_list_and_disables_range_and_delta(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        idx = editor._driver_node_combo.findData(ptid)
        editor._driver_node_combo.setCurrentIndex(idx)
        # Neither XYZPlotterNode nor Sphere declares a BOOL-kind
        # parameter, so build a small BOOL-bearing stand-in node instead.
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import ParamKind, Parameter, ParameterSet

        class HasBool(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("flag", ParamKind.BOOL, True)])

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs):
                return None

        bool_id = graph.add_node(HasBool())
        editor._rebuild_driver_node_combo()
        idx = editor._driver_node_combo.findData(bool_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("flag")
        editor._driver_param_combo.setCurrentIndex(pidx)

        assert editor._driver_mode_combo.currentData() == "list"
        range_item = editor._driver_mode_combo.model().item(
            editor._driver_mode_combo.findData("range")
        )
        delta_item = editor._driver_mode_combo.model().item(
            editor._driver_mode_combo.findData("delta")
        )
        assert not (range_item.flags() & Qt.ItemFlag.ItemIsEnabled)
        assert not (delta_item.flags() & Qt.ItemFlag.ItemIsEnabled)


class TestWindowDriverForm:
    """The window (INTRANGE/RANGE) driver form: Start/Stop pair spins,
    Full range from bounds, and ``lo:hi`` list tokens."""

    @staticmethod
    def _window_node(minimum=0, maximum=10, value=(0, 0)):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import ParamKind, Parameter, ParameterSet

        class HasWindow(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    [
                        Parameter(
                            "window",
                            ParamKind.INTRANGE,
                            value,
                            minimum=minimum,
                            maximum=maximum,
                        )
                    ]
                )

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs):
                return None

        return HasWindow()

    def test_param_combo_lists_window_parameters_with_kind_badge(self, offscreen_qapp):
        from _pva.views.macro_ui import _KIND_ROLE

        graph, model, controller, editor, sid, ptid = _build()
        win_id = graph.add_node(self._window_node())
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(win_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("window")
        assert pidx >= 0
        item = editor._driver_param_combo.model().item(pidx)
        assert item.data(_KIND_ROLE) == "INTRANGE"

    def test_window_range_form_round_trips_a_pair_driver(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        win_id = graph.add_node(self._window_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(win_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("window")
        editor._driver_param_combo.setCurrentIndex(pidx)

        editor._window_int_start_lo.setValue(0)
        editor._window_int_start_hi.setValue(0)
        editor._window_int_stop_lo.setValue(4)
        editor._window_int_stop_hi.setValue(4)
        editor._window_int_stride.setValue(1)

        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        driver = anim.drivers[-1]
        assert driver.param == "window"
        assert driver.start == (0, 0)
        assert driver.stop == (4, 4)
        assert driver.steps == 1

        card = editor._driver_list.card(editor._driver_list.count() - 1)
        assert card.detail_text() == "range (0, 0)..(4, 4) x1"

        editor._driver_list.select(editor._driver_list.count() - 1)
        assert editor._window_int_start_lo.value() == 0
        assert editor._window_int_start_hi.value() == 0
        assert editor._window_int_stop_lo.value() == 4
        assert editor._window_int_stop_hi.value() == 4

    def test_full_range_fills_window_pairs_from_bounds(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        win_id = graph.add_node(self._window_node(minimum=0, maximum=10))
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(win_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("window")
        editor._driver_param_combo.setCurrentIndex(pidx)

        assert editor._window_full_range_button.isHidden() is False
        editor._on_full_range()

        assert editor._window_int_start_lo.value() == 0
        assert editor._window_int_start_hi.value() == 0
        assert editor._window_int_stop_lo.value() == 10
        assert editor._window_int_stop_hi.value() == 10
        assert editor._window_int_stride.value() == 1

    def test_window_list_values_parse_lo_hi_tokens(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        win_id = graph.add_node(self._window_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(win_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("window")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("list")
        editor._driver_mode_combo.setCurrentIndex(midx)

        editor._driver_values_edit.setText("0:0, 5:5")
        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        driver = anim.drivers[-1]
        assert driver.mode == "list"
        assert driver.values == ((0, 0), (5, 5))

    def test_malformed_window_list_token_shows_inline_error(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        win_id = graph.add_node(self._window_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(win_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("window")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("list")
        editor._driver_mode_combo.setCurrentIndex(midx)

        editor._driver_values_edit.setText("0-0, 5:5")
        editor._on_driver_submit()

        assert editor._error.isHidden() is False
        assert len(graph.animation(anim_id).drivers) == 1  # unchanged


class TestDeltaDriverForm:
    """The Delta mode builder pages (INT/FLOAT/DATETIME/window/CHOICE)
    and the mode combo's Range -> Delta -> List fallback."""

    @staticmethod
    def _delta_node(choice_labels=None):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import ParamKind, Parameter, ParameterSet

        class HasDeltaKinds(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    [
                        Parameter(
                            "when",
                            ParamKind.DATETIME,
                            "2024-01-01T00:00:00",
                            minimum="2024-01-01T00:00:00",
                            maximum="2024-01-05T00:00:00",
                        ),
                        Parameter(
                            "window",
                            ParamKind.INTRANGE,
                            (0, 2),
                            minimum=0,
                            maximum=20,
                        ),
                        Parameter(
                            "choice",
                            ParamKind.CHOICE,
                            "b",
                            choices=["a", "b", "c"],
                            choice_labels=choice_labels,
                        ),
                        Parameter("flag", ParamKind.BOOL, True),
                    ]
                )

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs):
                return None

        return HasDeltaKinds()

    def test_int_delta_round_trip_through_form_graph_card_and_reload(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        idx = editor._driver_node_combo.findData(sid)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("theta_resolution")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("delta")
        editor._driver_mode_combo.setCurrentIndex(midx)

        editor._delta_int_start.setValue(10)
        editor._delta_int_delta.setValue(5)
        editor._delta_int_count.setValue(3)

        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        driver = anim.drivers[-1]
        assert driver.mode == "delta"
        assert driver.start == 10
        assert driver.delta == 5
        assert driver.steps == 3

        card = editor._driver_list.card(editor._driver_list.count() - 1)
        assert card.detail_text() == "delta 10 by 5 x3"

        editor._driver_list.select(editor._driver_list.count() - 1)
        assert editor._delta_int_start.value() == 10
        assert editor._delta_int_delta.value() == 5
        assert editor._delta_int_count.value() == 3

    def test_datetime_delta_stored_in_seconds_with_unit_combo(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(node_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("when")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("delta")
        editor._driver_mode_combo.setCurrentIndex(midx)

        editor._delta_dt_start.set_optional_value("2024-01-01T00:00:00")
        editor._delta_dt_delta.setValue(2.0)
        hidx = editor._delta_dt_unit.findText("hours")
        editor._delta_dt_unit.setCurrentIndex(hidx)
        editor._delta_dt_count.setValue(3)

        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        driver = anim.drivers[-1]
        assert driver.mode == "delta"
        assert driver.delta == 7200

        editor._driver_list.select(editor._driver_list.count() - 1)
        assert editor._delta_dt_delta.value() == pytest.approx(2.0)
        assert editor._delta_dt_unit.currentText() == "hours"

    def test_negative_datetime_delta_loads_with_hours_unit(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        driver = Driver(
            node_id=node_id,
            param="when",
            component=None,
            mode="delta",
            start="2024-01-01T02:00:00",
            stop=None,
            steps=3,
            delta=-3600,
            values=(),
        )
        anim = graph.animation(anim_id)
        model.update_animation(anim_id, drivers=[*anim.drivers, driver])
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        editor._driver_list.select(editor._driver_list.count() - 1)

        assert editor._delta_dt_delta.value() == pytest.approx(-1.0)
        assert editor._delta_dt_unit.currentText() == "hours"

    def test_delta_150_seconds_loads_and_update_keeps_150(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        driver = Driver(
            node_id=node_id,
            param="when",
            component=None,
            mode="delta",
            start="2024-01-01T00:00:00",
            stop=None,
            steps=3,
            delta=150,
            values=(),
        )
        anim = graph.animation(anim_id)
        model.update_animation(anim_id, drivers=[*anim.drivers, driver])
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        editor._driver_list.select(editor._driver_list.count() - 1)

        assert editor._delta_dt_delta.value() == pytest.approx(150.0)
        assert editor._delta_dt_unit.currentText() == "seconds"

        editor._on_driver_submit()

        updated = graph.animation(anim_id).drivers[-1]
        assert updated.delta == 150

    def test_intrange_pair_delta_round_trip(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(node_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("window")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("delta")
        editor._driver_mode_combo.setCurrentIndex(midx)

        editor._delta_wint_start_lo.setValue(0)
        editor._delta_wint_start_hi.setValue(2)
        editor._delta_wint_delta_lo.setValue(1)
        editor._delta_wint_delta_hi.setValue(1)
        editor._delta_wint_count.setValue(3)

        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        driver = anim.drivers[-1]
        assert driver.start == (0, 2)
        assert driver.delta == (1, 1)
        assert driver.steps == 3

        editor._driver_list.select(editor._driver_list.count() - 1)
        assert editor._delta_wint_start_lo.value() == 0
        assert editor._delta_wint_start_hi.value() == 2
        assert editor._delta_wint_delta_lo.value() == 1
        assert editor._delta_wint_delta_hi.value() == 1

    def test_choice_delta_start_combo_uses_choice_labels(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node({"a": "Alpha", "c": "Gamma"}))
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(node_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("choice")
        editor._driver_param_combo.setCurrentIndex(pidx)

        combo = editor._delta_choice_start
        items = [combo.itemText(i) for i in range(combo.count())]
        assert items == ["Alpha", "b", "Gamma"]
        assert combo.currentData() == "b"
        assert [combo.itemData(i) for i in range(combo.count())] == ["a", "b", "c"]

    def test_choice_delta_start_combo_populated_from_choices(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(node_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("choice")
        editor._driver_param_combo.setCurrentIndex(pidx)

        items = [
            editor._delta_choice_start.itemText(i)
            for i in range(editor._delta_choice_start.count())
        ]
        assert items == ["a", "b", "c"]
        # The parameter's current value ("b") is preselected.
        assert editor._delta_choice_start.currentData() == "b"

        midx = editor._driver_mode_combo.findData("delta")
        editor._driver_mode_combo.setCurrentIndex(midx)
        editor._delta_choice_delta.setValue(1)
        editor._delta_choice_count.setValue(2)

        editor._on_driver_submit()

        anim = graph.animation(anim_id)
        driver = anim.drivers[-1]
        assert driver.start == "b"
        assert driver.delta == 1
        assert driver.steps == 2

    def test_delta_entry_disabled_for_bool(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(node_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("flag")
        editor._driver_param_combo.setCurrentIndex(pidx)

        delta_item = editor._driver_mode_combo.model().item(
            editor._driver_mode_combo.findData("delta")
        )
        assert not (delta_item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def test_list_only_kind_falls_back_to_list_not_delta(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        node_id = graph.add_node(self._delta_node())
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._rebuild_driver_node_combo()

        idx = editor._driver_node_combo.findData(node_id)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("flag")
        editor._driver_param_combo.setCurrentIndex(pidx)

        assert editor._driver_mode_combo.currentData() == "list"


class TestDriverModeFallbackPreservesALegalMode:
    """Switching parameters only resets Mode when the current mode is
    no longer legal for the new parameter -- two parameters that both
    support the current mode leave it untouched."""

    def test_list_on_int_stays_list_after_switching_to_another_int(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        idx = editor._driver_node_combo.findData(sid)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("theta_resolution")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("list")
        editor._driver_mode_combo.setCurrentIndex(midx)

        pidx = editor._driver_param_combo.findData("phi_resolution")
        editor._driver_param_combo.setCurrentIndex(pidx)

        assert editor._driver_mode_combo.currentData() == "list"

    def test_delta_on_int_stays_delta_after_switching_to_a_float(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        idx = editor._driver_node_combo.findData(sid)
        editor._driver_node_combo.setCurrentIndex(idx)
        pidx = editor._driver_param_combo.findData("theta_resolution")
        editor._driver_param_combo.setCurrentIndex(pidx)
        midx = editor._driver_mode_combo.findData("delta")
        editor._driver_mode_combo.setCurrentIndex(midx)

        pidx = editor._driver_param_combo.findData("radius")
        editor._driver_param_combo.setCurrentIndex(pidx)

        assert editor._driver_mode_combo.currentData() == "delta"


class TestGrowingListMinimumHeight:
    """The Drivers box shows at least card_list_min_rows' worth of
    height even empty, and grows with the dialog."""

    def test_driver_list_has_minimum_height_for_three_rows(self, offscreen_qapp):
        from PySide6.QtWidgets import QSizePolicy

        from _pva.views.style import card_list_min_height

        graph, model, controller, editor, sid, ptid = _build()
        expected = card_list_min_height(editor._driver_list.fontMetrics())
        assert editor._driver_list.minimumHeight() >= expected
        assert (
            editor._driver_list.sizePolicy().verticalPolicy()
            == QSizePolicy.Policy.Expanding
        )

    def test_driver_list_gets_column_stretch(self, offscreen_qapp):
        from PySide6.QtWidgets import QApplication

        graph, model, controller, editor, sid, ptid = _build()
        editor.resize(editor.sizeHint())
        editor.show()
        QApplication.processEvents()
        short_height = editor._driver_list.height()
        assert short_height >= editor._driver_list.minimumHeight()

        # Grow the left column well past its natural height -- the
        # Animations and Drivers boxes share the extra height by their
        # own stretch factors, so the driver list grows taller too.
        editor.resize(editor.width(), editor.height() + 600)
        QApplication.processEvents()
        tall_height = editor._driver_list.height()
        assert tall_height > short_height


class TestTabs:
    """The right column is a four-tab ``QTabWidget`` (General / Drivers
    / Rendering / Encoding); the left column's lists and render row are
    not part of it."""

    def test_four_tabs_in_order_with_the_given_titles(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()

        titles = [editor._tabs.tabText(i) for i in range(editor._tabs.count())]
        assert titles == ["General", "Drivers", "Rendering", "Encoding"]

    def test_general_page_holds_name_output_frames_and_preview(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        general_page = editor._tabs.widget(0)

        assert general_page.isAncestorOf(editor._name_edit)
        assert general_page.isAncestorOf(editor._output_edit)
        assert general_page.isAncestorOf(editor._frames_label)
        assert general_page.isAncestorOf(editor._frame_spin)

    def test_drivers_page_holds_the_driver_builder_form(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        drivers_page = editor._tabs.widget(1)

        assert drivers_page.isAncestorOf(editor._driver_node_combo)

    def test_rendering_page_holds_size(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        rendering_page = editor._tabs.widget(2)

        assert rendering_page.isAncestorOf(editor._width_spin)

    def test_rendering_page_holds_the_camera_combo_with_live_viewport_first(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()
        rendering_page = editor._tabs.widget(2)

        assert rendering_page.isAncestorOf(editor._camera_combo)
        assert editor._camera_combo.itemText(0) == "Live viewport"
        assert editor._camera_combo.itemData(0) is None

    def test_encoding_page_holds_codec_and_output_combo(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        encoding_page = editor._tabs.widget(3)

        assert encoding_page.isAncestorOf(editor._codec_combo)
        assert encoding_page.isAncestorOf(editor._output_combo)
        assert not hasattr(editor, "_keep_frames_check")
        combo = editor._output_combo
        assert [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())] == [
            ("Movie", "movie"),
            ("Movie and frames", "movie+frames"),
            ("Frames only", "frames"),
        ]

    def test_output_choices_commit_the_encode_keep_pair(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        for data, pair in (
            ("movie+frames", (True, True)),
            ("frames", (False, True)),
            ("movie", (True, False)),
        ):
            editor._output_combo.setCurrentIndex(editor._output_combo.findData(data))
            anim = graph.animation(anim_id)
            assert (anim.encode, anim.keep_frames) == pair

    def test_frames_only_disables_the_codec_rows(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        model.update_animation(anim_id, encode=False, keep_frames=True)
        editor._load_animation(anim_id)

        assert editor._output_combo.currentData() == "frames"
        rows = (
            editor._codec_combo,
            editor._quality_stack,
            editor._quality_label,
            editor._pixfmt_combo,
            editor._extra_args_edit,
        )
        assert not any(w.isEnabled() for w in rows)

        editor._output_combo.setCurrentIndex(editor._output_combo.findData("movie"))
        assert all(w.isEnabled() for w in rows)

    def test_left_column_widgets_are_not_descendants_of_the_tabs(
        self, offscreen_qapp
    ):
        graph, model, controller, editor, sid, ptid = _build()

        for widget in (
            editor._list,
            editor._driver_list,
            editor._render_button,
            editor._progress_bar,
            editor._eta_label,
        ):
            assert not editor._tabs.isAncestorOf(widget)


class TestEncodingQualityRow:
    """The Encoding tab's quality control is codec-aware: libopenh264
    exposes a bitrate spin, every other codec keeps the CRF/q:v spin
    (:data:`~_pva.base.animation.CODEC_QUALITY`)."""

    def test_default_codec_shows_bitrate_row(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        assert editor._quality_label.text() == "Bitrate (Mbit/s)"
        assert editor._quality_stack.currentWidget() is editor._bitrate_spin

    def test_prores_shows_qv_and_crf_shows_crf(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        idx = editor._codec_combo.findData("prores_ks")
        editor._codec_combo.setCurrentIndex(idx)
        assert editor._quality_label.text() == "Quality (q:v)"
        assert editor._quality_stack.currentWidget() is editor._crf_spin

        idx = editor._codec_combo.findData("libx264")
        editor._codec_combo.setCurrentIndex(idx)
        assert editor._quality_label.text() == "Quality (CRF)"
        assert editor._quality_stack.currentWidget() is editor._crf_spin

    def test_external_codecs_are_labelled(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()

        idx = editor._codec_combo.findData("libx264")
        assert editor._codec_combo.itemText(idx) == "libx264 (external ffmpeg)"
        idx = editor._codec_combo.findData("libopenh264")
        assert editor._codec_combo.itemText(idx) == "libopenh264"

    def test_load_animation_syncs_row_and_bitrate(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        model.update_animation(anim_id, codec="libopenh264", bitrate=3.5)
        editor._load_animation(anim_id)

        assert editor._bitrate_spin.value() == pytest.approx(3.5)
        assert editor._quality_stack.currentWidget() is editor._bitrate_spin

    def test_bitrate_commit_updates_model(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)

        editor._bitrate_spin.setValue(12.5)
        editor._bitrate_spin.editingFinished.emit()

        assert graph.animation(anim_id).bitrate == pytest.approx(12.5)


class TestEta:
    """:func:`render_eta_text` and the editor's ETA label, which reads
    through it off ``AnimateController.on_progress`` and an injected
    clock (:class:`AnimateEditor`'s ``clock`` constructor kwarg)."""

    def test_no_progress_shows_elapsed_only(self):
        assert render_eta_text(5.0, 0, 10) == "0:05 elapsed"

    def test_mid_way_shows_elapsed_and_remaining(self):
        # elapsed 10s, 2 of 10 frames done -> remaining = 10 * 8 / 2 = 40s.
        assert render_eta_text(10.0, 2, 10) == "0:10 elapsed · ~0:40 left"

    def test_complete_shows_elapsed_only(self):
        assert render_eta_text(30.0, 10, 10) == "0:30 elapsed"

    def test_over_an_hour_uses_h_mm_ss(self):
        assert render_eta_text(3725.0, 0, 10) == "1:02:05 elapsed"

    def test_editor_label_updates_through_on_progress_with_injected_clock(
        self, offscreen_qapp
    ):
        times = iter([110.0])
        graph, model, controller, editor, sid, ptid = _build(
            clock=lambda: next(times)
        )
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._render_started = 100.0  # simulate a render already in flight

        controller.on_progress(1, 4)  # clock() -> 110.0, elapsed 10s

        assert editor._eta_label.text() == render_eta_text(10.0, 1, 4)

    def test_on_render_records_the_start_time_and_clears_the_label(
        self, offscreen_qapp
    ):
        times = iter([50.0])
        graph, model, controller, editor, sid, ptid = _build(
            clock=lambda: next(times)
        )
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._eta_label.setText("stale")
        controller.render = lambda anim_id: True  # skip spawning a real process

        editor._on_render()

        assert editor._render_started == 50.0
        assert editor._eta_label.text() == ""
        assert editor._progress_bar.maximum() == 0  # busy until PVA_PROGRESS

    def test_a_refused_render_leaves_the_progress_bar_idle(self, offscreen_qapp):
        graph, model, controller, editor, sid, ptid = _build()
        anim_id = _add_animation(graph, sid, "orbit")
        editor._load_animation(anim_id)
        editor._eta_label.setText("stale")
        controller.render = lambda anim_id: False  # guarded failure / already running

        editor._on_render()

        assert editor._progress_bar.maximum() == 1
        assert editor._render_started is None
        assert editor._eta_label.text() == ""


def _saved_view(name: str):
    from _pva.base.camera_views import CameraView

    pose = {
        "position": [1.0, 0.0, 0.0],
        "focal": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "view_angle": 30.0,
        "parallel": False,
    }
    return CameraView(name, pose, "explicit", False, None)


class TestCameraCombo:
    def _items(self, editor):
        combo = editor._camera_combo
        return [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]

    def test_lists_saved_views_after_live_viewport(self, offscreen_qapp):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_saved_view("Wide"), _saved_view("Tight")], autosave=False)
        *_, editor, _sid, _ptid = _build(camera_views=store)
        assert self._items(editor) == [
            ("Live viewport", None),
            ("Wide", "Wide"),
            ("Tight", "Tight"),
        ]

    def test_selecting_a_view_commits_camera_view(self, offscreen_qapp):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_saved_view("Wide")], autosave=False)
        graph, _model, _controller, editor, sid, _ptid = _build(camera_views=store)
        anim_id = _add_animation(graph, sid)
        editor._rebuild_list()
        editor._load_animation(anim_id)

        editor._camera_combo.setCurrentIndex(editor._camera_combo.findData("Wide"))
        assert graph.animation(anim_id).camera_view == "Wide"
        editor._camera_combo.setCurrentIndex(0)
        assert graph.animation(anim_id).camera_view is None

    def test_loading_shows_the_stored_name(self, offscreen_qapp):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_saved_view("Wide")], autosave=False)
        graph, _model, _controller, editor, sid, _ptid = _build(camera_views=store)
        anim_id = _add_animation(graph, sid)
        graph.update_animation(anim_id, camera_view="Wide")
        editor._load_animation(anim_id)
        assert editor._camera_combo.currentData() == "Wide"
        assert editor._camera_combo.currentText() == "Wide"

    def test_missing_name_shows_suffix_and_keeps_data(self, offscreen_qapp):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_saved_view("Wide")], autosave=False)
        graph, _model, _controller, editor, sid, _ptid = _build(camera_views=store)
        anim_id = _add_animation(graph, sid)
        graph.update_animation(anim_id, camera_view="Gone")
        editor._load_animation(anim_id)
        assert editor._camera_combo.currentText() == "Gone (missing)"
        assert editor._camera_combo.currentData() == "Gone"
        assert graph.animation(anim_id).camera_view == "Gone"

    def test_store_change_rebuilds_keeping_selection(self, offscreen_qapp):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_saved_view("Wide")], autosave=False)
        graph, _model, _controller, editor, sid, _ptid = _build(camera_views=store)
        anim_id = _add_animation(graph, sid)
        editor._load_animation(anim_id)
        editor._camera_combo.setCurrentIndex(editor._camera_combo.findData("Wide"))

        store.add(_saved_view("New"))
        assert [name for name, _ in self._items(editor)] == [
            "Live viewport",
            "Wide",
            "New",
        ]
        assert editor._camera_combo.currentData() == "Wide"
        assert graph.animation(anim_id).camera_view == "Wide"

    def test_close_unsubscribes(self, offscreen_qapp):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_saved_view("Wide")], autosave=False)
        *_, editor, _sid, _ptid = _build(camera_views=store)
        assert len(store._subscribers) == 1
        editor.close()
        assert store._subscribers == []


class TestEncodingQualityRow:
    def test_quality_stack_stays_at_its_spin_size_hint(self, offscreen_qapp):
        from PySide6.QtWidgets import QSizePolicy

        _graph, _model, _controller, editor, _sid, _ptid = _build()
        policy = editor._quality_stack.sizePolicy()
        assert policy.horizontalPolicy() == QSizePolicy.Policy.Fixed
        assert policy.verticalPolicy() == QSizePolicy.Policy.Fixed
        editor.resize(900, 700)
        editor.show()
        editor._tabs.setCurrentIndex(3)
        offscreen_qapp.processEvents()
        assert editor._quality_stack.height() == editor._quality_stack.sizeHint().height()
        editor.close()
