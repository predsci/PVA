"""Tests for ``views/camera_tab.py``'s :class:`CameraTab`:
the Plotter combo + observer pose form driving a
:class:`~_pva.views.camera.CameraObserver`.

Deliberately avoids importing ``_pva.base.nodes.{constructors,
functions, generators, materializers, primitives, snapshot}`` and
``_pva.app`` / ``_pva.controllers.*`` -- a stub ``PrimitiveNode`` keeps
this module safe under the ungated ``offscreen_qapp`` fixture, mirroring
``test_canvas_tab.py``.  The viewport resolver and the plotter it
resolves to are both stubs, modeled on ``test_camera.py``'s
``_StubPlotter`` -- pyvista-free, no live VTK widget needed.
"""

from __future__ import annotations

import math
from collections import namedtuple

import pytest

from _pva.base import Graph
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.base.nodes.plotter import PlotterNode
from _pva.models.graph import GraphModel
from _pva.views.camera_tab import CameraTab

_Orientation = namedtuple("_Orientation", ["p_angle"])


class _NonPlotterStub(PrimitiveNode):
    """An ordinary primitive -- excluded from the Plotter combo."""

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class _StubIren:
    def __init__(self) -> None:
        self.added: list[tuple[str, object, int]] = []
        self.removed: list[int] = []
        self._next_id = 1

    def add_observer(self, name, callback):
        observer_id = self._next_id
        self._next_id += 1
        self.added.append((name, callback, observer_id))
        return observer_id

    def remove_observer(self, observer_id):
        self.removed.append(observer_id)


class _StubCamera:
    """A recording stand-in for ``pyvista.Camera``'s raw ``position``/
    ``focal_point``/``up`` -- the surface :class:`~_pva.views.camera.
    CameraObserver` reads/writes directly on a ``"spherical"`` viewport,
    bypassing ``observer_position``/``observer_focus``/
    ``observer_viewup`` entirely."""

    def __init__(self) -> None:
        self.position = (2.0, 0.5, 0.25)
        self.focal_point = (0.0, 0.0, 0.0)
        self.up = (0.0, 0.0, 1.0)


class _StubPlotter:
    """A minimal ``ObserverMixin`` surface -- settable ``observer_*``
    properties plus ``iren`` for Follow (mirrors ``test_camera.py``'s
    own stub, kept file-local per the existing test-suite convention)."""

    def __init__(self, position: tuple[float, float, float] = (1.0, 2.0, 3.0)) -> None:
        self.iren = _StubIren()
        self.camera = _StubCamera()
        self._position = position
        self._focus = (4.0, 5.0, 6.0)
        self._viewup = (0.0, 0.0, 1.0)
        self._p_angle = 0.0
        self._los_view = (-1.0, 1.0, -1.0, 1.0)
        self.render_calls = 0
        self.solar_north_calls: list[bool] = []  # True = add, False = trackball
        self.calls: list[str] = []

    @property
    def observer_position(self):
        return self._position

    @observer_position.setter
    def observer_position(self, value):
        self._position = value

    @property
    def observer_focus(self):
        return self._focus

    @observer_focus.setter
    def observer_focus(self, value):
        self._focus = value

    @property
    def observer_viewup(self):
        return self._viewup

    @observer_viewup.setter
    def observer_viewup(self, value):
        self._viewup = value

    @property
    def observer_orientation(self):
        return _Orientation(self._p_angle)

    @observer_orientation.setter
    def observer_orientation(self, p_angle):
        self._p_angle = p_angle

    @property
    def observer_los_view(self):
        return self._los_view

    @observer_los_view.setter
    def observer_los_view(self, value):
        self._los_view = value

    @property
    def observer_fov_view(self):
        return None

    @observer_fov_view.setter
    def observer_fov_view(self, rmin):
        dobs = self._position[0]
        if rmin >= dobs:
            raise ValueError(f"rmin {rmin} >= observer distance {dobs}")
        self._los_view = (-rmin, rmin, -rmin, rmin)

    def render(self):
        self.render_calls += 1

    def reset_camera(self):
        self.calls.append("reset_camera")

    def add_fixed_solar_north_observer(self, p_angle=0):
        self.solar_north_calls.append(True)

    def enable_trackball_style(self):
        self.solar_north_calls.append(False)


class _StubViewport:
    """A ``PlotViewport``-like: the ``.plotter`` attribute
    :class:`~_pva.views.camera_tab.CameraTab` reads, plus a
    ``set_letterbox`` recorder -- ``_bind_current_plotter`` passes it
    through to ``CameraObserver.set_plotter``."""

    def __init__(self, plotter, *, frame: str = "cartesian") -> None:
        self.plotter = plotter
        self.letterbox: list[float | None] = []
        #: ``_bind_current_plotter`` reads this to gate LOS/FOV/Solar
        #: north.
        self.frame = frame

    def set_letterbox(self, aspect) -> None:
        self.letterbox.append(aspect)


def _resolver(viewports: dict[int, _StubViewport]):
    return viewports.get


class _RecordingArmPick:
    """A recording stand-in for ``UInputController.arm_plotter_pick``
    (an ``arm_pick(plotter_node_id, callback) -> bool`` callable):
    records every ``(plotter_id, callback)`` pair and returns a fixed,
    configurable bool -- the callback is never invoked here, the test
    invokes it itself once it has captured it."""

    def __init__(self, result: bool = True) -> None:
        self.calls: list[tuple[int, object]] = []
        self.result = result

    def __call__(self, plotter_id: int, callback: object) -> bool:
        self.calls.append((plotter_id, callback))
        return self.result


class TestPlotterCombo:
    def test_lists_plotter_nodes_only_main_first_tagged(
        self, offscreen_qapp, restore_style
    ):
        graph = Graph()
        gmodel = GraphModel(graph)
        extra_id = gmodel.add_node(PlotterNode())
        main_id = gmodel.add_node(PlotterNode())
        graph.main_plotter_id = main_id
        other_id = gmodel.add_node(_NonPlotterStub())

        tab = CameraTab(gmodel, lambda _id: None)
        ids = [tab.plotter_combo.itemData(i) for i in range(tab.plotter_combo.count())]
        labels = [
            tab.plotter_combo.itemText(i) for i in range(tab.plotter_combo.count())
        ]
        assert ids[0] == main_id
        assert labels[0].endswith("(main)")
        assert extra_id in ids
        assert other_id not in ids
        assert not labels[1].endswith("(main)")

    def test_updates_on_add(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert tab.plotter_combo.count() == 0

        nid = gmodel.add_node(PlotterNode())
        assert tab.plotter_combo.count() == 1
        assert tab.plotter_combo.itemData(0) == nid

    def test_updates_on_remove(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, lambda _id: None)
        assert tab.plotter_combo.count() == 1

        gmodel.remove_node(nid)
        assert tab.plotter_combo.count() == 0

    def test_updates_on_rename(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, lambda _id: None)

        gmodel.node_model(nid).title = "Renamed"
        assert tab.plotter_combo.itemText(0) == "Renamed"


class TestSelectionFollow:
    def test_single_plotter_selection_switches_the_combo(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, lambda _id: None)

        gmodel.select(b)
        assert tab.plotter_combo.currentData() == b

    def test_selecting_a_non_plotter_does_not_switch(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        other = gmodel.add_node(_NonPlotterStub())
        tab = CameraTab(gmodel, lambda _id: None)

        gmodel.select(a)
        assert tab.plotter_combo.currentData() == a
        gmodel.select(other)
        assert tab.plotter_combo.currentData() == a


class TestGetSetApply:
    def _bound_tab(self, position=(11.0, 0.5, 1.0)):
        stub = _StubPlotter(position=position)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()  # isVisible() (the apply-error label) needs a shown window chain
        return tab, stub

    @staticmethod
    def _set_focus_mode(tab, mode: str) -> None:
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData(mode))

    def test_get_fills_the_spins(self, offscreen_qapp, restore_style):
        from _pva.base.observer import los_to_rmin

        tab, stub = self._bound_tab()
        tab.get_button.click()
        # r stays R_sun (already preferred); theta/phi convert their
        # stored radians to the Angle unit default (degrees).
        assert tab.position_spins[0].value() == pytest.approx(stub.observer_position[0])
        # The spin box's 3-decimal display (METRICS["observer_decimals"])
        # rounds the converted degrees, so this needs an absolute
        # tolerance against the un-rounded conversion.
        assert tab.position_spins[1].value() == pytest.approx(
            math.degrees(stub.observer_position[1]), abs=1e-3
        )
        assert tab.position_spins[2].value() == pytest.approx(
            math.degrees(stub.observer_position[2]), abs=1e-3
        )
        assert tab.focus_spins[0].value() == pytest.approx(stub.observer_focus[0])
        assert tab.p_angle_spin.value() == pytest.approx(
            stub.observer_orientation.p_angle
        )
        for spin, value in zip(tab.los_spins, stub.observer_los_view, strict=True):
            assert spin.value() == pytest.approx(value)
        expected_rmin = los_to_rmin(stub.observer_los_view, stub.observer_position[0])
        assert tab.fov_spin.value() == pytest.approx(expected_rmin, abs=1e-3)

    def test_set_writes_the_spins_back(self, offscreen_qapp, restore_style):
        tab, stub = self._bound_tab()
        # theta/phi are entered in degrees (the Angle unit default);
        # Set converts them back to the native radians it applies.
        for spin, value in zip(tab.position_spins, (20.0, 30.0, 45.0), strict=True):
            spin.setValue(value)
        tab.set_button.click()
        assert stub.observer_position == pytest.approx(
            (20.0, math.radians(30.0), math.radians(45.0))
        )

    def test_set_applies_los_view_in_los_mode(self, offscreen_qapp, restore_style):
        tab, stub = self._bound_tab()
        tab.get_button.click()  # sync the Position spins off the spin default (0, 0, 0)
        self._set_focus_mode(tab, "los")
        for spin, value in zip(tab.los_spins, (-2.0, 2.0, -3.0, 3.0), strict=True):
            spin.setValue(value)
        tab.set_button.click()
        assert stub.observer_los_view == pytest.approx((-2.0, 2.0, -3.0, 3.0))
        assert tab.apply_error.isVisible() is False

    def test_set_applies_fov_in_fov_mode(self, offscreen_qapp, restore_style):
        from _pva.base.observer import fov_to_los

        tab, stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        tab.get_button.click()  # sync the Position spins to the stub's 10 R_sun
        self._set_focus_mode(tab, "fov")
        tab.fov_spin.setValue(4.0)
        tab.set_button.click()
        assert stub.observer_los_view == pytest.approx(fov_to_los(4.0, 10.0))
        assert tab.apply_error.isVisible() is False

    def test_set_fov_value_error_shows_the_apply_error_label(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        tab.get_button.click()
        self._set_focus_mode(tab, "fov")
        tab.fov_spin.setValue(20.0)  # >= observer distance: raises
        tab.set_button.click()
        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""

    def test_apply_error_clears_on_the_next_good_set(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        tab.get_button.click()
        self._set_focus_mode(tab, "fov")
        tab.fov_spin.setValue(20.0)  # >= observer distance: raises
        tab.set_button.click()
        assert tab.apply_error.isVisible() is True

        tab.fov_spin.setValue(4.0)
        tab.set_button.click()
        assert tab.apply_error.isVisible() is False

    def test_get_fills_degrees_and_shows_suffixes_under_the_defaults(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        tab.get_button.click()
        assert tab.position_spins[0].value() == pytest.approx(2.0)
        assert tab.position_spins[1].value() == pytest.approx(90.0, abs=1e-3)
        assert tab.position_spins[2].value() == pytest.approx(180.0, abs=1e-3)
        assert tab.position_spins[0].suffix() == " R☉"
        assert tab.position_spins[1].suffix() == " °"
        assert tab.position_spins[2].suffix() == " °"

    def test_set_converts_the_shown_degrees_back_to_native_radians(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        tab.get_button.click()  # sync the spins to 2.0 / 90 / 180
        tab.set_button.click()
        assert stub.observer_position == pytest.approx((2.0, math.pi / 2, math.pi))

    def test_units_rad_km_before_construction_set_suffixes_and_get(
        self, offscreen_qapp, restore_style, settings
    ):
        import astropy.units as u

        settings.set("units.angle", "rad")
        settings.set("units.length", "km")
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        assert tab.position_spins[0].suffix() == " km"
        assert tab.position_spins[1].suffix() == " rad"

        tab.get_button.click()
        expected_r = (2.0 * u.Unit("R_sun")).to(u.Unit("km")).value
        assert tab.position_spins[0].value() == pytest.approx(expected_r, rel=1e-6)
        assert tab.position_spins[1].value() == pytest.approx(math.pi / 2, abs=1e-3)

    def test_refresh_units_switches_suffixes_and_rescales_without_changing_set(
        self, offscreen_qapp, restore_style, settings
    ):
        import astropy.units as u

        tab, stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        tab.get_button.click()  # spins show 2.0 R_sun / 90 deg / 180 deg

        settings.set("units.angle", "rad")
        settings.set("units.length", "km")
        tab.refresh_units()

        assert tab.position_spins[0].suffix() == " km"
        assert tab.position_spins[1].suffix() == " rad"
        expected_r = (2.0 * u.Unit("R_sun")).to(u.Unit("km")).value
        assert tab.position_spins[0].value() == pytest.approx(expected_r, rel=1e-6)
        assert tab.position_spins[1].value() == pytest.approx(math.pi / 2, abs=1e-3)
        assert tab.position_spins[2].value() == pytest.approx(math.pi, abs=1e-3)

        # Set still applies the native values -- unaffected by the
        # display-unit switch (3-decimal spin rounding needs an
        # absolute tolerance, same as the degree-showing assertions
        # above).
        tab.set_button.click()
        assert stub.observer_position == pytest.approx(
            (2.0, math.pi / 2, math.pi), abs=1e-3
        )


class TestReset:
    """A Reset button between Set and Follow, calling
    :meth:`~_pva.views.camera.CameraObserver.reset` and refilling the
    pose spins from the result -- replaces the VTK ``r`` key OnChar
    binding the app swallows."""

    def _bound_tab(self, position=(11.0, 0.5, 1.0)):
        stub = _StubPlotter(position=position)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()
        return tab, stub

    def test_button_sits_between_set_and_follow(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = tab.buttons_row
        widgets = [row.itemAt(i).widget() for i in range(row.count())]
        assert (
            widgets.index(tab.get_button)
            < widgets.index(tab.set_button)
            < widgets.index(tab.reset_button)
            < widgets.index(tab.follow_check)
        )

    def test_click_calls_reset_camera_and_refills_the_spins(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        tab.reset_button.click()
        assert stub.calls == ["reset_camera"]
        assert tab.position_spins[0].value() == pytest.approx(stub.observer_position[0])
        assert tab.position_spins[1].value() == pytest.approx(
            math.degrees(stub.observer_position[1]), abs=1e-3
        )
        assert tab.position_spins[2].value() == pytest.approx(
            math.degrees(stub.observer_position[2]), abs=1e-3
        )

    def test_click_clears_a_previously_shown_apply_error(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        tab.get_button.click()
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("fov"))
        tab.fov_spin.setValue(20.0)  # >= observer distance: raises
        tab.set_button.click()
        assert tab.apply_error.isVisible() is True

        tab.reset_button.click()
        assert tab.apply_error.isVisible() is False


class TestNodeSeed:
    """``CameraTab.node_seed``: the seed a freshly added Camera node
    picks up."""

    def _bound_tab(self, position=(11.0, 0.5, 1.0)):
        stub = _StubPlotter(position=position)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()
        return tab, stub

    def test_node_seed_reads_live_plotter(self, offscreen_qapp, restore_style):
        tab, stub = self._bound_tab()
        seed = tab.node_seed()
        state = tab._camera.read()
        assert seed == {
            "position": state.position,
            "up": state.viewup,
            "p_angle": state.p_angle,
            "focus_mode": tab.focus_mode_combo.currentData(),
            "focal": state.focus,
            "los_view": state.los_view,
            "fov_rmin": state.fov_rmin,
        }
        assert seed["position"] == pytest.approx(stub.observer_position)

    def test_node_seed_falls_back_to_fields(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)  # no plotter bound
        tab.show()
        # theta/phi are entered in degrees; the seed is native (radians).
        for spin, value in zip(tab.position_spins, (7.0, 30.0, 45.0), strict=True):
            spin.setValue(value)

        seed = tab.node_seed()
        assert seed["position"] == pytest.approx(
            (7.0, math.radians(30.0), math.radians(45.0))
        )

        index = tab.focus_mode_combo.findData("los")
        tab.focus_mode_combo.setCurrentIndex(index)
        seed = tab.node_seed()
        assert seed["focus_mode"] == "los"

    def test_node_seed_keys(self, offscreen_qapp, restore_style):
        tab, _stub = self._bound_tab()
        assert set(tab.node_seed()) == {
            "position",
            "up",
            "p_angle",
            "focus_mode",
            "focal",
            "los_view",
            "fov_rmin",
        }


class TestDegeneratePose:
    """A degenerate pose -- the plotter's own read-back already
    non-finite, or a Set that would produce one -- shows on the
    inline ``apply_error`` label instead of clamping spin boxes to a
    ``NaN``-derived range maximum."""

    def _bound_tab(self, position=(11.0, 0.5, 1.0)):
        stub = _StubPlotter(position=position)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()
        return tab, stub

    def test_get_on_a_nan_p_angle_shows_the_error_and_leaves_spins_unchanged(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        stub._p_angle = math.nan
        before = [spin.value() for spin in tab.position_spins]

        tab.get_button.click()

        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""
        assert [spin.value() for spin in tab.position_spins] == before

    def test_get_clears_the_error_once_the_pose_reads_finite_again(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        stub._p_angle = math.nan
        tab.get_button.click()
        assert tab.apply_error.isVisible() is True

        stub._p_angle = 10.0
        tab.get_button.click()

        assert tab.apply_error.isVisible() is False
        assert tab.apply_error.text() == ""

    def test_reset_on_a_nan_p_angle_shows_the_error_and_still_calls_reset_camera(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        stub._p_angle = math.nan

        tab.reset_button.click()

        assert stub.calls == ["reset_camera"]
        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""

    def test_set_with_position_theta_zero_shows_the_error_and_writes_nothing(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        for spin, value in zip(tab.position_spins, (10.0, 0.0, 0.0), strict=True):
            spin.setValue(value)

        tab.set_button.click()

        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""
        assert stub.observer_position == (11.0, 0.5, 1.0)  # never assigned

    def test_node_seed_falls_back_to_fields_when_the_stub_reads_nan(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        stub._p_angle = math.nan
        for spin, value in zip(tab.position_spins, (7.0, 30.0, 45.0), strict=True):
            spin.setValue(value)

        seed = tab.node_seed()

        assert seed["position"] == pytest.approx(
            (7.0, math.radians(30.0), math.radians(45.0))
        )


class TestRowOrder:
    """Get/Set/Follow move to the top of the pane, ahead of
    the Plotter combo."""

    def test_first_row_holds_get_set_follow_and_plotter_combo_is_second(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)

        stack = tab.cards["plotter"].parentWidget().layout()
        assert stack.itemAt(0).layout() is tab.buttons_row
        first_row = tab.buttons_row
        widgets = [first_row.itemAt(i).widget() for i in range(first_row.count())]
        assert tab.get_button in widgets
        assert tab.set_button in widgets
        assert tab.follow_check in widgets

        second = stack.itemAt(1).widget()
        assert second is tab.cards["plotter"]
        assert second.line.itemAt(0).widget() is tab.plotter_combo


class TestRowCards:
    """Every row below the button row is a boxed ``ParamCard`` (the
    Parameter pane's row style): a muted title above the field line,
    stacked in declaration order; a single-editor card stretches its
    editor across the line."""

    _ORDER = (
        "plotter",
        "position",
        "viewup",
        "p_angle",
        "focus_mode",
        "focus",
        "los",
        "fov",
        "solar_north",
    )

    def test_cards_are_param_cards_in_order(self, offscreen_qapp, restore_style):
        from _pva.views.cards import ParamCard

        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert tuple(tab.cards) == self._ORDER
        stack = tab.cards["plotter"].parentWidget().layout()
        stacked = [stack.itemAt(i).widget() for i in range(stack.count())]
        stacked = [w for w in stacked if isinstance(w, ParamCard)]
        assert stacked == [tab.cards[k] for k in self._ORDER]
        for card in tab.cards.values():
            assert card.property("role") == "param_card"

    @pytest.mark.parametrize(
        ("key", "title"),
        [("plotter", "Plotter"), ("viewup", "View up"), ("fov", "FOV rmin")],
    )
    def test_card_title_is_a_muted_label(
        self, offscreen_qapp, restore_style, key, title
    ):
        from PySide6.QtWidgets import QLabel

        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        label = tab.cards[key].body.itemAt(0).widget()
        assert isinstance(label, QLabel)
        assert label.text() == title
        assert label.property("role") == "param_card_title"

    def test_single_editor_stretches_across_the_line(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        line = tab.cards["fov"].line
        assert line.count() == 1
        assert line.itemAt(0).widget() is tab.fov_spin
        assert line.stretch(0) == 1


class TestRowPacking:
    """Multi-field rows pack their items left -- a trailing
    stretch instead of Qt spreading spare field-column width between
    them (buttons / Position / View up / Focus (r, θ, φ) / LOS view /
    Solar north).  The row order has View up ahead of Focus, a
    Focus-mode combo inserted, and no separate FOV rmin/Overlay
    Apply buttons, so the packed-row set is numbered accordingly."""

    #: The cards holding a multi-widget ``QHBoxLayout`` line
    #: (``Plotter``/``P-angle``/the Focus-mode combo/``FOV rmin`` are
    #: single-editor cards, stretched instead of packed).
    _CARD_KEYS = ("position", "viewup", "focus", "los", "solar_north")

    def test_button_row_ends_in_a_stretch(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = tab.buttons_row
        assert row.itemAt(row.count() - 1).spacerItem() is not None

    @pytest.mark.parametrize("key", _CARD_KEYS)
    def test_row_ends_in_a_stretch(self, offscreen_qapp, restore_style, key):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = tab.cards[key].line
        assert row is not None, key
        assert row.itemAt(row.count() - 1).spacerItem() is not None


class TestFocusModeRows:
    """The Focus dropdown shows exactly one of the Focus
    (r, θ, φ) / LOS view / FOV rmin cards -- mutually exclusive,
    mirroring the Camera node's own ``focus_mode`` param."""

    _CARDS = {"explicit": "focus", "los": "los", "fov": "fov"}

    @pytest.mark.parametrize("mode", ["explicit", "los", "fov"])
    def test_exactly_one_focus_card_is_visible(
        self, offscreen_qapp, restore_style, mode
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData(mode))

        for candidate, key in self._CARDS.items():
            assert (not tab.cards[key].isHidden()) == (candidate == mode), candidate

    def test_explicit_is_the_default_shown_card(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert not tab.cards["focus"].isHidden()
        assert tab.cards["los"].isHidden()
        assert tab.cards["fov"].isHidden()


class TestSetCallsApplyStateWithModeAndSolarNorth:
    """Set forwards the Focus combo's current mode and the
    Solar-north checkbox's state to ``CameraObserver.apply_state``."""

    def test_set_forwards_focus_mode_and_solar_north(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter(position=(10.0, 0.5, 0.0))
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()

        calls = []
        original = tab._camera.apply_state

        def _recording(state, *, focus_mode, solar_north):
            calls.append((focus_mode, solar_north))
            return original(state, focus_mode=focus_mode, solar_north=solar_north)

        tab._camera.apply_state = _recording
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))
        tab.solar_north_check.setChecked(True)
        tab.set_button.click()

        assert calls == [("los", True)]


class TestLetterboxReachesTheViewport:
    """``_bind_current_plotter`` passes the resolved viewport's
    ``set_letterbox`` through
    to ``CameraObserver.set_plotter``, so Set in LOS mode reaches it."""

    def test_set_in_los_mode_reaches_the_letterbox_recorder(
        self, offscreen_qapp, restore_style
    ):
        from _pva.base.observer import los_aspect

        stub = _StubPlotter(position=(10.0, 0.5, 0.0))
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub)
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        tab.show()
        tab.get_button.click()  # sync the Position spins off the spin default (0, 0, 0)

        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))
        for spin, value in zip(tab.los_spins, (-4.0, 4.0, -3.0, 3.0), strict=True):
            spin.setValue(value)
        tab.set_button.click()

        assert viewport.letterbox == [los_aspect((-4.0, 4.0, -3.0, 3.0))]


class TestSolarNorthCheckbox:
    """The separate "Solar north up" button + "Lock"
    checkbox collapse to one "Up (terrain style)" checkbox."""

    def test_lock_check_and_solar_north_button_are_gone(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert hasattr(tab, "solar_north_check")
        assert not hasattr(tab, "solar_north_button")
        assert not hasattr(tab, "lock_check")

    def test_checking_calls_add_fixed_solar_north_observer(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))

        tab.solar_north_check.setChecked(True)
        assert stub.solar_north_calls == [True]

    def test_unchecking_calls_enable_trackball_style(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))

        tab.solar_north_check.setChecked(True)
        tab.solar_north_check.setChecked(False)
        assert stub.solar_north_calls == [True, False]


class TestFollowAndDisabled:
    def test_follow_checkbox_toggles_the_stub_observer(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))

        tab.follow_check.setChecked(True)
        assert len(stub.iren.added) == 1
        observer_id = stub.iren.added[0][2]

        tab.follow_check.setChecked(False)
        assert stub.iren.removed == [observer_id]

    def test_unresolvable_viewport_disables_every_control(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, lambda _id: None)

        assert tab.get_button.isEnabled() is False
        assert tab.set_button.isEnabled() is False
        assert tab.reset_button.isEnabled() is False
        assert tab.follow_check.isEnabled() is False
        assert tab.focus_mode_combo.isEnabled() is False
        assert tab.fov_spin.isEnabled() is False
        # The combo itself stays enabled -- the user can pick a
        # different (docked) Plotter.
        assert tab.plotter_combo.isEnabled() is True

    def test_resolvable_viewport_enables_every_control(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = TestGetSetApply()._bound_tab()
        assert tab.get_button.isEnabled() is True
        assert tab.reset_button.isEnabled() is True
        assert tab.follow_check.isEnabled() is True


class TestSphericalViewportDisablesLosFovSolarNorth:
    """LOS/FOV, Solar north, and P-angle all need
    real solar-frame Cartesian geometry a raw (spherical) viewport does
    not have -- ``CameraObserver.apply_state``'s spherical branch
    applies none of them -- so all three are disabled outright, Focus
    forced back to Explicit, rather than exposed and silently wrong."""

    def _bound_tab(self, *, frame: str):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub, frame=frame)}))
        return tab, stub

    def test_spherical_disables_los_fov_solar_north_and_p_angle(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(frame="spherical")
        assert tab.focus_mode_combo.isEnabled() is False
        assert tab.focus_mode_combo.currentData() == "explicit"
        for spin in tab.los_spins:
            assert spin.isEnabled() is False
        assert tab.fov_spin.isEnabled() is False
        assert tab.solar_north_check.isEnabled() is False
        assert tab.p_angle_spin.isEnabled() is False

    def test_spherical_leaves_pose_controls_enabled(
        self, offscreen_qapp, restore_style
    ):
        """Only LOS/FOV/Solar north/P-angle are gated -- explicit
        position/view-up/focus get/set/reset/follow stay usable on a
        raw viewport."""
        tab, _stub = self._bound_tab(frame="spherical")
        assert tab.get_button.isEnabled() is True
        assert tab.set_button.isEnabled() is True
        assert tab.reset_button.isEnabled() is True
        assert tab.follow_check.isEnabled() is True
        for spin in (*tab.position_spins, *tab.viewup_spins, *tab.focus_spins):
            assert spin.isEnabled() is True

    def test_cartesian_leaves_them_enabled(self, offscreen_qapp, restore_style):
        tab, _stub = self._bound_tab(frame="cartesian")
        assert tab.focus_mode_combo.isEnabled() is True
        for spin in tab.los_spins:
            assert spin.isEnabled() is True
        assert tab.fov_spin.isEnabled() is True
        assert tab.solar_north_check.isEnabled() is True
        assert tab.p_angle_spin.isEnabled() is True

    def test_switching_from_los_mode_to_a_spherical_plotter_forces_explicit(
        self, offscreen_qapp, restore_style
    ):
        stub_a = _StubPlotter()
        stub_b = _StubPlotter()
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel,
            _resolver(
                {
                    a: _StubViewport(stub_a, frame="cartesian"),
                    b: _StubViewport(stub_b, frame="spherical"),
                }
            ),
        )
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))
        assert tab.focus_mode_combo.currentData() == "los"

        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))

        assert tab.focus_mode_combo.currentData() == "explicit"
        assert tab.focus_mode_combo.isEnabled() is False


class TestInPlaceFrameFlip:
    """``PlotViewport.set_frame``
    never replaces its own ``.plotter`` (same ``QtPlot3d``/stub
    instance, just a mutated ``PLOTTER_FRAME``) -- exactly the main-
    viewport Plotter-type-swap path (``ViewportController.
    apply_plotter_settings`` -> ``PlotViewport.set_frame``, then
    ``app.py``'s post-load rebind re-runs ``PaneDocks.rebind`` ->
    ``CameraTab.set_graph_model`` -> ``_bind_current_plotter``).
    ``_bind_current_plotter``'s ``plotter is not self._camera.plotter``
    identity guard never fires for that case, so a repeat call must
    still pick up the new frame (via the new ``CameraObserver.
    set_frame``, not a full ``set_plotter`` that would clobber Follow)
    and reset Solar north exactly like a genuine plotter swap does."""

    def test_stale_frame_read_after_in_place_flip_returns_raw_numbers(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub, frame="cartesian")
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        assert tab._camera.frame == "cartesian"

        viewport.frame = "spherical"  # PlotViewport.set_frame, in place
        tab._bind_current_plotter()  # the post-swap rebind

        assert tab._camera.frame == "spherical"
        tab.get_button.click()
        for spin, value in zip(tab.position_spins, stub.camera.position, strict=True):
            assert spin.value() == pytest.approx(value)

    def test_solar_north_resets_after_an_in_place_flip(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub, frame="cartesian")
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        tab.solar_north_check.setChecked(True)
        assert stub.solar_north_calls == [True]

        viewport.frame = "spherical"
        tab._bind_current_plotter()

        assert tab.solar_north_check.isChecked() is False
        assert tab.solar_north_check.isEnabled() is False
        # The trackball-restore call mirrors CameraObserver.
        # _detach_solar_north -- the same thing a genuine plotter swap
        # already did for the old plotter.
        assert stub.solar_north_calls == [True, False]

    def test_flipping_back_to_cartesian_also_updates_and_re_enables(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub, frame="spherical")
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        assert tab._camera.frame == "spherical"
        assert tab.solar_north_check.isEnabled() is False

        viewport.frame = "cartesian"
        tab._bind_current_plotter()

        assert tab._camera.frame == "cartesian"
        assert tab.solar_north_check.isEnabled() is True

    def test_follow_is_not_disturbed_by_an_in_place_flip(
        self, offscreen_qapp, restore_style
    ):
        """``set_frame`` (unlike ``set_plotter``) must not clobber
        Follow -- its own ``EndInteractionEvent`` observer stays
        attached across the flip."""
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub, frame="cartesian")
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        tab.follow_check.setChecked(True)
        assert len(stub.iren.added) == 1

        viewport.frame = "spherical"
        tab._bind_current_plotter()

        assert stub.iren.removed == []
        assert tab.follow_check.isChecked() is True

    def test_no_op_rebind_touches_nothing(self, offscreen_qapp, restore_style):
        """A repeat ``_bind_current_plotter`` with neither the plotter
        object nor its frame changed (an unrelated graph edit) must
        still be a no-op -- same guarantee the pre-existing identity
        guard already gave for the plotter-object case."""
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub, frame="cartesian")
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        tab.solar_north_check.setChecked(True)
        assert stub.solar_north_calls == [True]

        tab._bind_current_plotter()  # frame unchanged: must not detach

        assert stub.solar_north_calls == [True]
        assert tab.solar_north_check.isChecked() is True


class TestMainPlotterSwapRebindsTheCameraTab:
    """A static id -> viewport resolver would let the promoted
    Plotter keep resolving to its own always-spherical stub no matter
    what -- a false green that could never catch the tab rebinding
    before ``ViewportManager.sync()``/
    ``_apply_main_plotter_settings`` reconcile the docks and flip the
    main viewport's frame. Production (``ViewportController.
    viewport_for_plotter``) instead routes the id that ``graph.
    main_plotter_id`` *currently* names to one fixed main-viewport
    object -- whose ``.frame`` only flips once the window handler runs
    ``set_frame`` -- and every other Plotter to its own dock (created/
    dropped by ``ViewportManager.sync()``). This test's resolver
    mirrors that exactly, reading ``main_plotter_id`` live; the tab's
    own ``mainPlotterChanged`` self-subscription is connected first
    (``CameraTab.__init__``, matching ``_build_pane_docks`` running
    before ``_build_menus``), a fake window handler mirroring
    ``on_main_plotter_changed``'s three steps (dock reconciliation,
    main-viewport ``set_frame``, then -- last -- ``CameraTab.
    refresh_binding()``) second."""

    def _make(self, offscreen_qapp):
        main_viewport = _StubViewport(_StubPlotter(), frame="cartesian")
        docks: dict[int, _StubViewport] = {}

        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        gmodel.base.main_plotter_id = a
        docks[b] = _StubViewport(_StubPlotter(), frame="spherical")  # b's own dock

        def resolve(node_id: int):
            # Mirrors ViewportController.viewport_for_plotter: reads
            # main_plotter_id *live* -- it is already the new id by
            # the time either signal handler below fires
            # (GraphModel.set_main_plotter_id sets the base attribute
            # before emitting) -- the main viewport's own identity
            # never changes, only its .frame does, and only once the
            # window handler runs.
            if node_id == gmodel.base.main_plotter_id:
                return main_viewport
            return docks.get(node_id)

        tab = CameraTab(gmodel, resolve)

        def fake_window_handler(_node_id: int) -> None:
            main_id = gmodel.base.main_plotter_id
            for other_id in (a, b):
                if other_id != main_id and other_id not in docks:
                    docks[other_id] = _StubViewport(_StubPlotter(), frame="cartesian")
            docks.pop(main_id, None)  # the (now) main's own dock drops
            main_viewport.frame = "spherical" if main_id == b else "cartesian"
            main_viewport.plotter.PLOTTER_FRAME = main_viewport.frame
            tab.refresh_binding()

        gmodel.mainPlotterChanged.connect(fake_window_handler)
        return tab, gmodel, a, b, main_viewport, docks

    def test_frame_and_controls_correct_only_after_the_handler_runs(
        self, offscreen_qapp, restore_style
    ):
        tab, gmodel, _a, b, main_viewport, _docks = self._make(offscreen_qapp)
        gmodel.select(b)  # the user selected the RTP Plotter on canvas
        assert tab.plotter_combo.currentData() == b

        gmodel.set_main_plotter_id(b)  # "Set as Main Plotter"

        # Both slots have fired by now (the tab's own premature self-
        # subscription first, then the handler) -- the FINAL state
        # must be correct: raw (spherical) numbers, controls enabled.
        # Without the handler's explicit refresh_binding() call, this
        # would still read the stale "cartesian" frame the premature
        # bind captured before set_frame ran.
        assert tab._camera.frame == "spherical"
        assert tab.p_angle_spin.isEnabled() is False  # spherical: disabled
        assert tab.get_button.isEnabled() is True
        tab.get_button.click()
        for spin, value in zip(
            tab.position_spins, main_viewport.plotter.camera.position, strict=True
        ):
            assert spin.value() == pytest.approx(value)

    def test_demoted_main_in_combo_re_resolves_to_its_new_dock(
        self, offscreen_qapp, restore_style
    ):
        """The combo stays on the OLD main (``a``) across the swap
        (selection-by-id is preserved) -- its viewport resolves to
        ``None`` the instant the tab's own premature self-subscription
        fires (no dock exists for it yet); only the handler's later,
        explicit ``refresh_binding()`` -- after its own dock-
        reconciliation step created one -- leaves the tab correctly
        bound and re-enabled, rather than stuck dead."""
        tab, gmodel, a, b, _main_viewport, docks = self._make(offscreen_qapp)
        assert tab.plotter_combo.currentData() == a

        gmodel.set_main_plotter_id(b)

        assert tab.plotter_combo.currentData() == a  # combo stays put
        assert a in docks  # the fake sync() step created it
        assert tab.get_button.isEnabled() is True  # not stuck disabled
        assert tab._camera.frame == "cartesian"  # a's own (new) dock


class TestSolarNorthResetOnPlotterSwitch:
    """``CameraObserver.set_plotter``
    detaches Solar north from the old plotter but never re-applies it
    to the new one -- the checkbox must not stay checked and silently
    lie about state that no longer holds."""

    def test_switching_plotters_unchecks_and_touches_only_the_old_stub(
        self, offscreen_qapp, restore_style
    ):
        stub_a = _StubPlotter()
        stub_b = _StubPlotter()
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel, _resolver({a: _StubViewport(stub_a), b: _StubViewport(stub_b)})
        )
        # The combo binds to the first (id-ordered) Plotter -- confirm
        # it is "a" before checking Solar north against it.
        assert tab.plotter_combo.currentData() == a

        tab.solar_north_check.setChecked(True)
        assert stub_a.solar_north_calls == [True]

        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))

        assert tab.solar_north_check.isChecked() is False
        # Switching away while solar north was on trackballs the old
        # stub (CameraObserver._detach_solar_north); the new one is
        # untouched.
        assert stub_a.solar_north_calls == [True, False]
        assert stub_b.solar_north_calls == []

    def test_unrelated_node_add_does_not_disturb_solar_north(
        self, offscreen_qapp, restore_style
    ):
        """``_rebuild_combo`` calls
        ``_bind_current_plotter`` unconditionally on every graph
        structural change (``nodeAdded``/``nodeRemoved``/any Plotter's
        ``titleChanged``) -- when the resolved plotter is the *same*
        object already bound, ``CameraObserver.set_plotter`` must not
        run again (it unconditionally detaches Follow/solar-north), or
        adding any unrelated node would silently drop the solar-north
        style and uncheck the box."""
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        plotter_id = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({plotter_id: _StubViewport(stub)}))

        tab.solar_north_check.setChecked(True)
        assert stub.solar_north_calls == [True]

        gmodel.add_node(_NonPlotterStub())  # unrelated -- fires nodeAdded

        assert tab.solar_north_check.isChecked() is True
        assert stub.solar_north_calls == [True]  # no trailing trackball (no detach)


class TestOverlayRemoved:
    """The overlay row is gone outright -- the Camera node
    never had one, and it added a second, divergent way to inspect
    state the node could not reach."""

    def test_no_overlay_attribute_remains(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        for name in (
            "overlay_check",
            "overlay_combo",
            "_on_overlay_changed",
            "los_apply_button",
            "fov_apply_button",
        ):
            assert not hasattr(tab, name), name


class TestSetGraphModel:
    def test_rebuilds_combo_and_detaches_the_plotter(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        old_model = GraphModel(Graph())
        old_nid = old_model.add_node(PlotterNode())
        tab = CameraTab(old_model, _resolver({old_nid: _StubViewport(stub)}))
        assert tab.plotter_combo.count() == 1
        assert tab._camera.plotter is stub

        new_model = GraphModel(Graph())
        new_nid = new_model.add_node(PlotterNode())
        tab.set_graph_model(new_model)

        assert tab.plotter_combo.count() == 1
        assert tab.plotter_combo.itemData(0) == new_nid
        assert tab._camera.plotter is None

    def test_rebinds_to_the_fresh_plotter_when_it_resolves(
        self, offscreen_qapp, restore_style
    ):
        """``app.py``'s ``_on_graph_replaced``
        runs ``ViewportManager.sync()`` *before* ``PaneDocks.rebind``,
        so the fresh main Plotter's viewport is already resolvable by
        the time ``set_graph_model`` runs -- the tab must not force a
        detach afterward (that left it disabled forever with a single
        Plotter, since the combo's selected index never changes)."""
        old_stub = _StubPlotter()
        old_model = GraphModel(Graph())
        old_nid = old_model.add_node(PlotterNode())

        new_stub = _StubPlotter()
        new_model = GraphModel(Graph())
        new_nid = new_model.add_node(PlotterNode())

        viewports = {old_nid: _StubViewport(old_stub)}
        tab = CameraTab(old_model, _resolver(viewports))
        assert tab._camera.plotter is old_stub

        viewports[new_nid] = _StubViewport(new_stub)
        tab.set_graph_model(new_model)

        assert tab._camera.plotter is new_stub
        assert tab.get_button.isEnabled() is True


class TestPickButtons:
    """The Position/Focus ⌖ buttons (``CameraTab.position_pick`` /
    ``focus_pick``): a fill-only pick on the combo's currently-selected
    Plotter's viewport, armed through the injected ``arm_pick``
    callable -- mirrors the parameter pane's own ⌖ (``views/panes.py``)
    but never applies the camera (that stays Set's job)."""

    def test_pick_buttons_exist_and_disable_without_arm_pick(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtWidgets import QPushButton

        from _pva.views.style import icon_glyph

        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert isinstance(tab.position_pick, QPushButton)
        assert isinstance(tab.focus_pick, QPushButton)
        assert tab.position_pick.text() == icon_glyph("pick")
        assert tab.focus_pick.text() == icon_glyph("pick")
        assert tab.position_pick.isEnabled() is False
        assert tab.focus_pick.isEnabled() is False

        # arm_pick=None, but a viewport DOES resolve -- still disabled.
        stub = _StubPlotter()
        gmodel2 = GraphModel(Graph())
        nid2 = gmodel2.add_node(PlotterNode())
        tab2 = CameraTab(gmodel2, _resolver({nid2: _StubViewport(stub)}))
        assert tab2.get_button.isEnabled() is True  # sanity: viewport resolved
        assert tab2.position_pick.isEnabled() is False
        assert tab2.focus_pick.isEnabled() is False

        # A stub arm_pick + a resolved viewport -- both enabled.
        gmodel3 = GraphModel(Graph())
        nid3 = gmodel3.add_node(PlotterNode())
        stub3 = _StubPlotter()
        arm_pick = _RecordingArmPick()
        tab3 = CameraTab(
            gmodel3, _resolver({nid3: _StubViewport(stub3)}), arm_pick=arm_pick
        )
        assert tab3.position_pick.isEnabled() is True
        assert tab3.focus_pick.isEnabled() is True

        # A stub arm_pick given, but no viewport resolves -- disabled
        # (they are in ``_controls``, gated the same as every other
        # control on the resolved-viewport check).
        gmodel4 = GraphModel(Graph())
        gmodel4.add_node(PlotterNode())
        tab4 = CameraTab(gmodel4, lambda _id: None, arm_pick=arm_pick)
        assert tab4.position_pick.isEnabled() is False
        assert tab4.focus_pick.isEnabled() is False

    def test_focus_pick_follows_focus_row_visibility(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        focus_card = tab.cards["focus"]
        assert not focus_card.isHidden()  # Explicit is the default

        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))
        assert focus_card.isHidden()

        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("fov"))
        assert focus_card.isHidden()

        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("explicit"))
        assert not focus_card.isHidden()

    def test_position_pick_arms_selected_plotter_and_fills_spins(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        arm_pick = _RecordingArmPick()
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub)}), arm_pick=arm_pick
        )
        for spin, value in zip(tab.focus_spins, (9.0, 9.0, 9.0), strict=True):
            spin.setValue(value)

        tab.position_pick.click()

        assert len(arm_pick.calls) == 1
        called_nid, callback = arm_pick.calls[0]
        assert called_nid == nid

        callback((2.5, 1.0, 0.5))

        # The picked r/θ/φ (R_sun, rad, rad) show r unchanged and θ/φ
        # converted to the Angle unit default (degrees).
        expected = (2.5, math.degrees(1.0), math.degrees(0.5))
        for spin, value in zip(tab.position_spins, expected, strict=True):
            assert spin.value() == pytest.approx(value, abs=1e-3)
        for spin, value in zip(tab.focus_spins, (9.0, 9.0, 9.0), strict=True):
            assert spin.value() == pytest.approx(value)
        # Fill only -- the stub's own camera state was never touched.
        assert stub.observer_position == pytest.approx((1.0, 2.0, 3.0))

    def test_focus_pick_fills_focus_spins_only(self, offscreen_qapp, restore_style):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        arm_pick = _RecordingArmPick()
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub)}), arm_pick=arm_pick
        )
        for spin, value in zip(tab.position_spins, (9.0, 9.0, 9.0), strict=True):
            spin.setValue(value)

        tab.focus_pick.click()

        assert len(arm_pick.calls) == 1
        called_nid, callback = arm_pick.calls[0]
        assert called_nid == nid

        callback((2.5, 1.0, 0.5))

        expected = (2.5, math.degrees(1.0), math.degrees(0.5))
        for spin, value in zip(tab.focus_spins, expected, strict=True):
            assert spin.value() == pytest.approx(value, abs=1e-3)
        for spin, value in zip(tab.position_spins, (9.0, 9.0, 9.0), strict=True):
            assert spin.value() == pytest.approx(value)
        assert stub.observer_focus == pytest.approx((4.0, 5.0, 6.0))

    def test_pick_press_with_refused_arm_changes_nothing(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        arm_pick = _RecordingArmPick(result=False)
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub)}), arm_pick=arm_pick
        )
        before = tuple(spin.value() for spin in tab.position_spins)

        tab.position_pick.click()

        assert len(arm_pick.calls) == 1  # the press still reached arm_pick
        after = tuple(spin.value() for spin in tab.position_spins)
        assert after == before

    def test_pick_targets_the_combo_plotter_after_switch(
        self, offscreen_qapp, restore_style
    ):
        stub_a = _StubPlotter()
        stub_b = _StubPlotter()
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        arm_pick = _RecordingArmPick()
        tab = CameraTab(
            gmodel,
            _resolver({a: _StubViewport(stub_a), b: _StubViewport(stub_b)}),
            arm_pick=arm_pick,
        )
        assert tab.plotter_combo.currentData() == a

        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        tab.position_pick.click()

        assert arm_pick.calls[-1][0] == b
